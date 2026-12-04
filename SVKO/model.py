"""Complete SVKF model definition kept separate from the training loop."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from metrics import ssim


# ===================== 基础网络模块 =====================
class ResBlock(nn.Module):
    def __init__(self, channels,relu=True,norm1=False,norm2=False):
        super().__init__()
        layers = list()
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=False))
        if norm1:
            layers.append(nn.InstanceNorm2d(channels, affine=True))
        if relu:
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=False))
        if norm2:
            layers.append(nn.InstanceNorm2d(channels, affine=True))
        self.main = nn.Sequential(*layers)
    def forward(self, x):
        return F.leaky_relu(x + self.main(x), 0.2)

class LightCoarseUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, base_ch=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base_ch, 3, padding=1), ResBlock(base_ch))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(base_ch, base_ch*2, 3, padding=1), ResBlock(base_ch*2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(base_ch*2, base_ch*4, 3, padding=1), ResBlock(base_ch*4))
        self.mid = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(base_ch*4, base_ch*8, 3, padding=1), ResBlock(base_ch*8))
        self.dec3_conv = nn.Sequential(nn.Conv2d(base_ch*12, base_ch*4, 3, padding=1), ResBlock(base_ch*4))
        self.dec2_conv = nn.Sequential(nn.Conv2d(base_ch*6, base_ch*2, 3, padding=1), ResBlock(base_ch*2))
        self.dec1_conv = nn.Sequential(nn.Conv2d(base_ch*3, base_ch, 3, padding=1), ResBlock(base_ch))
        self.out = nn.Sequential(nn.Conv2d(base_ch, base_ch, 3, padding=1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        m = self.mid(e3)
        d3_up = F.interpolate(m, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.dec3_conv(torch.cat([d3_up, e3], dim=1))
        d2_up = F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2_conv(torch.cat([d2_up, e2], dim=1))
        d1_up = F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = self.dec1_conv(torch.cat([d1_up, e1], dim=1))
        return self.out(d1)

# ===================== State lifting =====================
class Invertible1x1Conv(nn.Module):
    def __init__(self, c):
        super().__init__()
        w = torch.randn(c, c)
        q, _ = torch.linalg.qr(w)
        self.w = nn.Parameter(q.unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        return F.conv2d(x, self.w)

class AffineCouplingLayer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.split_len1 = channels // 2
        self.split_len2 = channels - channels // 2
        self.net = nn.Sequential(
            nn.Conv2d(self.split_len1, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, self.split_len2 * 2, 3, padding=1)
        )
        nn.init.constant_(self.net[-1].weight, 0.)
        nn.init.constant_(self.net[-1].bias, 0.)

    def forward(self, x):
        x1, x2 = torch.split(x, [self.split_len1, self.split_len2], dim=1)
        st = self.net(x1)
        s, t = torch.split(st, [self.split_len2, self.split_len2], dim=1)
        s = torch.tanh(s)
        y1 = x1
        y2 = x2 * torch.exp(s) + t
        return torch.cat([y1, y2], dim=1)

class BijectiveStateLifter(nn.Module):
    def __init__(self, in_channels=3, z_dim=12):
        super().__init__()
        self.in_channels = in_channels
        self.z_dim = z_dim
        self.inv_conv1 = Invertible1x1Conv(z_dim)
        self.coupling1 = AffineCouplingLayer(z_dim)
        self.inv_conv2 = Invertible1x1Conv(z_dim)
        self.coupling2 = AffineCouplingLayer(z_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        pad = x.new_zeros(B, self.z_dim - C, H, W)
        z = torch.cat([x, pad], dim=1)
        z = self.inv_conv1(z)
        z = self.coupling1(z)
        z = self.inv_conv2(z)
        z = self.coupling2(z)
        return z

def _pixels_to_image(pixels, height, width):
    return pixels.squeeze(-1).transpose(1, 2).reshape(
        pixels.shape[0], pixels.shape[2], height, width)


class SpectralKoopman(nn.Module):
    """Spatially varying Cayley basis with bounded spectral evolution."""

    def __init__(self, dim=16, condition_dim=64, bases=8):
        super().__init__()
        self.dim, self.bases = dim, bases
        self.global_map = nn.Sequential(nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(condition_dim,128,1),nn.LeakyReLU(0.2),
            nn.Conv2d(128,dim*dim,1))
        self.local_map = nn.Sequential(nn.Conv2d(condition_dim,64,3,padding=1),
            nn.LeakyReLU(0.2),nn.Conv2d(64,64,3,padding=2,dilation=2),
            nn.LeakyReLU(0.2),nn.Conv2d(64,bases,3,padding=1))
        self.basis = nn.Parameter(torch.randn(bases,dim,dim)*0.01)
        self.spectrum = nn.Sequential(nn.Conv2d(condition_dim,128,3,padding=1),
            ResBlock(128),nn.Conv2d(128,dim,3,padding=1))
        self.spectrum_scale = nn.Parameter(torch.tensor(2.5))

    def modal_basis(self, condition, height, width):
        batch = condition.shape[0]
        global_matrix = self.global_map(condition).reshape(batch,self.dim,self.dim)
        antisymmetric = global_matrix-global_matrix.transpose(-1,-2)
        shared = self.basis-self.basis.transpose(-1,-2)
        weights = self.local_map(condition).reshape(batch,self.bases,height*width)
        antisymmetric = antisymmetric[:,None]+torch.einsum(
            'bkn,kij->bnij',weights,shared)
        identity = torch.eye(self.dim,device=condition.device,
                             dtype=condition.dtype).view(1,1,self.dim,self.dim)
        return torch.linalg.solve(identity+antisymmetric,
                                  identity-antisymmetric)

    def spectral_rates(self, condition):
        rates = self.spectrum(condition)*self.spectrum_scale.abs()
        rates = F.softsign(rates/self.spectrum_scale.abs().clamp_min(1e-8))*self.spectrum_scale.abs()
        return rates.flatten(2).transpose(1,2)

    def forward(self, z, condition):
        _,_,height,width = z.shape
        modal = self.modal_basis(condition,height,width)
        rates = self.spectral_rates(condition)
        pixels = z.flatten(2).transpose(1,2).unsqueeze(-1)
        projected = torch.matmul(modal.transpose(-1,-2),pixels)
        projected = projected*torch.exp(rates).unsqueeze(-1)
        evolved = torch.matmul(modal,projected)
        return _pixels_to_image(evolved,height,width)


class LatentDecoderNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder = BijectiveStateLifter(in_channels=3,z_dim=cfg.latent_dim)
        self.coarse_net = LightCoarseUNet(3,3,32)
        self.condition_net = nn.Conv2d(32,64,1)
        self.koopman = SpectralKoopman(cfg.latent_dim,bases=cfg.bases)
        self.spatial_residual = nn.Sequential(
            nn.Conv2d(cfg.latent_dim+64,64,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,cfg.latent_dim,3,padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(cfg.latent_dim,3,3,padding=1))
        self.to_freq = lambda x: torch.stack((torch.fft.rfft2(x, norm='ortho').real,
                                               torch.fft.rfft2(x, norm='ortho').imag), dim=-1)

    def get_condition(self,image):
        return self.condition_net(self.coarse_net(image))

    def evolve_with_residual(self, image, z):
        condition = self.get_condition(image)
        evolved = self.koopman(z,condition)
        delta = self.spatial_residual(torch.cat([z,condition],1))
        return evolved, evolved+delta, delta

    def forward(self, haze, clear):
        zh = self.encoder(haze)
        zj = self.encoder(clear)
        evolved, compensated, delta = self.evolve_with_residual(haze,zh)
        target = zj
        dyn = F.mse_loss(evolved,target)
        restored = self.decoder(compensated)
        restore = F.l1_loss(restored,clear)
        restore_ssim = 1.0 - ssim(restored, clear, data_range=1.0)
        restore_freq = F.l1_loss(self.to_freq(restored), self.to_freq(clear))
        loss = 0.01*dyn + restore + restore_ssim + 0.2*restore_freq
        difference = (evolved.detach()-target.detach()).flatten(1)
        dyn_relative = (difference.norm(dim=1)/
            target.detach().flatten(1).norm(dim=1).clamp_min(1e-8)).mean()
        metrics = dict(total=loss.detach(),dyn=dyn.detach(),restore=restore.detach(),
                       restore_ssim=restore_ssim.detach(),restore_freq=restore_freq.detach(),
                       dyn_relative=dyn_relative,
                       target_rms=zj.detach().square().mean().sqrt(),
                       evolved_rms=evolved.detach().square().mean().sqrt(),
                       residual_rms=delta.detach().square().mean().sqrt())
        return loss,metrics

    def solver(self, image):
        _, compensated, _ = self.evolve_with_residual(image,self.encoder(image))
        return self.decoder(compensated)

