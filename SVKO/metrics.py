"""Image-quality metrics shared by training and model losses."""

import math

import torch
import torch.nn.functional as F


# ===================== Evaluation metrics =====================
def psnr(pred, target, data_range=1.0, eps=1e-8):
    data_range = torch.tensor(data_range, dtype=pred.dtype, device=pred.device)
    mse = F.mse_loss(pred, target, reduction='none').reshape(pred.shape[0], -1).mean(dim=1)
    return (10 * torch.log10((data_range ** 2) / (mse + eps))).mean()

_GAUSSIAN_CACHE = {}
def _get_gaussian_kernel(window_size, sigma, channel, device):
    key = (window_size, sigma, channel, str(device))
    if key not in _GAUSSIAN_CACHE:
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        gauss = gauss / gauss.sum()
        gauss = gauss.unsqueeze(1)
        gauss = gauss.mm(gauss.t()).float().unsqueeze(0).unsqueeze(0)
        _GAUSSIAN_CACHE[key] = gauss.expand(channel, 1, window_size, window_size).contiguous().to(device)
    return _GAUSSIAN_CACHE[key]

def ssim(pred, target, window_size=11, sigma=1.5, data_range=1.0, eps=1e-8):
    device = pred.device
    channel = pred.size(1)
    window = _get_gaussian_kernel(window_size, sigma, channel, device)
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu1 = F.conv2d(pred, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(target, window, padding=window_size//2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(pred*pred, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target*target, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(pred*target, window, padding=window_size//2, groups=channel) - mu1_mu2
    return (((2*mu1_mu2 + C1) * (2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))).mean()
