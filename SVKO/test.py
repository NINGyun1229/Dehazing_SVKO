"""Run a trained SVKF checkpoint on a directory of hazy RGB images."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from metrics import psnr, ssim
from model import LatentDecoderNet


EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="directory of hazy images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--target", default=None, help="optional paired clear-image directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = checkpoint.get("config")
    if not config:
        raise ValueError("Checkpoint does not contain its saved training configuration")
    cfg = SimpleNamespace(**config)
    model = LatentDecoderNet(cfg).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images found in {input_dir}")

    scores = []
    with torch.inference_mode():
        for path in tqdm(paths, desc="Inference"):
            image = TF.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(args.device)
            prediction = model.solver(image)
            save_image(prediction.clamp(0, 1).cpu(), output_dir / f"{path.stem}.png")
            if args.target:
                target_path = Path(args.target) / path.name
                target = TF.to_tensor(Image.open(target_path).convert("RGB")).unsqueeze(0).to(args.device)
                scores.append((psnr(prediction, target).item(), ssim(prediction, target).item()))

    if scores:
        mean_psnr = sum(x[0] for x in scores) / len(scores)
        mean_ssim = sum(x[1] for x in scores) / len(scores)
        print(f"PSNR={mean_psnr:.4f} SSIM={mean_ssim:.4f} N={len(scores)}")


if __name__ == "__main__":
    main()
