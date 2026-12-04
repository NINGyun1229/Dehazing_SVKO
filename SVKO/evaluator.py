"""Evaluation loop shared by training and standalone evaluation tools."""

import numpy as np
import torch
from tqdm import tqdm

from metrics import psnr, ssim


@torch.inference_mode()
def evaluate(model, loader, device, description="Eval"):
    model.eval()
    scores = []
    for low, target, _ in tqdm(loader, desc=description):
        prediction = model.solver(low.to(device))
        target = target.to(device)
        for index in range(len(low)):
            scores.append((
                psnr(prediction[index:index + 1], target[index:index + 1]).item(),
                ssim(prediction[index:index + 1], target[index:index + 1]).item(),
            ))
    if not scores:
        raise ValueError("Empty evaluation set")
    return np.mean(scores, axis=0).tolist()
