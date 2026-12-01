"""Position-seeded crops, the MoCo photometric augmentation, evaluation views and normalisation."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

NORMALISE = 0.5          # (x / 255 - 0.5) / 0.5 for every channel
AUG_SCALE, AUG_RATIO = (0.2, 1.0), (3 / 4, 4 / 3)
LOCAL_SCALE = (0.05, 0.25)
AUG_JITTER, AUG_JITTER_P, AUG_GREY_P = (0.4, 0.4, 0.4, 0.1), 0.8, 0.2
AUG_BLUR_P, AUG_BLUR_KERNEL, AUG_BLUR_SIGMA = 0.5, 11, (0.1, 2.0)


def normalise(batch: torch.Tensor, channels_last: bool = True) -> torch.Tensor:
    """uint8 NHWC to normalised NCHW on the batch's device (channels_last memory layout by default)."""
    x = batch.permute(0, 3, 1, 2).float().div(255.0)
    x = (x - NORMALISE) / NORMALISE
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


def rrc_box(width: int, height: int, rng: np.random.Generator, scale=AUG_SCALE, ratio=AUG_RATIO):
    """torchvision RandomResizedCrop.get_params on a seeded generator -> (top, left, h, w)."""
    area = width * height
    for _ in range(10):
        target = area * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w = int(round(math.sqrt(target * r)))
        h = int(round(math.sqrt(target / r)))
        if 0 < w <= width and 0 < h <= height:
            return rng.integers(0, height - h + 1), rng.integers(0, width - w + 1), h, w
    side = min(width, height)
    return (height - side) // 2, (width - side) // 2, side, side


def square_crop_box(side: int, rng: np.random.Generator, scale) -> tuple[int, int, int]:
    """Square random-resized crop on a square source (fine-tuning) -> (top, left, edge)."""
    area = side * side
    for _ in range(10):
        target = area * rng.uniform(*scale)
        edge = int(round(math.sqrt(target)))
        if 0 < edge <= side:
            return int(rng.integers(0, side - edge + 1)), int(rng.integers(0, side - edge + 1)), edge
    return 0, 0, side


def centre_view(array: np.ndarray, size: int = 224) -> np.ndarray:
    """Short side 256 (bicubic), centre `size` crop: the view used to score and pseudo-label web images."""
    img = Image.fromarray(array); w, h = img.size; s = 256 / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size; l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(img.crop((l, t, l + size, t + size)), dtype=np.uint8)


def square256(array: np.ndarray) -> np.ndarray:
    """Short side 256 (bicubic), centre 256x256 crop: how target images are cached."""
    img = Image.fromarray(array); w, h = img.size; s = 256 / min(w, h)
    img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    w, h = img.size; l, t = (w - 256) // 2, (h - 256) // 2
    return np.asarray(img.crop((l, t, l + 256, t + 256)), dtype=np.uint8)


def photometry(batch: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """Colour jitter, grayscale and blur (MoCo-v2 strengths) driven by per-image uniform parameters."""
    x = batch.permute(0, 3, 1, 2).float().div(255.0)
    jitter_on = (params[:, 0] < AUG_JITTER_P).view(-1, 1, 1, 1)
    brightness = (1 + (params[:, 1] * 2 - 1) * AUG_JITTER[0]).view(-1, 1, 1, 1)
    contrast = (1 + (params[:, 2] * 2 - 1) * AUG_JITTER[1]).view(-1, 1, 1, 1)
    saturation = (1 + (params[:, 3] * 2 - 1) * AUG_JITTER[2]).view(-1, 1, 1, 1)
    hue = ((params[:, 4] * 2 - 1) * AUG_JITTER[3]).view(-1, 1, 1, 1)

    grey_weights = torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    jittered = (x * brightness).clamp(0, 1)
    grey = (jittered * grey_weights).sum(1, keepdim=True)
    jittered = (grey.mean(dim=(2, 3), keepdim=True) + (jittered - grey.mean(dim=(2, 3), keepdim=True)) * contrast).clamp(0, 1)
    grey = (jittered * grey_weights).sum(1, keepdim=True)
    jittered = (grey + (jittered - grey) * saturation).clamp(0, 1)
    jittered = (jittered + hue).clamp(0, 1)
    x = torch.where(jitter_on, jittered, x)

    grey_on = (params[:, 5] < AUG_GREY_P).view(-1, 1, 1, 1)
    x = torch.where(grey_on, (x * grey_weights).sum(1, keepdim=True).expand_as(x), x)

    blur_on = params[:, 6] < AUG_BLUR_P
    if bool(blur_on.any()):
        sigma = AUG_BLUR_SIGMA[0] + params[:, 7] * (AUG_BLUR_SIGMA[1] - AUG_BLUR_SIGMA[0])
        radius = AUG_BLUR_KERNEL // 2
        grid = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        kernel = torch.exp(-(grid.view(1, -1) ** 2) / (2 * sigma.view(-1, 1) ** 2))
        kernel = kernel / kernel.sum(1, keepdim=True)
        blurred = x
        for dim in (2, 3):
            shape = (-1, 1, 1, AUG_BLUR_KERNEL) if dim == 3 else (-1, 1, AUG_BLUR_KERNEL, 1)
            weight = kernel.view(shape).repeat_interleave(3, dim=0)
            pad = (radius, radius, 0, 0) if dim == 3 else (0, 0, radius, radius)
            blurred = F.conv2d(
                F.pad(blurred.reshape(1, -1, *blurred.shape[2:]), pad, mode="reflect"),
                weight, groups=weight.shape[0],
            ).view_as(blurred)
        x = torch.where(blur_on.view(-1, 1, 1, 1), blurred, x)
    return ((x - NORMALISE) / NORMALISE).contiguous(memory_format=torch.channels_last)
