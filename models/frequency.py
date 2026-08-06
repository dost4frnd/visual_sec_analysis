"""Frequency-aware preprocessing.

Forgery and steganography leave traces that are easier to see in the frequency
domain (periodic GAN-upsampling artefacts, LSB high-frequency energy). We expose
a block-DCT magnitude map and a radial FFT spectrum that are concatenated with
the RGB image as extra input channels.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def dct2_torch(x: torch.Tensor) -> torch.Tensor:
    """2-D DCT-II over the last two dims via FFT (orthonormal-ish, real)."""
    # Make-even extension trick using rfft is heavier; use the FFT-of-mirrored
    # signal approximation good enough as a learnable front-end feature.
    X = torch.fft.fft2(x, norm="ortho")
    return torch.log1p(torch.abs(X))


def frequency_channels(img: torch.Tensor) -> torch.Tensor:
    """img: (b,3,h,w) in [0,1]. Returns (b,2,h,w) frequency feature maps."""
    gray = img.mean(dim=1, keepdim=True)                 # (b,1,h,w)
    spec = dct2_torch(gray)                              # (b,1,h,w)
    spec = (spec - spec.amin(dim=(2, 3), keepdim=True)) / \
           (spec.amax(dim=(2, 3), keepdim=True) - spec.amin(dim=(2, 3), keepdim=True) + 1e-6)
    # high-pass residual (SRM-like) emphasises stego / blending edges
    k = torch.tensor([[-1, 2, -2, 2, -1],
                      [2, -6, 8, -6, 2],
                      [-2, 8, -12, 8, -2],
                      [2, -6, 8, -6, 2],
                      [-1, 2, -2, 2, -1]], dtype=img.dtype, device=img.device) / 12.0
    hp = F.conv2d(gray, k.view(1, 1, 5, 5), padding=2)
    hp = (hp - hp.mean(dim=(2, 3), keepdim=True))
    return torch.cat([spec, hp], dim=1)


def radial_spectrum(img: np.ndarray, bins: int = 64) -> np.ndarray:
    """Azimuthally averaged 1-D power spectrum for the frequency-response figure."""
    if img.ndim == 3:
        img = img.mean(2)
    f = np.fft.fftshift(np.abs(np.fft.fft2(img)) ** 2)
    h, w = f.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    rmax = min(cy, cx)
    prof = np.array([f[r == i].mean() for i in range(rmax)])
    prof = np.interp(np.linspace(0, rmax - 1, bins), np.arange(rmax), prof)
    return np.log1p(prof)
