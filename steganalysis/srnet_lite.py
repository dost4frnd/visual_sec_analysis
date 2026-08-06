"""Steganalysis models.

srnet_lite : a compact residual high-pass CNN in the spirit of SRNet (Boroumand
et al., 2019) for cover/stego classification, runnable on CPU.
spam_features : a classical co-occurrence/SPAM-like handcrafted feature vector
for a non-deep baseline (used with an SVM/logistic head in the experiments).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --- classical baseline ----------------------------------------------------- #
def spam_features(img: np.ndarray, T: int = 3) -> np.ndarray:
    """Truncated 1st-order difference co-occurrence histogram (SPAM-like)."""
    if img.ndim == 3:
        img = img.mean(2)
    g = img.astype(np.int16)
    feats = []
    for axis in (0, 1):
        d = np.diff(g, axis=axis)
        d = np.clip(d, -T, T) + T                 # 0..2T
        hist = np.bincount(d.ravel(), minlength=2 * T + 1).astype(np.float64)
        feats.append(hist / (hist.sum() + 1e-9))
    return np.concatenate(feats)


# --- deep model ------------------------------------------------------------- #
class _HighPass(nn.Module):
    """Fixed SRM-style high-pass front-end (3 kernels)."""
    def __init__(self):
        super().__init__()
        k1 = torch.tensor([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=torch.float32)
        k2 = torch.tensor([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=torch.float32)
        k3 = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
                          dtype=torch.float32) / 4.0
        w = torch.stack([k1, k2, k3]).unsqueeze(1)        # (3,1,3,3)
        self.register_buffer("w", w)

    def forward(self, x):
        gray = x.mean(1, keepdim=True)
        return F.conv2d(gray, self.w, padding=1)


class SRNetLite(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.hp = _HighPass()
        self.body = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(64, num_classes)

    def forward(self, x, collect_attn=False):
        return self.head(self.body(self.hp(x))), {}
