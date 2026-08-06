"""Synthetic data so the whole pipeline runs on a laptop with zero downloads.

The generator builds three labelled tasks with controllable, *learnable* signals
that mimic the real forensic cues (so a sanity run produces non-trivial accuracy):

  * deepfake : "real" = natural-ish textures; "fake" = injected periodic
    frequency artefact (a stand-in for GAN up-sampling grids).
  * stego    : "cover" vs "stego" (LSB-embedded payload).
  * crypto   : "plain" structured image vs "cipher" output of the chaotic cipher.

Real-dataset loaders live in datasets.py and expose the same interface, so
swapping synthetic -> FaceForensics++/DFDC is a one-line config change.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset

from steganalysis.embed import lsb_embed
from encryption_forensics.cipher import chaotic_encrypt


def _base_texture(rng, size):
    """Smooth low-frequency texture in [0,1], shape (size,size,3)."""
    low = rng.normal(0, 1, (8, 8, 3))
    img = np.zeros((size, size, 3))
    for c in range(3):
        img[..., c] = np.kron(low[..., c], np.ones((size // 8, size // 8)))
    img = img + 0.15 * rng.normal(0, 1, (size, size, 3))
    img = (img - img.min()) / (np.ptp(img) + 1e-6)
    return img.astype(np.float32)


def _inject_gan_artefact(img, rng, strength=0.12):
    """Add a faint periodic grid -> the high-frequency tell of many generators."""
    h, w, _ = img.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid = np.sin(2 * np.pi * xx / 4) * np.sin(2 * np.pi * yy / 4)
    out = img + strength * grid[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


class SyntheticForensicDataset(Dataset):
    def __init__(self, task="deepfake", n=512, size=64, seed=0):
        assert task in ("deepfake", "stego", "crypto")
        self.task, self.size = task, size
        rng = np.random.default_rng(seed)
        self.X, self.y = [], []
        for i in range(n):
            base = _base_texture(rng, size)
            label = i % 2
            if task == "deepfake":
                img = _inject_gan_artefact(base, rng) if label else base
            elif task == "stego":
                u8 = (base * 255).astype(np.uint8)
                if label:
                    payload = rng.integers(0, 2, (size, size)).astype(np.uint8)
                    u8 = lsb_embed(u8, payload)
                img = u8.astype(np.float32) / 255.0
            else:  # crypto
                u8 = (base * 255).astype(np.uint8)
                if label:
                    u8 = chaotic_encrypt(u8, {"x0": 0.1234 + 1e-4 * (i % 7),
                                              "mu": 3.99, "perm_seed": 7})
                img = u8.astype(np.float32) / 255.0
            self.X.append(img.transpose(2, 0, 1))
            self.y.append(label)
        self.X = np.stack(self.X).astype(np.float32)
        self.y = np.array(self.y, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), int(self.y[i])
