"""Baselines for the required comparison (CNN / Transformer / Mamba / fusion).

These deliberately share the patch-embed + head structure with the fusion model
so the comparison isolates the mixer, not incidental capacity differences.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from .backbone import PatchEmbed, AttnBranch
from .mamba_block import MambaLayer
from .frequency import frequency_channels


class _Base(nn.Module):
    def __init__(self, in_ch, dim, use_frequency, patch=8):
        super().__init__()
        self.use_frequency = use_frequency
        stem = in_ch + (2 if use_frequency else 0)
        # `patch` is exposed so the tokenisation ablation can shrink it: a
        # stride-8 embedder averages away per-pixel evidence (LSB payloads), and
        # the token count grows as (size/patch)^2.
        self.embed = PatchEmbed(stem, dim, patch=patch)
        self.patch = patch
        self.dim = dim
        self.pos = None

    def tokens(self, x):
        if self.use_frequency:
            x = torch.cat([x, frequency_channels(x)], dim=1)
        t, grid = self.embed(x)
        if self.pos is None or self.pos.shape[1] != t.shape[1]:
            self.pos = nn.Parameter(torch.zeros(1, t.shape[1], self.dim,
                                                device=t.device))
        return t + self.pos, grid


class CNNBaseline(nn.Module):
    def __init__(self, in_ch=3, dim=128, num_classes=2, use_frequency=True):
        super().__init__()
        self.use_frequency = use_frequency
        stem = in_ch + (2 if use_frequency else 0)
        self.net = nn.Sequential(
            nn.Conv2d(stem, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, dim, 3, 2, 1), nn.BatchNorm2d(dim), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x, collect_attn=False):
        if self.use_frequency:
            x = torch.cat([x, frequency_channels(x)], dim=1)
        return self.head(self.net(x)), {}


class TransformerBaseline(_Base):
    def __init__(self, in_ch=3, dim=128, depth=4, heads=4, num_classes=2,
                 use_frequency=True, patch=8):
        super().__init__(in_ch, dim, use_frequency, patch)
        self.blocks = nn.ModuleList([AttnBranch(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x, collect_attn=False):
        t, grid = self.tokens(x)
        for b in self.blocks:
            t, _ = b(t)
        t = self.norm(t)
        return self.head(t.mean(1)), {"tokens": t, "grid": grid}


class MambaBaseline(_Base):
    def __init__(self, in_ch=3, dim=128, depth=4, num_classes=2, d_state=16,
                 use_frequency=True, patch=8):
        super().__init__(in_ch, dim, use_frequency, patch)
        self.blocks = nn.ModuleList([MambaLayer(dim, d_state=d_state)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x, collect_attn=False):
        t, grid = self.tokens(x)
        for b in self.blocks:
            t = b(t)
        t = self.norm(t)
        return self.head(t.mean(1)), {"tokens": t, "grid": grid}


def build_model(name: str, **kw):
    name = name.lower()
    if name == "cnn":
        return CNNBaseline(**kw)
    if name == "transformer":
        return TransformerBaseline(**kw)
    if name == "mamba":
        return MambaBaseline(**kw)
    if name in ("fusion", "transformer_mamba", "tmf"):
        from .backbone import VisualSecurityClassifier
        return VisualSecurityClassifier(**kw)
    raise ValueError(f"unknown model '{name}'")
