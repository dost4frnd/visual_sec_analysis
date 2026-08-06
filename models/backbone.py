"""Transformer-Mamba fusion visual backbone + classifier head.

Design: patch-embed -> N stacked blocks, where each fusion block runs a local
window self-attention branch and a Mamba (global, linear-time) branch in
parallel and gates their sum. A frequency stem injects DCT/high-pass channels.
The same backbone is reused by the deepfake, steganalysis and (optionally) the
encryption-artefact classifiers; only the head changes.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_block import MambaLayer
from .frequency import frequency_channels


class PatchEmbed(nn.Module):
    def __init__(self, in_ch, dim, patch=8):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        x = self.proj(x)                       # (b,dim,h',w')
        b, c, h, w = x.shape
        return x.flatten(2).transpose(1, 2), (h, w)   # (b,l,dim)


class AttnBranch(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x, need_weights=False):
        h = self.norm(x)
        out, w = self.attn(h, h, h, need_weights=need_weights,
                           average_attn_weights=True)
        return x + out, w


class FusionBlock(nn.Module):
    """Parallel attention + Mamba branches with a learned gate."""
    def __init__(self, dim, heads=4, d_state=16):
        super().__init__()
        self.attn = AttnBranch(dim, heads)
        self.mamba = MambaLayer(dim, d_state=d_state)
        self.gate = nn.Parameter(torch.tensor(0.5))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Linear(dim * 2, dim))
        self.last_attn = None

    def forward(self, x, collect_attn=False):
        a, w = self.attn(x, need_weights=collect_attn)
        m = self.mamba(x)
        g = torch.sigmoid(self.gate)
        x = g * a + (1 - g) * m
        x = x + self.mlp(self.norm(x))
        if collect_attn:
            self.last_attn = w
        return x


class TransformerMambaBackbone(nn.Module):
    def __init__(self, in_ch=3, dim=128, depth=4, heads=4, patch=8,
                 d_state=16, use_frequency=True):
        super().__init__()
        self.use_frequency = use_frequency
        stem_ch = in_ch + (2 if use_frequency else 0)
        self.embed = PatchEmbed(stem_ch, dim, patch)
        self.pos = None
        self.blocks = nn.ModuleList(
            [FusionBlock(dim, heads, d_state) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, x, collect_attn=False):
        if self.use_frequency:
            x = torch.cat([x, frequency_channels(x)], dim=1)
        tokens, grid = self.embed(x)
        if self.pos is None or self.pos.shape[1] != tokens.shape[1]:
            self.pos = nn.Parameter(
                torch.zeros(1, tokens.shape[1], self.dim, device=tokens.device))
        tokens = tokens + self.pos
        for blk in self.blocks:
            tokens = blk(tokens, collect_attn=collect_attn)
        tokens = self.norm(tokens)
        return tokens, grid


class VisualSecurityClassifier(nn.Module):
    """Backbone + pooled head. Returns logits and a calibrated confidence."""
    def __init__(self, num_classes=2, **kw):
        super().__init__()
        self.backbone = TransformerMambaBackbone(**kw)
        self.head = nn.Linear(self.backbone.dim, num_classes)

    def forward(self, x, collect_attn=False):
        tokens, grid = self.backbone(x, collect_attn=collect_attn)
        pooled = tokens.mean(dim=1)
        logits = self.head(pooled)
        return logits, {"tokens": tokens, "grid": grid}

    @torch.no_grad()
    def predict_confidence(self, x):
        """Security confidence = softmax margin (T-scaled). Higher = more certain."""
        logits, _ = self.forward(x)
        p = F.softmax(logits, dim=-1)
        top2 = p.topk(2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1])
        return p, margin
