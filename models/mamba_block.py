"""Selective state-space (S6 / Mamba) block.

We ship a self-contained pure-PyTorch reference implementation of the selective
scan so the whole repository runs on a CPU laptop with no CUDA build step. If the
optimised `mamba_ssm` package is installed (recommended on a GPU workstation),
set `use_fast_kernel=True` to use it instead.

Reference: Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State
Spaces", 2024. The reference scan below is O(L*N) sequential and is meant for
correctness / small inputs, not throughput.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _reference_selective_scan(u, delta, A, B, C, D):
    """Pure-PyTorch selective scan.

    u:     (b, d, l)      input
    delta: (b, d, l)      step size (already softplus-positive)
    A:     (d, n)         state matrix (negative real)
    B,C:   (b, n, l)      input-dependent projections
    D:     (d,)           skip
    returns y: (b, d, l)
    """
    b, d, l = u.shape
    n = A.shape[1]
    A_ = A.view(1, d, 1, n)                                 # (1,d,1,n)
    B_ = B.permute(0, 2, 1).unsqueeze(1)                    # (b,1,l,n)
    dA = torch.exp(delta.unsqueeze(-1) * A_)               # (b,d,l,n)
    dB_u = delta.unsqueeze(-1) * B_ * u.unsqueeze(-1)      # (b,d,l,n)
    h = torch.zeros(b, d, n, device=u.device, dtype=u.dtype)
    ys = []
    for t in range(l):
        h = dA[:, :, t] * h + dB_u[:, :, t]                 # (b,d,n)
        y = torch.einsum("bdn,bn->bd", h, C[:, :, t])       # (b,d)
        ys.append(y)
    y = torch.stack(ys, dim=-1)                             # (b,d,l)
    return y + u * D.unsqueeze(0).unsqueeze(-1)


class MambaBlock(nn.Module):
    """A single Mamba mixer block operating on a (B, L, D) sequence."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, use_fast_kernel: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.use_fast_kernel = use_fast_kernel

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))             # (d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):                                   # x: (b, l, d_model)
        b, l, _ = x.shape
        xz = self.in_proj(x)                                # (b,l,2*d_inner)
        xs, z = xz.chunk(2, dim=-1)

        xs = xs.transpose(1, 2)                             # (b,d_inner,l)
        xs = self.conv1d(xs)[..., :l]
        xs = F.silu(xs).transpose(1, 2)                     # (b,l,d_inner)

        dbl = self.x_proj(xs)                               # (b,l, 2n + d_inner)
        delta, Bx, Cx = torch.split(
            dbl, [self.d_inner, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta))             # (b,l,d_inner)

        A = -torch.exp(self.A_log)                          # (d_inner, n)
        u = xs.transpose(1, 2)                              # (b,d_inner,l)
        delta = delta.transpose(1, 2)                       # (b,d_inner,l)
        B_ = Bx.transpose(1, 2)                             # (b,n,l)
        C_ = Cx.transpose(1, 2)                             # (b,n,l)

        if self.use_fast_kernel:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            y = selective_scan_fn(u, delta, A, B_, C_, self.D.float(),
                                  z=None, delta_bias=None, delta_softplus=False)
        else:
            y = _reference_selective_scan(u, delta, A, B_, C_, self.D)

        y = y.transpose(1, 2)                               # (b,l,d_inner)
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaLayer(nn.Module):
    """Pre-norm residual Mamba layer."""
    def __init__(self, d_model, **kw):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = MambaBlock(d_model, **kw)

    def forward(self, x):
        return x + self.mixer(self.norm(x))
