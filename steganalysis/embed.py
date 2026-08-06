"""LSB steganography embed/extract + simple capacity helpers.

Used both to build the stego task and to visualise recovered secrets. The deep
steganalysis model lives in srnet_lite.py.
"""
from __future__ import annotations
import numpy as np


def lsb_embed(cover: np.ndarray, payload_bits: np.ndarray, bitplane: int = 0) -> np.ndarray:
    """Embed a 0/1 payload into the chosen LSB plane of the (grayscale-mapped) cover.

    cover: HxWx3 uint8. payload_bits: HxW {0,1}. Embeds into all 3 channels'
    plane `bitplane` to make the change detectable yet visually invisible.
    """
    out = cover.copy().astype(np.uint8)
    h, w = payload_bits.shape
    mask = np.uint8(0xFF ^ (1 << bitplane))
    bits = (payload_bits.astype(np.uint8) & 1) << bitplane
    for c in range(out.shape[2]):
        out[:h, :w, c] = (out[:h, :w, c] & mask) | bits
    return out


def lsb_extract(stego: np.ndarray, shape, bitplane: int = 0) -> np.ndarray:
    """Recover the payload from channel 0's LSB plane."""
    h, w = shape
    return ((stego[:h, :w, 0] >> bitplane) & 1).astype(np.uint8)


def embedding_rate(payload_bits: np.ndarray, cover: np.ndarray) -> float:
    """Bits per pixel actually embedded (single channel reference)."""
    return float(payload_bits.size) / float(cover.shape[0] * cover.shape[1])
