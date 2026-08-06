"""Statistical security metrics for image-encryption forensics.

All functions operate on uint8 numpy arrays and return plain floats / dicts so
they can be dumped straight to CSV. References for the standard quantities:
NPCR/UACI (Wu et al., 2011), Shannon entropy, adjacent-pixel correlation.
"""
from __future__ import annotations
import numpy as np


def shannon_entropy(img: np.ndarray) -> float:
    """Global Shannon entropy in bits/pixel. Ideal for 8-bit ciphertext ~ 8.0."""
    hist = np.bincount(img.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def histogram(img: np.ndarray) -> np.ndarray:
    return np.bincount(img.astype(np.uint8).ravel(), minlength=256)


def histogram_chi_square(img: np.ndarray) -> float:
    """Chi-square against the uniform distribution. Lower = more uniform."""
    h = histogram(img).astype(np.float64)
    expected = h.sum() / 256.0
    return float(((h - expected) ** 2 / expected).sum())


def adjacent_correlation(img: np.ndarray, direction: str = "horizontal",
                         samples: int = 3000, seed: int = 0) -> float:
    """Correlation coefficient between randomly sampled adjacent pixel pairs."""
    rng = np.random.default_rng(seed)
    g = img.astype(np.float64)
    if g.ndim == 3:
        g = g.mean(axis=2)
    h, w = g.shape
    if direction == "horizontal":
        x = g[:, :-1].ravel(); y = g[:, 1:].ravel()
    elif direction == "vertical":
        x = g[:-1, :].ravel(); y = g[1:, :].ravel()
    else:  # diagonal
        x = g[:-1, :-1].ravel(); y = g[1:, 1:].ravel()
    if x.size > samples:
        idx = rng.choice(x.size, samples, replace=False)
        x, y = x[idx], y[idx]
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def npcr(c1: np.ndarray, c2: np.ndarray) -> float:
    """Number of Pixels Change Rate (%) between two ciphertexts. Ideal ~99.6094."""
    c1 = c1.astype(np.uint8); c2 = c2.astype(np.uint8)
    return float(np.mean(c1 != c2) * 100.0)


def uaci(c1: np.ndarray, c2: np.ndarray) -> float:
    """Unified Average Changing Intensity (%). Ideal ~33.4635."""
    c1 = c1.astype(np.int32); c2 = c2.astype(np.int32)
    return float(np.mean(np.abs(c1 - c2)) / 255.0 * 100.0)


def key_sensitivity(plain: np.ndarray, encrypt_fn, key_a: dict, key_b: dict) -> dict:
    """Encrypt the same plaintext under two near-identical keys, report NPCR/UACI."""
    ca = encrypt_fn(plain, key_a)
    cb = encrypt_fn(plain, key_b)
    return {"npcr": npcr(ca, cb), "uaci": uaci(ca, cb)}


def full_report(plain: np.ndarray, cipher: np.ndarray) -> dict:
    """One-shot dict of every metric for a plaintext/ciphertext pair."""
    return {
        "entropy_plain": shannon_entropy(plain),
        "entropy_cipher": shannon_entropy(cipher),
        "chi2_plain": histogram_chi_square(plain),
        "chi2_cipher": histogram_chi_square(cipher),
        "corr_h_plain": adjacent_correlation(plain, "horizontal"),
        "corr_h_cipher": adjacent_correlation(cipher, "horizontal"),
        "corr_v_cipher": adjacent_correlation(cipher, "vertical"),
        "corr_d_cipher": adjacent_correlation(cipher, "diagonal"),
    }
