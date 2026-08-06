"""Reproducible image encryption for forensic randomness study.

Two ciphers give the forensics module real ciphertext to measure:

1. chaotic_encrypt : keyed pixel permutation (confusion) + logistic-map keystream
   XOR followed by bidirectional modular diffusion (avalanche). Lightweight and
   deterministic given the key -> good fit for the edge/wireless framing.
2. aes_ctr_encrypt : AES-128-CTR (cryptographically standard baseline).

Both take and return uint8 HxW or HxWxC arrays. Keys are plain Python dicts so
runs are fully reproducible.
"""
from __future__ import annotations
import numpy as np


# --------------------------------------------------------------------------- #
#  Logistic-map keystream
# --------------------------------------------------------------------------- #
def _logistic_keystream(n: int, x0: float, mu: float = 3.99) -> np.ndarray:
    x = float(x0)
    out = np.empty(n, dtype=np.uint8)
    for _ in range(1000):                      # discard transient
        x = mu * x * (1.0 - x)
    for i in range(n):
        x = mu * x * (1.0 - x)
        out[i] = int(x * 256) & 0xFF
    return out


def _key_seed(key: dict) -> int:
    return int(abs(hash((round(key["x0"], 12), round(key["mu"], 12),
                         key.get("perm_seed", 7)))) % (2**31))


# --------------------------------------------------------------------------- #
#  Chaotic cipher: permutation + keystream + bidirectional diffusion
# --------------------------------------------------------------------------- #
def chaotic_encrypt(img: np.ndarray, key: dict | None = None) -> np.ndarray:
    key = key or {"x0": 0.123456789, "mu": 3.99, "perm_seed": 7}
    arr = img.astype(np.uint8)
    shape = arr.shape
    flat = arr.ravel()
    n = flat.size

    # 1. confusion: keyed full permutation
    rng = np.random.default_rng(_key_seed(key))
    perm = rng.permutation(n)
    p = flat[perm]

    # 2. keystream XOR
    ks = _logistic_keystream(n, key["x0"], key["mu"])
    u = np.bitwise_xor(p, ks)

    # 3. forward then backward modular cumulative diffusion (vectorised, invertible)
    a = np.cumsum(u.astype(np.int64)) % 256
    b = np.cumsum(a[::-1]) [::-1] % 256
    return b.astype(np.uint8).reshape(shape)


def chaotic_decrypt(cipher: np.ndarray, key: dict | None = None) -> np.ndarray:
    key = key or {"x0": 0.123456789, "mu": 3.99, "perm_seed": 7}
    b = cipher.astype(np.int64).ravel()
    shape = cipher.shape
    n = b.size

    # invert backward diffusion: reverse(a) = diff(reverse(b))
    rb = b[::-1]
    ra = np.empty_like(rb)
    ra[0] = rb[0]
    ra[1:] = (rb[1:] - rb[:-1]) % 256
    a = ra[::-1]

    # invert forward diffusion
    u = np.empty_like(a)
    u[0] = a[0]
    u[1:] = (a[1:] - a[:-1]) % 256

    ks = _logistic_keystream(n, key["x0"], key["mu"])
    p = np.bitwise_xor(u.astype(np.uint8), ks)

    rng = np.random.default_rng(_key_seed(key))
    perm = rng.permutation(n)
    flat = np.empty(n, dtype=np.uint8)
    flat[perm] = p
    return flat.reshape(shape)


def aes_ctr_encrypt(img: np.ndarray, key16: bytes = b"0123456789abcdef",
                    nonce8: bytes = b"\x00" * 8) -> np.ndarray:
    """AES-128-CTR baseline. Requires `pip install pycryptodome`."""
    from Crypto.Cipher import AES
    from Crypto.Util import Counter
    arr = img.astype(np.uint8)
    ctr = Counter.new(64, prefix=nonce8, initial_value=0)
    enc = AES.new(key16, AES.MODE_CTR, counter=ctr).encrypt(arr.tobytes())
    return np.frombuffer(enc, dtype=np.uint8).reshape(arr.shape).copy()
