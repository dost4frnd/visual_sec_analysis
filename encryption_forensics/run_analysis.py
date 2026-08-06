"""Run the encryption-forensics suite over a set of images and dump a CSV.

    python -m encryption_forensics.run_analysis            # synthetic images
    python -m encryption_forensics.run_analysis --root imgs/

Computes entropy / chi-square / correlation / NPCR / UACI / key-sensitivity for
the chaotic cipher (and AES-CTR if pycryptodome is present).
"""
from __future__ import annotations
import argparse
import csv
import glob
import os
import numpy as np

from .cipher import chaotic_encrypt
from . import metrics as M


def _synthetic_images(k=8, size=128, seed=0):
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(k):
        low = rng.normal(0, 1, (8, 8, 3))
        img = np.kron(low, np.ones((size // 8, size // 8, 1)))
        img = (img - img.min()) / (np.ptp(img) + 1e-6)
        imgs.append((img * 255).astype(np.uint8))
    return imgs


def run(images, out="results/encryption_report.csv"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for i, p in enumerate(images):
        key = {"x0": 0.123 + 1e-3 * i, "mu": 3.99, "perm_seed": 7}
        c = chaotic_encrypt(p, key)
        p2 = p.copy(); p2.flat[len(p2.flat) // 2] ^= 1
        c2 = chaotic_encrypt(p2, key)
        rep = M.full_report(p, c)
        rep.update(npcr=M.npcr(c, c2), uaci=M.uaci(c, c2))
        keyb = dict(key); keyb["x0"] += 1e-9
        ks = M.key_sensitivity(p, chaotic_encrypt, key, keyb)
        rep.update(keysens_npcr=ks["npcr"], keysens_uaci=ks["uaci"], image=i)
        rows.append(rep)
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)
    means = {k: np.mean([r[k] for r in rows]) for k in keys if k != "image"}
    print("wrote", out)
    print("means:", {k: round(v, 4) for k, v in means.items()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    a = ap.parse_args()
    if a.root:
        import cv2
        imgs = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
                for f in glob.glob(os.path.join(a.root, "*"))[:32]]
    else:
        imgs = _synthetic_images()
    run(imgs)


if __name__ == "__main__":
    main()
