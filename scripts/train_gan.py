"""Train the DCGAN used for hard-sample augmentation (contribution C2).

The augmentation is only meaningful if the generator actually produces
face-like images carrying generator artefacts. An untrained generator emits
low-frequency blobs that are trivially separable from real data, so they sit
nowhere near the real/fake decision boundary and the augmentation cannot help.
This script trains it on the pristine crops of the real corpus, so its samples
are synthetic faces — legitimately "fake", and carrying the transposed-conv
upsampling signature that forgery detectors key on.

    python scripts/train_gan.py --root datasets/ffpp_faces --epochs 60

Writes results/gan/generator.pt (+ provenance) and a spectral diagnostic that
reports how far the samples sit from real data relative to the real/manipulated
gap — the number that decides whether the negatives are useful at all.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.seed import set_seed          # noqa: E402
from models.gan_aug import Generator, Discriminator, sample_hard   # noqa: E402
from models.frequency import radial_spectrum   # noqa: E402


def _load_real(root, cls="real", size=64, limit=None, seed=1337):
    """Load up to `limit` crops. Subsampling is RANDOM, not the first N.

    extract_faces.py writes crops sequentially, several frames per source video,
    so `paths[:limit]` returns a contiguous block covering only limit/frames
    videos — e.g. the first 256 crops span ~32 of 1000 FF++ videos, all of the
    same few identities. That is fine as a picture but wrong as the reference
    distribution for the spectral diagnostic below.
    """
    import cv2
    paths = sorted(glob.glob(os.path.join(root, cls, "*.png")))
    if not paths:
        sys.exit(f"no images under {root}/{cls}")
    if limit and limit < len(paths):
        idx = np.random.default_rng(seed).choice(len(paths), limit, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    out = np.empty((len(paths), 3, size, size), dtype=np.float32)
    for i, p in enumerate(paths):
        im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (size, size)).astype(np.float32) / 255.0
        out[i] = im.transpose(2, 0, 1)
    return out


def _spec(batch, bins=48):
    """Mean azimuthal power spectrum of a (n,3,h,w) float batch in [0,1]."""
    return np.mean([radial_spectrum(x.transpose(1, 2, 0), bins=bins)
                    for x in batch], axis=0)


def train_gan(root, out_dir="results/gan", size=64, epochs=60, batch=128,
              lr=2e-4, z=100, seed=1337, limit=None, device=None):
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)

    real = _load_real(root, "real", size, limit)
    print(f"[gan] {len(real)} real crops at {size}×{size} on {device}")
    X = torch.from_numpy(real * 2.0 - 1.0)          # Tanh range

    G = Generator(z=z, out_res=size).to(device)
    D = Discriminator(in_res=size).to(device)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    n = len(X)
    fixed = torch.randn(16, z, 1, 1, device=device)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        dl = gl = 0.0
        nb = 0
        for i in range(0, n - batch + 1, batch):
            xb = X[perm[i:i + batch]].to(device)
            b = xb.size(0)
            # discriminator: real vs generated. One-sided label smoothing on the
            # real target is the standard DCGAN stabiliser.
            noise = torch.randn(b, z, 1, 1, device=device)
            fake = G(noise)
            d_real = D(xb)
            d_fake = D(fake.detach())
            lossD = (bce(d_real, torch.full_like(d_real, 0.9))
                     + bce(d_fake, torch.zeros_like(d_fake)))
            optD.zero_grad(); lossD.backward(); optD.step()
            # generator: non-saturating loss
            lossG = bce(D(fake), torch.ones_like(d_fake))
            optG.zero_grad(); lossG.backward(); optG.step()
            dl += lossD.item(); gl += lossG.item(); nb += 1
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  ep {ep+1:03d}  loss_D {dl/nb:.3f}  loss_G {gl/nb:.3f}")

    G.eval()
    ckpt = os.path.join(out_dir, "generator.pt")
    torch.save(G.state_dict(), ckpt)

    # Diagnostic: is the generator now near the real/fake frontier? Compare its
    # spectral distance from real against the real-vs-manipulated distance. Only
    # a ratio near or below 1 means the negatives are genuinely hard.
    with torch.no_grad():
        gen = sample_hard(G, 256, z=z, device=device, out_size=size).cpu().numpy()
    s_real = _spec(real[:256])
    s_gen = _spec(gen)
    try:
        manip = _load_real(root, "fake", size, 256)
        s_man = _spec(manip)
        d_man = float(np.linalg.norm(s_real - s_man))
    except SystemExit:
        d_man = float("nan")
    d_gen = float(np.linalg.norm(s_real - s_gen))
    ratio = d_gen / d_man if d_man and not np.isnan(d_man) else float("nan")

    meta = {
        "root": os.path.abspath(root), "size": size, "epochs": epochs,
        "batch": batch, "lr": lr, "z": z, "seed": seed, "device": str(device),
        "n_real": len(real), "train_time_s": round(time.time() - t0, 1),
        "spectral_dist_real_to_generated": round(d_gen, 3),
        "spectral_dist_real_to_manipulated": round(d_man, 3),
        "hardness_ratio": round(ratio, 3),
        "torch_version": torch.__version__,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "gan_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"[gan] saved -> {ckpt}")
    return G, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="corpus with real/ and fake/")
    ap.add_argument("--out", default="results/gan")
    ap.add_argument("--size", type=int, default=64, choices=(32, 64))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    train_gan(a.root, a.out, a.size, a.epochs, a.batch, a.lr,
              seed=a.seed, limit=a.limit)


if __name__ == "__main__":
    main()
