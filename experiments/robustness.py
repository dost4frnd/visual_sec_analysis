"""Robustness / cross-domain evaluation under channel-like perturbations.

Applies JPEG compression, Gaussian blur, additive noise and down-up resizing to
the validation set and reports the accuracy drop -> the "channel shift" story for
the wireless framing.
"""
from __future__ import annotations
import io
import numpy as np
import torch
from PIL import Image


def _to_pil(x):  # x: (3,h,w) float [0,1]
    return Image.fromarray((x.transpose(1, 2, 0) * 255).astype(np.uint8))


def jpeg(x, q=40):
    buf = io.BytesIO(); _to_pil(x).save(buf, "JPEG", quality=q)
    img = np.asarray(Image.open(buf).convert("RGB")).astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)


def blur(x, k=3):
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(c, k / 3.0) for c in x])


def noise(x, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(x + rng.normal(0, sigma, x.shape), 0, 1).astype(np.float32)


def resize(x, scale=0.5):
    h, w = x.shape[1:]
    im = _to_pil(x).resize((int(w * scale), int(h * scale))).resize((w, h))
    return np.asarray(im.convert("RGB")).astype(np.float32).transpose(2, 0, 1) / 255.0


PERTURBATIONS = {"clean": lambda x: x, "jpeg40": lambda x: jpeg(x, 40),
                 "blur": lambda x: blur(x, 3), "noise": lambda x: noise(x, 0.05),
                 "resize50": lambda x: resize(x, 0.5)}


def _balanced_indices(dataset, limit, seed=0):
    """Class-balanced sample of `limit` indices.

    A plain range(limit) is wrong for folder-backed corpora: FolderForensicDataset
    appends class 0 then class 1, so the first N indices are entirely one class and
    every score-based metric (ROC-AUC, PR-AUC, EER) silently disappears from the
    report. Sample evenly from each class instead.
    """
    labels = getattr(dataset, "y", None)
    if labels is None:
        labels = [int(dataset[i][1]) for i in range(len(dataset))]
    labels = np.asarray(labels)

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = max(1, limit // len(classes))
    picked = []
    for c in classes:
        pool = np.flatnonzero(labels == c)
        rng.shuffle(pool)
        picked.extend(pool[:per].tolist())
    rng.shuffle(picked)
    return picked


def evaluate_robustness(model, dataset, device="cpu", limit=200, seed=0):
    from experiments.metrics_eval import classification_report
    model.eval()
    out = {}
    idxs = _balanced_indices(dataset, min(limit, len(dataset)), seed=seed)
    for name, fn in PERTURBATIONS.items():
        ys, ps, sc = [], [], []
        with torch.no_grad():
            for i in idxs:
                x, y = dataset[i]
                xp = torch.from_numpy(fn(x.numpy()).astype(np.float32))[None].to(device)
                o = model(xp); logits = o[0] if isinstance(o, tuple) else o
                sc.append(torch.softmax(logits, 1)[0, 1].item())
                ps.append(int(logits.argmax(1))); ys.append(int(y))
        out[name] = classification_report(np.array(ys), np.array(ps), np.array(sc))
    return out
