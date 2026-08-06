"""Real-dataset loaders.

These expose the SAME (image_tensor, label) interface as the synthetic dataset,
so experiments switch with one config line. They expect the user to have
downloaded the datasets (licences required) into the path given in the config.
Frame extraction for video datasets (FF++, DFDC, Celeb-DF) is left to the
standard pre-processing step documented in the README; here we read a folder of
extracted face crops laid out as  root/{real,fake}/*.png .

NOTE: not exercised in the CI sanity run because the datasets are not shipped.
"""
from __future__ import annotations
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
except Exception:                                # pragma: no cover
    cv2 = None


class FolderForensicDataset(Dataset):
    """root/{class0_dir,class1_dir}/*.{png,jpg}. Generic for any two-class task."""
    def __init__(self, root, size=64, class_map=("real", "fake"),
                 exts=("png", "jpg", "jpeg"), n=None, seed=0):
        assert cv2 is not None, "install opencv-python to use real datasets"
        self.size = size
        per_class = {}
        for label, cname in enumerate(class_map):
            found = []
            for e in exts:
                found.extend(glob.glob(os.path.join(root, cname, f"*.{e}")))
            per_class[label] = sorted(found)
        if not any(per_class.values()):
            raise FileNotFoundError(
                f"No images under {root}/{{{','.join(class_map)}}}. "
                "Check the dataset path / extraction step in the README.")

        # Honour --n by taking a class-BALANCED subset, so a smaller run does not
        # silently skew the label ratio (the val split is already unstratified).
        self.items = []
        rng = np.random.default_rng(seed)
        cap = (n // len(per_class)) if n else None
        for label, files in per_class.items():
            rng.shuffle(files)
            for f in (files[:cap] if cap else files):
                self.items.append((f, label))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.size, self.size))
        x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(x), int(label)


DATASET_REGISTRY = {
    "faceforensics": dict(class_map=("real", "fake")),
    "dfdc": dict(class_map=("real", "fake")),
    "celebdf": dict(class_map=("real", "fake")),
    "wilddeepfake": dict(class_map=("real", "fake")),
    "forgerynet": dict(class_map=("real", "fake")),
}


class RealCoverForensicDataset(Dataset):
    """Stego / crypto tasks built on top of a REAL image corpus.

    The folder's own real/fake split is irrelevant here: what matters is that the
    pixels are genuine photographs rather than synthetic texture. Every image is
    used as a cover/plaintext, and label 1 is produced by applying the actual
    payload embedder or cipher to it — the same operators the synthetic generator
    uses, but on real content.

      stego  : 0 = untouched cover,      1 = LSB payload embedded
      crypto : 0 = untouched plaintext,  1 = chaotic-cipher output
    """

    def __init__(self, root, task="stego", size=64, n=None, seed=0,
                 class_map=("real", "fake"), exts=("png", "jpg", "jpeg")):
        assert task in ("stego", "crypto"), task
        assert cv2 is not None, "install opencv-python to use real datasets"
        from steganalysis.embed import lsb_embed
        from encryption_forensics.cipher import chaotic_encrypt

        paths = []
        for cname in class_map:
            for e in exts:
                paths.extend(glob.glob(os.path.join(root, cname, f"*.{e}")))
        if not paths:
            raise FileNotFoundError(f"No images under {root}/{{{','.join(class_map)}}}")
        paths.sort()
        rng = np.random.default_rng(seed)
        rng.shuffle(paths)
        if n:
            paths = paths[:n]

        self.X, self.y = [], []
        for i, p in enumerate(paths):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            u8 = cv2.resize(img, (size, size)).astype(np.uint8)
            label = i % 2                      # deterministic 50/50 balance
            if label:
                if task == "stego":
                    payload = rng.integers(0, 2, (size, size)).astype(np.uint8)
                    u8 = lsb_embed(u8, payload)
                else:
                    u8 = chaotic_encrypt(u8, {"x0": 0.1234 + 1e-4 * (i % 7),
                                              "mu": 3.99, "perm_seed": 7})
            self.X.append((u8.astype(np.float32) / 255.0).transpose(2, 0, 1))
            self.y.append(label)
        self.X = np.stack(self.X).astype(np.float32)
        self.y = np.array(self.y, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), int(self.y[i])


def build_dataset(cfg):
    """cfg: dict with keys source/task/root/size/n/seed."""
    if cfg["source"] == "synthetic":
        from .synthetic import SyntheticForensicDataset
        return SyntheticForensicDataset(task=cfg.get("task", "deepfake"),
                                        n=cfg.get("n", 512),
                                        size=cfg.get("size", 64),
                                        seed=cfg.get("seed", 0))
    kw = DATASET_REGISTRY.get(cfg["source"], {})
    task = cfg.get("task", "deepfake")
    # Only the deepfake task can read labels from the folder layout. Stego and
    # crypto need their positive class *constructed* from real covers, otherwise
    # they would silently train on deepfake labels.
    if task in ("stego", "crypto"):
        return RealCoverForensicDataset(cfg["root"], task=task,
                                        size=cfg.get("size", 64),
                                        n=cfg.get("n"), seed=cfg.get("seed", 0),
                                        **kw)
    return FolderForensicDataset(cfg["root"], size=cfg.get("size", 64),
                                 n=cfg.get("n"), seed=cfg.get("seed", 0), **kw)
