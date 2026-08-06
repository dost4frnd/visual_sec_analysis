"""Train a model on a forensic task.

Usage:
    python -m experiments.train --model fusion --task deepfake --epochs 5
    python -m experiments.train --config configs/default.yaml --model mamba

Writes results/<task>_<model>/metrics.json and a checkpoint. Runs on CPU
(synthetic data) or GPU (real data) unchanged.
"""
from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from experiments.seed import set_seed
from experiments.metrics_eval import classification_report
from data_generator.datasets import build_dataset
from models.baselines import build_model


def _loaders(ds, batch, val_frac=0.3, seed=0):
    n_val = int(len(ds) * val_frac)
    n_tr = len(ds) - n_val
    g = torch.Generator().manual_seed(seed)
    tr, va = random_split(ds, [n_tr, n_val], generator=g)
    return (DataLoader(tr, batch, shuffle=True),
            DataLoader(va, batch, shuffle=False))


def evaluate(model, loader, device):
    model.eval()
    ys, ps, sc = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x); logits = out[0] if isinstance(out, tuple) else out
            prob = torch.softmax(logits, 1)[:, 1].cpu().numpy()
            ps.extend(logits.argmax(1).cpu().numpy()); sc.extend(prob)
            ys.extend(y.numpy())
    return classification_report(np.array(ys), np.array(ps), np.array(sc))


def train(model, task="deepfake", source="synthetic", epochs=5, batch=32,
          lr=1e-3, size=64, n=512, seed=1337, device=None, out_dir=None,
          gan_augment=False, root=None, gan_ckpt=None):
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_dataset(dict(source=source, task=task, size=size, n=n, seed=seed,
                            root=root))
    tr, va = _loaders(ds, batch, seed=seed)

    net = build_model(model, num_classes=2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()

    gan = None
    if gan_augment:
        from models.gan_aug import Generator, sample_hard
        # An untrained generator emits low-frequency blobs that are trivially
        # separable, so they land nowhere near the real/fake boundary and the
        # augmentation cannot help. Load a trained one when available
        # (scripts/train_gan.py); fall back only for a smoke run.
        gan = Generator(out_res=size if size in (32, 64) else 32).to(device)
        ckpt = gan_ckpt or os.path.join("results", "gan", "generator.pt")
        if os.path.isfile(ckpt):
            gan.load_state_dict(torch.load(ckpt, map_location=device))
            gan_source = os.path.abspath(ckpt)
        else:
            gan_source = None
            print(f"WARNING: no GAN checkpoint at {ckpt}; using an UNTRAINED "
                  "generator, whose samples are not useful hard negatives")

    t0 = time.time()
    for ep in range(epochs):
        net.train(); running = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            if gan is not None:
                hard = sample_hard(gan, x.size(0) // 4 or 1, device=device,
                                   out_size=size)
                x = torch.cat([x, hard], 0)
                y = torch.cat([y, torch.ones(hard.size(0), dtype=torch.long,
                                             device=device)], 0)
            out = net(x); logits = out[0] if isinstance(out, tuple) else out
            loss = lossf(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()
        val = evaluate(net, va, device)
        print(f"ep {ep+1:02d} loss {running/len(tr):.4f} "
              f"acc {val['accuracy']:.3f} f1 {val['f1']:.3f} "
              f"auc {val.get('roc_auc', float('nan')):.3f}")
    val["train_time_s"] = round(time.time() - t0, 2)
    val["params_M"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 3)

    # Provenance: lets scripts/audit.py distinguish a real dataset run from a
    # synthetic/smoke run, and detect hand-edited metrics. Never edit by hand.
    n_train, n_val = len(tr.dataset), len(va.dataset)
    val["provenance"] = {
        "source": source,
        "task": task,
        "model": model,
        "root": os.path.abspath(root) if root else None,
        "is_synthetic": source == "synthetic",
        "dataset_size": len(ds),
        "n_train": n_train,
        "n_val": n_val,
        "epochs": epochs,
        "batch": batch,
        "lr": lr,
        "size": size,
        "seed": seed,
        "gan_augment": bool(gan_augment),
        "gan_ckpt": (gan_source if gan_augment else None),
        "gan_trained": bool(gan_augment and gan_source),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device": (torch.cuda.get_device_name(0)
                        if str(device).startswith("cuda") else None),
        "val_label_counts": np.bincount(
            np.array([int(ds[i][1]) for i in va.dataset.indices]),
            minlength=2).tolist() if hasattr(va.dataset, "indices") else None,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out_dir = out_dir or os.path.join("results", f"{task}_{model}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(net.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(val, f, indent=2)
    print("saved ->", out_dir, json.dumps(val, indent=2))
    return net, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fusion")
    ap.add_argument("--task", default="deepfake")
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--root", default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--gan_augment", action="store_true")
    a = ap.parse_args()
    train(a.model, a.task, a.source, a.epochs, a.batch, a.lr, a.size, a.n,
          a.seed, gan_augment=a.gan_augment, root=a.root)


if __name__ == "__main__":
    main()
