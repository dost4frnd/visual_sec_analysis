"""Tokenisation ablation: does patch size cause the steganalysis gap?

The paper argues that patch-based backbones fail at steganalysis because the
stride-8 embedder averages each 8x8 block into one token, destroying the
per-pixel LSB perturbation that the CNN exploits. That is an explanation, not
evidence. This tests it directly by shrinking the patch and watching the AUC.

The prediction is monotonic: as patch -> 1 the embedder stops pooling and the
token model should approach the CNN's 0.994. If AUC is flat in patch, the
explanation is wrong and the gap is about the mixer after all.

Uses the Transformer-only baseline so the test isolates tokenisation: the Mamba
branch runs a sequential Python scan whose cost grows linearly in token count,
which would make patch=2 (1024 tokens) impractical without changing what is
being measured.

    python scripts/ablate_patch.py --task stego --patches 8 4 2

Resumable: each cell is written to results/patch_ablation.json as it finishes.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.seed import set_seed
from experiments.train import _loaders, evaluate
from data_generator.datasets import build_dataset
from models.baselines import build_model

STATE = os.path.join("results", "patch_ablation.json")


def _load():
    if os.path.isfile(STATE):
        with open(STATE) as f:
            return {(r["task"], r["model"], r["patch"], r.get("lr")): r
                    for r in json.load(f).get("runs", [])}
    return {}


def _save(done, meta):
    runs = sorted(done.values(),
                  key=lambda r: (r["task"], r["model"], -r["patch"], r.get("lr", 0)))
    with open(STATE, "w") as f:
        json.dump({**meta, "runs": runs}, f, indent=2)


def run_cell(model_name, task, patch, root, epochs, n, size, lr, seed, device):
    set_seed(seed)
    ds = build_dataset(dict(source="faceforensics", task=task, size=size, n=n,
                            seed=seed, root=root))
    tr, va = _loaders(ds, 32, seed=seed)
    net = build_model(model_name, num_classes=2, patch=patch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            out = net(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = lossf(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
    val = evaluate(net, va, device)
    ntok = (size // patch) ** 2
    val.update(task=task, model=model_name, patch=patch, tokens=ntok, lr=lr,
               params_M=round(sum(p.numel() for p in net.parameters()) / 1e6, 3))
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/sdbData/all_vis_sec/datasets/ffpp_faces")
    ap.add_argument("--task", default="stego")
    ap.add_argument("--model", default="transformer")
    ap.add_argument("--patches", type=int, nargs="+", default=[8, 4, 2])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--size", type=int, default=64)
    # Sweep lr per patch. Changing the patch changes the token count 16-fold,
    # which changes the optimisation problem, so a single shared lr would confound
    # tokenisation with optimiser sensitivity — the exact trap that inflated the
    # CNN's apparent lead threefold earlier in this project.
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4])
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = dict(task=a.task, model=a.model, epochs=a.epochs, n=a.n, size=a.size,
                lrs=a.lrs, seed=a.seed, device=device,
                root=os.path.abspath(a.root))
    done = _load()
    print("resuming: {} cell(s) already done".format(len(done)), flush=True)

    for patch in a.patches:
        ntok = (a.size // patch) ** 2
        for lr in a.lrs:
            key = (a.task, a.model, patch, lr)
            if key in done:
                print("  skip patch={} lr={:g} (auc {:.4f})".format(
                    patch, lr, done[key]["roc_auc"]), flush=True)
                continue
            print("\n=== {} / {} / patch={} ({} tokens) / lr={:g} ===".format(
                a.task, a.model, patch, ntok, lr), flush=True)
            val = run_cell(a.model, a.task, patch, a.root, a.epochs, a.n, a.size,
                           lr, a.seed, device)
            done[key] = val
            _save(done, meta)
            print("  -> auc={:.4f} acc={:.4f} params={}M".format(
                val["roc_auc"], val["accuracy"], val["params_M"]), flush=True)

    print("\n" + "=" * 62)
    print("{:>7}  {:>8}  {:>10}  {:>9}  {:>9}".format(
        "patch", "tokens", "best lr", "ROC-AUC", "params M"))
    for patch in sorted(a.patches, reverse=True):
        cells = [done[k] for k in done if k[2] == patch and k[0] == a.task]
        if not cells:
            continue
        b = max(cells, key=lambda r: r["roc_auc"])
        print("{:>7}  {:>8}  {:>10.0e}  {:>9.4f}  {:>9.3f}".format(
            patch, b["tokens"], b["lr"], b["roc_auc"], b["params_M"]))
    print("ABLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
