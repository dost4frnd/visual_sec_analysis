"""Run the full comparison grid and write publication CSV tables.

Produces results/summary.csv with one row per (task, model[, +GAN]) and the
ablation over backbone components. Designed so the paper's tables read straight
from the CSV.

    python -m experiments.benchmark --epochs 5 --n 512
"""
from __future__ import annotations
import argparse
import csv
import os
import shutil
import numpy as np

from experiments.train import train

MODELS = ["cnn", "transformer", "mamba", "fusion"]
TASKS = ["deepfake", "stego", "crypto"]


def _flat(m):
    """Flatten the nested provenance dict into scalar CSV columns."""
    m = dict(m)
    prov = m.pop("provenance", {}) or {}
    for k in ("source", "is_synthetic", "dataset_size", "n_train", "n_val",
              "epochs", "size", "device", "finished_utc", "root",
              "gan_trained"):
        if k in prov:
            m[f"prov_{k}"] = prov[k]
    # The selected learning rate lives in provenance, so rebuild_summary() can
    # recover it from metrics.json alone rather than only from a live sweep.
    m.setdefault("lr", prov.get("lr"))
    return m


def _best_over_lr(model, lrs, out_dir=None, **kw):
    """Train `model` at each lr and keep the run with the highest ROC-AUC.

    A single shared learning rate is not a fair comparison across mixers: at
    lr=1e-3 the CNN converges while the fusion/Mamba stacks diverge (their loss
    turns upward mid-training), so a fixed-lr grid measures optimiser sensitivity
    rather than representational capacity. Each model is therefore reported at its
    own best lr, and the winning lr is recorded in the CSV.
    """
    best, best_m, best_lr = None, None, None
    for lr in lrs:
        # each lr writes to its own dir, so the surviving metrics.json/model.pt
        # for this cell are the BEST run's, not merely the last one's
        sub = f"{out_dir}__lr{lr:g}" if out_dir else None
        tag = f"  [lr={lr:g}]"
        print(tag)
        _, m = train(model, lr=lr, out_dir=sub, **kw)
        score = m.get("roc_auc")
        score = -1.0 if score is None else float(score)
        print(f"{tag} -> acc={m.get('accuracy', float('nan')):.3f} auc={score:.3f}")
        if best is None or score > best:
            best, best_m, best_lr = score, m, lr

    if out_dir and best_lr is not None:
        src = f"{out_dir}__lr{best_lr:g}"
        os.makedirs(out_dir, exist_ok=True)
        for fn in ("metrics.json", "model.pt"):
            s = os.path.join(src, fn)
            if os.path.isfile(s):
                shutil.copyfile(s, os.path.join(out_dir, fn))
        for lr in lrs:                      # drop the per-lr scratch dirs
            shutil.rmtree(f"{out_dir}__lr{lr:g}", ignore_errors=True)

    best_m = dict(best_m)
    best_m["lr"] = best_lr
    best_m["lr_searched"] = " ".join(f"{x:g}" for x in lrs)
    return best_m


def _write_summary(rows, out="results"):
    keys = sorted({k for r in rows for k in r})
    path = os.path.join(out, "summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote", path)
    return path


def rebuild_summary(out="results"):
    """Regenerate summary.csv from the metrics.json files already on disk.

    Lets a subset of cells be re-run (e.g. only the GAN-augmented ones after
    retraining the generator) without leaving summary.csv disagreeing with the
    per-run metrics, which the audit's F gate checks.
    """
    import json
    rows = []
    for d in sorted(os.listdir(out)):
        p = os.path.join(out, d, "metrics.json")
        if not os.path.isfile(p) or "__lr" in d:
            continue
        with open(p) as f:
            m = json.load(f)
        prov = m.get("provenance") or {}
        gan = bool(prov.get("gan_augment"))
        rows.append(dict(task=prov.get("task"),
                         model=(prov.get("model", "") + "+GAN") if gan
                               else prov.get("model"),
                         gan=gan, **_flat(m)))
    order = {t: i for i, t in enumerate(TASKS)}
    rows.sort(key=lambda r: (order.get(r["task"], 9), r["gan"]))
    return _write_summary(rows, out)


def run_grid(epochs=5, n=512, size=64, seed=1337, tasks=None, out="results",
             source="synthetic", root=None, lrs=(1e-3,)):
    os.makedirs(out, exist_ok=True)
    rows = []
    tasks = tasks or TASKS
    lrs = tuple(lrs)
    for task in tasks:
        for model in MODELS:
            print(f"\n=== {task} / {model} ===")
            m = _best_over_lr(model, lrs, task=task, epochs=epochs, n=n,
                              size=size, seed=seed, source=source, root=root,
                              out_dir=os.path.join(out, f"{task}_{model}"))
            print(f"=== {task} / {model} best lr={m['lr']:g} auc={m.get('roc_auc')}")
            rows.append(dict(task=task, model=model, gan=False, **_flat(m)))
        # fusion + GAN augmentation (the required extra comparison)
        print(f"\n=== {task} / fusion+GAN ===")
        m = _best_over_lr("fusion", lrs, task=task, epochs=epochs, n=n, size=size,
                          seed=seed, gan_augment=True, source=source, root=root,
                          out_dir=os.path.join(out, f"{task}_fusion_gan"))
        rows.append(dict(task=task, model="fusion+GAN", gan=True, **_flat(m)))

    _write_summary(rows, out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--root", default=None)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3],
                    help="learning rates to sweep; each model is reported at "
                         "its own best (fair comparison across mixers)")
    ap.add_argument("--out", default="results",
                    help="output dir; point elsewhere to avoid touching results/")
    a = ap.parse_args()
    run_grid(a.epochs, a.n, a.size, a.seed, a.tasks, out=a.out,
             source=a.source, root=a.root, lrs=a.lrs)


if __name__ == "__main__":
    main()
