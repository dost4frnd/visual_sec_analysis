"""Deepfake/forgery detection pipeline convenience wrapper.

Thin orchestration over the shared backbone so the deepfake task has a single
entry point for train -> evaluate -> robustness -> cross-dataset, as required by
the deepfake module spec. Steganalysis and crypto reuse experiments.train with a
different --task.
"""
from __future__ import annotations
import torch

from experiments.train import train, evaluate
from experiments.robustness import evaluate_robustness
from data_generator.datasets import build_dataset


def run_deepfake(model="fusion", source="synthetic", root=None, epochs=5,
                 size=64, n=512, seed=1337, gan_augment=False, cross=None,
                 lr=1e-3):
    """Train then evaluate; optionally cross-dataset test on `cross` source.

    `lr` must be threaded through: the fusion/Mamba stacks diverge at the 1e-3
    default on real data and collapse to a single class, which makes the whole
    robustness sweep degenerate (no ROC-AUC is computable). Pass the same lr the
    benchmark selected for this model.
    """
    net, in_domain = train(model, task="deepfake", source=source, root=root,
                           epochs=epochs, size=size, n=n, seed=seed,
                           gan_augment=gan_augment, lr=lr)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = build_dataset(dict(source=source, task="deepfake", size=size, n=n,
                            seed=seed + 1, root=root))
    robustness = evaluate_robustness(net, ds, device=device)

    cross_res = None
    if cross is not None:
        cds = build_dataset(dict(source=cross, task="deepfake", size=size,
                                 n=n, seed=seed + 2, root=root))
        from torch.utils.data import DataLoader
        cross_res = evaluate(net, DataLoader(cds, 32), device)

    return {"in_domain": in_domain, "robustness": robustness,
            "cross_dataset": cross_res}
