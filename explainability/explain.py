"""Explainability utilities: attention maps, Grad-CAM, saliency, embeddings.

All return numpy arrays ready for the figure scripts. The decision-explanation
score quantifies how concentrated the saliency is (a peaky map = a localised,
trustworthy cue; a diffuse map = a less grounded decision).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def saliency_map(model, x, target=None):
    """Vanilla gradient saliency. x: (1,3,h,w)."""
    model.eval()
    x = x.clone().requires_grad_(True)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    if target is None:
        target = logits.argmax(1)
    score = logits.gather(1, target.view(-1, 1)).sum()
    model.zero_grad()
    score.backward()
    sal = x.grad.abs().amax(1)[0].cpu().numpy()
    return _norm(sal)


def grad_cam(model, x, target=None):
    """Grad-CAM on the last conv/patch feature map.

    Works on the CNN baseline (last conv) and on token models by reshaping
    tokens back to the patch grid. Hooks the first parameter-bearing 2-D feature.
    """
    model.eval()
    feats, grads = {}, {}

    # find a target module: last Conv2d if present, else the patch embed conv
    target_mod = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            target_mod = m
    h1 = target_mod.register_forward_hook(
        lambda m, i, o: feats.__setitem__("v", o))
    h2 = target_mod.register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("v", go[0]))

    x = x.clone()
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    if target is None:
        target = logits.argmax(1)
    model.zero_grad()
    logits.gather(1, target.view(-1, 1)).sum().backward()
    h1.remove(); h2.remove()

    A = feats["v"]                                  # (1,C,h,w)
    G = grads["v"]                                  # (1,C,h,w)
    w = G.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * A).sum(1))[0].detach().cpu().numpy()
    cam = np.kron(cam, np.ones((x.shape[2] // cam.shape[0],
                                x.shape[3] // cam.shape[1]))) \
        if cam.shape[0] < x.shape[2] else cam
    return _norm(cam)


def attention_rollout(attn_list):
    """Combine per-layer attention (list of (n,n)) into one token-importance map."""
    result = None
    for A in attn_list:
        A = A.detach().cpu().numpy()
        if A.ndim == 3:
            A = A.mean(0)
        A = A + np.eye(A.shape[0])
        A = A / A.sum(-1, keepdims=True)
        result = A if result is None else A @ result
    imp = result.mean(0)
    s = int(np.sqrt(imp.shape[0]))
    return _norm(imp[:s * s].reshape(s, s))


def decision_explanation_score(sal: np.ndarray) -> float:
    """Negative normalised entropy of the saliency map in [0,1]; higher=peakier."""
    p = sal.ravel() / (sal.sum() + 1e-9)
    p = p[p > 0]
    ent = -(p * np.log(p)).sum() / np.log(len(p) + 1e-9)
    return float(1.0 - ent)


def embed_tsne(features: np.ndarray, labels: np.ndarray, seed=0):
    from sklearn.manifold import TSNE
    n = len(features)
    perp = max(5, min(30, n // 4))
    emb = TSNE(n_components=2, perplexity=perp, random_state=seed,
               init="pca").fit_transform(features)
    return emb, labels


def _norm(a):
    a = a - a.min()
    return a / (a.max() + 1e-9)
