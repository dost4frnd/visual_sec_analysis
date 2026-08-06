"""Generate the publication figure set into figures/.

Each figure is wrapped in try/except so one failure does not abort the rest.
Static visual + statistical figures run in seconds; ROC/PR/confusion come from a
fast CNN fit so the script is self-contained. Heavy fusion-model figures are
produced from whatever checkpoint exists in results/.
"""
from __future__ import annotations
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data_generator.synthetic import SyntheticForensicDataset, _base_texture, _inject_gan_artefact
from steganalysis.embed import lsb_embed, lsb_extract
from encryption_forensics.cipher import chaotic_encrypt
from encryption_forensics import metrics as M
from models.frequency import radial_spectrum

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9,
                     # Type 3 is matplotlib's default and is rejected by IEEE
                     # PDF-eXpress; 42 embeds TrueType instead.
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def _save(name, tight=True, close=True, **kw):
    # tight=False for absolute-coordinate schematics, where tight_layout would
    # fight the hand-placed axes box. close=False to emit the same figure in a
    # second format before it is torn down.
    if tight:
        plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), **kw)
    if close:
        plt.close()
    print("  figures/" + name)


def fig_real_vs_fake():
    rng = np.random.default_rng(1)
    real = _base_texture(rng, 96); fake = _inject_gan_artefact(real, rng)
    fig, ax = plt.subplots(1, 3, figsize=(8, 3))
    ax[0].imshow(real); ax[0].set_title("Real"); 
    ax[1].imshow(fake); ax[1].set_title("Fake (artefact)")
    ax[2].imshow(np.abs(fake - real).mean(2), cmap="inferno"); ax[2].set_title("Residual")
    for a in ax: a.axis("off")
    _save("real_vs_fake.png")


def fig_cover_vs_stego():
    rng = np.random.default_rng(2)
    cover = (_base_texture(rng, 96) * 255).astype(np.uint8)
    payload = (np.indices((96, 96)).sum(0) % 2).astype(np.uint8)
    stego = lsb_embed(cover, payload)
    rec = lsb_extract(stego, (96, 96))
    fig, ax = plt.subplots(1, 4, figsize=(10, 3))
    ax[0].imshow(cover); ax[0].set_title("Cover")
    ax[1].imshow(stego); ax[1].set_title("Stego")
    ax[2].imshow((np.abs(stego.astype(int) - cover.astype(int)).sum(2) > 0),
                 cmap="gray"); ax[2].set_title("Changed LSBs")
    ax[3].imshow(rec, cmap="gray"); ax[3].set_title("Recovered secret")
    for a in ax: a.axis("off")
    _save("cover_vs_stego.png")


def fig_plain_vs_cipher():
    rng = np.random.default_rng(3)
    plain = (_base_texture(rng, 96) * 255).astype(np.uint8)
    cipher = chaotic_encrypt(plain)
    fig, ax = plt.subplots(2, 2, figsize=(7, 6))
    ax[0, 0].imshow(plain); ax[0, 0].set_title("Plaintext"); ax[0, 0].axis("off")
    ax[0, 1].imshow(cipher); ax[0, 1].set_title("Ciphertext"); ax[0, 1].axis("off")
    ax[1, 0].bar(range(256), M.histogram(plain[..., 0]), width=1); ax[1, 0].set_title("Plain hist")
    ax[1, 1].bar(range(256), M.histogram(cipher[..., 0]), width=1); ax[1, 1].set_title("Cipher hist")
    _save("plain_vs_cipher.png")


def fig_correlation():
    rng = np.random.default_rng(4)
    plain = (_base_texture(rng, 96) * 255).astype(np.uint8)
    cipher = chaotic_encrypt(plain)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for img, a, t in [(plain, ax[0], "Plain"), (cipher, ax[1], "Cipher")]:
        g = img[..., 0]
        a.scatter(g[:, :-1].ravel()[::7], g[:, 1:].ravel()[::7], s=1, alpha=0.3)
        r = M.adjacent_correlation(img, "horizontal")
        a.set_title(f"{t}  r={r:.3f}"); a.set_xlabel("p(x,y)"); a.set_ylabel("p(x+1,y)")
    _save("correlation.png")


def fig_entropy_npcr_uaci():
    rng = np.random.default_rng(5)
    ents, npcrs, uacis = [], [], []
    for i in range(8):
        p = (_base_texture(rng, 64) * 255).astype(np.uint8)
        c = chaotic_encrypt(p, {"x0": 0.12 + 1e-3 * i, "mu": 3.99, "perm_seed": 7})
        p2 = p.copy(); p2[0, 0, 0] ^= 1
        c2 = chaotic_encrypt(p2, {"x0": 0.12 + 1e-3 * i, "mu": 3.99, "perm_seed": 7})
        ents.append(M.shannon_entropy(c)); npcrs.append(M.npcr(c, c2)); uacis.append(M.uaci(c, c2))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    ax[0].bar(range(8), ents); ax[0].axhline(8, ls="--", c="r"); ax[0].set_title("Entropy (ideal 8)")
    ax[1].bar(range(8), npcrs); ax[1].axhline(99.6094, ls="--", c="r"); ax[1].set_title("NPCR %")
    ax[2].bar(range(8), uacis); ax[2].axhline(33.4635, ls="--", c="r"); ax[2].set_title("UACI %")
    _save("entropy_npcr_uaci.png")


def fig_radial_spectrum():
    rng = np.random.default_rng(6)
    real = _base_texture(rng, 128); fake = _inject_gan_artefact(real, rng)
    plt.figure(figsize=(5, 3))
    plt.plot(radial_spectrum((real * 255).astype(np.uint8)), label="real")
    plt.plot(radial_spectrum((fake * 255).astype(np.uint8)), label="fake")
    plt.xlabel("radial frequency"); plt.ylabel("log power"); plt.legend()
    plt.title("Azimuthal frequency response")
    _save("frequency_response.png")


def fig_gan_samples():
    """Why the hard negatives only work once the generator is trained.

    A hard negative is only useful if it sits near the real/fake frontier. This
    measures that directly: the azimuthal power spectrum of the samples against
    the spectrum of real and of genuinely manipulated crops. An untrained
    generator lands far outside the frontier and cannot inform the boundary;
    a trained one lands on it.
    """
    import torch
    from experiments.seed import set_seed
    from models.gan_aug import Generator, sample_hard
    from models.frequency import radial_spectrum
    from scripts.train_gan import _load_real, _spec

    root = os.environ.get("FIG_CORPUS",
                          "/mnt/sdbData/all_vis_sec/datasets/ffpp_faces")
    ck = os.path.join("results", "gan", "generator.pt")
    if not (os.path.isdir(root) and os.path.isfile(ck)):
        raise FileNotFoundError(
            "need a real corpus and results/gan/generator.pt; run "
            "scripts/train_gan.py first (refusing to plot untrained-only)")

    real, manip = _load_real(root, "real", 64, 256), _load_real(root, "fake", 64, 256)
    set_seed(1337)
    g_un = sample_hard(Generator(out_res=64), 256, out_size=64).numpy()
    G = Generator(out_res=64)
    G.load_state_dict(torch.load(ck, map_location="cpu"))
    g_tr = sample_hard(G, 256, out_size=64).numpy()

    s_r, s_m = _spec(real), _spec(manip)
    s_u, s_t = _spec(g_un), _spec(g_tr)
    d = lambda a, b: float(np.linalg.norm(a - b))
    d_m, d_u, d_t = d(s_r, s_m), d(s_r, s_u), d(s_r, s_t)
    # Prefer the distances recorded by scripts/train_gan.py so the figure, the
    # metadata and the manuscript quote one set of numbers. Recomputing here draws
    # different generator noise and lands a few hundredths away.
    import json as _json
    _meta = os.path.join("results", "gan", "gan_meta.json")
    if os.path.isfile(_meta):
        with open(_meta) as f:
            gm = _json.load(f)
        d_m = gm.get("spectral_dist_real_to_manipulated", d_m)
        d_t = gm.get("spectral_dist_real_to_generated", d_t)
        d_u = gm.get("spectral_dist_real_to_untrained", d_u)

    fig = plt.figure(figsize=(3.5, 3.9))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 2.5], hspace=0.28,
                          wspace=0.06, left=0.16, right=0.98, top=0.94, bottom=0.12)
    for r, (imgs, lab) in enumerate([(g_un, "untrained"), (g_tr, "trained")]):
        for c in range(4):
            a = fig.add_subplot(gs[r, c])
            a.imshow(np.clip(imgs[c].transpose(1, 2, 0), 0, 1))
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.5); sp.set_color("#8894A2")
            if c == 0:
                a.set_ylabel(lab, fontsize=7, rotation=90, labelpad=3)

    ax = fig.add_subplot(gs[2, :])
    f = np.linspace(0, 1, len(s_r))
    ax.plot(f, s_r, color="#1A2430", lw=1.4, label="real")
    ax.plot(f, s_m, color="#C0392B", lw=1.2, ls=(0, (4, 1.6)), label="manipulated")
    ax.plot(f, s_t, color="#2B6BA3", lw=1.2, label="GAN, trained")
    ax.plot(f, s_u, color="#8894A2", lw=1.2, ls=(0, (1.6, 1.6)),
            label="GAN, untrained")
    ax.set_xlabel("normalised spatial frequency", fontsize=7)
    ax.set_ylabel("log power", fontsize=7)
    ax.tick_params(labelsize=6.5, length=2.5)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=6.1, frameon=False, loc="upper right", handlelength=2.0,
              borderaxespad=0.2, labelspacing=0.28)
    # mid-right band: the curves have decayed below it and the legend sits above,
    # so this is the only region that stays clear at every corpus
    ax.text(0.44, 0.33,
            "spectral distance from real\n"
            f"manipulated {d_m:.2f}   ·   trained {d_t:.2f}\n"
            f"untrained {d_u:.1f}",
            transform=ax.transAxes, fontsize=5.9, color="#4A5765", va="bottom",
            linespacing=1.5)
    _save("gan_samples.png", tight=False, dpi=400, bbox_inches="tight",
          pad_inches=0.02)


def fig_explainability():
    from models.baselines import build_model
    from explainability.explain import saliency_map, grad_cam
    ds = SyntheticForensicDataset("deepfake", n=8, size=64, seed=0)
    x, _ = ds[1]; x = x[None]
    cnn = build_model("cnn")
    sal = saliency_map(cnn, x); cam = grad_cam(cnn, x)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3))
    ax[0].imshow(x[0].numpy().transpose(1, 2, 0)); ax[0].set_title("Input")
    ax[1].imshow(sal, cmap="hot"); ax[1].set_title("Saliency")
    ax[2].imshow(cam, cmap="jet"); ax[2].set_title("Grad-CAM")
    for a in ax: a.axis("off")
    _save("explainability.png")


def fig_roc_pr_cm_tsne():
    """Fast CNN fit -> ROC, PR, confusion, t-SNE on the embeddings."""
    from torch.utils.data import DataLoader, random_split
    from models.baselines import build_model
    from experiments.metrics_eval import curves
    from explainability.explain import embed_tsne
    from models.frequency import frequency_channels
    ds = SyntheticForensicDataset("deepfake", n=256, size=48, seed=0)
    n_val = 80; tr, va = random_split(ds, [len(ds) - n_val, n_val],
                                      generator=torch.Generator().manual_seed(0))
    net = build_model("cnn"); opt = torch.optim.Adam(net.parameters(), 2e-3)
    lossf = torch.nn.CrossEntropyLoss()
    for _ in range(8):
        net.train()
        for x, y in DataLoader(tr, 32, shuffle=True):
            out = net(x)[0]; loss = lossf(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); ys, sc, feats = [], [], []
    with torch.no_grad():
        for x, y in DataLoader(va, 32):
            logit = net(x)[0]; sc.extend(torch.softmax(logit, 1)[:, 1].numpy())
            xf = torch.cat([x, frequency_channels(x)], 1) if net.use_frequency else x
            feats.extend(net.net(xf).numpy())
            ys.extend(y.numpy())
    ys, sc = np.array(ys), np.array(sc)
    cv = curves(ys, sc)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].plot(*cv["roc"]); ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
    ax[1].plot(*cv["pr"]); ax[1].set_title("PR"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    im = ax[2].imshow(cv["cm"], cmap="Blues"); ax[2].set_title("Confusion"); 
    for (i, j), v in np.ndenumerate(cv["cm"]): ax[2].text(j, i, int(v), ha="center")
    _save("roc_pr_cm.png")
    try:
        emb, labs = embed_tsne(np.array(feats), ys)
        plt.figure(figsize=(4, 4))
        plt.scatter(emb[:, 0], emb[:, 1], c=labs, cmap="coolwarm", s=12)
        plt.title("t-SNE of embeddings"); _save("tsne.png")
    except Exception as e:
        print("  (t-SNE skipped:", e, ")")


def fig_robustness():
    """Accuracy / ROC-AUC under channel-like perturbations.

    Reads results/robustness.json (written by scripts/run_all.sh via
    deepfake_detection.pipeline). Raises if absent so the figure is never
    silently built from stale or invented numbers.
    """
    import json
    path = os.path.join("results", "robustness.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "results/robustness.json missing — run the deepfake pipeline first; "
            "refusing to plot placeholder numbers")
    with open(path) as f:
        rob = json.load(f)
    order = [k for k in ("clean", "jpeg40", "blur", "noise", "resize50") if k in rob]
    # classification_report omits roc_auc when the sweep saw a single class, which
    # happens when the model collapses. Plotting NaN would look like a real result.
    missing = [k for k in order if "roc_auc" not in rob[k]]
    if missing:
        raise ValueError(
            f"robustness.json has no roc_auc for {missing} — the model predicted a "
            "single class, so there is nothing meaningful to plot. Fix the model "
            "(or report the collapse) rather than emitting a NaN figure.")
    acc = [rob[k]["accuracy"] for k in order]
    auc = [rob[k]["roc_auc"] for k in order]
    x = np.arange(len(order)); w = 0.38
    plt.figure(figsize=(5.2, 3.1))
    plt.bar(x - w / 2, acc, w, label="Accuracy")
    plt.bar(x + w / 2, auc, w, label="ROC-AUC")
    plt.xticks(x, order, rotation=15); plt.ylim(0, 1.05)
    plt.ylabel("score"); plt.legend(loc="lower right", fontsize=8)
    plt.title("Robustness under channel-like perturbations")
    plt.grid(axis="y", alpha=.3)
    _save("robustness.png")


# --------------------------------------------------------------- architecture
# Light fills with dark edges and dark text. Fills differ in luminance as well as
# hue, so the figure stays readable in greyscale print, and colour is everywhere
# redundant with position + label rather than load-bearing.
_C_NEUT = ("#EDF1F5", "#55647A")
_C_FREQ = ("#D7E9E5", "#2C7A70")
_C_ATTN = ("#D2E1F2", "#2B6BA3")
_C_MAMB = ("#DFD6EC", "#674A91")
_C_GATE = ("#FBE5C6", "#BC781C")
_C_HEAD = ("#DBE7D5", "#48783D")
_INK = "#1A2430"
_RULE = "#9AA7B4"


def _abox(ax, x, y, w, h, title, sub=None, c=_C_NEUT, fs=7.0, subfs=6.0,
          tf=0.62, sf=0.27):
    """Rounded box on absolute coords; returns edge anchors for arrow routing.

    tf/sf are the title and subtitle heights as a fraction of the box; raise the
    gap between them when the subtitle runs to more than one line.
    """
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.45",
        linewidth=0.9, facecolor=c[0], edgecolor=c[1], zorder=2))
    cx = x + w / 2.0
    if sub:
        ax.text(cx, y + h * tf, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=_INK, zorder=3)
        ax.text(cx, y + h * sf, sub, ha="center", va="center",
                fontsize=subfs, color=_INK, zorder=3, linespacing=1.35)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=_INK, zorder=3)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2),
                t=(cx, y + h), b=(cx, y), cx=cx, cy=y + h / 2)


def _arr(ax, p0, p1, c=_INK, lw=0.95, ls="-", head=True):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=c,
                                linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=8, joinstyle="miter"))


def _panel(ax, x, y, w, h, label):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6",
        linewidth=0.8, facecolor="#FBFCFD", edgecolor=_RULE, zorder=1))
    ax.text(x + 0.9, y + h - 1.15, label, ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=_INK, zorder=3)


def fig_architecture():
    """Publication architecture diagram.

    Deliberately laid out on an explicit coordinate grid: every box position is
    computed, and arrows are anchored to box edges, so nothing can drift into an
    overlap. The detail views are separate labelled panels referenced from the
    pipeline rather than wired to it with long connectors, which is what made the
    previous hand-made version unreadable.
    """
    from matplotlib.lines import Line2D
    W, H = 100.0, 46.0
    fig, ax = plt.subplots(figsize=(7.16, 7.16 * H / W))
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    # ---- (a) pipeline -----------------------------------------------------
    n, bw, gap, x0, by, bh = 6, 13.2, 3.96, 0.7, 36.9, 7.2
    xs = [x0 + i * (bw + gap) for i in range(n)]
    spec = [
        ("Input", "RGB\n3×64×64", _C_NEUT),
        ("Frequency stem", "5×64×64\nsee (b)", _C_FREQ),
        ("Patch embed", "conv 8×8, d=128\n64 tokens + pos.", _C_NEUT),
        ("Fusion block", "×L = 4\nsee (c)", _C_GATE),
        ("Norm + pool", "LayerNorm\n→ 1×128", _C_NEUT),
        ("Task head", "linear → 2 logits\nsee (d)", _C_HEAD),
    ]
    # stacked shadow on the repeated block conveys "xL" without extra glyphs
    from matplotlib.patches import FancyBboxPatch
    for k in (2, 1):
        ax.add_patch(FancyBboxPatch(
            (xs[3] + 0.55 * k, by + 0.55 * k), bw, bh,
            boxstyle="round,pad=0,rounding_size=0.45", linewidth=0.8,
            facecolor="#FDF3E3", edgecolor=_C_GATE[1], alpha=0.85, zorder=1))
    anc = [_abox(ax, xs[i], by, bw, bh, t, s, c) for i, (t, s, c) in enumerate(spec)]
    for i in range(n - 1):
        _arr(ax, (xs[i] + bw + 0.45, by + bh / 2), (xs[i + 1] - 0.45, by + bh / 2))
    ax.text(0.7, 35.5,
            "1.56 M parameters   ·   patch 8×8   ·   64 tokens   ·   "
            "d = 128   ·   d_state = 16   ·   L = 4   ·   "
            "identical backbone for all three tasks",
            ha="left", va="center", fontsize=6.1, color="#4A5765", style="italic")
    ax.text(0.7, 45.2, "(a)  Shared backbone", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=_INK)

    py, ph = 1.4, 31.6
    _panel(ax, 0.7, py, 24.8, ph, "(b)  Frequency stem")
    _panel(ax, 28.4, py, 42.6, ph, "(c)  Fusion block")
    _panel(ax, 73.9, py, 25.8, ph, "(d)  Heads and explainability")
    # No connector rules between (a) and the detail panels: the "see (b/c/d)"
    # labels carry the cross-reference, and any line long enough to reach would
    # have to cross the parameter note.

    # ---- (b) frequency stem ----------------------------------------------
    rgb = _abox(ax, 5.6, 25.4, 19.2, 4.6, "RGB image", "3×H×W")
    fft = _abox(ax, 6.0, 16.4, 8.6, 5.0, "2-D FFT", "log-magnitude\n1 ch", _C_FREQ,
                fs=6.6, subfs=5.7)
    srm = _abox(ax, 16.2, 16.4, 8.6, 5.0, "SRM 5×5", "high-pass\n1 ch", _C_FREQ,
                fs=6.6, subfs=5.7)
    cat = _abox(ax, 5.6, 7.6, 19.2, 4.6, "Concatenate", "5×H×W", _C_FREQ)
    _arr(ax, (fft["cx"], rgb["b"][1] - 0.35), (fft["cx"], fft["t"][1] + 0.35))
    _arr(ax, (srm["cx"], rgb["b"][1] - 0.35), (srm["cx"], srm["t"][1] + 0.35))
    _arr(ax, (fft["cx"], fft["b"][1] - 0.35), (fft["cx"], cat["t"][1] + 0.35))
    _arr(ax, (srm["cx"], srm["b"][1] - 0.35), (srm["cx"], cat["t"][1] + 0.35))
    ax.add_line(Line2D([5.6, 3.3, 3.3], [27.7, 27.7, 9.9], color=_INK, lw=0.95,
                       solid_joinstyle="miter", zorder=4))
    _arr(ax, (3.3, 9.9), (5.25, 9.9))
    ax.text(4.9, 18.9, "3 RGB channels", rotation=90, ha="center", va="center",
            fontsize=5.6, color="#4A5765")
    ax.text(15.2, 4.6, "exposes GAN grid artefacts and\nLSB high-frequency energy",
            ha="center", va="center", fontsize=5.9, color="#4A5765",
            style="italic", linespacing=1.4)

    # ---- (c) fusion block -------------------------------------------------
    cxm = 49.7
    y_split, y_merge = 24.9, 15.6
    tin = _abox(ax, 38.7, 26.4, 22.0, 3.2, "tokens   B×64×128")
    att = _abox(ax, 30.4, 17.2, 18.4, 5.6, "Multi-head attention",
                "LayerNorm → 4 heads\nglobal over 64 tokens", _C_ATTN,
                fs=6.7, subfs=5.7)
    mam = _abox(ax, 50.9, 17.2, 18.4, 5.6, "Mamba SSM",
                "LayerNorm → selective\nscan, d_state = 16", _C_MAMB,
                fs=6.7, subfs=5.7)
    gate = _abox(ax, 33.4, 10.8, 32.6, 3.8, "Gated fusion",
                 "x = σ(g)·a + (1−σ(g))·m,   g learned scalar",
                 _C_GATE, fs=6.8, subfs=6.0)
    mlp = _abox(ax, 33.4, 5.9, 32.6, 3.6, "x + MLP(LayerNorm(x))",
                None, _C_NEUT, fs=6.8)
    tout = _abox(ax, 38.7, 2.0, 22.0, 2.4, "tokens′   B×64×128")
    # split: down, across, down — orthogonal only, so nothing crosses a label
    ax.add_line(Line2D([cxm, cxm], [26.4, y_split], color=_INK, lw=0.95, zorder=4))
    ax.add_line(Line2D([att["cx"], mam["cx"]], [y_split, y_split], color=_INK,
                       lw=0.95, zorder=4))
    for tgt in (att, mam):
        _arr(ax, (tgt["cx"], y_split), (tgt["cx"], 22.8))
        ax.add_line(Line2D([tgt["cx"], tgt["cx"]], [17.2, y_merge], color=_INK,
                           lw=0.95, zorder=4))
    ax.add_line(Line2D([att["cx"], mam["cx"]], [y_merge, y_merge], color=_INK,
                       lw=0.95, zorder=4))
    _arr(ax, (cxm, y_merge), (cxm, 14.6))
    _arr(ax, (cxm, 10.8), (cxm, 9.5))
    _arr(ax, (cxm, 5.9), (cxm, 4.4))

    # ---- (d) heads --------------------------------------------------------
    pooled = _abox(ax, 75.2, 25.4, 23.2, 4.6, "Pooled embedding", "1×128")
    heads = [("Forgery", "real / fake"), ("Steganalysis", "cover / stego"),
             ("Encryption", "plain / cipher")]
    hy = [19.6, 14.4, 9.2]
    bus = 78.0
    for (t, s), yy in zip(heads, hy):
        _abox(ax, 81.4, yy, 17.0, 4.2, t, s, _C_HEAD, fs=6.7, subfs=5.9)
        _arr(ax, (bus, yy + 2.1), (81.0, yy + 2.1))
    ax.add_line(Line2D([bus, bus], [25.4, hy[-1] + 2.1], color=_INK, lw=0.95,
                       zorder=4))
    _abox(ax, 75.2, 1.9, 23.2, 5.8, "Explainability",
          "Grad-CAM · saliency\nattention rollout · DES",
          _C_ATTN, fs=6.7, subfs=5.7, tf=0.73, sf=0.26)
    # dashed continuation of the same bus, straight down into the box top: the
    # explanations derive from the shared representation, not from a head
    # Dashed shaft, then a SOLID head: a dashed linestyle also stipples the
    # arrowhead outline, and the head needs ~1.6 data units of run to draw at
    # this mutation_scale — too short a segment renders it as a broken stub.
    ax.add_line(Line2D([bus, bus], [hy[-1] + 2.1, 9.4], color=_C_ATTN[1], lw=0.9,
                       ls=(0, (2.0, 1.8)), zorder=4))
    _arr(ax, (bus, 9.4), (bus, 7.7), c=_C_ATTN[1], lw=0.9)

    # Vector PDF is what the manuscript includes: it stays sharp at any zoom and
    # keeps the text selectable/searchable. The PNG is a raster preview for the
    # repo. Both names appear as literal _save() calls so the audit's figure
    # provenance gate can see them.
    _save("architecture.pdf", tight=False, close=False, bbox_inches="tight",
          pad_inches=0.02)
    _save("architecture.png", tight=False, dpi=400, bbox_inches="tight",
          pad_inches=0.02)


def main():
    print("Generating figures ->")
    failed = []
    for fn in [fig_architecture,
               fig_real_vs_fake, fig_cover_vs_stego, fig_plain_vs_cipher,
               fig_correlation, fig_entropy_npcr_uaci, fig_radial_spectrum,
               fig_robustness,
               fig_gan_samples, fig_explainability, fig_roc_pr_cm_tsne]:
        try:
            fn()
        except Exception as e:
            print(f"  [skip] {fn.__name__}: {e}")
            failed.append(f"{fn.__name__}: {e}")
    if failed:
        # Exit non-zero so run_all.sh / the audit cannot mistake a stale PNG left
        # over from an earlier run for a freshly generated figure.
        print(f"\n{len(failed)} figure(s) FAILED to generate:")
        for f in failed:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
