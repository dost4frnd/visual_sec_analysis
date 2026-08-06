# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

All commands require `PYTHONPATH` set to the repo root:

```bash
export PYTHONPATH=$PWD
```

```bash
# Install dependencies (CPU-only; no CUDA required)
pip install -r requirements.txt

# 1. Encryption forensics metrics -> results/encryption_report.csv
python -m encryption_forensics.run_analysis

# 2. Train a single model on one task
python -m experiments.train --model fusion --task deepfake --epochs 5 --n 512
# models: cnn | transformer | mamba | fusion
# tasks:  deepfake | stego | crypto

# 3. Full comparison grid (all models × tasks + GAN) -> results/summary.csv
python -m experiments.benchmark --epochs 5 --n 512

# 4. Generate all publication figures -> figures/
python scripts/make_figures.py

# 5. Everything at once (synthetic/CPU run)
bash scripts/run_all.sh           # honours $EPOCHS and $N env vars

# 6. Deepfake pipeline with robustness sweep
python -c "from deepfake_detection.pipeline import run_deepfake; import json; print(json.dumps(run_deepfake(epochs=5, n=512)['robustness'], indent=2))"

# 7. Materialise the synthetic tasks to disk as PNGs (optional; training is in-memory)
bash scripts/gen_data.sh          # -> datasets/<task>/{0,1}/*.png

# 8. Audit that the reported results actually came from a real run
python scripts/audit.py --skip-reproduce            # fast structural audit
python scripts/audit.py --require-real --min-samples 2000   # publication gate
```

`scripts/run_all.sh` is the full chain — results → figures → `paper/main.pdf` →
audit — and honours `EPOCHS`, `N`, `SIZE`, `SOURCE`, `ROOT`, `REQUIRE_REAL`,
`MIN_SAMPLES`. It fails the build if pdflatex fails or the audit finds a blocking
issue, so a green run means the PDF genuinely matches the results on disk.

**Long runs must be resumable.** The workstation reboots unpredictably — it killed
two multi-hour sweeps mid-flight in one session — and `/tmp` is wiped when it does.
Any sweep longer than a few minutes should write each finished cell to a JSON under
`results/` and skip completed cells on restart, so re-running it simply continues.
`scripts/_verify_stego_gan.py` and `scripts/ablate_patch.py` are the pattern to
copy; `datasets/ff_parallel.sh` does the same for downloads.

Two related traps: keep run logs in `logs/` rather than `/tmp` so a reboot doesn't
destroy the record, and note that `pgrep -f <script>` over SSH **matches its own
command line**, so it always reports the job alive. Check liveness with
`ps -eo cmd | grep "[p]ython -u scripts/..."` instead.

There is **no test suite, linter, or CI** in this repo. The de-facto smoke test is
a short synthetic run — use small values to keep it fast on CPU:

```bash
python -m experiments.train --model fusion --task deepfake --epochs 1 --n 64
```

**Don't read accuracy from a small smoke run.** The 70/30 split is a plain
`random_split` ([train.py:25-31](experiments/train.py#L25-L31)) with no
stratification, so at small `--n` the validation set skews hard — measured, at
`--n 32` it comes out 7/2 across the two classes, which makes accuracy and F1
meaningless while ROC-AUC still looks fine. Use a smoke run to check that the
pipeline *executes*; use `--n 512` or more before believing any number.

The pure-PyTorch selective scan is a sequential `for t in range(l)` loop, so it is
slow: expect ~50 s/epoch for the fusion model at 64×64 on CPU. When iterating,
lower `--n` / `--epochs` / `--size` rather than waiting on defaults. The full
`benchmark` grid is 15 training runs (4 models × 3 tasks + fusion+GAN per task).

## Architecture

The project is a **research scaffold** for an IEEE conference paper. The honest novelty is *integration + auditability + deployment framing* of a shared backbone across three visual-security tasks — not a new architecture primitive.

`docs/RESEARCH_DESIGN.md` is the design basis — read it before changing evaluation
code. It maps each contribution (C1–C4), research question (RQ1–RQ5) and hypothesis
(H1–H4) to a specific table or figure, and lists the anticipated reviewer
objections the code exists to answer. Two constraints follow from it that affect
how work here should be framed:

- **Synthetic numbers are for pipeline validation only.** Fusion hits ROC-AUC 1.0
  on the synthetic task because the injected signal is trivially separable. Never
  present synthetic results as scientific findings — those must come from the
  public datasets, which are not shipped and need a GPU.
- **The backbone is not claimed as novel**, and the encryption module is a
  statistical audit, not a cryptanalytic result. Don't strengthen these claims in
  code comments, docs, or `paper/main.tex`.

### Three tasks, one backbone

| Task | Label 0 | Label 1 | Forensic cue |
|------|---------|---------|--------------|
| `deepfake` | real | fake (GAN artefact) | periodic frequency grid |
| `stego` | cover | stego (LSB payload) | high-frequency energy |
| `crypto` | plain | cipher output | near-uniform histogram |

The **same** `VisualSecurityClassifier` backbone is used for all three; only the training data differs.

### Backbone: `models/backbone.py`

```
Input (RGB) → frequency_channels() → 5-ch concat
  → PatchEmbed (Conv2d, patch=8)
  → positional embedding
  → L × FusionBlock
       ├─ AttnBranch   (residual full-sequence nn.MultiheadAttention)
       ├─ MambaLayer   (selective state-space scan)
       ├─ learned scalar gate g: x = g·attn + (1-g)·mamba
       └─ + MLP(LayerNorm(x))            # gate is sigmoid(self.gate), init 0.5
  → LayerNorm → mean-pool → Linear head
  → (logits, {"tokens", "grid"})
```

Note the branch docstrings overstate two things — don't propagate them: `AttnBranch`
is **global** attention over all tokens, not windowed (there is no window
partitioning anywhere), and `predict_confidence` returns a raw softmax top-2 margin
with **no temperature fitted**, so "calibrated" means untuned softmax margin.

The **frequency stem** (`models/frequency.py`) reduces RGB to grayscale, then appends
two channels: a min-max-normalised log-magnitude FFT map (`dct2_torch` is named DCT
but is an `fft2`-based approximation — see its docstring) and an SRM-style 5×5
high-pass residual. These expose GAN grid artefacts and LSB high-frequency energy
directly to the patch embedder. `radial_spectrum` is a separate NumPy helper used
only by the figure script, not by the models.

The **Mamba block** (`models/mamba_block.py`) ships a pure-PyTorch reference selective scan so the repo runs on CPU without a CUDA build. Set `use_fast_kernel=True` and install `mamba-ssm` on a GPU workstation for real throughput.

**`use_fast_kernel` is not reachable from the CLI or `build_model`.** It is a
`MambaBlock.__init__` kwarg, but nothing threads it down: `MambaLayer(dim,
d_state=d_state)` in [backbone.py:47](models/backbone.py#L47) and
[baselines.py:72](models/baselines.py#L72) passes only `d_state`. Enabling the CUDA
kernel means editing those call sites (or adding the kwarg to the `MambaLayer`
chain) — not just flipping `use_fast_kernel: true` in the YAML, which is never
read. The same applies to `dim`/`depth`/`heads`/`use_frequency`.

Two conventions any new model or eval code must honour:

- **Models may return `(logits, aux_dict)` or bare `logits`.** Every call site
  unwraps with `out[0] if isinstance(out, tuple) else out` (see
  [train.py:40](experiments/train.py#L40), [robustness.py:56](experiments/robustness.py#L56)).
  Keep that pattern rather than assuming one shape.
- **`self.pos` is allocated lazily on the first forward pass**, when the token count
  becomes known, and re-allocated if it changes ([backbone.py:82-85](models/backbone.py#L82-L85),
  [baselines.py:28-31](models/baselines.py#L28-L31)). Two consequences, both
  confirmed by running it:
  - A checkpoint saved by `train()` **will not load into a freshly built model**:
    `load_state_dict` raises `Unexpected key(s) in state_dict: "backbone.pos"`.
    Run one forward at the same `--size` first, then load.
  - `train()` builds the optimizer before any forward
    ([train.py:56-57](experiments/train.py#L56-L57)), so `self.pos` is **not in
    the optimizer's param groups and is never updated** — positional embeddings
    stay frozen at their zero init for the whole run. That is current behaviour,
    not an intended design; treat it as a live bug if positional information
    matters to a change you are making.

### Baselines: `models/baselines.py`

`build_model(name, **kw)` returns one of:
- `CNNBaseline` — plain conv stack with the same frequency stem
- `TransformerBaseline` — attention-only blocks
- `MambaBaseline` — Mamba-only blocks
- `VisualSecurityClassifier` (fusion) — parallel attention+Mamba with gate

All share `PatchEmbed` + a linear head so the comparison isolates the mixer, not capacity.

### Data: `data_generator/`

`build_dataset(cfg)` dispatches on `cfg["source"]`:
- `"synthetic"` → `SyntheticForensicDataset`: zero-download, runs on CPU. Injects learnable signals (periodic GAN grid / LSB embed / chaotic cipher) so a sanity run produces non-trivial AUC.
- Any real dataset name → `FolderForensicDataset`: expects `root/{real,fake}/*.png` face crops. Needs `opencv-python`.

### Encryption forensics: `encryption_forensics/`

Standalone statistical audit module — not ML. Two ciphers:
1. `chaotic_encrypt` / `chaotic_decrypt` — permutation + logistic-map XOR + bidirectional modular diffusion. Pure NumPy, invertible.
2. `aes_ctr_encrypt` — AES-128-CTR, requires `pycryptodome` (optional).

Metrics (`metrics.py`): Shannon entropy, chi-square, adjacent-pixel correlation (H/V/D), NPCR, UACI, key sensitivity. All return plain floats; `run_analysis.py` dumps them to CSV.

### Steganalysis: `steganalysis/`

`embed.py` — `lsb_embed` / `lsb_extract` / `embedding_rate`, pure NumPy on
`HxWx3 uint8`. `lsb_embed` writes the payload into the chosen bitplane of **all
three channels**; `lsb_extract` reads it back from **channel 0 only**. Used both to
build the stego task and to render the "recovered secret" figure. `srnet_lite.py`
holds a compact SRNet-style steganalysis net (an alternative to the shared
backbone, not used by the benchmark grid).

Note the cross-module dependency: `data_generator/synthetic.py` imports
`steganalysis.embed.lsb_embed` and `encryption_forensics.cipher.chaotic_encrypt` to
generate labels, so changing either cipher/embed function changes the synthetic
task's difficulty and invalidates saved metrics.

### Explainability: `explainability/explain.py`

Four methods usable on any model:
- `saliency_map` — vanilla gradient w.r.t. input
- `grad_cam` — hooks the last Conv2d (or patch embed for token models)
- `attention_rollout` — roll up per-layer attention weights
- `decision_explanation_score` — scalar peakiness of saliency (higher = more localised/trustworthy)

Two wiring details:

- `attention_rollout(attn_list)` takes an **already-collected list of attention
  matrices**; it does not run the model. Attention weights only exist if you call
  the model with `collect_attn=True`, which makes each `FusionBlock` stash its map
  in `self.last_attn` ([backbone.py:60-61](models/backbone.py#L60-L61)). So the
  caller must forward with `collect_attn=True`, then gather
  `[b.last_attn for b in model.backbone.blocks]`. Only the fusion backbone stores
  them — `TransformerBaseline` accepts `collect_attn` but discards the weights
  ([baselines.py:63](models/baselines.py#L63)).
- `grad_cam` picks the **last** `nn.Conv2d` in `model.modules()`. On the token
  models the only Conv2d is the patch-embed projection, so the CAM comes out at
  patch-grid resolution and is upsampled by `np.kron` using **integer** division
  (`x.shape[2] // cam.shape[0]`). It returns a full-size map for all four models
  at the default `--size 64`; at a size that is not a whole multiple of the patch
  grid the kron factor truncates and the map comes back smaller than the input
  rather than erroring, so resize on the consumer side if you change `--size`.

### Robustness & GAN augmentation

`experiments/robustness.py` defines the `PERTURBATIONS` dict (`clean`, `jpeg40`,
`blur`, `noise`, `resize50`) — the "channel shift" story for the wireless framing.
These operate on **NumPy arrays one image at a time** (not batched tensors), and
`evaluate_robustness` defaults to `limit=200` images. Only
`deepfake_detection/pipeline.py` runs the sweep; `experiments.train` does not.

GAN augmentation (`--gan_augment`) appends `batch//4` generator samples labelled
`1`. `train()` loads `results/gan/generator.pt` if it exists and otherwise falls
back to an **untrained** generator with a printed warning.

**Train the generator before using the augmentation** — an untrained one is not a
scaffold you can report, it actively hurts:

```bash
python scripts/train_gan.py --root datasets/ffpp_faces --size 64 --epochs 80
```

The diagnostic that matters is `hardness_ratio` in `results/gan/gan_meta.json`:
the spectral distance from real to generated, divided by the real-to-manipulated
distance. A hard negative is only useful near the decision frontier, so the ratio
should be ≈1. Measured on FF++: **untrained 56×, trained 1.2×**. `Generator` must
be built with `out_res=64` for a 64×64 run — at the default `out_res=32` every
sample is bilinearly upsampled, which strips exactly the high-frequency
transposed-conv artefacts that make the negative informative.

Only the `gan_augment=True` cells depend on that checkpoint, so after retraining
the generator you can re-run just those three and call
`experiments.benchmark.rebuild_summary()` to regenerate `summary.csv` from every
`metrics.json` on disk, rather than repeating the whole 45-run grid.

### Experiment outputs

| File | Contents |
|------|----------|
| `results/<task>_<model>/metrics.json` | accuracy, precision, recall, f1, roc_auc, pr_auc, eer, far, frr, train_time_s, params_M |
| `results/<task>_<model>/model.pt` | `state_dict` — see the lazy-`pos` caveat before loading |
| `results/summary.csv` | full grid, one row per (task, model[, +GAN]); feeds paper tables directly |
| `results/encryption_report.csv` | per-image encryption metrics |
| `figures/*.png` | publication figures generated by `scripts/make_figures.py` |
| `results/patch_ablation.json` | patch-size ablation (`scripts/ablate_patch.py`) |
| `results/stego_gan_check.json` | seed check for the stego GAN gain (`scripts/_verify_stego_gan.py`) |
| `results/gan/generator.pt` + `gan_meta.json` | trained DCGAN and its hardness ratio |

Gate H traces tex numbers against **all five** result files, not just `summary.csv`.
A new side study that the manuscript quotes must be added to that list in
`scripts/audit.py` or its numbers will fail `H.trace`.

`classification_report` ([metrics_eval.py:17](experiments/metrics_eval.py#L17)) only
emits the score-based keys (`roc_auc`, `pr_auc`, `eer`, `far`, `frr`) when `scores`
is given **and the split contains both classes** — a single-class validation split
silently yields a shorter dict. `benchmark.py` unions keys across rows when writing
`summary.csv`, so missing keys become empty CSV cells rather than an error; don't
assume every row is fully populated when parsing it.

### Known results worth not re-deriving

- **Steganalysis: the CNN gets ROC-AUC 0.994, every token model sits at chance.**
  Verified not a leak (cover/stego are different source images; LSB-plane mean,
  brightness, HF energy, SRM residual and FFT mean are each individually at chance).
- **The patch embedder is *not* the cause.** The obvious explanation — stride-8
  pooling averaging away the per-pixel LSB perturbation — was tested with
  `scripts/ablate_patch.py` and **refuted**: at patch 8/4/2 (64/256/1024 tokens),
  each at its own best lr, the Transformer-only model scores 0.520/0.503/0.478. A
  16× finer patch does not close the gap. Don't reinstate the patch-averaging story.
  The current suspicion is per-token LayerNorm discarding amplitude information, but
  that is untested — treat it as a hypothesis.
- **GAN augmentation helps stego but is seed-sensitive**: +0.165/+0.082/+0.005 over
  three seeds (mean +0.084, spread wider than the mean). The 0.654 in Table I is the
  best of the three. It does *not* help forgery even with a trained generator.

### Fair model comparison: always sweep the learning rate

**Never compare the four mixers at a single shared `lr`.** Measured on real data:
at `lr=1e-3` the CNN converges (loss 0.68→0.43, AUC 0.782) while fusion *diverges*
— its loss turns upward after ~epoch 7 and it lands at 0.562. The same fusion model
reaches 0.675 at `lr=1e-4`. A fixed-lr grid therefore measures optimiser
sensitivity, not representational capacity, and inflated the CNN's apparent lead
threefold (0.22 AUC → 0.077 after tuning).

`run_grid(..., lrs=(...))` trains every cell at each lr and keeps the best by
validation ROC-AUC, recording `lr` and `lr_searched` in `summary.csv`:

```bash
python -m experiments.benchmark --lrs 1e-3 3e-4 1e-4 ...   # 45 runs, not 15
LRS="1e-3 3e-4 1e-4" bash scripts/run_all.sh               # same, via the chain
```

The tell-tale of a bad lr is a degenerate `f1` (0.000/0.001) next to a plausible
accuracy — single-class collapse, not an incapable model. Each lr trains into its
own `<cell>__lr<value>/` scratch dir and the winner is copied back over the cell,
so the surviving `model.pt` matches the reported metrics; a killed run leaves those
scratch dirs behind (gitignored).

### Auditing: `scripts/audit.py`

The verification layer for the claim "these numbers came from a real run." It is
adversarial by design — it assumes results may be stale, hand-edited, copied from
a smoke test, or synthetic, and tries to prove each. Nine gates, each PASS / FAIL
/ WARN / SKIP; exit 0 only if every enabled gate passes:

| Gate | Checks |
|------|--------|
| A provenance | every `metrics.json` has a provenance block and a `model.pt` beside it |
| B real data | runs used a real corpus, not `SyntheticForensicDataset` |
| C sample size | dataset/epoch counts above smoke thresholds; flags unstratified val skew |
| D plausibility | catches ROC-AUC 1.0 and single-class collapse |
| E reproducible | **retrains one cell** and diffs against the stored metrics |
| F CSV↔JSON | `summary.csv` agrees with each `metrics.json`, and is not older |
| G figures | every PDF-referenced figure is code-generated, fresh, and in sync |
| H tex numbers | every 3-dp number in tex tables traces to `summary.csv` or `encryption_report.csv` |
| I PDF | `main.pdf` newer than results, embeds images, no TODO, headline numbers present |

`--require-real` promotes the synthetic finding from WARN to FAIL; that is the
flag to use before submission. Gate E is the slow one (it retrains) — pass
`--skip-reproduce` for a fast structural check.

**The provenance block is what makes this possible.** `train()` writes a
`provenance` key into every `metrics.json` recording source, root, `is_synthetic`,
dataset/split sizes, epochs, seed, device, torch version and val label counts. It
is the audit's only evidence that a run happened — never hand-edit or strip it.
`benchmark.py` flattens selected fields into `prov_*` CSV columns, since a nested
dict cannot go into `summary.csv`.

Two related invariants worth preserving:

- `scripts/make_figures.py` catches per-figure exceptions so one failure doesn't
  abort the rest, but it now **collects failures and exits non-zero**. Without
  that, a figure that fails to regenerate leaves a stale PNG on disk that looks
  fresh. `fig_robustness` deliberately raises if `results/robustness.json` is
  absent rather than plotting placeholder numbers.
- Every paper figure is code-generated, including the architecture diagram
  (`fig_architecture`), so gate G's provenance check passes with no exceptions.
  Data-bearing figures that drift between `figures/` and `paper/figures/` are a
  hard FAIL. Keep it that way: a hand-edited figure re-opens that WARN.
- `fig_architecture` emits **both** `architecture.pdf` (what the manuscript
  includes — vector, sharp at any zoom, searchable text) and `architecture.png`
  (raster preview). Gate G greps `_save("...")` literals, so both names must
  appear as literal calls. Module rcParams set `pdf.fonttype: 42`, because
  matplotlib's default Type 3 fonts are rejected by IEEE PDF-eXpress.
- It is an absolute-coordinate schematic: boxes on a computed grid, arrows
  anchored to box edges via `_abox`/`_arr`, orthogonal routing only. Saved with
  `_save(..., tight=False)` since `tight_layout` fights a hand-placed axes.

### Configuration

`configs/default.yaml` documents all knobs and is the reference for defaults.
**Caveat:** `experiments/train.py` does not actually load a YAML file — its
`argparse` defaults are hardcoded and there is no `--config` flag despite the
module docstring advertising one. The YAML is documentation until someone wires it
up. Model hyperparameters under `model:` (`dim`, `depth`, `heads`, `d_state`,
`use_frequency`, `use_fast_kernel`) have **no CLI flags at all** — `train()` calls
`build_model(model, num_classes=2)`, so changing them means editing the call or
passing kwargs to `train()` from Python. The `eval.robustness` and
`train.weight_decay` fields are likewise not read.

Fixed seed default: 1337, applied via `experiments/seed.py`.

### Real-dataset workflow

`scripts/extract_faces.py` turns a real corpus into the `root/{real,fake}/*.png`
layout the loaders expect. Two modes, one output contract:

```bash
# FF++ videos -> face crops (shuffles videos, so all five manipulation methods
# are represented rather than whichever sorts first)
python scripts/extract_faces.py video \
    --real-dir datasets/ffpp/original_sequences \
    --fake-dir datasets/ffpp/manipulated_sequences \
    --out datasets/ffpp_faces --limit-per-class 8000 --frames-per-video 8 --size 128

# HuggingFace parquet corpus (ungated fallback; Hemg encodes 0=Fake, 1=Real,
# and its shards are sorted by class)
python scripts/extract_faces.py parquet --src /data/hemg_raw \
    --out /data/hemg_faces --limit-per-class 5000 --size 128
```

Face detection uses **YuNet** (`cv2.FaceDetectorYN`), not Haar: this env ships
OpenCV 5, which dropped `CascadeClassifier` from the default build. The model lives
at `/mnt/sdbData/all_vis_sec/models/yunet.onnx` (override with `$YUNET_MODEL`).
Fetch it from the `media.githubusercontent.com/media/...` LFS URL — the plain `raw`
URL returns a 131-byte pointer file.

Then run the whole chain against it:

```bash
SOURCE=faceforensics ROOT=datasets/ffpp_faces REQUIRE_REAL=1 MIN_SAMPLES=4000 \
  EPOCHS=15 N=8000 LRS="1e-3 3e-4 1e-4" bash scripts/run_all.sh
```

Cross-dataset test: pass `cross="celebdf"` to `run_deepfake()`.

**`FaceForensics.git` contains no data.** Cloning
`github.com/ondyari/FaceForensics` gives you tooling only — the 18 PNGs in it are
GUI icons. The corpus requires their Google form; the authors then email a
personalised `download.py`. That licensed script *is* present here as
`datasets/faceforensics_download_v4.py`, and the full c23 release is already on
disk (see below). Celeb-DF/DFDC and BOSSbase remain ungated-inaccessible.

**Downloading FF++ (already done; notes for a re-fetch).** Three traps, each of
which silently looks like "the server is down":

- **Only `--server EU2` works.** EU (`canis`) and CA (`falas`) refuse the
  connection outright; EU2 is `https://kaldir.vc.in.tum.de/faceforensics/v3`.
- **The proxy must be forced with `curl -x`.** Exporting `http_proxy` alone is not
  honoured for port 8100, and `urllib` — which the official script uses — just
  times out.
- The official script is serial, ~9 s/video ≈ 15 h for 6000 files.
  `datasets/ff_parallel.sh` does the same fetch 12-way parallel in ~1 h and is
  **resumable**: it skips existing non-empty files, so re-running it after an
  interruption (or a reboot) picks up where it left off.

On-disk state: `datasets/ffpp/` holds 6000 c23 videos (11 GB) — 1000 pristine plus
1000 each of Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter.
`datasets/ffpp_faces/` holds the derived 8000+8000 face crops (419 MB).

**Only the deepfake task reads labels from the folder.** `build_dataset` routes
`stego`/`crypto` to `RealCoverForensicDataset`, which ignores the real/fake split
and instead *constructs* the positive class by applying `lsb_embed` /
`chaotic_encrypt` to each real image. Without that routing those two tasks would
silently train on deepfake labels. Consequence: on a real corpus the crypto task
is still cipher-vs-plaintext and stego is still cover-vs-payload — what changes
versus `synthetic` is that the covers are genuine photographs.

### Deployment

`deployment/Dockerfile` builds a CPU image. Switch the base image for GPU. The paper draft is in `paper/main.tex` (IEEEtran); replace `\TODO{}` placeholders with numbers from `results/summary.csv`.

**Building the PDF needs a complete TeX install.** IEEEtran pulls Times (`ptmr7t`),
`cite`, `booktabs`, `multirow`, `xcolor`, the AMS packages, `8r.enc`, and Type1
outlines for Computer Modern and the AMS symbol fonts. A minimal distro TeX will
fail one font at a time (`Font cmsy8 at 600 not found`,
`file 8r.enc: cannot open encoding file`). Two things to know if you hit that:

- Missing `.sty`/`.tfm` files can be dropped into a private `~/texmf` tree from
  `mirror.ctan.org/systems/texlive/tlnet/archive/<pkg>.tar.xz` — no root needed.
  Some tarballs unpack under `texmf-dist/`, which kpathsea will not search; flatten
  it and run `mktexlsr ~/texmf`.
- A `.pfb` that `kpsewhich` finds can still fail to embed if it has no **font map**
  entry. Check with `grep "^cmsy8 " $(kpsewhich pdftex.map)`; the fix is enabling
  (or appending) `symbols.map`/`cmextra.map`/`latxfont.map`, not reinstalling.
