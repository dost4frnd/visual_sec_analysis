# Explainable Visual Security Analytics for Defence Wireless Communications

A single, explainable Transformer--Mamba visual backbone for three
visual-security tasks: deepfake/forgery detection, image steganalysis, and
image-encryption randomness assessment. Built to run on one workstation and to
produce the figures/tables for an IEEE conference submission.

> Read `docs/RESEARCH_DESIGN.md` first. It states plainly what is novel
> (integration + auditability + deployment robustness) and what is not (the
> backbone). The paper claims only the former.

## What is verified vs. what needs your data/GPU

**Verified to run on CPU in this repo (no downloads):**
- Encryption forensics: cipher is lossless; cipher entropy ~7.996, NPCR ~99.7%,
  UACI ~33.8%, adjacent-pixel correlation ~0, key sensitivity ~99.6/33.5.
- All four models (CNN / Transformer / Mamba / fusion) do forward+backward on CPU.
- End-to-end training on the synthetic task (fusion reaches ROC-AUC 1.0 on the
  separable synthetic signal in a few epochs).
- Explainability (saliency, Grad-CAM, attention rollout, t-SNE, decision score).
- Figure generation: all figures in `figures/` are produced by
  `scripts/make_figures.py`.

**NOT run here (you provide these):**
- Real datasets (FaceForensics++, DFDC, Celeb-DF, WildDeepfake, ForgeryNet) need
  licences, downloads, frame/face extraction, and a GPU. The synthetic numbers
  are for **pipeline validation only**; all scientific claims in the paper must
  come from the public datasets.
- The optimised Mamba CUDA kernel (`mamba-ssm`) needs a CUDA build environment.
  The included pure-PyTorch selective scan is correct but slower (~50 s/epoch on
  CPU for the fusion model at 64x64).

## Install

```bash
pip install -r requirements.txt
# GPU (recommended for real datasets):
#   pip install mamba-ssm causal-conv1d   # then set model.use_fast_kernel: true
```

## Quick start

```bash
export PYTHONPATH=$PWD

# 1. Encryption forensics report -> results/encryption_report.csv
python -m encryption_forensics.run_analysis

# 2. Train one model on one task
python -m experiments.train --model fusion --task deepfake --epochs 5 --n 512

# 3. Full comparison grid (all models x tasks, +GAN) -> results/summary.csv
python -m experiments.benchmark --epochs 5 --n 512

# 4. Figures -> figures/
python scripts/make_figures.py

# Or everything at once:
bash scripts/run_all.sh
```

## Real datasets

Extract face crops into `root/real/*.png` and `root/fake/*.png`, then:

```bash
python -m experiments.train --model fusion --task deepfake \
    --source faceforensics --root /path/to/ffpp_crops --epochs 30
```

Cross-dataset test: train on one `--source`, evaluate via
`deepfake_detection.pipeline.run_deepfake(..., cross="celebdf")`.

## Project layout

```
data_generator/      synthetic generator + real-dataset loaders (same API)
models/              mamba_block, frequency stem, fusion backbone, baselines, GAN
steganalysis/        LSB embed/extract, SRNet-lite, classical SPAM features
encryption_forensics/ chaotic+AES ciphers, metrics, CSV runner
deepfake_detection/  pipeline wrapper (train->robustness->cross-dataset)
explainability/      saliency, Grad-CAM, attention rollout, t-SNE, DES
experiments/         seed, metrics, train, benchmark, robustness
explainability/, scripts/  make_figures, run_all.sh, gen_data.sh
deployment/          Dockerfile (CPU; switch base for GPU)
paper/               main.tex (IEEEtran), references.bib, figures/
docs/                RESEARCH_DESIGN.md
configs/             default.yaml
```

## Paper

`paper/main.tex` compiles on Overleaf (pdfLaTeX + bibtex). Put generated figures
in `paper/figures/` and replace the red `\TODO{}` placeholders with numbers from
`results/summary.csv`. **Verify every entry in `references.bib`** (especially
arXiv IDs) before submission.

## Reproducibility notes

Fixed seeds (`experiments/seed.py`, default 1337); deterministic cuDNN where
possible. CSV outputs feed the paper tables directly. Expected full-grid runtime
on CPU is long (use a GPU); the synthetic run exists so the pipeline is verifiable
without any download.

## A note on academic integrity

This repository is a research scaffold to accelerate your own work. The text in
`paper/main.tex` is a starting draft to revise into your own words and findings,
not a finished submission. Fill it with your real results, verify all citations,
and disclose AI assistance per your venue's policy.
```
