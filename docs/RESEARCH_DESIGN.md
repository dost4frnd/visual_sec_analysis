# Research Design

This is the design basis for the paper and the code. It is deliberately blunt
about what is and is not novel, so the methodology survives review.

## 1. Literature gap analysis

State-space models (Mamba) are already in the forensic literature, so the
backbone itself is not new:

- Face forgery: wavelet/Mamba models (e.g. WMamba) and many Vision-Mamba
  variants exist as of 2024-2025.
- Steganography/steganalysis: Mamba-based networks (e.g. invertible Mamba
  steganography) exist.
- Audio deepfake: interleaved Mamba/Transformer hybrids (XLSR-Mamba, Fake-Mamba,
  BiCrossMamba-ST) are established.

What is *not* well covered:

1. A **single shared backbone** evaluated across three visual-security tasks
   (forgery, steganalysis, encryption-randomness assessment) instead of three
   separate models.
2. A **built-in explainability layer** reported as a first-class result for all
   three tasks, including a scalar decision-explanation score.
3. A **channel-shift robustness** study (compression/blur/noise/resize) framed
   for defence wireless / edge deployment, with runtime and parameter budgets.

The honest novelty is *integration + auditability + deployment framing*, not a
new primitive. The paper must claim exactly that and nothing more.

## 2. Contributions (as claimed in the paper)

- C1: Gated Transformer--Mamba backbone with a frequency-aware stem, shared
  across forgery / steganalysis / crypto-randomness.
- C2: GAN hard-sample augmentation for unseen-generator robustness.
- C3: Unified explainability layer (attention rollout, Grad-CAM, saliency,
  radial frequency response) + decision-explanation score.
- C4: Reproducible evaluation: cross-dataset, channel-like perturbations, and
  standard encryption metrics, released as code.

## 3. Research questions

- RQ1: Does parallel attention+Mamba fusion beat single-mixer baselines of
  matched capacity on forgery detection?
- RQ2: Does the same backbone transfer to steganalysis and crypto-randomness
  assessment without architecture changes?
- RQ3: How much does GAN hard-sample augmentation help cross-dataset
  generalisation?
- RQ4: How gracefully does accuracy degrade under channel-like perturbations?
- RQ5: Do the explanations localise the actual forensic cue (frequency artefact,
  LSB region)?

## 4. Hypotheses

- H1: Fusion > {CNN, Transformer-only, Mamba-only} on ROC-AUC at matched params.
- H2: Frequency stem improves cross-dataset AUC over an RGB-only stem (ablation).
- H3: GAN augmentation reduces the cross-dataset AUC gap.
- H4: Decision-explanation score is higher on correct, high-confidence cases.

Each hypothesis maps to a specific table/figure produced by the code.

## 5. Threat model

- Asset: image/telemetry frames arriving at a trusted edge node over a wireless
  channel.
- Adversary goals: inject forged/synthetic frames; hide a covert payload; pass a
  weakly-encrypted image.
- Adversary capability: can re-compress / blur / add noise / resize in transit
  (grey-box channel). Cannot access the deployed model weights. We do not assume
  the attacker's generator or embedding key.
- Defender: white-box on the trusted node; runs detection + statistical audit.
- Out of scope: adaptive attacks that optimise against the deployed detector,
  full RF-link modelling, video temporal consistency, key recovery.

## 6. System assumptions

- Single high-end workstation/laptop; GPU optional (CPU reference scan provided).
- Public datasets are downloaded by the user under their licences.
- Fixed seeds; deterministic cuDNN where possible.
- The cipher is a realistic, reproducible permutation--diffusion scheme; the
  forensic module audits randomness, it does not certify security.

## 7. Architecture (Mermaid)

```mermaid
flowchart TD
    A[Input frame RGB] --> B[Frequency stem: DCT log-mag + SRM high-pass]
    A --> C[RGB channels]
    B --> D[Concat 5-channel input]
    C --> D
    D --> E[Patch embed + positional]
    E --> F[Fusion Block x L]
    subgraph Fusion Block
        F1[Windowed Self-Attention branch]
        F2[Selective State-Space Mamba branch]
        F1 --> G[Learned gate sigmoid g]
        F2 --> G
        G --> H[MLP + residual]
    end
    F --> I[Mean-pool token]
    I --> J{Task head}
    J --> K[Forgery logit + confidence]
    J --> L[Stego logit]
    J --> M[Crypto-artefact logit]
    F --> N[Explainability taps]
    N --> O[Attention rollout / Grad-CAM / saliency / freq response + DES]
    P[GAN hard-sample augmentation] -.fake samples.-> E
    Q[Encryption forensics: entropy/NPCR/UACI/corr/key-sens] -.analytic.-> M
```

## 8. Anticipated reviewer concerns and mitigations

- "The backbone is not novel." -> We do not claim it is; we claim shared-backbone
  integration + auditability + deployment robustness. Stated explicitly in intro
  and related work.
- "Three tasks feel stapled together." -> Same backbone, same training recipe,
  one ablation grid; we show transfer (RQ2) rather than three separate systems.
- "Encryption forensics is not ML." -> Correct; it is presented as a statistical
  audit module, with the classifier only detecting cipher-vs-plain as a sanity
  check. We do not overclaim a cryptanalytic result.
- "Channel shift is only simulated." -> Acknowledged in Limitations; perturbations
  are proxies, not an RF model.
- "Synthetic data inflates numbers." -> Synthetic is for pipeline validation only;
  scientific claims come from public datasets. Stated in Limitations and code.
- "Capacity confound." -> Baselines share patch-embed + head; we report params so
  the comparison isolates the mixer.
- "Reproducibility." -> Fixed seeds, released code, Docker, CSV outputs that feed
  the tables directly.
