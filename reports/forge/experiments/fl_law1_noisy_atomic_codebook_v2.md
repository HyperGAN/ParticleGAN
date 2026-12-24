<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma) (`fl_law1_noisy_atomic_codebook_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Direct tests** | [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `noisy-atomic-codebook` `zipf-8to1-skew` `capacity-mismatch` `disconnected-support` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law1_noisy_atomic_codebook_v2` |
| **Prior** | `mog` (sigma=`0.01`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Calibrated v2 falsification probe for discrete-atomic support under sigma/Delta=0.02 Gaussian jitter and 8:1 Zipf weights, using P=160 particles and matched prior.sigma=0.010 <= target_sigma so well-behaved priors are geometrically feasible.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 diagnostic probe (1,600 updates, K=64 atoms, P=160, prior.sigma=0.010).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`resolve_noisy_discrete_atomic_support`](../capabilities/resolve_noisy_discrete_atomic_support.md) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
  Declared gate metrics include `atom_recall`, `mass_tv`, `rms_nearest_dist`, `outlier_rate`.

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`preserve_codebook_recovery_across_noise_scales`](../capabilities/preserve_codebook_recovery_across_noise_scales.md) — Codebook Recovery Across Noise Scales** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Preserve codebook coverage and mass fidelity as observation noise increases from zero through small positive fractions of the inter-atom separation on the same target codebook.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) · `Exercises` [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `noisy-atomic-codebook`, `zipf-8to1-skew`, `capacity-mismatch`, `disconnected-support`

## Common Failure Mode

Zero-radius atomic detectors miss 2%-jittered atoms while rigid 1-to-1 particle ledgers distort the 8:1 Zipf weights or leave high outlier rates.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Zero-radius atomic detectors miss 2%-jittered atoms while rigid 1-to-1 particle ledgers distort the 8:1 Zipf weights or leave high outlier rates.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law1_noisy_atomic_codebook_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law1_noisy_atomic_codebook_v2](assets/fl_law1_noisy_atomic_codebook_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.01, P=160, z=4)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law1_noisy_atomic_codebook_v2 (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.01`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=160` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=2, in_dim=2, fourier=3` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `atom_recall` | `>=` | `0.96` |
| `mass_tv` | `<=` | `0.15` |
| `rms_nearest_dist` | `<=` | `0.08` |
| `outlier_rate` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law1_noisy_atomic_codebook_v2 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law1_noisy_atomic_codebook_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law1_noisy_atomic_codebook_v2 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law1_noisy_atomic_codebook_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed atom_recall >= 0.96, rms_nearest_dist <= 0.08, outlier_rate <= 0.1 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law1_noisy_atomic_codebook_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law1_noisy_atomic_codebook_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law1_noisy_atomic_codebook_v2: clean/live scoring has no declared policy-control eviden | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law1_noisy_atomic_codebook_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law1_noisy_atomic_codebook_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law1_noisy_atomic_codebook_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.042` | 1.48 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [28597c4dd36346338c1a1338d2aa5f1a.json](../technique-receipts/28597c4dd36346338c1a1338d2aa5f1a.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.042` | 3.25 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [29a24b4968fd4d0abbd9bbe4b33dc4f8.json](../technique-receipts/29a24b4968fd4d0abbd9bbe4b33dc4f8.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.042` | 2.74 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [d7704c8b67a347eab7d6606c29de0a58.json](../technique-receipts/d7704c8b67a347eab7d6606c29de0a58.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.042` | 2.81 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [4ca370945fc84f529ed2ba70f74131d4.json](../technique-receipts/4ca370945fc84f529ed2ba70f74131d4.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.042` | 2.46 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [a0e5896aab134fc0b96abe9ca2db662a.json](../technique-receipts/a0e5896aab134fc0b96abe9ca2db662a.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.032` | 2.89 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [4dd4fd14d73e43dfbb8e4d0e2b932e9a.json](../technique-receipts/4dd4fd14d73e43dfbb8e4d0e2b932e9a.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.032` | 2.68 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [5341430d23604357a91f5e9fa0fa17b4.json](../technique-receipts/5341430d23604357a91f5e9fa0fa17b4.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.032` | 3.67 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, final_min_margin=0.04167, finite_fraction=1 | [9936ceaa8943446a8913b9bd5dc1968c.json](../technique-receipts/9936ceaa8943446a8913b9bd5dc1968c.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 2.20 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, finite_fraction=1, mass_tv=0.08458 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 2.75 kJ (J-to-PASS) | atom_recall=1, captured_atoms=64, finite_fraction=1, mass_tv=0.0763 | [1d3535275b8e4a6e9866281b938788e3.json](../technique-receipts/1d3535275b8e4a6e9866281b938788e3.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | `-0.572` | 1.06 kJ | atom_recall=0.9844, captured_atoms=63, finite_fraction=1, mass_tv=0.1026 | [9fd49244ef6440f9bb6d415ea99f0a74.json](../technique-receipts/9fd49244ef6440f9bb6d415ea99f0a74.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | `-0.757` | 2.47 kJ | atom_recall=0.9688, captured_atoms=62, finite_fraction=1, mass_tv=0.104 | [e598a6bcd3b84ffa984e540802788f0d.json](../technique-receipts/e598a6bcd3b84ffa984e540802788f0d.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **FAIL** | `-0.807` | 3.99 kJ | atom_recall=0.9688, captured_atoms=62, finite_fraction=1, mass_tv=0.1073 | [90594a1e6a474f368434e52bbd9f7b5d.json](../technique-receipts/90594a1e6a474f368434e52bbd9f7b5d.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **FAIL** | `-0.807` | 3.95 kJ | atom_recall=0.9688, captured_atoms=62, finite_fraction=1, mass_tv=0.1073 | [41013f2c9e244fd58865dae4543f3405.json](../technique-receipts/41013f2c9e244fd58865dae4543f3405.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-1.112` | 2.02 kJ | atom_recall=1, captured_atoms=64, final_min_margin=-0.9347, finite_fraction=1 | [f739df297e1d423b904a31b3eabbbbec.json](../technique-receipts/f739df297e1d423b904a31b3eabbbbec.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | `-1.502` | 3.54 kJ | atom_recall=0.9688, captured_atoms=62, finite_fraction=1, mass_tv=0.1149 | [546a21cc519c439ca24b37c1c34bbe6f.json](../technique-receipts/546a21cc519c439ca24b37c1c34bbe6f.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-1.532` | 3.29 kJ | atom_recall=0.9688, captured_atoms=62, final_min_margin=-0.891, finite_fraction=1 | [60e6a4303d37485f91f4b3e690e6110a.json](../technique-receipts/60e6a4303d37485f91f4b3e690e6110a.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `9489f972` | **FAIL** | `-2.314` | 3.50 kJ | atom_recall=1, captured_atoms=64, finite_fraction=1, mass_tv=0.1182 | [f42d7fd6ac5e48aaac06dbcb2abdf137.json](../technique-receipts/f42d7fd6ac5e48aaac06dbcb2abdf137.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | `-3.901` | 2.58 kJ | atom_recall=0.9844, captured_atoms=63, finite_fraction=1, mass_tv=0.1038 | [d50be52b4bac46b8881fa34bcedb898a.json](../technique-receipts/d50be52b4bac46b8881fa34bcedb898a.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `ded77922` | **FAIL** | `-5.965` | 3.96 kJ | atom_recall=0.5312, captured_atoms=34, finite_fraction=1, mass_tv=0.2798 | [8c8803a5dde7415393277cf5bb2ea37f.json](../technique-receipts/8c8803a5dde7415393277cf5bb2ea37f.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **FAIL** | `-6.305` | 4.99 kJ | atom_recall=0.4844, captured_atoms=31, finite_fraction=1, mass_tv=0.2489 | [a552fea40f284cbfba6dcad427ce65a4.json](../technique-receipts/a552fea40f284cbfba6dcad427ce65a4.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `557cc059` | **FAIL** | `-6.937` | 1.24 kJ | atom_recall=0.3906, captured_atoms=25, finite_fraction=1, mass_tv=0.392 | [96bfe8eb2b334c74b02dd32a98a6aae9.json](../technique-receipts/96bfe8eb2b334c74b02dd32a98a6aae9.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `f59ef687` | **FAIL** | `-7.173` | 1.39 kJ | atom_recall=0.3906, captured_atoms=25, finite_fraction=1, mass_tv=0.3493 | [b3a7654c696a4ac083bdc5798aabe603.json](../technique-receipts/b3a7654c696a4ac083bdc5798aabe603.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | `-11.004` | 1.11 kJ | atom_recall=0.4375, captured_atoms=28, finite_fraction=1, mass_tv=0.4077 | [130469e1098f41ff912874b36c6af8bd.json](../technique-receipts/130469e1098f41ff912874b36c6af8bd.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law1_noisy_atomic_codebook_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law1_noisy_atomic_codebook_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law1_noisy_atomic_codebook_v2.json](../../../configs/forge/task-documentation/fl_law1_noisy_atomic_codebook_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
