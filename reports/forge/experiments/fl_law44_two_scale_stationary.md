<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence (`fl_law44_two_scale_stationary`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) |
| **Edge Cases** | `extreme-scale-1e-5x` `extreme-scale-1e4x` `scale-equivariance` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law44_two_scale_stationary` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law44_highd_sparse_prior_and_shock: executes two completely independent stationary 2D 4-mode GAN runs at fixed coordinate scales s = 1e-5 and s = 1e4 (1e9x ratio) under one unchanged global recipe with zero shocks or rotations.

> [!NOTE]
> **Protocol notes:** Tier-4 stretch & Four Laws Adherence Law 4 probe (800 stationary updates per independent scale arm, zero mid-run shifts).

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** ([Law 4.2 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `extreme-scale-1e-5x`, `extreme-scale-1e4x`, `scale-equivariance`

## Common Failure Mode

Absolute step-size or gradient-penalty floors freeze training at s = 1e-5, while unnormalized Lipschitz penalties or unscaled critic logits blow up or saturate at s = 1e4.

## Visual Schematic

![Target and protocol schematic for fl_law44_two_scale_stationary](assets/fl_law44_two_scale_stationary.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=128, z=4)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law44_two_scale_stationary (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=scaled_output_mlp, discriminator_family=simple_mlp, hidden=64, layers=2, out_dim=2, fourier=0, low_scale=1e-05, high_scale=10000.0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `low_modes` | `==` | `4` |
| `low_hq` | `>=` | `0.85` |
| `low_sw1` | `<=` | `0.25` |
| `low_mass_tv` | `<=` | `0.15` |
| `high_modes` | `==` | `4` |
| `high_hq` | `>=` | `0.85` |
| `high_sw1` | `<=` | `0.25` |
| `high_mass_tv` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law44_two_scale_stationary.gif) |
| **Unified** | `unified-v15` | **PASS** | recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v15/fl_law44_two_scale_stationary.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law44_two_scale_stationary requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `BLOCKED` | fl_law44_two_scale_stationary: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | **FAIL** | failed fl_law44_two_scale_stationary thresholds: low_hq >= 0.85, high_modes == 4, high_hq | [WFR-Core](../families/wfr_core.md#cohort-cuda-42a130a78fc3) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law44_two_scale_stationary.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `f9361991` | **PASS** | `+0.000` | 1.28 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.03739, finite_fraction=1, high_hq=0.9937, high_mass_tv=0.01611 | [92cb9860e9404257afd137a03f8272ad.json](../technique-receipts/92cb9860e9404257afd137a03f8272ad.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 2.03 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.007413, finite_fraction=1, high_hq=0.9995, high_mass_tv=0.005859 | [82811fcbcc634e15abffa282dc959a17.json](../technique-receipts/82811fcbcc634e15abffa282dc959a17.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.617` | 2.65 kJ | diag_scale_sw1_abs_diff=0.2008, final_min_margin=-0.6174, finite_fraction=1, high_hq=0.3252 | [3bf0f7f509244c9e9befe906897e61a5.json](../technique-receipts/3bf0f7f509244c9e9befe906897e61a5.json) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks fl_law44_two_scale_stationary
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law44_two_scale_stationary.json](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law44_two_scale_stationary.json](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law44_two_scale_stationary.json](../../../configs/forge/task-documentation/fl_law44_two_scale_stationary.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
