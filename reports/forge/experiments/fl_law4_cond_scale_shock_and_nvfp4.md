<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization (`fl_law4_cond_scale_shock_and_nvfp4`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) |
| **Edge Cases** | `scale-span-7-decades` `scale-equivariance` `nvfp4-4bit-quantization` `mantissa-exponent-step` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_cond_scale_shock_and_nvfp4` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Calibrated paired twin testing Law 4.2 scale homogeneity and low-precision survivability: Arm A trains scale-matched ScaledOutputGenerator twins on 1e-4 vs 1e+3 4-mode targets (spanning 7 decades without cold-shrinkage init mismatch), while Arm B trains N(2, 0.5^2) under particlegan.low_precision NVFP4 E2M1 software emulation.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 800 updates, paired Arm A scale-matched 1e-4/1e+3 twins + Arm B NVFP4 EmulatedLinear).

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** ([Law 4.2 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `scale-span-7-decades`, `scale-equivariance`, `nvfp4-4bit-quantization`, `mantissa-exponent-step`

## Common Failure Mode

Unscaled eps floors or non-homogeneous gradient normalizers break parity across 7 orders of magnitude, while microscopic per-step updates stall below the 4-bit NVFP4 representable quantum grid.

## Visual Schematic

![Target and protocol schematic for fl_law4_cond_scale_shock_and_nvfp4](assets/fl_law4_cond_scale_shock_and_nvfp4.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=128, z=4)"] --> G["Generator G(z)"]
    G --> M["NVFP4 Software-Ref Quantization"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_cond_scale_shock_and_nvfp4 (800 steps, 5 sustained)"]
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
| Architecture | `family=paired_scaled_two_scale_and_nvfp4, low_scale=0.0001, high_scale=1000.0, nvfp4_format=nvfp4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `low_scale_modes` | `==` | `4` |
| `low_scale_hq` | `>=` | `0.85` |
| `high_scale_modes` | `==` | `4` |
| `high_scale_hq` | `>=` | `0.85` |
| `scale_sw1_parity` | `<=` | `0.08` |
| `nvfp4_ks` | `<=` | `0.08` |
| `nvfp4_std_ratio` | `>=` | `0.85` |
| `nvfp4_std_ratio` | `<=` | `1.2` |
| `nvfp4_mean_err` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law4_cond_scale_shock_and_nvfp4
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/task-documentation/fl_law4_cond_scale_shock_and_nvfp4.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
