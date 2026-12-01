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

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v15` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-42a130a78fc3) | — |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.136` | 6.67 kJ (J-to-PASS) | final_min_margin=0.1356, finite_fraction=1, high_scale_hq=0.998, high_scale_modes=4 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.123` | 5.12 kJ (J-to-PASS) | final_min_margin=0.1232, finite_fraction=1, high_scale_hq=0.9937, high_scale_modes=4 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-1.602` | 7.14 kJ | final_min_margin=-1.243, finite_fraction=1, high_scale_hq=0.6719, high_scale_modes=4 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-33.143` | 9.42 kJ | final_min_margin=-25.12, finite_fraction=1, high_scale_hq=0.2041, high_scale_modes=1 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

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
