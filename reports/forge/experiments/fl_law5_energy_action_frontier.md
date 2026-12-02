<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 5.1/5.2 Probe: 25-Mode Convergence Rate, 64x64 Conv State Economy & Cohort-Keyed J-to-PASS (`fl_law5_energy_action_frontier`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5.1](../LAWS_HUB.md#law5_step) · [Law 5.2](../LAWS_HUB.md#law5_action) |
| **Edge Cases** | `energy-action-frontier` `convergence-rate-gate` `optimizer-state-bandwidth` `cohort-isolated-nvml` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law5_energy_action_frontier` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

First-class Law 5 physical work-efficiency anchor combining Arm A (25-mode 5x5 Gaussian grid gating quality AND first_pass_step_fraction <= 0.60) with Arm B (64x64x3 compact Conv2d DCGAN gating conv_opt_state_bytes_per_param <= 8.0) plus hardware-cohort-keyed NVML Joules-to-PASS gates.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,000 updates Arm A + 100 updates Arm B, cohort-keyed NVML profiles).

## Laws & Edge Cases Targeted

- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** ([Law 5.1 theory](../../../docs/four-laws.md#law-5--finite-action-physical-work-efficiency)) — Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** ([Law 5.2 theory](../../../docs/four-laws.md#law-5--finite-action-physical-work-efficiency)) — Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?
- **Edge-case tags:** `energy-action-frontier`, `convergence-rate-gate`, `optimizer-state-bandwidth`, `cohort-isolated-nvml`

## Common Failure Mode

Bloated multi-buffer optimizers or 6x-slow learning rates inflate total Joules-to-PASS even when they eventually pass, while cheap zero-yield baselines fail the 25-mode quality gate; heterogeneous GPUs are never pooled and emit UNCALIBRATED_COHORT if no matching hardware profile is declared.

## Visual Schematic

![Target and protocol schematic for fl_law5_energy_action_frontier](assets/fl_law5_energy_action_frontier.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law5_energy_action_frontier (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_grid25_and_conv64_energy, grid_modes=25, conv_image_size=64, conv_base_channels=32` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `25` |
| `hq` | `>=` | `0.9` |
| `mass_tv` | `<=` | `0.12` |
| `first_pass_step_fraction` | `<=` | `0.6` |
| `conv_opt_state_bytes_per_param` | `<=` | `8.0` |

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
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.100` | 1.60 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1054, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.000` | 1.79 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=8, final_min_margin=0, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.667` | 7.36 kJ | conv_opt_state_bytes_per_param=0, final_min_margin=-0.6667, finite_fraction=1, first_pass_step_fraction=1 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.667` | 2.53 kJ | conv_opt_state_bytes_per_param=5.462, final_min_margin=-0.4583, finite_fraction=1, first_pass_step_fraction=0.875 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law5_energy_action_frontier
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law5_energy_action_frontier.json](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law5_energy_action_frontier.json](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law5_energy_action_frontier.json](../../../configs/forge/task-documentation/fl_law5_energy_action_frontier.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
