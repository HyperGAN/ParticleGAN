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

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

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
