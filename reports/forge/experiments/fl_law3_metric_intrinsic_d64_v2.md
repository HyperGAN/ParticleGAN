<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance (`fl_law3_metric_intrinsic_d64_v2`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.2](../LAWS_HUB.md#law3_metric) |
| **Edge Cases** | `ambient-nuisance-62d` `multiscale-widths-4x` `unequal-mass-6to1` `distant-orphan-mode` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_metric_intrinsic_d64_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 3.2 intrinsic-metric probe embedding 5 multi-scale (4x width span) 6:1 unequal-mass modes (including a distant 8% orphan) via a Haar rotation into R^64 alongside 62D orthogonal Gaussian nuisance (sigma_nuis=0.05), eliminating the plain-MLP loophole of uniform 4-corner d=64 mixtures.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=256, supersedes `fl_law5b_intrinsic_subspace_d64`).

## Laws & Edge Cases Targeted

- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** ([Law 3.2 theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `ambient-nuisance-62d`, `multiscale-widths-4x`, `unequal-mass-6to1`, `distant-orphan-mode`

## Common Failure Mode

Ambient Euclidean horizons scale with sqrt(62)*sigma_nuis and wash out narrow multi-scale core widths and the distant 8% orphan mode, either collapsing intrinsic_core_eig_min or dropping orphan_recall.

## Visual Schematic

![Target and protocol schematic for fl_law3_metric_intrinsic_d64_v2](assets/fl_law3_metric_intrinsic_d64_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=8)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_metric_intrinsic_d64_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=64, in_dim=64, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `orphan_recall` | `>=` | `0.5` |
| `intrinsic_hq` | `>=` | `0.85` |
| `intrinsic_core_eig_min` | `>=` | `0.3` |
| `mass_tv` | `<=` | `0.14` |
| `nuisance_rms_ratio` | `>=` | `0.6` |
| `nuisance_rms_ratio` | `<=` | `1.5` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law3_metric_intrinsic_d64_v2
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/task-documentation/fl_law3_metric_intrinsic_d64_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
