<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan (`fl_law3_metric_orphan_d32_v3`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.2](../LAWS_HUB.md#law3_metric) |
| **Edge Cases** | `high-d-32` `distant-orphan-mode` `multiscale-core-hierarchy` `horizon-screening` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_metric_orphan_d32_v3` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 3.2 non-local transport probe in Haar-rotated R^32 with 4 multi-scale core modes (sigma in [0.05, 0.22]) and an 8% distant orphan at +7.5, gating Law 3.2 non-local transport and multi-scale core_scale_ratio_err cleanly without conflating Law 1.1 P=512 full-rank capacity.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=256, supersedes `fl_law3_highd_orphan_d32_v2`).

## Laws & Edge Cases Targeted

- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** ([Law 3.2 theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `high-d-32`, `distant-orphan-mode`, `multiscale-core-hierarchy`, `horizon-screening`

## Common Failure Mode

Short-horizon local coupling screens out the distant 8% orphan beyond the screening radius, while scale-blind horizons smear the 4.4x core width hierarchy (failing core_scale_ratio_err <= 0.45).

## Visual Schematic

![Target and protocol schematic for fl_law3_metric_orphan_d32_v3](assets/fl_law3_metric_orphan_d32_v3.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=32)"] --> G["Generator: 3L MLP (h=192)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_metric_orphan_d32_v3 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=32` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=192, layers=3, out_dim=32, in_dim=32, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `orphan_recall` | `>=` | `0.5` |
| `precision` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `core_scale_ratio_err` | `<=` | `0.45` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law3_metric_orphan_d32_v3
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_metric_orphan_d32_v3.json](../../../configs/forge/task-documentation/fl_law3_metric_orphan_d32_v3.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
