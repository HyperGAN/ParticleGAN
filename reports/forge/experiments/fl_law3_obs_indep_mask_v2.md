<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery (`fl_law3_obs_indep_mask_v2`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.1](../LAWS_HUB.md#law3_obs) |
| **Edge Cases** | `independent-masks` `ambient-shrinkage-bias` `partial-observability` `full-gan-trainer` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_obs_indep_mask_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 3.1 partial-observability probe lifting 4 2D corner modes orthogonally into R^8 via a full-spark orthonormal matrix and exposing only independent 4-of-8 block masks M1 perp M2 (p=0.50) through the full unmodified GANTrainer with zero dropped transport or conditional-fiber hijacking.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=128, supersedes `fl_law5a_masked_obs_recovery`).

## Laws & Edge Cases Targeted

- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** ([Law 3.1 theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `independent-masks`, `ambient-shrinkage-bias`, `partial-observability`, `full-gan-trainer`

## Common Failure Mode

Under independent masks M1 perp M2, naive ambient Euclidean matching drives the optimum to X* = 0.50 E[Y] (center_shrinkage_err ~ 0.50, var_ratio ~ 0.25), while routing binary masks into continuous conditional fiber models collapses mode recovery.

## Visual Schematic

![Target and protocol schematic for fl_law3_obs_indep_mask_v2](assets/fl_law3_obs_indep_mask_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=4)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_obs_indep_mask_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=observation_mask_mlp_gan, hidden=64, layers=2, out_dim=8, critic_in_dim=16, obs_prob=0.5` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `4` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `off_plane_rms` | `<=` | `0.08` |
| `var_ratio_err` | `<=` | `0.2` |
| `center_shrinkage_err` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law3_obs_indep_mask_v2
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/task-documentation/fl_law3_obs_indep_mask_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
