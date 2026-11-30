<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation (`fl_law2_dissip_codim1_v2`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.2](../LAWS_HUB.md#law2_dissip) · [Law 4.3](../LAWS_HUB.md#law4_game) |
| **Edge Cases** | `codimension-1-manifold` `mean-canceling-orbit` `dead-critic-loophole` `logit-gauge-drift` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law2_dissip_codim1_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 2.2 falsification probe on a zero-thickness 2D circle (R=1.5) with smooth SiLU G+D: replaces mean-canceling radial diagnostics with tail normal RMS, 4-quadrant harmonic peak-to-peak excursion, whitened critic slope p99/median bounds, and critic logit gauge centering.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=128, supersedes legacy `fl_law2_pure_adversarial_codim1`).

## Laws & Edge Cases Targeted

- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** ([Law 2.2 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** ([Law 4.3 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `codimension-1-manifold`, `mean-canceling-orbit`, `dead-critic-loophole`, `logit-gauge-drift`

## Common Failure Mode

Recipes with missing normal dissipation orbit around the circle (failing normal_rms_tail or normal_harmonic_ptp), while dead/vanishing critics previously passed legacy codim-1 probes by letting direct OT fit the circle with critic_whitened_slope_med near zero.

## Visual Schematic

![Target and protocol schematic for fl_law2_dissip_codim1_v2](assets/fl_law2_dissip_codim1_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: fl_law2_dissip_codim1_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=smooth_silu_mlp, hidden=64, layers=2, out_dim=2, in_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `normal_rms_tail` | `<=` | `0.06` |
| `normal_harmonic_ptp` | `<=` | `0.1` |
| `critic_whitened_slope_p99` | `<=` | `4.0` |
| `critic_whitened_slope_med` | `>=` | `0.001` |
| `critic_logit_gauge_abs` | `<=` | `1.0` |
| `manifold_mae` | `<=` | `0.06` |
| `manifold_coverage` | `>=` | `0.9375` |
| `angular_tv` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law2_dissip_codim1_v2
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_dissip_codim1_v2.json](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_dissip_codim1_v2.json](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_dissip_codim1_v2.json](../../../configs/forge/task-documentation/fl_law2_dissip_codim1_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
