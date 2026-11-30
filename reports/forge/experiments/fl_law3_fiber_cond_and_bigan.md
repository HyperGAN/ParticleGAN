<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.3 Probe: Drifting Outer-5% Conditional Fibers & Continuous Joint BiGAN Inversion (`fl_law3_fiber_cond_and_bigan`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) · [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) |
| **Edge Cases** | `conditional-outer-tail` `sparse-stratum-budget` `continuous-bigan-inversion` `discrete-center-snapping` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_fiber_cond_and_bigan` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Audited paired twin closing the Law 3.3 fiber-identifiability gap: Arm A tests a 4-stratum drifting conditional Gaussian Y|(t,c) with outer-5% tail strata (alpha*B/T = 0.8 < 1), while Arm B tests a 4-mode continuous 2D joint BiGAN (G(z), E(x), D(x,z)) via public components.

> [!NOTE]
> **Protocol notes:** Legacy combined Aligned Laws v3 probe (`aligned-laws-v3`, upgraded to exact 512/stratum analytical tail sampling; split in `aligned-laws-v4` into `fl_law3_cond_fiber_tail` and `fl_law3_bigan_continuous_inv`).

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** ([Law 3.3a theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** ([Law 3.3b theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `conditional-outer-tail`, `sparse-stratum-budget`, `continuous-bigan-inversion`, `discrete-center-snapping`

## Common Failure Mode

Marginal-only matching ignores conditional fiber covariance (blowing up cond_tail_mean_err or tail eigenvalue ratios), while discrete codebook-snapping BiGAN encoders erase continuous intra-mode coordinates and fail bigan_recon_rmse <= 0.12.

## Visual Schematic

![Target and protocol schematic for fl_law3_fiber_cond_and_bigan](assets/fl_law3_fiber_cond_and_bigan.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=64, z=2)"] --> G["Generator G(z)"]
    X["Real Data x"] --> E["Encoder E(x)"]
    G --> D["Joint Critic D(x, z)"]
    E --> D
    X --> D
    D --> Gate["Gate: fl_law3_fiber_cond_and_bigan (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=64` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_cond_fiber_and_bigan, hidden=64, layers=2, strata=4, cond_dim=2, out_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `cond_tail_mean_err` | `<=` | `0.45` |
| `cond_tail_eig_min` | `>=` | `0.55` |
| `cond_tail_eig_max` | `<=` | `1.55` |
| `bigan_modes` | `==` | `4` |
| `bigan_hq` | `>=` | `0.88` |
| `bigan_recon_rmse` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law3_fiber_cond_and_bigan
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_fiber_cond_and_bigan.json](../../../configs/forge/task-documentation/fl_law3_fiber_cond_and_bigan.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
