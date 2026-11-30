<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.3a Probe: Drifting Outer-5% Conditional Fiber Tail Deconfounding (`fl_law3_cond_fiber_tail`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) |
| **Edge Cases** | `conditional-outer-tail` `sparse-stratum-budget` `analytical-chi2-tail-eval` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_cond_fiber_tail` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Standalone Law 3.3a conditional fiber probe on a 4-stratum drifting conditional Gaussian Y|(t,c) ~ N(A_t c, Sigma_t) with training batch B=64 (alpha*B/T = 0.8 < 1) and exact analytical memoryless chi2_2 outer-5% tail evaluation (512 contexts/stratum = 2,048 tail evaluations so exact oracles pass 24/24 seeds cleanly).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 1,000 updates, B=64, P=64, public_components; decoupled from BiGAN inversion).

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** ([Law 3.3a theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `conditional-outer-tail`, `sparse-stratum-budget`, `analytical-chi2-tail-eval`

## Common Failure Mode

Marginal-only or unwhitened conditional matching ignores stratum-specific linear drift A_t and fiber covariance Sigma_t in the outer-5% context tail, blowing up cond_tail_mean_err (> 0.18) or whitened eigenvalue ratios outside [0.60, 1.65].

## Visual Schematic

![Target and protocol schematic for fl_law3_cond_fiber_tail](assets/fl_law3_cond_fiber_tail.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=64, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_cond_fiber_tail (1000 steps, 5 sustained)"]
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
| Architecture | `family=cond_fiber_tail_mlp, hidden=64, layers=2, strata=4, cond_dim=2, out_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `cond_tail_mean_err` | `<=` | `0.45` |
| `cond_tail_eig_min` | `>=` | `0.55` |
| `cond_tail_eig_max` | `<=` | `1.55` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v4 --candidate unified-v12 --tasks fl_law3_cond_fiber_tail
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_cond_fiber_tail.json](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_cond_fiber_tail.json](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_cond_fiber_tail.json](../../../configs/forge/task-documentation/fl_law3_cond_fiber_tail.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
