<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Pareto progress under opposing protected losses (`cap_pareto_conflict`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.3](../LAWS_HUB.md#law4_game) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`resolve_multi_objective_pareto_conflict`](../LAWS_HUB.md#cap-resolve_multi_objective_pareto_conflict) · **Exercises:** *(none)* |
| **Theory Domains** | [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(isolates)* |
| **Edge Cases** | `antiparallel-gradients` `scale-imbalance` `vanishing-displacement` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `cap_pareto_conflict` / `cap_pareto_conflict` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `8` steps |

## What This Experiment Tests

At cosine −0.98 the best unit step can make 0.10 of first-order progress on both loss normals. Compare the optimizer’s actual motion with this geometry and with finite loss decreases.

> [!NOTE]
> **Protocol notes:** Optimizer-component-only CPU diagnostic on two softplus outputs of a shared Linear(2,1). Score every update for both loss scales. Prior, data sampling and GAN training are outside its scope.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`resolve_multi_objective_pareto_conflict`](../LAWS_HUB.md#cap-resolve_multi_objective_pareto_conflict) — Multi-Objective Pareto Conflict Resolution** (`adversarial`) ([theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Co-optimize competing composite objectives simultaneously (such as autoencoder/VAE reconstruction or auxiliary chain losses paired with adversarial transport) without near-antiparallel gradient conflict stalling either objective.
  Declared gate metrics include `min_margin_fraction`, `min_finite_progress`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Isolates` ([Law 4.3 theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Isolates` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Edge-case tags:** `antiparallel-gradients`, `scale-imbalance`, `vanishing-displacement`

## Common Failure Mode

Optimizing only the larger loss can raise the other. A tiny step can have a perfect direction and negligible finite progress. At exact opposition strict progress is mathematically unavailable.

## Visual Schematic

![Target and protocol schematic for cap_pareto_conflict](assets/cap_pareto_conflict.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_pareto_conflict (8 steps, 8 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `8` steps |
| Batch Size | `host-declared` |
| Particles / Latent Dim | `P=host` / `z_dim=host` |
| Sampling Law | `learned_parameter_measurement` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `rng_isolation` |
| Assigned Views | `pareto_conflict` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_margin_fraction` | `>=` | `0.5` |
| `min_finite_progress` | `>=` | `0.0001` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

[Research readout and reproduction instructions](../pareto-conflict/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_pareto_conflict"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_pareto_conflict.json](../../../configs/forge/tasks/cap_pareto_conflict.json)
- Source code: [benchmarks/toy_audit/pareto_conflict.py](../../../benchmarks/toy_audit/pareto_conflict.py)
- Source code: [experiments/forge/pareto_conflict.py](../../../experiments/forge/pareto_conflict.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_pareto_conflict.json](../../../configs/forge/tasks/cap_pareto_conflict.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_pareto_conflict.json](../../../configs/forge/task-documentation/cap_pareto_conflict.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/pareto_conflict.py](../../../benchmarks/toy_audit/pareto_conflict.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/pareto_conflict.py](../../../experiments/forge/pareto_conflict.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
