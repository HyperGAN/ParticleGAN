<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Coupled player balance in early hostile-ring acquisition (`two_player_balance_windows`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.3](../LAWS_HUB.md#law4_game) *(isolates)* |
| **Direct tests** | [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) |
| **Theory Domains** | [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(isolates)* |
| **Edge Cases** | `reversed-player-capacity` `transport-only-generator` `frozen-player` `reversed-margin` `unequal-response` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `two_player_balance_windows` / `two_player_balance_windows` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `32` steps |

## What This Experiment Tests

Each critic update should increase the gap between real and generated scores. Each generator update should close it. Scoring both effects in logits gives them a common unit.

> [!NOTE]
> **Protocol notes:** Measure 32 live updates in both capacity orderings. Require signed work, work share and measurable dependence on the critic signal in every four-update window. This is an early acquisition diagnostic.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
  Declared gate metrics include `min_signed_work_per_update`, `min_signed_work_share`, `min_critic_influence_fraction`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Isolates` ([Law 4.3 theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Isolates` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Edge-case tags:** `reversed-player-capacity`, `transport-only-generator`, `frozen-player`, `reversed-margin`, `unequal-response`

## Common Failure Mode

A fixed critic or critic-independent generator can coexist with motion toward data. Unequal player responses or rapid reversals can conceal starvation when several updates are summed.

## Visual Schematic

![Target and protocol schematic for two_player_balance_windows](assets/two_player_balance_windows.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: two_player_balance_windows (32 steps, 8 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `32` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `fixed_initial_prior_and_target_feature_panels` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `rng_isolation` |
| Assigned Views | `coupled_player_balance` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_signed_work_per_update` | `>=` | `0.0001` |
| `min_signed_work_share` | `>=` | `0.1` |
| `min_critic_influence_fraction` | `>=` | `0.05` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-two_player_balance_windows) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../two-player-balance/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["two_player_balance_windows"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan t4-nash-v2 --study t4-nash-coupled-balance-v1
# Execute the declared study
python -m experiments.forge run t4-nash-v2 --study t4-nash-coupled-balance-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/two_player_balance_windows.json](../../../configs/forge/tasks/two_player_balance_windows.json)
- Reproduction study: [t4-nash-coupled-balance-v1](../../../configs/forge/studies/t4-nash-coupled-balance-v1.json)
- Source code: [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py)
- Source code: [benchmarks/toy_audit/two_player_balance.py](../../../benchmarks/toy_audit/two_player_balance.py)
- Source code: [experiments/forge/two_player_balance.py](../../../experiments/forge/two_player_balance.py)
- Source code: [experiments/forge/two_player_balance_grading.py](../../../experiments/forge/two_player_balance_grading.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/two_player_balance_windows.json](../../../configs/forge/tasks/two_player_balance_windows.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/two_player_balance_windows.json](../../../configs/forge/task-documentation/two_player_balance_windows.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/two_player_balance.py](../../../benchmarks/toy_audit/two_player_balance.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/two_player_balance.py](../../../experiments/forge/two_player_balance.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/two_player_balance_grading.py](../../../experiments/forge/two_player_balance_grading.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
