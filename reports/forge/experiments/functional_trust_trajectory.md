<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Bounded functional steps and eight-update impulse responses on a rare rail (`functional_trust_trajectory`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(isolates)* |
| **Direct tests** | [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) |
| **Theory Domains** | [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `stable-shear` `matched-terminal-functions` `rare-only-excursion` `underestimated-jvp` `oversized-step` `frozen-critic` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `functional_trust_trajectory` / `functional_trust_trajectory` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `10` steps |

## What This Experiment Tests

A small signed perturbation to a live network can grow for several updates even when one-step predictions are accurate. Fixed queries give directly comparable distances from the unperturbed trajectory.

> [!NOTE]
> **Protocol notes:** Two widths, six signed finite impulses and eight subsequent horizons use matched batches and RNGs. Both players move on the declared panels. The measured gains describe the specified bias directions and finite horizon.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.
  Declared gate metrics include `peak_impulse_gain`, `horizon_impulse_gain`, `peak_realized_rms`, `peak_realized_over_jvp`, `min_player_peak_motion`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Isolates` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Isolates` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `stable-shear`, `matched-terminal-functions`, `rare-only-excursion`, `underestimated-jvp`, `oversized-step`, `frozen-critic`

## Common Failure Mode

A matched terminal output hides temporary excursions. Averaging over the target hides a rare-region excursion. Scoring only the local JVP misses an accurately predicted large step.

## Visual Schematic

![Target and protocol schematic for functional_trust_trajectory](assets/functional_trust_trajectory.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: functional_trust_trajectory (10 steps, 1 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `10` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `fixed_initial_prior_and_target_feature_panels` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `functional_trust_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `peak_impulse_gain` | `<=` | `2.0` |
| `horizon_impulse_gain` | `<=` | `1.5` |
| `peak_realized_rms` | `<=` | `0.5` |
| `peak_realized_over_jvp` | `<=` | `2.0` |
| `min_player_peak_motion` | `>=` | `1e-06` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-functional_trust_trajectory) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../functional-trust/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["functional_trust_trajectory"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan bispf-optimized-v1 --study bispf-functional-trust-v1
# Execute the declared study
python -m experiments.forge run bispf-optimized-v1 --study bispf-functional-trust-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/functional_trust_trajectory.json](../../../configs/forge/tasks/functional_trust_trajectory.json)
- Reproduction study: [bispf-functional-trust-v1](../../../configs/forge/studies/bispf-functional-trust-v1.json)
- Source code: [experiments/forge/functional_trust_trajectory.py](../../../experiments/forge/functional_trust_trajectory.py)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [benchmarks/toy_audit/functional_trust_trajectory.py](../../../benchmarks/toy_audit/functional_trust_trajectory.py)
- Source code: [experiments/forge/functional_trust_contract.py](../../../experiments/forge/functional_trust_contract.py)
- Source code: [experiments/forge/functional_trust_grading.py](../../../experiments/forge/functional_trust_grading.py)
- Source code: [experiments/forge/operator_parity.py](../../../experiments/forge/operator_parity.py)
- Source code: [lib/toy_models.py](../../../lib/toy_models.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/functional_trust_trajectory.json](../../../configs/forge/tasks/functional_trust_trajectory.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/functional_trust_trajectory.json](../../../configs/forge/task-documentation/functional_trust_trajectory.json)
- **Read-only Python AST source:** [experiments/forge/functional_trust_trajectory.py](../../../experiments/forge/functional_trust_trajectory.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/functional_trust_trajectory.py](../../../benchmarks/toy_audit/functional_trust_trajectory.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/functional_trust_contract.py](../../../experiments/forge/functional_trust_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/functional_trust_grading.py](../../../experiments/forge/functional_trust_grading.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/operator_parity.py](../../../experiments/forge/operator_parity.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [lib/toy_models.py](../../../lib/toy_models.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
