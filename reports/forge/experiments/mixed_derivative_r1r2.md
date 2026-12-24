<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Direction and magnitude of the live R1/R2 penalty gradient (`mixed_derivative_r1r2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.3](../LAWS_HUB.md#law2_deriv) *(isolates)* |
| **Direct tests** | [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `same-direction-gain-damage` `sign-reversal` `zero-gradient` `groupnorm-vit-critic` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `mixed_derivative` / `mixed_derivative_r1r2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `32` steps |

## What This Experiment Tests

Compare every parameter derivative of the public R1/R2 training scalar with the mathematical reference at the same weights and real/fake inputs. A cosine alone stays high when every derivative is multiplied by 100.

> [!NOTE]
> **Protocol notes:** Six observed updates on a smooth sprite critic with math attention. Three terminal checks require direction, magnitude and relative vector error to agree with a separately verified FP64 reference. Other regularizers and statistical unbiasedness remain open.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_mixed_derivative_faithfulness`](../capabilities/preserve_mixed_derivative_faithfulness.md) — Unbiased Mixed Second-Order Derivative Faithfulness** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Enforce spatial slope regularization faithfully through mixed parameter-input derivatives (d^2 D / d_psi d_x) across smooth and piecewise-linear architectures (including attention and group-normalized critics) and low-precision arithmetic without kink-impulse corruption, ULP cancellation, or nonlinear probe Jensen bias.
  Declared gate metrics include `gradient_cosine`, `gradient_norm_ratio`, `relative_gradient_error`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** — `Isolates` [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `same-direction-gain-damage`, `sign-reversal`, `zero-gradient`, `groupnorm-vit-critic`

## Common Failure Mode

Sign reversal corrupts the angle. A missing mean, coefficient, or factor of one half can preserve the angle while changing magnitude. A detached loss produces a zero vector.

## Visual Schematic

![Target and protocol schematic for mixed_derivative_r1r2](assets/mixed_derivative_r1r2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: mixed_derivative_r1r2 (32 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `32` steps |
| Batch Size | `8` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `training_update_measurement` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `mixed_derivative_fidelity` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `gradient_cosine` | `>=` | `0.999` |
| `gradient_norm_ratio` | `>=` | `0.99` |
| `gradient_norm_ratio` | `<=` | `1.01` |
| `relative_gradient_error` | `<=` | `0.005` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-mixed_derivative_r1r2) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../mixed-derivative-fidelity/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["mixed_derivative_r1r2"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan recipe-prior-refactor-r1r2-v1 --study r1r2-mixed-derivative-fidelity-v1
# Execute the declared study
python -m experiments.forge run recipe-prior-refactor-r1r2-v1 --study r1r2-mixed-derivative-fidelity-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/mixed_derivative_r1r2.json](../../../configs/forge/tasks/mixed_derivative_r1r2.json)
- Reproduction study: [r1r2-mixed-derivative-fidelity-v1](../../../configs/forge/studies/r1r2-mixed-derivative-fidelity-v1.json)
- Source code: [experiments/forge/mixed_derivative.py](../../../experiments/forge/mixed_derivative.py)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [particlegan/grad_regularizers.py](../../../particlegan/grad_regularizers.py)
- Source code: [particlegan/k3p.py](../../../particlegan/k3p.py)
- Source code: [particlegan/recipe_schedules.py](../../../particlegan/recipe_schedules.py)
- Source code: [particlegan/training.py](../../../particlegan/training.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/mixed_derivative_r1r2.json](../../../configs/forge/tasks/mixed_derivative_r1r2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/mixed_derivative_r1r2.json](../../../configs/forge/task-documentation/mixed_derivative_r1r2.json)
- **Read-only Python AST source:** [experiments/forge/mixed_derivative.py](../../../experiments/forge/mixed_derivative.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [particlegan/grad_regularizers.py](../../../particlegan/grad_regularizers.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/k3p.py](../../../particlegan/k3p.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/recipe_schedules.py](../../../particlegan/recipe_schedules.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/training.py](../../../particlegan/training.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
