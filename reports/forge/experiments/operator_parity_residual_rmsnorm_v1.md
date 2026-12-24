<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Matched function updates in residual Linear and Conv2d twins (`operator_parity_residual_rmsnorm_v1`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(isolates)* |
| **Direct tests** | [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `matched-input-hidden-trajectory` `permuted-query-correspondence` `stationary-functions` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `operator_parity` / `operator_parity_residual_rmsnorm_v1` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `8` steps |

## What This Experiment Tests

At identical inputs, a matrix operation and its 1×1 convolution have the same function at initialization. Training can move corresponding hidden features differently even when sample distributions agree.

> [!NOTE]
> **Protocol notes:** Research diagnostic using eight FP32 CPU updates, live representations from eight residual RMSNorm blocks and both output heads, and 64 fixed queries per player. The gate covers the Linear/Conv2d observable. Strided ConvTranspose2d, BatchNorm running statistics and isolated affine updates require their own contrasts.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
  Declared gate metrics include `max_relative_step_error`, `generator_peak_rms_step`, `critic_peak_rms_step`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Isolates` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Isolates` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `matched-input-hidden-trajectory`, `permuted-query-correspondence`, `stationary-functions`

## Common Failure Mode

Rotating the row order of one arm leaves all marginal distributions unchanged. The paired increment score detects this mismatch. Peak generator and critic motion floors reject stalled twins.

## Visual Schematic

![Target and protocol schematic for operator_parity_residual_rmsnorm_v1](assets/operator_parity_residual_rmsnorm_v1.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=512, z=32)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: operator_parity_residual_rmsnorm_v1 (8 steps, 1 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `8` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=512` / `z_dim=32` |
| Sampling Law | `fixed_initial_prior_and_target_feature_panels` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `operator_realization_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `max_relative_step_error` | `<=` | `0.05` |
| `generator_peak_rms_step` | `>=` | `1e-06` |
| `critic_peak_rms_step` | `>=` | `1e-06` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-operator_parity_residual_rmsnorm_v1) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../law4-observable-controls/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["operator_parity_residual_rmsnorm_v1"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan axiom-v1 --study axiom-operator-parity-reproduction-v1
# Execute the declared study
python -m experiments.forge run axiom-v1 --study axiom-operator-parity-reproduction-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json)
- Reproduction study: [axiom-operator-parity-reproduction-v1](../../../configs/forge/studies/axiom-operator-parity-reproduction-v1.json)
- Source code: [experiments/forge/operator_parity.py](../../../experiments/forge/operator_parity.py)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [benchmarks/toy_audit/operator_parity.py](../../../benchmarks/toy_audit/operator_parity.py)
- Source code: [experiments/forge/operator_parity_contract.py](../../../experiments/forge/operator_parity_contract.py)
- Source code: [experiments/forge/operator_parity_grading.py](../../../experiments/forge/operator_parity_grading.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/operator_parity_residual_rmsnorm_v1.json](../../../configs/forge/task-documentation/operator_parity_residual_rmsnorm_v1.json)
- **Read-only Python AST source:** [experiments/forge/operator_parity.py](../../../experiments/forge/operator_parity.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/operator_parity.py](../../../benchmarks/toy_audit/operator_parity.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/operator_parity_contract.py](../../../experiments/forge/operator_parity_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/operator_parity_grading.py](../../../experiments/forge/operator_parity_grading.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
