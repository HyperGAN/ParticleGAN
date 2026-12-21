<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Compute and memory cost of a warmed CPU optimizer update (`cpu_update_overhead`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5.1](../LAWS_HUB.md#law5_step) *(isolates)* |
| **Direct tests** | [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) |
| **Theory Domains** | [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(isolates)* |
| **Edge Cases** | `nested-state` `aliasing` `temporary-allocations` `redundant-matrix-products` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `cpu_update_overhead` / `cpu_update_overhead` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `28` steps |

## What This Experiment Tests

How much CPU time and memory does an optimizer update add? Compare its CPU time and matrix work with the forward and backward passes that produced the same gradient. Measure temporary allocations and stored optimizer state separately.

> [!NOTE]
> **Protocol notes:** Use one CPU thread for FP32 linear regression. Warm up for 4 updates, then measure 3 blocks of 8 public Adam updates. Final population mean squared error must fall to at most 90% of its initial value. Matched replay and three deliberately damaged controls check the measurements.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`minimize_per_step_compute_and_memory_overhead`](../capabilities/minimize_per_step_compute_and_memory_overhead.md) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain stationary, high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, large-batch, attention-bound sequence, and mixed continuous + high-cardinality discrete conditioning workloads without excessive host-device synchronizations, avoidable autodiff dispatch overhead, or per-stratum latency growth.
  Declared gate metrics include `optimizer_cpu_ratio`, `dense_mm_ratio`, `peak_extra_bytes_per_param`, `optimizer_state_bytes_per_param`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Isolates` [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Isolates` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `nested-state`, `aliasing`, `temporary-allocations`, `redundant-matrix-products`

## Common Failure Mode

Extra matrix products can raise the work ratio. A temporary tensor can raise peak memory even after it is freed. Nested or shared tensors can fool a simple state counter. Skipping an update makes the run ineligible.

## Visual Schematic

![Target and protocol schematic for cpu_update_overhead](assets/cpu_update_overhead.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    R["Dense regression"] --> W["Warm up for 4 updates"]
    W --> B["Measure 3 blocks of 8 updates"]
    B --> E["Verify progress and replay"]
    E --> M["Check CPU time, matrix work and memory"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `28` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=host` / `z_dim=host` |
| Sampling Law | `learned_parameter_measurement` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates` |
| Assigned Views | `cpu_step_resources` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `optimizer_cpu_ratio` | `<=` | `1.0` |
| `dense_mm_ratio` | `<=` | `1.0` |
| `peak_extra_bytes_per_param` | `<=` | `8.1` |
| `optimizer_state_bytes_per_param` | `<=` | `8.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cpu_update_overhead) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../cpu-update-overhead/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cpu_update_overhead"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan recipe-prior-refactor-r1r2-v1 --study r1r2-cpu-update-overhead-v1
# Execute the declared study
python -m experiments.forge run recipe-prior-refactor-r1r2-v1 --study r1r2-cpu-update-overhead-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cpu_update_overhead.json](../../../configs/forge/tasks/cpu_update_overhead.json)
- Reproduction study: [r1r2-cpu-update-overhead-v1](../../../configs/forge/studies/r1r2-cpu-update-overhead-v1.json)
- Source code: [benchmarks/toy_audit/cpu_update_overhead.py](../../../benchmarks/toy_audit/cpu_update_overhead.py)
- Source code: [experiments/forge/cpu_update_overhead.py](../../../experiments/forge/cpu_update_overhead.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cpu_update_overhead.json](../../../configs/forge/tasks/cpu_update_overhead.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cpu_update_overhead.json](../../../configs/forge/task-documentation/cpu_update_overhead.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/cpu_update_overhead.py](../../../benchmarks/toy_audit/cpu_update_overhead.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/cpu_update_overhead.py](../../../experiments/forge/cpu_update_overhead.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
