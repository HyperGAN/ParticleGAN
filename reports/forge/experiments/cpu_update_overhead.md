<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Compute and memory cost of a warmed CPU optimizer update (`cpu_update_overhead`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5.1](../LAWS_HUB.md#law5_step) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`minimize_per_step_compute_and_memory_overhead`](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) · **Exercises:** *(none)* |
| **Theory Domains** | [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(isolates)* |
| **Edge Cases** | `nested-state` `aliasing` `temporary-allocations` `redundant-matrix-products` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `cpu_update_overhead` / `cpu_update_overhead` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `28` steps |

## What This Experiment Tests

Normalize measured optimizer CPU time and matrix work to the forward and backward that produced the same gradient. Bound peak extra allocations and complete live optimizer tensor storage per parameter.

> [!NOTE]
> **Protocol notes:** One CPU thread. Three warmed blocks of eight real dense FP32 public Adam updates. A population progress requirement, matched replay and three damage controls bind the cost to useful work.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`minimize_per_step_compute_and_memory_overhead`](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([theory](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, and large-batch workloads without excessive host-device synchronizations or avoidable autodiff dispatch overhead.
  Declared gate metrics include `optimizer_cpu_ratio`, `dense_mm_ratio`, `peak_extra_bytes_per_param`, `optimizer_state_bytes_per_param`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Isolates` ([Law 5.1 theory](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Isolates` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `nested-state`, `aliasing`, `temporary-allocations`, `redundant-matrix-products`

## Common Failure Mode

Unnecessary products raise compute, a discarded tensor lifts the allocator peak, and aliases in nested state defeat shallow or non-deduplicating counters. A skipped update is ineligible.

## Visual Schematic

![Target and protocol schematic for cpu_update_overhead](assets/cpu_update_overhead.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cpu_update_overhead (28 steps, 3 sustained)"]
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
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v19` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | — |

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
