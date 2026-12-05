<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# DCGAN Throughput Benchmark: 64x64 Wide Channels (B=16, W=128) (`dcgan_performance_w128`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5.1](../LAWS_HUB.md#law5_step) *(exercises)* |
| **Problem Capabilities** | **Isolates:** *(none)* · **Exercises:** [`minimize_per_step_compute_and_memory_overhead`](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) |
| **Theory Domains** | [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(exercises)* |
| **Edge Cases** | `throughput-scaling` `wide-channels` `mock-data-only` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `dcgan_performance_v1` / `image_training_performance` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `13` steps |

## What This Experiment Tests

Doubles DCGAN channel width (W=128 at 64x64 RGB) to expose parameter-dimension O(W^3) optimizer bottlenecks (such as full SVD/eigh or high-iteration polar updates on wide Conv2d weight tensors).

> [!NOTE]
> **Protocol notes:** Research diagnostic throughput workload only; no image-quality gate.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`minimize_per_step_compute_and_memory_overhead`](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([theory](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, and large-batch workloads without excessive host-device synchronizations or avoidable autodiff dispatch overhead.

## Laws & Edge Cases Targeted

- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Exercises` ([Law 5.1 theory](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Exercises` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `throughput-scaling`, `wide-channels`, `mock-data-only`

## Common Failure Mode

Matrix-conditioning optimizers with cubic parameter cost slow down sharply when channel width doubles.

## Visual Schematic

![Target and protocol schematic for dcgan_performance_w128](assets/dcgan_performance_w128.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=256, z=128)"] --> G["DCGAN Generator (64x64 RGB, W=128)"]
    M["Mock Uniform -1..1 RGB Batch (B=16)"] --> D["DCGAN Critic (4x4 Linear Head)"]
    G --> D
    D --> T["Timing & Memory Telemetry (3w + 10m updates)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `13` steps |
| Batch Size | `16` |
| Particles / Latent Dim | `P=256` / `z_dim=128` |
| Sampling Law | `training_update_measurement` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Assigned Views | `dcgan_performance` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `execution` | `==` | `COMPLETE (timing/memory telemetry; no quality gate)` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Candidate | Device | Status | Median ms/step | Images/s | Peak Allocated MiB | Family Report |
| --- | --- | --- | :---: | ---: | ---: | ---: | --- |
| **Unified** | `unified-v15` | NVIDIA RTX A6000 | **COMPLETE** | 22.98 | 689.5 | 413.2 | [Unified](../families/unified.md) |
| **WFR-Core** | `wfr-core` | NVIDIA RTX A6000 | **COMPLETE** | 26.16 | 611.6 | 530.3 | [WFR-Core](../families/wfr_core.md) |
| **Axiom** | `axiom-v6` | NVIDIA RTX A6000 | **COMPLETE** | 26.53 | 600.0 | 573.3 | [Axiom](../families/axiom.md) |
| **Unified** | `unified-v11` | NVIDIA RTX A6000 | `COMPLETED` | 42.00 | 380.9 | 546.7 | [Unified](../families/unified.md) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | NVIDIA RTX A6000 | `COMPLETED` | 55.40 | 289.2 | 715.9 | [GAN v3 release 0.7](../families/release07-gan-v3.md) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | NVIDIA RTX A6000 | `COMPLETED` | 55.63 | 287.9 | 673.8 | [R1/R2](../families/r1r2.md) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | NVIDIA RTX A6000 | `COMPLETED` | 56.48 | 282.3 | 716.1 | [K3P](../families/k3p.md) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | NVIDIA RTX A6000 | `COMPLETED` | 57.27 | 278.9 | 716.1 | [KA2](../families/ka2.md) |
| **EMPF** | `empf-v8` | NVIDIA RTX A6000 | `COMPLETED` | 61.93 | 258.7 | 859.0 | [EMPF](../families/empf.md) |
| **Atlas** | `atlas-particle-normal-v4` | NVIDIA RTX A6000 | `COMPLETED` | 69.50 | 230.4 | 1143.5 | [Atlas](../families/atlas.md) |
| **E22** | `e22` | NVIDIA RTX A6000 | `COMPLETED` | 72.74 | 219.9 | 1223.5 | [E22](../families/e22.md) |
| **BISPF** | `bispf-optimized-quintic-v1` | NVIDIA RTX A6000 | `COMPLETED` | 108.19 | 147.8 | 674.2 | [BISPF](../families/bispf.md) |
| **RHBI** | `rhbi-v12` | NVIDIA RTX A6000 | `COMPLETED` | 178.54 | 89.6 | 685.4 | [RHBI](../families/rhbi.md) |
| **bcap-dualnorm** | `recipe-prior-refactor-bcap-pure-v1` | NVIDIA RTX A6000 | `COMPLETED` | 1479.06 | 10.3 | 674.2 | [bcap-dualnorm](../families/bcap-dualnorm.md) |

## Reproduce This Experiment

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["dcgan_performance_w128"]'
# Example plan showing the task in its view
python -m experiments.forge plan unified-v12 --view dcgan_performance --all-tiers | jq '.tasks[] | select(.task == "dcgan_performance_w128")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/dcgan_performance_w128.json](../../../configs/forge/tasks/dcgan_performance_w128.json)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/dcgan_performance_w128.json](../../../configs/forge/tasks/dcgan_performance_w128.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/dcgan_performance_w128.json](../../../configs/forge/task-documentation/dcgan_performance_w128.json)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
