<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Endpoint-paired interpolation on a 270-degree arc (`interp_paired_arc`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Direct tests** | [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `interior-reflection` `permuted-pair-interiors` `corner-cutting` `endpoint-collapse` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `paired_arc` / `interp_paired_arc` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `900` steps |

## What This Experiment Tests

Each pair of learned particle outputs defines its own reference path along the circular arc. Compare every interior point and every displacement with the reference for that same pair.

> [!NOTE]
> **Protocol notes:** Seed 0, 900 updates, 16 zero-sigma particles and all 120 unordered pairs at nine fixed query positions. Endpoint bins and well-separated pairs require a broad learned chart. Five terminal checks are independently regraded from their observed paths.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.
  Declared gate metrics include `endpoint_hq`, `endpoint_bins`, `wide_pair_count`, `max_paired_position_error`, `max_paired_step_error`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` ([Law 1.2 theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `interior-reflection`, `permuted-pair-interiors`, `corner-cutting`, `endpoint-collapse`

## Common Failure Mode

Reflected, permuted, snapped, and straight-line interiors can pass checks on marginal arc occupancy. The paired position and step errors measure how far the generator departs from each oriented path.

## Visual Schematic

![Target and protocol schematic for interp_paired_arc](assets/interp_paired_arc.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=16, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> M["Unseen Latent k-NN Chords / Barycenters"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: interp_paired_arc (900 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `900` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=16` / `z_dim=2` |
| Sampling Law | `enumerated_prior_and_paired_latent_paths_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=64, layers=2, out_dim=2, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `paired_arc_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `endpoint_hq` | `>=` | `0.85` |
| `endpoint_bins` | `>=` | `10` |
| `wide_pair_count` | `>=` | `24` |
| `max_paired_position_error` | `<=` | `0.16` |
| `max_paired_step_error` | `<=` | `0.16` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_paired_arc) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../paired-arc/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["interp_paired_arc"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan bispf-optimized-v1 --study bispf-paired-arc-v1
# Execute the declared study
python -m experiments.forge run bispf-optimized-v1 --study bispf-paired-arc-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/interp_paired_arc.json](../../../configs/forge/tasks/interp_paired_arc.json)
- Reproduction study: [bispf-paired-arc-v1](../../../configs/forge/studies/bispf-paired-arc-v1.json)
- Source code: [benchmarks/toy_audit/api_paired_arc.py](../../../benchmarks/toy_audit/api_paired_arc.py)
- Source code: [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py)
- Source code: [experiments/forge/paired_arc.py](../../../experiments/forge/paired_arc.py)
- Source code: [lib/toy_models.py](../../../lib/toy_models.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/interp_paired_arc.json](../../../configs/forge/tasks/interp_paired_arc.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/interp_paired_arc.json](../../../configs/forge/task-documentation/interp_paired_arc.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_paired_arc.py](../../../benchmarks/toy_audit/api_paired_arc.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/paired_arc.py](../../../experiments/forge/paired_arc.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [lib/toy_models.py](../../../lib/toy_models.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
