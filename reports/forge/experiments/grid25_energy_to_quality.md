<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Physical GPU energy through confirmed 25-mode quality (`grid25_energy_to_quality`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 5.2](../LAWS_HUB.md#law5_action) *(isolates)* |
| **Direct tests** | [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(isolates)* |
| **Edge Cases** | `quality-relapse` `foreign-gpu-work` `idle-baseline` `no-yield` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `grid25_energy_to_quality` / `grid25_energy_to_quality` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

How many joules does it take to learn all 25 modes and keep them through update 1,000? Find the final uninterrupted streak of passing checks. Read the GPU energy counter at the fifth check in that streak and count all energy used since training began.

> [!NOTE]
> **Protocol notes:** At each of 24 checks, draw 4,096 clean samples from the live model. Require all 25 modes, a high-quality fraction of at least 0.90 and mass TV of at most 0.12. Use the raw NVML counter on a monitored RTX A6000. Measure idle power and include it in the 6,000-joule gross limit.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`minimize_finite_horizon_energy_to_quality`](../capabilities/minimize_finite_horizon_energy_to_quality.md) — Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield** (`variational_work`) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Reach and sustain declared target quality gates with minimal integrated cohort-isolated physical hardware energy (J-to-Q) and bounded update/wall-clock horizons without sacrificing mathematical validity or amortized reliability.
  Declared gate metrics include `sustained_quality`, `gross_joules_to_quality`.

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** — `Isolates` [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Isolates` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `quality-relapse`, `foreign-gpu-work`, `idle-baseline`, `no-yield`

## Common Failure Mode

A brief quality improvement can understate the cost if the model later drops a mode. A collapsed run has zero yield. A model that retains all modes can still exceed the energy limit.

## Visual Schematic

![Target and protocol schematic for grid25_energy_to_quality](assets/grid25_energy_to_quality.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    T["Train on 25 modes for 1000 updates"] --> Q["Find final streak of passing checks"]
    Q --> C["Confirm at check 5 of that streak"]
    C --> G["Check gross joules at confirmation"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `grid25_energy_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `sustained_quality` | `==` | `1` |
| `gross_joules_to_quality` | `<=` | `6000.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_energy_to_quality) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../grid25-energy/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["grid25_energy_to_quality"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan unified-v16 --study unified-v16-grid25-energy
# Execute the declared study
python -m experiments.forge run unified-v16 --study unified-v16-grid25-energy --gpus 0
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/grid25_energy_to_quality.json](../../../configs/forge/tasks/grid25_energy_to_quality.json)
- Reproduction study: [unified-v16-grid25-energy](../../../configs/forge/studies/unified-v16-grid25-energy.json)
- Source code: [benchmarks/toy_audit/grid_energy_quality.py](../../../benchmarks/toy_audit/grid_energy_quality.py)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/grid_energy.py](../../../experiments/forge/grid_energy.py)
- Source code: [experiments/forge/grid_energy_meter.py](../../../experiments/forge/grid_energy_meter.py)
- Source code: [lib/toy_models.py](../../../lib/toy_models.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/grid25_energy_to_quality.json](../../../configs/forge/tasks/grid25_energy_to_quality.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/grid25_energy_to_quality.json](../../../configs/forge/task-documentation/grid25_energy_to_quality.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/grid_energy_quality.py](../../../benchmarks/toy_audit/grid_energy_quality.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/grid_energy.py](../../../experiments/forge/grid_energy.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/grid_energy_meter.py](../../../experiments/forge/grid_energy_meter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [lib/toy_models.py](../../../lib/toy_models.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
