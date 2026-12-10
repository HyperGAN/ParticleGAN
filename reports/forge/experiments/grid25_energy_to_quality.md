<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Physical GPU energy through confirmed 25-mode quality (`grid25_energy_to_quality`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 5.2](../LAWS_HUB.md#law5_action) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`minimize_finite_horizon_energy_to_quality`](../LAWS_HUB.md#cap-minimize_finite_horizon_energy_to_quality) · **Exercises:** [`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(isolates)* |
| **Edge Cases** | `quality-relapse` `foreign-gpu-work` `idle-baseline` `no-yield` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `grid25_energy_to_quality` / `grid25_energy_to_quality` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

The relevant board reading is at confirmation of the final sustained-quality streak. Late convergence pays for every earlier update.

> [!NOTE]
> **Protocol notes:** RTX A6000, raw NVML accumulator, monitored occupancy, measured idle watts, frozen 25-mode GAN workload and clean live draws.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`minimize_finite_horizon_energy_to_quality`](../LAWS_HUB.md#cap-minimize_finite_horizon_energy_to_quality) — Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield** (`variational_work`) ([theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Reach and sustain declared target quality gates with minimal integrated cohort-isolated physical hardware energy (J-to-Q) and bounded update/wall-clock horizons without sacrificing mathematical validity or amortized reliability.
  Declared gate metrics include `sustained_quality`, `gross_joules_to_quality`.

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) — Disconnected Multimodal Support Representation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` ([Law 1.1a theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** — `Isolates` ([Law 5.2 theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Isolates` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `quality-relapse`, `foreign-gpu-work`, `idle-baseline`, `no-yield`

## Common Failure Mode

An inexpensive collapsed run produces zero yield. An expensive correct run can exceed its budget. A transient quality crossing can understate the cost.

## Visual Schematic

![Target and protocol schematic for grid25_energy_to_quality](assets/grid25_energy_to_quality.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: grid25_energy_to_quality (1000 steps, 5 sustained)"]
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
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v20` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | — |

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
