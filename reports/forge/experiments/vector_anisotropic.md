<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Three Rotated Anisotropic Ellipses (`vector_anisotropic`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) · [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `anisotropic-covariance` `rotated-ellipses` `disconnected-support` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (84-test active runnable denominator) |
| **Adapter / Domain** | `transfer_vector` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Three equal-mass Gaussian components have distinct rotated covariances. The task grades mean relative covariance error and the worst whitened eigenvalue ratio along with mass and quality.

> [!NOTE]
> **Protocol notes:** Tier-2 held transfer-vector task (1,200 updates).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`recover_anisotropic_local_covariance`](../capabilities/recover_anisotropic_local_covariance.md) — Anisotropic Local Covariance Recovery** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover rotated, high-aspect-ratio (condition number >> 1) per-mode local covariance geometry and conserve local mass and variance under arbitrary orthogonal O(d) rotations rather than collapsing local spread onto an isotropic trace or axis-aligned diagonal.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `anisotropic-covariance`, `rotated-ellipses`, `disconnected-support`

## Common Failure Mode

A diagonal covariance at each component passes the registered gates in the fixed scorer control. These bounds permit incorrect principal axes.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Both leading recipes allocate the wrong amounts to the blobs. BISPF has mass TV 0.191 against 0.15 and covariance error 2.0.

- *Recommended research focus:* Retain the successful mass allocation while preserving mode hold and basic acquisition.

## Visual Schematic

![Target and protocol schematic for vector_anisotropic](assets/vector_anisotropic.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: transfer_sustained (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Assigned Views | `clockfree_continuous` (T2 required), `discriminator_stability` (T2 required), `formulation_comparison` (T2 required), `host_profile_transfer` (T2 required), `quality_coverage` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `sw1_normalized` | `<=` | `0.18` |
| `mass_tv` | `<=` | `0.15` |
| `hq` | `>=` | `0.85` |
| `component_covariance_error` | `<=` | `0.85` |
| `component_min_eigen_ratio` | `>=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/vector_anisotropic.gif) |
| **Unified** | `unified-v21` | **FAIL** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/vector_anisotropic.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/vector_anisotropic.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `DIAG_PASS` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/recipe-prior-refactor/publication/media/bcap-pure-ordinary-vector_anisotropic.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/bispf-optimized/quality-media/vector_anisotropic.gif) |
| **E22** | `e22` | `BLOCKED` | vector_anisotropic: clean/live scoring has no declared policy-control evidence and served- | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/vector_anisotropic.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/vector_anisotropic.gif) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["vector_anisotropic"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "vector_anisotropic")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/vector_anisotropic.json](../../../configs/forge/tasks/vector_anisotropic.json)
- Source code: [benchmarks/transfer_suite/vector_tasks.py](../../../benchmarks/transfer_suite/vector_tasks.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/vector_anisotropic.json](../../../configs/forge/tasks/vector_anisotropic.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/vector_anisotropic.json](../../../configs/forge/task-documentation/vector_anisotropic.json)
- **Read-only Python AST source:** [benchmarks/transfer_suite/vector_tasks.py](../../../benchmarks/transfer_suite/vector_tasks.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
