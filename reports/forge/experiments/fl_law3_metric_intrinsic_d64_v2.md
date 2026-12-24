<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance (`fl_law3_metric_intrinsic_d64_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) · [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `ambient-nuisance-62d` `multiscale-widths-4x` `unequal-mass-6to1` `distant-orphan-mode` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_metric_intrinsic_d64_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 3.2 intrinsic-metric probe embedding 5 multi-scale (4x width span) 6:1 unequal-mass modes (including a distant 8% orphan) via a Haar rotation into R^64 alongside 62D orthogonal Gaussian nuisance (sigma_nuis=0.05), eliminating the plain-MLP loophole of uniform 4-corner d=64 mixtures.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=256, supersedes `fl_law5b_intrinsic_subspace_d64`).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`transport_across_beyond_horizon_valleys`](../capabilities/transport_across_beyond_horizon_valleys.md) — Non-Local Beyond-Horizon Orphan Mass Transport** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Reallocate stranded probability mass across wide empty valleys or orthogonal beyond-horizon orphan subspaces (e.g., > 40 sigma separation) where local gradients and fixed short-range neighborhoods vanish.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `ambient-nuisance-62d`, `multiscale-widths-4x`, `unequal-mass-6to1`, `distant-orphan-mode`

## Common Failure Mode

Missing the distant orphan or collapsing the intrinsic covariance can fail the gates. Equal intrinsic widths across the core modes can still pass the minimum-eigenvalue and pooled precision bounds.

## Visual Schematic

![Target and protocol schematic for fl_law3_metric_intrinsic_d64_v2](assets/fl_law3_metric_intrinsic_d64_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=8)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_metric_intrinsic_d64_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=64, in_dim=64, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `orphan_recall` | `>=` | `0.5` |
| `intrinsic_hq` | `>=` | `0.85` |
| `intrinsic_core_eig_min` | `>=` | `0.3` |
| `mass_tv` | `<=` | `0.14` |
| `nuisance_rms_ratio` | `>=` | `0.6` |
| `nuisance_rms_ratio` | `<=` | `1.5` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **Axiom** | `axiom-v6` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_intrinsic_d64_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law3_metric_intrinsic_d64_v2.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.162` | 3.19 kJ (J-to-PASS) | final_min_margin=0.1624, finite_fraction=1, intrinsic_core_eig_min=0.5252, intrinsic_hq=0.988 | [033d9b70a3284eeab48ed4f4839302b9.json](../technique-receipts/033d9b70a3284eeab48ed4f4839302b9.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.156` | 3.26 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, intrinsic_core_eig_min=0.5094, intrinsic_hq=0.9834 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.151` | 4.48 kJ (J-to-PASS) | final_min_margin=0.1506, finite_fraction=1, intrinsic_core_eig_min=0.4346, intrinsic_hq=0.978 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.059` | 2.73 kJ (J-to-PASS) | final_min_margin=0.1432, finite_fraction=1, intrinsic_core_eig_min=0.4498, intrinsic_hq=0.9717 | [aac5090ccc124a86afae49586ed332dc.json](../technique-receipts/aac5090ccc124a86afae49586ed332dc.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.070` | 5.11 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [e7b2bf98ca1549f9afcc947f02eaba4c.json](../technique-receipts/e7b2bf98ca1549f9afcc947f02eaba4c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.070` | 4.09 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [b57c63def0f64fe4ad7f4ac41ba8a216.json](../technique-receipts/b57c63def0f64fe4ad7f4ac41ba8a216.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.070` | 3.97 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [c36c5c09d219452b85330eaa71269981.json](../technique-receipts/c36c5c09d219452b85330eaa71269981.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.162` | 3.19 kJ (J-to-PASS) | final_min_margin=0.1624, finite_fraction=1, intrinsic_core_eig_min=0.5252, intrinsic_hq=0.988 | [033d9b70a3284eeab48ed4f4839302b9.json](../technique-receipts/033d9b70a3284eeab48ed4f4839302b9.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.151` | 4.11 kJ (J-to-PASS) | final_min_margin=0.1506, finite_fraction=1, intrinsic_core_eig_min=0.4346, intrinsic_hq=0.978 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.151` | 4.48 kJ (J-to-PASS) | final_min_margin=0.1506, finite_fraction=1, intrinsic_core_eig_min=0.4346, intrinsic_hq=0.978 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.091` | 4.09 kJ (J-to-PASS) | final_min_margin=0.09634, finite_fraction=1, intrinsic_core_eig_min=0.3336, intrinsic_hq=0.9319 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.059` | 2.73 kJ (J-to-PASS) | final_min_margin=0.1432, finite_fraction=1, intrinsic_core_eig_min=0.4498, intrinsic_hq=0.9717 | [aac5090ccc124a86afae49586ed332dc.json](../technique-receipts/aac5090ccc124a86afae49586ed332dc.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.070` | 5.11 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [e7b2bf98ca1549f9afcc947f02eaba4c.json](../technique-receipts/e7b2bf98ca1549f9afcc947f02eaba4c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.070` | 4.09 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [b57c63def0f64fe4ad7f4ac41ba8a216.json](../technique-receipts/b57c63def0f64fe4ad7f4ac41ba8a216.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.070` | 3.97 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [c36c5c09d219452b85330eaa71269981.json](../technique-receipts/c36c5c09d219452b85330eaa71269981.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.402` | 2.19 kJ | final_min_margin=0.06359, finite_fraction=1, intrinsic_core_eig_min=0.9895, intrinsic_hq=0.9041 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-1.000` | 4.93 kJ | final_min_margin=-0.5074, finite_fraction=1, intrinsic_core_eig_min=0.1478, intrinsic_hq=0.8608 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-1.263` | 4.84 kJ | final_min_margin=-1.263, finite_fraction=1, intrinsic_core_eig_min=0.08027, intrinsic_hq=0.9309 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.162` | 3.19 kJ (J-to-PASS) | final_min_margin=0.1624, finite_fraction=1, intrinsic_core_eig_min=0.5252, intrinsic_hq=0.988 | [033d9b70a3284eeab48ed4f4839302b9.json](../technique-receipts/033d9b70a3284eeab48ed4f4839302b9.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.059` | 2.73 kJ (J-to-PASS) | final_min_margin=0.1432, finite_fraction=1, intrinsic_core_eig_min=0.4498, intrinsic_hq=0.9717 | [aac5090ccc124a86afae49586ed332dc.json](../technique-receipts/aac5090ccc124a86afae49586ed332dc.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.070` | 5.11 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [e7b2bf98ca1549f9afcc947f02eaba4c.json](../technique-receipts/e7b2bf98ca1549f9afcc947f02eaba4c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.070` | 4.09 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [b57c63def0f64fe4ad7f4ac41ba8a216.json](../technique-receipts/b57c63def0f64fe4ad7f4ac41ba8a216.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.070` | 3.97 kJ | final_min_margin=0.07307, finite_fraction=1, intrinsic_core_eig_min=0.4895, intrinsic_hq=0.9121 | [c36c5c09d219452b85330eaa71269981.json](../technique-receipts/c36c5c09d219452b85330eaa71269981.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law3_metric_intrinsic_d64_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law3_metric_intrinsic_d64_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_metric_intrinsic_d64_v2.json](../../../configs/forge/task-documentation/fl_law3_metric_intrinsic_d64_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
