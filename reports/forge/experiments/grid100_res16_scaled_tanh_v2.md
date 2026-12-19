<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2) (`grid100_res16_scaled_tanh_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) · [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `deep-spectral-contraction` `tanh-saturation` `100-modes` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `native100` / `native_accuracy` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `7000` steps |

## What This Experiment Tests

Clean v2 cohort of `grid100_res16_scaled_tanh` with `preserve_latent_norm=false`, removing the legacy `atanh(tanh)` and `LayerNorm` algebraic identity lock so the 16-block residual tanh generator must genuinely learn the 100-mode map.

> [!NOTE]
> **Protocol notes:** Clean un-neutered Tier-4 stretch cohort with `max_saturated_fraction` gate; separate cohort from archived `grid100_res16_scaled_tanh`.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.
- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Exercises` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `deep-spectral-contraction`, `tanh-saturation`, `100-modes`

## Common Failure Mode

The gate rejects sustained grid errors and excessive rail occupancy at observed checkpoints. Within-interval functional displacement and transient amplification remain unmeasured.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Residual branch drift saturates internal or output tanh layers when step scaling is uncalibrated for depth.

- *Recommended research focus:* Close the remaining numerical gate failures on grid100_res16_scaled_tanh_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for grid100_res16_scaled_tanh_v2](assets/grid100_res16_scaled_tanh_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=20000, z=2)"] --> G["Generator: 16-Block ResNet + Tanh"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: native_accuracy (7000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `7000` steps |
| Batch Size | `2048` |
| Particles / Latent Dim | `P=20000` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `hidden=128, layers=16, architecture=scaled_residual_mlp, output_activation=tanh_rail_guard, tanh_scale=5.25, rail_guard=0.0001, fourier=3, preserve_latent_norm=False` |
| Dependencies | [`grid100`](grid100.md) (`gate`) |
| Assigned Views | `discriminator_stability` (T4 stretch), `t4-strange-architectures-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_samples` | `>=` | `20000` |
| `min_modes` | `>=` | `100` |
| `min_hq_mode_mass` | `>=` | `0.005` |
| `min_precision` | `>=` | `0.75` |
| `max_mass_tv` | `<=` | `0.1` |
| `max_mode_mass` | `<=` | `0.02` |
| `min_cov_eig_ratio` | `>=` | `0.4` |
| `max_cov_eig_ratio` | `<=` | `1.7` |
| `min_radial_median_ratio` | `>=` | `0.65` |
| `max_radial_median_ratio` | `<=` | `1.4` |
| `all_finite` | `==` | `True` |
| `accuracy.mass_tv` | `<=` | `0.06` |
| `accuracy.center_rms_sigma` | `<=` | `0.2` |
| `accuracy.abs_cov_trace_bias` | `<=` | `0.1` |
| `accuracy.radial_ks` | `<=` | `0.04` |
| `saturated_fraction` | `<=` | `0.001` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | coverage, sustained live accuracy, or independent holdout failed | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **Unified** | `unified-v21` | **PASS** | sustained live accuracy and independent holdout pass | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **E22** | `e22` | `BLOCKED` | grid100_res16_scaled_tanh_v2: clean/live scoring has no declared policy-control evidence a | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | no compatible result | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["grid100_res16_scaled_tanh_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "grid100_res16_scaled_tanh_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/grid100_res16_scaled_tanh_v2.json](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/grid100_res16_scaled_tanh_v2.json](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/grid100_res16_scaled_tanh_v2.json](../../../configs/forge/task-documentation/grid100_res16_scaled_tanh_v2.json)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
