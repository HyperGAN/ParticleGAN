<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) (`fl_law1_highd_rank_d32_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.1b](../LAWS_HUB.md#law1_highd_rank) *(isolates)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* |
| **Direct tests** | [Does each cluster keep its spread in all 32 dimensions?](../capabilities/preserve_highd_full_rank_covariance.md) |
| **Context only** | [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) · [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `high-dimensional` `intra-mode-rank` `multi-scale-width` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law1_highd_rank_d32_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1400` steps |

## What This Experiment Tests

Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >= 0.25 across all 5 Haar-rotated R^32 clusters with P=512 particles (>32 particles even on the 8% minority mode).

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 diagnostic probe (1,400 updates, Haar-rotated R^32, P=512).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_highd_full_rank_covariance`](../capabilities/preserve_highd_full_rank_covariance.md) — High-Dimensional Full-Rank Intra-Mode Covariance Conservation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Conserve full-rank intra-mode covariance support in high-dimensional (d >= 32) spaces without rank-deficient stochastic sketching shrinkage collapsing minor eigenvalues toward zero.
  Declared gate metrics include `core_eig_min`.

### Exercises (Contextual)

- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`transport_across_beyond_horizon_valleys`](../capabilities/transport_across_beyond_horizon_valleys.md) — Non-Local Beyond-Horizon Orphan Mass Transport** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Reallocate stranded probability mass across wide empty valleys or orthogonal beyond-horizon orphan subspaces (e.g., > 40 sigma separation) where local gradients and fixed short-range neighborhoods vanish.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 1.1b: High-Dimensional Full-Rank Covariance Conservation](../LAWS_HUB.md#law1_highd_rank)** — `Isolates` [Does each cluster keep its spread in all 32 dimensions?](../capabilities/preserve_highd_full_rank_covariance.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `high-dimensional`, `intra-mode-rank`, `multi-scale-width`

## Common Failure Mode

Low-rank projection sketches, Jensen covariance shrinkage, or particle under-allocation collapse intra-cluster covariance eigenvalues in R^32 even when cluster centers are found.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Low-rank projection sketches, Jensen covariance shrinkage, or particle under-allocation collapse intra-cluster covariance eigenvalues in R^32 even when cluster centers are found.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law1_highd_rank_d32_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law1_highd_rank_d32_v2](assets/fl_law1_highd_rank_d32_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=512, z=32)"] --> G["Generator: 3L MLP (h=192)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law1_highd_rank_d32_v2 (1400 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1400` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=512` / `z_dim=32` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=192, layers=3, out_dim=32, in_dim=32, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T2 stretch), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `core_eig_min` | `>=` | `0.25` |
| `precision` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law1_highd_rank_d32_v2 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law1_highd_rank_d32_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law1_highd_rank_d32_v2 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law1_highd_rank_d32_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed core_eig_min >= 0.25, modes == 5, precision >= 0.85 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law1_highd_rank_d32_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law1_highd_rank_d32_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law1_highd_rank_d32_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law1_highd_rank_d32_v2.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law1_highd_rank_d32_v2: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law1_highd_rank_d32_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law1_highd_rank_d32_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law1_highd_rank_d32_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law1_highd_rank_d32_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law1_highd_rank_d32_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law1_highd_rank_d32_v2.gif) |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.160` | 1.96 kJ (J-to-PASS) | canon_plane_eig_min=0.6948, core_eig_max=2.012, core_eig_min=0.5482, final_min_margin=0.1598 | [40147d5f116b44ec832092a2f1142f7a.json](../technique-receipts/40147d5f116b44ec832092a2f1142f7a.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.159` | 2.31 kJ (J-to-PASS) | canon_plane_eig_min=0.6633, core_eig_max=1.927, core_eig_min=0.5275, final_min_margin=0.1598 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.154` | 1.46 kJ (J-to-PASS) | canon_plane_eig_min=0.7125, core_eig_max=1.971, core_eig_min=0.5319, final_min_margin=0.1573 | [36affba56eb94d3d9699e0340afc3a34.json](../technique-receipts/36affba56eb94d3d9699e0340afc3a34.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.148` | 1.90 kJ (J-to-PASS) | canon_plane_eig_min=0.7726, core_eig_max=2.013, core_eig_min=0.5285, final_min_margin=0.151 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.145` | 1.31 kJ (J-to-PASS) | canon_plane_eig_min=0.7583, core_eig_max=1.926, core_eig_min=0.5405, final_min_margin=0.1495 | [ecd05c500ee7490384548991da6d4457.json](../technique-receipts/ecd05c500ee7490384548991da6d4457.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.123` | 1.51 kJ (J-to-PASS) | canon_plane_eig_min=0.7849, core_eig_max=1.877, core_eig_min=0.5537, final_min_margin=0.1378 | [520db08284e34a1f9f01877647e08747.json](../technique-receipts/520db08284e34a1f9f01877647e08747.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.110` | 1.47 kJ (J-to-PASS) | canon_plane_eig_min=0.7469, core_eig_max=1.968, core_eig_min=0.5463, final_min_margin=0.1351 | [7f8838a2ec634672990fdd7e129aa496.json](../technique-receipts/7f8838a2ec634672990fdd7e129aa496.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.160` | 1.96 kJ (J-to-PASS) | canon_plane_eig_min=0.6948, core_eig_max=2.012, core_eig_min=0.5482, final_min_margin=0.1598 | [40147d5f116b44ec832092a2f1142f7a.json](../technique-receipts/40147d5f116b44ec832092a2f1142f7a.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.159` | 2.31 kJ (J-to-PASS) | canon_plane_eig_min=0.6633, core_eig_max=1.927, core_eig_min=0.5275, final_min_margin=0.1598 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.157` | 1.77 kJ (J-to-PASS) | canon_plane_eig_min=0.6553, core_eig_max=1.954, core_eig_min=0.5102, final_min_margin=0.1594 | [77c73867129a46e88d1cd4480928c539.json](../technique-receipts/77c73867129a46e88d1cd4480928c539.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.154` | 1.46 kJ (J-to-PASS) | canon_plane_eig_min=0.7125, core_eig_max=1.971, core_eig_min=0.5319, final_min_margin=0.1573 | [36affba56eb94d3d9699e0340afc3a34.json](../technique-receipts/36affba56eb94d3d9699e0340afc3a34.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.152` | 2.00 kJ (J-to-PASS) | canon_plane_eig_min=0.8259, core_eig_max=2.053, core_eig_min=0.5591, final_min_margin=0.1543 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.145` | 1.31 kJ (J-to-PASS) | canon_plane_eig_min=0.7583, core_eig_max=1.926, core_eig_min=0.5405, final_min_margin=0.1495 | [ecd05c500ee7490384548991da6d4457.json](../technique-receipts/ecd05c500ee7490384548991da6d4457.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.123` | 1.51 kJ (J-to-PASS) | canon_plane_eig_min=0.7849, core_eig_max=1.877, core_eig_min=0.5537, final_min_margin=0.1378 | [520db08284e34a1f9f01877647e08747.json](../technique-receipts/520db08284e34a1f9f01877647e08747.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.119` | 4.57 kJ (J-to-PASS) | canon_plane_eig_min=0.4663, core_eig_max=2.686, core_eig_min=0.3472, final_min_margin=0.1219 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.117` | 3.26 kJ (J-to-PASS) | canon_plane_eig_min=0.4086, core_eig_max=2.707, core_eig_min=0.3161, final_min_margin=0.1167 | [e7e90ce7f3af4a78a5ea9e0896ed40b1.json](../technique-receipts/e7e90ce7f3af4a78a5ea9e0896ed40b1.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.110` | 1.47 kJ (J-to-PASS) | canon_plane_eig_min=0.7469, core_eig_max=1.968, core_eig_min=0.5463, final_min_margin=0.1351 | [7f8838a2ec634672990fdd7e129aa496.json](../technique-receipts/7f8838a2ec634672990fdd7e129aa496.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-0.994` | 6.79 kJ | canon_plane_eig_min=0.2064, core_eig_max=6.426, core_eig_min=0.002456, final_min_margin=-0.9902 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.999` | 2.90 kJ | canon_plane_eig_min=0.3752, core_eig_max=7.363, core_eig_min=0.0005898, final_min_margin=-0.9976 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.999` | 1.83 kJ | canon_plane_eig_min=0.7374, core_eig_max=8.082, core_eig_min=0.0005684, final_min_margin=-0.9977 | [08b9821276e048ec9d2d4d93902eee92.json](../technique-receipts/08b9821276e048ec9d2d4d93902eee92.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-1.000` | 9.63 kJ | canon_plane_eig_min=0.3021, core_eig_max=4.712, core_eig_min=0.0006146, final_min_margin=-0.9998 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.160` | 1.96 kJ (J-to-PASS) | canon_plane_eig_min=0.6948, core_eig_max=2.012, core_eig_min=0.5482, final_min_margin=0.1598 | [40147d5f116b44ec832092a2f1142f7a.json](../technique-receipts/40147d5f116b44ec832092a2f1142f7a.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.157` | 1.77 kJ (J-to-PASS) | canon_plane_eig_min=0.6553, core_eig_max=1.954, core_eig_min=0.5102, final_min_margin=0.1594 | [77c73867129a46e88d1cd4480928c539.json](../technique-receipts/77c73867129a46e88d1cd4480928c539.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.154` | 1.46 kJ (J-to-PASS) | canon_plane_eig_min=0.7125, core_eig_max=1.971, core_eig_min=0.5319, final_min_margin=0.1573 | [36affba56eb94d3d9699e0340afc3a34.json](../technique-receipts/36affba56eb94d3d9699e0340afc3a34.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.148` | 1.98 kJ (J-to-PASS) | canon_plane_eig_min=0.7726, core_eig_max=2.013, core_eig_min=0.5285, final_min_margin=0.151 | [5021257bc4a949bd92a4eebfe4cc1884.json](../technique-receipts/5021257bc4a949bd92a4eebfe4cc1884.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.145` | 1.31 kJ (J-to-PASS) | canon_plane_eig_min=0.7583, core_eig_max=1.926, core_eig_min=0.5405, final_min_margin=0.1495 | [ecd05c500ee7490384548991da6d4457.json](../technique-receipts/ecd05c500ee7490384548991da6d4457.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.123` | 1.51 kJ (J-to-PASS) | canon_plane_eig_min=0.7849, core_eig_max=1.877, core_eig_min=0.5537, final_min_margin=0.1378 | [520db08284e34a1f9f01877647e08747.json](../technique-receipts/520db08284e34a1f9f01877647e08747.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.117` | 3.26 kJ (J-to-PASS) | canon_plane_eig_min=0.4086, core_eig_max=2.707, core_eig_min=0.3161, final_min_margin=0.1167 | [e7e90ce7f3af4a78a5ea9e0896ed40b1.json](../technique-receipts/e7e90ce7f3af4a78a5ea9e0896ed40b1.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.110` | 1.47 kJ (J-to-PASS) | canon_plane_eig_min=0.7469, core_eig_max=1.968, core_eig_min=0.5463, final_min_margin=0.1351 | [7f8838a2ec634672990fdd7e129aa496.json](../technique-receipts/7f8838a2ec634672990fdd7e129aa496.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | `+0.000` | 2.38 kJ (J-to-PASS) | canon_plane_eig_min=0.3776, core_eig_max=2.435, core_eig_min=0.2613, finite_fraction=1 | [1782f5e30eef45bb8e5d01c376caf1af.json](../technique-receipts/1782f5e30eef45bb8e5d01c376caf1af.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **PASS** | `+0.000` | 2.40 kJ (J-to-PASS) | canon_plane_eig_min=0.3776, core_eig_max=2.435, core_eig_min=0.2613, finite_fraction=1 | [00c9bf47e43947e696e78e3ec4a7663b.json](../technique-receipts/00c9bf47e43947e696e78e3ec4a7663b.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 5.07 kJ (J-to-PASS) | canon_plane_eig_min=0.5876, core_eig_max=2.261, core_eig_min=0.4729, finite_fraction=1 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | `-0.995` | 4.72 kJ | canon_plane_eig_min=0.1926, core_eig_max=4.421, core_eig_min=0.001277, finite_fraction=1 | [a2485990c6044d4b8610ff6e7ca71f9e.json](../technique-receipts/a2485990c6044d4b8610ff6e7ca71f9e.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `ded77922` | **FAIL** | `-0.997` | 4.13 kJ | canon_plane_eig_min=0.2309, core_eig_max=6.34, core_eig_min=0.0008619, finite_fraction=1 | [6be9dfc73e88425987234a96176d6c2a.json](../technique-receipts/6be9dfc73e88425987234a96176d6c2a.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **FAIL** | `-0.997` | 4.47 kJ | canon_plane_eig_min=0.2123, core_eig_max=6.695, core_eig_min=0.00071, finite_fraction=1 | [f83ecd4276c4415db2c5645221bf0e82.json](../technique-receipts/f83ecd4276c4415db2c5645221bf0e82.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.999` | 2.87 kJ | canon_plane_eig_min=0.3752, core_eig_max=7.363, core_eig_min=0.0005898, final_min_margin=-0.9976 | [cff13d2deb1a4f8e86d76492cba49cd7.json](../technique-receipts/cff13d2deb1a4f8e86d76492cba49cd7.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | `-0.999` | 3.49 kJ | canon_plane_eig_min=0.2366, core_eig_max=5.814, core_eig_min=0.0002548, finite_fraction=1 | [2bd13ace65544be298cf56471bbaec82.json](../technique-receipts/2bd13ace65544be298cf56471bbaec82.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | `-0.999` | 874 J | canon_plane_eig_min=0.2332, core_eig_max=6.861, core_eig_min=0.0001652, finite_fraction=1 | [fcd6608998d947819b3503aa9e215839.json](../technique-receipts/fcd6608998d947819b3503aa9e215839.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.999` | 1.83 kJ | canon_plane_eig_min=0.7374, core_eig_max=8.082, core_eig_min=0.0005684, final_min_margin=-0.9977 | [08b9821276e048ec9d2d4d93902eee92.json](../technique-receipts/08b9821276e048ec9d2d4d93902eee92.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `557cc059` | **FAIL** | `-1.139` | 1.01 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [3eefe600f4784e999e3872f1a089b7b4.json](../technique-receipts/3eefe600f4784e999e3872f1a089b7b4.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | `-1.207` | 819 J | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [f591e4e2fcb5419fbfe39f901b64ae89.json](../technique-receipts/f591e4e2fcb5419fbfe39f901b64ae89.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `f59ef687` | **FAIL** | `-1.350` | 1.11 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [e7cffd30a88945469c674bc591c3cfc1.json](../technique-receipts/e7cffd30a88945469c674bc591c3cfc1.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | `-3.317` | 2.11 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [5f660685b96340e7bd7ec96b76e5a550.json](../technique-receipts/5f660685b96340e7bd7ec96b76e5a550.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `9489f972` | **FAIL** | `-3.448` | 4.24 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [c7d3d6abc4aa48ffa6e32eb6961232d6.json](../technique-receipts/c7d3d6abc4aa48ffa6e32eb6961232d6.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | `-3.571` | 3.59 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [dc5a05b626cb4a53902f2b3331012b07.json](../technique-receipts/dc5a05b626cb4a53902f2b3331012b07.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law1_highd_rank_d32_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law1_highd_rank_d32_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law1_highd_rank_d32_v2.json](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law1_highd_rank_d32_v2.json](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law1_highd_rank_d32_v2.json](../../../configs/forge/task-documentation/fl_law1_highd_rank_d32_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
