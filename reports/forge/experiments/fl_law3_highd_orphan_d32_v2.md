<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32 (`fl_law3_highd_orphan_d32_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* |
| **Context only** | [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `high-dimensional` `distant-orphan-mode` `screening-horizon` `multi-scale-width` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law3_highd_orphan_d32_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Scores recovery of all five Haar-rotated R^32 clusters, including the distant 8% orphan, with accurate masses and precision >= 0.85. The scorer observes the final distribution and leaves the mechanism of orphan acquisition open.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 diagnostic probe (1,200 updates, Haar-rotated R^32, 5 modes + 8% distant orphan).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`transport_across_beyond_horizon_valleys`](../capabilities/transport_across_beyond_horizon_valleys.md) — Non-Local Beyond-Horizon Orphan Mass Transport** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Reallocate stranded probability mass across wide empty valleys or orthogonal beyond-horizon orphan subspaces (e.g., > 40 sigma separation) where local gradients and fixed short-range neighborhoods vanish.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `high-dimensional`, `distant-orphan-mode`, `screening-horizon`, `multi-scale-width`

## Common Failure Mode

Transport heuristics capped at low ambient dimensions (dim <= 16) or tight screening horizons leave the distant 8% orphan mode uncaptured (orphan_recall = 0).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Transport heuristics capped at low ambient dimensions (dim <= 16) or tight screening horizons leave the distant 8% orphan mode uncaptured (orphan_recall = 0).

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law3_highd_orphan_d32_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law3_highd_orphan_d32_v2](assets/fl_law3_highd_orphan_d32_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=32)"] --> G["Generator: 3L MLP (h=192)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_highd_orphan_d32_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=32` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=192, layers=3, out_dim=32, in_dim=32, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T4 stretch), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `orphan_recall` | `>=` | `0.5` |
| `precision` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `canon_plane_eig_min` | `>=` | `0.25` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed canon_plane_eig_min >= 0.25 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law3_highd_orphan_d32_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law3_highd_orphan_d32_v2 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law3_highd_orphan_d32_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed precision >= 0.85, modes == 5, orphan_recall >= 0.5 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law3_highd_orphan_d32_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law3_highd_orphan_d32_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law3_highd_orphan_d32_v2: clean/live scoring has no declared policy-control evidence an | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law3_highd_orphan_d32_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law3_highd_orphan_d32_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law3_highd_orphan_d32_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.158` | 1.71 kJ (J-to-PASS) | canon_plane_eig_min=0.7365, core_eig_max=1.862, core_eig_min=0.5484, final_min_margin=0.1583 | [6d56329bfc30406893632afb9a162a0a.json](../technique-receipts/6d56329bfc30406893632afb9a162a0a.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.155` | 1.56 kJ (J-to-PASS) | canon_plane_eig_min=0.6623, core_eig_max=1.899, core_eig_min=0.5276, final_min_margin=0.1554 | [3337181ed0704b51927c20eff2711221.json](../technique-receipts/3337181ed0704b51927c20eff2711221.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.151` | 1.30 kJ (J-to-PASS) | canon_plane_eig_min=0.7594, core_eig_max=1.931, core_eig_min=0.5437, final_min_margin=0.151 | [7a88efde25644a758a71a9babbe8b6c3.json](../technique-receipts/7a88efde25644a758a71a9babbe8b6c3.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.149` | 1.16 kJ (J-to-PASS) | canon_plane_eig_min=0.7208, core_eig_max=1.848, core_eig_min=0.5278, final_min_margin=0.1495 | [bb9025d43f6b451ebaf1fb80c3e9e55c.json](../technique-receipts/bb9025d43f6b451ebaf1fb80c3e9e55c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.144` | 1.19 kJ (J-to-PASS) | canon_plane_eig_min=0.7961, core_eig_max=1.991, core_eig_min=0.5367, final_min_margin=0.1435 | [e584b413e9494369bcfb4a2057dcfd85.json](../technique-receipts/e584b413e9494369bcfb4a2057dcfd85.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.139` | 1.15 kJ (J-to-PASS) | canon_plane_eig_min=0.7873, core_eig_max=1.824, core_eig_min=0.5418, final_min_margin=0.1386 | [7fbdd4d9127f4419aed9e0e013b3383d.json](../technique-receipts/7fbdd4d9127f4419aed9e0e013b3383d.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.136` | 1.17 kJ (J-to-PASS) | canon_plane_eig_min=0.7315, core_eig_max=1.909, core_eig_min=0.5574, final_min_margin=0.137 | [a1482a69c8e54b2e8d2de010614c8cf2.json](../technique-receipts/a1482a69c8e54b2e8d2de010614c8cf2.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | `+0.000` | 1.42 kJ (J-to-PASS) | canon_plane_eig_min=0.3755, core_eig_max=2.618, core_eig_min=0.1711, finite_fraction=1 | [8a5334a42f23463aa35f69e8d1ceaf13.json](../technique-receipts/8a5334a42f23463aa35f69e8d1ceaf13.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | `+0.000` | 1.40 kJ (J-to-PASS) | canon_plane_eig_min=0.3755, core_eig_max=2.618, core_eig_min=0.1711, finite_fraction=1 | [981106cc42b146298fefa53baf67064f.json](../technique-receipts/981106cc42b146298fefa53baf67064f.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 3.72 kJ (J-to-PASS) | canon_plane_eig_min=0.4037, core_eig_max=1.832, core_eig_min=0.298, finite_fraction=1 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `ded77922` | **FAIL** | `-0.133` | 3.71 kJ | canon_plane_eig_min=0.2167, core_eig_max=4.421, core_eig_min=0.0001454, finite_fraction=1 | [30918bbaa19940618cee157d7033ec32.json](../technique-receipts/30918bbaa19940618cee157d7033ec32.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.349` | 1.59 kJ | canon_plane_eig_min=0.2741, core_eig_max=6.124, core_eig_min=4.377e-05, final_min_margin=-0.349 | [44f62169943e4319945d75d62fa2ca4a.json](../technique-receipts/44f62169943e4319945d75d62fa2ca4a.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | `-0.363` | 3.58 kJ | canon_plane_eig_min=0.1593, core_eig_max=3.337, core_eig_min=0.0001154, finite_fraction=1 | [e08c38207c044e0f86b2b1e7c2157210.json](../technique-receipts/e08c38207c044e0f86b2b1e7c2157210.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **FAIL** | `-0.400` | 4.15 kJ | canon_plane_eig_min=0.1501, core_eig_max=4.059, core_eig_min=6.973e-05, finite_fraction=1 | [b3dec6637e1c43aebe3f455c452c1e86.json](../technique-receipts/b3dec6637e1c43aebe3f455c452c1e86.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.418` | 2.53 kJ | canon_plane_eig_min=0.2766, core_eig_max=4.094, core_eig_min=4.568e-05, final_min_margin=-0.4181 | [a5f8737bab7e466196e767ce2f1cd629.json](../technique-receipts/a5f8737bab7e466196e767ce2f1cd629.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.441` | 3.70 kJ | canon_plane_eig_min=0.1397, core_eig_max=2.886, core_eig_min=0.1198, final_min_margin=-0.4411 | [0ad6df0e9ce84abbbee1d3a27a7976ff.json](../technique-receipts/0ad6df0e9ce84abbbee1d3a27a7976ff.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `f59ef687` | **FAIL** | `-0.894` | 1.00 kJ | canon_plane_eig_min=0.1297, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [ca28c78db37a49199c92e2a27617118d.json](../technique-receipts/ca28c78db37a49199c92e2a27617118d.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `557cc059` | **FAIL** | `-0.915` | 937 J | canon_plane_eig_min=0.1124, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [b0197212eb3344a6a06e8b6f77f7fe1d.json](../technique-receipts/b0197212eb3344a6a06e8b6f77f7fe1d.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | `-1.000` | 784 J | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [ebd768d1b3b5466db37565867f3af9d8.json](../technique-receipts/ebd768d1b3b5466db37565867f3af9d8.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | `-1.140` | 825 J | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [4a1c6af5934b4e00a45cddaa6211ad57.json](../technique-receipts/4a1c6af5934b4e00a45cddaa6211ad57.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | `-1.189` | 3.16 kJ | canon_plane_eig_min=0.3409, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [da3e9d03dcf749fbb5661929db5a4663.json](../technique-receipts/da3e9d03dcf749fbb5661929db5a4663.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | `-2.754` | 1.93 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [fe773db99f0b44e1a54b3043b0b7fe94.json](../technique-receipts/fe773db99f0b44e1a54b3043b0b7fe94.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `9489f972` | **FAIL** | `-3.038` | 3.76 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [c0847dc080214bc4bf8302c3026d2a76.json](../technique-receipts/c0847dc080214bc4bf8302c3026d2a76.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | `-3.542` | 3.19 kJ | canon_plane_eig_min=0, core_eig_max=99, core_eig_min=0, finite_fraction=1 | [f97f91e851d54cce95fb7bf3b834dcb3.json](../technique-receipts/f97f91e851d54cce95fb7bf3b834dcb3.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law3_highd_orphan_d32_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law3_highd_orphan_d32_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_highd_orphan_d32_v2.json](../../../configs/forge/task-documentation/fl_law3_highd_orphan_d32_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
