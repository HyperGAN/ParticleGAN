<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps) (`fl_law2_groupnorm_and_vit_sprites_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.3](../LAWS_HUB.md#law2_deriv) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) · [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `groupnorm-vit-critic` `sdpa-fwad-compatibility` `rgb-sprites-32x32` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law2_groupnorm_and_vit_sprites_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Calibrated 1,600-step v2 Law 2 probe testing differentiation faithfulness on 32x32x3 4-class RGB geometric sprites scored by a compact ResNet+GroupNorm + Patch-4 multi-head attention (ViT) critic.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 diagnostic probe (1,600 updates, 32x32x3 RGB sprites, 1500s timeout).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_mixed_derivative_faithfulness`](../capabilities/preserve_mixed_derivative_faithfulness.md) — Unbiased Mixed Second-Order Derivative Faithfulness** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Enforce spatial slope regularization faithfully through mixed parameter-input derivatives (d^2 D / d_psi d_x) across smooth and piecewise-linear architectures (including attention and group-normalized critics) and low-precision arithmetic without kink-impulse corruption, ULP cancellation, or nonlinear probe Jensen bias.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** — `Exercises` [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `groupnorm-vit-critic`, `sdpa-fwad-compatibility`, `rgb-sprites-32x32`

## Common Failure Mode

Forward-mode fwAD breaks or loses gradient fidelity on SDPA attention / GroupNorm layers where exact reverse-over-reverse (RoR) is required, causing blurred sprites or mode imbalance.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Forward-mode fwAD breaks or loses gradient fidelity on SDPA attention / GroupNorm layers where exact reverse-over-reverse (RoR) is required, causing blurred sprites or mode imbalance.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law2_groupnorm_and_vit_sprites_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law2_groupnorm_and_vit_sprites_v2](assets/fl_law2_groupnorm_and_vit_sprites_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law2_groupnorm_and_vit_sprites_v2 (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=resnet_gn_vit_sprites32, image_size=32, channels=3, gen_channels=32, critic_channels=16, vit_dim=32, vit_heads=4, patch_size=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T4 stretch), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_finite` | `==` | `1.0` |
| `mode_coverage` | `>=` | `1.0` |
| `sprite_hq` | `>=` | `0.85` |
| `template_rmse` | `<=` | `0.12` |
| `mass_tv` | `<=` | `0.14` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed mode_coverage >= 1.0, sprite_hq >= 0.85, template_rmse <= 0.12, mass_tv <= 0.14 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law2_groupnorm_and_vit_sprites_v2 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law2_groupnorm_and_vit_sprites_v2 gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law2_groupnorm_and_vit_sprites_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law2_groupnorm_and_vit_sprites_v2: clean/live scoring has no declared policy-control ev | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law2_groupnorm_and_vit_sprites_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law2_groupnorm_and_vit_sprites_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.176` | 2.39 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.233, critic_grad_med=0.1456, final_min_margin=0.1765 | [2f0d217984964101a1ca37e17f5e2e55.json](../technique-receipts/2f0d217984964101a1ca37e17f5e2e55.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 2.25 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.639, critic_grad_med=0.271, final_min_margin=0.1765 | [70b98755f5ca4caab81099c3e86fd9ed.json](../technique-receipts/70b98755f5ca4caab81099c3e86fd9ed.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.176` | 6.09 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=2.428, critic_grad_med=0.662, final_min_margin=0.1765 | [bc3641eccd5c48a584230bde6bd770e7.json](../technique-receipts/bc3641eccd5c48a584230bde6bd770e7.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.176` | 3.00 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.6863, critic_grad_med=0.5246, final_min_margin=0.1765 | [6723d19f947842aca4e7d228c5dc1f1d.json](../technique-receipts/6723d19f947842aca4e7d228c5dc1f1d.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.176` | 2.45 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.4165, critic_grad_med=0.3511, final_min_margin=0.1765 | [7a6dd9985d684695b03abed081f199c0.json](../technique-receipts/7a6dd9985d684695b03abed081f199c0.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.176` | 2.18 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.5973, critic_grad_med=0.4231, final_min_margin=0.1765 | [c2149757862941c8ae7e2aa204e7bee5.json](../technique-receipts/c2149757862941c8ae7e2aa204e7bee5.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.176` | 2.38 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.6987, critic_grad_med=0.4856, final_min_margin=0.1765 | [a931af03c52d46d98e201048ac723a15.json](../technique-receipts/a931af03c52d46d98e201048ac723a15.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.176` | 3.03 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.0185, critic_grad_med=0.01009, final_min_margin=0.1765 | [224a91047a3740848513aa5ab0097098.json](../technique-receipts/224a91047a3740848513aa5ab0097098.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.176` | 2.60 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.01645, critic_grad_med=0.01417, final_min_margin=0.1765 | [2f8e681955d8404193fa9d6f01cb7c36.json](../technique-receipts/2f8e681955d8404193fa9d6f01cb7c36.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | `+0.000` | 4.16 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.07964, critic_grad_med=0.0748, finite_fraction=1 | [6322361c3df24c49891b7bd190724a7a.json](../technique-receipts/6322361c3df24c49891b7bd190724a7a.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | `+0.000` | 4.08 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=0.07964, critic_grad_med=0.0748, finite_fraction=1 | [dc6a4c59c26841bb9bb56f349dd67ab2.json](../technique-receipts/dc6a4c59c26841bb9bb56f349dd67ab2.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 3.03 kJ (J-to-PASS) | critic_grad_finite=1, critic_grad_max=1.83, critic_grad_med=0.5172, finite_fraction=1 | [a3698fc973b748be93e3ea73500c97df.json](../technique-receipts/a3698fc973b748be93e3ea73500c97df.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | `-0.085` | 13.71 kJ | critic_grad_finite=1, critic_grad_max=3.936e-07, critic_grad_med=2.284e-07, finite_fraction=1 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.939` | 7.36 kJ | critic_grad_finite=1, critic_grad_max=5.94, critic_grad_med=1.229, final_min_margin=-0.7857 | [ead21b6e55ce4c559c9197f80d6be333.json](../technique-receipts/ead21b6e55ce4c559c9197f80d6be333.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | `-1.469` | 5.67 kJ | critic_grad_finite=1, critic_grad_max=0.8057, critic_grad_med=0.6687, finite_fraction=1 | [f7035514ba25444cb4d0c45a720c4e35.json](../technique-receipts/f7035514ba25444cb4d0c45a720c4e35.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **FAIL** | `-1.846` | 8.73 kJ | critic_grad_finite=1, critic_grad_max=0.7752, critic_grad_med=0.3956, finite_fraction=1 | [cdf57108b01c4137970b9d8494e4aebd.json](../technique-receipts/cdf57108b01c4137970b9d8494e4aebd.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `f59ef687` | **FAIL** | `-2.571` | 5.18 kJ | critic_grad_finite=1, critic_grad_max=1.227, critic_grad_med=0.947, finite_fraction=1 | [dc93ecaa49e74deea0540de0a131f484.json](../technique-receipts/dc93ecaa49e74deea0540de0a131f484.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | `-2.571` | 4.05 kJ | critic_grad_finite=1, critic_grad_max=0.08782, critic_grad_med=0.04766, finite_fraction=1 | [734a0ccd05cf41bb8f8eb63119ca7a0a.json](../technique-receipts/734a0ccd05cf41bb8f8eb63119ca7a0a.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | `-2.571` | 10.20 kJ | critic_grad_finite=1, critic_grad_max=0.9934, critic_grad_med=0.8876, finite_fraction=1 | [689c70a4976f4e58bdd2de7a7e0aecbf.json](../technique-receipts/689c70a4976f4e58bdd2de7a7e0aecbf.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | `-2.655` | 4.27 kJ | critic_grad_finite=1, critic_grad_max=0.0004097, critic_grad_med=0.0001973, finite_fraction=1 | [cb5d2b9eefad420da92812a4584083fe.json](../technique-receipts/cb5d2b9eefad420da92812a4584083fe.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `ded77922` | **FAIL** | `-3.116` | 5.21 kJ | critic_grad_finite=1, critic_grad_max=1.003, critic_grad_med=0.3989, finite_fraction=1 | [31ce6c41ed3a45dbb756a43c451f1401.json](../technique-receipts/31ce6c41ed3a45dbb756a43c451f1401.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | `-3.171` | 8.56 kJ | critic_grad_finite=1, critic_grad_max=0.5894, critic_grad_med=0.21, finite_fraction=1 | [8a8f956e7fc443e3b2166592b620d15a.json](../technique-receipts/8a8f956e7fc443e3b2166592b620d15a.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `557cc059` | **FAIL** | `-4.357` | 4.64 kJ | critic_grad_finite=1, critic_grad_max=1.126, critic_grad_med=0.8499, finite_fraction=1 | [d8508cbed0c74d8daa307e7e0f42fd2c.json](../technique-receipts/d8508cbed0c74d8daa307e7e0f42fd2c.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `9489f972` | **FAIL** | `-5.000` | 9.90 kJ | critic_grad_finite=1, critic_grad_max=0.001261, critic_grad_med=0.0003567, finite_fraction=1 | [d87302734f684b49b2f35549a6848838.json](../technique-receipts/d87302734f684b49b2f35549a6848838.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law2_groupnorm_and_vit_sprites_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law2_groupnorm_and_vit_sprites_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_groupnorm_and_vit_sprites_v2.json](../../../configs/forge/task-documentation/fl_law2_groupnorm_and_vit_sprites_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
