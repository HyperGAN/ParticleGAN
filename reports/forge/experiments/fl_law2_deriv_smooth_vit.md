<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness (`fl_law2_deriv_smooth_vit`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(isolates)* · [Law 2.3](../LAWS_HUB.md#law2_deriv) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* |
| **Direct tests** | [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) · [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `groupnorm-vit-critic` `double-backward-ad` `mixed-derivative-bias` `smooth-silu-sdpa` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `aligned_laws` / `fl_law2_deriv_smooth_vit` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Standalone Law 2.3 mixed-derivative faithfulness probe on a smooth SiLU+GELU ResNet+GroupNorm+Patch-4 ViT critic (eliminating LeakyReLU finite-difference kink confounding and decoupled from Law 2.1 sprite convergence): verifies K=32 stateless forked-RNG cosine alignment between the critic regularizer's parameter gradients and exact RoR (penalty_grad_cos_ror >= 0.90) with finite, bounded whitened slopes.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 600 updates, B=32, P=64, K=32 stateless RoR gradient alignment).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`bound_critic_slope_and_logit_gauge`](../capabilities/bound_critic_slope_and_logit_gauge.md) — Bounded Critic Slope and Logit Gauge at a Fixed Scale** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Maintain an informative median input gradient, bounded upper-tail gradient and bounded average logit offset on the sampled critic inputs at the declared data scale.
  Declared gate metrics include `critic_whitened_slope_med`, `critic_whitened_slope_p99`, `critic_logit_gauge_abs`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
- **[`preserve_mixed_derivative_faithfulness`](../capabilities/preserve_mixed_derivative_faithfulness.md) — Unbiased Mixed Second-Order Derivative Faithfulness** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Enforce spatial slope regularization faithfully through mixed parameter-input derivatives (d^2 D / d_psi d_x) across smooth and piecewise-linear architectures (including attention and group-normalized critics) and low-precision arithmetic without kink-impulse corruption, ULP cancellation, or nonlinear probe Jensen bias.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Isolates` [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) · `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** — `Exercises` [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `groupnorm-vit-critic`, `double-backward-ad`, `mixed-derivative-bias`, `smooth-silu-sdpa`

## Common Failure Mode

A directionally wrong or inactive penalty can fail penalty_grad_cos_ror >= 0.90. Multiplying an exact penalty gradient by 100 preserves its direction and passes the cosine gate.

## Visual Schematic

![Target and protocol schematic for fl_law2_deriv_smooth_vit](assets/fl_law2_deriv_smooth_vit.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: fl_law2_deriv_smooth_vit (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=smooth_silu_resnet_gn_vit_sprites32, image_size=32, channels=3, gen_channels=32, critic_channels=16, vit_dim=32, vit_heads=4, patch_size=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T2 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_finite` | `==` | `1.0` |
| `critic_whitened_slope_p99` | `<=` | `4.0` |
| `critic_whitened_slope_med` | `>=` | `0.001` |
| `critic_logit_gauge_abs` | `<=` | `1.0` |
| `penalty_grad_cos_ror` | `>=` | `0.9` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law2_deriv_smooth_vit gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law2_deriv_smooth_vit.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law2_deriv_smooth_vit gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law2_deriv_smooth_vit.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law2_deriv_smooth_vit gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law2_deriv_smooth_vit.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | aligned_laws task fl_law2_deriv_smooth_vit requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **E22** | `e22` | `BLOCKED` | fl_law2_deriv_smooth_vit: clean/live scoring has no declared policy-control evidence and s | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.104` | 1.24 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3794, critic_whitened_slope_med=0.09483, critic_whitened_slope_p99=0.3797 | [fc3d17b7c1054db7be9b69b45635dd99.json](../technique-receipts/fc3d17b7c1054db7be9b69b45635dd99.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.102` | 1.45 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3257, critic_whitened_slope_med=0.1553, critic_whitened_slope_p99=0.2878 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.097` | 2.12 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.6052, critic_whitened_slope_med=0.05678, critic_whitened_slope_p99=0.4938 | [281326a00a024381b18f39421ef6822d.json](../technique-receipts/281326a00a024381b18f39421ef6822d.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.091` | 1.71 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.09036, critic_whitened_slope_med=0.1554, critic_whitened_slope_p99=0.3097 | [835807744a744d08b615e894cec234fc.json](../technique-receipts/835807744a744d08b615e894cec234fc.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.088` | 1.78 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.01762, critic_whitened_slope_med=0.1577, critic_whitened_slope_p99=0.2163 | [02fece2751a244899df9e74459c2413d.json](../technique-receipts/02fece2751a244899df9e74459c2413d.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.082` | 3.67 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.02802, critic_whitened_slope_med=0.1855, critic_whitened_slope_p99=0.4711 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.047` | 5.69 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.004725, critic_whitened_slope_med=0.07176, critic_whitened_slope_p99=0.149 | [452673a2582049bc8533e401b1e48427.json](../technique-receipts/452673a2582049bc8533e401b1e48427.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.111` | 604 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.1219, critic_whitened_slope_med=0.01051, critic_whitened_slope_p99=0.02915 | [091fc0b5f75c4b51a622a155444cf571.json](../technique-receipts/091fc0b5f75c4b51a622a155444cf571.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.111` | 916 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.06242, critic_whitened_slope_med=0.009742, critic_whitened_slope_p99=0.0645 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.104` | 1.24 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3794, critic_whitened_slope_med=0.09483, critic_whitened_slope_p99=0.3797 | [fc3d17b7c1054db7be9b69b45635dd99.json](../technique-receipts/fc3d17b7c1054db7be9b69b45635dd99.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.102` | 1.51 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3257, critic_whitened_slope_med=0.1553, critic_whitened_slope_p99=0.2878 | [0606c370c209495bbcb1724f3b36d0c8.json](../technique-receipts/0606c370c209495bbcb1724f3b36d0c8.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.097` | 841 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.4078, critic_whitened_slope_med=0.134, critic_whitened_slope_p99=0.4871 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.097` | 2.12 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.6052, critic_whitened_slope_med=0.05678, critic_whitened_slope_p99=0.4938 | [281326a00a024381b18f39421ef6822d.json](../technique-receipts/281326a00a024381b18f39421ef6822d.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.091` | 1.71 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.09036, critic_whitened_slope_med=0.1554, critic_whitened_slope_p99=0.3097 | [835807744a744d08b615e894cec234fc.json](../technique-receipts/835807744a744d08b615e894cec234fc.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.089` | 644 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3935, critic_whitened_slope_med=0.1114, critic_whitened_slope_p99=0.7721 | [06fa634771eb47aeb213d266f953b9b0.json](../technique-receipts/06fa634771eb47aeb213d266f953b9b0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.088` | 1.78 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.01762, critic_whitened_slope_med=0.1577, critic_whitened_slope_p99=0.2163 | [02fece2751a244899df9e74459c2413d.json](../technique-receipts/02fece2751a244899df9e74459c2413d.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.082` | 3.67 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.02802, critic_whitened_slope_med=0.1855, critic_whitened_slope_p99=0.4711 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.047` | 5.69 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.004725, critic_whitened_slope_med=0.07176, critic_whitened_slope_p99=0.149 | [452673a2582049bc8533e401b1e48427.json](../technique-receipts/452673a2582049bc8533e401b1e48427.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | `-0.017` | 4.76 kJ | critic_grad_finite=1, critic_logit_gauge_abs=0.2494, critic_whitened_slope_med=0.04821, critic_whitened_slope_p99=0.1257 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-0.111` | 5.07 kJ | critic_grad_finite=1, critic_logit_gauge_abs=0.5529, critic_whitened_slope_med=0.2551, critic_whitened_slope_p99=0.2801 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | `-2.506` | 3.62 kJ | critic_grad_finite=1, critic_logit_gauge_abs=1.143, critic_whitened_slope_med=0.1002, critic_whitened_slope_p99=0.1666 | [5a54b2e2c37e43fdb2fafc546966d6a2.json](../technique-receipts/5a54b2e2c37e43fdb2fafc546966d6a2.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | `INCOMPLETE` | — | — | — | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.111` | 604 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.1219, critic_whitened_slope_med=0.01051, critic_whitened_slope_p99=0.02915 | [091fc0b5f75c4b51a622a155444cf571.json](../technique-receipts/091fc0b5f75c4b51a622a155444cf571.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.104` | 1.24 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3794, critic_whitened_slope_med=0.09483, critic_whitened_slope_p99=0.3797 | [fc3d17b7c1054db7be9b69b45635dd99.json](../technique-receipts/fc3d17b7c1054db7be9b69b45635dd99.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.102` | 1.51 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3257, critic_whitened_slope_med=0.1553, critic_whitened_slope_p99=0.2878 | [0606c370c209495bbcb1724f3b36d0c8.json](../technique-receipts/0606c370c209495bbcb1724f3b36d0c8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.097` | 2.12 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.6052, critic_whitened_slope_med=0.05678, critic_whitened_slope_p99=0.4938 | [281326a00a024381b18f39421ef6822d.json](../technique-receipts/281326a00a024381b18f39421ef6822d.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.091` | 1.71 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.09036, critic_whitened_slope_med=0.1554, critic_whitened_slope_p99=0.3097 | [835807744a744d08b615e894cec234fc.json](../technique-receipts/835807744a744d08b615e894cec234fc.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.089` | 644 J (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.3935, critic_whitened_slope_med=0.1114, critic_whitened_slope_p99=0.7721 | [06fa634771eb47aeb213d266f953b9b0.json](../technique-receipts/06fa634771eb47aeb213d266f953b9b0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.088` | 1.78 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.01762, critic_whitened_slope_med=0.1577, critic_whitened_slope_p99=0.2163 | [02fece2751a244899df9e74459c2413d.json](../technique-receipts/02fece2751a244899df9e74459c2413d.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.047` | 5.69 kJ (J-to-PASS) | critic_grad_finite=1, critic_logit_gauge_abs=0.004725, critic_whitened_slope_med=0.07176, critic_whitened_slope_p99=0.149 | [452673a2582049bc8533e401b1e48427.json](../technique-receipts/452673a2582049bc8533e401b1e48427.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | `-2.506` | 3.62 kJ | critic_grad_finite=1, critic_logit_gauge_abs=1.143, critic_whitened_slope_med=0.1002, critic_whitened_slope_p99=0.1666 | [5a54b2e2c37e43fdb2fafc546966d6a2.json](../technique-receipts/5a54b2e2c37e43fdb2fafc546966d6a2.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law2_deriv_smooth_vit"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law2_deriv_smooth_vit")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_deriv_smooth_vit.json](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_deriv_smooth_vit.json](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_deriv_smooth_vit.json](../../../configs/forge/task-documentation/fl_law2_deriv_smooth_vit.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
