<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization (`fl_law4_cond_scale_shock_and_nvfp4`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.3](../LAWS_HUB.md#law2_deriv) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) · [Can a model learn with four-bit or eight-bit numbers?](../capabilities/tolerate_low_precision_quantization_noise.md) |
| **Context only** | [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `scale-span-7-decades` `scale-equivariance` `nvfp4-4bit-quantization` `mantissa-exponent-step` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_cond_scale_shock_and_nvfp4` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Calibrated paired twin testing Law 4.2 scale homogeneity and low-precision survivability: Arm A trains scale-matched ScaledOutputGenerator twins on 1e-4 vs 1e+3 4-mode targets (spanning 7 decades without cold-shrinkage init mismatch), while Arm B trains N(2, 0.5^2) under particlegan.low_precision NVFP4 E2M1 software emulation.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 800 updates, paired Arm A scale-matched 1e-4/1e+3 twins + Arm B NVFP4 EmulatedLinear).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.
  Declared gate metrics include `low_scale_modes`, `low_scale_hq`, `high_scale_modes`, `high_scale_hq`, `scale_sw1_parity`.
- **[`tolerate_low_precision_quantization_noise`](../capabilities/tolerate_low_precision_quantization_noise.md) — Low-Precision Quantized Training Tolerance** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Converge faithfully under coarse low-precision arithmetic (such as 8-bit MXFP8 and 4-bit NVFP4 microscaling formats) despite sub-ULP rounding, representable quantum step stalls, and reduced dynamic range.
  Declared gate metrics include `nvfp4_ks`, `nvfp4_std_ratio`, `nvfp4_mean_err`.

### Exercises (Contextual)

- **[`preserve_mixed_derivative_faithfulness`](../capabilities/preserve_mixed_derivative_faithfulness.md) — Unbiased Mixed Second-Order Derivative Faithfulness** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Enforce spatial slope regularization faithfully through mixed parameter-input derivatives (d^2 D / d_psi d_x) across smooth and piecewise-linear architectures (including attention and group-normalized critics) and low-precision arithmetic without kink-impulse corruption, ULP cancellation, or nonlinear probe Jensen bias.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** — `Exercises` [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) [Can a model learn with four-bit or eight-bit numbers?](../capabilities/tolerate_low_precision_quantization_noise.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `scale-span-7-decades`, `scale-equivariance`, `nvfp4-4bit-quantization`, `mantissa-exponent-step`

## Common Failure Mode

Unscaled eps floors or non-homogeneous gradient normalizers break parity across 7 orders of magnitude, while microscopic per-step updates stall below the 4-bit NVFP4 representable quantum grid.

## Visual Schematic

![Target and protocol schematic for fl_law4_cond_scale_shock_and_nvfp4](assets/fl_law4_cond_scale_shock_and_nvfp4.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=128, z=4)"] --> G["Generator G(z)"]
    G --> M["NVFP4 Software-Ref Quantization"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_cond_scale_shock_and_nvfp4 (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_scaled_two_scale_and_nvfp4, low_scale=0.0001, high_scale=1000.0, nvfp4_format=nvfp4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `low_scale_modes` | `==` | `4` |
| `low_scale_hq` | `>=` | `0.85` |
| `high_scale_modes` | `==` | `4` |
| `high_scale_hq` | `>=` | `0.85` |
| `scale_sw1_parity` | `<=` | `0.08` |
| `nvfp4_ks` | `<=` | `0.08` |
| `nvfp4_std_ratio` | `>=` | `0.85` |
| `nvfp4_std_ratio` | `<=` | `1.2` |
| `nvfp4_mean_err` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **Axiom** | `axiom-v6` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_scale_shock_and_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law4_cond_scale_shock_and_nvfp4.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.164` | 4.73 kJ (J-to-PASS) | final_min_margin=0.167, finite_fraction=1, high_scale_hq=0.9976, high_scale_modes=4 | [715d5399172f45fc9de2d27a5882b175.json](../technique-receipts/715d5399172f45fc9de2d27a5882b175.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.157` | 5.69 kJ (J-to-PASS) | final_min_margin=0.1572, finite_fraction=1, high_scale_hq=0.999, high_scale_modes=4 | [5112143e10634d63868b6c6b89d9c8c5.json](../technique-receipts/5112143e10634d63868b6c6b89d9c8c5.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.149` | 5.04 kJ (J-to-PASS) | final_min_margin=0.1492, finite_fraction=1, high_scale_hq=0.998, high_scale_modes=4 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.145` | 7.12 kJ (J-to-PASS) | final_min_margin=0.1455, finite_fraction=1, high_scale_hq=0.9985, high_scale_modes=4 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [11d320d00a754a39b42e9e952a99fc54.json](../technique-receipts/11d320d00a754a39b42e9e952a99fc54.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [5e6d9586e5144c4aa272b2e358a695b5.json](../technique-receipts/5e6d9586e5144c4aa272b2e358a695b5.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.137` | 3.66 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=0.9985, high_scale_modes=4 | [a3b55ae17ffe47a79ea2907e5e237180.json](../technique-receipts/a3b55ae17ffe47a79ea2907e5e237180.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.164` | 4.73 kJ (J-to-PASS) | final_min_margin=0.167, finite_fraction=1, high_scale_hq=0.9976, high_scale_modes=4 | [715d5399172f45fc9de2d27a5882b175.json](../technique-receipts/715d5399172f45fc9de2d27a5882b175.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.157` | 5.69 kJ (J-to-PASS) | final_min_margin=0.1572, finite_fraction=1, high_scale_hq=0.999, high_scale_modes=4 | [5112143e10634d63868b6c6b89d9c8c5.json](../technique-receipts/5112143e10634d63868b6c6b89d9c8c5.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.145` | 7.12 kJ (J-to-PASS) | final_min_margin=0.1455, finite_fraction=1, high_scale_hq=0.9985, high_scale_modes=4 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.144` | 7.22 kJ (J-to-PASS) | final_min_margin=0.1438, finite_fraction=1, high_scale_hq=0.9971, high_scale_modes=4 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [11d320d00a754a39b42e9e952a99fc54.json](../technique-receipts/11d320d00a754a39b42e9e952a99fc54.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [5e6d9586e5144c4aa272b2e358a695b5.json](../technique-receipts/5e6d9586e5144c4aa272b2e358a695b5.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.137` | 3.66 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=0.9985, high_scale_modes=4 | [a3b55ae17ffe47a79ea2907e5e237180.json](../technique-receipts/a3b55ae17ffe47a79ea2907e5e237180.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.136` | 6.67 kJ (J-to-PASS) | final_min_margin=0.1356, finite_fraction=1, high_scale_hq=0.998, high_scale_modes=4 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.123` | 5.12 kJ (J-to-PASS) | final_min_margin=0.1232, finite_fraction=1, high_scale_hq=0.9937, high_scale_modes=4 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-1.602` | 7.14 kJ | final_min_margin=-1.243, finite_fraction=1, high_scale_hq=0.6719, high_scale_modes=4 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-33.143` | 9.42 kJ | final_min_margin=-25.12, finite_fraction=1, high_scale_hq=0.2041, high_scale_modes=1 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.164` | 4.73 kJ (J-to-PASS) | final_min_margin=0.167, finite_fraction=1, high_scale_hq=0.9976, high_scale_modes=4 | [715d5399172f45fc9de2d27a5882b175.json](../technique-receipts/715d5399172f45fc9de2d27a5882b175.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.157` | 5.69 kJ (J-to-PASS) | final_min_margin=0.1572, finite_fraction=1, high_scale_hq=0.999, high_scale_modes=4 | [5112143e10634d63868b6c6b89d9c8c5.json](../technique-receipts/5112143e10634d63868b6c6b89d9c8c5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [11d320d00a754a39b42e9e952a99fc54.json](../technique-receipts/11d320d00a754a39b42e9e952a99fc54.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.137` | 3.37 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=1, high_scale_modes=4 | [5e6d9586e5144c4aa272b2e358a695b5.json](../technique-receipts/5e6d9586e5144c4aa272b2e358a695b5.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.137` | 3.66 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, high_scale_hq=0.9985, high_scale_modes=4 | [a3b55ae17ffe47a79ea2907e5e237180.json](../technique-receipts/a3b55ae17ffe47a79ea2907e5e237180.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law4_cond_scale_shock_and_nvfp4"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law4_cond_scale_shock_and_nvfp4")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_cond_scale_shock_and_nvfp4.json](../../../configs/forge/task-documentation/fl_law4_cond_scale_shock_and_nvfp4.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
