<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Scalar Gaussian NVFP4 Quantized Training (`precision_gaussian_nvfp4`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.3](../LAWS_HUB.md#law2_deriv) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Can a model learn with four-bit or eight-bit numbers?](../capabilities/tolerate_low_precision_quantization_noise.md) |
| **Context only** | [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) · [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `low-precision-quantization` `nvfp4` `scalar-1d` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `transfer_vector` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Extreme 4-bit quantization stress test training N(2, 0.5^2) through software-reference NVFP4 (E2M1 with micro-block scaling) across FPROP, DGRAD, and WGRAD without losing distribution accuracy (KS <= 0.05).

> [!NOTE]
> **Protocol notes:** Tier-1 stretch benchmark using emulated NVFP4 Linear layers; native kernel parity remains unverified.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`tolerate_low_precision_quantization_noise`](../capabilities/tolerate_low_precision_quantization_noise.md) — Low-Precision Quantized Training Tolerance** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Converge faithfully under coarse low-precision arithmetic (such as 8-bit MXFP8 and 4-bit NVFP4 microscaling formats) despite sub-ULP rounding, representable quantum step stalls, and reduced dynamic range.
  Declared gate metrics include `mean_error_sigma`, `std_ratio`, `cdf_ks`.

### Exercises (Contextual)

- **[`preserve_mixed_derivative_faithfulness`](../capabilities/preserve_mixed_derivative_faithfulness.md) — Unbiased Mixed Second-Order Derivative Faithfulness** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Enforce spatial slope regularization faithfully through mixed parameter-input derivatives (d^2 D / d_psi d_x) across smooth and piecewise-linear architectures (including attention and group-normalized critics) and low-precision arithmetic without kink-impulse corruption, ULP cancellation, or nonlinear probe Jensen bias.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.
- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.

## Laws & Edge Cases Targeted

- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** — `Exercises` [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Can a model learn with four-bit or eight-bit numbers?](../capabilities/tolerate_low_precision_quantization_noise.md) · `Exercises` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `low-precision-quantization`, `nvfp4`, `scalar-1d`

## Common Failure Mode

Severe 4-bit quantization noise destroys fine gradient signals, breaks finite-difference critic penalties via ULP rounding, or stalls convergence on small step updates.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): No full-budget family evidence has been registered. A matched FP32 diagnostic separates baseline learning failures from precision sensitivity. Native kernel and higher-order autograd parity remain unverified.

- *Recommended research focus:* Run the unchanged selected family recipes through the optional Tier 1 tasks and their FP32 control under the expanded reservation budget. Diagnose failed bounds before changing one global recipe; native validation is a separate step.

## Visual Schematic

![Target and protocol schematic for precision_gaussian_nvfp4](assets/precision_gaussian_nvfp4.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=256, z=2)"] --> G["Generator G(z)"]
    G --> M["NVFP4 Software-Ref Quantization"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: transfer_sustained (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T2 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `sample_count` | `>=` | `4096` |
| `finite_fraction` | `==` | `1.0` |
| `mean_error_sigma` | `<=` | `0.2` |
| `std_ratio` | `>=` | `0.8` |
| `std_ratio` | `<=` | `1.2` |
| `cdf_ks` | `<=` | `0.05` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/precision_gaussian_nvfp4.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/precision_gaussian_nvfp4.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/precision_gaussian_nvfp4.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/precision_gaussian_nvfp4.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | — |
| **E22** | `e22` | `BLOCKED` | precision_gaussian_nvfp4: clean/live scoring has no declared policy-control evidence and s | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/precision_gaussian_nvfp4.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/precision_gaussian_nvfp4.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/precision_gaussian_nvfp4.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/precision_gaussian_nvfp4.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/precision_gaussian_nvfp4.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.08 kJ (J-to-PASS) | cdf_ks=0.04373, finite_fraction=1, mean=2, mean_error_sigma=0.0002289 | [c485e3e0bab44be4a02f3afbfcd5b67f.json](../technique-receipts/c485e3e0bab44be4a02f3afbfcd5b67f.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 3.53 kJ (J-to-PASS) | cdf_ks=0.02304, finite_fraction=1, mean=1.998, mean_error_sigma=0.003279 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 4.45 kJ (J-to-PASS) | cdf_ks=0.03821, finite_fraction=1, mean=2.025, mean_error_sigma=0.05027 | [172b23f6f79b43a3886104496306cbe3.json](../technique-receipts/172b23f6f79b43a3886104496306cbe3.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 3.68 kJ (J-to-PASS) | cdf_ks=0.04453, finite_fraction=1, mean=2.017, mean_error_sigma=0.03472 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.56 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [263fded9fc4c45fbbc37ef7a0cb9a19b.json](../technique-receipts/263fded9fc4c45fbbc37ef7a0cb9a19b.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.67 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [9d37f181102942c787cba4a4760172f8.json](../technique-receipts/9d37f181102942c787cba4a4760172f8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.80 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [c3e620923357453285da63d5cc2d7702.json](../technique-receipts/c3e620923357453285da63d5cc2d7702.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 2.39 kJ (J-to-PASS) | cdf_ks=0.02731, finite_fraction=1, mean=2, mean_error_sigma=0.0005379 | [b97e410dc98c42648dcb7bac47b444ea.json](../technique-receipts/b97e410dc98c42648dcb7bac47b444ea.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.08 kJ (J-to-PASS) | cdf_ks=0.04373, finite_fraction=1, mean=2, mean_error_sigma=0.0002289 | [c485e3e0bab44be4a02f3afbfcd5b67f.json](../technique-receipts/c485e3e0bab44be4a02f3afbfcd5b67f.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 3.53 kJ (J-to-PASS) | cdf_ks=0.02304, finite_fraction=1, mean=1.998, mean_error_sigma=0.003279 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 4.45 kJ (J-to-PASS) | cdf_ks=0.03821, finite_fraction=1, mean=2.025, mean_error_sigma=0.05027 | [172b23f6f79b43a3886104496306cbe3.json](../technique-receipts/172b23f6f79b43a3886104496306cbe3.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.56 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [263fded9fc4c45fbbc37ef7a0cb9a19b.json](../technique-receipts/263fded9fc4c45fbbc37ef7a0cb9a19b.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.67 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [9d37f181102942c787cba4a4760172f8.json](../technique-receipts/9d37f181102942c787cba4a4760172f8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.80 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [c3e620923357453285da63d5cc2d7702.json](../technique-receipts/c3e620923357453285da63d5cc2d7702.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 6.85 kJ | cdf_ks=0.04965, finite_fraction=1, mean=1.94, mean_error_sigma=0.1197 | [db897ea0f2dd43e2ae8912fdad7afc5d.json](../technique-receipts/db897ea0f2dd43e2ae8912fdad7afc5d.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | — | 9.01 kJ | cdf_ks=0.05565, finite_fraction=1, mean=1.991, mean_error_sigma=0.01841 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | — | 9.09 kJ | cdf_ks=0.4203, finite_fraction=1, mean=2.288, mean_error_sigma=0.5761 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | — | 10.50 kJ | cdf_ks=0.03281, finite_fraction=1, mean=2.004, mean_error_sigma=0.007637 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | — | 10.73 kJ | cdf_ks=0.06009, finite_fraction=1, mean=2.014, mean_error_sigma=0.02783 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 4.80 kJ | cdf_ks=0.06388, finite_fraction=1, mean=2.021, mean_error_sigma=0.04197 | [f4ad236b948647c69b0f811efb13929e.json](../technique-receipts/f4ad236b948647c69b0f811efb13929e.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | — | 6.32 kJ | cdf_ks=0.05601, finite_fraction=1, mean=2.035, mean_error_sigma=0.07041 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 3.17 kJ (J-to-PASS) | cdf_ks=0.02445, finite_fraction=1, mean=2.005, mean_error_sigma=0.01096 | [49ff39355eef4c7481b2539da9988009.json](../technique-receipts/49ff39355eef4c7481b2539da9988009.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 3.51 kJ (J-to-PASS) | cdf_ks=0.02445, finite_fraction=1, mean=2.005, mean_error_sigma=0.01096 | [75cf6fee992144ad8201efb64d1fb532.json](../technique-receipts/75cf6fee992144ad8201efb64d1fb532.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 2.39 kJ (J-to-PASS) | cdf_ks=0.02731, finite_fraction=1, mean=2, mean_error_sigma=0.0005379 | [b97e410dc98c42648dcb7bac47b444ea.json](../technique-receipts/b97e410dc98c42648dcb7bac47b444ea.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.08 kJ (J-to-PASS) | cdf_ks=0.04373, finite_fraction=1, mean=2, mean_error_sigma=0.0002289 | [c485e3e0bab44be4a02f3afbfcd5b67f.json](../technique-receipts/c485e3e0bab44be4a02f3afbfcd5b67f.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 4.45 kJ (J-to-PASS) | cdf_ks=0.03821, finite_fraction=1, mean=2.025, mean_error_sigma=0.05027 | [172b23f6f79b43a3886104496306cbe3.json](../technique-receipts/172b23f6f79b43a3886104496306cbe3.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.56 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [263fded9fc4c45fbbc37ef7a0cb9a19b.json](../technique-receipts/263fded9fc4c45fbbc37ef7a0cb9a19b.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.67 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [9d37f181102942c787cba4a4760172f8.json](../technique-receipts/9d37f181102942c787cba4a4760172f8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.80 kJ (J-to-PASS) | cdf_ks=0.04526, finite_fraction=1, mean=2.024, mean_error_sigma=0.04754 | [c3e620923357453285da63d5cc2d7702.json](../technique-receipts/c3e620923357453285da63d5cc2d7702.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 6.85 kJ | cdf_ks=0.04965, finite_fraction=1, mean=1.94, mean_error_sigma=0.1197 | [db897ea0f2dd43e2ae8912fdad7afc5d.json](../technique-receipts/db897ea0f2dd43e2ae8912fdad7afc5d.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **FAIL** | — | 8.63 kJ | cdf_ks=0.05298, finite_fraction=1, mean=2.018, mean_error_sigma=0.0365 | [4fa7023593164abfaf74a9845b33fd10.json](../technique-receipts/4fa7023593164abfaf74a9845b33fd10.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `e059aad6` | **FAIL** | — | 5.88 kJ | cdf_ks=0.0932, finite_fraction=1, mean=2.027, mean_error_sigma=0.05478 | [c781335ec69740b89459457599c01478.json](../technique-receipts/c781335ec69740b89459457599c01478.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | — | 7.47 kJ | cdf_ks=0.04071, finite_fraction=1, mean=2.019, mean_error_sigma=0.03704 | [16241caaefa74cc4a1b69550f29affa5.json](../technique-receipts/16241caaefa74cc4a1b69550f29affa5.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 4.80 kJ | cdf_ks=0.06388, finite_fraction=1, mean=2.021, mean_error_sigma=0.04197 | [f4ad236b948647c69b0f811efb13929e.json](../technique-receipts/f4ad236b948647c69b0f811efb13929e.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["precision_gaussian_nvfp4"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "precision_gaussian_nvfp4")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/precision_gaussian_nvfp4.json](../../../configs/forge/tasks/precision_gaussian_nvfp4.json)
- Source code: [benchmarks/toy_audit/gaussian1d_quality.py](../../../benchmarks/toy_audit/gaussian1d_quality.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)
- Source code: [benchmarks/transfer_suite/vector_tasks.py](../../../benchmarks/transfer_suite/vector_tasks.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/precision_gaussian_nvfp4.json](../../../configs/forge/tasks/precision_gaussian_nvfp4.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/precision_gaussian_nvfp4.json](../../../configs/forge/task-documentation/precision_gaussian_nvfp4.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/gaussian1d_quality.py](../../../benchmarks/toy_audit/gaussian1d_quality.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/vector_tasks.py](../../../benchmarks/transfer_suite/vector_tasks.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
