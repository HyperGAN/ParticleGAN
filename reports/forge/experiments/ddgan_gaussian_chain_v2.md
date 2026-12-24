<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain (`ddgan_gaussian_chain_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(isolates)* |
| **Direct tests** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Context only** | [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `conditional-chain` `oracle-free` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `public_api_model_toy_v2` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `2500` steps |

## What This Experiment Tests

Clean oracle-free v2 DDGAN Gaussian chain testing public conditional reverse transitions and final ancestral distribution accuracy with calibrated terminal_observations=1 and zero host-owned target-variance div_loss.

> [!NOTE]
> **Protocol notes:** Clean oracle-free v2 benchmark (2,500 updates, 600s timeout); preserves legacy model_ddgan_gaussian_chain untouched.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
  Declared gate metrics include `t1_q0_projection_cdf`, `t1_q0_normalized_mean`, `t1_q0_covariance_eigen_min`, `t1_q0_covariance_eigen_max`, `t1_q1_projection_cdf`, `t1_q1_normalized_mean`, `t1_q1_covariance_eigen_min`, `t1_q1_covariance_eigen_max`, `t2_q0_projection_cdf`, `t2_q0_normalized_mean`, `t2_q0_covariance_eigen_min`, `t2_q0_covariance_eigen_max`, `t2_q1_projection_cdf`, `t2_q1_normalized_mean`, `t2_q1_covariance_eigen_min`, `t2_q1_covariance_eigen_max`, `t3_q0_projection_cdf`, `t3_q0_normalized_mean`, `t3_q0_covariance_eigen_min`, `t3_q0_covariance_eigen_max`, `t3_q1_projection_cdf`, `t3_q1_normalized_mean`, `t3_q1_covariance_eigen_min`, `t3_q1_covariance_eigen_max`, `t4_q0_projection_cdf`, `t4_q0_normalized_mean`, `t4_q0_covariance_eigen_min`, `t4_q0_covariance_eigen_max`, `t4_q1_projection_cdf`, `t4_q1_normalized_mean`, `t4_q1_covariance_eigen_min`, `t4_q1_covariance_eigen_max`.

### Exercises (Contextual)

- **[`recover_anisotropic_local_covariance`](../capabilities/recover_anisotropic_local_covariance.md) — Anisotropic Local Covariance Recovery** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover rotated, high-aspect-ratio (condition number >> 1) per-mode local covariance geometry and conserve local mass and variance under arbitrary orthogonal O(d) rotations rather than collapsing local spread onto an isotropic trace or axis-aligned diagonal.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Isolates` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `conditional-chain`, `oracle-free`

## Common Failure Mode

Recipes that relied on host-side variance penalties underestimate conditional spread or drift away from the correlated Gaussian transition kernel.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Recipes that relied on host-side variance penalties underestimate conditional spread or drift away from the correlated Gaussian transition kernel.

- *Recommended research focus:* Close the remaining numerical gate failures on ddgan_gaussian_chain_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for ddgan_gaussian_chain_v2](assets/ddgan_gaussian_chain_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=4)"] --> G["4-Step Reverse Chain G(x_t, z, t)"]
    G --> D["Conditional Critic D(x_{t-1}, x_t, t)"]
    D --> Gate["Gate: transfer_sustained (2500 steps, 1 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `2500` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `task_model_kernel_and_posterior_without_serving_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T2 required), `r4-occam-ablation-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `final_projection_cdf` | `<=` | `0.12` |
| `final_normalized_mean` | `<=` | `0.25` |
| `final_covariance_eigen_min` | `>=` | `0.65` |
| `final_covariance_eigen_max` | `<=` | `1.4` |
| `t1_q0_projection_cdf` | `<=` | `0.26` |
| `t1_q0_normalized_mean` | `<=` | `0.45` |
| `t1_q0_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t1_q1_projection_cdf` | `<=` | `0.26` |
| `t1_q1_normalized_mean` | `<=` | `0.45` |
| `t1_q1_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q1_covariance_eigen_max` | `<=` | `1.4` |
| `t2_q0_projection_cdf` | `<=` | `0.2` |
| `t2_q0_normalized_mean` | `<=` | `0.35` |
| `t2_q0_covariance_eigen_min` | `>=` | `0.6` |
| `t2_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t2_q1_projection_cdf` | `<=` | `0.2` |
| `t2_q1_normalized_mean` | `<=` | `0.35` |
| `t2_q1_covariance_eigen_min` | `>=` | `0.6` |
| `t2_q1_covariance_eigen_max` | `<=` | `1.4` |
| `t3_q0_projection_cdf` | `<=` | `0.12` |
| `t3_q0_normalized_mean` | `<=` | `0.25` |
| `t3_q0_covariance_eigen_min` | `>=` | `0.65` |
| `t3_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t3_q1_projection_cdf` | `<=` | `0.12` |
| `t3_q1_normalized_mean` | `<=` | `0.25` |
| `t3_q1_covariance_eigen_min` | `>=` | `0.65` |
| `t3_q1_covariance_eigen_max` | `<=` | `1.4` |
| `t4_q0_projection_cdf` | `<=` | `0.12` |
| `t4_q0_normalized_mean` | `<=` | `0.25` |
| `t4_q0_covariance_eigen_min` | `>=` | `0.65` |
| `t4_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t4_q1_projection_cdf` | `<=` | `0.12` |
| `t4_q1_normalized_mean` | `<=` | `0.25` |
| `t4_q1_covariance_eigen_min` | `>=` | `0.65` |
| `t4_q1_covariance_eigen_max` | `<=` | `1.4` |
| `panel_count` | `==` | `8` |
| `samples_per_panel` | `>=` | `2048` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/ddgan_gaussian_chain_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/ddgan_gaussian_chain_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/ddgan_gaussian_chain_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **E22** | `e22` | `BLOCKED` | ddgan_gaussian_chain_v2: clean/live scoring has no declared policy-control evidence and se | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.32 kJ (J-to-PASS) | final_covariance_eigen_max=1.178, final_covariance_eigen_min=1.017, final_normalized_mean=0.09729, final_projection_cdf=0.05557 | [ebef31abde4c40fc824a4df27dbba290.json](../technique-receipts/ebef31abde4c40fc824a4df27dbba290.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 3.26 kJ (J-to-PASS) | final_covariance_eigen_max=1.132, final_covariance_eigen_min=1.022, final_normalized_mean=0.08489, final_projection_cdf=0.04871 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 2.16 kJ (J-to-PASS) | final_covariance_eigen_max=1.135, final_covariance_eigen_min=0.9494, final_normalized_mean=0.02395, final_projection_cdf=0.03013 | [1a681950e63a4b76ad20fbcf726217e8.json](../technique-receipts/1a681950e63a4b76ad20fbcf726217e8.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 2.71 kJ (J-to-PASS) | final_covariance_eigen_max=1.142, final_covariance_eigen_min=1.004, final_normalized_mean=0.08707, final_projection_cdf=0.05858 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [f6fd2aa225a14da0a2c85675fe5d0196.json](../technique-receipts/f6fd2aa225a14da0a2c85675fe5d0196.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 1.99 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [011a3f84a28245e8a1c03e18b0454cc0.json](../technique-receipts/011a3f84a28245e8a1c03e18b0454cc0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [3d7d56cae20443e1a6dd1b88081e8682.json](../technique-receipts/3d7d56cae20443e1a6dd1b88081e8682.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | — | 2.20 kJ (J-to-PASS) | final_covariance_eigen_max=1.099, final_covariance_eigen_min=0.9131, final_normalized_mean=0.04371, final_projection_cdf=0.02818 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 2.35 kJ (J-to-PASS) | final_covariance_eigen_max=1.178, final_covariance_eigen_min=1.017, final_normalized_mean=0.09729, final_projection_cdf=0.05557 | [75446665afcb4286a64254aed1441706.json](../technique-receipts/75446665afcb4286a64254aed1441706.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | — | 2.92 kJ (J-to-PASS) | final_covariance_eigen_max=1.132, final_covariance_eigen_min=1.022, final_normalized_mean=0.08489, final_projection_cdf=0.04871 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.32 kJ (J-to-PASS) | final_covariance_eigen_max=1.178, final_covariance_eigen_min=1.017, final_normalized_mean=0.09729, final_projection_cdf=0.05557 | [ebef31abde4c40fc824a4df27dbba290.json](../technique-receipts/ebef31abde4c40fc824a4df27dbba290.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 3.26 kJ (J-to-PASS) | final_covariance_eigen_max=1.132, final_covariance_eigen_min=1.022, final_normalized_mean=0.08489, final_projection_cdf=0.04871 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 2.16 kJ (J-to-PASS) | final_covariance_eigen_max=1.135, final_covariance_eigen_min=0.9494, final_normalized_mean=0.02395, final_projection_cdf=0.03013 | [1a681950e63a4b76ad20fbcf726217e8.json](../technique-receipts/1a681950e63a4b76ad20fbcf726217e8.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [f6fd2aa225a14da0a2c85675fe5d0196.json](../technique-receipts/f6fd2aa225a14da0a2c85675fe5d0196.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 1.99 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [011a3f84a28245e8a1c03e18b0454cc0.json](../technique-receipts/011a3f84a28245e8a1c03e18b0454cc0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [3d7d56cae20443e1a6dd1b88081e8682.json](../technique-receipts/3d7d56cae20443e1a6dd1b88081e8682.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 8.40 kJ | final_covariance_eigen_max=0.7191, final_covariance_eigen_min=0.6757, final_normalized_mean=0.05614, final_projection_cdf=0.07872 | [9592a587b3ee48809bbcca122fd9f1eb.json](../technique-receipts/9592a587b3ee48809bbcca122fd9f1eb.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | — | 10.90 kJ | final_covariance_eigen_max=0.7191, final_covariance_eigen_min=0.6758, final_normalized_mean=0.05606, final_projection_cdf=0.07878 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | — | 3.40 kJ | final_covariance_eigen_max=1.29, final_covariance_eigen_min=0.506, final_normalized_mean=0.4986, final_projection_cdf=0.2142 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 3.53 kJ | final_covariance_eigen_max=1.143, final_covariance_eigen_min=0.8658, final_normalized_mean=0.2645, final_projection_cdf=0.09222 | [987b6bf8975b4c4ca2febcdacca76dc3.json](../technique-receipts/987b6bf8975b4c4ca2febcdacca76dc3.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | — | 4.82 kJ | final_covariance_eigen_max=1.134, final_covariance_eigen_min=0.922, final_normalized_mean=0.249, final_projection_cdf=0.08351 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 1.67 kJ (J-to-PASS) | final_covariance_eigen_max=1.11, final_covariance_eigen_min=0.9327, final_normalized_mean=0.04377, final_projection_cdf=0.02719 | [7afbca5fa537418ebc67ba0f521cc9fd.json](../technique-receipts/7afbca5fa537418ebc67ba0f521cc9fd.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 2.35 kJ (J-to-PASS) | final_covariance_eigen_max=1.178, final_covariance_eigen_min=1.017, final_normalized_mean=0.09729, final_projection_cdf=0.05557 | [75446665afcb4286a64254aed1441706.json](../technique-receipts/75446665afcb4286a64254aed1441706.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 2.32 kJ (J-to-PASS) | final_covariance_eigen_max=1.178, final_covariance_eigen_min=1.017, final_normalized_mean=0.09729, final_projection_cdf=0.05557 | [ebef31abde4c40fc824a4df27dbba290.json](../technique-receipts/ebef31abde4c40fc824a4df27dbba290.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 2.16 kJ (J-to-PASS) | final_covariance_eigen_max=1.135, final_covariance_eigen_min=0.9494, final_normalized_mean=0.02395, final_projection_cdf=0.03013 | [1a681950e63a4b76ad20fbcf726217e8.json](../technique-receipts/1a681950e63a4b76ad20fbcf726217e8.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [f6fd2aa225a14da0a2c85675fe5d0196.json](../technique-receipts/f6fd2aa225a14da0a2c85675fe5d0196.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 1.99 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [011a3f84a28245e8a1c03e18b0454cc0.json](../technique-receipts/011a3f84a28245e8a1c03e18b0454cc0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.00 kJ (J-to-PASS) | final_covariance_eigen_max=1.114, final_covariance_eigen_min=0.947, final_normalized_mean=0.03663, final_projection_cdf=0.03204 | [3d7d56cae20443e1a6dd1b88081e8682.json](../technique-receipts/3d7d56cae20443e1a6dd1b88081e8682.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 8.40 kJ | final_covariance_eigen_max=0.7191, final_covariance_eigen_min=0.6757, final_normalized_mean=0.05614, final_projection_cdf=0.07872 | [9592a587b3ee48809bbcca122fd9f1eb.json](../technique-receipts/9592a587b3ee48809bbcca122fd9f1eb.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 3.53 kJ | final_covariance_eigen_max=1.143, final_covariance_eigen_min=0.8658, final_normalized_mean=0.2645, final_projection_cdf=0.09222 | [987b6bf8975b4c4ca2febcdacca76dc3.json](../technique-receipts/987b6bf8975b4c4ca2febcdacca76dc3.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../../axiom/axiom-v4-failure-analysis.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["ddgan_gaussian_chain_v2"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json)
- Source code: [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/ddgan_gaussian_chain_v2.json](../../../configs/forge/task-documentation/ddgan_gaussian_chain_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
