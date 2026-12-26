<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain (`ae_ddgan_gaussian_chain_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) · [Can one update improve two nearly opposing objectives?](../capabilities/resolve_multi_objective_pareto_conflict.md) · [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) · [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `conditional-chain` `latent-diffusion` `multi-objective-conflict` `oracle-free` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `public_api_model_toy_v2` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `2500` steps |

## What This Experiment Tests

Clean oracle-free v2 AE-DDGAN Gaussian chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and zero host-owned whitening, target-mean cluster tethering, or div_loss.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 Law 3 anchor (2,500 updates, 600s timeout); preserves legacy model_ae_ddgan_gaussian_chain untouched.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`resolve_multi_objective_pareto_conflict`](../capabilities/resolve_multi_objective_pareto_conflict.md) — Multi-Objective Pareto Conflict Resolution** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Co-optimize competing composite objectives simultaneously (such as autoencoder/VAE reconstruction or auxiliary chain losses paired with adversarial transport) without near-antiparallel gradient conflict stalling either objective.
- **[`invert_bidirectional_encoder_fibers`](../capabilities/invert_bidirectional_encoder_fibers.md) — Bidirectional Encoder Fiber Inversion & Posterior Preservation** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Maintain faithful bidirectional encoder-generator correspondence (E(x) <-> G(z)), including continuous intra-mode round-trip inversion G(E(x)) approx x without centroid snapping, discrete 1-to-1 bijection, and variational/autoencoder posterior non-collapse and KL-ELBO identity.
- **[`recover_anisotropic_local_covariance`](../capabilities/recover_anisotropic_local_covariance.md) — Anisotropic Local Covariance Recovery** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover rotated, high-aspect-ratio (condition number >> 1) per-mode local covariance geometry and conserve local mass and variance under arbitrary orthogonal O(d) rotations rather than collapsing local spread onto an isotropic trace or axis-aligned diagonal.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** — `Exercises` [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Can one update improve two nearly opposing objectives?](../capabilities/resolve_multi_objective_pareto_conflict.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `conditional-chain`, `latent-diffusion`, `multi-objective-conflict`, `oracle-free`

## Common Failure Mode

Removing host-side cluster tethering exposes true AE-DDGAN coordinate drift: recipes must maintain faithful conditioned transition slices and ancestral distributions through the public API alone.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Removing host-side cluster tethering exposes true AE-DDGAN coordinate drift: recipes must maintain faithful conditioned transition slices and ancestral distributions through the public API alone.

- *Recommended research focus:* Close the remaining numerical gate failures on ae_ddgan_gaussian_chain_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for ae_ddgan_gaussian_chain_v2](assets/ae_ddgan_gaussian_chain_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    X["Real Data x0"] --> E["Particle AE Encoder E(x)"]
    E --> P["Prior: mog (sigma=0.25, P=128, z=4)"]
    P --> G["4-Step Latent DDGAN Chain G(x_t, z, t)"]
    G --> Dec["AE Decoder"]
    Dec --> D["Conditional Critic D(x_{t-1}, x_t, t)"]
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
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `final_projection_cdf` | `<=` | `0.2` |
| `final_normalized_mean` | `<=` | `0.45` |
| `final_covariance_eigen_min` | `>=` | `0.65` |
| `final_covariance_eigen_max` | `<=` | `1.4` |
| `t1_q0_projection_cdf` | `<=` | `0.26` |
| `t1_q0_normalized_mean` | `<=` | `0.65` |
| `t1_q0_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q0_covariance_eigen_max` | `<=` | `1.8` |
| `t1_q1_projection_cdf` | `<=` | `0.26` |
| `t1_q1_normalized_mean` | `<=` | `0.65` |
| `t1_q1_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q1_covariance_eigen_max` | `<=` | `1.8` |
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
| `paired_nmse` | `<=` | `0.1` |
| `paired_worst_axis_nrmse` | `<=` | `0.25` |
| `paired_shuffled_gain` | `>=` | `3.0` |
| `paired_reverse_steps` | `==` | `4` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/ae_ddgan_gaussian_chain_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/ae_ddgan_gaussian_chain_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/ae_ddgan_gaussian_chain_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **E22** | `e22` | `BLOCKED` | ae_ddgan_gaussian_chain_v2: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/ae_ddgan_gaussian_chain_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/ae_ddgan_gaussian_chain_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **PASS** | — | 8.63 kJ (J-to-PASS) | final_covariance_eigen_max=0.9428, final_covariance_eigen_min=0.9265, final_normalized_mean=0.03915, final_projection_cdf=0.03377 | [42a1db892453480b9b8d2ef04b5bf574.json](../technique-receipts/42a1db892453480b9b8d2ef04b5bf574.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 4.17 kJ (J-to-PASS) | final_covariance_eigen_max=0.9605, final_covariance_eigen_min=0.8782, final_normalized_mean=0.1048, final_projection_cdf=0.06108 | [089d7796a19446a893b8ee7cfd714acf.json](../technique-receipts/089d7796a19446a893b8ee7cfd714acf.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 5.04 kJ (J-to-PASS) | final_covariance_eigen_max=0.9288, final_covariance_eigen_min=0.8985, final_normalized_mean=0.1088, final_projection_cdf=0.06162 | [15f332d762af47be82dc4489246d4878.json](../technique-receipts/15f332d762af47be82dc4489246d4878.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 4.70 kJ (J-to-PASS) | final_covariance_eigen_max=0.9288, final_covariance_eigen_min=0.8985, final_normalized_mean=0.1088, final_projection_cdf=0.06162 | [5650adc69feb466db37e05f5330d5555.json](../technique-receipts/5650adc69feb466db37e05f5330d5555.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 3.55 kJ (J-to-PASS) | final_covariance_eigen_max=1.005, final_covariance_eigen_min=0.9312, final_normalized_mean=0.1251, final_projection_cdf=0.06376 | [7fc12d28bb9640b8a46f7c3832b3dad1.json](../technique-receipts/7fc12d28bb9640b8a46f7c3832b3dad1.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 3.69 kJ (J-to-PASS) | final_covariance_eigen_max=1.005, final_covariance_eigen_min=0.9312, final_normalized_mean=0.1251, final_projection_cdf=0.06376 | [9d877ae3722847a8904a14baa6587cdb.json](../technique-receipts/9d877ae3722847a8904a14baa6587cdb.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 3.69 kJ (J-to-PASS) | final_covariance_eigen_max=1.005, final_covariance_eigen_min=0.9312, final_normalized_mean=0.1251, final_projection_cdf=0.06376 | [9f504e630dcb45099a6b158d29a5034a.json](../technique-receipts/9f504e630dcb45099a6b158d29a5034a.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **FAIL** | — | 7.54 kJ | final_covariance_eigen_max=0.9594, final_covariance_eigen_min=0.8659, final_normalized_mean=0.01502, final_projection_cdf=0.04216 | [f5e78f4d23834e75b3e9961aab87e101.json](../technique-receipts/f5e78f4d23834e75b3e9961aab87e101.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 9.74 kJ | final_covariance_eigen_max=0.7042, final_covariance_eigen_min=0.6529, final_normalized_mean=0.04004, final_projection_cdf=0.07513 | [e5acea4461f2497cb3e16e5579b413b7.json](../technique-receipts/e5acea4461f2497cb3e16e5579b413b7.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | — | 12.53 kJ | final_covariance_eigen_max=0.9298, final_covariance_eigen_min=0.8894, final_normalized_mean=0.1001, final_projection_cdf=0.05115 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | — | 4.06 kJ | final_covariance_eigen_max=0.9809, final_covariance_eigen_min=0.5678, final_normalized_mean=0.2326, final_projection_cdf=0.1583 | [49ede7701bce4303b21e09e1ea16498d.json](../technique-receipts/49ede7701bce4303b21e09e1ea16498d.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | — | 3.27 kJ | final_covariance_eigen_max=1.324, final_covariance_eigen_min=0.6328, final_normalized_mean=0.6094, final_projection_cdf=0.2123 | [3d1dfef2c5df4807b5840ba35988cb64.json](../technique-receipts/3d1dfef2c5df4807b5840ba35988cb64.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | — | 2.25 kJ | final_covariance_eigen_max=1.072, final_covariance_eigen_min=0.7876, final_normalized_mean=0.524, final_projection_cdf=0.1962 | [f4d034c2258346cfa0ce2dbf7f790b66.json](../technique-receipts/f4d034c2258346cfa0ce2dbf7f790b66.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | — | 2.37 kJ | final_covariance_eigen_max=1.061, final_covariance_eigen_min=0.7316, final_normalized_mean=0.09696, final_projection_cdf=0.06021 | [d4a5c14e429f4e6a9cb10575cd652bdf.json](../technique-receipts/d4a5c14e429f4e6a9cb10575cd652bdf.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | — | 5.04 kJ | final_covariance_eigen_max=0.8775, final_covariance_eigen_min=0.7038, final_normalized_mean=0.05992, final_projection_cdf=0.07545 | [67b2e0a196654240a71924220fb36258.json](../technique-receipts/67b2e0a196654240a71924220fb36258.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | — | 8.26 kJ | final_covariance_eigen_max=0.9956, final_covariance_eigen_min=0.9145, final_normalized_mean=0.08804, final_projection_cdf=0.04155 | [9ad597f73c9c430bbe4062cb6bb559b2.json](../technique-receipts/9ad597f73c9c430bbe4062cb6bb559b2.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 4.57 kJ | final_covariance_eigen_max=0.7831, final_covariance_eigen_min=0.663, final_normalized_mean=0.2104, final_projection_cdf=0.1136 | [a56bab63644647e5ac7b156ad61931ee.json](../technique-receipts/a56bab63644647e5ac7b156ad61931ee.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../../axiom/axiom-v4-failure-analysis.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["ae_ddgan_gaussian_chain_v2"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json)
- Source code: [benchmarks/toy_audit/api_model_ae_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ae_ddgan_v2.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_model_ae_ddgan.py](../../../benchmarks/toy_audit/api_model_ae_ddgan.py)
- Source code: [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py)
- Source code: [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/task-documentation/ae_ddgan_gaussian_chain_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ae_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ae_ddgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ae_ddgan.py](../../../benchmarks/toy_audit/api_model_ae_ddgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
