<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# DCGAN quality and speed with batch normalization and batches of 256 (`bn_dcgan_rgb32_b256_diagnostic`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* · [Law 5.1](../LAWS_HUB.md#law5_step) *(exercises)* |
| **Context only** | [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) · [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `batchnorm-critic-mode` `batchnorm-optimizer-stability` `continuous-rgb32-b256` `throughput-scaling` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `bn_dcgan_guard` / `bn_dcgan_rgb32_b256_diagnostic` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Can a BatchNorm DCGAN learn all ten classes of 32×32 RGB scenes in 1,200 updates? Compare its generated images with the target distribution for quality, diversity and class balance. Step latency is recorded separately.

> [!NOTE]
> **Protocol notes:** Train a Radford DCGAN with BatchNorm in both networks, batch size 256 and latent dimension 128. The continuous target has `med_nn / med_all > 0.50` after pooling to 8×8. The final 3 of 12 checks must each meet feature FID ≤ 55, diversity ratio 0.7–1.3, class coverage ≥ 90%, class mass TV ≤ 0.25 and spectral L1 ≤ 0.04. The 38 ms latency reference is telemetry only, from SHA-256-verified `updates.jsonl`. Use seed 0, `deterministic_orthogonal_` initialization and isolated random streams. The time limit is 600 seconds. `goal.gif` shows training.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`minimize_per_step_compute_and_memory_overhead`](../capabilities/minimize_per_step_compute_and_memory_overhead.md) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain stationary, high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, large-batch, attention-bound sequence, and mixed continuous + high-cardinality discrete conditioning workloads without excessive host-device synchronizations, avoidable autodiff dispatch overhead, or per-stratum latency growth.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Exercises` [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Exercises` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `batchnorm-critic-mode`, `batchnorm-optimizer-stability`, `continuous-rgb32-b256`, `throughput-scaling`

## Common Failure Mode

Changing the critic’s BatchNorm mode during generator updates can make the critic unreliable. Alternating between two optimizer states can stall learning. Both problems can leave the images short of the quality limits even when updates are fast.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Switching active critic BatchNorm layers to eval() during the G step causes immediate critic collapse; firing O(B^2) pixel-space transport on continuous 32x32 images degrades quality and inflates step latency telemetry; BatchNorm optimizer limit cycles or low-rank critic penalty inflation stall convergence.

- *Recommended research focus:* Close the remaining numerical gate failures on bn_dcgan_rgb32_b256_diagnostic with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for bn_dcgan_rgb32_b256_diagnostic](assets/bn_dcgan_rgb32_b256_diagnostic.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    R["RGB scenes, B=256"] --> D["BatchNorm critic"]
    G["BatchNorm generator"] --> D
    D --> Q["Check quality over the last 3 observations"]
    D -.-> T["Record latency separately"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=1024` / `z_dim=128` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=radford_bn_dcgan32, image_size=32, channels=3, base_channels=64, generator_batchnorm=True, discriminator_batchnorm=True` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `bn_dcgan_b256_diagnostic` (T1 diagnostic), `discriminator_stability` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `feature_fid` | `<=` | `55.0` |
| `pixel_diversity_ratio` | `>=` | `0.7` |
| `pixel_diversity_ratio` | `<=` | `1.3` |
| `class_coverage` | `>=` | `0.9` |
| `class_mass_tv` | `<=` | `0.25` |
| `spectral_l1` | `<=` | `0.04` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed bn_dcgan_rgb32_b256_diagnostic quality (3/3 terminal checks); B=256 latency tel | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/bn_dcgan_rgb32_b256_diagnostic.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed bn_dcgan_rgb32_b256_diagnostic quality (3/3 terminal checks); B=256 latency tel | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/bn_dcgan_rgb32_b256_diagnostic.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | failed bn_dcgan_rgb32_b256_diagnostic guard: feature_fid <= 55 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/bn_dcgan_rgb32_b256_diagnostic.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | bn_dcgan_rgb32_b256_diagnostic: clean/live scoring has no declared policy-control evidence | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `DIAG_PASS` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **E22** | `e22` | `BLOCKED` | bn_dcgan_rgb32_b256_diagnostic: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 6.74 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9684, class_mass_tv=0.1484, completed_updates=1200 | [8a378cb23a884a099b19ce3cd6224e70.json](../technique-receipts/8a378cb23a884a099b19ce3cd6224e70.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 13.04 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9479, class_mass_tv=0.1793, completed_updates=1200 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 3.46 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9913, class_mass_tv=0.08633, completed_updates=1200 | [3003d62f54884cf2ad8eea1a96cfe556.json](../technique-receipts/3003d62f54884cf2ad8eea1a96cfe556.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 6.74 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9486, class_mass_tv=0.2041, completed_updates=1200 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.49 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [607851464e5f41d0a7d424c22f82688a.json](../technique-receipts/607851464e5f41d0a7d424c22f82688a.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.18 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [20b73a759f68426a942cac5c4d24c63f.json](../technique-receipts/20b73a759f68426a942cac5c4d24c63f.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | — | 4.61 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9844, class_mass_tv=0.1051, completed_updates=1200 | [480cb2439f7e4e9ab52ac8d4ca165a9b.json](../technique-receipts/480cb2439f7e4e9ab52ac8d4ca165a9b.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | — | 5.90 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9626, class_mass_tv=0.1664, completed_updates=1200 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **PASS** | — | 36.82 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9828, class_mass_tv=0.1279, completed_updates=1200 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 6.74 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9684, class_mass_tv=0.1484, completed_updates=1200 | [8a378cb23a884a099b19ce3cd6224e70.json](../technique-receipts/8a378cb23a884a099b19ce3cd6224e70.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 13.04 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9479, class_mass_tv=0.1793, completed_updates=1200 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 3.46 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9913, class_mass_tv=0.08633, completed_updates=1200 | [3003d62f54884cf2ad8eea1a96cfe556.json](../technique-receipts/3003d62f54884cf2ad8eea1a96cfe556.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.49 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [607851464e5f41d0a7d424c22f82688a.json](../technique-receipts/607851464e5f41d0a7d424c22f82688a.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.18 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [20b73a759f68426a942cac5c4d24c63f.json](../technique-receipts/20b73a759f68426a942cac5c4d24c63f.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | — | 14.89 kJ | class_coverage=0.8, class_entropy_norm=0.7218, class_mass_tv=0.4535, completed_updates=1200 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 8.17 kJ | class_coverage=1, class_entropy_norm=0.944, class_mass_tv=0.2217, completed_updates=1200 | [22db97d82d4640f5ba7291f673075acd.json](../technique-receipts/22db97d82d4640f5ba7291f673075acd.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | — | 13.50 kJ | class_coverage=1, class_entropy_norm=0.9508, class_mass_tv=0.2055, completed_updates=1200 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 4.69 kJ | class_coverage=1, class_entropy_norm=0.988, class_mass_tv=0.09375, completed_updates=1200 | [c8e77b62d5414680b8c8110b61e430b6.json](../technique-receipts/c8e77b62d5414680b8c8110b61e430b6.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | — | 6.65 kJ | class_coverage=1, class_entropy_norm=0.9882, class_mass_tv=0.1025, completed_updates=1200 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | — | 4.61 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9844, class_mass_tv=0.1051, completed_updates=1200 | [480cb2439f7e4e9ab52ac8d4ca165a9b.json](../technique-receipts/480cb2439f7e4e9ab52ac8d4ca165a9b.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 6.74 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9684, class_mass_tv=0.1484, completed_updates=1200 | [8a378cb23a884a099b19ce3cd6224e70.json](../technique-receipts/8a378cb23a884a099b19ce3cd6224e70.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 3.46 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9913, class_mass_tv=0.08633, completed_updates=1200 | [3003d62f54884cf2ad8eea1a96cfe556.json](../technique-receipts/3003d62f54884cf2ad8eea1a96cfe556.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.49 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [607851464e5f41d0a7d424c22f82688a.json](../technique-receipts/607851464e5f41d0a7d424c22f82688a.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.18 kJ (J-to-PASS) | class_coverage=1, class_entropy_norm=0.9831, class_mass_tv=0.1152, completed_updates=1200 | [20b73a759f68426a942cac5c4d24c63f.json](../technique-receipts/20b73a759f68426a942cac5c4d24c63f.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | — | 10.95 kJ | class_coverage=0.8, class_entropy_norm=0.7132, class_mass_tv=0.4604, completed_updates=1200 | [2a6be7dd7b0b43ada7b7a89d3482c3b2.json](../technique-receipts/2a6be7dd7b0b43ada7b7a89d3482c3b2.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 8.17 kJ | class_coverage=1, class_entropy_norm=0.944, class_mass_tv=0.2217, completed_updates=1200 | [22db97d82d4640f5ba7291f673075acd.json](../technique-receipts/22db97d82d4640f5ba7291f673075acd.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 4.69 kJ | class_coverage=1, class_entropy_norm=0.988, class_mass_tv=0.09375, completed_updates=1200 | [c8e77b62d5414680b8c8110b61e430b6.json](../technique-receipts/c8e77b62d5414680b8c8110b61e430b6.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["bn_dcgan_rgb32_b256_diagnostic"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "bn_dcgan_rgb32_b256_diagnostic")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json)
- Source code: [benchmarks/toy_audit/api_bn_dcgan_rgb32.py](../../../benchmarks/toy_audit/api_bn_dcgan_rgb32.py)
- Source code: [experiments/forge/bn_dcgan_guard.py](../../../experiments/forge/bn_dcgan_guard.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/bn_dcgan_rgb32_b256_diagnostic.json](../../../configs/forge/task-documentation/bn_dcgan_rgb32_b256_diagnostic.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_bn_dcgan_rgb32.py](../../../benchmarks/toy_audit/api_bn_dcgan_rgb32.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/bn_dcgan_guard.py](../../../experiments/forge/bn_dcgan_guard.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
