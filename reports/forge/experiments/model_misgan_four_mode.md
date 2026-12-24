<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data (`model_misgan_four_mode`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.1](../LAWS_HUB.md#law3_obs) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) · [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `masked-observation` `neural-imputer` `8d-subspace` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `public_api_model_toy` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Compact public-API MisGAN learning a 4-mode distribution embedded in 8D and its block sensor-dropout mask law strictly from incomplete observations, plus a stochastic neural imputer verified on held-out queries.

> [!NOTE]
> **Protocol notes:** Research diagnostic model-mode MisGAN task (4 modes on 8D Hadamard subspace).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`recover_partially_observed_distribution`](../capabilities/recover_partially_observed_distribution.md) — Partial & Masked Observation Distribution Recovery** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover the complete uncorrupted target distribution from randomly masked, block-dropped, or partially observed finite batches (with independent masks M_1 perp M_2) without scale-erasing normalization distortion or independent-mask shrinkage toward p * E[Y].

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** — `Exercises` [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `masked-observation`, `neural-imputer`, `8d-subspace`

## Common Failure Mode

An imputer can collapse to one branch or overwrite observed entries. Complete-mode centroids and two-atom conditional draws retain enough spread between modes to pass despite losing within-mode variation.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Leaking mask gradients into data generation or collapsing imputer uncertainty produces off-plane points or overwrites observed coordinates.

- *Recommended research focus:* Close the remaining numerical gate failures on model_misgan_four_mode with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for model_misgan_four_mode](assets/model_misgan_four_mode.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    Obs["Incomplete 8D Data (x * m, m)"] --> Dx["Data Critic D_x (detached m)"]
    Obs --> Dm["Mask Critic D_m"]
    P["Prior: mog (sigma=0.025, P=64, z=2)"] --> Gx["Data Generator G_x"]
    Gm["Mask Generator G_m"] --> Dm
    Gx --> Dx
    Obs --> Gi["Neural Imputer G_i(x*m, m, z_i)"]
    Gi --> Di["Imputer Critic D_i"]
    Di --> Gate["Gate: transfer_sustained (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=64` / `z_dim=2` |
| Sampling Law | `task_model_kernel_and_posterior_without_serving_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `discriminator_stability` (T4 stretch), `misgan-bispf-research-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `modes` | `>=` | `4` |
| `hq` | `>=` | `0.9` |
| `mass_tv` | `<=` | `0.1` |
| `off_plane` | `<=` | `0.04` |
| `mask_tv` | `<=` | `0.05` |
| `imputer_observed_error` | `<=` | `1e-06` |
| `imputer_accuracy` | `>=` | `0.94` |
| `ambiguous_hq` | `>=` | `0.9` |
| `ambiguous_mass_tv` | `<=` | `0.12` |
| `ambiguous_query_coverage` | `>=` | `0.9` |
| `ambiguous_std_ratio` | `>=` | `0.7` |
| `ambiguous_std_ratio` | `<=` | `1.3` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/model_misgan_four_mode.gif) |
| **Unified** | `unified-v22` | **FAIL** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/model_misgan_four_mode.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/model_misgan_four_mode.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four-mode MisGAN cannot execute the intact recipe mechanisms: latent_damping_max_rate | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **E22** | `e22` | `BLOCKED` | model_misgan_four_mode: clean/live scoring has no declared policy-control evidence and ser | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `BLOCKED` | four-mode MisGAN cannot execute the intact recipe mechanisms: output_noise_std, input_nois | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `BLOCKED` | four-mode MisGAN cannot execute the intact recipe mechanisms: output_noise_std, input_nois | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | — |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 13.38 kJ | ambiguous_hq=0, ambiguous_mass_tv=0.9568, ambiguous_query_coverage=0, ambiguous_std_ratio=0.05609 | [9988bc362d334df1a313fb19a2fb4552.json](../technique-receipts/9988bc362d334df1a313fb19a2fb4552.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | — | 17.71 kJ | ambiguous_hq=0.002686, ambiguous_mass_tv=0.9717, ambiguous_query_coverage=0, ambiguous_std_ratio=0.03889 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | — | 4.59 kJ | ambiguous_hq=0.04663, ambiguous_mass_tv=0.3728, ambiguous_query_coverage=0.25, ambiguous_std_ratio=0.8028 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | — | 15.14 kJ | ambiguous_hq=0.772, ambiguous_mass_tv=0.1917, ambiguous_query_coverage=1, ambiguous_std_ratio=0.8871 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 11.43 kJ | ambiguous_hq=0.9304, ambiguous_mass_tv=0.4465, ambiguous_query_coverage=0, ambiguous_std_ratio=0.4571 | [8ab138ff2ee747d0bebbaa12271a756b.json](../technique-receipts/8ab138ff2ee747d0bebbaa12271a756b.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | — | 15.43 kJ | ambiguous_hq=0.9553, ambiguous_mass_tv=0.304, ambiguous_query_coverage=1, ambiguous_std_ratio=0.804 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | — | 9.98 kJ | ambiguous_hq=0.9304, ambiguous_mass_tv=0.4465, ambiguous_query_coverage=0, ambiguous_std_ratio=0.4571 | [f5d7e3417739445ca4f7ab34a924dafb.json](../technique-receipts/f5d7e3417739445ca4f7ab34a924dafb.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **FAIL** | — | 14.98 kJ | ambiguous_hq=0.9553, ambiguous_mass_tv=0.304, ambiguous_query_coverage=1, ambiguous_std_ratio=0.804 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | — | 12.84 kJ | ambiguous_hq=0.3484, ambiguous_mass_tv=0.4392, ambiguous_query_coverage=0, ambiguous_std_ratio=0.5395 | [2ca5f9281a0140dab0849c11efc97ad6.json](../technique-receipts/2ca5f9281a0140dab0849c11efc97ad6.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | — | 9.28 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [75b66abf54c041a7a304e5e509b81260.json](../technique-receipts/75b66abf54c041a7a304e5e509b81260.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | — | 9.55 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [b89a0badc889474f854c74e642d05d34.json](../technique-receipts/b89a0badc889474f854c74e642d05d34.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | — | 8.95 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [c4fc8eae5a504065a7a86549895d3b2c.json](../technique-receipts/c4fc8eae5a504065a7a86549895d3b2c.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 3.97 kJ | ambiguous_hq=0.0009766, ambiguous_mass_tv=0.541, ambiguous_query_coverage=0, ambiguous_std_ratio=0.188 | [80690c0533494a279d3dd6ece1b1f696.json](../technique-receipts/80690c0533494a279d3dd6ece1b1f696.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | — | 5.25 kJ | ambiguous_hq=0.0004883, ambiguous_mass_tv=0.2617, ambiguous_query_coverage=1, ambiguous_std_ratio=0.302 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 13.38 kJ | ambiguous_hq=0, ambiguous_mass_tv=0.9568, ambiguous_query_coverage=0, ambiguous_std_ratio=0.05609 | [9988bc362d334df1a313fb19a2fb4552.json](../technique-receipts/9988bc362d334df1a313fb19a2fb4552.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | — | 9.97 kJ | ambiguous_hq=0.9946, ambiguous_mass_tv=0.499, ambiguous_query_coverage=0, ambiguous_std_ratio=0.07955 | [b3edd48585bc46da96dc6b3ee70eb6eb.json](../technique-receipts/b3edd48585bc46da96dc6b3ee70eb6eb.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 11.43 kJ | ambiguous_hq=0.9304, ambiguous_mass_tv=0.4465, ambiguous_query_coverage=0, ambiguous_std_ratio=0.4571 | [8ab138ff2ee747d0bebbaa12271a756b.json](../technique-receipts/8ab138ff2ee747d0bebbaa12271a756b.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | — | 9.98 kJ | ambiguous_hq=0.9304, ambiguous_mass_tv=0.4465, ambiguous_query_coverage=0, ambiguous_std_ratio=0.4571 | [f5d7e3417739445ca4f7ab34a924dafb.json](../technique-receipts/f5d7e3417739445ca4f7ab34a924dafb.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | — | 12.84 kJ | ambiguous_hq=0.3484, ambiguous_mass_tv=0.4392, ambiguous_query_coverage=0, ambiguous_std_ratio=0.5395 | [2ca5f9281a0140dab0849c11efc97ad6.json](../technique-receipts/2ca5f9281a0140dab0849c11efc97ad6.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | — | 9.28 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [75b66abf54c041a7a304e5e509b81260.json](../technique-receipts/75b66abf54c041a7a304e5e509b81260.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | — | 9.55 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [b89a0badc889474f854c74e642d05d34.json](../technique-receipts/b89a0badc889474f854c74e642d05d34.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | — | 8.95 kJ | ambiguous_hq=0.8035, ambiguous_mass_tv=0.3083, ambiguous_query_coverage=0.9375, ambiguous_std_ratio=0.7591 | [c4fc8eae5a504065a7a86549895d3b2c.json](../technique-receipts/c4fc8eae5a504065a7a86549895d3b2c.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 3.97 kJ | ambiguous_hq=0.0009766, ambiguous_mass_tv=0.541, ambiguous_query_coverage=0, ambiguous_std_ratio=0.188 | [80690c0533494a279d3dd6ece1b1f696.json](../technique-receipts/80690c0533494a279d3dd6ece1b1f696.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../misgan-bispf/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["model_misgan_four_mode"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/model_misgan_four_mode.json](../../../configs/forge/tasks/model_misgan_four_mode.json)
- Source code: [benchmarks/toy_audit/api_model_misgan.py](../../../benchmarks/toy_audit/api_model_misgan.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/model_toy_adapter.py](../../../experiments/forge/model_toy_adapter.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)
- Source code: [particlegan/recipe_compat.py](../../../particlegan/recipe_compat.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/model_misgan_four_mode.json](../../../configs/forge/tasks/model_misgan_four_mode.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/model_misgan_four_mode.json](../../../configs/forge/task-documentation/model_misgan_four_mode.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_misgan.py](../../../benchmarks/toy_audit/api_model_misgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/model_toy_adapter.py](../../../experiments/forge/model_toy_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/recipe_compat.py](../../../particlegan/recipe_compat.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
