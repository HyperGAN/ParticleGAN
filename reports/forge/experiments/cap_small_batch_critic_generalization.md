<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Small-batch critic generalization with two or four images per update (`cap_small_batch_critic_generalization`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(isolates)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Direct tests** | [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `small-batch-b2-b4` `finite-sample-memorization` `batch-size-starved-regularization` `unmodified-gan-trainer` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `slider_coverage` / `cap_small_batch_critic_generalization` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `3200` steps |

## What This Experiment Tests

Does a critic still generalize when it sees just two images per update? First compare fresh images and a fixed set of 256 at batch size 4. Then keep the fixed set and halve the batch size to 2. All three arms use the same large critic architecture.

> [!NOTE]
> **Protocol notes:** Each arm runs 3,200 public `GANTrainer` updates on 32×32 RGB scenes with a 3.16M-parameter critic. The generator uses GroupNorm to avoid relying on batch statistics. All required limits must hold for the last 3 of 16 checks. Use 128 Gaussian mixture particles (σ = 0.25, latent dimension 64), seed 0, `deterministic_orthogonal_` initialization and isolated, checkpointed random streams. The time limit is 1,800 seconds. `goal.gif` shows training.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`resist_finite_sample_critic_memorization`](../capabilities/resist_finite_sample_critic_memorization.md) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
  Declared gate metrics include `finite_b4_r_v`, `finite_b4_acc_gap`, `finite_b4_nn_gen_ratio`, `finite_b2_r_v`, `finite_b2_acc_gap`, `finite_b2_nn_gen_ratio`, `finite_b2_critic_slope_med`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.4: Finite-Sample Potential Generalization & Empirical-Peak Smoothness](../LAWS_HUB.md#law2_gen)** — `Isolates` [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Dataset Empirical-Support Generalization](../LAWS_HUB.md#principle-empirical-generalization)** (`empirical-generalization`) — `Isolates` ([empirical-generalization theory](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Does an overcapacity learner trained on a finite dataset D_N ~ P_Y generalize to the continuous population measure P_Y rather than memorizing empirical atoms P_hat_N (even at full-batch B = N), without blurring genuinely discrete atomic supports?
- **Edge-case tags:** `small-batch-b2-b4`, `finite-sample-memorization`, `batch-size-starved-regularization`, `unmodified-gan-trainer`

## Common Failure Mode

A penalty that relies on neighbors in the same batch can stop working when only two images are available. In the batch-of-two arm, a normalized score gap `r_v` above 0.45, a train–test accuracy gap above 0.25 or a nearest-neighbor novelty ratio below 0.85 would miss a generalization limit.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Batch-size-starved regularizers that skip below B < 8 or collapse pairwise distances at B=2 trigger severe small-batch collapse (v20 finite_b2_feature_fid = 5992.7, class_coverage = 0.10); v21 reduces B=2 FID 78x to 76.37 with healthy r_v = 0.039 and acc_gap = 0.0078, but remains above the <= 45.0 feature FID ceiling across small-batch arms.

- *Recommended research focus:* Improve small-batch (B=2, B=4) RGB32 sample quality to satisfy feature_fid <= 45.0 with one unchanged global recipe while preserving B >= 64 parity.

## Visual Schematic

![Target and protocol schematic for cap_small_batch_critic_generalization](assets/cap_small_batch_critic_generalization.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    S["Large critic on RGB images"] --> A["Fresh stream, B=4"]
    S --> B["256 fixed images, B=4"]
    S --> C["256 fixed images, B=2"]
    A --> Q["Check held-out quality and generalization"]
    B --> Q
    C --> Q
    Q --> G["All arms must pass the final 3 checks"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `3200` steps |
| Batch Size | `4` |
| Particles / Latent Dim | `P=128` / `z_dim=64` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `channels=3, critic_base_channels=128, family=radford_gn_gen48_lean_gn_res_critic32_small_batch, generator_base_channels=48, image_size=32` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `slider_coverage_rev27` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `stream_b4_feature_fid` | `<=` | `45.0` |
| `stream_b4_class_coverage` | `>=` | `0.9` |
| `stream_b4_nn_gen_ratio` | `>=` | `0.85` |
| `stream_b4_critic_slope_med` | `>=` | `0.01` |
| `finite_b4_feature_fid` | `<=` | `45.0` |
| `finite_b4_pixel_diversity_ratio` | `>=` | `0.75` |
| `finite_b4_pixel_diversity_ratio` | `<=` | `1.25` |
| `finite_b4_class_coverage` | `>=` | `0.9` |
| `finite_b4_nn_gen_ratio` | `>=` | `0.85` |
| `finite_b4_r_v` | `<=` | `0.45` |
| `finite_b4_acc_gap` | `<=` | `0.25` |
| `finite_b4_critic_slope_med` | `>=` | `0.01` |
| `finite_b2_feature_fid` | `<=` | `45.0` |
| `finite_b2_pixel_diversity_ratio` | `>=` | `0.75` |
| `finite_b2_pixel_diversity_ratio` | `<=` | `1.25` |
| `finite_b2_class_coverage` | `>=` | `0.9` |
| `finite_b2_nn_gen_ratio` | `>=` | `0.85` |
| `finite_b2_r_v` | `<=` | `0.45` |
| `finite_b2_acc_gap` | `<=` | `0.25` |
| `finite_b2_critic_slope_med` | `>=` | `0.01` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v21` | **FAIL** | Missed stream_b4_feature_fid <= 45.0, finite_b4_feature_fid <= 45.0, finite_b2_feature_fid <= 45.0, finite_b2_r_v <= 0.45, finite_b2_class_coverage >= 0.9 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_small_batch_critic_generalization.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_small_batch_critic_generalization"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_small_batch_critic_generalization")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_small_batch_critic_generalization.json](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json)
- Source code: [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py)
- Source code: [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_small_batch_critic_generalization.json](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_small_batch_critic_generalization.json](../../../configs/forge/task-documentation/cap_small_batch_critic_generalization.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
