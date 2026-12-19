<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Small-Batch (B=4, B=2) Finite-Sample RGB32 Critic Generalization (`cap_small_batch_critic_generalization`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(isolates)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Problem Capabilities** | **Isolates:** [`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) · **Exercises:** [`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope), [`maintain_two_player_timescale_balance`](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `small-batch-b2-b4` `finite-sample-memorization` `batch-size-starved-regularization` `unmodified-gan-trainer` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `slider_coverage` / `cap_small_batch_critic_generalization` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `3200` steps |

## What This Experiment Tests

Three-arm small-batch 32x32x3 RGB finite-sample generalization probe executed through unmodified public GANTrainer using a GroupNorm generator (RadfordGNGenerator, eliminating BatchNorm collapse at B=2): contrasts streaming B=4, finite N=256 at B=4, and finite N=256 at B=2 with an overcapacity 3.16M-parameter critic (>12,300 params/sample). Isolates whether finite-sample anti-memorization regularization remains active and unbiased when minibatch size drops to B=4 or B=2.

> [!NOTE]
> **Protocol notes:** Public-API 3-arm small-batch GANTrainer probe (3,200 updates across Stream B=4, Finite B=4, Finite B=2, N=256, P=128, z_dim=64, MoG prior sigma=0.25, 16 checkpoints, min_stable=3, 1,800s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
  Declared gate metrics include `finite_b4_r_v`, `finite_b4_acc_gap`, `finite_b4_nn_gen_ratio`, `finite_b2_r_v`, `finite_b2_acc_gap`, `finite_b2_nn_gen_ratio`, `finite_b2_critic_slope_med`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with an anchored additive logit gauge across coordinate rescalings, diverse normalization/attention critics, and 2D-vs-4D tensor reshapes.
- **[`maintain_two_player_timescale_balance`](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` ([Law 2.1 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 2.4: Finite-Sample Potential Generalization & Empirical-Peak Smoothness](../LAWS_HUB.md#law2_gen)** — `Isolates` ([Law 2.4 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` ([Law 4.3 theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Dataset Empirical-Support Generalization](../LAWS_HUB.md#principle-empirical-generalization)** (`empirical-generalization`) — `Isolates` ([empirical-generalization theory](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Does an overcapacity learner trained on a finite dataset D_N ~ P_Y generalize to the continuous population measure P_Y rather than memorizing empirical atoms P_hat_N (even at full-batch B = N), without blurring genuinely discrete atomic supports?
- **Edge-case tags:** `small-batch-b2-b4`, `finite-sample-memorization`, `batch-size-starved-regularization`, `unmodified-gan-trainer`

## Common Failure Mode

Anti-memorization penalties that require large same-batch neighbor pools (e.g., skipping when B < 8 or collapsing pairwise distances at B=2) silently turn off under small batches, causing rapid training-atom memorization (finite_b2_r_v > 0.45, finite_b2_acc_gap > 0.25, finite_b2_nn_gen_ratio < 0.85).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Batch-size-starved regularizers that skip below B < 8 or collapse pairwise distances at B=2 trigger severe small-batch collapse (v20 finite_b2_feature_fid = 5992.7, class_coverage = 0.10); v21 reduces B=2 FID 78x to 76.37 with healthy r_v = 0.039 and acc_gap = 0.0078, but remains above the <= 45.0 feature FID ceiling across small-batch arms.

- *Recommended research focus:* Improve small-batch (B=2, B=4) RGB32 sample quality to satisfy feature_fid <= 45.0 with one unchanged global recipe while preserving B >= 64 parity.

## Visual Schematic

![Target and protocol schematic for cap_small_batch_critic_generalization](assets/cap_small_batch_critic_generalization.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=64)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_small_batch_critic_generalization (3200 steps, 3 sustained)"]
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
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v21` | **FAIL** | Missed stream_b4_feature_fid <= 45.0, finite_b4_feature_fid <= 45.0, finite_b2_feature_fid <= 45.0, finite_b2_r_v <= 0.45, finite_b2_class_coverage >= 0.9 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_small_batch_critic_generalization.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | — |

## Reproduce This Experiment

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_small_batch_critic_generalization"]'
# Example plan showing the task in its view
python -m experiments.forge plan unified-v12 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_small_batch_critic_generalization")'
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
