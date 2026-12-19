<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Finite-Sample Overcapacity Critic Memorization (3-Curve 32x32 RGB) (`cap_finite_sample_critic_memorization`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(isolates)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Problem Capabilities** | **Isolates:** [`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) · **Exercises:** [`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope), [`maintain_two_player_timescale_balance`](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `finite-sample-memorization` `overparameterized-spatial-critic` `three-curve-capacity-contrast` `training-set-copying-bypass` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `finite_sample_memorization` / `cap_finite_sample_critic_memorization` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Three-arm synchronous 32x32x3 RGB continuous-manifold probe (d=3,072, low spatial contrast) isolating finite-sample overparameterized critic memorization: contrasts Arm A (Large 3.16M critic, streaming N=inf), Arm B (Small 113K critic, finite N=256), and Arm C (Large 3.16M critic, finite N=256, >12,300 params/sample) under identical public-API training, gating held-out feature FID, nearest-neighbor generalization novelty ratio, scale-invariant Karras r_v, train/test accuracy gap, and non-collapsed critic slope.

> [!NOTE]
> **Protocol notes:** Public-API 3-curve capability probe (1,600 updates across 3 synchronous arms, B=64, P=128, MoG prior sigma=0.25, finite pool N=256 vs held-out 256/2,048 continuous RGB32 reference, 16 checkpoints, min_stable=3, 900s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
  Declared gate metrics include `arm_b_r_v`, `arm_c_r_v`, `arm_c_acc_gap`, `arm_c_nn_gen_ratio`, `arm_c_critic_slope_med`.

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
- **Edge-case tags:** `finite-sample-memorization`, `overparameterized-spatial-critic`, `three-curve-capacity-contrast`, `training-set-copying-bypass`

## Common Failure Mode

Overparameterized critics on finite N=256 high-dimensional spatial samples carve concave bumps around empirical training atoms when slope regularization ignores ambient coordinate scaling or leaves off-atom flanks/chords unconstrained, causing sharp train/test breakout (r_v surging above 1, held-out test logits collapsing below fake logits, acc_test -> 0) and generator copying of memorized training points (nn_gen_ratio collapsing well below 0.85). Over-damped or dead-critic crutches fail arm_a_feature_fid, arm_b_feature_fid, or arm_c_critic_slope_med; logit-scale compression fails scale-invariant arm_c_r_v and arm_c_acc_gap.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Overparameterized spatial critics on small fixed training sets (N=256) memorize empirical examples (high overfitting ratio r_v and train-vs-heldout accuracy gap), collapsing generator generalization even when the same critic converges cleanly on streaming N=inf data and a smaller critic succeeds on N=256.

- *Recommended research focus:* Measure unified-v18 and matched family baselines on discriminator_stability rev-26 to verify whether finite-sample critic generalization holds without sacrificing fresh-data convergence.

## Visual Schematic

![Target and protocol schematic for cap_finite_sample_critic_memorization](assets/cap_finite_sample_critic_memorization.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=64)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_finite_sample_critic_memorization (1600 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=128` / `z_dim=64` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=radford_bn_gen48_lean_gn_res_critic32, image_size=32, channels=3, generator_base_channels=48, small_critic_base_channels=24, large_critic_base_channels=128, critic_spectral_norm=False, critic_batch_norm=False` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `arm_a_feature_fid` | `<=` | `45.0` |
| `arm_a_class_coverage` | `>=` | `0.9` |
| `arm_a_nn_gen_ratio` | `>=` | `0.85` |
| `arm_b_feature_fid` | `<=` | `55.0` |
| `arm_b_class_coverage` | `>=` | `0.9` |
| `arm_b_nn_gen_ratio` | `>=` | `0.85` |
| `arm_b_r_v` | `<=` | `0.55` |
| `arm_c_feature_fid` | `<=` | `45.0` |
| `arm_c_pixel_diversity_ratio` | `>=` | `0.75` |
| `arm_c_pixel_diversity_ratio` | `<=` | `1.25` |
| `arm_c_class_coverage` | `>=` | `0.9` |
| `arm_c_nn_gen_ratio` | `>=` | `0.85` |
| `arm_c_r_v` | `<=` | `0.45` |
| `arm_c_acc_gap` | `<=` | `0.25` |
| `arm_c_critic_slope_med` | `>=` | `0.01` |

[Why a passing control changed the question](../../../docs/forge-hill-climb-process.md#why-a-passing-control-changed-the-question)

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v21` | **PASS** | recomputed cap_finite_sample_critic_memorization gates (3/3 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_finite_sample_critic_memorization.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | finite_sample_memorization task cap_finite_sample_critic_memorization requires effective m | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | **FAIL** | Missed arm_b_feature_fid <= 55.0, arm_b_r_v <= 0.55, arm_c_nn_gen_ratio >= 0.85, arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/cap_finite_sample_critic_memorization.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `BLOCKED` | cap_finite_sample_critic_memorization: clean/live scoring has no declared policy-control e | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed arm_a_feature_fid <= 45.0, arm_b_feature_fid <= 55.0, arm_b_nn_gen_ratio >= 0.85, arm_b_r_v <= 0.55, arm_c_feature_fid <= 45.0, arm_c_pixel_diversity_ratio >= 0.75, arm_c_class_coverage >= 0.9 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/cap_finite_sample_critic_memorization.gif) |

## Reproduce This Experiment

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_finite_sample_critic_memorization"]'
# Example plan showing the task in its view
python -m experiments.forge plan unified-v12 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_finite_sample_critic_memorization")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_finite_sample_critic_memorization.json](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json)
- Source code: [benchmarks/toy_audit/api_finite_sample_memorization.py](../../../benchmarks/toy_audit/api_finite_sample_memorization.py)
- Source code: [experiments/forge/finite_sample_memorization_adapter.py](../../../experiments/forge/finite_sample_memorization_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_finite_sample_critic_memorization.json](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_finite_sample_critic_memorization.json](../../../configs/forge/task-documentation/cap_finite_sample_critic_memorization.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_finite_sample_memorization.py](../../../benchmarks/toy_audit/api_finite_sample_memorization.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [experiments/forge/finite_sample_memorization_adapter.py](../../../experiments/forge/finite_sample_memorization_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
