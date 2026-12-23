<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Critic memorization on 256 fixed images (`cap_finite_sample_critic_memorization`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(isolates)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Direct tests** | [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `finite-sample-memorization` `overparameterized-spatial-critic` `three-curve-capacity-contrast` `training-set-copying-bypass` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `finite_sample_memorization` / `cap_finite_sample_critic_memorization` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Can a large critic learn from just 256 images without memorizing them? Compare the large critic on fresh images (A) and a fixed set (C) to see what repetition changes. Compare the small critic (B) and large critic (C) on that same set to see what capacity changes.

> [!NOTE]
> **Protocol notes:** All three arms train together for 1,600 updates in batches of 64. The 32×32 RGB scenes span ten classes, with low spatial contrast and 3,072 values per image. The large critic has 3.16M parameters and the small one has 113K. Use the 256-image held-out test set and 2,048-image reference. All required limits must hold for the last 3 of 16 checks. The public API uses a 128-particle Gaussian mixture (σ = 0.25), seed 0, `deterministic_orthogonal_` initialization and isolated, checkpointed random streams. The time limit is 900 seconds. `goal.gif` shows training.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`resist_finite_sample_critic_memorization`](../capabilities/resist_finite_sample_critic_memorization.md) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
  Declared gate metrics include `arm_b_r_v`, `arm_c_r_v`, `arm_c_acc_gap`, `arm_c_nn_gen_ratio`, `arm_c_critic_slope_med`.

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
- **Edge-case tags:** `finite-sample-memorization`, `overparameterized-spatial-critic`, `three-curve-capacity-contrast`, `training-set-copying-bypass`

## Common Failure Mode

A critic can score training images much higher than unseen real images. The normalized score gap `r_v` measures that separation. Above 1, unseen images score below generated ones. A generator can also copy training examples, so the test checks nearest-neighbor novelty. A weak critic could hide the gap while missing the quality or slope limits.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Overparameterized spatial critics on small fixed training sets (N=256) memorize empirical examples (high overfitting ratio r_v and train-vs-heldout accuracy gap), collapsing generator generalization even when the same critic converges cleanly on streaming N=inf data and a smaller critic succeeds on N=256.

- *Recommended research focus:* Measure unified-v18 and matched family baselines on discriminator_stability rev-26 to verify whether finite-sample critic generalization holds without sacrificing fresh-data convergence.

## Visual Schematic

![Target and protocol schematic for cap_finite_sample_critic_memorization](assets/cap_finite_sample_critic_memorization.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    S["RGB images, D(x)"] --> A["A · Large critic, fresh data"]
    S --> B["B · Small critic, 256 fixed images"]
    S --> C["C · Large critic, 256 fixed images"]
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
| **Axiom** | `axiom-v6` | **FAIL** | Missed arm_b_feature_fid <= 55.0, arm_b_r_v <= 0.55, arm_c_nn_gen_ratio >= 0.85, arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/cap_finite_sample_critic_memorization.gif) |
| **Unified** | `unified-v21` | **PASS** | recomputed cap_finite_sample_critic_memorization gates (3/3 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_finite_sample_critic_memorization.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed arm_a_feature_fid <= 45.0, arm_b_feature_fid <= 55.0, arm_b_nn_gen_ratio >= 0.85, arm_b_r_v <= 0.55, arm_c_feature_fid <= 45.0, arm_c_pixel_diversity_ratio >= 0.75, arm_c_class_coverage >= 0.9 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/cap_finite_sample_critic_memorization.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | finite_sample_memorization task cap_finite_sample_critic_memorization requires effective m | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **E22** | `e22` | `BLOCKED` | cap_finite_sample_critic_memorization: clean/live scoring has no declared policy-control e | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_finite_sample_critic_memorization"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_finite_sample_critic_memorization")'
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
