<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Continuous-Conditioned Finite-Sample Critic Memorization (3-Curve RGB32) (`cap_cond_finite_sample_memorization`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(isolates)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* |
| **Problem Capabilities** | **Isolates:** [`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) · **Exercises:** [`deconfound_conditional_fiber_and_tails`](../LAWS_HUB.md#cap-deconfound_conditional_fiber_and_tails), [`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `conditional-finite-sample-memorization` `projection-conditioned-spatial-critic` `three-curve-capacity-contrast` `condition-adherence-under-regularization` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `slider_coverage` / `cap_cond_finite_sample_memorization` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Conditional counterpart of the 3-curve 32x32x3 RGB finite-sample critic memorization probe: pairs 16D continuous conditioning (noisy class + foreground RGB + geometry) with a projection-conditioned 3.16M-parameter critic on finite N=256 samples (Arm C), contrasted synchronously against streaming N=inf (Arm A) and small-critic N=256 (Arm B). Gates held-out feature FID, nearest-neighbor novelty, scale-invariant r_v, accuracy gap, active critic slope, and conditional color correlation.

> [!NOTE]
> **Protocol notes:** Public-API 3-arm conditional RGB32 probe (1,600 updates across 3 synchronous arms, B=64, P=128, z_dim=64, MoG prior sigma=0.25, finite N=256, 16 checkpoints, min_stable=3, 1,800s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`resist_finite_sample_critic_memorization`](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
  Declared gate metrics include `arm_b_r_v`, `arm_c_r_v`, `arm_c_acc_gap`, `arm_c_nn_gen_ratio`, `arm_c_cond_color_corr`, `arm_c_critic_slope_med`.

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../LAWS_HUB.md#cap-deconfound_conditional_fiber_and_tails) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with an anchored additive logit gauge across coordinate rescalings, diverse normalization/attention critics, and 2D-vs-4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` ([Law 2.1 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 2.4: Finite-Sample Potential Generalization & Empirical-Peak Smoothness](../LAWS_HUB.md#law2_gen)** — `Isolates` ([Law 2.4 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` ([Law 3.3a theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Cross-Cutting Principle [Finite-Dataset Empirical-Support Generalization](../LAWS_HUB.md#principle-empirical-generalization)** (`empirical-generalization`) — `Isolates` ([empirical-generalization theory](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Does an overcapacity learner trained on a finite dataset D_N ~ P_Y generalize to the continuous population measure P_Y rather than memorizing empirical atoms P_hat_N (even at full-batch B = N), without blurring genuinely discrete atomic supports?
- **Edge-case tags:** `conditional-finite-sample-memorization`, `projection-conditioned-spatial-critic`, `three-curve-capacity-contrast`, `condition-adherence-under-regularization`

## Common Failure Mode

Memorization regularizers that only cover unconditional D(x) or that perturb x without respecting paired conditional inputs D(x, c) either suffer severe empirical-atom overfitting (arm_c_r_v > 0.45, arm_c_acc_gap > 0.25, arm_c_nn_gen_ratio < 0.85) or destroy condition adherence (arm_c_cond_color_corr < 0.70).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Memorization regularizers scoped only to unconditional D(x) leave continuous-conditioned overcapacity critics overfitting empirical training atoms (v20 fails 5 Arm B/C gates), while v21 closes all Arm C gates but still misses Arm B feature FID <= 55.0 and arm_b_r_v <= 0.55 over the 3-check suffix.

- *Recommended research focus:* Close Arm B finite-sample feature FID and r_v under continuous conditioning with one unchanged global recipe while preserving Arm A/C and full-suite passes.

## Visual Schematic

![Target and protocol schematic for cap_cond_finite_sample_memorization](assets/cap_cond_finite_sample_memorization.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=64)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_cond_finite_sample_memorization (1600 steps, 3 sustained)"]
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
| Architecture | `c_dim=16, channels=3, family=radford_bn_cond_gen48_cond_lean_gn_res_critic32, generator_base_channels=48, image_size=32, large_critic_base_channels=128, small_critic_base_channels=24` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `slider_coverage_rev27` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `arm_a_feature_fid` | `<=` | `45.0` |
| `arm_a_class_coverage` | `>=` | `0.9` |
| `arm_a_nn_gen_ratio` | `>=` | `0.85` |
| `arm_a_cond_color_corr` | `>=` | `0.7` |
| `arm_a_critic_slope_med` | `>=` | `0.01` |
| `arm_b_feature_fid` | `<=` | `55.0` |
| `arm_b_class_coverage` | `>=` | `0.9` |
| `arm_b_nn_gen_ratio` | `>=` | `0.85` |
| `arm_b_r_v` | `<=` | `0.55` |
| `arm_b_cond_color_corr` | `>=` | `0.65` |
| `arm_b_critic_slope_med` | `>=` | `0.01` |
| `arm_c_feature_fid` | `<=` | `45.0` |
| `arm_c_pixel_diversity_ratio` | `>=` | `0.75` |
| `arm_c_pixel_diversity_ratio` | `<=` | `1.25` |
| `arm_c_class_coverage` | `>=` | `0.9` |
| `arm_c_nn_gen_ratio` | `>=` | `0.85` |
| `arm_c_r_v` | `<=` | `0.45` |
| `arm_c_acc_gap` | `<=` | `0.25` |
| `arm_c_cond_color_corr` | `>=` | `0.7` |
| `arm_c_critic_slope_med` | `>=` | `0.01` |

[How to read the failed small-critic control](../../../docs/forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell)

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
| **Unified** | `unified-v21` | **FAIL** | Missed arm_b_feature_fid <= 55.0, arm_b_r_v <= 0.55 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_cond_finite_sample_memorization.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | — |

## Reproduce This Experiment

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_cond_finite_sample_memorization"]'
# Example plan showing the task in its view
python -m experiments.forge plan unified-v12 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_cond_finite_sample_memorization")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_cond_finite_sample_memorization.json](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json)
- Source code: [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py)
- Source code: [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_cond_finite_sample_memorization.json](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_cond_finite_sample_memorization.json](../../../configs/forge/task-documentation/cap_cond_finite_sample_memorization.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
