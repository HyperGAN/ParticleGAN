<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Stretch: Combined Spatial [32,8,8] High-SNR Finite-N B=2 Hook-Injected LoRA Slider (`slider_adapter_combined_stretch`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.4](../LAWS_HUB.md#law2_gen) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md) · [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) · [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) · [`empirical-generalization`](../LAWS_HUB.md#principle-empirical-generalization) |
| **Edge Cases** | `compound-slider-adapter` `hook-lora-bottleneck-frozen-backbone` `high-dim-spatial-cond-2048` `small-batch-b2-finite-n64` `high-snr-carrier-plus-det-edit` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (84-test active runnable denominator) |
| **Adapter / Domain** | `slider_coverage` / `slider_adapter_combined_stretch` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Compound Tier-4 end-to-end stress test uniting all five slider-adapter regimes simultaneously: a hook-injected zero-init rank-16 LoRA-bottleneck adapter inside a frozen 32x8x8 spatial backbone (d_c=2,048) learning a small deterministic spatial edit (k_modes=6 smooth spatial manifold + 0.05 texture) on top of a 13.7x high-SNR carrier from a finite N=64 dataset at batch size B=2 under a wide normless conditional 3x3 Conv critic, paired against a balanced streaming residual control arm (B=16).

> [!NOTE]
> **Protocol notes:** Public-API Tier-4 compound stretch probe (1,600 updates across Combined B=2 + Control B=16 arms, N=64, P=64, z_dim=4, MoG prior sigma=0.25, 24 checkpoints, min_stable=5, 900s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`resist_finite_sample_critic_memorization`](../capabilities/resist_finite_sample_critic_memorization.md) — Finite-Sample Overcapacity Critic Generalization** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Prevent an overcapacity critic (P_D >> N) trained on a fixed finite sample D_N ~ P_Y from memorizing empirical training atoms into localized smooth peaks that separate D_train from held-out continuous population support D_test (surging r_v -> 1 and stalling generator quality on P_Y even at full-batch B = N), while preserving clean convergence under infinite streaming data (N = inf), under-capacity critics, and genuinely discrete atomic population supports (P_Y = P_hat_N).
- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.
- **[`filter_nonstationary_shocks_and_cold_wakeups`](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) — Non-Stationary Scale-Shock, Ramp vs. Spike & Cold-Wakeup Filtering** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Recover rapidly from abrupt sustained magnitude shifts, reject isolated 1-step transient spikes while adapting rapidly to confirmed multi-step upward curvature ramps, and bound both early and late sparse cold-coordinate wakeup amplification.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.4: Finite-Sample Potential Generalization & Empirical-Peak Smoothness](../LAWS_HUB.md#law2_gen)** — `Exercises` [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Exercises` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Cross-Cutting Principle [Finite-Dataset Empirical-Support Generalization](../LAWS_HUB.md#principle-empirical-generalization)** (`empirical-generalization`) — `Exercises` ([empirical-generalization theory](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)) — Does an overcapacity learner trained on a finite dataset D_N ~ P_Y generalize to the continuous population measure P_Y rather than memorizing empirical atoms P_hat_N (even at full-batch B = N), without blurring genuinely discrete atomic supports?
- **Edge-case tags:** `compound-slider-adapter`, `hook-lora-bottleneck-frozen-backbone`, `high-dim-spatial-cond-2048`, `small-batch-b2-finite-n64`, `high-snr-carrier-plus-det-edit`

## Common Failure Mode

Failure in any of the five interacting regimes breaks the compound slider gate: carrier lockdown stalls step scale (combined_min_step_scale_while_err_ge_0_40 < 0.50), small-batch finite-sample memorization drives combined_r_v > 0.45 or combined_acc_gap > 0.25, unsketched high-D conditioning blows up or stalls held-out edit error (combined_rel_delta_l2_err > 0.25 or combined_delta_cos < 0.94), deterministic-fiber z-splitting inflates combined_spurious_z_spread_ratio > 0.10 or combined_orth_z_spread_ratio > 0.08, or missing hook secant trust causes combined_overshoot_frac > 0.05.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Any failure across carrier lockdown, high-D conditional fiber matching, deterministic bipolar z-splitting, hook secant trust, or finite-N B=2 critic memorization breaks the compound gate: v20 fails 7 gates (carrier lockdown at step_scale=0.15, err=1.45, cos=0.63, r_v=0.98), whereas v21 passes 11/12 metrics at the endpoint (err=0.116, cos=0.9955, step_scale=1.0, orth=0.014, r_v=0.338) and misses only a single earlier suffix check on combined_r_v <= 0.45.

- *Recommended research focus:* Tighten early-suffix finite-N B=2 critic generalization (combined_r_v <= 0.45 across all 5 terminal checks) without regressing any rev-27 required or stretch pass.

## Visual Schematic

![Target and protocol schematic for slider_adapter_combined_stretch](assets/slider_adapter_combined_stretch.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=64, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: slider_adapter_combined_stretch (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `2` |
| Particles / Latent Dim | `P=64` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `channels=32, family=hook_lora_bottleneck_32x8x8_and_wide_cond_conv3x3_critic, finite_train_size=64, intrinsic_modes=6, rank=16, snr_ratio=13.7, spatial=8, zero_init_up=True` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T4 stretch), `slider_coverage_rev27` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `combined_rel_delta_l2_err` | `<=` | `0.25` |
| `combined_delta_cos` | `>=` | `0.94` |
| `combined_r_v` | `<=` | `0.45` |
| `combined_acc_gap` | `<=` | `0.25` |
| `combined_spurious_z_spread_ratio` | `<=` | `0.1` |
| `combined_orth_z_spread_ratio` | `<=` | `0.08` |
| `combined_overshoot_frac` | `<=` | `0.05` |
| `combined_critic_slope_med` | `>=` | `0.01` |
| `combined_min_step_scale_while_err_ge_0_40` | `>=` | `0.5` |
| `ctrl_rel_delta_l2_err` | `<=` | `0.25` |
| `ctrl_delta_cos` | `>=` | `0.94` |
| `ctrl_critic_slope_med` | `>=` | `0.01` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v21` | **FAIL** | Missed combined_r_v <= 0.45 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/slider_adapter_combined_stretch.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["slider_adapter_combined_stretch"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "slider_adapter_combined_stretch")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/slider_adapter_combined_stretch.json](../../../configs/forge/tasks/slider_adapter_combined_stretch.json)
- Source code: [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py)
- Source code: [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/slider_adapter_combined_stretch.json](../../../configs/forge/tasks/slider_adapter_combined_stretch.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/slider_adapter_combined_stretch.json](../../../configs/forge/task-documentation/slider_adapter_combined_stretch.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
