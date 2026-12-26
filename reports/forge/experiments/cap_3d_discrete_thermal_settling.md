<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Discrete-Conditioned 3D [B,16,8] (128D) Equilibrium Settling (`cap_3d_discrete_thermal_settling`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Does late-stage chatter cool down on discrete-conditioned sequences just as on unconditional runs?](../capabilities/sustain_conditioned_equilibrium_settling.md) |
| **Context only** | [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) · [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `discrete-conditioned-equilibrium-settling` `conditioning-modality-invariance-of-cooling` `late-mean-drift-and-step-jitter-chatter` `3d-128d-above-64d-threshold` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `sequence_3d` / `cap_3d_discrete_thermal_settling` |
| **Prior** | `mog` (sigma=`0.4`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Three-arm equilibrium-settling invariance probe on low-rank correlated 4D-in-128D 3D [B, 16, 8] (128D > 64) Gaussian sequences: Arm A (4-class int64[B, 1] discrete), Arm B (high-cardinality int64[B, 8] multi-token discrete), and Arm C (unconditional control). All three share identical target residual covariance and fixed 128-draw read-only probe tracking of late 50-step mean drift and consecutive-step RMS jitter in the 4D signal subspace, verifying both distribution accuracy and conditioning-invariant late settling.

> [!NOTE]
> **Protocol notes:** Public-API Tier-2 stretch three-arm discrete thermal settling probe (1,200 updates across 3 synchronous public_components arms, B=64, P=512, z_dim=8, MoG prior sigma=0.40, 16 checkpoints, min_stable=3, 600s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`sustain_conditioned_equilibrium_settling`](../capabilities/sustain_conditioned_equilibrium_settling.md) — Conditioned Equilibrium Settling & Chatter Suppression** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Dampen late-horizon equilibrium mean drift and step-to-step output chatter uniformly across conditioning modalities — including low-cardinality and high-cardinality discrete token contexts on high-dimensional or 3D sequence targets — matching unconditional equilibrium settling without stalling unconverged conditional learning.
  Declared gate metrics include `lc_mean_err`, `lc_cov_err`, `lc_late_mean_ptp`, `lc_late_step_jitter_rms`, `mt_mean_err`, `mt_cov_err`, `mt_late_mean_ptp`, `mt_late_step_jitter_rms`, `uc_late_mean_ptp`, `uc_late_step_jitter_rms`.

### Exercises (Contextual)

- **[`filter_nonstationary_shocks_and_cold_wakeups`](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) — Non-Stationary Scale-Shock, Ramp vs. Spike & Cold-Wakeup Filtering** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Recover rapidly from abrupt sustained magnitude shifts, reject isolated 1-step transient spikes while adapting rapidly to confirmed multi-step upward curvature ramps, and bound both early and late sparse cold-coordinate wakeup amplification.
- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Does late-stage chatter cool down on discrete-conditioned sequences just as on unconditional runs?](../capabilities/sustain_conditioned_equilibrium_settling.md) · `Exercises` [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `discrete-conditioned-equilibrium-settling`, `conditioning-modality-invariance-of-cooling`, `late-mean-drift-and-step-jitter-chatter`, `3d-128d-above-64d-threshold`

## Common Failure Mode

Recipes that gate off thermal/equilibrium settling whenever discrete conditioning tensors are non-None settle cleanly on the unconditional control (uc_late_step_jitter_rms <= 0.012) while continuing to chatter at full uncooled step scale on both low-cardinality and multi-token discrete-conditioned arms (lc/mt_late_mean_ptp > 0.05 or lc/mt_late_step_jitter_rms > 0.012).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): unified-v21 fails 9 thresholds across all three arms (mt_cov_err = 0.981, mt_late_mean_ptp = 0.130, lc_late_mean_ptp = 0.149); unified-v22 passes every single metric at the final step 1200 (final_min_margin = +0.077, uc_mean_err = 0.023, lc_mean_err = 0.044, mt_mean_err = 0.043, mt_cov_err = 0.134, mt_late_mean_ptp = 0.046, mt_late_step_jitter_rms = 0.0036) and at step 1050, missing only a transient mid-suffix excursion at step 1125 on the multi-token arm.

- *Recommended research focus:* Eliminate the transient mid-suffix excursion on the multi-token discrete arm so all 3 terminal suffix checks pass with positive margin.

## Visual Schematic

![Target and protocol schematic for cap_3d_discrete_thermal_settling](assets/cap_3d_discrete_thermal_settling.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.4, P=512, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_3d_discrete_thermal_settling (1200 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.4`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=512` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `ctx_len=8, family=cond_3d_mlp_thermal_16x8, feat_dim=8, hidden_dim=128, num_classes=4, seq_len=16` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `sequence_3d_coverage_rev28` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `output_shape_preserved` | `==` | `1.0` |
| `lc_mean_err` | `<=` | `0.1` |
| `lc_cov_err` | `<=` | `0.25` |
| `lc_late_mean_ptp` | `<=` | `0.05` |
| `lc_late_step_jitter_rms` | `<=` | `0.012` |
| `mt_mean_err` | `<=` | `0.1` |
| `mt_cov_err` | `<=` | `0.25` |
| `mt_late_mean_ptp` | `<=` | `0.05` |
| `mt_late_step_jitter_rms` | `<=` | `0.012` |
| `uc_mean_err` | `<=` | `0.1` |
| `uc_cov_err` | `<=` | `0.25` |
| `uc_late_mean_ptp` | `<=` | `0.05` |
| `uc_late_step_jitter_rms` | `<=` | `0.012` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v22` | **FAIL** | Missed mt_mean_err <= 0.1, mt_late_mean_ptp <= 0.05, mt_late_step_jitter_rms <= 0.012 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_discrete_thermal_settling) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_3d_discrete_thermal_settling"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_3d_discrete_thermal_settling")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_3d_discrete_thermal_settling.json](../../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json)
- Source code: [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py)
- Source code: [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_3d_discrete_thermal_settling.json](../../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_3d_discrete_thermal_settling.json](../../../configs/forge/task-documentation/cap_3d_discrete_thermal_settling.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
