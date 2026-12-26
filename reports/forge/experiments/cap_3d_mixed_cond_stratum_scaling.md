<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling (`cap_3d_mixed_cond_stratum_scaling`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 5.1](../LAWS_HUB.md#law5_step) *(isolates)* |
| **Direct tests** | [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) |
| **Context only** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(isolates)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `mixed-continuous-and-high-cardinality-discrete-conditioning` `per-stratum-cpu-loop-latency-blowup` `nonstationary-ring-warmup-dispatch-growth` `hardware-invariant-aten-dispatch-scaling` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `sequence_3d` / `cap_3d_mixed_cond_stratum_scaling` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `280` steps |

## What This Experiment Tests

Paired native 3D [B, 3, 4] (12D) mixed continuous (c_cont in R^2) plus 2-token discrete (c_disc in int64[B, 2]) probe comparing Arm A (K = 256 unique strata: 2 semantic classes x 128 prefix IDs) against an identical-FLOP Arm B control (K = 2 strata) at B = 128 over 280 steps. A strictly read-only deterministic TorchDispatchMode counter on scheduled probe steps checks that ATen dispatch work stays stationary across warmup and cardinality without sacrificing continuous slope R^2, discrete cosine, or fiber amplitude.

> [!NOTE]
> **Protocol notes:** Public-API Tier-2 stretch paired mixed-conditioning stratum-scaling probe (280 updates across 2 synchronous public_components arms, B=128, P=64, z_dim=8, MoG prior sigma=0.25, 8 checkpoints, min_stable=3, 900s timeout, deterministic TorchDispatchMode ATen op ratios, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`minimize_per_step_compute_and_memory_overhead`](../capabilities/minimize_per_step_compute_and_memory_overhead.md) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain stationary, high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, large-batch, attention-bound sequence, and mixed continuous + high-cardinality discrete conditioning workloads without excessive host-device synchronizations, avoidable autodiff dispatch overhead, or per-stratum latency growth.
  Declared gate metrics include `high_k_late_to_early_op_ratio`, `high_k_over_low_k_op_ratio`, `high_k_cont_r2`, `high_k_disc_cos`, `high_k_amp_ratio`, `low_k_cont_r2`, `low_k_disc_cos`.

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Isolates` [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Isolates` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `mixed-continuous-and-high-cardinality-discrete-conditioning`, `per-stratum-cpu-loop-latency-blowup`, `nonstationary-ring-warmup-dispatch-growth`, `hardware-invariant-aten-dispatch-scaling`

## Common Failure Mode

Recipes that maintain per-stratum CPU float64 conditional operator loops or growing ring buffers when continuous conditioning is paired with high-cardinality discrete strata (K = 256 >> 64) experience monotonic 10x–150x ATen dispatch and wall-time growth as strata warm up, failing high_k_late_to_early_op_ratio <= 1.50 and high_k_over_low_k_op_ratio <= 1.75 relative to the identical-FLOP K = 2 control.

## Visual Schematic

![Target and protocol schematic for cap_3d_mixed_cond_stratum_scaling](assets/cap_3d_mixed_cond_stratum_scaling.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=64, z=8)"] --> G["Generator: 2L MLP (h=96)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_3d_mixed_cond_stratum_scaling (280 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `280` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `cont_dim=2, family=mixed_cond_3d_mlp_projection_3x4, feat_dim=4, hidden=96, num_classes=2, num_prefix_ids=128, seq_len=3` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `sequence_3d_coverage_rev28` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `output_shape_preserved` | `==` | `1.0` |
| `high_k_cont_r2` | `>=` | `0.75` |
| `high_k_disc_cos` | `>=` | `0.85` |
| `high_k_amp_ratio` | `>=` | `0.75` |
| `high_k_amp_ratio` | `<=` | `1.25` |
| `low_k_cont_r2` | `>=` | `0.75` |
| `low_k_disc_cos` | `>=` | `0.85` |
| `high_k_late_to_early_op_ratio` | `<=` | `1.5` |
| `high_k_over_low_k_op_ratio` | `<=` | `1.75` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v22` | **PASS** | recomputed cap_3d_mixed_cond_stratum_scaling gates (3/3 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_3d_mixed_cond_stratum_scaling"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_3d_mixed_cond_stratum_scaling")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json](../../../configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json)
- Source code: [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py)
- Source code: [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json](../../../configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_3d_mixed_cond_stratum_scaling.json](../../../configs/forge/task-documentation/cap_3d_mixed_cond_stratum_scaling.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
