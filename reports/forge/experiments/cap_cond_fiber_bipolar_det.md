<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting (`cap_cond_fiber_bipolar_det`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(isolates)* |
| **Direct tests** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `deterministic-conditional-edit` `zero-fiber-variance-target` `spurious-bipolar-z-splitting` `conditional-fiber-deconfounding` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `slider_coverage` / `cap_cond_fiber_bipolar_det` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Paired 512D high-SNR (13.7x) B=2 deterministic conditional edit probe (Arm A shared constant edit, Arm B structured k_ctx=8 rank-4 zero-mean smooth nonlinear edit, Var(Y|c) = 0, zero-init adapter up-projection) testing whether conditional fiber repulsion or prior-diversity forces inject spurious +/-z bipolar dispersion into zero-variance conditional targets while still maintaining an active critic slope.

> [!NOTE]
> **Protocol notes:** Public-API paired deterministic-fiber capability probe (1,200 updates across 2 synchronous conditional arms, B=2, P=64, z_dim=4, MoG prior sigma=0.25, 16 checkpoints, min_stable=3, 600s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
  Declared gate metrics include `const_spurious_z_spread_ratio`, `const_orth_z_spread_ratio`, `const_rel_delta_l2_err`, `nl_spurious_z_spread_ratio`, `nl_orth_z_spread_ratio`, `nl_rel_delta_l2_err`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Isolates` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `deterministic-conditional-edit`, `zero-fiber-variance-target`, `spurious-bipolar-z-splitting`, `conditional-fiber-deconfounding`

## Common Failure Mode

Unweighted conditional fiber repulsion or unsubtracted context dispersion forces G(z, c) to split into artificial bipolar +/-z clusters around the deterministic target (spurious_z_spread_ratio > 0.10 or orth_z_spread_ratio > 0.08) or degrades deterministic edit accuracy (rel_delta_l2_err > 0.25).

## Visual Schematic

![Target and protocol schematic for cap_cond_fiber_bipolar_det](assets/cap_cond_fiber_bipolar_det.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=64, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_cond_fiber_bipolar_det (1200 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `2` |
| Particles / Latent Dim | `P=64` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `dim=512, family=direct_prior_toy_adapter_512_zero_init_up_and_cond_mlp_critic, hidden_dim=64, proj_dim=16, rank=16, snr_ratio=13.7, zero_init_up=True` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 required), `slider_coverage_rev27` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `const_spurious_z_spread_ratio` | `<=` | `0.1` |
| `const_orth_z_spread_ratio` | `<=` | `0.08` |
| `const_rel_delta_l2_err` | `<=` | `0.25` |
| `const_critic_slope_med` | `>=` | `0.01` |
| `nl_spurious_z_spread_ratio` | `<=` | `0.1` |
| `nl_orth_z_spread_ratio` | `<=` | `0.08` |
| `nl_rel_delta_l2_err` | `<=` | `0.25` |
| `nl_critic_slope_med` | `>=` | `0.01` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v22` | **PASS** | recomputed cap_cond_fiber_bipolar_det gates (3/3 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_cond_fiber_bipolar_det.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_cond_fiber_bipolar_det"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_cond_fiber_bipolar_det")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_cond_fiber_bipolar_det.json](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json)
- Source code: [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py)
- Source code: [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_cond_fiber_bipolar_det.json](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_cond_fiber_bipolar_det.json](../../../configs/forge/task-documentation/cap_cond_fiber_bipolar_det.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_slider_coverage.py](../../../benchmarks/toy_audit/api_slider_coverage.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/slider_coverage_adapter.py](../../../experiments/forge/slider_coverage_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
