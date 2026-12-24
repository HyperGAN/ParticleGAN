<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion (`cap_3d_small_strata_dispersion`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(isolates)* |
| **Direct tests** | [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) |
| **Context only** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `small-discrete-strata-diagonal-leakage` `dim-le-64-auto-hollow-cutoff-cliff` `within-class-amplitude-contraction` `3d-discrete-conditional-dispersion` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `sequence_3d` / `cap_3d_small_strata_dispersion` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Native 3D [B, 4, 6] (24D <= 64) discrete-conditioned probe with K = 16 classes sampled at B = 64 (mean n_c = 4 peers per stratum), bridging abundant low-cardinality strata (K = 4) and singleton contexts (n_c = 1). Each class carries a continuous bimodal fiber Y|c = mu_c +/- delta_c + 0.30*eps (||mu_c|| = ||delta_c|| = 1.5, target_rms = 2.10), directly exposing diagonal-leakage repulsion collapse whenever hollow self-coupling is gated behind an ambient-dimension cliff.

> [!NOTE]
> **Protocol notes:** Public-API Tier-1 small-stratum discrete 3D dispersion probe (800 updates, public_components, B=64, K=16, P=128, z_dim=8, MoG prior sigma=0.25, 16 checkpoints, min_stable=3, 300s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_high_cardinality_discrete_conditional_diversity`](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) — High-Cardinality Discrete-Conditioned Multimodal Diversity** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Preserve stochastic conditional multimodality, conditional dispersion amplitude, and latent z-diversity across both singleton-stratum (n_c = 1 per batch) and small-stratum (n_c = 2..20 per batch, across all target dimensions without arbitrary ambient-dimension cutoffs) discrete contexts, avoiding degeneracy into 1-to-1 paired conditional-mean regression or diagonal-leakage repulsion collapse.
  Declared gate metrics include `cond_mean_cos`, `cond_amp_ratio`, `cond_z_diversity_ratio`, `cond_pairwise_div_ratio`, `cond_sign_balance`.

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Isolates` [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) · `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `small-discrete-strata-diagonal-leakage`, `dim-le-64-auto-hollow-cutoff-cliff`, `within-class-amplitude-contraction`, `3d-discrete-conditional-dispersion`

## Common Failure Mode

Recipes whose Sinkhorn fake-fake self-coupling disables hollow diagonal masking below dim <= 64 dump 60%–90% of P_xx mass onto the zero-cost diagonal on small discrete strata (n_c = 2..20); post-hoc diagonal deletion then leaves attraction overwhelming repulsion, collapsing conditional fiber amplitude and pairwise diversity toward the class mean (cond_amp_ratio < 0.80, cond_z_diversity_ratio < 0.70, or cond_pairwise_div_ratio < 0.75).

## Visual Schematic

![Target and protocol schematic for cap_3d_small_strata_dispersion](assets/cap_3d_small_strata_dispersion.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=8)"] --> G["Generator: 2L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_3d_small_strata_dispersion (800 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=128` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=cond_3d_mlp_projection_4x6, feat_dim=6, hidden=128, num_classes=16, seq_len=4` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 required), `sequence_3d_coverage_rev28` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `output_shape_preserved` | `==` | `1.0` |
| `cond_mean_cos` | `>=` | `0.9` |
| `cond_amp_ratio` | `>=` | `0.8` |
| `cond_amp_ratio` | `<=` | `1.2` |
| `cond_z_diversity_ratio` | `>=` | `0.7` |
| `cond_pairwise_div_ratio` | `>=` | `0.75` |
| `cond_pairwise_div_ratio` | `<=` | `1.25` |
| `cond_sign_balance` | `>=` | `0.3` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v22` | **PASS** | recomputed cap_3d_small_strata_dispersion gates (3/3 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_small_strata_dispersion) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_3d_small_strata_dispersion"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_3d_small_strata_dispersion")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_3d_small_strata_dispersion.json](../../../configs/forge/tasks/cap_3d_small_strata_dispersion.json)
- Source code: [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py)
- Source code: [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_3d_small_strata_dispersion.json](../../../configs/forge/tasks/cap_3d_small_strata_dispersion.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_3d_small_strata_dispersion.json](../../../configs/forge/task-documentation/cap_3d_small_strata_dispersion.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
