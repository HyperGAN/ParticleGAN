<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity (`cap_3d_discrete_cond_diversity`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(isolates)* |
| **Direct tests** | [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) |
| **Context only** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `high-cardinality-multi-token-discrete-conditioning` `singleton-stratum-paired-regression-collapse` `conditional-bimodal-z-diversity` `3d-sequence-transformer-conditioning` |
| **Primary View (`discriminator_stability`)** | Tier 1 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `sequence_3d` / `cap_3d_discrete_cond_diversity` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Paired 3D [B, 16, 16] Sequence Transformer conditional-diversity probe contrasting high-cardinality int64[B, 16] multi-token prefix conditioning (Arm A, V=32, 16 semantic classes x 32^14 unique prefixes so minibatch multiplicity is n_c = 1 a.s.) against a matched 4-class low-cardinality int64[B, 1] control (Arm B). Each class has unit-scale antipodal modes mu(c) +/- delta(c) (||mu||=2.5, ||delta||=2.0, R_data=3.22, sigma=0.02) separated by 2*||delta||=4.0, decoupling discrete diversity from high-radius margin saturation so conditional averaging collapses onto the midpoint and fails.

> [!NOTE]
> **Protocol notes:** Public-API Tier-1 stretch frontier paired discrete-conditioned 3D diversity probe (1,200 updates across 2 synchronous public_components arms, B=32, P=64, z_dim=8, MoG prior sigma=0.25, 16 checkpoints, min_stable=3, 1200s timeout, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_high_cardinality_discrete_conditional_diversity`](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) — High-Cardinality Discrete-Conditioned Multimodal Diversity** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Preserve stochastic conditional multimodality, conditional dispersion amplitude, and latent z-diversity across both singleton-stratum (n_c = 1 per batch) and small-stratum (n_c = 2..20 per batch, across all target dimensions without arbitrary ambient-dimension cutoffs) discrete contexts, avoiding degeneracy into 1-to-1 paired conditional-mean regression or diagonal-leakage repulsion collapse.
  Declared gate metrics include `hc_cond_template_cos`, `hc_cond_mode_hq`, `hc_cond_z_diversity_ratio`, `hc_cond_sign_balance`, `lc_cond_mode_hq`, `lc_cond_z_diversity_ratio`.

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Isolates` [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) · `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `high-cardinality-multi-token-discrete-conditioning`, `singleton-stratum-paired-regression-collapse`, `conditional-bimodal-z-diversity`, `3d-sequence-transformer-conditioning`

## Common Failure Mode

Recipes that apply 1-to-1 paired regression or paired relativistic critic transport whenever discrete multi-token context rows have unit minibatch multiplicity (n_c = 1 a.s.) collapse each conditional bimodal fiber Y|c = mu(c) +/- delta(c) onto the conditional mean mu(c) or a single deterministic branch (hc_cond_z_diversity_ratio < 0.65, hc_cond_sign_balance < 0.30, or hc_cond_mode_hq < 0.85).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): unified-v21 collapses both low- and high-cardinality latent diversity (lc_cond_z_diversity_ratio = 0.238, hc_cond_z_diversity_ratio = 0.037, hc_cond_sign_balance = 0.008); unified-v22 closes the low-cardinality arm (lc_cond_z_diversity_ratio = 0.965, lc_cond_mode_hq = 0.854) and raises high-cardinality diversity 11x (0.426) and sign balance 19x (0.146), but remains below the >= 0.65 diversity, >= 0.30 sign-balance, >= 0.90 template-cosine (0.780), and >= 0.85 mode_hq (0.295) thresholds on single-draw high-cardinality contexts.

- *Recommended research focus:* Close single-draw high-cardinality discrete 3D bimodal diversity and template alignment with one unchanged global recipe while preserving all 17 Tier-1 required passes.

## Visual Schematic

![Target and protocol schematic for cap_3d_discrete_cond_diversity](assets/cap_3d_discrete_cond_diversity.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_3d_discrete_cond_diversity (1200 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `ctx_len=16, d_model=64, family=cond_rope_seq_transformer_16x16, feat_dim=16, n_heads=4, n_layers=2, seq_len=16, vocab_size=32` |
| Integrity Guards | `exact_optimizer_updates`, `finite_state`, `mechanism_exercised`, `optimizer_roles`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 stretch), `sequence_3d_coverage_rev28` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `output_shape_preserved` | `==` | `1.0` |
| `hc_cond_template_cos` | `>=` | `0.9` |
| `hc_cond_mode_hq` | `>=` | `0.85` |
| `hc_cond_z_diversity_ratio` | `>=` | `0.65` |
| `hc_cond_sign_balance` | `>=` | `0.3` |
| `hc_critic_slope_med` | `>=` | `0.01` |
| `lc_cond_mode_hq` | `>=` | `0.85` |
| `lc_cond_z_diversity_ratio` | `>=` | `0.65` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v22` | **FAIL** | Missed hc_cond_template_cos >= 0.9, hc_cond_mode_hq >= 0.85, hc_cond_z_diversity_ratio >= 0.65, hc_cond_sign_balance >= 0.3 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_discrete_cond_diversity) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_3d_discrete_cond_diversity"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_3d_discrete_cond_diversity")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_3d_discrete_cond_diversity.json](../../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json)
- Source code: [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py)
- Source code: [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_3d_discrete_cond_diversity.json](../../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_3d_discrete_cond_diversity.json](../../../configs/forge/task-documentation/cap_3d_discrete_cond_diversity.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_sequence_3d.py](../../../benchmarks/toy_audit/api_sequence_3d.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/sequence_3d_adapter.py](../../../experiments/forge/sequence_3d_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
