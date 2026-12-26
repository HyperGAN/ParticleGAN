<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Paired-scale critic slope and logit gauge (`cap_paired_scale_critic`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(isolates)* |
| **Direct tests** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Context only** | [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `paired-unit-change` `one-arm-gain-damage` `additive-gauge-shift` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `paired_scale_critic` / `cap_paired_scale_critic` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `96` steps |

## What This Experiment Tests

At matching locations x = s u, an unchanged dimensionless field has equal s times the physical gradient norm. Pairing each location detects local mismatches even when aggregate sample statistics agree.

> [!NOTE]
> **Protocol notes:** Research diagnostic with live pointwise 2D critics, coordinate factors 1 and 8, a fixed 289-location grid and clean public-prior samples. Three terminal checks across eight observations require bounded slopes, paired agreement and bounded mean logits. Normalization, attention and tensor reshape transfer remain open.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
  Declared gate metrics include `min_arm_median_scaled_slope`, `max_arm_p99_scaled_slope`, `p90_paired_log2_slope_error`, `max_abs_mean_logit`, `paired_mean_logit_gap`.

### Exercises (Contextual)

- **[`bound_critic_slope_and_logit_gauge`](../capabilities/bound_critic_slope_and_logit_gauge.md) — Bounded Critic Slope and Logit Gauge at a Fixed Scale** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Maintain an informative median input gradient, bounded upper-tail gradient and bounded average logit offset on the sampled critic inputs at the declared data scale.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Isolates` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · `Exercises` [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `paired-unit-change`, `one-arm-gain-damage`, `additive-gauge-shift`

## Common Failure Mode

Unscaled forces can disappear or grow in the new units. A collapsed critic can agree across scales at zero, and an additive offset can leave every gradient intact. The slope floor, tail and gauge gates test these cases separately.

## Visual Schematic

![Target and protocol schematic for cap_paired_scale_critic](assets/cap_paired_scale_critic.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=64, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_paired_scale_critic (96 steps, 3 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `96` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `paired_scale_critic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_arm_median_scaled_slope` | `>=` | `0.05` |
| `max_arm_p99_scaled_slope` | `<=` | `4.0` |
| `p90_paired_log2_slope_error` | `<=` | `1.0` |
| `max_abs_mean_logit` | `<=` | `0.5` |
| `paired_mean_logit_gap` | `<=` | `0.25` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_paired_scale_critic) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../paired-scale-critic/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_paired_scale_critic"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_paired_scale_critic.json](../../../configs/forge/tasks/cap_paired_scale_critic.json)
- Source code: [experiments/forge/paired_scale_critic.py](../../../experiments/forge/paired_scale_critic.py)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [lib/toy_models.py](../../../lib/toy_models.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_paired_scale_critic.json](../../../configs/forge/tasks/cap_paired_scale_critic.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_paired_scale_critic.json](../../../configs/forge/task-documentation/cap_paired_scale_critic.json)
- **Read-only Python AST source:** [experiments/forge/paired_scale_critic.py](../../../experiments/forge/paired_scale_critic.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [lib/toy_models.py](../../../lib/toy_models.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
