<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Recovery of two rotated weak modes in a 16-layer critic (`rotated_critic_mode_recovery`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) |
| **Theory Domains** | [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `weak-rotated-modes` `off-basis-growth` `whole-layer-expansion` `healthy-reference-drift` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `rotated_critic` / `rotated_critic_mode_recovery` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Attenuate two rotated directions in the eighth hidden weight matrix before training. Compare their signed progress with their initial healthy directions and track how the rest of the matrix moves relative to a matched healthy critic.

> [!NOTE]
> **Protocol notes:** A matched diagnostic with 800 updates per arm and 24 scheduled direct measurements of the two live layer matrices. Both weak directions, the bulk singular gains and the complement comparison must pass in the final five observations. Deep generator and shallow force-field transfer remain open.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.
  Declared gate metrics include `min_weak_aligned_gain`, `max_weak_orthogonal_gain`, `min_bulk_singular_gain`, `max_bulk_singular_gain`, `complement_arm_difference`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Isolates` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `weak-rotated-modes`, `off-basis-growth`, `whole-layer-expansion`, `healthy-reference-drift`

## Common Failure Mode

Mode sign flips, off-axis amplification and uniform gain can make singular values grow without restoring both signed directions. A distorted reference arm can also disguise movement in the orthogonal complement.

## Visual Schematic

![Target and protocol schematic for rotated_critic_mode_recovery](assets/rotated_critic_mode_recovery.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: rotated_critic_mode_recovery (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `learned_parameter_measurement` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Architecture | `generator_family=simple_mlp, g_hidden=64, g_layers=3, out_dim=2, discriminator_family=deep_skipfree_mlp, d_hidden=64, d_layers=16, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `rotated_critic_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_weak_aligned_gain` | `>=` | `0.5` |
| `max_weak_orthogonal_gain` | `<=` | `0.25` |
| `min_bulk_singular_gain` | `>=` | `0.25` |
| `max_bulk_singular_gain` | `<=` | `2.0` |
| `complement_arm_difference` | `<=` | `0.5` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated_critic_mode_recovery) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../rotated-critic/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["rotated_critic_mode_recovery"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan bispf-optimized-v1 --study bispf-rotated-critic-v1
# Execute the declared study
python -m experiments.forge run bispf-optimized-v1 --study bispf-rotated-critic-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/rotated_critic_mode_recovery.json](../../../configs/forge/tasks/rotated_critic_mode_recovery.json)
- Reproduction study: [bispf-rotated-critic-v1](../../../configs/forge/studies/bispf-rotated-critic-v1.json)
- Source code: [benchmarks/toy_audit/api_rotated_critic.py](../../../benchmarks/toy_audit/api_rotated_critic.py)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/matched_codebook.py](../../../experiments/forge/matched_codebook.py)
- Source code: [experiments/forge/rotated_critic.py](../../../experiments/forge/rotated_critic.py)
- Source code: [lib/toy_models.py](../../../lib/toy_models.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/rotated_critic_mode_recovery.json](../../../configs/forge/tasks/rotated_critic_mode_recovery.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/rotated_critic_mode_recovery.json](../../../configs/forge/task-documentation/rotated_critic_mode_recovery.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_rotated_critic.py](../../../benchmarks/toy_audit/api_rotated_critic.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/matched_codebook.py](../../../experiments/forge/matched_codebook.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/rotated_critic.py](../../../experiments/forge/rotated_critic.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [lib/toy_models.py](../../../lib/toy_models.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
