<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 2.3 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Mixed-AD & Slope Observables (`fl_law2_deriv_gn_vit_sprites_v3`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) · [Law 2.3](../LAWS_HUB.md#law2_deriv) · [Law 3.2](../LAWS_HUB.md#law3_metric) |
| **Edge Cases** | `groupnorm-vit-critic` `double-backward-ad` `image-dimension-scaling` `mixed-derivative-bias` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law2_deriv_gn_vit_sprites_v3` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Repaired Law 2.1/2.3 image-critic probe on 32x32x3 4-class RGB sprites with a ResNet+GroupNorm+Patch-4 ViT critic, adding direct public observables for whitened slope p99/median, logit gauge, and a read-only forked-RNG cosine check against exact RoR parameter gradients (penalty_grad_cos_ror >= 0.90).

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,600 updates, B=32, P=64, supersedes `fl_law2_groupnorm_and_vit_sprites_v2`).

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** ([Law 2.1 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** ([Law 2.3 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** ([Law 3.2 theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `groupnorm-vit-critic`, `double-backward-ad`, `image-dimension-scaling`, `mixed-derivative-bias`

## Common Failure Mode

Ad-hoc ambient sqrt(dim_x) image rescaling collapses whitened slope penalties by orders of magnitude on 32x32x3 inputs, while biased finite-difference or unsupported double-backward paths diverge from exact RoR gradients (failing penalty_grad_cos_ror or blowing up critic_whitened_slope_p99).

## Visual Schematic

![Target and protocol schematic for fl_law2_deriv_gn_vit_sprites_v3](assets/fl_law2_deriv_gn_vit_sprites_v3.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law2_deriv_gn_vit_sprites_v3 (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=resnet_gn_vit_sprites32, image_size=32, channels=3, gen_channels=32, critic_channels=16, vit_dim=32, vit_heads=4, patch_size=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_finite` | `==` | `1.0` |
| `critic_whitened_slope_p99` | `<=` | `4.0` |
| `critic_whitened_slope_med` | `>=` | `0.001` |
| `critic_logit_gauge_abs` | `<=` | `1.0` |
| `penalty_grad_cos_ror` | `>=` | `0.9` |
| `mode_coverage` | `>=` | `1.0` |
| `sprite_hq` | `>=` | `0.85` |
| `template_rmse` | `<=` | `0.12` |
| `mass_tv` | `<=` | `0.14` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law2_deriv_gn_vit_sprites_v3
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_deriv_gn_vit_sprites_v3.json](../../../configs/forge/task-documentation/fl_law2_deriv_gn_vit_sprites_v3.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
