<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness (`fl_law2_deriv_smooth_vit`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.3](../LAWS_HUB.md#law2_deriv) · [Law 2.1](../LAWS_HUB.md#law2_slope) |
| **Edge Cases** | `groupnorm-vit-critic` `double-backward-ad` `mixed-derivative-bias` `smooth-silu-sdpa` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law2_deriv_smooth_vit` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Standalone Law 2.3 mixed-derivative faithfulness probe on a smooth SiLU+GELU ResNet+GroupNorm+Patch-4 ViT critic (eliminating LeakyReLU finite-difference kink confounding and decoupled from Law 2.1 sprite convergence): verifies K=32 stateless forked-RNG cosine alignment between the critic regularizer's parameter gradients and exact RoR (penalty_grad_cos_ror >= 0.90) with finite, bounded whitened slopes.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 600 updates, B=32, P=64, K=32 stateless RoR gradient alignment).

## Laws & Edge Cases Targeted

- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** ([Law 2.3 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** ([Law 2.1 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **Edge-case tags:** `groupnorm-vit-critic`, `double-backward-ad`, `mixed-derivative-bias`, `smooth-silu-sdpa`

## Common Failure Mode

Biased mixed-AD approximations, broken critic-penalty module bindings, uncalibrated secant perturbations, or silent fallback to zero penalty diverge from exact RoR gradients and fail penalty_grad_cos_ror >= 0.90.

## Visual Schematic

![Target and protocol schematic for fl_law2_deriv_smooth_vit](assets/fl_law2_deriv_smooth_vit.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=64, z=8)"] --> G["Generator G(z)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: fl_law2_deriv_smooth_vit (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=64` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=smooth_silu_resnet_gn_vit_sprites32, image_size=32, channels=3, gen_channels=32, critic_channels=16, vit_dim=32, vit_heads=4, patch_size=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_finite` | `==` | `1.0` |
| `critic_whitened_slope_p99` | `<=` | `4.0` |
| `critic_whitened_slope_med` | `>=` | `0.001` |
| `critic_logit_gauge_abs` | `<=` | `1.0` |
| `penalty_grad_cos_ror` | `>=` | `0.9` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v4 --candidate unified-v12 --tasks fl_law2_deriv_smooth_vit
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_deriv_smooth_vit.json](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_deriv_smooth_vit.json](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_deriv_smooth_vit.json](../../../configs/forge/task-documentation/fl_law2_deriv_smooth_vit.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
