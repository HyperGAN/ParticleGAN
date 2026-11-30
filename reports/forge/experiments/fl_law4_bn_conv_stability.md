<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability (`fl_law4_bn_conv_stability`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) |
| **Edge Cases** | `bn-dcgan-1d-overdrive` `conv2d-batchnorm-stability` `critic-logit-band` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_bn_conv_stability` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Standalone Law 4.1b BatchNorm & Conv2d stability probe training a compact 16x16x3 4-class RGB Radford BN-DCGAN (W=128), gating 4/4 modes, sample HQ >= 0.85, balanced class mass (mass_tv <= 0.14), and bounded critic logit margin in [-5, 10] — cleanly separated from non-BN MLP width/trust tasks.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 600 updates, B=64, P=64; decoupled from narrow MLP trust).

## Laws & Edge Cases Targeted

- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** ([Law 4.1b theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `bn-dcgan-1d-overdrive`, `conv2d-batchnorm-stability`, `critic-logit-band`

## Common Failure Mode

Overdriving 1D BatchNorm/bias parameters with Glorot matrix scaling, excessive gradient chatter damping, or uncalibrated critic penalties causes mode skew (mass_tv > 0.14), visual collapse, or runaway logit margins.

## Visual Schematic

![Target and protocol schematic for fl_law4_bn_conv_stability](assets/fl_law4_bn_conv_stability.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=64, z=16)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_bn_conv_stability (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=64` / `z_dim=16` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=compact_bn_dcgan16, bn_conv_width=128, bn_image_size=16` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `bn_conv_modes` | `==` | `4` |
| `bn_conv_hq` | `>=` | `0.85` |
| `bn_conv_mass_tv` | `<=` | `0.14` |
| `bn_conv_margin_in_band` | `==` | `1.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v4 --candidate unified-v12 --tasks fl_law4_bn_conv_stability
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_bn_conv_stability.json](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_bn_conv_stability.json](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_bn_conv_stability.json](../../../configs/forge/task-documentation/fl_law4_bn_conv_stability.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
