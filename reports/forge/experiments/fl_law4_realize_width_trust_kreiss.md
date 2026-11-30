<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN (`fl_law4_realize_width_trust_kreiss`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) · [Law 4.3](../LAWS_HUB.md#law4_game) |
| **Edge Cases** | `width-mismatch-16x` `rare-1pct-tanh-rail` `bn-dcgan-1d-overdrive` `two-player-logit-band` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_realize_width_trust_kreiss` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Audited paired twin closing Law 4.1 functional realization and Law 4.3 two-player balance gaps: Arm A pairs a narrow 64-wide 3*tanh G against a wide 256-wide D (16x Kreiss mismatch) on 4 major + 1% rare rail mode (y=2.94), while Arm B trains a 16x16x3 4-class RGB Radford BN-DCGAN with a logit-margin band.

> [!NOTE]
> **Protocol notes:** Legacy combined Aligned Laws v3 probe (`aligned-laws-v3`; split in `aligned-laws-v4` into `fl_law4_narrow_trust_kreiss` and `fl_law4_bn_conv_stability`).

## Laws & Edge Cases Targeted

- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** ([Law 4.1a theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** ([Law 4.1b theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** ([Law 4.3 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `width-mismatch-16x`, `rare-1pct-tanh-rail`, `bn-dcgan-1d-overdrive`, `two-player-logit-band`

## Common Failure Mode

Uniform width-blind step sizes either starve narrow MLPs on rare saturated rails or overdrive 1D BN/bias parameters on Conv2d DCGANs, causing mode collapse or runaway critic logit margins outside [-5, 10].

## Visual Schematic

![Target and protocol schematic for fl_law4_realize_width_trust_kreiss](assets/fl_law4_realize_width_trust_kreiss.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_realize_width_trust_kreiss (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_narrow_kreiss_and_bn_dcgan16, narrow_g_width=64, wide_d_width=256, bn_conv_width=128, bn_image_size=16` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `narrow_modes` | `==` | `5` |
| `narrow_rare_recall` | `>=` | `0.45` |
| `narrow_mass_tv` | `<=` | `0.12` |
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
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law4_realize_width_trust_kreiss
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_realize_width_trust_kreiss.json](../../../configs/forge/task-documentation/fl_law4_realize_width_trust_kreiss.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
