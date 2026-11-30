<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail (`fl_law4_narrow_trust_kreiss`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) · [Law 4.3](../LAWS_HUB.md#law4_game) |
| **Edge Cases** | `width-mismatch-16x` `rare-1pct-tanh-rail` `kreiss-transient-control` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_narrow_trust_kreiss` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Standalone Law 4.1a functional realization probe pairing a narrow 64-wide 3*tanh generator against a wide 256-wide discriminator (16x Kreiss mismatch) on 4 major modes plus a 1% rare saturated rail mode at (0, 2.94), decoupled from BatchNorm Conv2d stability.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 600 updates, B=128, P=256; decoupled from BN-DCGAN stability).

## Laws & Edge Cases Targeted

- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** ([Law 4.1a theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** ([Law 4.3 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `width-mismatch-16x`, `rare-1pct-tanh-rail`, `kreiss-transient-control`

## Common Failure Mode

Width-blind uniform learning rates or overly aggressive global trust clipping starve narrow generators before reaching the 1% saturated tanh rail, while unguarded Kreiss transients destabilize mass balance.

## Visual Schematic

![Target and protocol schematic for fl_law4_narrow_trust_kreiss](assets/fl_law4_narrow_trust_kreiss.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_narrow_trust_kreiss (600 steps, 5 sustained)"]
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
| Architecture | `family=narrow_kreiss_tanh_mlp, narrow_g_width=64, wide_d_width=256` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `narrow_modes` | `==` | `5` |
| `narrow_rare_recall` | `>=` | `0.45` |
| `narrow_mass_tv` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v4 --candidate unified-v12 --tasks fl_law4_narrow_trust_kreiss
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_narrow_trust_kreiss.json](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_narrow_trust_kreiss.json](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_narrow_trust_kreiss.json](../../../configs/forge/task-documentation/fl_law4_narrow_trust_kreiss.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
