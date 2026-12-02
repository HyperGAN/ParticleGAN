<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Extreme Nash Imbalance: >600x Overpowered Generator (G >> D) (`nash_overpowered_generator_ring16`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) · [Law 4.3](../LAWS_HUB.md#law4_game) |
| **Edge Cases** | `hostile-nash-imbalance` `kreiss-blowup` `ring-mixture` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `imbalance_nash` / `nash_overpowered_generator_ring16` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Reverses capacity asymmetry: pits a >600x larger 2.2x-amplified off-manifold generator (512x4) against a tiny 32x2 Fourier-1 tilted critic on a 16-mode ring, directly stressing Law 4.3 displacement/Kreiss control.

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task (1,600 updates).

## Laws & Edge Cases Targeted

- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** ([Law 4.1a theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** ([Law 4.3 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `hostile-nash-imbalance`, `kreiss-blowup`, `ring-mixture`

## Common Failure Mode

Without displacement and Kreiss control, the massive generator rockets past the tiny critic in violent non-normal excursions before the critic can build an informative potential.

## Visual Schematic

![Target and protocol schematic for nash_overpowered_generator_ring16](assets/nash_overpowered_generator_ring16.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=256, z=4)"] --> G["Generator: 512x4 Overpowered (2.2x amp)"]
    G --> D["Critic: 32x2 Tiny Tilted D"]
    D --> Gate["Gate: nash_overpowered_generator_ring16 (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `r4-occam-ablation-v1` (T1 diagnostic), `t4_imbalance_nash_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `16` |
| `hq` | `>=` | `0.72` |
| `mass_tv` | `<=` | `0.18` |
| `sw1_normalized` | `<=` | `0.12` |
| `component_core_covariance_error` | `<=` | `1.28` |
| `component_core_min_eigen_ratio` | `>=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed nash_overpowered_generator_ring16 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/nash_overpowered_generator_ring16.gif) |
| **Unified** | `unified-v15` | **PASS** | recomputed nash_overpowered_generator_ring16 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v15/nash_overpowered_generator_ring16.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | imbalance_nash requires an effective MoGParticlePrior | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `BLOCKED` | nash_overpowered_generator_ring16: clean/live scoring has no declared policy-control evide | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | **FAIL** | failed nash_overpowered_generator_ring16 thresholds: modes == 16, hq >= 0.72, component_co | [WFR-Core](../families/wfr_core.md#cohort-cuda-42a130a78fc3) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/nash_overpowered_generator_ring16.gif) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks nash_overpowered_generator_ring16
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/nash_overpowered_generator_ring16.json](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json)
- Source code: [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py)
- Source code: [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/nash_overpowered_generator_ring16.json](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/nash_overpowered_generator_ring16.json](../../../configs/forge/task-documentation/nash_overpowered_generator_ring16.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py) (AST symbols: `__doc__`)
