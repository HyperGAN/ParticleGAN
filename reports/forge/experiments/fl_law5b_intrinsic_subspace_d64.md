<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance (`fl_law5b_intrinsic_subspace_d64`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5B](../LAWS_HUB.md#law5b) |
| **Edge Cases** | `intrinsic-subspace` `high-dimensional` `haar-rotated-64d` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `law5_probe` / `fl_law5b_intrinsic_subspace_d64` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Simplified standalone public-API Law 5B probe isolating d_amb >> d_int (32x ambient-to-intrinsic ratio): embeds a 4-mode 2D corner Gaussian (sigma_int=0.08) via a fixed Haar orthogonal rotation Q in O(64) into R^64 plus 62D isotropic orthogonal nuisance noise (sigma_nuis=0.05, RMS ~ 5x sigma_int), crossing legacy ambient dim > 16 cutoffs without Conv/ViT/orphan confounds.

> [!NOTE]
> **Protocol notes:** Stationary Tier-2 required Law 5B probe (1,000 updates, B=128, P=256, z_dim=8, MoG prior sigma=0.05, public GANTrainer, protocol seed 0, deterministic_orthogonal_ init, isolated RNGs, actual-training goal.gif).

## Laws & Edge Cases Targeted

- **[Law 5B: Intrinsic & Feature-Space Metric Geometry](../LAWS_HUB.md#law5b)** ([Law 5B theory](../../../docs/four-laws.md#law-5--observation--statistical-metric-identifiability)) — Is the target probability measure identifiable through the observation channel and statistical metric from finite batches?
- **Edge-case tags:** `intrinsic-subspace`, `high-dimensional`, `haar-rotated-64d`

## Common Failure Mode

Coordinate-aligned regularizers, ambient L2 concentration, or hardcoded dim > 16 cutoffs collapse intrinsic 2D modes, distort mode masses, or collapse/explode the 62D orthogonal nuisance floor.

## Visual Schematic

![Target and protocol schematic for fl_law5b_intrinsic_subspace_d64](assets/fl_law5b_intrinsic_subspace_d64.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=8)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law5b_intrinsic_subspace_d64 (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=64, in_dim=64, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `4` |
| `intrinsic_hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `intrinsic_sw1` | `<=` | `0.2` |
| `nuisance_rms_ratio` | `>=` | `0.5` |
| `nuisance_rms_ratio` | `<=` | `1.6` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v15` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | — |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks fl_law5b_intrinsic_subspace_d64
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json)
- Source code: [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py)
- Source code: [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/task-documentation/fl_law5b_intrinsic_subspace_d64.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`, `EXPERIMENT_DOC`)
- **Read-only Python AST source:** [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py) (AST symbols: `__doc__`)
