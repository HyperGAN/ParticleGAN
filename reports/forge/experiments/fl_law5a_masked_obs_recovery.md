<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks) (`fl_law5a_masked_obs_recovery`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 5A](../LAWS_HUB.md#law5a) |
| **Edge Cases** | `masked-observation` `observation-injectivity` `4d-subspace` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `law5_probe` / `fl_law5a_masked_obs_recovery` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Simplified standalone public-API Law 5A probe: lifts a 4-mode 2D corner Gaussian orthogonally into R^4 via a full-spark 4x2 basis and exposes ONLY 3-of-4 leave-one-sensor-out masked observations (y * m, m) during training (25% missingness; zero complete rows; provably population-injective). Evaluates complete unmasked G(z) outputs to verify cross-sensor subspace coherence (off_plane_rms <= 0.08) and unshrunk variance (var_ratio_err <= 0.25).

> [!NOTE]
> **Protocol notes:** Stationary Tier-2 required Law 5A probe (1,200 updates, B=128, P=128, MoG prior sigma=0.05, protocol seed 0, deterministic_orthogonal_ init, isolated RNGs, zero complete training rows, actual-training goal.gif).

## Laws & Edge Cases Targeted

- **[Law 5A: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law5a)** ([Law 5A theory](../../../docs/four-laws.md#law-5--observation--statistical-metric-identifiability)) — Is the target probability measure identifiable through the observation channel and statistical metric from finite batches?
- **Edge-case tags:** `masked-observation`, `observation-injectivity`, `4d-subspace`

## Common Failure Mode

Omitting mask metadata or coupling independent masks via ambient L2^2 shrinks recovered modes toward X* = p * E[Y] (var_ratio_err = 0.4375 at p = 0.75) or breaks cross-sensor subspace alignment (off_plane_rms >> 0.08).

## Visual Schematic

![Target and protocol schematic for fl_law5a_masked_obs_recovery](assets/fl_law5a_masked_obs_recovery.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=4)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law5a_masked_obs_recovery (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=masked_ambient_mlp, hidden=64, layers=2, out_dim=4, in_dim=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `4` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `off_plane_rms` | `<=` | `0.08` |
| `var_ratio_err` | `<=` | `0.25` |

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
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks fl_law5a_masked_obs_recovery
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law5a_masked_obs_recovery.json](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json)
- Source code: [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py)
- Source code: [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law5a_masked_obs_recovery.json](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law5a_masked_obs_recovery.json](../../../configs/forge/task-documentation/fl_law5a_masked_obs_recovery.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`, `EXPERIMENT_DOC`)
- **Read-only Python AST source:** [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py) (AST symbols: `__doc__`)
