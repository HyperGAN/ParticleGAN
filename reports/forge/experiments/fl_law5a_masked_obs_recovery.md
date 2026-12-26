<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks) (`fl_law5a_masked_obs_recovery`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.1](../LAWS_HUB.md#law3_obs) *(isolates)* |
| **Direct tests** | [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `masked-observation` `observation-injectivity` `4d-subspace` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `law5_probe` / `fl_law5a_masked_obs_recovery` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Simplified standalone public-API Law 5A probe: lifts a 4-mode 2D corner Gaussian orthogonally into R^4 via a full-spark 4x2 basis and exposes ONLY 3-of-4 leave-one-sensor-out masked observations (y * m, m) during training (25% missingness; zero complete rows; provably population-injective). Evaluates complete unmasked G(z) outputs to verify cross-sensor subspace coherence (off_plane_rms <= 0.08) and unshrunk variance (var_ratio_err <= 0.25).

> [!NOTE]
> **Protocol notes:** Stationary Tier-2 required Law 5A probe (1,200 updates, B=128, P=128, MoG prior sigma=0.05, protocol seed 0, deterministic_orthogonal_ init, isolated RNGs, zero complete training rows, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`recover_partially_observed_distribution`](../capabilities/recover_partially_observed_distribution.md) — Partial & Masked Observation Distribution Recovery** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover the complete uncorrupted target distribution from randomly masked, block-dropped, or partially observed finite batches (with independent masks M_1 perp M_2) without scale-erasing normalization distortion or independent-mask shrinkage toward p * E[Y].
  Declared gate metrics include `modes`, `hq`, `mass_tv`, `off_plane_rms`, `var_ratio_err`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** — `Isolates` [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Isolates` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `masked-observation`, `observation-injectivity`, `4d-subspace`

## Common Failure Mode

Omitting mask metadata or coupling independent masks via ambient L2^2 shrinks recovered modes toward X* = p * E[Y] (var_ratio_err = 0.4375 at p = 0.75) or breaks cross-sensor subspace alignment (off_plane_rms >> 0.08).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Omitting mask metadata or coupling independent masks via ambient L2^2 shrinks recovered modes toward X* = p * E[Y] (var_ratio_err = 0.4375 at p = 0.75) or breaks cross-sensor subspace alignment (off_plane_rms >> 0.08).

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law5a_masked_obs_recovery with one global recipe while preserving full-suite coverage.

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
| **Axiom** | `axiom-v6` | **FAIL** | Missed hq >= 0.85 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law5a_masked_obs_recovery.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law5a_masked_obs_recovery gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law5a_masked_obs_recovery.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed hq >= 0.85 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law5a_masked_obs_recovery.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | law5_probe task fl_law5a_masked_obs_recovery requires effective mog(sigma=0.05) | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law5a_masked_obs_recovery.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law5a_masked_obs_recovery.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law5a_masked_obs_recovery: clean/live scoring has no declared policy-control evidence a | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law5a_masked_obs_recovery.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law5a_masked_obs_recovery.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law5a_masked_obs_recovery.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law5a_masked_obs_recovery.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law5a_masked_obs_recovery.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law5a_masked_obs_recovery.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.117` | 837 J (J-to-PASS) | final_min_margin=0.1615, finite_fraction=1, hq=0.9873, mass_tv=0.03613 | [b99382a1b200418b9a078635fcb5f0b3.json](../technique-receipts/b99382a1b200418b9a078635fcb5f0b3.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.117` | 869 J (J-to-PASS) | final_min_margin=0.1615, finite_fraction=1, hq=0.9873, mass_tv=0.03613 | [89dc8ab26c2145f1aaf519864b80425f.json](../technique-receipts/89dc8ab26c2145f1aaf519864b80425f.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.117` | 896 J (J-to-PASS) | final_min_margin=0.1615, finite_fraction=1, hq=0.9873, mass_tv=0.03613 | [305125d6b3c34ce8b425490978f2205e.json](../technique-receipts/305125d6b3c34ce8b425490978f2205e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.078` | 981 J (J-to-PASS) | final_min_margin=0.1546, finite_fraction=1, hq=0.9814, mass_tv=0.03174 | [ccb34d1a60434b4da56d347fdeb2947d.json](../technique-receipts/ccb34d1a60434b4da56d347fdeb2947d.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.058` | 940 J (J-to-PASS) | final_min_margin=0.1696, finite_fraction=1, hq=0.9941, mass_tv=0.0376 | [146b60741b7b4f928dc075ed147b1928.json](../technique-receipts/146b60741b7b4f928dc075ed147b1928.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.058` | 818 J (J-to-PASS) | final_min_margin=0.1696, finite_fraction=1, hq=0.9941, mass_tv=0.0376 | [398183c2fb714ca5b3d2f2871440a5cf.json](../technique-receipts/398183c2fb714ca5b3d2f2871440a5cf.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.041` | 954 J (J-to-PASS) | final_min_margin=0.1684, finite_fraction=1, hq=0.9932, mass_tv=0.0376 | [64e1518c2122490e9c5d507aa2fe00c9.json](../technique-receipts/64e1518c2122490e9c5d507aa2fe00c9.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `965fc8f0` | **PASS** | — | 1.13 kJ (J-to-PASS) | finite_fraction=1, hq=0.8594, mass_tv=0.05469, modes=4 | [28bc46954aef4d1695e7760d620a37ae.json](../technique-receipts/28bc46954aef4d1695e7760d620a37ae.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `901ea8f3` | **PASS** | — | 390 J (J-to-PASS) | finite_fraction=1, hq=0.9541, mass_tv=0.04199, modes=4 | [bde8cf8ad87f45309e31f749d41e1f78.json](../technique-receipts/bde8cf8ad87f45309e31f749d41e1f78.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `08c3d754` | **PASS** | — | 223 J (J-to-PASS) | finite_fraction=1, hq=0.9878, mass_tv=0.008301, modes=4 | [7f2e014f4f2a4660bd164333805f037b.json](../technique-receipts/7f2e014f4f2a4660bd164333805f037b.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `2dfa4d81` | **PASS** | — | 238 J (J-to-PASS) | finite_fraction=1, hq=0.9971, mass_tv=0.008301, modes=4 | [0a00c73a9d144cc08fe3f7233481ab14.json](../technique-receipts/0a00c73a9d144cc08fe3f7233481ab14.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `e9b4ef6a` | **PASS** | — | 481 J (J-to-PASS) | finite_fraction=1, hq=0.999, mass_tv=0.05322, modes=4 | [72ac20d4dd074fa5a1bca2549e4d38ea.json](../technique-receipts/72ac20d4dd074fa5a1bca2549e4d38ea.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `6dcc6e50` | **PASS** | — | 445 J (J-to-PASS) | finite_fraction=1, hq=0.9478, mass_tv=0.05713, modes=4 | [2a551200aa204d81bc7bd96fc6efeabb.json](../technique-receipts/2a551200aa204d81bc7bd96fc6efeabb.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 1.54 kJ (J-to-PASS) | finite_fraction=1, hq=0.9956, mass_tv=0.0249, modes=4 | [896123101aa546c0b88306e16322998f.json](../technique-receipts/896123101aa546c0b88306e16322998f.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.134` | 3.60 kJ | final_min_margin=-0.08663, finite_fraction=1, hq=0.7764, mass_tv=0.02344 | [199fa2cb4e204da192302deec1fcf261.json](../technique-receipts/199fa2cb4e204da192302deec1fcf261.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.134` | 1.58 kJ | final_min_margin=0.06675, finite_fraction=1, hq=0.9067, mass_tv=0.02197 | [76a6e8bf422f4656b19c78b912c2b6af.json](../technique-receipts/76a6e8bf422f4656b19c78b912c2b6af.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.150` | 2.23 kJ | final_min_margin=0.06273, finite_fraction=1, hq=0.9033, mass_tv=0.02197 | [c7bf107b99604df992a688bac73e7bce.json](../technique-receipts/c7bf107b99604df992a688bac73e7bce.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `ab69cbd5` | **FAIL** | — | 1.14 kJ | finite_fraction=1, hq=0.9795, mass_tv=0.04199, modes=4 | [908f651622ea4b53bd03bc044fbb5f34.json](../technique-receipts/908f651622ea4b53bd03bc044fbb5f34.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `ae60fe82` | **FAIL** | — | 638 J | finite_fraction=1, hq=0.9995, mass_tv=0.02539, modes=4 | [d211bfb44f094335814afa23f9ffc474.json](../technique-receipts/d211bfb44f094335814afa23f9ffc474.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law5a_masked_obs_recovery"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law5a_masked_obs_recovery")'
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
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
