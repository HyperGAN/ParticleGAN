<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery (`fl_law3_obs_indep_mask_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.1](../LAWS_HUB.md#law3_obs) *(exercises)* |
| **Context only** | [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `independent-masks` `ambient-shrinkage-bias` `partial-observability` `full-gan-trainer` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_obs_indep_mask_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 3.1 partial-observability probe lifting 4 2D corner modes orthogonally into R^8 via a full-spark orthonormal matrix and exposing only independent 4-of-8 block masks M1 perp M2 (p=0.50) through the full unmodified GANTrainer with zero dropped transport or conditional-fiber hijacking.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=128, supersedes `fl_law5a_masked_obs_recovery`).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`recover_partially_observed_distribution`](../capabilities/recover_partially_observed_distribution.md) — Partial & Masked Observation Distribution Recovery** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover the complete uncorrupted target distribution from randomly masked, block-dropped, or partially observed finite batches (with independent masks M_1 perp M_2) without scale-erasing normalization distortion or independent-mask shrinkage toward p * E[Y].

## Laws & Edge Cases Targeted

- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** — `Exercises` [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `independent-masks`, `ambient-shrinkage-bias`, `partial-observability`, `full-gan-trainer`

## Common Failure Mode

Half-scale shrinkage distorts the recovered centers and global variance. Four point masses exactly at the true centers still pass both gates despite having zero within-mode variance.

## Visual Schematic

![Target and protocol schematic for fl_law3_obs_indep_mask_v2](assets/fl_law3_obs_indep_mask_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=4)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_obs_indep_mask_v2 (1200 steps, 5 sustained)"]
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
| Architecture | `family=observation_mask_mlp_gan, hidden=64, layers=2, out_dim=8, critic_in_dim=16, obs_prob=0.5` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `4` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `off_plane_rms` | `<=` | `0.08` |
| `var_ratio_err` | `<=` | `0.2` |
| `center_shrinkage_err` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_obs_indep_mask_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law3_obs_indep_mask_v2.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 2.93 kJ (J-to-PASS) | center_shrinkage_err=0.001441, final_min_margin=0.1765, finite_fraction=1, hq=1 | [1a6eb715056c4059b8d7fc97382bdc8a.json](../technique-receipts/1a6eb715056c4059b8d7fc97382bdc8a.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.176` | 3.73 kJ (J-to-PASS) | center_shrinkage_err=0.001036, final_min_margin=0.1765, finite_fraction=1, hq=1 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.170` | 1.37 kJ (J-to-PASS) | center_shrinkage_err=0.0227, final_min_margin=0.1759, finite_fraction=1, hq=0.9995 | [76d8b85943c74d7fa4cb9b3d99b37704.json](../technique-receipts/76d8b85943c74d7fa4cb9b3d99b37704.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.164` | 1.49 kJ (J-to-PASS) | center_shrinkage_err=0.02617, final_min_margin=0.1742, finite_fraction=1, hq=0.998 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.163` | 1.84 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [607997bc51ce4baab6e41f45da87a477.json](../technique-receipts/607997bc51ce4baab6e41f45da87a477.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.163` | 1.52 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [2efe69a02ddb43a5a0adb42f64d641dd.json](../technique-receipts/2efe69a02ddb43a5a0adb42f64d641dd.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.163` | 1.72 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [b8678bb3cc8a4ee2adf0848fdab489d1.json](../technique-receipts/b8678bb3cc8a4ee2adf0848fdab489d1.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.176` | 3.40 kJ (J-to-PASS) | center_shrinkage_err=0.001036, final_min_margin=0.1765, finite_fraction=1, hq=1 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 2.93 kJ (J-to-PASS) | center_shrinkage_err=0.001441, final_min_margin=0.1765, finite_fraction=1, hq=1 | [1a6eb715056c4059b8d7fc97382bdc8a.json](../technique-receipts/1a6eb715056c4059b8d7fc97382bdc8a.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.176` | 3.73 kJ (J-to-PASS) | center_shrinkage_err=0.001036, final_min_margin=0.1765, finite_fraction=1, hq=1 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.170` | 1.37 kJ (J-to-PASS) | center_shrinkage_err=0.0227, final_min_margin=0.1759, finite_fraction=1, hq=0.9995 | [76d8b85943c74d7fa4cb9b3d99b37704.json](../technique-receipts/76d8b85943c74d7fa4cb9b3d99b37704.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.163` | 1.84 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [607997bc51ce4baab6e41f45da87a477.json](../technique-receipts/607997bc51ce4baab6e41f45da87a477.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.163` | 1.52 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [2efe69a02ddb43a5a0adb42f64d641dd.json](../technique-receipts/2efe69a02ddb43a5a0adb42f64d641dd.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.163` | 1.72 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [b8678bb3cc8a4ee2adf0848fdab489d1.json](../technique-receipts/b8678bb3cc8a4ee2adf0848fdab489d1.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.495` | 1.87 kJ | center_shrinkage_err=0.0151, final_min_margin=0.07996, finite_fraction=1, hq=0.918 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.921` | 2.14 kJ | center_shrinkage_err=0.03815, final_min_margin=-0.4603, finite_fraction=1, hq=0.9717 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-6.598` | 6.33 kJ | center_shrinkage_err=0.9094, final_min_margin=-6.578, finite_fraction=1, hq=0 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-7.199` | 4.25 kJ | center_shrinkage_err=0.9732, final_min_margin=-7.11, finite_fraction=1, hq=0 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 2.93 kJ (J-to-PASS) | center_shrinkage_err=0.001441, final_min_margin=0.1765, finite_fraction=1, hq=1 | [1a6eb715056c4059b8d7fc97382bdc8a.json](../technique-receipts/1a6eb715056c4059b8d7fc97382bdc8a.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.170` | 1.37 kJ (J-to-PASS) | center_shrinkage_err=0.0227, final_min_margin=0.1759, finite_fraction=1, hq=0.9995 | [76d8b85943c74d7fa4cb9b3d99b37704.json](../technique-receipts/76d8b85943c74d7fa4cb9b3d99b37704.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.163` | 1.84 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [607997bc51ce4baab6e41f45da87a477.json](../technique-receipts/607997bc51ce4baab6e41f45da87a477.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.163` | 1.52 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [2efe69a02ddb43a5a0adb42f64d641dd.json](../technique-receipts/2efe69a02ddb43a5a0adb42f64d641dd.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.163` | 1.72 kJ (J-to-PASS) | center_shrinkage_err=0.01539, final_min_margin=0.1753, finite_fraction=1, hq=0.999 | [b8678bb3cc8a4ee2adf0848fdab489d1.json](../technique-receipts/b8678bb3cc8a4ee2adf0848fdab489d1.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law3_obs_indep_mask_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law3_obs_indep_mask_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_obs_indep_mask_v2.json](../../../configs/forge/task-documentation/fl_law3_obs_indep_mask_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
