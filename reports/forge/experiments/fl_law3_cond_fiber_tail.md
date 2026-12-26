<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.3a Probe: Drifting Outer-5% Conditional Fiber Tail Deconfounding (`fl_law3_cond_fiber_tail`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* |
| **Context only** | [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `conditional-outer-tail` `sparse-stratum-budget` `analytical-chi2-tail-eval` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_cond_fiber_tail` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Standalone Law 3.3a conditional fiber probe on a 4-stratum drifting conditional Gaussian Y|(t,c) ~ N(A_t c, Sigma_t) with training batch B=64 (alpha*B/T = 0.8 < 1) and exact analytical memoryless chi2_2 outer-5% tail evaluation (512 contexts/stratum = 2,048 tail evaluations so exact oracles pass 24/24 seeds cleanly).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 1,000 updates, B=64, P=64, public_components; decoupled from BiGAN inversion).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `conditional-outer-tail`, `sparse-stratum-budget`, `analytical-chi2-tail-eval`

## Common Failure Mode

The gates bound the outer-tail mean error by 0.45 and the whitened residual eigenvalues within [0.55, 1.55] across each stratum. Deterministic context-dependent residuals can satisfy both pooled moment tests.

## Visual Schematic

![Target and protocol schematic for fl_law3_cond_fiber_tail](assets/fl_law3_cond_fiber_tail.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=64, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law3_cond_fiber_tail (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=64` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=cond_fiber_tail_mlp, hidden=64, layers=2, strata=4, cond_dim=2, out_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `cond_tail_mean_err` | `<=` | `0.45` |
| `cond_tail_eig_min` | `>=` | `0.55` |
| `cond_tail_eig_max` | `<=` | `1.55` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_cond_fiber_tail) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law3_cond_fiber_tail.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.026` | 5.56 kJ (J-to-PASS) | cond_tail_eig_max=1.344, cond_tail_eig_min=0.5643, cond_tail_mean_err=0.06547, final_min_margin=0.02607 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.024` | 5.60 kJ (J-to-PASS) | cond_tail_eig_max=1.244, cond_tail_eig_min=0.5634, cond_tail_mean_err=0.06681, final_min_margin=0.02429 | [0e3767c4b66443bd853083c89ad58a71.json](../technique-receipts/0e3767c4b66443bd853083c89ad58a71.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.023` | 5.98 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [8e912ad4ac2b4d758c9adfe31627a5d4.json](../technique-receipts/8e912ad4ac2b4d758c9adfe31627a5d4.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.023` | 8.08 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.085` | 5.68 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [6d0abd1fc0584c4ea89bb72877f267c1.json](../technique-receipts/6d0abd1fc0584c4ea89bb72877f267c1.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.085` | 6.63 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [ec10ad2d42154b2e8f0d80445ad03c8a.json](../technique-receipts/ec10ad2d42154b2e8f0d80445ad03c8a.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.107` | 5.35 kJ | cond_tail_eig_max=1.035, cond_tail_eig_min=0.598, cond_tail_mean_err=0.06554, final_min_margin=0.08725 | [3bb8f08fe12b47d984a39e61520f4847.json](../technique-receipts/3bb8f08fe12b47d984a39e61520f4847.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.024` | 5.60 kJ (J-to-PASS) | cond_tail_eig_max=1.244, cond_tail_eig_min=0.5634, cond_tail_mean_err=0.06681, final_min_margin=0.02429 | [0e3767c4b66443bd853083c89ad58a71.json](../technique-receipts/0e3767c4b66443bd853083c89ad58a71.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.023` | 5.98 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [8e912ad4ac2b4d758c9adfe31627a5d4.json](../technique-receipts/8e912ad4ac2b4d758c9adfe31627a5d4.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.023` | 7.29 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.023` | 8.08 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.085` | 5.68 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [6d0abd1fc0584c4ea89bb72877f267c1.json](../technique-receipts/6d0abd1fc0584c4ea89bb72877f267c1.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.085` | 6.63 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [ec10ad2d42154b2e8f0d80445ad03c8a.json](../technique-receipts/ec10ad2d42154b2e8f0d80445ad03c8a.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.107` | 5.35 kJ | cond_tail_eig_max=1.035, cond_tail_eig_min=0.598, cond_tail_mean_err=0.06554, final_min_margin=0.08725 | [3bb8f08fe12b47d984a39e61520f4847.json](../technique-receipts/3bb8f08fe12b47d984a39e61520f4847.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-2.901` | 2.81 kJ | cond_tail_eig_max=5.043, cond_tail_eig_min=0.848, cond_tail_mean_err=0.2494, final_min_margin=-2.254 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-4.040` | 1.80 kJ | cond_tail_eig_max=3.876, cond_tail_eig_min=1.058, cond_tail_mean_err=0.1998, final_min_margin=-1.501 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-4.386` | 2.20 kJ | cond_tail_eig_max=1.108, cond_tail_eig_min=0.3887, cond_tail_mean_err=0.07115, final_min_margin=-0.2933 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-37.650` | 3.01 kJ | cond_tail_eig_max=38.35, cond_tail_eig_min=1.233, cond_tail_mean_err=0.2, final_min_margin=-23.74 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.024` | 5.60 kJ (J-to-PASS) | cond_tail_eig_max=1.244, cond_tail_eig_min=0.5634, cond_tail_mean_err=0.06681, final_min_margin=0.02429 | [0e3767c4b66443bd853083c89ad58a71.json](../technique-receipts/0e3767c4b66443bd853083c89ad58a71.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.023` | 5.98 kJ (J-to-PASS) | cond_tail_eig_max=1.231, cond_tail_eig_min=0.5625, cond_tail_mean_err=0.0549, final_min_margin=0.02268 | [8e912ad4ac2b4d758c9adfe31627a5d4.json](../technique-receipts/8e912ad4ac2b4d758c9adfe31627a5d4.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.085` | 5.68 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [6d0abd1fc0584c4ea89bb72877f267c1.json](../technique-receipts/6d0abd1fc0584c4ea89bb72877f267c1.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.085` | 6.63 kJ | cond_tail_eig_max=1.333, cond_tail_eig_min=0.8113, cond_tail_mean_err=0.04839, final_min_margin=0.14 | [ec10ad2d42154b2e8f0d80445ad03c8a.json](../technique-receipts/ec10ad2d42154b2e8f0d80445ad03c8a.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.107` | 5.35 kJ | cond_tail_eig_max=1.035, cond_tail_eig_min=0.598, cond_tail_mean_err=0.06554, final_min_margin=0.08725 | [3bb8f08fe12b47d984a39e61520f4847.json](../technique-receipts/3bb8f08fe12b47d984a39e61520f4847.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law3_cond_fiber_tail"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v4 --all-tiers | jq '.tasks[] | select(.task == "fl_law3_cond_fiber_tail")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_cond_fiber_tail.json](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_cond_fiber_tail.json](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_cond_fiber_tail.json](../../../configs/forge/task-documentation/fl_law3_cond_fiber_tail.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
