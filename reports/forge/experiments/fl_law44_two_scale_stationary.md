<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence (`fl_law44_two_scale_stationary`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `extreme-scale-1e-5x` `extreme-scale-1e4x` `scale-equivariance` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law44_two_scale_stationary` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law44_highd_sparse_prior_and_shock: executes two completely independent stationary 2D 4-mode GAN runs at fixed coordinate scales s = 1e-5 and s = 1e4 (1e9x ratio) under one unchanged global recipe with zero shocks or rotations.

> [!NOTE]
> **Protocol notes:** Tier-4 stretch & Four Laws Adherence Law 4 probe (800 stationary updates per independent scale arm, zero mid-run shifts).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.
  Declared gate metrics include `low_modes`, `low_hq`, `low_sw1`, `low_mass_tv`, `high_modes`, `high_hq`, `high_sw1`, `high_mass_tv`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `extreme-scale-1e-5x`, `extreme-scale-1e4x`, `scale-equivariance`

## Common Failure Mode

Absolute step-size or gradient-penalty floors freeze training at s = 1e-5, while unnormalized Lipschitz penalties or unscaled critic logits blow up or saturate at s = 1e4.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Absolute step-size or gradient-penalty floors freeze training at s = 1e-5, while unnormalized Lipschitz penalties or unscaled critic logits blow up or saturate at s = 1e4.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law44_two_scale_stationary with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law44_two_scale_stationary](assets/fl_law44_two_scale_stationary.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=128, z=4)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law44_two_scale_stationary (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=scaled_output_mlp, discriminator_family=simple_mlp, hidden=64, layers=2, out_dim=2, fourier=0, low_scale=1e-05, high_scale=10000.0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `low_modes` | `==` | `4` |
| `low_hq` | `>=` | `0.85` |
| `low_sw1` | `<=` | `0.25` |
| `low_mass_tv` | `<=` | `0.15` |
| `high_modes` | `==` | `4` |
| `high_hq` | `>=` | `0.85` |
| `high_sw1` | `<=` | `0.25` |
| `high_mass_tv` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law44_two_scale_stationary.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law44_two_scale_stationary.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed low_hq >= 0.85, high_modes == 4, high_hq >= 0.85, high_sw1 <= 0.25 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law44_two_scale_stationary.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law44_two_scale_stationary requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **E22** | `e22` | `BLOCKED` | fl_law44_two_scale_stationary: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.158` | 1.60 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.006499, final_min_margin=0.1598, finite_fraction=1, high_hq=0.9858 | [75fdd0733b7e4de79baa4f775481350b.json](../technique-receipts/75fdd0733b7e4de79baa4f775481350b.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.156` | 1.27 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.002313, final_min_margin=0.1558, finite_fraction=1, high_hq=0.9824 | [61416d1cd57b495baa42026f90ba9b67.json](../technique-receipts/61416d1cd57b495baa42026f90ba9b67.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.154` | 2.10 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.003339, final_min_margin=0.1656, finite_fraction=1, high_hq=1 | [c2e9799b979442f192933974e927d5f8.json](../technique-receipts/c2e9799b979442f192933974e927d5f8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.154` | 1.86 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.02479, final_min_margin=0.1656, finite_fraction=1, high_hq=0.998 | [311b249c209d45bd82bf9bc5a223dde5.json](../technique-receipts/311b249c209d45bd82bf9bc5a223dde5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.153` | 1.99 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.01474, final_min_margin=0.1667, finite_fraction=1, high_hq=0.9917 | [9be2e1f9f1544158b0db550c0acda114.json](../technique-receipts/9be2e1f9f1544158b0db550c0acda114.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.153` | 2.07 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.01474, final_min_margin=0.1667, finite_fraction=1, high_hq=0.9917 | [1dd935973c904a8cb350d6086093b5d1.json](../technique-receipts/1dd935973c904a8cb350d6086093b5d1.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.137` | 1.98 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.01275, final_min_margin=0.1483, finite_fraction=1, high_hq=0.9761 | [e0525353a6dc4c63a6f4b8b594691492.json](../technique-receipts/e0525353a6dc4c63a6f4b8b594691492.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.077` | 5.19 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.05863, final_min_margin=0.09835, finite_fraction=1, high_hq=0.9336 | [83928a7074ad4fec9e7bb7f59838e150.json](../technique-receipts/83928a7074ad4fec9e7bb7f59838e150.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 2.03 kJ (J-to-PASS) | diag_scale_sw1_abs_diff=0.007413, finite_fraction=1, high_hq=0.9995, high_mass_tv=0.005859 | [82811fcbcc634e15abffa282dc959a17.json](../technique-receipts/82811fcbcc634e15abffa282dc959a17.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.550` | 1.85 kJ | diag_scale_sw1_abs_diff=0.156, final_min_margin=-0.4968, finite_fraction=1, high_hq=0.4277 | [a8df7f8517dc49a4b62ec33f47c8c176.json](../technique-receipts/a8df7f8517dc49a4b62ec33f47c8c176.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.617` | 2.65 kJ | diag_scale_sw1_abs_diff=0.2008, final_min_margin=-0.6174, finite_fraction=1, high_hq=0.3252 | [3bf0f7f509244c9e9befe906897e61a5.json](../technique-receipts/3bf0f7f509244c9e9befe906897e61a5.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law44_two_scale_stationary"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law44_two_scale_stationary")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law44_two_scale_stationary.json](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law44_two_scale_stationary.json](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law44_two_scale_stationary.json](../../../configs/forge/task-documentation/fl_law44_two_scale_stationary.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
