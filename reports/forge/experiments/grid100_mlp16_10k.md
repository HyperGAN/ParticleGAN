<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget) (`grid100_mlp16_10k`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `deep-spectral-contraction` `16-layer-mlp` `100-modes` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `native100` / `native_accuracy` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `10000` steps |

## What This Experiment Tests

This 10,000-update task scores grid coverage and accuracy for a 16-layer skip-free generator.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 Law 4 anchor (10,000 updates, 5400s timeout); preserves legacy `grid100_mlp16` at 7,000 steps.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `deep-spectral-contraction`, `16-layer-mlp`, `100-modes`

## Common Failure Mode

Singular-direction collapse is one possible cause of missed clusters. The gate observes the generated distribution.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Without pathology-driven spectral equilibration, singular-value contraction across 16 skip-free linear layers prevents full 100-mode acquisition even over 10,000 updates.

- *Recommended research focus:* Close the remaining numerical gate failures on grid100_mlp16_10k with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for grid100_mlp16_10k](assets/grid100_mlp16_10k.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=20000, z=2)"] --> G["Generator: 16L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: native_accuracy (10000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `10000` steps |
| Batch Size | `2048` |
| Particles / Latent Dim | `P=20000` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `hidden=128, layers=16, fourier=2` |
| Dependencies | [`grid100`](grid100.md) (`gate`) |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T4 stretch), `four-laws-adherence-v2` (T1 diagnostic), `r4-occam-ablation-v1` (T1 diagnostic), `t4-strange-architectures-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_samples` | `>=` | `20000` |
| `min_modes` | `>=` | `100` |
| `min_hq_mode_mass` | `>=` | `0.005` |
| `min_precision` | `>=` | `0.75` |
| `max_mass_tv` | `<=` | `0.1` |
| `max_mode_mass` | `<=` | `0.02` |
| `min_cov_eig_ratio` | `>=` | `0.4` |
| `max_cov_eig_ratio` | `<=` | `1.7` |
| `min_radial_median_ratio` | `>=` | `0.65` |
| `max_radial_median_ratio` | `<=` | `1.4` |
| `all_finite` | `==` | `True` |
| `accuracy.mass_tv` | `<=` | `0.06` |
| `accuracy.center_rms_sigma` | `<=` | `0.2` |
| `accuracy.abs_cov_trace_bias` | `<=` | `0.1` |
| `accuracy.radial_ks` | `<=` | `0.04` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | coverage, sustained live accuracy, or independent holdout failed | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **Unified** | `unified-v22` | **PASS** | sustained live accuracy and independent holdout pass | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | — |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **E22** | `e22` | `BLOCKED` | grid100_mlp16_10k: clean/live scoring has no declared policy-control evidence and served-s | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | no compatible result | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 14.53 kJ (J-to-PASS) | abs_cov_trace_bias=0.02209, accuracy_score=0.3495, center_max_sigma=0.1296, center_rms_sigma=0.05917 | [42b5ed8d2ba446459652c9cebf9200d9.json](../technique-receipts/42b5ed8d2ba446459652c9cebf9200d9.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 23.21 kJ (J-to-PASS) | abs_cov_trace_bias=0.02222, accuracy_score=0.3401, center_max_sigma=0.1355, center_rms_sigma=0.05829 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 12.24 kJ (J-to-PASS) | abs_cov_trace_bias=0.02609, accuracy_score=0.3611, center_max_sigma=0.1247, center_rms_sigma=0.05688 | [8b74bca9a34043f980d97b051860c4e1.json](../technique-receipts/8b74bca9a34043f980d97b051860c4e1.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 12.43 kJ (J-to-PASS) | abs_cov_trace_bias=0.02423, accuracy_score=0.3648, center_max_sigma=0.1763, center_rms_sigma=0.05905 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 11.76 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [0de6f86f31b14ff3985925c5cc8df066.json](../technique-receipts/0de6f86f31b14ff3985925c5cc8df066.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 11.04 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [bf2b267c2ce14a378e74cf7819e05c85.json](../technique-receipts/bf2b267c2ce14a378e74cf7819e05c85.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 10.62 kJ (J-to-PASS) | abs_cov_trace_bias=0.02432, accuracy_score=0.3577, center_max_sigma=0.1126, center_rms_sigma=0.05877 | [3be278d2a8654a3bbcb2cec5d50a67c6.json](../technique-receipts/3be278d2a8654a3bbcb2cec5d50a67c6.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 14.53 kJ (J-to-PASS) | abs_cov_trace_bias=0.02209, accuracy_score=0.3495, center_max_sigma=0.1296, center_rms_sigma=0.05917 | [42b5ed8d2ba446459652c9cebf9200d9.json](../technique-receipts/42b5ed8d2ba446459652c9cebf9200d9.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 23.21 kJ (J-to-PASS) | abs_cov_trace_bias=0.02222, accuracy_score=0.3401, center_max_sigma=0.1355, center_rms_sigma=0.05829 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 12.24 kJ (J-to-PASS) | abs_cov_trace_bias=0.02609, accuracy_score=0.3611, center_max_sigma=0.1247, center_rms_sigma=0.05688 | [8b74bca9a34043f980d97b051860c4e1.json](../technique-receipts/8b74bca9a34043f980d97b051860c4e1.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 11.76 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [0de6f86f31b14ff3985925c5cc8df066.json](../technique-receipts/0de6f86f31b14ff3985925c5cc8df066.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 11.04 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [bf2b267c2ce14a378e74cf7819e05c85.json](../technique-receipts/bf2b267c2ce14a378e74cf7819e05c85.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 10.62 kJ (J-to-PASS) | abs_cov_trace_bias=0.02432, accuracy_score=0.3577, center_max_sigma=0.1126, center_rms_sigma=0.05877 | [3be278d2a8654a3bbcb2cec5d50a67c6.json](../technique-receipts/3be278d2a8654a3bbcb2cec5d50a67c6.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 46.72 kJ | abs_cov_trace_bias=0.1008, accuracy_score=0.9011, center_max_sigma=1.169, center_rms_sigma=0.2158 | [60085323232a476695eb039ab5678256.json](../technique-receipts/60085323232a476695eb039ab5678256.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | — | 93.78 kJ | abs_cov_trace_bias=0.1274, accuracy_score=1.218, center_max_sigma=2.443, center_rms_sigma=0.3778 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | — | 122.88 kJ | mass_tv=0.03856, n=100000, precision=0.9812, precision_gap=0.007671 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 81.51 kJ | abs_cov_trace_bias=0.04131, accuracy_score=0.52, center_max_sigma=1.075, center_rms_sigma=0.1312 | [371e1ca0b6754cbfa9d1df6ff7c00056.json](../technique-receipts/371e1ca0b6754cbfa9d1df6ff7c00056.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | — | 110.96 kJ | abs_cov_trace_bias=0.04413, accuracy_score=0.4742, center_max_sigma=0.1314, center_rms_sigma=0.06019 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | — | 6.54 kJ (J-to-PASS) | abs_cov_trace_bias=0.04376, accuracy_score=0.4111, center_max_sigma=0.1602, center_rms_sigma=0.07295 | [ec92bcf7a8584e8983953d67611f533d.json](../technique-receipts/ec92bcf7a8584e8983953d67611f533d.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 33.67 kJ (J-to-PASS) | abs_cov_trace_bias=0.06282, accuracy_score=0.5853, center_max_sigma=0.4199, center_rms_sigma=0.09208 | [db1936ee9a234ce5885069cd13bc22a4.json](../technique-receipts/db1936ee9a234ce5885069cd13bc22a4.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 14.53 kJ (J-to-PASS) | abs_cov_trace_bias=0.02209, accuracy_score=0.3495, center_max_sigma=0.1296, center_rms_sigma=0.05917 | [42b5ed8d2ba446459652c9cebf9200d9.json](../technique-receipts/42b5ed8d2ba446459652c9cebf9200d9.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 12.24 kJ (J-to-PASS) | abs_cov_trace_bias=0.02609, accuracy_score=0.3611, center_max_sigma=0.1247, center_rms_sigma=0.05688 | [8b74bca9a34043f980d97b051860c4e1.json](../technique-receipts/8b74bca9a34043f980d97b051860c4e1.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 11.76 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [0de6f86f31b14ff3985925c5cc8df066.json](../technique-receipts/0de6f86f31b14ff3985925c5cc8df066.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 11.04 kJ (J-to-PASS) | abs_cov_trace_bias=0.01957, accuracy_score=0.3423, center_max_sigma=0.1567, center_rms_sigma=0.06061 | [bf2b267c2ce14a378e74cf7819e05c85.json](../technique-receipts/bf2b267c2ce14a378e74cf7819e05c85.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 10.62 kJ (J-to-PASS) | abs_cov_trace_bias=0.02432, accuracy_score=0.3577, center_max_sigma=0.1126, center_rms_sigma=0.05877 | [3be278d2a8654a3bbcb2cec5d50a67c6.json](../technique-receipts/3be278d2a8654a3bbcb2cec5d50a67c6.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | — | 46.72 kJ | abs_cov_trace_bias=0.1008, accuracy_score=0.9011, center_max_sigma=1.169, center_rms_sigma=0.2158 | [60085323232a476695eb039ab5678256.json](../technique-receipts/60085323232a476695eb039ab5678256.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | — | 98.63 kJ | mass_tv=0.1227, n=100000, precision=0.8631, precision_gap=0.1258 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **FAIL** | — | 57.18 kJ | abs_cov_trace_bias=0.08587, accuracy_score=0.6673, center_max_sigma=0.1359, center_rms_sigma=0.06022 | [2cb8fa00299a4723abd6fc4e6b5d950f.json](../technique-receipts/2cb8fa00299a4723abd6fc4e6b5d950f.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | — | 81.51 kJ | abs_cov_trace_bias=0.04131, accuracy_score=0.52, center_max_sigma=1.075, center_rms_sigma=0.1312 | [371e1ca0b6754cbfa9d1df6ff7c00056.json](../technique-receipts/371e1ca0b6754cbfa9d1df6ff7c00056.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["grid100_mlp16_10k"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "grid100_mlp16_10k")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/grid100_mlp16_10k.json](../../../configs/forge/tasks/grid100_mlp16_10k.json)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/grid100_mlp16_10k.json](../../../configs/forge/tasks/grid100_mlp16_10k.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/grid100_mlp16_10k.json](../../../configs/forge/task-documentation/grid100_mlp16_10k.json)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
