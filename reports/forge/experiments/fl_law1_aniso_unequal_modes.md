<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) (`fl_law1_aniso_unequal_modes`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(isolates)* |
| **Direct tests** | [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `anisotropic-10to1` `small-batch-starvation` `unequal-mass` `disconnected-support` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law1_aniso_unequal_modes` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1500` steps |

## What This Experiment Tests

Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipses (sigma_major=0.25, sigma_minor=0.025) with 4:1 weight skew on a ring under severe minibatch starvation (B=16 << P=256).

> [!NOTE]
> **Protocol notes:** Four Laws Adherence diagnostic probe (`four-laws-adherence-v1`, 1,500 updates, B=16, P=256).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`recover_anisotropic_local_covariance`](../capabilities/recover_anisotropic_local_covariance.md) — Anisotropic Local Covariance Recovery** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover rotated, high-aspect-ratio (condition number >> 1) per-mode local covariance geometry and conserve local mass and variance under arbitrary orthogonal O(d) rotations rather than collapsing local spread onto an isotropic trace or axis-aligned diagonal.
  Declared gate metrics include `min_cov_eig_ratio`, `max_cov_eig_ratio`.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
  Declared gate metrics include `mode_recall`, `precision`, `mass_tv`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Isolates` [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md) [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `anisotropic-10to1`, `small-batch-starvation`, `unequal-mass`, `disconnected-support`

## Common Failure Mode

Scalar-trace isotropic covariance coalescence collapses 10:1 ellipses (incurring >62% Frobenius error and disconnecting above kappa* = 8.665), while B_f < K eviction starves low-weight modes.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Scalar-trace isotropic covariance coalescence collapses 10:1 ellipses (incurring >62% Frobenius error and disconnecting above kappa* = 8.665), while B_f < K eviction starves low-weight modes.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law1_aniso_unequal_modes with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law1_aniso_unequal_modes](assets/fl_law1_aniso_unequal_modes.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=4)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law1_aniso_unequal_modes (1500 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1500` steps |
| Batch Size | `16` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=2, in_dim=2, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T4 stretch), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `mode_recall` | `>=` | `1.0` |
| `precision` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `min_cov_eig_ratio` | `>=` | `0.35` |
| `max_cov_eig_ratio` | `<=` | `2.2` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed mode_recall >= 1.0, precision >= 0.85, min_cov_eig_ratio >= 0.35, max_cov_eig_ratio <= 2.2 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law1_aniso_unequal_modes.gif) |
| **Unified** | `unified-v22` | **FAIL** | Missed mode_recall >= 1.0, precision >= 0.85, min_cov_eig_ratio >= 0.35, max_cov_eig_ratio <= 2.2 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law1_aniso_unequal_modes.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed mode_recall >= 1.0, precision >= 0.85, min_cov_eig_ratio >= 0.35, max_cov_eig_ratio <= 2.2 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law1_aniso_unequal_modes.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law1_aniso_unequal_modes requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **E22** | `e22` | `BLOCKED` | fl_law1_aniso_unequal_modes: clean/live scoring has no declared policy-control evidence an | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.161` | 3.05 kJ (J-to-PASS) | final_min_margin=0.1607, finite_fraction=1, mass_tv=0.01978, max_cov_eig_ratio=1.113 | [0226302326a64b8197172a9799ccae2a.json](../technique-receipts/0226302326a64b8197172a9799ccae2a.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.158` | 3.07 kJ (J-to-PASS) | final_min_margin=0.1578, finite_fraction=1, mass_tv=0.021, max_cov_eig_ratio=1.284 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.157` | 2.65 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, mass_tv=0.02197, max_cov_eig_ratio=1.091 | [cec4faa382e44947bbad8b5d05728c35.json](../technique-receipts/cec4faa382e44947bbad8b5d05728c35.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.156` | 4.01 kJ (J-to-PASS) | final_min_margin=0.1555, finite_fraction=1, mass_tv=0.02173, max_cov_eig_ratio=1.117 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.570` | 4.12 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [66f354c3628642f3bde0739703345b76.json](../technique-receipts/66f354c3628642f3bde0739703345b76.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.570` | 3.98 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [8edf145fdf1b46b3b0c7013faaa38d42.json](../technique-receipts/8edf145fdf1b46b3b0c7013faaa38d42.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-1.084` | 3.92 kJ | final_min_margin=-0.2185, finite_fraction=1, mass_tv=0.02075, max_cov_eig_ratio=2.681 | [6f0d8184dbaa43d59514f7c542a37fc2.json](../technique-receipts/6f0d8184dbaa43d59514f7c542a37fc2.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.161` | 3.05 kJ (J-to-PASS) | final_min_margin=0.1607, finite_fraction=1, mass_tv=0.01978, max_cov_eig_ratio=1.113 | [0226302326a64b8197172a9799ccae2a.json](../technique-receipts/0226302326a64b8197172a9799ccae2a.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.157` | 2.93 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, mass_tv=0.02197, max_cov_eig_ratio=1.091 | [bd10d856691049719f3b391f033eb30c.json](../technique-receipts/bd10d856691049719f3b391f033eb30c.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.157` | 2.65 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, mass_tv=0.02197, max_cov_eig_ratio=1.091 | [cec4faa382e44947bbad8b5d05728c35.json](../technique-receipts/cec4faa382e44947bbad8b5d05728c35.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.156` | 3.59 kJ (J-to-PASS) | final_min_margin=0.1555, finite_fraction=1, mass_tv=0.02173, max_cov_eig_ratio=1.117 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.156` | 4.01 kJ (J-to-PASS) | final_min_margin=0.1555, finite_fraction=1, mass_tv=0.02173, max_cov_eig_ratio=1.117 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.105` | 4.56 kJ (J-to-PASS) | final_min_margin=0.1047, finite_fraction=1, mass_tv=0.02344, max_cov_eig_ratio=1.625 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.570` | 4.12 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [66f354c3628642f3bde0739703345b76.json](../technique-receipts/66f354c3628642f3bde0739703345b76.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.570` | 3.98 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [8edf145fdf1b46b3b0c7013faaa38d42.json](../technique-receipts/8edf145fdf1b46b3b0c7013faaa38d42.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.903` | 6.40 kJ | final_min_margin=-0.8831, finite_fraction=1, mass_tv=0.07007, max_cov_eig_ratio=4.143 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-1.025` | 5.26 kJ | final_min_margin=-0.586, finite_fraction=1, mass_tv=0.0376, max_cov_eig_ratio=2.514 | [0da782469dd2458f8aa1911397095e6f.json](../technique-receipts/0da782469dd2458f8aa1911397095e6f.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-1.084` | 3.92 kJ | final_min_margin=-0.2185, finite_fraction=1, mass_tv=0.02075, max_cov_eig_ratio=2.681 | [6f0d8184dbaa43d59514f7c542a37fc2.json](../technique-receipts/6f0d8184dbaa43d59514f7c542a37fc2.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-44.000` | 7.54 kJ | final_min_margin=-0.5864, finite_fraction=1, mass_tv=0.03467, max_cov_eig_ratio=2.434 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-44.000` | 2.07 kJ | final_min_margin=-1.051, finite_fraction=1, mass_tv=0.02393, max_cov_eig_ratio=4.512 | [e257cab9b8f345d8a6601e37d288fe72.json](../technique-receipts/e257cab9b8f345d8a6601e37d288fe72.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-44.000` | 3.13 kJ | final_min_margin=-44, finite_fraction=1, mass_tv=0.02466, max_cov_eig_ratio=99 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.161` | 3.05 kJ (J-to-PASS) | final_min_margin=0.1607, finite_fraction=1, mass_tv=0.01978, max_cov_eig_ratio=1.113 | [0226302326a64b8197172a9799ccae2a.json](../technique-receipts/0226302326a64b8197172a9799ccae2a.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.158` | 3.04 kJ (J-to-PASS) | final_min_margin=0.1578, finite_fraction=1, mass_tv=0.021, max_cov_eig_ratio=1.284 | [d6e5e31244344bedb4237187a9214000.json](../technique-receipts/d6e5e31244344bedb4237187a9214000.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.157` | 2.93 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, mass_tv=0.02197, max_cov_eig_ratio=1.091 | [bd10d856691049719f3b391f033eb30c.json](../technique-receipts/bd10d856691049719f3b391f033eb30c.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.157` | 2.65 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, mass_tv=0.02197, max_cov_eig_ratio=1.091 | [cec4faa382e44947bbad8b5d05728c35.json](../technique-receipts/cec4faa382e44947bbad8b5d05728c35.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 2.90 kJ (J-to-PASS) | finite_fraction=1, mass_tv=0.02271, max_cov_eig_ratio=1.138, mean_aspect_ratio=9.71 | [08e44cc12ffe4da885ae657d3cc515f0.json](../technique-receipts/08e44cc12ffe4da885ae657d3cc515f0.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | `-0.321` | 8.84 kJ | finite_fraction=1, mass_tv=0.03418, max_cov_eig_ratio=2.907, mean_aspect_ratio=5.604 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.570` | 4.12 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [66f354c3628642f3bde0739703345b76.json](../technique-receipts/66f354c3628642f3bde0739703345b76.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.570` | 3.98 kJ | final_min_margin=-0.125, finite_fraction=1, mass_tv=0.01855, max_cov_eig_ratio=2.393 | [8edf145fdf1b46b3b0c7013faaa38d42.json](../technique-receipts/8edf145fdf1b46b3b0c7013faaa38d42.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **FAIL** | `-0.750` | 11.91 kJ | finite_fraction=1, mass_tv=0.02393, max_cov_eig_ratio=3.851, mean_aspect_ratio=3.847 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `949efef9` | **FAIL** | `-0.754` | 2.56 kJ | finite_fraction=1, mass_tv=0.08521, max_cov_eig_ratio=3.859, mean_aspect_ratio=5.002 | [12997ec0201a41d7a12cd94e464276b4.json](../technique-receipts/12997ec0201a41d7a12cd94e464276b4.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `3b2457e9` | **FAIL** | `-0.800` | 2.56 kJ | finite_fraction=1, mass_tv=0.04053, max_cov_eig_ratio=3.96, mean_aspect_ratio=4.788 | [9206ab3667a440aabf79f74eaf7f3e8f.json](../technique-receipts/9206ab3667a440aabf79f74eaf7f3e8f.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `a28991f1` | **FAIL** | `-0.875` | 3.29 kJ | finite_fraction=1, mass_tv=0.07153, max_cov_eig_ratio=3.553, mean_aspect_ratio=5.198 | [43ed2dd4dd874effb0d35c90b95a4df0.json](../technique-receipts/43ed2dd4dd874effb0d35c90b95a4df0.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `52e69ccf` | **FAIL** | `-0.875` | 4.15 kJ | finite_fraction=1, mass_tv=0.03955, max_cov_eig_ratio=4.045, mean_aspect_ratio=4.746 | [99eed47fd53c47db8f6630763657e5a3.json](../technique-receipts/99eed47fd53c47db8f6630763657e5a3.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `0a20398b` | **FAIL** | `-0.875` | 3.38 kJ | finite_fraction=1, mass_tv=0.01416, max_cov_eig_ratio=4.036, mean_aspect_ratio=3.92 | [c51f7185ccca483580addc10a2a90702.json](../technique-receipts/c51f7185ccca483580addc10a2a90702.json) |
| `unified-v13` | `unified` | NVIDIA L4 | `5b567b33` | **FAIL** | `-0.875` | 3.18 kJ | finite_fraction=1, mass_tv=0.01416, max_cov_eig_ratio=4.036, mean_aspect_ratio=3.92 | [4783bc7426fd430298314cc87599dd19.json](../technique-receipts/4783bc7426fd430298314cc87599dd19.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `050b13a9` | **FAIL** | `-0.911` | 3.61 kJ | finite_fraction=1, mass_tv=0.01587, max_cov_eig_ratio=4.205, mean_aspect_ratio=4.13 | [f19cd9b6ee054250987b8568de8dcf7d.json](../technique-receipts/f19cd9b6ee054250987b8568de8dcf7d.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `41ad9bbc` | **FAIL** | `-0.942` | 1.38 kJ | finite_fraction=1, mass_tv=0.1343, max_cov_eig_ratio=4.272, mean_aspect_ratio=5.738 | [453fcbfece404f21a368c54fc333d505.json](../technique-receipts/453fcbfece404f21a368c54fc333d505.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-1.025` | 5.26 kJ | final_min_margin=-0.586, finite_fraction=1, mass_tv=0.0376, max_cov_eig_ratio=2.514 | [0da782469dd2458f8aa1911397095e6f.json](../technique-receipts/0da782469dd2458f8aa1911397095e6f.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf15177b` | **FAIL** | `-1.081` | 3.41 kJ | finite_fraction=1, mass_tv=0.02222, max_cov_eig_ratio=4.579, mean_aspect_ratio=3.995 | [94dc61f0d20f413db2453d77424b2b36.json](../technique-receipts/94dc61f0d20f413db2453d77424b2b36.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-1.084` | 3.92 kJ | final_min_margin=-0.2185, finite_fraction=1, mass_tv=0.02075, max_cov_eig_ratio=2.681 | [6f0d8184dbaa43d59514f7c542a37fc2.json](../technique-receipts/6f0d8184dbaa43d59514f7c542a37fc2.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `1e028ce6` | **FAIL** | `-1.625` | 3.09 kJ | finite_fraction=1, mass_tv=0.08667, max_cov_eig_ratio=5.775, mean_aspect_ratio=4.047 | [9921c3b4b8154285b5d6264429681b3b.json](../technique-receipts/9921c3b4b8154285b5d6264429681b3b.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **FAIL** | `-44.000` | 3.48 kJ | finite_fraction=1, mass_tv=0.01636, max_cov_eig_ratio=99, mean_aspect_ratio=2.887 | [2d94e5f59c554ef1a2832fc9549434a2.json](../technique-receipts/2d94e5f59c554ef1a2832fc9549434a2.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `abe68798` | **FAIL** | `-44.000` | 3.91 kJ | finite_fraction=1, mass_tv=0.1079, max_cov_eig_ratio=99, mean_aspect_ratio=4.602 | [41be53f5344d41ea8d8965f8ab3d73f7.json](../technique-receipts/41be53f5344d41ea8d8965f8ab3d73f7.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `b76e48cb` | **FAIL** | `-44.000` | 1.45 kJ | finite_fraction=1, mass_tv=0.1558, max_cov_eig_ratio=99, mean_aspect_ratio=5.837 | [1fb3e2f1981b45c9b87f0d66622a5c39.json](../technique-receipts/1fb3e2f1981b45c9b87f0d66622a5c39.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `335db402` | **FAIL** | `-44.000` | 1.14 kJ | finite_fraction=1, mass_tv=0.1492, max_cov_eig_ratio=99, mean_aspect_ratio=4.844 | [9f38c2a17d2345c49dc3e602931c745a.json](../technique-receipts/9f38c2a17d2345c49dc3e602931c745a.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `6de41695` | **FAIL** | `-44.000` | 1.11 kJ | finite_fraction=1, mass_tv=0.1047, max_cov_eig_ratio=99, mean_aspect_ratio=4.496 | [c3f989c9c80d471f8b25c405df7786a3.json](../technique-receipts/c3f989c9c80d471f8b25c405df7786a3.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-44.000` | 2.07 kJ | final_min_margin=-1.051, finite_fraction=1, mass_tv=0.02393, max_cov_eig_ratio=4.512 | [e257cab9b8f345d8a6601e37d288fe72.json](../technique-receipts/e257cab9b8f345d8a6601e37d288fe72.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-44.000` | 3.17 kJ | final_min_margin=-44, finite_fraction=1, mass_tv=0.02466, max_cov_eig_ratio=99 | [d143a5602b874743a6240c9da0fe2e9c.json](../technique-receipts/d143a5602b874743a6240c9da0fe2e9c.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law1_aniso_unequal_modes"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law1_aniso_unequal_modes")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law1_aniso_unequal_modes.json](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law1_aniso_unequal_modes.json](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law1_aniso_unequal_modes.json](../../../configs/forge/task-documentation/fl_law1_aniso_unequal_modes.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
