<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32) (`fl_law4_cond_resbn_conv1x1_v3`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `resbn-8-blocks` `linear-conv1x1-isomorphism` `fp32-precision-parity` `high-d-32` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_cond_resbn_conv1x1_v3` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `500` steps |

## What This Experiment Tests

Train matched width-32, 8-block Linear and Conv2d 1x1 ResBN twins in FP32. Compare each generated distribution to the target and gate the absolute difference in their sliced Wasserstein distances at 0.015.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 500 updates, B=256, P=512, supersedes `fl_law42_deep_resbn_and_conv1x1_v2`).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `resbn-8-blocks`, `linear-conv1x1-isomorphism`, `fp32-precision-parity`, `high-d-32`

## Common Failure Mode

Degrading just the Conv output distribution can break the distance bounds. Changing the correspondence between latent inputs and Conv outputs can preserve the distribution and pass both gates.

## Visual Schematic

![Target and protocol schematic for fl_law4_cond_resbn_conv1x1_v3](assets/fl_law4_cond_resbn_conv1x1_v3.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=512, z=32)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_cond_resbn_conv1x1_v3 (500 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `500` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=512` / `z_dim=32` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=resbn_linear_and_conv1x1_twin, discriminator_family=resbn_linear_and_conv1x1_twin, dim=32, width=32, depth=8` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `sw1` | `<=` | `0.1` |
| `var_ratio_err` | `<=` | `0.25` |
| `conv1x1_sw1` | `<=` | `0.1` |
| `conv1x1_sw1_abs_diff` | `<=` | `0.015` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **Axiom** | `axiom-v6` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_resbn_conv1x1_v3) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law4_cond_resbn_conv1x1_v3.gif) |
| **WFR-Core** | `wfr-core` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.730` | 3.15 kJ (J-to-PASS) | conv1x1_sw1=0.02615, conv1x1_sw1_abs_diff=0.0002157, final_min_margin=0.7363, finite_fraction=1 | [c6862d22023c4883afac56d5293b4cfe.json](../technique-receipts/c6862d22023c4883afac56d5293b4cfe.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.728` | 4.43 kJ (J-to-PASS) | conv1x1_sw1=0.0265, conv1x1_sw1_abs_diff=5.947e-05, final_min_margin=0.735, finite_fraction=1 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.727` | 2.96 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [bdea041939604ed0aa7c433adf02c080.json](../technique-receipts/bdea041939604ed0aa7c433adf02c080.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.727` | 2.80 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [9136c105ba7f47f892291c6b947279f0.json](../technique-receipts/9136c105ba7f47f892291c6b947279f0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.721` | 2.83 kJ (J-to-PASS) | conv1x1_sw1=0.02579, conv1x1_sw1_abs_diff=0.00143, final_min_margin=0.7278, finite_fraction=1 | [f8e5d2eb57294d17a22214b69a982134.json](../technique-receipts/f8e5d2eb57294d17a22214b69a982134.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.718` | 3.02 kJ (J-to-PASS) | conv1x1_sw1=0.02788, conv1x1_sw1_abs_diff=0.002381, final_min_margin=0.7212, finite_fraction=1 | [d3ba8dae1b494f95a30aae3c5cbd148d.json](../technique-receipts/d3ba8dae1b494f95a30aae3c5cbd148d.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.718` | 3.03 kJ (J-to-PASS) | conv1x1_sw1=0.02587, conv1x1_sw1_abs_diff=0.001977, final_min_margin=0.7216, finite_fraction=1 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.730` | 3.15 kJ (J-to-PASS) | conv1x1_sw1=0.02615, conv1x1_sw1_abs_diff=0.0002157, final_min_margin=0.7363, finite_fraction=1 | [c6862d22023c4883afac56d5293b4cfe.json](../technique-receipts/c6862d22023c4883afac56d5293b4cfe.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.728` | 4.43 kJ (J-to-PASS) | conv1x1_sw1=0.0265, conv1x1_sw1_abs_diff=5.947e-05, final_min_margin=0.735, finite_fraction=1 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.727` | 2.96 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [bdea041939604ed0aa7c433adf02c080.json](../technique-receipts/bdea041939604ed0aa7c433adf02c080.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.727` | 2.80 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [9136c105ba7f47f892291c6b947279f0.json](../technique-receipts/9136c105ba7f47f892291c6b947279f0.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.722` | 4.43 kJ (J-to-PASS) | conv1x1_sw1=0.02651, conv1x1_sw1_abs_diff=0.00058, final_min_margin=0.7291, finite_fraction=1 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.721` | 2.83 kJ (J-to-PASS) | conv1x1_sw1=0.02579, conv1x1_sw1_abs_diff=0.00143, final_min_margin=0.7278, finite_fraction=1 | [f8e5d2eb57294d17a22214b69a982134.json](../technique-receipts/f8e5d2eb57294d17a22214b69a982134.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.718` | 3.02 kJ (J-to-PASS) | conv1x1_sw1=0.02788, conv1x1_sw1_abs_diff=0.002381, final_min_margin=0.7212, finite_fraction=1 | [d3ba8dae1b494f95a30aae3c5cbd148d.json](../technique-receipts/d3ba8dae1b494f95a30aae3c5cbd148d.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.677` | 3.58 kJ (J-to-PASS) | conv1x1_sw1=0.03233, conv1x1_sw1_abs_diff=1.304e-07, final_min_margin=0.6767, finite_fraction=1 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.620` | 3.51 kJ (J-to-PASS) | conv1x1_sw1=0.0334, conv1x1_sw1_abs_diff=0.001328, final_min_margin=0.666, finite_fraction=1 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.383` | 2.28 kJ (J-to-PASS) | conv1x1_sw1=0.04776, conv1x1_sw1_abs_diff=0.001206, final_min_margin=0.4549, finite_fraction=1 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **PASS** | `+0.173` | 3.68 kJ (J-to-PASS) | conv1x1_sw1=0.08265, conv1x1_sw1_abs_diff=0.007445, final_min_margin=0.1735, finite_fraction=1 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.730` | 3.15 kJ (J-to-PASS) | conv1x1_sw1=0.02615, conv1x1_sw1_abs_diff=0.0002157, final_min_margin=0.7363, finite_fraction=1 | [c6862d22023c4883afac56d5293b4cfe.json](../technique-receipts/c6862d22023c4883afac56d5293b4cfe.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.727` | 2.96 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [bdea041939604ed0aa7c433adf02c080.json](../technique-receipts/bdea041939604ed0aa7c433adf02c080.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.727` | 2.80 kJ (J-to-PASS) | conv1x1_sw1=0.02539, conv1x1_sw1_abs_diff=0.001009, final_min_margin=0.736, finite_fraction=1 | [9136c105ba7f47f892291c6b947279f0.json](../technique-receipts/9136c105ba7f47f892291c6b947279f0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.721` | 2.83 kJ (J-to-PASS) | conv1x1_sw1=0.02579, conv1x1_sw1_abs_diff=0.00143, final_min_margin=0.7278, finite_fraction=1 | [f8e5d2eb57294d17a22214b69a982134.json](../technique-receipts/f8e5d2eb57294d17a22214b69a982134.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.718` | 3.02 kJ (J-to-PASS) | conv1x1_sw1=0.02788, conv1x1_sw1_abs_diff=0.002381, final_min_margin=0.7212, finite_fraction=1 | [d3ba8dae1b494f95a30aae3c5cbd148d.json](../technique-receipts/d3ba8dae1b494f95a30aae3c5cbd148d.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law4_cond_resbn_conv1x1_v3"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law4_cond_resbn_conv1x1_v3")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_cond_resbn_conv1x1_v3.json](../../../configs/forge/task-documentation/fl_law4_cond_resbn_conv1x1_v3.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
