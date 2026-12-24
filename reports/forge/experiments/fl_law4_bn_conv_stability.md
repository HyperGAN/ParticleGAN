<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability (`fl_law4_bn_conv_stability`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `bn-dcgan-1d-overdrive` `conv2d-batchnorm-stability` `critic-logit-band` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_bn_conv_stability` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

A 4-class 16x16 RGB target tests a width-128 Radford BN-DCGAN. The gates require all four modes, high-quality fraction at least 0.85, mass TV at most 0.14 and critic margin in [-5, 10].

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 600 updates, B=64, P=64; decoupled from narrow MLP trust).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `bn-dcgan-1d-overdrive`, `conv2d-batchnorm-stability`, `critic-logit-band`

## Common Failure Mode

A critic margin outside the band fails even on correct images. The scorer observes one network architecture and measures the margin at its output.

## Visual Schematic

![Target and protocol schematic for fl_law4_bn_conv_stability](assets/fl_law4_bn_conv_stability.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=64, z=16)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_bn_conv_stability (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=64` / `z_dim=16` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=compact_bn_dcgan16, bn_conv_width=128, bn_image_size=16` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `bn_conv_modes` | `==` | `4` |
| `bn_conv_hq` | `>=` | `0.85` |
| `bn_conv_mass_tv` | `<=` | `0.14` |
| `bn_conv_margin_in_band` | `==` | `1.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_bn_conv_stability) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law4_bn_conv_stability.gif) |
| **WFR-Core** | `wfr-core` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 1.05 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [6430dcb20b59439da62c5a89a613ddc8.json](../technique-receipts/6430dcb20b59439da62c5a89a613ddc8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.176` | 1.51 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.0625, bn_conv_modes=4 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.176` | 1.36 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.04688, bn_conv_modes=4 | [381147cc6f834d70b60bfc52cd621a9b.json](../technique-receipts/381147cc6f834d70b60bfc52cd621a9b.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.176` | 1.18 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03906, bn_conv_modes=4 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.176` | 596 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.07031, bn_conv_modes=4 | [e04a820b4be34559bbcb01655e774ca5.json](../technique-receipts/e04a820b4be34559bbcb01655e774ca5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.149` | 615 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [f1e2b50a2b814752a18cfe7017a3af00.json](../technique-receipts/f1e2b50a2b814752a18cfe7017a3af00.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.149` | 552 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [08f1ef449f2e4321aa62b08d46f2efff.json](../technique-receipts/08f1ef449f2e4321aa62b08d46f2efff.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.176` | 1.37 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.04688, bn_conv_modes=4 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.176` | 1.51 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 1.05 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [6430dcb20b59439da62c5a89a613ddc8.json](../technique-receipts/6430dcb20b59439da62c5a89a613ddc8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.176` | 1.51 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.0625, bn_conv_modes=4 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.176` | 1.36 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.04688, bn_conv_modes=4 | [381147cc6f834d70b60bfc52cd621a9b.json](../technique-receipts/381147cc6f834d70b60bfc52cd621a9b.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.176` | 596 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.07031, bn_conv_modes=4 | [e04a820b4be34559bbcb01655e774ca5.json](../technique-receipts/e04a820b4be34559bbcb01655e774ca5.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.158` | 435 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.07422, bn_conv_modes=4 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **PASS** | `+0.153` | 4.63 kJ (J-to-PASS) | bn_conv_hq=0.9961, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.07031, bn_conv_modes=4 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.149` | 615 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [f1e2b50a2b814752a18cfe7017a3af00.json](../technique-receipts/f1e2b50a2b814752a18cfe7017a3af00.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.149` | 552 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [08f1ef449f2e4321aa62b08d46f2efff.json](../technique-receipts/08f1ef449f2e4321aa62b08d46f2efff.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-0.562` | 2.76 kJ | bn_conv_hq=0.9922, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.2188, bn_conv_modes=4 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.176` | 1.05 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [6430dcb20b59439da62c5a89a613ddc8.json](../technique-receipts/6430dcb20b59439da62c5a89a613ddc8.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.176` | 1.36 kJ (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.04688, bn_conv_modes=4 | [381147cc6f834d70b60bfc52cd621a9b.json](../technique-receipts/381147cc6f834d70b60bfc52cd621a9b.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.176` | 596 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.07031, bn_conv_modes=4 | [e04a820b4be34559bbcb01655e774ca5.json](../technique-receipts/e04a820b4be34559bbcb01655e774ca5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.149` | 615 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [f1e2b50a2b814752a18cfe7017a3af00.json](../technique-receipts/f1e2b50a2b814752a18cfe7017a3af00.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.149` | 552 J (J-to-PASS) | bn_conv_hq=1, bn_conv_margin_in_band=1, bn_conv_mass_tv=0.03125, bn_conv_modes=4 | [08f1ef449f2e4321aa62b08d46f2efff.json](../technique-receipts/08f1ef449f2e4321aa62b08d46f2efff.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law4_bn_conv_stability"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v4 --all-tiers | jq '.tasks[] | select(.task == "fl_law4_bn_conv_stability")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_bn_conv_stability.json](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_bn_conv_stability.json](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_bn_conv_stability.json](../../../configs/forge/task-documentation/fl_law4_bn_conv_stability.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
