<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 5 tests of convergence, optimizer memory and energy to reach quality (`fl_law5_energy_action_frontier`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* · [Law 5.1](../LAWS_HUB.md#law5_step) *(exercises)* · [Law 5.2](../LAWS_HUB.md#law5_action) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) · [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) · [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `energy-action-frontier` `convergence-rate-gate` `optimizer-state-bandwidth` `cohort-isolated-nvml` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `aligned_laws` / `fl_law5_energy_action_frontier` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Can one recipe learn a 25-mode grid quickly and keep optimizer memory low on 64×64 RGB images? Arm A measures when the grid first meets quality. Arm B measures optimizer state per parameter. A separate result reports energy use on matched hardware.

> [!NOTE]
> **Protocol notes:** This Aligned Laws v3 diagnostic (`aligned-laws-v3`) runs 1,000 grid updates and 100 convolutional image updates. Grid quality must pass by 60% of the budget. Directly counted optimizer state must stay within 8 bytes per generator or critic parameter. The hardware-specific NVML profile grades joules to sustained grid quality and joules per image update separately from the base grade.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
- **[`minimize_finite_horizon_energy_to_quality`](../capabilities/minimize_finite_horizon_energy_to_quality.md) — Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield** (`variational_work`) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Reach and sustain declared target quality gates with minimal integrated cohort-isolated physical hardware energy (J-to-Q) and bounded update/wall-clock horizons without sacrificing mathematical validity or amortized reliability.
- **[`minimize_per_step_compute_and_memory_overhead`](../capabilities/minimize_per_step_compute_and_memory_overhead.md) — Per-Step Compute, Memory-State & Sync Economy** (`variational_work`) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Sustain stationary, high per-step physical throughput and bounded optimizer/training memory footprint across high-resolution, wide-channel, large-batch, attention-bound sequence, and mixed continuous + high-cardinality discrete conditioning workloads without excessive host-device synchronizations, avoidable autodiff dispatch overhead, or per-stratum latency growth.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 5.1: Per-Step Compute, AD Dispatch & Memory-Sync Economy](../LAWS_HUB.md#law5_step)** — `Exercises` [How much time, dispatch work, and memory does a useful update cost?](../capabilities/minimize_per_step_compute_and_memory_overhead.md) ([Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** — `Exercises` [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Exercises` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `energy-action-frontier`, `convergence-rate-gate`, `optimizer-state-bandwidth`, `cohort-isolated-nvml`

## Common Failure Mode

Missing modes, a late first pass or too much counted state can fail the base grade. The counter can miss tensors in nested state. Energy can fail or remain uncalibrated even when both base limits pass.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Recipes that converge slowly on multi-mode grids, carry heavy per-parameter optimizer state (>8 B/param), or incur high per-step wall/energy overhead violate the finite-horizon J-to-PASS or state-bandwidth gates.

- *Recommended research focus:* Reduce convergence steps and per-step energy on WFR-Core and other lagging families while keeping state bandwidth <= 8 B/param.

## Visual Schematic

![Target and protocol schematic for fl_law5_energy_action_frontier](assets/fl_law5_energy_action_frontier.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart TD
    A["Grid, 1000 updates"] --> Q["Quality and speed of learning"]
    B["RGB, 100 updates"] --> M["Optimizer state size"]
    Q --> G["Base grade"]
    M --> G
    A -.-> J["Separate energy grade by GPU"]
    B -.-> J
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_grid25_and_conv64_energy, grid_modes=25, conv_image_size=64, conv_base_channels=32` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `discriminator_stability` (T2 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `25` |
| `hq` | `>=` | `0.9` |
| `mass_tv` | `<=` | `0.12` |
| `first_pass_step_fraction` | `<=` | `0.6` |
| `conv_opt_state_bytes_per_param` | `<=` | `8.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law5_energy_action_frontier gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law5_energy_action_frontier.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law5_energy_action_frontier gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law5_energy_action_frontier.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed hq >= 0.9, first_pass_step_fraction <= 0.6, modes == 25 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law5_energy_action_frontier.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | aligned_laws task fl_law5_energy_action_frontier requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **E22** | `e22` | `BLOCKED` | fl_law5_energy_action_frontier: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.101` | 1.32 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1073, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.101` | 1.20 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1049, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.100` | 1.06 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1062, finite_fraction=1, first_pass_step_fraction=0.125 | [f17ba30dc9724349b776e9be93a77fdc.json](../technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.092` | 1.29 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1032, finite_fraction=1, first_pass_step_fraction=0.125 | [c8fd4c169efe4b43a83164823d3a79b8.json](../technique-receipts/c8fd4c169efe4b43a83164823d3a79b8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.092` | 1.23 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1076, finite_fraction=1, first_pass_step_fraction=0.167 | [7d3dc553a97448ddae7ddd9a2150f4e9.json](../technique-receipts/7d3dc553a97448ddae7ddd9a2150f4e9.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.083` | 1.05 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [f0493db47e3946429679785f1c7c8361.json](../technique-receipts/f0493db47e3946429679785f1c7c8361.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.083` | 1.09 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [5d887ac437954bf9af73caa8b8c69ecf.json](../technique-receipts/5d887ac437954bf9af73caa8b8c69ecf.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.101` | 1.26 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1073, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.101` | 1.32 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1073, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.100` | 1.60 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1054, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.100` | 1.08 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1062, finite_fraction=1, first_pass_step_fraction=0.125 | [a92bc8c894344efb949fba81717a56b7.json](../technique-receipts/a92bc8c894344efb949fba81717a56b7.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.100` | 1.06 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1062, finite_fraction=1, first_pass_step_fraction=0.125 | [f17ba30dc9724349b776e9be93a77fdc.json](../technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.092` | 1.29 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1032, finite_fraction=1, first_pass_step_fraction=0.125 | [c8fd4c169efe4b43a83164823d3a79b8.json](../technique-receipts/c8fd4c169efe4b43a83164823d3a79b8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.092` | 1.23 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1076, finite_fraction=1, first_pass_step_fraction=0.167 | [7d3dc553a97448ddae7ddd9a2150f4e9.json](../technique-receipts/7d3dc553a97448ddae7ddd9a2150f4e9.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.083` | 1.05 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [f0493db47e3946429679785f1c7c8361.json](../technique-receipts/f0493db47e3946429679785f1c7c8361.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.083` | 1.09 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [5d887ac437954bf9af73caa8b8c69ecf.json](../technique-receipts/5d887ac437954bf9af73caa8b8c69ecf.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.000` | 1.51 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=8, final_min_margin=0, finite_fraction=1, first_pass_step_fraction=0.125 | [8d3f6601acf847bf82b678969c65c166.json](../technique-receipts/8d3f6601acf847bf82b678969c65c166.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.000` | 1.79 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=8, final_min_margin=0, finite_fraction=1, first_pass_step_fraction=0.125 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.250` | 1.53 kJ | conv_opt_state_bytes_per_param=5.462, final_min_margin=-0.25, finite_fraction=1, first_pass_step_fraction=0.75 | [f54c6eff992e42149b4e741c3fcf7285.json](../technique-receipts/f54c6eff992e42149b4e741c3fcf7285.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.667` | 7.36 kJ | conv_opt_state_bytes_per_param=0, final_min_margin=-0.6667, finite_fraction=1, first_pass_step_fraction=1 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.667` | 2.53 kJ | conv_opt_state_bytes_per_param=5.462, final_min_margin=-0.4583, finite_fraction=1, first_pass_step_fraction=0.875 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.101` | 1.22 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1049, finite_fraction=1, first_pass_step_fraction=0.125 | [6dc509044c4543048d504d0f7b9c7423.json](../technique-receipts/6dc509044c4543048d504d0f7b9c7423.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.100` | 1.08 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1062, finite_fraction=1, first_pass_step_fraction=0.125 | [a92bc8c894344efb949fba81717a56b7.json](../technique-receipts/a92bc8c894344efb949fba81717a56b7.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.100` | 1.06 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1062, finite_fraction=1, first_pass_step_fraction=0.125 | [f17ba30dc9724349b776e9be93a77fdc.json](../technique-receipts/f17ba30dc9724349b776e9be93a77fdc.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.092` | 1.29 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0, final_min_margin=0.1032, finite_fraction=1, first_pass_step_fraction=0.125 | [c8fd4c169efe4b43a83164823d3a79b8.json](../technique-receipts/c8fd4c169efe4b43a83164823d3a79b8.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.092` | 1.23 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1076, finite_fraction=1, first_pass_step_fraction=0.167 | [7d3dc553a97448ddae7ddd9a2150f4e9.json](../technique-receipts/7d3dc553a97448ddae7ddd9a2150f4e9.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.083` | 1.05 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [f0493db47e3946429679785f1c7c8361.json](../technique-receipts/f0493db47e3946429679785f1c7c8361.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.083` | 1.09 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=0.7326, final_min_margin=0.1084, finite_fraction=1, first_pass_step_fraction=0.125 | [5d887ac437954bf9af73caa8b8c69ecf.json](../technique-receipts/5d887ac437954bf9af73caa8b8c69ecf.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.000` | 1.51 kJ (J-to-PASS) | conv_opt_state_bytes_per_param=8, final_min_margin=0, finite_fraction=1, first_pass_step_fraction=0.125 | [8d3f6601acf847bf82b678969c65c166.json](../technique-receipts/8d3f6601acf847bf82b678969c65c166.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.250` | 1.53 kJ | conv_opt_state_bytes_per_param=5.462, final_min_margin=-0.25, finite_fraction=1, first_pass_step_fraction=0.75 | [f54c6eff992e42149b4e741c3fcf7285.json](../technique-receipts/f54c6eff992e42149b4e741c3fcf7285.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law5_energy_action_frontier"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law5_energy_action_frontier")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law5_energy_action_frontier.json](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law5_energy_action_frontier.json](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law5_energy_action_frontier.json](../../../configs/forge/task-documentation/fl_law5_energy_action_frontier.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
