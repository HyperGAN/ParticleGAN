<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity) (`fl_law42_deep_resbn_and_conv1x1_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `resbn-depth` `conv1x1-isomorphism` `high-dimensional` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law42_deep_resbn_and_conv1x1_v2` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `500` steps |

## What This Experiment Tests

Train an 8-block ResBN network and its 1x1 Conv2d twin on a 64-mode mixture in 128 dimensions. Each arm has a sliced Wasserstein distance (SW1) gate, and the absolute difference between their SW1 values must be at most 0.015.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 diagnostic probe (500 updates, R^128 64-mode mixture, sw1 <= 0.10 & abs diff <= 0.015).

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
- **Edge-case tags:** `resbn-depth`, `conv1x1-isomorphism`, `high-dimensional`

## Common Failure Mode

Degrading the Conv samples while preserving the Linear samples can break the quality gates. Permuting the Conv samples preserves both SW1 values even when the outputs for corresponding latent inputs diverge.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Optimizers that spectrally condition 2D Linear weights but omit or mis-transpose 4D Conv2d(1x1) weights diverge in generated quality between mathematically identical architectures.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law42_deep_resbn_and_conv1x1_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law42_deep_resbn_and_conv1x1_v2](assets/fl_law42_deep_resbn_and_conv1x1_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=512, z=32)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law42_deep_resbn_and_conv1x1_v2 (500 steps, 5 sustained)"]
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
| Architecture | `generator_family=resbn_linear_and_conv1x1_twin, discriminator_family=resbn_linear_and_conv1x1_twin, dim=128, width=128, depth=8` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `four-laws-adherence-v2` (T1 diagnostic) |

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
| **Axiom** | `axiom-v6` | **FAIL** | Missed sw1 <= 0.1, var_ratio_err <= 0.25, conv1x1_sw1 <= 0.1, conv1x1_sw1_abs_diff <= 0.015 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law42_deep_resbn_and_conv1x1_v2 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed sw1 <= 0.1, var_ratio_err <= 0.25, conv1x1_sw1 <= 0.1 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law42_deep_resbn_and_conv1x1_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law42_deep_resbn_and_conv1x1_v2: clean/live scoring has no declared policy-control evid | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law42_deep_resbn_and_conv1x1_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law42_deep_resbn_and_conv1x1_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.194` | 7.89 kJ (J-to-PASS) | conv1x1_sw1=0.03358, conv1x1_sw1_abs_diff=0.001685, conv1x1_sw1_ratio=1.053, diag_d_max_s1=1.224 | [761b60a6cfa74eddb41d7c19f62bdd20.json](../technique-receipts/761b60a6cfa74eddb41d7c19f62bdd20.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.179` | 8.90 kJ (J-to-PASS) | conv1x1_sw1=0.03207, conv1x1_sw1_abs_diff=0.0008304, conv1x1_sw1_ratio=1.027, diag_d_max_s1=1.258 | [24368625cede429eb5abf52ae3976108.json](../technique-receipts/24368625cede429eb5abf52ae3976108.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.135` | 10.07 kJ (J-to-PASS) | conv1x1_sw1=0.03244, conv1x1_sw1_abs_diff=0.0008923, conv1x1_sw1_ratio=1.028, diag_d_max_s1=1.243 | [723da3449f4c44e4bb5282a0131fbab3.json](../technique-receipts/723da3449f4c44e4bb5282a0131fbab3.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.085` | 7.56 kJ (J-to-PASS) | conv1x1_sw1=0.03301, conv1x1_sw1_abs_diff=0.002478, conv1x1_sw1_ratio=0.9302, diag_d_max_s1=1.163 | [0fe6fdf09b81475bb178d1a292fd73dd.json](../technique-receipts/0fe6fdf09b81475bb178d1a292fd73dd.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.085` | 7.71 kJ (J-to-PASS) | conv1x1_sw1=0.03301, conv1x1_sw1_abs_diff=0.002478, conv1x1_sw1_ratio=0.9302, diag_d_max_s1=1.163 | [bfa1eda252d6447d8dfc2bc4b9ad530a.json](../technique-receipts/bfa1eda252d6447d8dfc2bc4b9ad530a.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.044` | 6.46 kJ (J-to-PASS) | conv1x1_sw1=0.03524, conv1x1_sw1_abs_diff=0.000757, conv1x1_sw1_ratio=1.022, diag_d_max_s1=1.193 | [e6f5c331cd33459a901b31a852b6298e.json](../technique-receipts/e6f5c331cd33459a901b31a852b6298e.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.028` | 9.78 kJ (J-to-PASS) | conv1x1_sw1=0.03571, conv1x1_sw1_abs_diff=0.001579, conv1x1_sw1_ratio=1.046, diag_d_max_s1=1.249 | [fd514c3b94dc40b4bcef7b895c423786.json](../technique-receipts/fd514c3b94dc40b4bcef7b895c423786.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | `+0.000` | 2.79 kJ (J-to-PASS) | conv1x1_sw1=0.01962, conv1x1_sw1_abs_diff=0.0005384, conv1x1_sw1_ratio=0.9733, diag_d_max_s1=1.484 | [76a59e63aae842eab8400c46b90d563c.json](../technique-receipts/76a59e63aae842eab8400c46b90d563c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | `+0.000` | 2.68 kJ (J-to-PASS) | conv1x1_sw1=0.01962, conv1x1_sw1_abs_diff=0.0005384, conv1x1_sw1_ratio=0.9733, diag_d_max_s1=1.484 | [bedabdfa25544ee3bf822d475dea4606.json](../technique-receipts/bedabdfa25544ee3bf822d475dea4606.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 8.66 kJ (J-to-PASS) | conv1x1_sw1=0.02246, conv1x1_sw1_abs_diff=0.004984, conv1x1_sw1_ratio=0.8184, diag_d_max_s1=1.265 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **PASS** | `+0.000` | 4.30 kJ (J-to-PASS) | conv1x1_sw1=0.02166, conv1x1_sw1_abs_diff=0.002328, conv1x1_sw1_ratio=1.12, diag_d_max_s1=1.016 | [aa54fe8138b94c3c9bb45510816133fa.json](../technique-receipts/aa54fe8138b94c3c9bb45510816133fa.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **PASS** | `+0.000` | 5.56 kJ (J-to-PASS) | conv1x1_sw1=0.02807, conv1x1_sw1_abs_diff=0.003461, conv1x1_sw1_ratio=1.141, diag_d_max_s1=1.381 | [176b678708db47d69d8ed5224501ddb1.json](../technique-receipts/176b678708db47d69d8ed5224501ddb1.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 6.55 kJ (J-to-PASS) | conv1x1_sw1=0.03899, conv1x1_sw1_abs_diff=0.001302, conv1x1_sw1_ratio=0.9677, diag_d_max_s1=1.716 | [420ecbaeca254323892f7883e94e51cc.json](../technique-receipts/420ecbaeca254323892f7883e94e51cc.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | `-0.452` | 8.73 kJ | conv1x1_sw1=0.1452, conv1x1_sw1_abs_diff=0.02084, conv1x1_sw1_ratio=1.168, diag_d_max_s1=1.565 | [f5c8df94cb9f455b8e59fa5f598caa19.json](../technique-receipts/f5c8df94cb9f455b8e59fa5f598caa19.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `557cc059` | **FAIL** | `-1.763` | 3.57 kJ | conv1x1_sw1=0.155, conv1x1_sw1_abs_diff=0.04145, conv1x1_sw1_ratio=1.365, diag_d_max_s1=9.301 | [8bd04ae8d2b0412787af5156b2fb488b.json](../technique-receipts/8bd04ae8d2b0412787af5156b2fb488b.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | `-2.000` | 3.40 kJ | conv1x1_sw1=0.06785, conv1x1_sw1_abs_diff=0.045, conv1x1_sw1_ratio=0.6012, diag_d_max_s1=5.088 | [beb02769e16547778069e4a745f1e864.json](../technique-receipts/beb02769e16547778069e4a745f1e864.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `ded77922` | **FAIL** | `-3.501` | 6.36 kJ | conv1x1_sw1=0.09558, conv1x1_sw1_abs_diff=0.06752, conv1x1_sw1_ratio=3.407, diag_d_max_s1=2.162 | [f8d71757588643fba1396bac8284e682.json](../technique-receipts/f8d71757588643fba1396bac8284e682.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `f59ef687` | **FAIL** | `-4.556` | 3.74 kJ | conv1x1_sw1=0.2016, conv1x1_sw1_abs_diff=0.08334, conv1x1_sw1_ratio=1.705, diag_d_max_s1=9.347 | [2e3251b8aae14bea86e9b4c3865bed29.json](../technique-receipts/2e3251b8aae14bea86e9b4c3865bed29.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `9489f972` | **FAIL** | `-10.552` | 8.79 kJ | conv1x1_sw1=0.2104, conv1x1_sw1_abs_diff=0.1733, conv1x1_sw1_ratio=0.5483, diag_d_max_s1=1.221 | [2b72ba7670724a3c9e2bd56cebfde132.json](../technique-receipts/2b72ba7670724a3c9e2bd56cebfde132.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-19.848` | 11.03 kJ | conv1x1_sw1=0.2333, conv1x1_sw1_abs_diff=0.00265, conv1x1_sw1_ratio=0.9888, diag_d_max_s1=1.177 | [13055bf809fd4c0ca783b103c8d0952d.json](../technique-receipts/13055bf809fd4c0ca783b103c8d0952d.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-19.869` | 7.12 kJ | conv1x1_sw1=0.2325, conv1x1_sw1_abs_diff=0.007057, conv1x1_sw1_ratio=1.031, diag_d_max_s1=1.174 | [7374b771775a4956820822be791985c5.json](../technique-receipts/7374b771775a4956820822be791985c5.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-199.140` | 7.31 kJ | conv1x1_sw1=3.481, conv1x1_sw1_abs_diff=3.002, conv1x1_sw1_ratio=0.5369, diag_d_max_s1=1.439 | [212961e3ffdc46aba1c769468e17c781.json](../technique-receipts/212961e3ffdc46aba1c769468e17c781.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | `-314.865` | 6.10 kJ | conv1x1_sw1=0.1014, conv1x1_sw1_abs_diff=1.7, conv1x1_sw1_ratio=0.05628, diag_d_max_s1=1.282 | [e5dadf25f63c46a6b8f528a3456fa6a5.json](../technique-receipts/e5dadf25f63c46a6b8f528a3456fa6a5.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | `-504.766` | 3.27 kJ | conv1x1_sw1=7.661, conv1x1_sw1_abs_diff=7.586, conv1x1_sw1_ratio=102.5, diag_d_max_s1=11.25 | [43525c4061f946bd85ce237649a0e4e0.json](../technique-receipts/43525c4061f946bd85ce237649a0e4e0.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law42_deep_resbn_and_conv1x1_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law42_deep_resbn_and_conv1x1_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law42_deep_resbn_and_conv1x1_v2.json](../../../configs/forge/task-documentation/fl_law42_deep_resbn_and_conv1x1_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
