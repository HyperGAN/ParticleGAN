<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G) (`nash_overpowered_critic_ring16`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `hostile-nash-imbalance` `off-manifold-init` `ring-mixture` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `imbalance_nash` / `nash_overpowered_critic_ring16` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Pairs a tiny 0.08x-compressed off-manifold generator (32x2) against a >600x larger 512x4 Fourier-3 critic initialized with a hostile upside-down linear tilt (~ -30 logit margins) on a 16-mode ring.

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task and Four Laws Adherence Law 2 anchor (1,600 updates).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `hostile-nash-imbalance`, `off-manifold-init`, `ring-mixture`

## Common Failure Mode

Generated samples stuck in the initial corner or missing a ring mode fail. The gates observe sample quality under critic overcapacity and leave the players' effective rates and transient growth unmeasured.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): The overpowered critic immediately saturates margins and crushes generator gradients, leaving the tiny generator trapped far off-manifold in its initial corner.

- *Recommended research focus:* Close the remaining numerical gate failures on nash_overpowered_critic_ring16 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for nash_overpowered_critic_ring16](assets/nash_overpowered_critic_ring16.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=256, z=4)"] --> G["Generator: 32x2 Compressed (0.08x)"]
    G --> D["Critic: 512x4 Overpowered Tilted D"]
    D --> Gate["Gate: nash_overpowered_critic_ring16 (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic), `r4-occam-ablation-v1` (T1 diagnostic), `t4_imbalance_nash_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `16` |
| `hq` | `>=` | `0.8` |
| `mass_tv` | `<=` | `0.18` |
| `sw1_normalized` | `<=` | `0.12` |
| `component_core_covariance_error` | `<=` | `0.98` |
| `component_core_min_eigen_ratio` | `>=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed nash_overpowered_critic_ring16 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/nash_overpowered_critic_ring16.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed nash_overpowered_critic_ring16 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/nash_overpowered_critic_ring16.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed hq >= 0.8, component_core_covariance_error <= 0.98 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/nash_overpowered_critic_ring16.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | imbalance_nash requires an effective MoGParticlePrior | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/nash_overpowered_critic_ring16.gif) |
| **E22** | `e22` | `BLOCKED` | nash_overpowered_critic_ring16: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/nash_overpowered_critic_ring16.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.237` | 1.95 kJ (J-to-PASS) | component_core_covariance_error=0.1579, component_core_min_eigen_ratio=0.7215, component_covariance_error=0.1618, component_min_eigen_ratio=0.7215 | [b23fe8ff065d49b4a48bfe2de4c591c5.json](../technique-receipts/b23fe8ff065d49b4a48bfe2de4c591c5.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.235` | 2.06 kJ (J-to-PASS) | component_core_covariance_error=0.1558, component_core_min_eigen_ratio=0.7377, component_covariance_error=0.1591, component_min_eigen_ratio=0.7377 | [08b940c9d3744c57ac16252bc788ee78.json](../technique-receipts/08b940c9d3744c57ac16252bc788ee78.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.234` | 1.33 kJ (J-to-PASS) | component_core_covariance_error=0.1228, component_core_min_eigen_ratio=0.739, component_covariance_error=0.1256, component_min_eigen_ratio=0.739 | [9b3058662b374d72bacfe30b1fe24834.json](../technique-receipts/9b3058662b374d72bacfe30b1fe24834.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.233` | 1.22 kJ (J-to-PASS) | component_core_covariance_error=0.1, component_core_min_eigen_ratio=0.771, component_covariance_error=0.1044, component_min_eigen_ratio=0.771 | [e53f970974f74c709decac07fac31af6.json](../technique-receipts/e53f970974f74c709decac07fac31af6.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.233` | 2.56 kJ (J-to-PASS) | component_core_covariance_error=0.1713, component_core_min_eigen_ratio=0.6797, component_covariance_error=0.1716, component_min_eigen_ratio=0.6797 | [df95172077014838be672e268a66e66c.json](../technique-receipts/df95172077014838be672e268a66e66c.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.231` | 1.24 kJ (J-to-PASS) | component_core_covariance_error=0.1293, component_core_min_eigen_ratio=0.7412, component_covariance_error=0.1289, component_min_eigen_ratio=0.7412 | [68d54bf9b11842ef8ae2aa2ec5ae4599.json](../technique-receipts/68d54bf9b11842ef8ae2aa2ec5ae4599.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.212` | 2.14 kJ (J-to-PASS) | component_core_covariance_error=0.3046, component_core_min_eigen_ratio=0.4298, component_covariance_error=1.53, component_min_eigen_ratio=0.5164 | [87452441f0fd4c1da3e70f24012abb60.json](../technique-receipts/87452441f0fd4c1da3e70f24012abb60.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 7.85 kJ (J-to-PASS) | component_core_covariance_error=0.3327, component_core_min_eigen_ratio=0.3521, component_covariance_error=0.554, component_min_eigen_ratio=0.3521 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **PASS** | — | 2.24 kJ (J-to-PASS) | component_core_covariance_error=0.4025, component_core_min_eigen_ratio=0.3559, component_covariance_error=0.4267, component_min_eigen_ratio=0.3559 | [dccd3d7b7e494c55a477020b43b6f8f8.json](../technique-receipts/dccd3d7b7e494c55a477020b43b6f8f8.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 3.16 kJ (J-to-PASS) | component_core_covariance_error=0.1689, component_core_min_eigen_ratio=0.6053, component_covariance_error=3.696, component_min_eigen_ratio=0.6994 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 1.99 kJ (J-to-PASS) | component_core_covariance_error=0.2086, component_core_min_eigen_ratio=0.4598, component_covariance_error=0.5151, component_min_eigen_ratio=0.4598 | [cb5f86c0393a45d5a79b35b9b4c5f622.json](../technique-receipts/cb5f86c0393a45d5a79b35b9b4c5f622.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **PASS** | — | 1.95 kJ (J-to-PASS) | component_core_covariance_error=0.3713, component_core_min_eigen_ratio=0.2297, component_covariance_error=0.3946, component_min_eigen_ratio=0.2297 | [bb916eae8edc4e92a159df6c50b6ad72.json](../technique-receipts/bb916eae8edc4e92a159df6c50b6ad72.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 2.17 kJ (J-to-PASS) | component_core_covariance_error=0.2574, component_core_min_eigen_ratio=0.5255, component_covariance_error=0.5879, component_min_eigen_ratio=0.5255 | [ac7102b2ea9f4acd93aee7bc6584ce5a.json](../technique-receipts/ac7102b2ea9f4acd93aee7bc6584ce5a.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 2.19 kJ (J-to-PASS) | component_core_covariance_error=0.1637, component_core_min_eigen_ratio=0.6987, component_covariance_error=0.1694, component_min_eigen_ratio=0.6987 | [5a486453591144a78f1a05686ca36207.json](../technique-receipts/5a486453591144a78f1a05686ca36207.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.170` | 2.64 kJ | component_core_covariance_error=1.014, component_core_min_eigen_ratio=0.5562, component_covariance_error=2.975, component_min_eigen_ratio=0.9199 | [ce5888fe413c443c9671c43f69c1facb.json](../technique-receipts/ce5888fe413c443c9671c43f69c1facb.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `6d4c192c` | **FAIL** | — | 9.14 kJ | component_core_covariance_error=0.9512, component_core_min_eigen_ratio=0.5064, component_covariance_error=1.413, component_min_eigen_ratio=0.5064 | [bb39b4ec66984b3db235b9b8e778fcff.json](../technique-receipts/bb39b4ec66984b3db235b9b8e778fcff.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `e059aad6` | **FAIL** | — | 13.08 kJ | component_core_covariance_error=1.017, component_core_min_eigen_ratio=0.7619, component_covariance_error=1.43, component_min_eigen_ratio=0.7619 | [fbe7d35c6bad45d2bfa3f6740a858341.json](../technique-receipts/fbe7d35c6bad45d2bfa3f6740a858341.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | — | 6.54 kJ | component_core_covariance_error=1.086, component_core_min_eigen_ratio=0.5622, component_covariance_error=3.937, component_min_eigen_ratio=0.5636 | [07b7dbd752fb4cfd9143ea9ec642bc65.json](../technique-receipts/07b7dbd752fb4cfd9143ea9ec642bc65.json) |
| `bispf-optimized-quintic-v1` | `bispf` | — | `4c46db84` | `INCOMPLETE` | — | — | — | [708bd9ea8c614df49b76f55bc020b589.json](../technique-receipts/708bd9ea8c614df49b76f55bc020b589.json) |
| `rhbi-v12` | `rhbi` | — | `9072d6f9` | `INCOMPLETE` | — | — | — | [50a1862e79e34c8db08d7bec95722cf7.json](../technique-receipts/50a1862e79e34c8db08d7bec95722cf7.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../studies/t4-imbalance-nash.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["nash_overpowered_critic_ring16"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/nash_overpowered_critic_ring16.json](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json)
- Source code: [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py)
- Source code: [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/nash_overpowered_critic_ring16.json](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/nash_overpowered_critic_ring16.json](../../../configs/forge/task-documentation/nash_overpowered_critic_ring16.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
