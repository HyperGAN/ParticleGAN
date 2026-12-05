<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture (`nash_unequal_width_hostile_imbalance`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Problem Capabilities** | **Isolates:** *(none)* · **Exercises:** [`maintain_two_player_timescale_balance`](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance), [`control_functional_trust_and_kreiss_transients`](../LAWS_HUB.md#cap-control_functional_trust_and_kreiss_transients), [`resolve_multiscale_and_intrinsic_subspace_metric`](../LAWS_HUB.md#cap-resolve_multiscale_and_intrinsic_subspace_metric), [`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope), [`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `hostile-nash-imbalance` `multi-scale-width` `off-manifold-init` |
| **Primary View (`discriminator_stability`)** | Tier 4 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (66-test active runnable denominator) |
| **Adapter / Domain** | `imbalance_nash` / `nash_unequal_width_hostile_imbalance` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1100` steps |

## What This Experiment Tests

Combines >600x critic overcapacity and hostile off-manifold initialization with 4 unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}), testing whether Nash equilibration preserves per-mode scale fidelity.

[Research readout](../studies/t4-imbalance-nash.md)

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task (1,100 updates).

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_two_player_timescale_balance`](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`control_functional_trust_and_kreiss_transients`](../LAWS_HUB.md#cap-control_functional_trust_and_kreiss_transients) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../LAWS_HUB.md#cap-resolve_multiscale_and_intrinsic_subspace_metric) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`maintain_scale_equivariant_critic_slope`](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with an anchored additive logit gauge across coordinate rescalings, diverse normalization/attention critics, and 2D-vs-4D tensor reshapes.
- **[`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) — Disconnected Multimodal Support Representation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` ([Law 1.1a theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` ([Law 2.1 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` ([Law 3.2 theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` ([Law 4.1a theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` ([Law 4.3 theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `hostile-nash-imbalance`, `multi-scale-width`, `off-manifold-init`

## Common Failure Mode

Even if the generator escapes the initial corner, critic dominance collapses the narrow sigma=0.07 mode or distorts component covariances.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Even if the generator escapes the initial corner, critic dominance collapses the narrow sigma=0.07 mode or distorts component covariances.

- *Recommended research focus:* Close the remaining numerical gate failures on nash_unequal_width_hostile_imbalance with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for nash_unequal_width_hostile_imbalance](assets/nash_unequal_width_hostile_imbalance.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=256, z=4)"] --> G["Generator: 32x2 Compressed (0.08x)"]
    G --> D["Critic: 512x4 Overpowered Tilted D"]
    D --> Gate["Gate: nash_unequal_width_hostile_imbalance (1100 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1100` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T4 stretch), `t4_imbalance_nash_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `min_mass_ratio` | `>=` | `0.6` |
| `hq` | `>=` | `0.82` |
| `mass_tv` | `<=` | `0.18` |
| `sw1_normalized` | `<=` | `0.16` |
| `resolved_core_covariance_error` | `<=` | `0.65` |
| `resolved_core_min_eigen_ratio` | `>=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v17` | **PASS** | recomputed nash_unequal_width_hostile_imbalance gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v17/nash_unequal_width_hostile_imbalance.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | imbalance_nash requires an effective MoGParticlePrior | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | **FAIL** | failed nash_unequal_width_hostile_imbalance thresholds: resolved_core_min_eigen_ratio >= 0 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/nash_unequal_width_hostile_imbalance.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `BLOCKED` | nash_unequal_width_hostile_imbalance: clean/live scoring has no declared policy-control ev | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | **FAIL** | failed nash_unequal_width_hostile_imbalance thresholds: resolved_core_covariance_error <= | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/nash_unequal_width_hostile_imbalance.gif) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks nash_unequal_width_hostile_imbalance
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/nash_unequal_width_hostile_imbalance.json](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json)
- Source code: [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py)
- Source code: [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/nash_unequal_width_hostile_imbalance.json](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/nash_unequal_width_hostile_imbalance.json](../../../configs/forge/task-documentation/nash_unequal_width_hostile_imbalance.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_imbalance_nash.py](../../../benchmarks/toy_audit/api_imbalance_nash.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [experiments/forge/imbalance_nash.py](../../../experiments/forge/imbalance_nash.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
