<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation (`fl_law2_dissip_codim1_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(isolates)* · [Law 2.2](../LAWS_HUB.md#law2_dissip) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Direct tests** | [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) |
| **Context only** | [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) · [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `codimension-1-manifold` `mean-canceling-orbit` `dead-critic-loophole` `logit-gauge-drift` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law2_dissip_codim1_v2` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Repaired Law 2.2 falsification probe on a zero-thickness 2D circle (R=1.5) with smooth SiLU G+D: replaces mean-canceling radial diagnostics with tail normal RMS, 4-quadrant harmonic peak-to-peak excursion, whitened critic slope p99/median bounds, and critic logit gauge centering.

> [!NOTE]
> **Protocol notes:** Aligned Laws v3 diagnostic probe (`aligned-laws-v3`, 1,200 updates, B=128, P=128, supersedes legacy `fl_law2_pure_adversarial_codim1`).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`bound_critic_slope_and_logit_gauge`](../capabilities/bound_critic_slope_and_logit_gauge.md) — Bounded Critic Slope and Logit Gauge at a Fixed Scale** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Maintain an informative median input gradient, bounded upper-tail gradient and bounded average logit offset on the sampled critic inputs at the declared data scale.
  Declared gate metrics include `critic_whitened_slope_med`, `critic_whitened_slope_p99`, `critic_logit_gauge_abs`.

### Exercises (Contextual)

- **[`sustain_manifold_normal_dissipation`](../capabilities/sustain_manifold_normal_dissipation.md) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.
- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Isolates` [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) · `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Exercises` [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `codimension-1-manifold`, `mean-canceling-orbit`, `dead-critic-loophole`, `logit-gauge-drift`

## Common Failure Mode

Recipes with missing normal dissipation orbit around the circle (failing normal_rms_tail or normal_harmonic_ptp), while dead/vanishing critics previously passed legacy codim-1 probes by letting direct OT fit the circle with critic_whitened_slope_med near zero.

## Visual Schematic

![Target and protocol schematic for fl_law2_dissip_codim1_v2](assets/fl_law2_dissip_codim1_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: fl_law2_dissip_codim1_v2 (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=smooth_silu_mlp, hidden=64, layers=2, out_dim=2, in_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `normal_rms_tail` | `<=` | `0.06` |
| `normal_harmonic_ptp` | `<=` | `0.1` |
| `critic_whitened_slope_p99` | `<=` | `4.0` |
| `critic_whitened_slope_med` | `>=` | `0.001` |
| `critic_logit_gauge_abs` | `<=` | `1.0` |
| `manifold_mae` | `<=` | `0.06` |
| `manifold_coverage` | `>=` | `0.9375` |
| `angular_tv` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **Axiom** | `axiom-v6` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_dissip_codim1_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law2_dissip_codim1_v2.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.067` | 708 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.004905, critic_normal_grad_med=0.008298, critic_normal_grad_p99=0.03656 | [3a1e11e238764dfa860b14cd25df93a3.json](../technique-receipts/3a1e11e238764dfa860b14cd25df93a3.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.067` | 937 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.00524, critic_normal_grad_med=0.01106, critic_normal_grad_p99=0.05157 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.067` | 1.33 kJ (J-to-PASS) | angular_tv=0.03809, critic_logit_gauge_abs=0.003865, critic_normal_grad_med=0.05805, critic_normal_grad_p99=0.06801 | [1ef52464686d44f28893f93d119537a5.json](../technique-receipts/1ef52464686d44f28893f93d119537a5.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.067` | 840 J (J-to-PASS) | angular_tv=0.04248, critic_logit_gauge_abs=0.004804, critic_normal_grad_med=0.01191, critic_normal_grad_p99=0.03008 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.067` | 674 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [a1d0abed911f4580898f8b6478f2bff6.json](../technique-receipts/a1d0abed911f4580898f8b6478f2bff6.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.067` | 609 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [e86cdf48348f4f43afc09faca9e29d2e.json](../technique-receipts/e86cdf48348f4f43afc09faca9e29d2e.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.067` | 632 J (J-to-PASS) | angular_tv=0.02783, critic_logit_gauge_abs=0.0102, critic_normal_grad_med=0.01483, critic_normal_grad_p99=0.02749 | [088fc122874b4605a9322546903cd8a5.json](../technique-receipts/088fc122874b4605a9322546903cd8a5.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.067` | 2.00 kJ (J-to-PASS) | angular_tv=0.09375, critic_logit_gauge_abs=0.002657, critic_normal_grad_med=0.1212, critic_normal_grad_p99=0.1832 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.067` | 985 J (J-to-PASS) | angular_tv=0.03809, critic_logit_gauge_abs=0.005523, critic_normal_grad_med=0.01708, critic_normal_grad_p99=0.04093 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.067` | 884 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.00524, critic_normal_grad_med=0.01106, critic_normal_grad_p99=0.05157 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.067` | 708 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.004905, critic_normal_grad_med=0.008298, critic_normal_grad_p99=0.03656 | [3a1e11e238764dfa860b14cd25df93a3.json](../technique-receipts/3a1e11e238764dfa860b14cd25df93a3.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.067` | 937 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.00524, critic_normal_grad_med=0.01106, critic_normal_grad_p99=0.05157 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.067` | 1.33 kJ (J-to-PASS) | angular_tv=0.03809, critic_logit_gauge_abs=0.003865, critic_normal_grad_med=0.05805, critic_normal_grad_p99=0.06801 | [1ef52464686d44f28893f93d119537a5.json](../technique-receipts/1ef52464686d44f28893f93d119537a5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.067` | 674 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [a1d0abed911f4580898f8b6478f2bff6.json](../technique-receipts/a1d0abed911f4580898f8b6478f2bff6.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.067` | 609 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [e86cdf48348f4f43afc09faca9e29d2e.json](../technique-receipts/e86cdf48348f4f43afc09faca9e29d2e.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.067` | 632 J (J-to-PASS) | angular_tv=0.02783, critic_logit_gauge_abs=0.0102, critic_normal_grad_med=0.01483, critic_normal_grad_p99=0.02749 | [088fc122874b4605a9322546903cd8a5.json](../technique-receipts/088fc122874b4605a9322546903cd8a5.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.221` | 2.32 kJ | angular_tv=0.09131, critic_logit_gauge_abs=0.002773, critic_normal_grad_med=0.08958, critic_normal_grad_p99=0.2592 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.621` | 1.93 kJ | angular_tv=0.06006, critic_logit_gauge_abs=0.006309, critic_normal_grad_med=0.004919, critic_normal_grad_p99=0.03169 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.067` | 708 J (J-to-PASS) | angular_tv=0.03564, critic_logit_gauge_abs=0.004905, critic_normal_grad_med=0.008298, critic_normal_grad_p99=0.03656 | [3a1e11e238764dfa860b14cd25df93a3.json](../technique-receipts/3a1e11e238764dfa860b14cd25df93a3.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.067` | 1.33 kJ (J-to-PASS) | angular_tv=0.03809, critic_logit_gauge_abs=0.003865, critic_normal_grad_med=0.05805, critic_normal_grad_p99=0.06801 | [1ef52464686d44f28893f93d119537a5.json](../technique-receipts/1ef52464686d44f28893f93d119537a5.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.067` | 674 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [a1d0abed911f4580898f8b6478f2bff6.json](../technique-receipts/a1d0abed911f4580898f8b6478f2bff6.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.067` | 609 J (J-to-PASS) | angular_tv=0.04395, critic_logit_gauge_abs=0.01031, critic_normal_grad_med=0.01011, critic_normal_grad_p99=0.02927 | [e86cdf48348f4f43afc09faca9e29d2e.json](../technique-receipts/e86cdf48348f4f43afc09faca9e29d2e.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.067` | 632 J (J-to-PASS) | angular_tv=0.02783, critic_logit_gauge_abs=0.0102, critic_normal_grad_med=0.01483, critic_normal_grad_p99=0.02749 | [088fc122874b4605a9322546903cd8a5.json](../technique-receipts/088fc122874b4605a9322546903cd8a5.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law2_dissip_codim1_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law2_dissip_codim1_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_dissip_codim1_v2.json](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_dissip_codim1_v2.json](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_dissip_codim1_v2.json](../../../configs/forge/task-documentation/fl_law2_dissip_codim1_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
