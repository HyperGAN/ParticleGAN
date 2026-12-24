<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits (`fl_law2_pure_adversarial_codim1`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.2](../LAWS_HUB.md#law2_dissip) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) · [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) · [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Edge Cases** | `codimension-1-manifold` `normal-orbit-cycles` `zero-thickness-support` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law2_pure_adversarial_codim1` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Directly falsifies pure upper-bound Lipschitz caps (mu_D = 0): trains a smooth SiLU generator and critic on a zero-thickness 1D circle (R=1.5, sigma_perp=0) in R^2, grading late-window normal-axis orbit oscillation (r_tail <= 0.06, ptp <= 0.12).

> [!NOTE]
> **Protocol notes:** Four Laws Adherence diagnostic probe (1,200 updates, smooth SiLU MLP generator & critic).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`sustain_manifold_normal_dissipation`](../capabilities/sustain_manifold_normal_dissipation.md) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.
- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.
- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Exercises` [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Edge-case tags:** `codimension-1-manifold`, `normal-orbit-cycles`, `zero-thickness-support`

## Common Failure Mode

A critic regularizer that only caps slopes above kappa provides zero normal-direction Hessian curvature (mu_D = 0) near equilibrium, causing permanent radial limit cycles around the thin circle.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): A critic regularizer that only caps slopes above kappa provides zero normal-direction Hessian curvature (mu_D = 0) near equilibrium, causing permanent radial limit cycles around the thin circle.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law2_pure_adversarial_codim1 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law2_pure_adversarial_codim1](assets/fl_law2_pure_adversarial_codim1.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: fl_law2_pure_adversarial_codim1 (1200 steps, 5 sustained)"]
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
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `normal_orbit_r_tail` | `<=` | `0.06` |
| `normal_orbit_ptp` | `<=` | `0.12` |
| `manifold_mae` | `<=` | `0.06` |
| `manifold_coverage` | `>=` | `0.9375` |
| `angular_tv` | `<=` | `0.15` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law2_pure_adversarial_codim1 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law2_pure_adversarial_codim1.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law2_pure_adversarial_codim1 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law2_pure_adversarial_codim1.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed manifold_mae <= 0.06 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law2_pure_adversarial_codim1.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law2_pure_adversarial_codim1 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **E22** | `e22` | `BLOCKED` | fl_law2_pure_adversarial_codim1: clean/live scoring has no declared policy-control evidenc | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.067` | 1.04 kJ (J-to-PASS) | angular_tv=0.1011, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [fd66e3404af54bd6b8bf81c8fbaae78b.json](../technique-receipts/fd66e3404af54bd6b8bf81c8fbaae78b.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.067` | 895 J (J-to-PASS) | angular_tv=0.04492, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [2fc12d80d0f7456281d4601397b45ccd.json](../technique-receipts/2fc12d80d0f7456281d4601397b45ccd.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.067` | 796 J (J-to-PASS) | angular_tv=0.04492, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [cc7f9917ccf647659c67fa55f8248713.json](../technique-receipts/cc7f9917ccf647659c67fa55f8248713.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.067` | 897 J (J-to-PASS) | angular_tv=0.03564, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [f26fff59129547c08bb68585ce43ca1d.json](../technique-receipts/f26fff59129547c08bb68585ce43ca1d.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.067` | 939 J (J-to-PASS) | angular_tv=0.05078, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [66fad0f8c96f42ca9db57c9b2b163fde.json](../technique-receipts/66fad0f8c96f42ca9db57c9b2b163fde.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.067` | 798 J (J-to-PASS) | angular_tv=0.04102, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [2696d110679f45908992ecbc3339579c.json](../technique-receipts/2696d110679f45908992ecbc3339579c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.067` | 841 J (J-to-PASS) | angular_tv=0.04102, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [2ea9302820424941b8aea24639639bf6.json](../technique-receipts/2ea9302820424941b8aea24639639bf6.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.067` | 738 J (J-to-PASS) | angular_tv=0.04297, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [13a0d0e3ecb441afa3fd12eddbfa316e.json](../technique-receipts/13a0d0e3ecb441afa3fd12eddbfa316e.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf15177b` | **PASS** | `+0.000` | 744 J (J-to-PASS) | angular_tv=0.03955, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01743 | [3a1353e0c0004d7ea79aec3afdc92f06.json](../technique-receipts/3a1353e0c0004d7ea79aec3afdc92f06.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | `+0.000` | 2.27 kJ (J-to-PASS) | angular_tv=0.05713, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01801 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 1.41 kJ (J-to-PASS) | angular_tv=0.06201, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01606 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `3b2457e9` | **PASS** | `+0.000` | 729 J (J-to-PASS) | angular_tv=0.07373, finite_fraction=1, manifold_coverage=1, manifold_mae=0.05833 | [534e9c67e2944fffb43f8b0a9ce60218.json](../technique-receipts/534e9c67e2944fffb43f8b0a9ce60218.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `abe68798` | **PASS** | `+0.000` | 889 J (J-to-PASS) | angular_tv=0.05225, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01522 | [1ad660e5cfab4609bb8e23071474c32d.json](../technique-receipts/1ad660e5cfab4609bb8e23071474c32d.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `335db402` | **PASS** | `+0.000` | 825 J (J-to-PASS) | angular_tv=0.07666, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01275 | [8160bf46c3bf47d796b3f7efbe4e2a5c.json](../technique-receipts/8160bf46c3bf47d796b3f7efbe4e2a5c.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `1e028ce6` | **PASS** | `+0.000` | 1.24 kJ (J-to-PASS) | angular_tv=0.04688, finite_fraction=1, manifold_coverage=1, manifold_mae=0.05397 | [0bb27c7514ff41fd8f5219047390be89.json](../technique-receipts/0bb27c7514ff41fd8f5219047390be89.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `52e69ccf` | **PASS** | `+0.000` | 761 J (J-to-PASS) | angular_tv=0.04443, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01629 | [9fc0ed0115e7437d9762d2966fd0fdbf.json](../technique-receipts/9fc0ed0115e7437d9762d2966fd0fdbf.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `0a20398b` | **PASS** | `+0.000` | 702 J (J-to-PASS) | angular_tv=0.05615, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01655 | [d918c775914d44c5a78803e5d7e70699.json](../technique-receipts/d918c775914d44c5a78803e5d7e70699.json) |
| `unified-v13` | `unified` | NVIDIA L4 | `5b567b33` | **PASS** | `+0.000` | 687 J (J-to-PASS) | angular_tv=0.05615, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01655 | [f3c9dc1f0c67489890140e7ce0d023b2.json](../technique-receipts/f3c9dc1f0c67489890140e7ce0d023b2.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `050b13a9` | **PASS** | `+0.000` | 770 J (J-to-PASS) | angular_tv=0.06641, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01696 | [099b3300f34548ac9bc7d673e6f03db0.json](../technique-receipts/099b3300f34548ac9bc7d673e6f03db0.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 836 J (J-to-PASS) | angular_tv=0.05029, finite_fraction=1, manifold_coverage=1, manifold_mae=0.01599 | [8d2507d4b588480a94c0e3c5c068fa47.json](../technique-receipts/8d2507d4b588480a94c0e3c5c068fa47.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `a28991f1` | **FAIL** | `-0.103` | 1.82 kJ | angular_tv=0.05566, finite_fraction=1, manifold_coverage=1, manifold_mae=0.0662 | [f6323abd2654432c92f11d3431470a27.json](../technique-receipts/f6323abd2654432c92f11d3431470a27.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.104` | 2.18 kJ | angular_tv=0.06836, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [b36871a6e9b14cbcbc836b88b9a7d71a.json](../technique-receipts/b36871a6e9b14cbcbc836b88b9a7d71a.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.162` | 1.40 kJ | angular_tv=0.06689, final_min_margin=0.06667, finite_fraction=1, manifold_coverage=1 | [fa0fb52bccac4e0fa8c9c9acfed54b2f.json](../technique-receipts/fa0fb52bccac4e0fa8c9c9acfed54b2f.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **FAIL** | `-0.426` | 2.87 kJ | angular_tv=0.05762, finite_fraction=1, manifold_coverage=1, manifold_mae=0.03664 | [182fd4ecac90466ebc25814c2b75bd04.json](../technique-receipts/182fd4ecac90466ebc25814c2b75bd04.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `949efef9` | **FAIL** | `suffix 4/5` | 1.28 kJ | angular_tv=0.08545, finite_fraction=1, manifold_coverage=1, manifold_mae=0.05939 | [6f7a968e1a494b2f9a7ca00e6826c21d.json](../technique-receipts/6f7a968e1a494b2f9a7ca00e6826c21d.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `41ad9bbc` | **FAIL** | `suffix 4/5` | 999 J | angular_tv=0.08789, finite_fraction=1, manifold_coverage=1, manifold_mae=0.008778 | [4403242367ec46768f81e589fcfcd46a.json](../technique-receipts/4403242367ec46768f81e589fcfcd46a.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `b76e48cb` | **FAIL** | `suffix 1/5` | 1.00 kJ | angular_tv=0.08887, finite_fraction=1, manifold_coverage=1, manifold_mae=0.008963 | [4c8038a2b52e42489d01c34178c1d658.json](../technique-receipts/4c8038a2b52e42489d01c34178c1d658.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `6de41695` | **FAIL** | `suffix 1/5` | 817 J | angular_tv=0.05713, finite_fraction=1, manifold_coverage=1, manifold_mae=0.009438 | [2d66e725e23749bfadf4b3270d11dbbd.json](../technique-receipts/2d66e725e23749bfadf4b3270d11dbbd.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law2_pure_adversarial_codim1"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law2_pure_adversarial_codim1")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law2_pure_adversarial_codim1.json](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law2_pure_adversarial_codim1.json](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law2_pure_adversarial_codim1.json](../../../configs/forge/task-documentation/fl_law2_pure_adversarial_codim1.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
