<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Global Minima: Computable 6-Vertex Linear Program Polytope Manifold (`global_minima_lp_polytope`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.2](../LAWS_HUB.md#law2_dissip) *(exercises)* · [Law 3.1](../LAWS_HUB.md#law3_obs) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`recover_cost_conditioned_optima`](../LAWS_HUB.md#cap-recover_cost_conditioned_optima) · **Exercises:** [`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support), [`resolve_noisy_discrete_atomic_support`](../LAWS_HUB.md#cap-resolve_noisy_discrete_atomic_support), [`sustain_manifold_normal_dissipation`](../LAWS_HUB.md#cap-sustain_manifold_normal_dissipation) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Edge Cases** | `computable-lp-global-minimum` `discontinuous-normal-cone-jumps` `extreme-polytope-vertices` `unequal-normal-cone-masses` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (70-test active runnable denominator) |
| **Adapter / Domain** | `global_minima` / `global_minima_lp_polytope` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `3000` steps |

## What This Experiment Tests

Inspired by the classic Stigler Diet LP — where linear optimization over convex constraints always snaps to extreme corner vertices rather than smooth interior blends — this task uses HiGHS (scipy.optimize.linprog) to generate exact optimal pairs X = (c, argmin_{Ax<=b} c^T x) in R^4 over an asymmetric 6-vertex polytope, grading unmodified GANTrainer outputs by exact LP primal feasibility violation, absolute optimality gap |c^T x - p*(c)|, optimal-vertex RMS error, and 6/6 normal-cone mass TV.

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task and global_minima_stretch diagnostic (3,000 updates, P=128 MoGParticlePrior sigma=0.10, z_dim=4, B=128, 24 checkpoints, min_stable=5, protocol seed 0, deterministic_orthogonal_ init, HiGHS-verified LP oracle, live clean sampling, actual-training goal.gif).

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`recover_cost_conditioned_optima`](../LAWS_HUB.md#cap-recover_cost_conditioned_optima) — Cost-Conditioned Feasible Optimum Recovery** (`generative`) ([theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Generate cost–solution pairs that meet the declared feasibility, optimality-gap and coverage tolerances under the target cost distribution.
  Declared gate metrics include `cost_angle_ks`, `cost_norm_rms_err`, `lp_abs_opt_gap_mean`, `lp_feas_violation_p95`, `lp_vertex_rms_err`, `vertex_mass_tv`, `vertices_covered`.

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) — Disconnected Multimodal Support Representation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`resolve_noisy_discrete_atomic_support`](../LAWS_HUB.md#cap-resolve_noisy_discrete_atomic_support) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
- **[`sustain_manifold_normal_dissipation`](../LAWS_HUB.md#cap-sustain_manifold_normal_dissipation) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` ([Law 1.1a theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` ([Law 1.2 theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Exercises` ([Law 2.2 theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** — `Isolates` ([Law 3.1 theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `computable-lp-global-minimum`, `discontinuous-normal-cone-jumps`, `extreme-polytope-vertices`, `unequal-normal-cone-masses`

## Common Failure Mode

Unimodal or poorly partitioned priors bridge across normal-cone jump boundaries into the polytope interior (zero feasibility violation but large LP optimality gap and vertex error) or overshoot outside Ax <= b (negative signed cost gap with high feasibility violation), while mode-dropping recipes lose narrow-cone vertices or misallocate normal-cone masses.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Generators that smooth across piecewise-constant normal-cone boundaries produce infeasible interior averages with large LP optimality gaps or miss sharp polytope vertices.

- *Recommended research focus:* Measure unified-v18 and matched family baselines on discriminator_stability rev-26.

## Visual Schematic

![Target and protocol schematic for global_minima_lp_polytope](assets/global_minima_lp_polytope.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=128, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: global_minima_lp_polytope (3000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `3000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp_lp_polytope, generator_hidden=64, generator_layers=2, out_dim=4, discriminator_hidden=64, discriminator_layers=2, discriminator_fourier=2, vertices=[[1.2, 0.0], [0.7, 1.0], [-0.5, 1.1], [-1.3, 0.2], [-0.6, -1.0], [0.5, -0.8]]` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `global_minima_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `cost_norm_rms_err` | `<=` | `0.08` |
| `cost_angle_ks` | `<=` | `0.08` |
| `lp_feas_violation_mean` | `<=` | `0.04` |
| `lp_feas_violation_p95` | `<=` | `0.12` |
| `lp_abs_opt_gap_mean` | `<=` | `0.06` |
| `lp_vertex_rms_err` | `<=` | `0.15` |
| `vertices_covered` | `==` | `6` |
| `vertex_mass_tv` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v20` | **PASS** | recomputed global_minima_lp_polytope gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v20/global_minima_lp_polytope.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | global_minima task global_minima_lp_polytope requires effective mog(sigma=0.1, standardize | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `INCOMPLETE` | independent evaluation interrupted or over budget | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `BLOCKED` | global_minima_lp_polytope: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | **FAIL** | failed global_minima_lp_polytope thresholds: lp_vertex_rms_err <= 0.15 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/global_minima_lp_polytope.gif) |

## Reproduce This Experiment

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["global_minima_lp_polytope"]'
# Example plan showing the task in its view
python -m experiments.forge plan unified-v12 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "global_minima_lp_polytope")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/global_minima_lp_polytope.json](../../../configs/forge/tasks/global_minima_lp_polytope.json)
- Source code: [benchmarks/toy_audit/api_global_minima.py](../../../benchmarks/toy_audit/api_global_minima.py)
- Source code: [experiments/forge/global_minima_adapter.py](../../../experiments/forge/global_minima_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/global_minima_lp_polytope.json](../../../configs/forge/tasks/global_minima_lp_polytope.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/global_minima_lp_polytope.json](../../../configs/forge/task-documentation/global_minima_lp_polytope.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_global_minima.py](../../../benchmarks/toy_audit/api_global_minima.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/global_minima_adapter.py](../../../experiments/forge/global_minima_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
