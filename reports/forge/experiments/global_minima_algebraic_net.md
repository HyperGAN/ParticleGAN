<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network (`global_minima_algebraic_net`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.2](../LAWS_HUB.md#law2_dissip) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* |
| **Context only** | [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) · [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `exact-minimal-capacity` `planted-global-minimum` `piecewise-linear-kink` `dead-relu-local-minimum` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `global_minima` / `global_minima_algebraic_net` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `3000` steps |

## What This Experiment Tests

Tests whether an unmodified GANTrainer can converge a provably minimal 42-parameter 2-layer ReLU generator (Linear(2,4)->ReLU->Linear(4,6), exact planted oracle error = 0.0) to the continuous 6D addition and set-operations manifold (u1, u2, u1+u2, max(u1,u2), min(u1,u2), |u1-u2|) with u ~ N(0, I_2), without memorizing finite tables or trapping in a 3-cone dead-ReLU spurious local minimum.

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task and global_minima_stretch diagnostic (3,000 updates, P=128 MoGParticlePrior sigma=0.25, z_dim=2, B=128, 24 checkpoints, min_stable=5, protocol seed 0, deterministic_orthogonal_ init, live clean sampling, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`sustain_manifold_normal_dissipation`](../capabilities/sustain_manifold_normal_dissipation.md) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.
- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.

## Laws & Edge Cases Targeted

- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Exercises` [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `exact-minimal-capacity`, `planted-global-minimum`, `piecewise-linear-kink`, `dead-relu-local-minimum`

## Common Failure Mode

Aggressive uncalibrated updates kill one of the 4 minimal ReLU units, permanently collapsing one quadrant of (u1+u2, u1-u2) (failing quadrant_mass_tv and input_cov_err), while smooth/under-converged critics round off the sharp |u1 - u2| fold or oscillate off the zero-thickness codimension-4 manifold (failing algebraic_rms_err and algebraic_p99_err).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Because the generator has zero spare ReLU units, dead or misaligned hyperplanes and adversarial optimization noise trap training in suboptimal local minima instead of reaching the exact zero-error algebraic manifold.

- *Recommended research focus:* Measure unified-v18 and matched family baselines on discriminator_stability rev-26.

## Visual Schematic

![Target and protocol schematic for global_minima_algebraic_net](assets/global_minima_algebraic_net.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.25, P=128, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: global_minima_algebraic_net (3000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `3000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=minimal_algebraic_relu_4, generator_hidden=4, generator_out_dim=6, discriminator_hidden=64, discriminator_layers=2, discriminator_fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 stretch), `global_minima_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `algebraic_rms_err` | `<=` | `0.06` |
| `algebraic_p99_err` | `<=` | `0.18` |
| `input_mean_err` | `<=` | `0.12` |
| `input_cov_err` | `<=` | `0.25` |
| `input_sw1` | `<=` | `0.12` |
| `quadrant_mass_tv` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed algebraic_rms_err <= 0.06, algebraic_p99_err <= 0.18, input_cov_err <= 0.25 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/global_minima_algebraic_net.gif) |
| **Unified** | `unified-v21` | **FAIL** | Missed algebraic_p99_err <= 0.18 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/global_minima_algebraic_net.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed algebraic_p99_err <= 0.18 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/global_minima_algebraic_net.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | global_minima task global_minima_algebraic_net requires effective mog(sigma=0.25, standard | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **E22** | `e22` | `BLOCKED` | global_minima_algebraic_net: clean/live scoring has no declared policy-control evidence an | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["global_minima_algebraic_net"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "global_minima_algebraic_net")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/global_minima_algebraic_net.json](../../../configs/forge/tasks/global_minima_algebraic_net.json)
- Source code: [benchmarks/toy_audit/api_global_minima.py](../../../benchmarks/toy_audit/api_global_minima.py)
- Source code: [experiments/forge/global_minima_adapter.py](../../../experiments/forge/global_minima_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/global_minima_algebraic_net.json](../../../configs/forge/tasks/global_minima_algebraic_net.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/global_minima_algebraic_net.json](../../../configs/forge/task-documentation/global_minima_algebraic_net.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_global_minima.py](../../../benchmarks/toy_audit/api_global_minima.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/global_minima_adapter.py](../../../experiments/forge/global_minima_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
