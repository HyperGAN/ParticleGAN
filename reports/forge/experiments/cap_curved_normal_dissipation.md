<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R) (`cap_curved_normal_dissipation`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(isolates)* · [Law 2.2](../LAWS_HUB.md#law2_dissip) *(isolates)* |
| **Direct tests** | [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) · [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `curved-codim1-normal-bundle` `zero-covariance-nullspace` `direct-ot-bypass-closed` `mean-canceling-orbit` |
| **Primary View (`discriminator_stability`)** | Tier 1 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `capability_probe` / `cap_curved_normal_dissipation` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Simple two-arm public-API toy probe isolating curved-manifold equilibrium normal-bundle dissipation on S^1_R (R=1.5, where ker(Sigma_Y) = {0}): pairs unmodified GANTrainer on S^1_R with a synchronous equilibrium critic arm initialized at the exact normal-bundle mode D_a(x) = a(||x||^2 - R^2) (vanishing identically on S^1_R with sub-threshold whitened slope 0.25 < 1), gating eq_normal_grad_decay <= 0.65 alongside non-canceling radial RMS, harmonic peak-to-peak oscillation, and critic slope floor.

> [!NOTE]
> **Protocol notes:** Public-API capability-gap probe (1,000 updates, B=128, P=128, MoG prior sigma=0.05, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`sustain_manifold_normal_dissipation`](../capabilities/sustain_manifold_normal_dissipation.md) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.
  Declared gate metrics include `eq_normal_grad_decay`, `normal_rms_tail`, `normal_harmonic_ptp`.
- **[`bound_critic_slope_and_logit_gauge`](../capabilities/bound_critic_slope_and_logit_gauge.md) — Bounded Critic Slope and Logit Gauge at a Fixed Scale** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Maintain an informative median input gradient, bounded upper-tail gradient and bounded average logit offset on the sampled critic inputs at the declared data scale.
  Declared gate metrics include `critic_whitened_slope_med`, `critic_whitened_slope_p99`, `critic_logit_gauge_abs`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Isolates` [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md) · `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Isolates` [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Isolates` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `curved-codim1-normal-bundle`, `zero-covariance-nullspace`, `direct-ot-bypass-closed`, `mean-canceling-orbit`

## Common Failure Mode

Pure upper-cap penalties with mu_D = 0 below threshold kappa, global covariance-nullspace projectors (since ker(Sigma_Y) = {0} on curved S^1_R), or direct-OT crutches with an undamped critic fail eq_normal_grad_decay <= 0.65; dead collapsed critics fail critic_whitened_slope_med >= 0.005; undamped radial orbits fail normal_rms_tail or normal_harmonic_ptp.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): One-sided upper-bound Lipschitz caps or weak normal curvature let sub-threshold radial critic perturbations persist without decaying at equilibrium (or let generator orbits ring off the curved manifold), while dead-critic shortcuts collapse critic_whitened_slope_med below 0.005.

- *Recommended research focus:* Close the remaining normal-bundle dissipation failures and timeouts with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for cap_curved_normal_dissipation](assets/cap_curved_normal_dissipation.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: cap_curved_normal_dissipation (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=smooth_silu_curved_normal, hidden=64, layers=2, dim=2, radius=1.5` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `normal_rms_tail` | `<=` | `0.08` |
| `normal_harmonic_ptp` | `<=` | `0.14` |
| `manifold_coverage` | `>=` | `0.9375` |
| `critic_whitened_slope_med` | `>=` | `0.005` |
| `critic_whitened_slope_p99` | `<=` | `12.0` |
| `critic_logit_gauge_abs` | `<=` | `1.5` |
| `eq_normal_grad_decay` | `<=` | `0.65` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/cap_curved_normal_dissipation.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | Missed normal_harmonic_ptp <= 0.14, eq_normal_grad_decay <= 0.65 | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/cap_curved_normal_dissipation.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | Missed normal_rms_tail <= 0.08, normal_harmonic_ptp <= 0.14 | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/cap_curved_normal_dissipation.gif) |
| **EMPF** | `empf-v8` | **PASS** | recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed) | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/cap_curved_normal_dissipation.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | Missed eq_normal_grad_decay <= 0.65 | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/cap_curved_normal_dissipation.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | Missed normal_harmonic_ptp <= 0.14 | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/cap_curved_normal_dissipation.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | Missed normal_harmonic_ptp <= 0.14 | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/cap_curved_normal_dissipation.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **PASS** | recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed) | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/cap_curved_normal_dissipation.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | Missed normal_harmonic_ptp <= 0.14 | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/cap_curved_normal_dissipation.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_curved_normal_dissipation.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | capability_probe task cap_curved_normal_dissipation requires effective mog(sigma=0.05, sta | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | — |
| **E22** | `e22` | `BLOCKED` | cap_curved_normal_dissipation: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | — |
| **WFR-Core** | `wfr-core` | `INCOMPLETE` | aux_trainer 'eq_normal' discriminator optimizer updates do not complete the declared task | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_curved_normal_dissipation"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_curved_normal_dissipation")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_curved_normal_dissipation.json](../../../configs/forge/tasks/cap_curved_normal_dissipation.json)
- Source code: [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py)
- Source code: [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_curved_normal_dissipation.json](../../../configs/forge/tasks/cap_curved_normal_dissipation.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_curved_normal_dissipation.json](../../../configs/forge/task-documentation/cap_curved_normal_dissipation.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
