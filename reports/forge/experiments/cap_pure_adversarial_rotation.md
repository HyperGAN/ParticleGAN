<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Pure Adversarial Symplectic Rotational Contraction (Zero-OT) (`cap_pure_adversarial_rotation`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 2.2](../LAWS_HUB.md#law2_dissip) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(isolates)* |
| **Direct tests** | [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `pure-adversarial-rotation` `zero-ot-bypass-closed` `symplectic-limit-cycle` `momentum-stability-ceiling` |
| **Primary View (`discriminator_stability`)** | Tier 1 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (84-test active runnable denominator) |
| **Adapter / Domain** | `capability_probe` / `cap_pure_adversarial_rotation` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Simple two-arm public-API toy probe isolating pure adversarial symplectic rotational contraction without direct data-space OT crutches: pairs an unmodified live GANTrainer 2D Gaussian equilibrium run with a synchronous zero-OT 2D bilinear Dirac-Gaussian minimax game driven strictly by the recipe's make_optimizers, GANLoss(recipe.loss), make_critic_penalty, and UpdatePolicy, gating terminal phase-space radius contraction, tail orbit peak-to-peak decay, and final equilibrium error.

> [!NOTE]
> **Protocol notes:** Public-API capability-gap probe (800 updates, B=128, P=128, MoG prior sigma=0.05, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.
  Declared gate metrics include `rot_radius_ratio`, `rot_tail_ptp`, `rot_final_theta_err`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`sustain_manifold_normal_dissipation`](../capabilities/sustain_manifold_normal_dissipation.md) — Dimension-Independent Equilibrium Normal-Bundle Dissipation** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Supply non-vanishing equilibrium critic curvature (mu_D > 0) along pointwise normal-bundle directions N_x M = (T_x M)^perp — including curved codimension-1 manifolds where the global covariance nullspace ker(Sigma_Y) = {0} — without O(1/d_amb) dilution at high ambient dimension.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 2.2: Dimension-Independent Equilibrium Normal Dissipation](../LAWS_HUB.md#law2_dissip)** — `Exercises` [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Isolates` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Isolates` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `pure-adversarial-rotation`, `zero-ot-bypass-closed`, `symplectic-limit-cycle`, `momentum-stability-ceiling`

## Common Failure Mode

Recipes lacking either equilibrium dissipation or explicit game-contractive updates (extragradient, OGDA, negative momentum), or using excessive positive momentum that shrinks the Schur-Cohn rotational stability ceiling, orbit indefinitely or diverge on the zero-OT rotational arm (failing rot_radius_ratio, rot_tail_ptp, or rot_final_theta_err) even when direct data-space OT solves the live arm.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Simultaneous gradient descent-ascent without symplectic damping, lookahead, or critic curvature control orbits or spirals outward on the pure bilinear minimax arm even when OT/prior mechanisms succeed on the generative arm.

- *Recommended research focus:* Close the remaining pure-adversarial rotational contraction failures with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for cap_pure_adversarial_rotation](assets/cap_pure_adversarial_rotation.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: cap_pure_adversarial_rotation (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=shifted_mlp_plus_bilinear_dirac, hidden=64, layers=2, dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `live_mean_err` | `<=` | `0.15` |
| `live_std_ratio_err` | `<=` | `0.3` |
| `critic_logit_gauge_abs` | `<=` | `1.5` |
| `rot_radius_ratio` | `<=` | `0.45` |
| `rot_tail_ptp` | `<=` | `0.15` |
| `rot_final_theta_err` | `<=` | `0.35` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed rot_radius_ratio <= 0.45, rot_final_theta_err <= 0.35 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/cap_pure_adversarial_rotation.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | Missed live_mean_err <= 0.15, live_std_ratio_err <= 0.3, rot_tail_ptp <= 0.15 | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/cap_pure_adversarial_rotation.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | Missed live_mean_err <= 0.15, live_std_ratio_err <= 0.3 | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/cap_pure_adversarial_rotation.gif) |
| **EMPF** | `empf-v8` | **FAIL** | Missed live_mean_err <= 0.15 | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/cap_pure_adversarial_rotation.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | Missed rot_final_theta_err <= 0.35 | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/cap_pure_adversarial_rotation.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **PASS** | recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed) | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/cap_pure_adversarial_rotation.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **PASS** | recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed) | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/cap_pure_adversarial_rotation.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **PASS** | recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed) | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/cap_pure_adversarial_rotation.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | Missed live_mean_err <= 0.15, rot_tail_ptp <= 0.15 | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/cap_pure_adversarial_rotation.gif) |
| **Unified** | `unified-v21` | **PASS** | recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_pure_adversarial_rotation.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed rot_radius_ratio <= 0.45, rot_tail_ptp <= 0.15, rot_final_theta_err <= 0.35 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/cap_pure_adversarial_rotation.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | capability_probe task cap_pure_adversarial_rotation requires effective mog(sigma=0.05, sta | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | — |
| **E22** | `e22` | `BLOCKED` | cap_pure_adversarial_rotation: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_pure_adversarial_rotation"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_pure_adversarial_rotation")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_pure_adversarial_rotation.json](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json)
- Source code: [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py)
- Source code: [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_pure_adversarial_rotation.json](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_pure_adversarial_rotation.json](../../../configs/forge/task-documentation/cap_pure_adversarial_rotation.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
