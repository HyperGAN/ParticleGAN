<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity) (`t3_iso_beyond_horizon_init`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(isolates)* |
| **Direct tests** | [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `theory-isolation` `beyond-horizon-init` `screening-horizon` |
| **Primary View (`discriminator_stability`)** | Tier 1 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `t3_isolation` / `t3_iso_beyond_horizon_init` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Stationary companion to t3_iso_scale_mass_8x (replacing mid-run shift t3_iso_horizon_saddle_shift): with G = nn.Identity(), 128 zero-sigma particles, and a smooth SiLU critic (critic_grad_med <= 1.0), presents a fixed 4-mode orthogonal R^4 target (+-1.5 e1, +-1.5 e2, sigma=0.05, 42.4-sigma valley) from step 1 while initializing step-0 particles strictly on +-1.5 e1 (preserved via init.KEEP).

> [!NOTE]
> **Protocol notes:** Tier-1 stretch benchmark (G = nn.Identity, 800 stationary updates, step-0 +-1.5 e1 init preserved via init.KEEP).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`transport_across_beyond_horizon_valleys`](../capabilities/transport_across_beyond_horizon_valleys.md) — Non-Local Beyond-Horizon Orphan Mass Transport** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Reallocate stranded probability mass across wide empty valleys or orthogonal beyond-horizon orphan subspaces (e.g., > 40 sigma separation) where local gradients and fixed short-range neighborhoods vanish.
  Declared gate metrics include `init_control_modes`, `modes`, `mass_tv`, `hq`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Isolates` [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `theory-isolation`, `beyond-horizon-init`, `screening-horizon`

## Common Failure Mode

Beyond-horizon screening traps particles on the initial +-1.5 e1 modes (remaining at 2/4 modes with mass_tv ~ 0.50) because local critic gradients vanish or cancel across the empty 42.4-sigma orthogonal valley.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Beyond-horizon screening traps particles on the initial +-1.5 e1 modes (remaining at 2/4 modes with mass_tv ~ 0.50) because local critic gradients vanish or cancel across the empty 42.4-sigma orthogonal valley.

- *Recommended research focus:* Close the remaining numerical gate failures on t3_iso_beyond_horizon_init with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for t3_iso_beyond_horizon_init](assets/t3_iso_beyond_horizon_init.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=128, z=4)"] --> G["Generator: nn.Identity (0 params)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: t3_iso_beyond_horizon_init (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `learned_particles_and_critic_gradient` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Architecture | `generator=nn.Identity (0 trainable parameters; direct data-space ParticlePrior), discriminator_family=smooth_silu_mlp, hidden=64, layers=2, in_dim=4` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 stretch), `four-laws-adherence-v2` (T1 diagnostic), `r4-occam-ablation-v1` (T1 diagnostic), `t3_causal_isolation_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_med` | `<=` | `1.0` |
| `init_control_modes` | `==` | `2` |
| `modes` | `==` | `4` |
| `mass_tv` | `<=` | `0.12` |
| `hq` | `>=` | `0.92` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed t3_iso_beyond_horizon_init gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/t3_iso_beyond_horizon_init.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | Missed mass_tv <= 0.12 | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/t3_iso_beyond_horizon_init.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | Missed critic_grad_med <= 1.0, modes == 4, mass_tv <= 0.12 | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/t3_iso_beyond_horizon_init.gif) |
| **EMPF** | `empf-v8` | **FAIL** | Missed hq >= 0.92 | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/t3_iso_beyond_horizon_init.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | Missed modes == 4, mass_tv <= 0.12 | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/t3_iso_beyond_horizon_init.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | Missed modes == 4, mass_tv <= 0.12 | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/t3_iso_beyond_horizon_init.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | Missed modes == 4, mass_tv <= 0.12 | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/t3_iso_beyond_horizon_init.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | Missed modes == 4, mass_tv <= 0.12 | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/t3_iso_beyond_horizon_init.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | Missed modes == 4, mass_tv <= 0.12, hq >= 0.92 | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/t3_iso_beyond_horizon_init.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed t3_iso_beyond_horizon_init gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/t3_iso_beyond_horizon_init.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed hq >= 0.92 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/t3_iso_beyond_horizon_init.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | t3_iso_beyond_horizon_init: clean/live scoring has no declared policy-control evidence and | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | — |
| **E22** | `e22` | `BLOCKED` | t3_iso_beyond_horizon_init: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.070` | 562 J (J-to-PASS) | core_component_covariance_error=0.5598, core_min_eigen_ratio=0.1705, critic_grad_med=4.494e-07, final_min_margin=0.06997 | [3cc11a58c3e84c3b9ddf342e239bb68e.json](../technique-receipts/3cc11a58c3e84c3b9ddf342e239bb68e.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.070` | 598 J (J-to-PASS) | core_component_covariance_error=0.5598, core_min_eigen_ratio=0.1705, critic_grad_med=4.494e-07, final_min_margin=0.06997 | [ae954aa18f6c47ebb450f1bfaf8aa8d0.json](../technique-receipts/ae954aa18f6c47ebb450f1bfaf8aa8d0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.070` | 591 J (J-to-PASS) | core_component_covariance_error=0.5598, core_min_eigen_ratio=0.1705, critic_grad_med=4.494e-07, final_min_margin=0.06997 | [1b427bc551ac49b6aa6d06d3e61b40f4.json](../technique-receipts/1b427bc551ac49b6aa6d06d3e61b40f4.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.053` | 858 J (J-to-PASS) | core_component_covariance_error=0.5409, core_min_eigen_ratio=0.2043, critic_grad_med=4.423e-07, final_min_margin=0.05299 | [745b695597024b2c94017100704f5500.json](../technique-receipts/745b695597024b2c94017100704f5500.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.053` | 736 J (J-to-PASS) | core_component_covariance_error=0.5409, core_min_eigen_ratio=0.2043, critic_grad_med=4.423e-07, final_min_margin=0.05299 | [ea34b3407d9b4912985529a0ae68b319.json](../technique-receipts/ea34b3407d9b4912985529a0ae68b319.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["t3_iso_beyond_horizon_init"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "t3_iso_beyond_horizon_init")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/t3_iso_beyond_horizon_init.json](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json)
- Source code: [benchmarks/toy_audit/api_t3_isolation.py](../../../benchmarks/toy_audit/api_t3_isolation.py)
- Source code: [experiments/forge/t3_isolation.py](../../../experiments/forge/t3_isolation.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/t3_iso_beyond_horizon_init.json](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/t3_iso_beyond_horizon_init.json](../../../configs/forge/task-documentation/t3_iso_beyond_horizon_init.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_t3_isolation.py](../../../benchmarks/toy_audit/api_t3_isolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/t3_isolation.py](../../../experiments/forge/t3_isolation.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
