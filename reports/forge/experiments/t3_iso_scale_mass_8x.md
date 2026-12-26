<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity) (`t3_iso_scale_mass_8x`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 3.2](../LAWS_HUB.md#law3_metric) *(isolates)* |
| **Direct tests** | [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `theory-isolation` `multi-scale-width` `ray-length-ambiguity` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `t3_isolation` / `t3_iso_scale_mass_8x` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

The identity generator exposes the particle cloud directly. The task probes four component widths spanning 8× and masses spanning 6× in two dimensions, with a separate median critic-gradient bound.

> [!NOTE]
> **Protocol notes:** Tier-1 stretch benchmark and Four Laws Adherence Law 3 anchor (G = nn.Identity, 800 updates).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.
  Declared gate metrics include `mass_tv`, `core_component_covariance_error`, `core_min_eigen_ratio`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Isolates` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Isolates` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `theory-isolation`, `multi-scale-width`, `ray-length-ambiguity`

## Common Failure Mode

Pure 1-Lipschitz adversarial gradients lack width sensitivity, causing the wide sigma=0.32 mode to shrink or misallocate mass even with zero generator topology distortion.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Pure 1-Lipschitz adversarial gradients lack width sensitivity, causing the wide sigma = 0.32 mode to shrink or misallocate mass even when G = Identity removes generator representational bottlenecks.

- *Recommended research focus:* Provide width-sensitive transport identifiability under 1-Lipschitz critics while retaining multi-mode stability across the full suite.

## Visual Schematic

![Target and protocol schematic for t3_iso_scale_mass_8x](assets/t3_iso_scale_mass_8x.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=512, z=2)"] --> G["Generator: nn.Identity (0 params)"]
    G --> D["Critic: Smooth SiLU MLP"]
    D --> Gate["Gate: t3_iso_scale_mass_8x (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=512` / `z_dim=2` |
| Sampling Law | `learned_particles_and_critic_gradient` |
| Evaluation Output Noise | `not_applied_to_measurement` |
| Scoring Weights | `live` |
| Architecture | `generator=nn.Identity (0 trainable parameters; direct data-space ParticlePrior), discriminator_family=smooth_silu_mlp, hidden=64, layers=2, in_dim=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `r4-occam-ablation-v1` (T1 diagnostic), `t3_causal_isolation_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `critic_grad_med` | `<=` | `1.0` |
| `modes` | `==` | `4` |
| `mass_tv` | `<=` | `0.1` |
| `hq` | `>=` | `0.94` |
| `core_component_covariance_error` | `<=` | `0.45` |
| `core_min_eigen_ratio` | `>=` | `0.45` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed t3_iso_scale_mass_8x gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/t3_iso_scale_mass_8x.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/t3_iso_scale_mass_8x.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | Missed critic_grad_med <= 1.0, modes == 4, hq >= 0.94, core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/t3_iso_scale_mass_8x.gif) |
| **EMPF** | `empf-v8` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/t3_iso_scale_mass_8x.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/t3_iso_scale_mass_8x.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/t3_iso_scale_mass_8x.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/t3_iso_scale_mass_8x.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | Missed core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45 | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/t3_iso_scale_mass_8x.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | Missed core_min_eigen_ratio >= 0.45 | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/t3_iso_scale_mass_8x.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed t3_iso_scale_mass_8x gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/t3_iso_scale_mass_8x.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed hq >= 0.94, core_component_covariance_error <= 0.45 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/t3_iso_scale_mass_8x.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | t3_iso_scale_mass_8x: clean/live scoring has no declared policy-control evidence and serve | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | — |
| **E22** | `e22` | `BLOCKED` | t3_iso_scale_mass_8x: clean/live scoring has no declared policy-control evidence and serve | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.020` | 1.12 kJ (J-to-PASS) | core_component_covariance_error=0.3086, core_min_eigen_ratio=0.5467, critic_grad_med=6.441e-07, final_min_margin=0.0202 | [19298507208442eba88de377b4743ec8.json](../technique-receipts/19298507208442eba88de377b4743ec8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.020` | 1.07 kJ (J-to-PASS) | core_component_covariance_error=0.3086, core_min_eigen_ratio=0.5467, critic_grad_med=6.441e-07, final_min_margin=0.0202 | [dcff39305e5d4deaaa8dd1c424df4363.json](../technique-receipts/dcff39305e5d4deaaa8dd1c424df4363.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.014` | 898 J (J-to-PASS) | core_component_covariance_error=0.2976, core_min_eigen_ratio=0.5333, critic_grad_med=6.171e-07, final_min_margin=0.01396 | [e76059fe5cad4f7c9609b19c737801f5.json](../technique-receipts/e76059fe5cad4f7c9609b19c737801f5.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.014` | 882 J (J-to-PASS) | core_component_covariance_error=0.2976, core_min_eigen_ratio=0.5333, critic_grad_med=6.171e-07, final_min_margin=0.01396 | [e1cb0b9eaf4d4a2bbbf74c59b29da2aa.json](../technique-receipts/e1cb0b9eaf4d4a2bbbf74c59b29da2aa.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.014` | 851 J (J-to-PASS) | core_component_covariance_error=0.2976, core_min_eigen_ratio=0.5333, critic_grad_med=6.171e-07, final_min_margin=0.01396 | [42bc452b83594df691723555b0beba18.json](../technique-receipts/42bc452b83594df691723555b0beba18.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 4.29 kJ (J-to-PASS) | core_component_covariance_error=0.2376, core_min_eigen_ratio=0.5447, critic_grad_med=6.115e-06, finite_fraction=1 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 2.17 kJ (J-to-PASS) | core_component_covariance_error=0.2659, core_min_eigen_ratio=0.487, critic_grad_med=6.281e-06, finite_fraction=1 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 941 J (J-to-PASS) | core_component_covariance_error=0.3094, core_min_eigen_ratio=0.4989, critic_grad_med=5.931e-07, finite_fraction=1 | [e14c5ab7d2ca4bada1174b9fc10ba198.json](../technique-receipts/e14c5ab7d2ca4bada1174b9fc10ba198.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **PASS** | — | 799 J (J-to-PASS) | core_component_covariance_error=0.1126, core_min_eigen_ratio=0.8363, critic_grad_med=0.01497, finite_fraction=1 | [aa47e9599f6d4162aab7751dc8541a99.json](../technique-receipts/aa47e9599f6d4162aab7751dc8541a99.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 1.03 kJ (J-to-PASS) | core_component_covariance_error=0.3094, core_min_eigen_ratio=0.4989, critic_grad_med=5.931e-07, finite_fraction=1 | [7827ae0f7d8e42bb85325bd4e9bbfb8c.json](../technique-receipts/7827ae0f7d8e42bb85325bd4e9bbfb8c.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../studies/t3-third-piece-proof.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["t3_iso_scale_mass_8x"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/t3_iso_scale_mass_8x.json](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json)
- Source code: [benchmarks/toy_audit/api_t3_isolation.py](../../../benchmarks/toy_audit/api_t3_isolation.py)
- Source code: [experiments/forge/t3_isolation.py](../../../experiments/forge/t3_isolation.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/t3_iso_scale_mass_8x.json](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/t3_iso_scale_mass_8x.json](../../../configs/forge/task-documentation/t3_iso_scale_mass_8x.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_t3_isolation.py](../../../benchmarks/toy_audit/api_t3_isolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/t3_isolation.py](../../../experiments/forge/t3_isolation.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
