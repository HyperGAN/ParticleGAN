<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 8x8 Continuous Patch-Shift Latent Interpolation (`interp_img_patch_shift`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) · [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `latent-interpolation` `discrete-images-8x8` `double-exposure-ghosting` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (84-test active runnable denominator) |
| **Adapter / Domain** | `particle_interpolation` / `interp_img_patch_shift` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Learns 16 zero-sigma particles on continuously translated 2x2 unit-peak patches across an 8x8 image canvas and probes unseen latent k-NN midpoints. True manifold interpolation translates a single sharp peak (interp_peak >= 0.78).

> [!NOTE]
> **Protocol notes:** Tier-2 required in discriminator_stability with 16 zero-sigma particles and a residual-upsample image generator.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.
- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `latent-interpolation`, `discrete-images-8x8`, `double-exposure-ghosting`

## Common Failure Mode

Pixel blending lowers peak height, but a folded shift can retain sharp patches at the wrong positions along each chord.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Archived ordinary family cohorts predate this task (`UNKNOWN`), and `e22` is preflight `BLOCKED` on clean/live scoring (`live_sampling`). In the matched CUDA stretch campaign (`particle-interp-stretch-v1`), `empf-v7` collapses to zero output (`interp_peak = 0.0`), `bispf-optimized-quintic-v1` dims chord midpoints (`interp_peak = 0.6189 < 0.78`), and `recipe-prior-refactor-bcap-pure-v1` underfits (`interp_peak = 0.3015`), whereas all five remaining families pass 5/5 terminal checks.

- *Recommended research focus:* Diagnose DualNorm (`empf-v7`) zero-output collapse and `bispf` midpoint peak attenuation on 16-particle zero-sigma convolutional image generation while retaining counted discrete-word and ring passes.

## Visual Schematic

![Target and protocol schematic for interp_img_patch_shift](assets/interp_img_patch_shift.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=16, z=4)"] --> G["Generator: 8x8 Conv2d Image Net"]
    G --> M["Unseen Latent k-NN Chords / Barycenters"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: interp_img_patch_shift (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=16` / `z_dim=4` |
| Sampling Law | `enumerated_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=image_conv_residual_upsample, architecture=residual_upsample, width=16` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `particle_interpolation_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `endpoint_rmse` | `<=` | `0.09` |
| `interp_rmse` | `<=` | `0.1` |
| `interp_peak` | `>=` | `0.78` |
| `quadrant_coverage` | `==` | `4` |
| `midpoint_novelty` | `>=` | `0.18` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed endpoint_rmse <= 0.09, interp_rmse <= 0.1, interp_peak >= 0.78, quadrant_coverage == 4 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/interp_img_patch_shift.gif) |
| **Unified** | `unified-v21` | **PASS** | recomputed interp_img_patch_shift gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/interp_img_patch_shift.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed interp_rmse <= 0.1, interp_peak >= 0.78 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/interp_img_patch_shift.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `DIAG_PASS` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **E22** | `e22` | `BLOCKED` | interp_img_patch_shift: clean/live scoring has no declared policy-control evidence and ser | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/interp_img_patch_shift.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `DIAG_PASS` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `DIAG_PASS` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `DIAG_PASS` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `DIAG_PASS` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../particle-interpolation-stretch/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["interp_img_patch_shift"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/interp_img_patch_shift.json](../../../configs/forge/tasks/interp_img_patch_shift.json)
- Source code: [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py)
- Source code: [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/interp_img_patch_shift.json](../../../configs/forge/tasks/interp_img_patch_shift.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/interp_img_patch_shift.json](../../../configs/forge/task-documentation/interp_img_patch_shift.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
