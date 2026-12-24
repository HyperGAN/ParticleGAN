<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 8x8 Procedural Images: Four Corner Blobs (`img_blobs4`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* |
| **Context only** | [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `discrete-images-8x8` `localized-spatial-modes` `conv2d-critic` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `transfer_image` / `transfer_sustained` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Four localized 2x2 bright patches placed in the four corners of an 8x8 canvas. Requires sustained coverage of all 4 corners with >= 90% crisp templates across 5 consecutive terminal checks.

> [!NOTE]
> **Protocol notes:** Tier-2 held image task (600 updates, exact 32-particle enumeration).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`resolve_noisy_discrete_atomic_support`](../capabilities/resolve_noisy_discrete_atomic_support.md) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_operator_and_norm_realization_parity`](../capabilities/preserve_operator_and_norm_realization_parity.md) — Operator-Class, Normalization & 1D-Affine Realization Parity** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Maintain consistent realized hidden-feature step scales, tensor-shape invariance, and operator stability across 2D Linear, 3D sequence tensors and Conv1d/attention operators, 4D Conv2d and strided ConvTranspose2d (stride-adjusted effective fan-in), residual BatchNorm/RMSNorm stacks, isomorphic 2D-Linear vs 3D 1x1-Conv1d and 4D 1x1-Conv2d twins, and elementwise 1D bias/normalization affine parameters.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1b: BatchNorm & Convolutional Operator Stability](../LAWS_HUB.md#law4_bn_conv)** — `Exercises` [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `discrete-images-8x8`, `localized-spatial-modes`, `conv2d-critic`

## Common Failure Mode

Convolutional generators frequently drop 1-2 corners or drift to a 3-corner equilibrium with blurry double blobs.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): BISPF reaches 3 corners and 28/32 clean pictures; the gate requires all 4 and at least 29/32. BCAP reaches 2 corners. A near miss or four passing checks is not a five-check sustained pass.

- *Recommended research focus:* Keep all four corners clean and sustained without breaking basic learning and identity preservation.

## Visual Schematic

![Target and protocol schematic for img_blobs4](assets/img_blobs4.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=32, z=8)"] --> G["Generator: 8x8 Conv2d Image Net"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: transfer_sustained (600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `600` steps |
| Batch Size | `32` |
| Particles / Latent Dim | `P=32` / `z_dim=8` |
| Sampling Law | `enumerated_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Assigned Views | `bcap_convolution_images` (T1 diagnostic), `clockfree_continuous` (T2 required), `discriminator_stability` (T2 required), `formulation_comparison` (T2 required), `host_profile_transfer` (T2 required), `quality_coverage` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `modes` | `>=` | `4` |
| `hq` | `>=` | `0.9` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/img_blobs4.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/img_blobs4.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/img_blobs4.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/recipe-prior-refactor/publication/media/bcap-pure-ordinary-img_blobs4.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/bispf-optimized/quality-media/img_blobs4.gif) |
| **E22** | `e22` | `BLOCKED` | img_blobs4: clean/live scoring has no declared policy-control evidence and served-sampling | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/img_blobs4.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/img_blobs4.gif) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["img_blobs4"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "img_blobs4")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/img_blobs4.json](../../../configs/forge/tasks/img_blobs4.json)
- Source code: [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/img_blobs4.json](../../../configs/forge/tasks/img_blobs4.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/img_blobs4.json](../../../configs/forge/task-documentation/img_blobs4.json)
- **Read-only Python AST source:** [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
