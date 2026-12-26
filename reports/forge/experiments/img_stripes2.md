<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 8x8 Procedural Images: Horizontal vs Vertical Stripes (`img_stripes2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) *(exercises)* |
| **Context only** | [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `discrete-images-8x8` `conv2d-critic` `finite-prior-enumeration` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `transfer_image` / `transfer_sustained` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Smallest convolutional image transfer test: learn both 8x8 stripe orientations (horizontal and vertical) using a 32-particle prior with exact finite-prior enumeration (2/2 modes, hq >= 0.90).

> [!NOTE]
> **Protocol notes:** Tier-2 required image task and Four Laws Adherence Law 2 anchor (600 updates).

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
- **Edge-case tags:** `discrete-images-8x8`, `conv2d-critic`, `finite-prior-enumeration`

## Common Failure Mode

Unregularized Conv2d critics or cross-valley barycentric averaging produce blurry '+' cross hybrids instead of crisp stripes.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Unregularized Conv2d critics or cross-valley barycentric averaging produce blurry '+' cross hybrids instead of crisp stripes.

- *Recommended research focus:* Close the remaining numerical gate failures on img_stripes2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for img_stripes2](assets/img_stripes2.svg)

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
| Assigned Views | `bcap_convolution_images` (T1 diagnostic), `bispf_throughput_small` (T1 diagnostic), `clockfree_continuous` (T1 required), `discriminator_stability` (T1 required), `formulation_comparison` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T1 required), `quality_coverage` (T1 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `modes` | `>=` | `2` |
| `hq` | `>=` | `0.9` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | **PASS** | recomputed complete live curve and terminal suffix | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/img_stripes2.gif) |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/img_stripes2.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **PASS** | recomputed complete live curve and terminal suffix | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/img_stripes2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **PASS** | recomputed complete live curve and terminal suffix | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/img_stripes2.gif) |
| **EMPF** | `empf-v8` | **PASS** | recomputed complete live curve and terminal suffix | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/img_stripes2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/img_stripes2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **PASS** | recomputed complete live curve and terminal suffix | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/img_stripes2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **PASS** | recomputed complete live curve and terminal suffix | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/img_stripes2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **PASS** | recomputed complete live curve and terminal suffix | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/img_stripes2.gif) |
| **RHBI** | `rhbi-v12` | **PASS** | recomputed complete live curve and terminal suffix | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/img_stripes2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/img_stripes2.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/img_stripes2.gif) |
| **E22** | `e22` | `BLOCKED` | img_stripes2: clean/live scoring has no declared policy-control evidence and served-sampli | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `f14607ed` | **PASS** | — | 385 J (J-to-PASS) | distribution_tv=0, hq=1, mean_rmse=0.006249, modes=2 | [8a554fc542bb4f8db43debbe9ff50719.json](../technique-receipts/8a554fc542bb4f8db43debbe9ff50719.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 2.92 kJ (J-to-PASS) | distribution_tv=0.2188, hq=1, mean_rmse=0.002747, modes=2 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **PASS** | — | 912 J (J-to-PASS) | distribution_tv=0.0625, hq=1, mean_rmse=0.002981, modes=2 | [cc74d354ce3349aebc6fb40ccee3bca7.json](../technique-receipts/cc74d354ce3349aebc6fb40ccee3bca7.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 2.21 kJ (J-to-PASS) | distribution_tv=0, hq=1, mean_rmse=0.0028, modes=2 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 887 J (J-to-PASS) | distribution_tv=0.0625, hq=1, mean_rmse=0.002811, modes=2 | [8668022fbc2f471aaa84a1bf07c3fcb0.json](../technique-receipts/8668022fbc2f471aaa84a1bf07c3fcb0.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7c868f9e` | **PASS** | — | 300 J (J-to-PASS) | distribution_tv=0.1875, hq=1, mean_rmse=0.003463, modes=2 | [263b448be20548c995cd09374d46653a.json](../technique-receipts/263b448be20548c995cd09374d46653a.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 846 J (J-to-PASS) | distribution_tv=0.0625, hq=1, mean_rmse=0.002811, modes=2 | [858fda28326f41548a096797ef608359.json](../technique-receipts/858fda28326f41548a096797ef608359.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 1.07 kJ (J-to-PASS) | distribution_tv=0.03125, hq=1, mean_rmse=0.004179, modes=2 | [0724c78cc6d14d5781d1af5288b42247.json](../technique-receipts/0724c78cc6d14d5781d1af5288b42247.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 883 J (J-to-PASS) | distribution_tv=0.09375, hq=1, mean_rmse=0.002779, modes=2 | [4784d8f7a66e418ea672dcd13229872d.json](../technique-receipts/4784d8f7a66e418ea672dcd13229872d.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 558 J (J-to-PASS) | distribution_tv=0.0625, hq=1, mean_rmse=0.00417, modes=2 | [0bf1e7d6e2884623852af9fa3244c7f3.json](../technique-receipts/0bf1e7d6e2884623852af9fa3244c7f3.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 623 J (J-to-PASS) | distribution_tv=0.09375, hq=1, mean_rmse=0.00414, modes=2 | [d62ed0d832854039870e6f9019ef67e1.json](../technique-receipts/d62ed0d832854039870e6f9019ef67e1.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 544 J (J-to-PASS) | distribution_tv=0.09375, hq=1, mean_rmse=0.004187, modes=2 | [d3dc1583ea204800a140b112d309d032.json](../technique-receipts/d3dc1583ea204800a140b112d309d032.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["img_stripes2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "img_stripes2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/img_stripes2.json](../../../configs/forge/tasks/img_stripes2.json)
- Source code: [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/img_stripes2.json](../../../configs/forge/tasks/img_stripes2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/img_stripes2.json](../../../configs/forge/task-documentation/img_stripes2.json)
- **Read-only Python AST source:** [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
