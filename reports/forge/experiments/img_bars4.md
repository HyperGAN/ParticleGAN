<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 8x8 Procedural Images: Four Bar Positions (`img_bars4`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) · [Law 2.1](../LAWS_HUB.md#law2_slope) · [Law 2.3](../LAWS_HUB.md#law2_deriv) |
| **Edge Cases** | `discrete-images-8x8` `conv2d-critic` `cross-valley-averaging` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `transfer_image` / `transfer_sustained` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `600` steps |

## What This Experiment Tests

Four discrete spatial bar locations (two vertical, two horizontal) on 8x8 grayscale images. Exposes cross-valley barycentric mode collapse on convolutional generators when batch/particle coupling is soft.

> [!NOTE]
> **Protocol notes:** Tier-2 held image task and Four Laws Adherence Law 2 anchor (600 updates).

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality](../LAWS_HUB.md#law1_chart)** ([Law 1.2 theory](../../../docs/four-laws.md#law-1--representational--chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** ([Law 2.1 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **[Law 2.3: Unbiased Mixed-Derivative Faithfulness](../LAWS_HUB.md#law2_deriv)** ([Law 2.3 theory](../../../docs/four-laws.md#law-2--potential-force--dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?
- **Edge-case tags:** `discrete-images-8x8`, `conv2d-critic`, `cross-valley-averaging`

## Common Failure Mode

Historically a major discriminator: BCAP, BISPF, EMPF-v8, and RHBI-v12 collapsed to 2/4 bars or blurry superpositions.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): BCAP and BISPF produce clean pictures but only 2 of 4 bars. Some transport recipes reach more bars but produce too many blurry pictures.

- *Recommended research focus:* Preserve all four clean bar modes while passing stripes and the acquisition tests with the same recipe.

## Visual Schematic

![Target and protocol schematic for img_bars4](assets/img_bars4.svg)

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
| Assigned Views | `bcap_convolution_images` (T1 diagnostic), `bispf_throughput_small` (T1 diagnostic), `clockfree_continuous` (T2 required), `discriminator_stability` (T2 required), `formulation_comparison` (T2 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T2 required), `quality_coverage` (T2 required) (+1 more) |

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
| **Unified** | `unified-v15` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v15/img_bars4.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/img_bars4.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/recipe-prior-refactor/publication/media/bcap-pure-ordinary-img_bars4.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/bispf-optimized/quality-media/img_bars4.gif) |
| **E22** | `e22` | `BLOCKED` | img_bars4: clean/live scoring has no declared policy-control evidence and served-sampling | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/img_bars4.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/img_bars4.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 4.23 kJ (J-to-PASS) | distribution_tv=0.03125, hq=1, mean_rmse=0.00432, modes=4 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `db04aaf2` | **PASS** | — | 1.03 kJ (J-to-PASS) | distribution_tv=0.03125, hq=1, mean_rmse=0.002752, modes=4 | [0de3c7ca57da412694bc55150f0aa998.json](../technique-receipts/0de3c7ca57da412694bc55150f0aa998.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 1.76 kJ (J-to-PASS) | distribution_tv=0, hq=1, mean_rmse=0.003014, modes=4 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 782 J (J-to-PASS) | distribution_tv=0.03125, hq=0.9688, mean_rmse=0.01112, modes=4 | [ea84abbf24794d968f6d15ceef17fa69.json](../technique-receipts/ea84abbf24794d968f6d15ceef17fa69.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 830 J (J-to-PASS) | distribution_tv=0.03125, hq=0.9688, mean_rmse=0.01112, modes=4 | [3159b1fdb28f441db591fdc7084f6610.json](../technique-receipts/3159b1fdb28f441db591fdc7084f6610.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 1.10 kJ (J-to-PASS) | distribution_tv=0.1562, hq=1, mean_rmse=0.002219, modes=4 | [8d394df38e194b47881430734c8b0ec8.json](../technique-receipts/8d394df38e194b47881430734c8b0ec8.json) |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `374eaedd` | **FAIL** | — | 644 J | distribution_tv=0.75, hq=0, mean_rmse=0.4841, modes=0 | [23761ed65f8b4774aa97f15c8285f486.json](../technique-receipts/23761ed65f8b4774aa97f15c8285f486.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `f9361991` | **FAIL** | — | 2.15 kJ | distribution_tv=0, hq=0.9375, mean_rmse=0.04377, modes=4 | [0d965e5d9fe34a56b7744514a9238772.json](../technique-receipts/0d965e5d9fe34a56b7744514a9238772.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **FAIL** | — | 1.04 kJ | distribution_tv=0.4688, hq=0.875, mean_rmse=0.06801, modes=2 | [1d8bb9de782d4665a7277804f56f3d90.json](../technique-receipts/1d8bb9de782d4665a7277804f56f3d90.json) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks img_bars4
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/img_bars4.json](../../../configs/forge/tasks/img_bars4.json)
- Source code: [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/img_bars4.json](../../../configs/forge/tasks/img_bars4.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/img_bars4.json](../../../configs/forge/task-documentation/img_bars4.json)
- **Read-only Python AST source:** [benchmarks/transfer_suite/image_tasks.py](../../../benchmarks/transfer_suite/image_tasks.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
