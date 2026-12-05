<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Sparse 12-Particle 270-Degree Arc Interpolation (`interp_sparse_arc`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`interpolate_smooth_curved_manifold`](../LAWS_HUB.md#cap-interpolate_smooth_curved_manifold) · **Exercises:** *(none)* |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `latent-interpolation` `zero-sigma-prior` `continuous-manifold` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (66-test active runnable denominator) |
| **Adapter / Domain** | `particle_interpolation` / `interp_sparse_arc` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `900` steps |

## What This Experiment Tests

Tests whether a generator paired with just 12 zero-sigma discrete particles on a 270-degree circular arc (R=2.0) maps unseen latent k-NN chords (t = 0.25, 0.5, 0.75) smoothly along the curved arc (>= 22/32 arc bins, interp_hq >= 0.80, midpoint_novelty >= 0.20) instead of snapping to endpoints or cutting chords across dead space.

> [!NOTE]
> **Protocol notes:** Tier-1 stretch task and Four Laws Adherence Law 1 anchor; zero-sigma ParticlePrior exception.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`interpolate_smooth_curved_manifold`](../LAWS_HUB.md#cap-interpolate_smooth_curved_manifold) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` ([Law 1.2 theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `latent-interpolation`, `zero-sigma-prior`, `continuous-manifold`

## Common Failure Mode

Discrete prototype atlases often act like piecewise-constant lookup tables (Voronoi snapping -> low novelty) or interpolate linearly across empty interior space (low interp_hq).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): No selected recipe sustains all five final live checks (`0/8` runnable, `e22` preflight `BLOCKED` by `live_sampling`). Selected `atlas-particle-normal-v4` meets every bound at step 600 (`endpoint_hq = 1.000`, `interp_hq = 0.9365`, `output_knn_interp_hq = 1.000`, `30/32` bins, `midpoint_novelty = 0.576`) and passes `3/5` terminal checks via its recipe-owned `normal_noise` (`0.0065`) prior manipulator, while `empf-v7` bends interior chords (`interp_hq = 0.8254`) with off-arc endpoints (`endpoint_hq = 0.6667 < 0.85`) and classical Adam families (`release07-gan-v3`, `r1r2`, `k3p`, `ka2`) place endpoints on the arc (`0.83-1.00`) but cut straight Euclidean secants across unseen chords (`interp_hq = 0.52-0.65`).

- *Recommended research focus:* Add a recipe-owned latent chord perturbation or local Jacobian smoothness regularizer and damp live-iterate oscillation on zero-sigma `ParticlePrior` without sacrificing counted Tier 1-3 passes.

## Visual Schematic

![Target and protocol schematic for interp_sparse_arc](assets/interp_sparse_arc.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=16, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> M["Unseen Latent k-NN Chords / Barycenters"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: interp_sparse_arc (900 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `900` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=16` / `z_dim=2` |
| Sampling Law | `enumerated_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=64, layers=2, out_dim=2, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `particle_interpolation_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `endpoint_hq` | `>=` | `0.85` |
| `interp_hq` | `>=` | `0.8` |
| `interp_arc_bins` | `>=` | `22` |
| `midpoint_novelty` | `>=` | `0.2` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **PASS** | recomputed interp_sparse_arc gates (5/5 terminal checks passed) | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/interp_sparse_arc.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **PASS** | recomputed interp_sparse_arc gates (5/5 terminal checks passed) | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/interp_sparse_arc.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **PASS** | recomputed interp_sparse_arc gates (5/5 terminal checks passed) | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/interp_sparse_arc.gif) |
| **RHBI** | `rhbi-v12` | **PASS** | recomputed interp_sparse_arc gates (5/5 terminal checks passed) | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/interp_sparse_arc.gif) |
| **Unified** | `unified-v17` | **PASS** | recomputed interp_sparse_arc gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v17/interp_sparse_arc.gif) |
| **Atlas** | `atlas-particle-normal-v4` | **FAIL** | failed interp_sparse_arc thresholds: endpoint_hq >= 0.85 | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/interp_sparse_arc.gif) |
| **Axiom** | `axiom-v6` | **FAIL** | failed interp_sparse_arc thresholds: interp_hq >= 0.8 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/interp_sparse_arc.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | failed interp_sparse_arc thresholds: endpoint_hq >= 0.85, interp_hq >= 0.8, interp_arc_bin | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/interp_sparse_arc.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | failed interp_sparse_arc thresholds: endpoint_hq >= 0.85, interp_hq >= 0.8, interp_arc_bin | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/interp_sparse_arc.gif) |
| **E22** | `e22` | `BLOCKED` | interp_sparse_arc: clean/live scoring has no declared policy-control evidence and served-s | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | **FAIL** | failed interp_sparse_arc thresholds: endpoint_hq >= 0.85, interp_hq >= 0.8, interp_arc_bin | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/interp_sparse_arc.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | failed interp_sparse_arc thresholds: interp_hq >= 0.8 | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/interp_sparse_arc.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | failed interp_sparse_arc thresholds: interp_hq >= 0.8 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/interp_sparse_arc.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.149` | 1.12 kJ (J-to-PASS) | all_pairs_interp_hq=0.2583, edge_count=29, endpoint_arc_bins=16, endpoint_hq=1 | [d1c05b29fa3d412696cc1262fb16f0c7.json](../technique-receipts/d1c05b29fa3d412696cc1262fb16f0c7.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.149` | 1.01 kJ (J-to-PASS) | all_pairs_interp_hq=0.2583, edge_count=29, endpoint_arc_bins=16, endpoint_hq=1 | [b6103811bd984e22ab88c41e8e68eb57.json](../technique-receipts/b6103811bd984e22ab88c41e8e68eb57.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 1.60 kJ (J-to-PASS) | all_pairs_interp_hq=0.275, edge_count=28, endpoint_arc_bins=15, endpoint_hq=0.9375 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 699 J (J-to-PASS) | all_pairs_interp_hq=0.2727, edge_count=23, endpoint_arc_bins=12, endpoint_hq=1 | [9d153996853845f6857a612a78c068e8.json](../technique-receipts/9d153996853845f6857a612a78c068e8.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 791 J (J-to-PASS) | all_pairs_interp_hq=0.2727, edge_count=23, endpoint_arc_bins=12, endpoint_hq=1 | [2cf9fb2d4e58433d9716dc985644f28a.json](../technique-receipts/2cf9fb2d4e58433d9716dc985644f28a.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `f359da9f` | **FAIL** | `-0.028` | 3.78 kJ | all_pairs_interp_hq=0.2667, edge_count=33, endpoint_arc_bins=14, endpoint_hq=0.875 | [d1fa127a2f504957b0d1e0d294ac5dbd.json](../technique-receipts/d1fa127a2f504957b0d1e0d294ac5dbd.json) |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `f14607ed` | **FAIL** | `-0.118` | 1.21 kJ | all_pairs_interp_hq=0.5583, edge_count=29, endpoint_arc_bins=14, endpoint_hq=0.9375 | [7cde3d83aadf4381b22b85606bd4e641.json](../technique-receipts/7cde3d83aadf4381b22b85606bd4e641.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `905f4e97` | **FAIL** | `-0.208` | 1.58 kJ | all_pairs_interp_hq=0.1583, edge_count=29, endpoint_arc_bins=15, endpoint_hq=0.9375 | [0e307501b32c43ada119be922f85cb30.json](../technique-receipts/0e307501b32c43ada119be922f85cb30.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **FAIL** | — | 6.87 kJ | all_pairs_interp_hq=0.2879, edge_count=24, endpoint_arc_bins=12, endpoint_hq=1 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **FAIL** | — | 1.73 kJ | all_pairs_interp_hq=0.1818, edge_count=22, endpoint_arc_bins=11, endpoint_hq=0.9167 | [5efe6f93cccd4ed085293595e1874a2e.json](../technique-receipts/5efe6f93cccd4ed085293595e1874a2e.json) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks interp_sparse_arc
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/interp_sparse_arc.json](../../../configs/forge/tasks/interp_sparse_arc.json)
- Source code: [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py)
- Source code: [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/interp_sparse_arc.json](../../../configs/forge/tasks/interp_sparse_arc.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/interp_sparse_arc.json](../../../configs/forge/task-documentation/interp_sparse_arc.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
