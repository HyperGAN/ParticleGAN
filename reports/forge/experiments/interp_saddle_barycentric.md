<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 3D Non-Harmonic Saddle Sheet Barycentric Interpolation (`interp_saddle_barycentric`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* |
| **Context only** | [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* |
| **Edge Cases** | `latent-interpolation` `3d-curved-surface` `zero-sigma-prior` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `particle_interpolation` / `interp_saddle_barycentric` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Scores unseen latent triangle barycenters from 32 zero-sigma particles by their height on the saddle surface, their novelty and their spatial coverage.

> [!NOTE]
> **Protocol notes:** Tier-2 required in discriminator_stability with 32 zero-sigma particles.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `latent-interpolation`, `3d-curved-surface`, `zero-sigma-prior`

## Common Failure Mode

Linear output-space averages can leave the saddle. A reflected barycenter can lie on the saddle far from its own triangle and still pass.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): No selected recipe sustains all five final live checks (`0/8` runnable, `e22` preflight `BLOCKED`). `atlas-particle-normal-v4` passes `3/5` final checks and all step-800 bounds (`barycenter_surface_mae = 0.0552`, `barycenter_hq = 0.8701`, `16/16` xy bins), `release07-gan-v3` passes the final `2/5` checks (`barycenter_surface_mae = 0.0587`, `barycenter_hq = 0.8056`), and `ka2` (`barycenter_hq = 0.7639`), `bispf` (`0.7286`), and `k3p` (`0.6974`) satisfy `barycenter_surface_mae <= 0.09` while falling just short on `barycenter_hq >= 0.78`.

- *Recommended research focus:* Stabilize late-step live-iterate fluctuations and test recipe-owned 2D simplex interior supervision so `atlas` and `release07-gan-v3` hold `barycenter_hq >= 0.78` across all five terminal checks.

## Visual Schematic

![Target and protocol schematic for interp_saddle_barycentric](assets/interp_saddle_barycentric.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=32, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> M["Unseen Latent k-NN Chords / Barycenters"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: interp_saddle_barycentric (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=32` / `z_dim=2` |
| Sampling Law | `enumerated_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=64, layers=2, out_dim=3, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic), `particle_interpolation_stretch` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `endpoint_surface_mae` | `<=` | `0.08` |
| `barycenter_surface_mae` | `<=` | `0.09` |
| `barycenter_hq` | `>=` | `0.72` |
| `xy_bins_covered` | `>=` | `12` |
| `barycenter_novelty` | `>=` | `0.18` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed barycenter_surface_mae <= 0.09, barycenter_hq >= 0.72 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/interp_saddle_barycentric.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed interp_saddle_barycentric gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/interp_saddle_barycentric.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed endpoint_surface_mae <= 0.08, barycenter_surface_mae <= 0.09, barycenter_hq >= 0.72 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/interp_saddle_barycentric.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **E22** | `e22` | `BLOCKED` | interp_saddle_barycentric: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/interp_saddle_barycentric.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.120` | 1.21 kJ (J-to-PASS) | barycenter_hq=0.8065, barycenter_novelty=0.5151, barycenter_surface_mae=0.06583, edge_midpoint_surface_mae=0.05742 | [3ba793f8570c465bab553b2e4aa42ba0.json](../technique-receipts/3ba793f8570c465bab553b2e4aa42ba0.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.120` | 1.05 kJ (J-to-PASS) | barycenter_hq=0.8065, barycenter_novelty=0.5151, barycenter_surface_mae=0.06583, edge_midpoint_surface_mae=0.05742 | [38bf5e09b23d46f7811bff6d3f4decf6.json](../technique-receipts/38bf5e09b23d46f7811bff6d3f4decf6.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.102` | 971 J (J-to-PASS) | barycenter_hq=0.8043, barycenter_novelty=0.6112, barycenter_surface_mae=0.06275, edge_midpoint_surface_mae=0.04991 | [555cd333d4ca4e9db99eaf1e75567c88.json](../technique-receipts/555cd333d4ca4e9db99eaf1e75567c88.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.102` | 990 J (J-to-PASS) | barycenter_hq=0.8043, barycenter_novelty=0.6112, barycenter_surface_mae=0.06275, edge_midpoint_surface_mae=0.04991 | [aa34b5178cea4841b9ba182fc0f99459.json](../technique-receipts/aa34b5178cea4841b9ba182fc0f99459.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.102` | 910 J (J-to-PASS) | barycenter_hq=0.8043, barycenter_novelty=0.6112, barycenter_surface_mae=0.06275, edge_midpoint_surface_mae=0.04991 | [22c5e546f073465db17878f0a3b52aa5.json](../technique-receipts/22c5e546f073465db17878f0a3b52aa5.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.029` | 3.83 kJ | barycenter_hq=0.7125, barycenter_novelty=0.5516, barycenter_surface_mae=0.07338, edge_midpoint_surface_mae=0.06419 | [08e99b8a8f53411c93794415b9c04c3c.json](../technique-receipts/08e99b8a8f53411c93794415b9c04c3c.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.066` | 4.15 kJ | barycenter_hq=0.7667, barycenter_novelty=0.7984, barycenter_surface_mae=0.08857, edge_midpoint_surface_mae=0.06244 | [e6754f955fc549fabbe5ce2919adee06.json](../technique-receipts/e6754f955fc549fabbe5ce2919adee06.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.876` | 1.61 kJ | barycenter_hq=0.4947, barycenter_novelty=0.6485, barycenter_surface_mae=0.1546, edge_midpoint_surface_mae=0.1139 | [09aec326a08c40aea0a8fe9669e4d504.json](../technique-receipts/09aec326a08c40aea0a8fe9669e4d504.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **FAIL** | — | 18.63 kJ | barycenter_hq=0.7639, barycenter_novelty=0.5804, barycenter_surface_mae=0.0694, edge_midpoint_surface_mae=0.06456 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | — | 7.96 kJ | barycenter_hq=0.7553, barycenter_novelty=0.542, barycenter_surface_mae=0.07243, edge_midpoint_surface_mae=0.06318 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **FAIL** | — | 2.23 kJ | barycenter_hq=0.6522, barycenter_novelty=0.6344, barycenter_surface_mae=0.082, edge_midpoint_surface_mae=0.07357 | [dccbfd61d443451ca06efb1811dd1a3d.json](../technique-receipts/dccbfd61d443451ca06efb1811dd1a3d.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **FAIL** | — | 2.09 kJ | barycenter_hq=0.5342, barycenter_novelty=0.4962, barycenter_surface_mae=0.09831, edge_midpoint_surface_mae=0.07997 | [1984d5e0c189497e84715b7ff5c865b9.json](../technique-receipts/1984d5e0c189497e84715b7ff5c865b9.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **FAIL** | — | 2.53 kJ | barycenter_hq=0.6522, barycenter_novelty=0.6344, barycenter_surface_mae=0.082, edge_midpoint_surface_mae=0.07357 | [3ed326624a084e8cb932acfb464aa37a.json](../technique-receipts/3ed326624a084e8cb932acfb464aa37a.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | — | 3.73 kJ | barycenter_hq=0.7019, barycenter_novelty=0.5423, barycenter_surface_mae=0.07211, edge_midpoint_surface_mae=0.06951 | [333dfb95d4504158b601c9bd678c7c96.json](../technique-receipts/333dfb95d4504158b601c9bd678c7c96.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../particle-interpolation-stretch/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["interp_saddle_barycentric"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/interp_saddle_barycentric.json](../../../configs/forge/tasks/interp_saddle_barycentric.json)
- Source code: [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py)
- Source code: [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/interp_saddle_barycentric.json](../../../configs/forge/tasks/interp_saddle_barycentric.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/interp_saddle_barycentric.json](../../../configs/forge/task-documentation/interp_saddle_barycentric.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_interpolation.py](../../../benchmarks/toy_audit/api_interpolation.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/interpolation.py](../../../experiments/forge/interpolation.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
