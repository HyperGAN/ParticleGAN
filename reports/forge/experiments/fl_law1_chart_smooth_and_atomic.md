<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook (`fl_law1_chart_smooth_and_atomic`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Direct tests** | [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) |
| **Context only** | [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) · [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `zero-sigma-particle-cloud` `curved-manifold-chords` `noisy-atomic-codebook` `chart-duality` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law1_chart_smooth_and_atomic` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `900` steps |

## What This Experiment Tests

Audited tri-arm probe testing Law 1.2 discrete-continuous chart duality simultaneously: Arm A places 12 zero-sigma ParticlePrior codes on a 270-degree curved circular arc and probes unseen k=3 undirected k-NN latent chord midpoints (tol=0.18, bins>=22/32, novelty>=0.20, matching interp_sparse_arc), Arm B tests a 16-atom 4x4 hexagonal codebook (sigma/Delta=0.03), and Arm C evaluates 32 zero-sigma codes on a curved 3D saddle sheet via unseen k-NN triangle barycenters (saddle_bary_hq>=0.72).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 900 updates, tri-arm Arm A 12-code arc + Arm B MoG hex codebook + Arm C 32-code 3D saddle).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`resolve_noisy_discrete_atomic_support`](../capabilities/resolve_noisy_discrete_atomic_support.md) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
  Declared gate metrics include `noisy_atom_recall`, `noisy_mass_tv`.

### Exercises (Contextual)

- **[`preserve_codebook_recovery_across_noise_scales`](../capabilities/preserve_codebook_recovery_across_noise_scales.md) — Codebook Recovery Across Noise Scales** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Preserve codebook coverage and mass fidelity as observation noise increases from zero through small positive fractions of the inter-atom separation on the same target codebook.
- **[`interpolate_smooth_curved_manifold`](../capabilities/interpolate_smooth_curved_manifold.md) — Smooth Curved-Manifold Tangent & Barycentric Interpolation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Maintain smooth tangent-chart and barycentric interpolation along connected curved manifolds and continuous spatial shifts without straight off-manifold chord ghosts or discrete granularity jumps.

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) · `Exercises` [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `zero-sigma-particle-cloud`, `curved-manifold-chords`, `noisy-atomic-codebook`, `chart-duality`

## Common Failure Mode

Endpoint snapping loses midpoint novelty, flat saddle interpolants can miss the surface, and diffuse hexagonal outputs can lose atom recall. Reassigning interiors among distant arc chords preserves all pooled geometry metrics.

## Visual Schematic

![Target and protocol schematic for fl_law1_chart_smooth_and_atomic](assets/fl_law1_chart_smooth_and_atomic.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=12, z=2)"] --> G["Generator: 3L MLP (h=64)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law1_chart_smooth_and_atomic (900 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `900` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=12` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=tri_arm_arc12_saddle3d_hex16_mlp, hidden=64, layers=3, out_dim=2, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `endpoint_hq` | `>=` | `0.85` |
| `interp_hq` | `>=` | `0.8` |
| `interp_arc_bins` | `>=` | `22` |
| `midpoint_novelty` | `>=` | `0.2` |
| `saddle_bary_hq` | `>=` | `0.72` |
| `noisy_atom_recall` | `>=` | `0.94` |
| `noisy_mass_tv` | `<=` | `0.14` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_chart_smooth_and_atomic) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law1_chart_smooth_and_atomic.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.064` | 5.81 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=31 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.033` | 2.91 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=30 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.014` | 2.84 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=30 | [297fd98c4186403087a2638751a49638.json](../technique-receipts/297fd98c4186403087a2638751a49638.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.134` | 7.71 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [08b495edb61b455b92ef7a8cf8480b25.json](../technique-receipts/08b495edb61b455b92ef7a8cf8480b25.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.134` | 7.08 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [2d039843c04d41b481cb7986b7a9a2a4.json](../technique-receipts/2d039843c04d41b481cb7986b7a9a2a4.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.134` | 7.27 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [4bfe62e6f5dc48ae92c6df610eb71e9c.json](../technique-receipts/4bfe62e6f5dc48ae92c6df610eb71e9c.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.268` | 9.12 kJ | endpoint_hq=1, final_min_margin=-0.09488, finite_fraction=1, interp_arc_bins=30 | [29d2654ee135447cbc088a03c5614242.json](../technique-receipts/29d2654ee135447cbc088a03c5614242.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.064` | 4.99 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=31 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.064` | 5.81 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=31 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.042` | 9.41 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=29 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.014` | 2.84 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=30 | [297fd98c4186403087a2638751a49638.json](../technique-receipts/297fd98c4186403087a2638751a49638.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.106` | 5.18 kJ | endpoint_hq=1, final_min_margin=0.002291, finite_fraction=1, interp_arc_bins=30 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.134` | 7.71 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [08b495edb61b455b92ef7a8cf8480b25.json](../technique-receipts/08b495edb61b455b92ef7a8cf8480b25.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.134` | 7.08 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [2d039843c04d41b481cb7986b7a9a2a4.json](../technique-receipts/2d039843c04d41b481cb7986b7a9a2a4.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.134` | 7.27 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [4bfe62e6f5dc48ae92c6df610eb71e9c.json](../technique-receipts/4bfe62e6f5dc48ae92c6df610eb71e9c.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.268` | 9.12 kJ | endpoint_hq=1, final_min_margin=-0.09488, finite_fraction=1, interp_arc_bins=30 | [29d2654ee135447cbc088a03c5614242.json](../technique-receipts/29d2654ee135447cbc088a03c5614242.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-0.367` | 15.94 kJ | endpoint_hq=1, final_min_margin=-0.3671, finite_fraction=1, interp_arc_bins=30 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.564` | 6.17 kJ | endpoint_hq=1, final_min_margin=-0.2266, finite_fraction=1, interp_arc_bins=28 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.014` | 2.84 kJ (J-to-PASS) | endpoint_hq=1, final_min_margin=0.06383, finite_fraction=1, interp_arc_bins=30 | [297fd98c4186403087a2638751a49638.json](../technique-receipts/297fd98c4186403087a2638751a49638.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.134` | 7.71 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [08b495edb61b455b92ef7a8cf8480b25.json](../technique-receipts/08b495edb61b455b92ef7a8cf8480b25.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.134` | 7.08 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [2d039843c04d41b481cb7986b7a9a2a4.json](../technique-receipts/2d039843c04d41b481cb7986b7a9a2a4.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.134` | 7.27 kJ | endpoint_hq=1, final_min_margin=-0.1338, finite_fraction=1, interp_arc_bins=30 | [4bfe62e6f5dc48ae92c6df610eb71e9c.json](../technique-receipts/4bfe62e6f5dc48ae92c6df610eb71e9c.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.268` | 9.12 kJ | endpoint_hq=1, final_min_margin=-0.09488, finite_fraction=1, interp_arc_bins=30 | [29d2654ee135447cbc088a03c5614242.json](../technique-receipts/29d2654ee135447cbc088a03c5614242.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law1_chart_smooth_and_atomic"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v3 --all-tiers | jq '.tasks[] | select(.task == "fl_law1_chart_smooth_and_atomic")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law1_chart_smooth_and_atomic.json](../../../configs/forge/task-documentation/fl_law1_chart_smooth_and_atomic.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
