<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook (`fl_law1_chart_smooth_and_atomic`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.2](../LAWS_HUB.md#law1_chart) |
| **Edge Cases** | `zero-sigma-particle-cloud` `curved-manifold-chords` `noisy-atomic-codebook` `chart-duality` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law1_chart_smooth_and_atomic` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `900` steps |

## What This Experiment Tests

Audited tri-arm probe testing Law 1.2 discrete-continuous chart duality simultaneously: Arm A places 12 zero-sigma ParticlePrior codes on a 270-degree curved circular arc and probes unseen k=3 undirected k-NN latent chord midpoints (tol=0.18, bins>=22/32, novelty>=0.20, matching interp_sparse_arc), Arm B tests a 16-atom 4x4 hexagonal codebook (sigma/Delta=0.03), and Arm C evaluates 32 zero-sigma codes on a curved 3D saddle sheet via unseen k-NN triangle barycenters (saddle_bary_hq>=0.72).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 900 updates, tri-arm Arm A 12-code arc + Arm B MoG hex codebook + Arm C 32-code 3D saddle).

## Laws & Edge Cases Targeted

- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** ([Law 1.2 theory](../../../docs/four-laws.md#law-1--representational--chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `zero-sigma-particle-cloud`, `curved-manifold-chords`, `noisy-atomic-codebook`, `chart-duality`

## Common Failure Mode

Hard discrete-atomic chart rules snap curved manifolds into Voronoi islands (killing midpoint_novelty and interp_arc_bins), whereas overly smooth barycentric interpolation smears discrete codebook atoms across inter-atom voids (collapsing noisy_atom_recall and inflating noisy_mass_tv).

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
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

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

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law1_chart_smooth_and_atomic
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
