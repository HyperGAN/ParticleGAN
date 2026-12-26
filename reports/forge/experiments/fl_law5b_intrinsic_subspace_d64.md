<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance (`fl_law5b_intrinsic_subspace_d64`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.2](../LAWS_HUB.md#law3_metric) *(exercises)* |
| **Context only** | [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `intrinsic-subspace` `high-dimensional` `haar-rotated-64d` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `law5_probe` / `fl_law5b_intrinsic_subspace_d64` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Simplified standalone public-API Law 5B probe isolating d_amb >> d_int (32x ambient-to-intrinsic ratio): embeds a 4-mode 2D corner Gaussian (sigma_int=0.08) via a fixed Haar orthogonal rotation Q in O(64) into R^64 plus 62D isotropic orthogonal nuisance noise (sigma_nuis=0.05, RMS ~ 5x sigma_int), crossing legacy ambient dim > 16 cutoffs without Conv/ViT/orphan confounds.

> [!NOTE]
> **Protocol notes:** Stationary Tier-2 required Law 5B probe (1,000 updates, B=128, P=256, z_dim=8, MoG prior sigma=0.05, public GANTrainer, protocol seed 0, deterministic_orthogonal_ init, isolated RNGs, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`resolve_multiscale_and_intrinsic_subspace_metric`](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) — Intrinsic-Subspace & Multi-Scale Metric Identifiability** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Identify local component scales, width ratios, mass disparities, and rotated low-dimensional intrinsic signal subspaces embedded inside high-dimensional ambient nuisance coordinates (d_amb >> d_int) without W_1-ray scale ambiguity or ambient-dimension concentration decay.

## Laws & Edge Cases Targeted

- **[Law 3.2: Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability](../LAWS_HUB.md#law3_metric)** — `Exercises` [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `intrinsic-subspace`, `high-dimensional`, `haar-rotated-64d`

## Common Failure Mode

Coordinate-aligned regularizers, ambient L2 concentration, or hardcoded dim > 16 cutoffs collapse intrinsic 2D modes, distort mode masses, or collapse/explode the 62D orthogonal nuisance floor.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Coordinate-aligned regularizers, ambient L2 concentration, or hardcoded dim > 16 cutoffs collapse intrinsic 2D modes, distort mode masses, or collapse/explode the 62D orthogonal nuisance floor.

- *Recommended research focus:* Close the remaining numerical gate failures on fl_law5b_intrinsic_subspace_d64 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for fl_law5b_intrinsic_subspace_d64](assets/fl_law5b_intrinsic_subspace_d64.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=256, z=8)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law5b_intrinsic_subspace_d64 (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=8` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=64, in_dim=64, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `4` |
| `intrinsic_hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.14` |
| `intrinsic_sw1` | `<=` | `0.2` |
| `nuisance_rms_ratio` | `>=` | `0.5` |
| `nuisance_rms_ratio` | `<=` | `1.6` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law5b_intrinsic_subspace_d64.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law5b_intrinsic_subspace_d64.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law5b_intrinsic_subspace_d64.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | law5_probe task fl_law5b_intrinsic_subspace_d64 requires effective mog(sigma=0.05) | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **E22** | `e22` | `BLOCKED` | fl_law5b_intrinsic_subspace_d64: clean/live scoring has no declared policy-control evidenc | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/fl_law5b_intrinsic_subspace_d64.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/fl_law5b_intrinsic_subspace_d64.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/fl_law5b_intrinsic_subspace_d64.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.153` | 1.84 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, intrinsic_hq=0.9834, intrinsic_sw1=0.1171 | [8bb3736ba2a34437a78c652fbada4cd0.json](../technique-receipts/8bb3736ba2a34437a78c652fbada4cd0.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.153` | 1.69 kJ (J-to-PASS) | final_min_margin=0.1569, finite_fraction=1, intrinsic_hq=0.9834, intrinsic_sw1=0.1171 | [907660c2e1da4ed391d6b093ab0c2bbc.json](../technique-receipts/907660c2e1da4ed391d6b093ab0c2bbc.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.140` | 1.42 kJ (J-to-PASS) | final_min_margin=0.142, finite_fraction=1, intrinsic_hq=0.9707, intrinsic_sw1=0.1001 | [14b220346d174d3fa23ef0d0bac352cb.json](../technique-receipts/14b220346d174d3fa23ef0d0bac352cb.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.137` | 1.82 kJ (J-to-PASS) | final_min_margin=0.1374, finite_fraction=1, intrinsic_hq=0.9668, intrinsic_sw1=0.1044 | [f2aa025258d845eda06ac679377cddef.json](../technique-receipts/f2aa025258d845eda06ac679377cddef.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.125` | 851 J (J-to-PASS) | final_min_margin=0.1248, finite_fraction=1, intrinsic_hq=0.9561, intrinsic_sw1=0.04411 | [239dbf49a2aa41f5bd268b0d1f911901.json](../technique-receipts/239dbf49a2aa41f5bd268b0d1f911901.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.067` | 719 J (J-to-PASS) | final_min_margin=0.1207, finite_fraction=1, intrinsic_hq=0.9526, intrinsic_sw1=0.08017 | [e79cc52608504a2db0c92db48e1272e5.json](../technique-receipts/e79cc52608504a2db0c92db48e1272e5.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.066` | 1.08 kJ (J-to-PASS) | final_min_margin=0.134, finite_fraction=1, intrinsic_hq=0.9639, intrinsic_sw1=0.07464 | [7d092fd24df44516b76fe6823c340d87.json](../technique-receipts/7d092fd24df44516b76fe6823c340d87.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.026` | 1.41 kJ (J-to-PASS) | final_min_margin=0.1121, finite_fraction=1, intrinsic_hq=0.9453, intrinsic_sw1=0.0837 | [d35bfcbb631a461ba035be7655019bf5.json](../technique-receipts/d35bfcbb631a461ba035be7655019bf5.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.026` | 1.48 kJ (J-to-PASS) | final_min_margin=0.1121, finite_fraction=1, intrinsic_hq=0.9453, intrinsic_sw1=0.0837 | [3d61526df63641978a70d67cf5b9eb35.json](../technique-receipts/3d61526df63641978a70d67cf5b9eb35.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.026` | 1.28 kJ (J-to-PASS) | final_min_margin=0.1121, finite_fraction=1, intrinsic_hq=0.9453, intrinsic_sw1=0.0837 | [17a1b90b40a94cd5aca79fe9624d2c54.json](../technique-receipts/17a1b90b40a94cd5aca79fe9624d2c54.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `965fc8f0` | **PASS** | — | 1.45 kJ (J-to-PASS) | finite_fraction=1, intrinsic_hq=0.9282, intrinsic_sw1=0.1441, mass_tv=0.04932 | [1c2926e53e194eae87289ad8e422948c.json](../technique-receipts/1c2926e53e194eae87289ad8e422948c.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `e9b4ef6a` | **PASS** | — | 462 J (J-to-PASS) | finite_fraction=1, intrinsic_hq=1, intrinsic_sw1=0.08031, mass_tv=0.04541 | [f458f9fc20cd4b5ea50689d066110d3b.json](../technique-receipts/f458f9fc20cd4b5ea50689d066110d3b.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `901ea8f3` | **FAIL** | — | 1.63 kJ | finite_fraction=1, intrinsic_hq=0.4814, intrinsic_sw1=0.3203, mass_tv=0.0708 | [a748bcba862b419199dd744aa4740571.json](../technique-receipts/a748bcba862b419199dd744aa4740571.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `ab69cbd5` | **FAIL** | — | 1.89 kJ | finite_fraction=1, intrinsic_hq=0.6313, intrinsic_sw1=0.2717, mass_tv=0.0625 | [a7258b56ee6b4e5eb0b29d5c48d093c1.json](../technique-receipts/a7258b56ee6b4e5eb0b29d5c48d093c1.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `08c3d754` | **FAIL** | — | 832 J | finite_fraction=1, intrinsic_hq=0.7231, intrinsic_sw1=0.9987, mass_tv=0.4214 | [e13b04c76e0c420e91a6aad0fd64bcc0.json](../technique-receipts/e13b04c76e0c420e91a6aad0fd64bcc0.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `2dfa4d81` | **FAIL** | — | 891 J | finite_fraction=1, intrinsic_hq=0.7705, intrinsic_sw1=0.9051, mass_tv=0.3789 | [122eca0d7c3c43ccb056a24da259fa96.json](../technique-receipts/122eca0d7c3c43ccb056a24da259fa96.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `ae60fe82` | **FAIL** | — | 677 J | finite_fraction=1, intrinsic_hq=0.9692, intrinsic_sw1=0.2448, mass_tv=0.1084 | [fdaecf2884404f619284b770fe80b107.json](../technique-receipts/fdaecf2884404f619284b770fe80b107.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `6dcc6e50` | **FAIL** | — | 2.34 kJ | finite_fraction=1, intrinsic_hq=0.5488, intrinsic_sw1=0.2427, mass_tv=0.06885 | [ab85d6bb6e8145b6a1e2df01dcca59ae.json](../technique-receipts/ab85d6bb6e8145b6a1e2df01dcca59ae.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **FAIL** | — | 3.05 kJ | finite_fraction=1, intrinsic_hq=0.7134, intrinsic_sw1=0.1743, mass_tv=0.02539 | [da575eeb8d934ba4841739b8263f51d1.json](../technique-receipts/da575eeb8d934ba4841739b8263f51d1.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law5b_intrinsic_subspace_d64"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law5b_intrinsic_subspace_d64")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json)
- Source code: [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py)
- Source code: [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law5b_intrinsic_subspace_d64.json](../../../configs/forge/task-documentation/fl_law5b_intrinsic_subspace_d64.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_law5.py](../../../benchmarks/toy_audit/api_law5.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`, `EXPERIMENT_DOC`)
- **Read-only Python AST source:** [experiments/forge/law5_adapter.py](../../../experiments/forge/law5_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
