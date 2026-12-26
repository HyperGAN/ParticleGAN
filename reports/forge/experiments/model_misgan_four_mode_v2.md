<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult) (`model_misgan_four_mode_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 3.1](../LAWS_HUB.md#law3_obs) *(exercises)* · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) · [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `masked-observation` `neural-imputer` `8d-subspace` `recipe-owned-prior-lr` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `public_api_misgan_v2` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

Explicit v2 cohort of the compact public-API 3-pair MisGAN benchmark on 4-mode 8D Hadamard block-masked data: identical target, masks, architectures, and 12 numerical gates as model_misgan_four_mode, executing each candidate recipe's own declared prior_lr_mult without Forge's legacy 0.02 host clamp.

> [!NOTE]
> **Protocol notes:** Research diagnostic model-mode MisGAN v2 task (4 modes on 8D Hadamard subspace; prior_lr_policy='recipe_owned'; preserves model_misgan_four_mode and api_model_misgan.py byte-for-byte).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`deconfound_conditional_fiber_and_tails`](../capabilities/deconfound_conditional_fiber_and_tails.md) — Conditional Fiber & Outer-Tail Deconfounding** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover conditional distributions P(Y | c) across overlapping classes, drifting continuous contexts, multi-step denoising chains, and sparse outer-quantile strata (alpha * B / T <= 1) without base-manifold mean-drift variance confounding or tail leverage starvation.
- **[`recover_partially_observed_distribution`](../capabilities/recover_partially_observed_distribution.md) — Partial & Masked Observation Distribution Recovery** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Recover the complete uncorrupted target distribution from randomly masked, block-dropped, or partially observed finite batches (with independent masks M_1 perp M_2) without scale-erasing normalization distortion or independent-mask shrinkage toward p * E[Y].

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 3.1: Partial & Corrupted Observation Injectivity](../LAWS_HUB.md#law3_obs)** — `Exercises` [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** — `Exercises` [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `masked-observation`, `neural-imputer`, `8d-subspace`, `recipe-owned-prior-lr`

## Common Failure Mode

An imputer can collapse to one branch or overwrite observed entries. Complete-mode centroids and two-atom conditional draws retain enough spread between modes to pass despite losing within-mode variation.

## Visual Schematic

![Target and protocol schematic for model_misgan_four_mode_v2](assets/model_misgan_four_mode_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    Obs["Incomplete 8D Data (x * m, m)"] --> Dx["Data Critic D_x (detached m)"]
    Obs --> Dm["Mask Critic D_m"]
    P["Prior: mog (sigma=0.025, P=64, z=2)"] --> Gx["Data Generator G_x"]
    Gm["Mask Generator G_m"] --> Dm
    Gx --> Dx
    Obs --> Gi["Neural Imputer G_i(x*m, m, z_i)"]
    Gi --> Di["Imputer Critic D_i"]
    Di --> Gate["Gate: transfer_sustained (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=64` / `z_dim=2` |
| Sampling Law | `task_model_kernel_and_posterior_without_serving_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `modes` | `>=` | `4` |
| `hq` | `>=` | `0.9` |
| `mass_tv` | `<=` | `0.1` |
| `off_plane` | `<=` | `0.04` |
| `mask_tv` | `<=` | `0.05` |
| `imputer_observed_error` | `<=` | `1e-06` |
| `imputer_accuracy` | `>=` | `0.94` |
| `ambiguous_hq` | `>=` | `0.9` |
| `ambiguous_mass_tv` | `<=` | `0.12` |
| `ambiguous_query_coverage` | `>=` | `0.9` |
| `ambiguous_std_ratio` | `>=` | `0.7` |
| `ambiguous_std_ratio` | `<=` | `1.3` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |
| **Unified** | `unified-v22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/model_misgan_four_mode_v2.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | — | 11.73 kJ | ambiguous_hq=0.9153, ambiguous_mass_tv=0.08813, ambiguous_query_coverage=1, ambiguous_std_ratio=0.9348 | [a9d1a17866384b268800769920ccc045.json](../technique-receipts/a9d1a17866384b268800769920ccc045.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **FAIL** | — | 15.83 kJ | ambiguous_hq=0.9592, ambiguous_mass_tv=0.1299, ambiguous_query_coverage=1, ambiguous_std_ratio=0.9311 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | — | 11.98 kJ | ambiguous_hq=0.9229, ambiguous_mass_tv=0.08398, ambiguous_query_coverage=1, ambiguous_std_ratio=0.9529 | [39f3f672b9114c8fadcec08cc465687d.json](../technique-receipts/39f3f672b9114c8fadcec08cc465687d.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **FAIL** | — | 10.81 kJ | ambiguous_hq=0.9465, ambiguous_mass_tv=0.2151, ambiguous_query_coverage=1, ambiguous_std_ratio=0.872 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | — | 10.34 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [bb575cdbbbff4f1bb1e936198e443f51.json](../technique-receipts/bb575cdbbbff4f1bb1e936198e443f51.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | — | 8.58 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [2ba8e765045b41e288c4e481f71a8294.json](../technique-receipts/2ba8e765045b41e288c4e481f71a8294.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | — | 9.03 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [a1d94172cf4d448a9ac209532b669229.json](../technique-receipts/a1d94172cf4d448a9ac209532b669229.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | — | 11.73 kJ | ambiguous_hq=0.9153, ambiguous_mass_tv=0.08813, ambiguous_query_coverage=1, ambiguous_std_ratio=0.9348 | [a9d1a17866384b268800769920ccc045.json](../technique-receipts/a9d1a17866384b268800769920ccc045.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | — | 11.98 kJ | ambiguous_hq=0.9229, ambiguous_mass_tv=0.08398, ambiguous_query_coverage=1, ambiguous_std_ratio=0.9529 | [39f3f672b9114c8fadcec08cc465687d.json](../technique-receipts/39f3f672b9114c8fadcec08cc465687d.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | — | 10.34 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [bb575cdbbbff4f1bb1e936198e443f51.json](../technique-receipts/bb575cdbbbff4f1bb1e936198e443f51.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | — | 8.58 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [2ba8e765045b41e288c4e481f71a8294.json](../technique-receipts/2ba8e765045b41e288c4e481f71a8294.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | — | 9.03 kJ | ambiguous_hq=0.9038, ambiguous_mass_tv=0.1965, ambiguous_query_coverage=1, ambiguous_std_ratio=0.913 | [a1d94172cf4d448a9ac209532b669229.json](../technique-receipts/a1d94172cf4d448a9ac209532b669229.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["model_misgan_four_mode_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v5 --all-tiers | jq '.tasks[] | select(.task == "model_misgan_four_mode_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/model_misgan_four_mode_v2.json](../../../configs/forge/tasks/model_misgan_four_mode_v2.json)
- Source code: [benchmarks/toy_audit/api_model_misgan_v2.py](../../../benchmarks/toy_audit/api_model_misgan_v2.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_model_misgan.py](../../../benchmarks/toy_audit/api_model_misgan.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/misgan_v2_adapter.py](../../../experiments/forge/misgan_v2_adapter.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)
- Source code: [particlegan/recipe_compat.py](../../../particlegan/recipe_compat.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/model_misgan_four_mode_v2.json](../../../configs/forge/tasks/model_misgan_four_mode_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/model_misgan_four_mode_v2.json](../../../configs/forge/task-documentation/model_misgan_four_mode_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_misgan_v2.py](../../../benchmarks/toy_audit/api_model_misgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_misgan.py](../../../benchmarks/toy_audit/api_model_misgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/misgan_v2_adapter.py](../../../experiments/forge/misgan_v2_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/recipe_compat.py](../../../particlegan/recipe_compat.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
