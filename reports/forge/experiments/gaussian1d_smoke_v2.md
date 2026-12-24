<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS) (`gaussian1d_smoke_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) · [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `scalar-1d` `sustained-settling` `ks-cdf-gate` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `transfer_vector` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Tier-1 1D Gaussian sanity and stationary settling gate on N(2, 0.5^2) over 1,000 updates: requires the final 5 consecutive checks (out of 24) and live endpoint to satisfy mean, std, and full CDF bounds (KS <= 0.05), filling stationary 1D settling coverage without transient single-check passes or 48x training_digest overhead.

> [!NOTE]
> **Protocol notes:** Tier-1 required task (v2): transfer_sustained with 24 observations, 5-check terminal suffix, MoG sigma=0.1, 180s cap, exact optimizer/RNG/mechanism guards.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.
- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Exercises` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `scalar-1d`, `sustained-settling`, `ks-cdf-gate`

## Common Failure Mode

Broken critic scaling, NaN divergence, variance collapse, or late-budget undamped minimax oscillation after passing briefly early in training.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Broken critic scaling, NaN divergence, variance collapse, or late-budget undamped minimax oscillation after passing briefly early in training.

- *Recommended research focus:* Close the remaining numerical gate failures on gaussian1d_smoke_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for gaussian1d_smoke_v2](assets/gaussian1d_smoke_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=256, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: transfer_sustained (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `mechanism_exercised`, `exact_optimizer_updates`, `optimizer_roles` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `clockfree_continuous` (T1 required), `discriminator_stability` (T1 required), `formulation_comparison` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T1 required) (+2 more) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `sample_count` | `>=` | `4096` |
| `finite_fraction` | `==` | `1.0` |
| `mean_error_sigma` | `<=` | `0.2` |
| `std_ratio` | `>=` | `0.8` |
| `std_ratio` | `<=` | `1.2` |
| `cdf_ks` | `<=` | `0.05` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | **FAIL** | recomputed complete live curve and terminal suffix | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/gaussian1d_smoke_v2.gif) |
| **Axiom** | `axiom-v6` | **PASS** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/gaussian1d_smoke_v2.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/gaussian1d_smoke_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/gaussian1d_smoke_v2.gif) |
| **EMPF** | `empf-v8` | **FAIL** | recomputed complete live curve and terminal suffix | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/gaussian1d_smoke_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/gaussian1d_smoke_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/gaussian1d_smoke_v2.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/gaussian1d_smoke_v2.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | recomputed complete live curve and terminal suffix | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/gaussian1d_smoke_v2.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | recomputed complete live curve and terminal suffix | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/gaussian1d_smoke_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/gaussian1d_smoke_v2.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/gaussian1d_smoke_v2.gif) |
| **E22** | `e22` | `BLOCKED` | gaussian1d_smoke_v2: clean/live scoring has no declared policy-control evidence and served | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 714 J (J-to-PASS) | cdf_ks=0.01606, finite_fraction=1, mean=2.003, mean_error_sigma=0.005693 | [4c5f8780c0b2444db747620cb1dd2e3e.json](../technique-receipts/4c5f8780c0b2444db747620cb1dd2e3e.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 986 J (J-to-PASS) | cdf_ks=0.0165, finite_fraction=1, mean=2.005, mean_error_sigma=0.009224 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 685 J (J-to-PASS) | cdf_ks=0.02222, finite_fraction=1, mean=2.01, mean_error_sigma=0.01926 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 556 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [d48617c3da8640349e83f42a52c5ad7f.json](../technique-receipts/d48617c3da8640349e83f42a52c5ad7f.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 598 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [ca90dd58a23b4a03b7a49b93f94e1e44.json](../technique-receipts/ca90dd58a23b4a03b7a49b93f94e1e44.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 560 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [812c5254918a44a099315405ece98445.json](../technique-receipts/812c5254918a44a099315405ece98445.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | — | 1.79 kJ (J-to-PASS) | cdf_ks=0.02679, finite_fraction=1, mean=1.981, mean_error_sigma=0.03896 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | — | 980 J (J-to-PASS) | cdf_ks=0.02341, finite_fraction=1, mean=2.011, mean_error_sigma=0.02253 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 809 J (J-to-PASS) | cdf_ks=0.01612, finite_fraction=1, mean=2.003, mean_error_sigma=0.005809 | [c03d960d13494b9d837be08bc0d03cc4.json](../technique-receipts/c03d960d13494b9d837be08bc0d03cc4.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | — | 956 J (J-to-PASS) | cdf_ks=0.01663, finite_fraction=1, mean=2.005, mean_error_sigma=0.009592 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 714 J (J-to-PASS) | cdf_ks=0.01606, finite_fraction=1, mean=2.003, mean_error_sigma=0.005693 | [4c5f8780c0b2444db747620cb1dd2e3e.json](../technique-receipts/4c5f8780c0b2444db747620cb1dd2e3e.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 986 J (J-to-PASS) | cdf_ks=0.0165, finite_fraction=1, mean=2.005, mean_error_sigma=0.009224 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 556 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [d48617c3da8640349e83f42a52c5ad7f.json](../technique-receipts/d48617c3da8640349e83f42a52c5ad7f.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 598 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [ca90dd58a23b4a03b7a49b93f94e1e44.json](../technique-receipts/ca90dd58a23b4a03b7a49b93f94e1e44.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 560 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [812c5254918a44a099315405ece98445.json](../technique-receipts/812c5254918a44a099315405ece98445.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | — | 355 J (J-to-PASS) | cdf_ks=0.03213, finite_fraction=1, mean=2.026, mean_error_sigma=0.05263 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | — | 976 J | cdf_ks=0.3305, finite_fraction=1, mean=2.351, mean_error_sigma=0.7028 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 809 J (J-to-PASS) | cdf_ks=0.01612, finite_fraction=1, mean=2.003, mean_error_sigma=0.005809 | [c03d960d13494b9d837be08bc0d03cc4.json](../technique-receipts/c03d960d13494b9d837be08bc0d03cc4.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 714 J (J-to-PASS) | cdf_ks=0.01606, finite_fraction=1, mean=2.003, mean_error_sigma=0.005693 | [4c5f8780c0b2444db747620cb1dd2e3e.json](../technique-receipts/4c5f8780c0b2444db747620cb1dd2e3e.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 556 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [d48617c3da8640349e83f42a52c5ad7f.json](../technique-receipts/d48617c3da8640349e83f42a52c5ad7f.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 598 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [ca90dd58a23b4a03b7a49b93f94e1e44.json](../technique-receipts/ca90dd58a23b4a03b7a49b93f94e1e44.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 560 J (J-to-PASS) | cdf_ks=0.02489, finite_fraction=1, mean=2.023, mean_error_sigma=0.04505 | [812c5254918a44a099315405ece98445.json](../technique-receipts/812c5254918a44a099315405ece98445.json) |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `f14607ed` | **FAIL** | — | 1.10 kJ | cdf_ks=0.06777, finite_fraction=1, mean=1.975, mean_error_sigma=0.05042 | [6cba52b5e8df48c28aff4abaa31451ed.json](../technique-receipts/6cba52b5e8df48c28aff4abaa31451ed.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["gaussian1d_smoke_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "gaussian1d_smoke_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/gaussian1d_smoke_v2.json](../../../configs/forge/tasks/gaussian1d_smoke_v2.json)
- Source code: [benchmarks/toy_audit/gaussian1d_quality.py](../../../benchmarks/toy_audit/gaussian1d_quality.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/gaussian1d_smoke_v2.json](../../../configs/forge/tasks/gaussian1d_smoke_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/gaussian1d_smoke_v2.json](../../../configs/forge/task-documentation/gaussian1d_smoke_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/gaussian1d_quality.py](../../../benchmarks/toy_audit/gaussian1d_quality.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
