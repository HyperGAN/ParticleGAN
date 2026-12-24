<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 100-Mode 10x10 Gaussian Grid (`grid100`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(isolates)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 5.2](../LAWS_HUB.md#law5_action) *(exercises)* |
| **Direct tests** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `disconnected-support` `100-modes` `borell-tis-cliff` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `native100` / `native_accuracy` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `7000` steps |

## What This Experiment Tests

The clean live generator must cover all 100 separated clusters and pass the sustained mass, precision and shape gates plus the independent accuracy holdout.

> [!NOTE]
> **Protocol notes:** Tier-2 required benchmark and Law 1 anchor (7,000 updates, clean live weights, untouched holdout gate).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
  Declared gate metrics include `coverage.min_modes`, `coverage.min_hq_mode_mass`, `coverage.min_precision`, `coverage.max_mass_tv`.

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`minimize_finite_horizon_energy_to_quality`](../capabilities/minimize_finite_horizon_energy_to_quality.md) — Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield** (`variational_work`) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Reach and sustain declared target quality gates with minimal integrated cohort-isolated physical hardware energy (J-to-Q) and bounded update/wall-clock horizons without sacrificing mathematical validity or amortized reliability.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Isolates` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** — `Exercises` [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Exercises` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `disconnected-support`, `100-modes`, `borell-tis-cliff`

## Common Failure Mode

Valley samples reduce in-radius precision. Moving one cluster's samples to a neighbor leaves precision intact but reduces coverage to 99 modes.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): BCAP/BISPF put only 24–37% of samples on target, against 97% required. Some blobs are thin or nearly empty; the best audited 7,000-update result reaches 54%, still below the gate.

- *Recommended research focus:* Improve both precise placement and within-cluster shape, then meet the sustained checks and independent holdout. Longer training alone has not solved it.

## Visual Schematic

![Target and protocol schematic for grid100](assets/grid100.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=20000, z=2)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: native_accuracy (7000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `7000` steps |
| Batch Size | `2048` |
| Particles / Latent Dim | `P=20000` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `hidden=128, layers=3, fourier=2` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `clockfree_continuous` (T2 required), `discriminator_stability` (T2 required), `formulation_comparison` (T2 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T2 required) (+3 more) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_samples` | `>=` | `20000` |
| `min_modes` | `>=` | `100` |
| `min_hq_mode_mass` | `>=` | `0.005` |
| `min_precision` | `>=` | `0.75` |
| `max_mass_tv` | `<=` | `0.1` |
| `max_mode_mass` | `<=` | `0.02` |
| `min_cov_eig_ratio` | `>=` | `0.4` |
| `max_cov_eig_ratio` | `<=` | `1.7` |
| `min_radial_median_ratio` | `>=` | `0.65` |
| `max_radial_median_ratio` | `<=` | `1.4` |
| `all_finite` | `==` | `True` |
| `accuracy.mass_tv` | `<=` | `0.06` |
| `accuracy.center_rms_sigma` | `<=` | `0.2` |
| `accuracy.abs_cov_trace_bias` | `<=` | `0.1` |
| `accuracy.radial_ks` | `<=` | `0.04` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | sustained live accuracy and independent holdout pass | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/grid100.gif) |
| **Unified** | `unified-v22` | **PASS** | sustained live accuracy and independent holdout pass | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/grid100.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | coverage, sustained live accuracy, or independent holdout failed | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/grid100.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/recipe-prior-refactor/publication/media/bcap-pure-ordinary-grid100.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/bispf-optimized/quality-media/grid100.gif) |
| **E22** | `e22` | `BLOCKED` | grid100: clean/live scoring has no declared policy-control evidence and served-sampling co | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/grid100.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/grid100.gif) |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 5.01 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.336, center_max_sigma=0.2112, center_rms_sigma=0.1035 | [c87eccb00a194943af15909944daa818.json](../technique-receipts/c87eccb00a194943af15909944daa818.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 10.15 kJ (J-to-PASS) | abs_cov_trace_bias=0.008576, accuracy_score=0.304, center_max_sigma=0.1747, center_rms_sigma=0.08288 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 7.19 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.3565, center_max_sigma=0.2226, center_rms_sigma=0.1074 | [352a1996f1af416ab60cfa159b2cec63.json](../technique-receipts/352a1996f1af416ab60cfa159b2cec63.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 6.88 kJ (J-to-PASS) | abs_cov_trace_bias=0.01173, accuracy_score=0.345, center_max_sigma=0.1983, center_rms_sigma=0.1106 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 5.20 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [6c855d5d1f99414a88b6e79fc36b985c.json](../technique-receipts/6c855d5d1f99414a88b6e79fc36b985c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 4.69 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [608734c1947e4e2585f0c5078f9012d9.json](../technique-receipts/608734c1947e4e2585f0c5078f9012d9.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | — | 19.88 kJ (J-to-PASS) | abs_cov_trace_bias=0.03035, accuracy_score=0.3418, center_max_sigma=0.1698, center_rms_sigma=0.06566 | [a69b2cec293549d9a30aaefdf9e0c998.json](../technique-receipts/a69b2cec293549d9a30aaefdf9e0c998.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | — | 30.63 kJ (J-to-PASS) | abs_cov_trace_bias=0.02835, accuracy_score=0.3392, center_max_sigma=0.1499, center_rms_sigma=0.06456 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | — | 10.68 kJ (J-to-PASS) | abs_cov_trace_bias=0.01261, accuracy_score=0.341, center_max_sigma=0.1995, center_rms_sigma=0.1039 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 5.77 kJ (J-to-PASS) | abs_cov_trace_bias=0.01462, accuracy_score=0.3599, center_max_sigma=0.2198, center_rms_sigma=0.1069 | [f042e2328ce7488a993574604eaed9e2.json](../technique-receipts/f042e2328ce7488a993574604eaed9e2.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | — | 9.08 kJ (J-to-PASS) | abs_cov_trace_bias=0.008179, accuracy_score=0.2944, center_max_sigma=0.1995, center_rms_sigma=0.08587 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 5.01 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.336, center_max_sigma=0.2112, center_rms_sigma=0.1035 | [c87eccb00a194943af15909944daa818.json](../technique-receipts/c87eccb00a194943af15909944daa818.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 10.15 kJ (J-to-PASS) | abs_cov_trace_bias=0.008576, accuracy_score=0.304, center_max_sigma=0.1747, center_rms_sigma=0.08288 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 7.19 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.3565, center_max_sigma=0.2226, center_rms_sigma=0.1074 | [352a1996f1af416ab60cfa159b2cec63.json](../technique-receipts/352a1996f1af416ab60cfa159b2cec63.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 5.20 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [6c855d5d1f99414a88b6e79fc36b985c.json](../technique-receipts/6c855d5d1f99414a88b6e79fc36b985c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 4.69 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [608734c1947e4e2585f0c5078f9012d9.json](../technique-receipts/608734c1947e4e2585f0c5078f9012d9.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | — | 25.78 kJ | abs_cov_trace_bias=0.4627, accuracy_score=6.032, center_max_sigma=2.35, center_rms_sigma=1.312 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 7.38 kJ | abs_cov_trace_bias=0.8201, accuracy_score=5.612, center_max_sigma=1.302, center_rms_sigma=0.7535 | [fc510d8d55f24104a68909a1f52d3428.json](../technique-receipts/fc510d8d55f24104a68909a1f52d3428.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | — | 10.18 kJ | abs_cov_trace_bias=0.8116, accuracy_score=5.941, center_max_sigma=1.458, center_rms_sigma=0.8696 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **PASS** | — | 4.31 kJ (J-to-PASS) | abs_cov_trace_bias=0.04529, accuracy_score=0.4121, center_max_sigma=0.1632, center_rms_sigma=0.06831 | [92d91929a43f443ebaaeff5d9a0898fb.json](../technique-receipts/92d91929a43f443ebaaeff5d9a0898fb.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 46.01 kJ | abs_cov_trace_bias=0.0649, accuracy_score=0.5342, center_max_sigma=0.1834, center_rms_sigma=0.08341 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | — | 19.88 kJ (J-to-PASS) | abs_cov_trace_bias=0.03035, accuracy_score=0.3418, center_max_sigma=0.1698, center_rms_sigma=0.06566 | [a69b2cec293549d9a30aaefdf9e0c998.json](../technique-receipts/a69b2cec293549d9a30aaefdf9e0c998.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 43.65 kJ (J-to-PASS) | abs_cov_trace_bias=0.02898, accuracy_score=0.3308, center_max_sigma=0.1434, center_rms_sigma=0.05969 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 15.58 kJ | abs_cov_trace_bias=0.06785, accuracy_score=0.6053, center_max_sigma=0.212, center_rms_sigma=0.08669 | [c2f715fec46b4a61b0dd84e45be2e0ce.json](../technique-receipts/c2f715fec46b4a61b0dd84e45be2e0ce.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **PASS** | — | 24.98 kJ | abs_cov_trace_bias=0.001079, accuracy_score=0.2688, center_max_sigma=0.3161, center_rms_sigma=0.07026 | [be55e8f7b4c24af5a20a3e5cd5554dd1.json](../technique-receipts/be55e8f7b4c24af5a20a3e5cd5554dd1.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **PASS** | — | 6.02 kJ (J-to-PASS) | abs_cov_trace_bias=0.0622, accuracy_score=0.5955, center_max_sigma=0.1916, center_rms_sigma=0.09625 | [bc1b2892cc124bada2c6d895b3d11069.json](../technique-receipts/bc1b2892cc124bada2c6d895b3d11069.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 17.56 kJ | abs_cov_trace_bias=0.0655, accuracy_score=0.6008, center_max_sigma=0.2283, center_rms_sigma=0.09387 | [f03e3fc9be744d96b4d194df085eb101.json](../technique-receipts/f03e3fc9be744d96b4d194df085eb101.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 5.29 kJ (J-to-PASS) | abs_cov_trace_bias=0.01605, accuracy_score=0.357, center_max_sigma=0.2148, center_rms_sigma=0.09776 | [00ec33f03b9a4415ae2cbd110dfb8b5a.json](../technique-receipts/00ec33f03b9a4415ae2cbd110dfb8b5a.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 5.77 kJ (J-to-PASS) | abs_cov_trace_bias=0.01462, accuracy_score=0.3599, center_max_sigma=0.2198, center_rms_sigma=0.1069 | [f042e2328ce7488a993574604eaed9e2.json](../technique-receipts/f042e2328ce7488a993574604eaed9e2.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 5.01 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.336, center_max_sigma=0.2112, center_rms_sigma=0.1035 | [c87eccb00a194943af15909944daa818.json](../technique-receipts/c87eccb00a194943af15909944daa818.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 7.19 kJ (J-to-PASS) | abs_cov_trace_bias=0.01394, accuracy_score=0.3565, center_max_sigma=0.2226, center_rms_sigma=0.1074 | [352a1996f1af416ab60cfa159b2cec63.json](../technique-receipts/352a1996f1af416ab60cfa159b2cec63.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 5.20 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [6c855d5d1f99414a88b6e79fc36b985c.json](../technique-receipts/6c855d5d1f99414a88b6e79fc36b985c.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 4.69 kJ (J-to-PASS) | abs_cov_trace_bias=0.008199, accuracy_score=0.3549, center_max_sigma=0.2961, center_rms_sigma=0.1253 | [608734c1947e4e2585f0c5078f9012d9.json](../technique-receipts/608734c1947e4e2585f0c5078f9012d9.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `acf061c8` | **FAIL** | — | 13.13 kJ | abs_cov_trace_bias=0.655, accuracy_score=6.178, center_max_sigma=1.739, center_rms_sigma=1.049 | [e253de0209c54cdeab258229abe925f8.json](../technique-receipts/e253de0209c54cdeab258229abe925f8.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | — | 11.47 kJ | mass_tv=0.1752, n=100000, precision=0.2788, precision_gap=0.7101 | [4820f025b7eb4740aead1b6f121e2fc1.json](../technique-receipts/4820f025b7eb4740aead1b6f121e2fc1.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `a8b96dfc` | **FAIL** | — | 5.54 kJ | abs_cov_trace_bias=0.7764, accuracy_score=4.929, center_max_sigma=1.309, center_rms_sigma=0.398 | [ed8258adf9bc4acaa14f923c96da4e97.json](../technique-receipts/ed8258adf9bc4acaa14f923c96da4e97.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `802317b6` | **FAIL** | — | 6.51 kJ | abs_cov_trace_bias=0.8318, accuracy_score=4.908, center_max_sigma=0.8046, center_rms_sigma=0.2933 | [b0a1d33eebba489cb8cefd462b0c498c.json](../technique-receipts/b0a1d33eebba489cb8cefd462b0c498c.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `a2e6be31` | **FAIL** | — | 4.52 kJ | abs_cov_trace_bias=0.6266, accuracy_score=5.211, center_max_sigma=2.836, center_rms_sigma=0.8239 | [a30ca57055074ffc8d43d98b5e528f2b.json](../technique-receipts/a30ca57055074ffc8d43d98b5e528f2b.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `2236ea49` | **FAIL** | — | 4.25 kJ | mass_tv=0.2767, n=100000, precision=0.476, precision_gap=0.5129 | [a72f353ae1e4466fa745a8e710b5c625.json](../technique-receipts/a72f353ae1e4466fa745a8e710b5c625.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 7.38 kJ | abs_cov_trace_bias=0.8201, accuracy_score=5.612, center_max_sigma=1.302, center_rms_sigma=0.7535 | [fc510d8d55f24104a68909a1f52d3428.json](../technique-receipts/fc510d8d55f24104a68909a1f52d3428.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["grid100"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "grid100")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/grid100.json](../../../configs/forge/tasks/grid100.json)
- Source code: [benchmarks/toy100/__main__.py](../../../benchmarks/toy100/__main__.py)
- Source code: [benchmarks/toy100/accuracy.py](../../../benchmarks/toy100/accuracy.py)
- Source code: [benchmarks/toy100/accuracy_gate.py](../../../benchmarks/toy100/accuracy_gate.py)
- Source code: [benchmarks/toy100/affine_replay.py](../../../benchmarks/toy100/affine_replay.py)
- Source code: [benchmarks/toy100/device.py](../../../benchmarks/toy100/device.py)
- Source code: [benchmarks/toy100/gate.py](../../../benchmarks/toy100/gate.py)
- Source code: [benchmarks/toy100/metrics.py](../../../benchmarks/toy100/metrics.py)
- Source code: [benchmarks/toy100/train.py](../../../benchmarks/toy100/train.py)
- Source code: [benchmarks/toy_suite.py](../../../benchmarks/toy_suite.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/grid100.json](../../../configs/forge/tasks/grid100.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/grid100.json](../../../configs/forge/task-documentation/grid100.json)
- **Read-only Python AST source:** [benchmarks/toy100/__main__.py](../../../benchmarks/toy100/__main__.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/accuracy.py](../../../benchmarks/toy100/accuracy.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/accuracy_gate.py](../../../benchmarks/toy100/accuracy_gate.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/affine_replay.py](../../../benchmarks/toy100/affine_replay.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/device.py](../../../benchmarks/toy100/device.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/gate.py](../../../benchmarks/toy100/gate.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/metrics.py](../../../benchmarks/toy100/metrics.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy100/train.py](../../../benchmarks/toy100/train.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_suite.py](../../../benchmarks/toy_suite.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
