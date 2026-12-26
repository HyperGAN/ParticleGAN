<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Origin Point-Mass under Tanh Generator (`zero_tanh_smoke`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* |
| **Context only** | [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) |
| **Theory Domains** | [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `tanh-saturation` `point-mass-dirac` `checkpoint-producer` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `transfer_vector` / `zero_tanh_smoke` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Tests whether a 2D generator ending in a bounded `tanh` activation can contract cleanly onto the origin Dirac point mass (0, 0) within 1,000 updates with zero saturated outputs (saturated_fraction == 0.0).

> [!NOTE]
> **Protocol notes:** Tier-1 required gate; serves as prerequisite for `zero_tanh_rail_escape`.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.

## Laws & Edge Cases Targeted

- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `tanh-saturation`, `point-mass-dirac`, `checkpoint-producer`

## Common Failure Mode

Overshooting updates slam generator pre-activations into the +/-1 tanh rails where derivatives vanish, leaving saturated samples stuck on the boundary.

## Visual Schematic

![Target and protocol schematic for zero_tanh_smoke](assets/zero_tanh_smoke.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=256, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: zero_tanh_smoke (1000 steps, clean)"]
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
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `clockfree_continuous` (T1 required), `discriminator_stability` (T1 required), `formulation_comparison` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T1 required) (+3 more) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `mean_abs_error` | `<=` | `0.005` |
| `rms_error` | `<=` | `0.01` |
| `p99_abs_error` | `<=` | `0.025` |
| `saturated_fraction` | `==` | `0.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | **PASS** | recomputed the declared final zero-tanh bounds | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/zero_tanh_smoke.gif) |
| **Axiom** | `axiom-v6` | **PASS** | recomputed the declared final zero-tanh bounds | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/zero_tanh_smoke.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/zero_tanh_smoke.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/zero_tanh_smoke.gif) |
| **EMPF** | `empf-v8` | **PASS** | recomputed the declared final zero-tanh bounds | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/zero_tanh_smoke.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/zero_tanh_smoke.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/zero_tanh_smoke.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/zero_tanh_smoke.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **PASS** | recomputed the declared final zero-tanh bounds | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/zero_tanh_smoke.gif) |
| **RHBI** | `rhbi-v12` | **PASS** | recomputed the declared final zero-tanh bounds | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/zero_tanh_smoke.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed the declared final zero-tanh bounds | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/zero_tanh_smoke.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed the declared final zero-tanh bounds | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/zero_tanh_smoke.gif) |
| **E22** | `e22` | `BLOCKED` | zero_tanh_smoke: clean/live scoring has no declared policy-control evidence and served-sam | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 278 J (J-to-PASS) | mean_abs_error=7.458e-13, p99_abs_error=1.006e-12, rms_error=7.572e-13, saturated_fraction=0 | [d277646853654129b03530347fbd017f.json](../technique-receipts/d277646853654129b03530347fbd017f.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 396 J (J-to-PASS) | mean_abs_error=7.539e-13, p99_abs_error=1.01e-12, rms_error=7.645e-13, saturated_fraction=0 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | — | 326 J (J-to-PASS) | mean_abs_error=7.255e-13, p99_abs_error=9.956e-13, rms_error=7.4e-13, saturated_fraction=0 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 316 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [39cf4cb4cbe9467caa527ce5cc3506db.json](../technique-receipts/39cf4cb4cbe9467caa527ce5cc3506db.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 344 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [2279b2bc6ab14cc7979b0729f6d40fd0.json](../technique-receipts/2279b2bc6ab14cc7979b0729f6d40fd0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 315 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [571667fbcc6d45b495b9d2203588cdb8.json](../technique-receipts/571667fbcc6d45b495b9d2203588cdb8.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | — | 765 J (J-to-PASS) | mean_abs_error=0.001777, p99_abs_error=0.01499, rms_error=0.003251, saturated_fraction=0 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **PASS** | — | 337 J (J-to-PASS) | mean_abs_error=0.001929, p99_abs_error=0.007088, rms_error=0.002511, saturated_fraction=0 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | — | 743 J (J-to-PASS) | mean_abs_error=0.00196, p99_abs_error=0.0125, rms_error=0.003193, saturated_fraction=0 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 304 J (J-to-PASS) | mean_abs_error=7.458e-13, p99_abs_error=1.006e-12, rms_error=7.572e-13, saturated_fraction=0 | [36ce04374f364e6dbffad78cf5dbbf8c.json](../technique-receipts/36ce04374f364e6dbffad78cf5dbbf8c.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | — | 338 J (J-to-PASS) | mean_abs_error=7.539e-13, p99_abs_error=1.01e-12, rms_error=7.645e-13, saturated_fraction=0 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 278 J (J-to-PASS) | mean_abs_error=7.458e-13, p99_abs_error=1.006e-12, rms_error=7.572e-13, saturated_fraction=0 | [d277646853654129b03530347fbd017f.json](../technique-receipts/d277646853654129b03530347fbd017f.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | — | 396 J (J-to-PASS) | mean_abs_error=7.539e-13, p99_abs_error=1.01e-12, rms_error=7.645e-13, saturated_fraction=0 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 316 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [39cf4cb4cbe9467caa527ce5cc3506db.json](../technique-receipts/39cf4cb4cbe9467caa527ce5cc3506db.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 344 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [2279b2bc6ab14cc7979b0729f6d40fd0.json](../technique-receipts/2279b2bc6ab14cc7979b0729f6d40fd0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 315 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [571667fbcc6d45b495b9d2203588cdb8.json](../technique-receipts/571667fbcc6d45b495b9d2203588cdb8.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | — | 1.54 kJ (J-to-PASS) | mean_abs_error=0.004589, p99_abs_error=0.02036, rms_error=0.006297, saturated_fraction=0 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `f14607ed` | **PASS** | — | 413 J (J-to-PASS) | mean_abs_error=0.001996, p99_abs_error=0.007618, rms_error=0.002508, saturated_fraction=0 | [db4e98e0f38642699f277f3b7374be17.json](../technique-receipts/db4e98e0f38642699f277f3b7374be17.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 1.29 kJ (J-to-PASS) | mean_abs_error=0.002037, p99_abs_error=0.01572, rms_error=0.00363, saturated_fraction=0 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 700 J (J-to-PASS) | mean_abs_error=0.001226, p99_abs_error=0.01094, rms_error=0.002338, saturated_fraction=0 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 496 J (J-to-PASS) | mean_abs_error=0.001224, p99_abs_error=0.01102, rms_error=0.002518, saturated_fraction=0 | [fe350a41b9274265ab54b1273d52eefe.json](../technique-receipts/fe350a41b9274265ab54b1273d52eefe.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `a8b96dfc` | **PASS** | — | 574 J (J-to-PASS) | mean_abs_error=0.0009578, p99_abs_error=0.00332, rms_error=0.001201, saturated_fraction=0 | [732ee1c820344fb584cc28b57a4493bc.json](../technique-receipts/732ee1c820344fb584cc28b57a4493bc.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `802317b6` | **PASS** | — | 586 J (J-to-PASS) | mean_abs_error=0.0008816, p99_abs_error=0.003389, rms_error=0.001139, saturated_fraction=0 | [bc27d0ffbe414fbea993eecab023da62.json](../technique-receipts/bc27d0ffbe414fbea993eecab023da62.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `a2e6be31` | **PASS** | — | 163 J (J-to-PASS) | mean_abs_error=0.002344, p99_abs_error=0.004948, rms_error=0.002611, saturated_fraction=0 | [09d45d5374f54280a45b5691865ba5a3.json](../technique-receipts/09d45d5374f54280a45b5691865ba5a3.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `2236ea49` | **PASS** | — | 139 J (J-to-PASS) | mean_abs_error=0.001291, p99_abs_error=0.005825, rms_error=0.001798, saturated_fraction=0 | [8b4f80eb94d34fac9117eec7eeabbc8c.json](../technique-receipts/8b4f80eb94d34fac9117eec7eeabbc8c.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 571 J (J-to-PASS) | mean_abs_error=0.001193, p99_abs_error=0.01115, rms_error=0.002571, saturated_fraction=0 | [64ca441018b94a158387f5ccc3a71500.json](../technique-receipts/64ca441018b94a158387f5ccc3a71500.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 304 J (J-to-PASS) | mean_abs_error=7.458e-13, p99_abs_error=1.006e-12, rms_error=7.572e-13, saturated_fraction=0 | [36ce04374f364e6dbffad78cf5dbbf8c.json](../technique-receipts/36ce04374f364e6dbffad78cf5dbbf8c.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 278 J (J-to-PASS) | mean_abs_error=7.458e-13, p99_abs_error=1.006e-12, rms_error=7.572e-13, saturated_fraction=0 | [d277646853654129b03530347fbd017f.json](../technique-receipts/d277646853654129b03530347fbd017f.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 316 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [39cf4cb4cbe9467caa527ce5cc3506db.json](../technique-receipts/39cf4cb4cbe9467caa527ce5cc3506db.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 344 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [2279b2bc6ab14cc7979b0729f6d40fd0.json](../technique-receipts/2279b2bc6ab14cc7979b0729f6d40fd0.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 315 J (J-to-PASS) | mean_abs_error=8.37e-13, p99_abs_error=9.945e-13, rms_error=8.396e-13, saturated_fraction=0 | [571667fbcc6d45b495b9d2203588cdb8.json](../technique-receipts/571667fbcc6d45b495b9d2203588cdb8.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["zero_tanh_smoke"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "zero_tanh_smoke")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/zero_tanh_smoke.json](../../../configs/forge/tasks/zero_tanh_smoke.json)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/zero_tanh_smoke.json](../../../configs/forge/tasks/zero_tanh_smoke.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/zero_tanh_smoke.json](../../../configs/forge/task-documentation/zero_tanh_smoke.json)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
