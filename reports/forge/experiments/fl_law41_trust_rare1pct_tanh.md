<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail (`fl_law41_trust_rare1pct_tanh`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) · [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) · [`plug-in-bias`](../LAWS_HUB.md#principle-plug-in-bias) |
| **Edge Cases** | `rare-mode` `tanh-saturation` `pushforward-trust` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law41_trust_rare1pct_tanh` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Places 4 major modes (99% mass) at (+-1.5, +-1.5) and a single 1% minority mode at (0.0, 2.85) inside the saturating tail of a `3.0 * tanh(...)` generator, grading strictly on generated outputs (5/5 modes, rare_mode_recall >= 0.45).

> [!NOTE]
> **Protocol notes:** Four Laws Adherence diagnostic probe (800 updates, P=512, B=256, 4L saturating tanh generator).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.
- **[`control_functional_trust_and_kreiss_transients`](../capabilities/control_functional_trust_and_kreiss_transients.md) — Functional Trust & Non-Normal Kreiss Transient Control** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Calibrate discrete parameter updates by realized function-space displacement across varying layer widths, external output gains, and non-normal player capacity imbalances so finite-time Kreiss transients stay bounded without throttling rare-mode or saturated-rail escape.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.1a: Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)](../LAWS_HUB.md#law4_narrow_trust)** — `Exercises` [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Exercises` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Cross-Cutting Principle [Finite-Sample Nonlinear Estimation (Plug-in) Bias](../LAWS_HUB.md#principle-plug-in-bias)** (`plug-in-bias`) — `Exercises` ([plug-in-bias theory](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)) — Do finite-sample, low-rank, or stochastically probed estimators avoid systematic nonlinear plug-in bias, shrinkage collapse, or sparse-stratum tail starvation?
- **Edge-case tags:** `rare-mode`, `tanh-saturation`, `pushforward-trust`

## Common Failure Mode

The generator can cover the four major modes and still miss the 1% mode near the tanh rail. The rare-mode gate detects this loss of mass.

## Visual Schematic

![Target and protocol schematic for fl_law41_trust_rare1pct_tanh](assets/fl_law41_trust_rare1pct_tanh.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=512, z=4)"] --> G["Generator: 4L MLP + 3.0*tanh"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law41_trust_rare1pct_tanh (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=512` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=saturating_tanh_mlp, g_hidden=128, g_layers=4, out_dim=2, out_bound=3.0, discriminator_family=simple_mlp, d_hidden=128, d_layers=3` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `5` |
| `rare_mode_recall` | `>=` | `0.45` |
| `precision` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law41_trust_rare1pct_tanh.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law41_trust_rare1pct_tanh) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law41_trust_rare1pct_tanh.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law41_trust_rare1pct_tanh.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law41_trust_rare1pct_tanh requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **E22** | `e22` | `BLOCKED` | fl_law41_trust_rare1pct_tanh: clean/live scoring has no declared policy-control evidence a | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.174` | 1.38 kJ (J-to-PASS) | diag_ood_disp_ratio=1.719, diag_realized_step_max=0.01681, final_min_margin=0.1753, finite_fraction=1 | [de5c8b9e438749c1bf016361bb5731f0.json](../technique-receipts/de5c8b9e438749c1bf016361bb5731f0.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.173` | 1.51 kJ (J-to-PASS) | diag_ood_disp_ratio=1.7, diag_realized_step_max=0.01908, final_min_margin=0.1735, finite_fraction=1 | [32beadc8ee4b4377a8eeb5335315b739.json](../technique-receipts/32beadc8ee4b4377a8eeb5335315b739.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.173` | 1.28 kJ (J-to-PASS) | diag_ood_disp_ratio=1.88, diag_realized_step_max=0.0157, final_min_margin=0.1742, finite_fraction=1 | [bb258470378c4726a913e51017366132.json](../technique-receipts/bb258470378c4726a913e51017366132.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.173` | 1.15 kJ (J-to-PASS) | diag_ood_disp_ratio=1.88, diag_realized_step_max=0.0157, final_min_margin=0.1742, finite_fraction=1 | [d471a7fde468436a97b3aa495257246c.json](../technique-receipts/d471a7fde468436a97b3aa495257246c.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.167` | 988 J (J-to-PASS) | diag_ood_disp_ratio=1.919, diag_realized_step_max=0.01335, final_min_margin=0.17, finite_fraction=1 | [77a86ad5327c41b0b3adab0684e4977e.json](../technique-receipts/77a86ad5327c41b0b3adab0684e4977e.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.166` | 1.01 kJ (J-to-PASS) | diag_ood_disp_ratio=2.036, diag_realized_step_max=0.007869, final_min_margin=0.1683, finite_fraction=1 | [1699a91487bf4462b0f12cda0a778b10.json](../technique-receipts/1699a91487bf4462b0f12cda0a778b10.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.166` | 1.06 kJ (J-to-PASS) | diag_ood_disp_ratio=2.036, diag_realized_step_max=0.007869, final_min_margin=0.1683, finite_fraction=1 | [0415e903a10d4b77af51a9712dbff618.json](../technique-receipts/0415e903a10d4b77af51a9712dbff618.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.162` | 979 J (J-to-PASS) | diag_ood_disp_ratio=2.5, diag_realized_step_max=0.001156, final_min_margin=0.1651, finite_fraction=1 | [7117cc5b9c274a42afdaee6e46df9775.json](../technique-receipts/7117cc5b9c274a42afdaee6e46df9775.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.120` | 944 J (J-to-PASS) | diag_ood_disp_ratio=1.612, diag_realized_step_max=0.1382, final_min_margin=0.1219, finite_fraction=1 | [32b29e7039484a7aabf022b4ca34d4c4.json](../technique-receipts/32b29e7039484a7aabf022b4ca34d4c4.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.058` | 932 J (J-to-PASS) | diag_ood_disp_ratio=1.689, diag_realized_step_max=0.131, final_min_margin=0.1436, finite_fraction=1 | [e53059518d794c0096c07452092a98ac.json](../technique-receipts/e53059518d794c0096c07452092a98ac.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | `+0.000` | 1.70 kJ (J-to-PASS) | diag_ood_disp_ratio=1.992, diag_realized_step_max=0.009734, finite_fraction=1, mass_tv=0.03149 | [afaf478de6b940b392298c7efe26946b.json](../technique-receipts/afaf478de6b940b392298c7efe26946b.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 1.33 kJ (J-to-PASS) | diag_ood_disp_ratio=1.546, diag_realized_step_max=0.0009808, finite_fraction=1, mass_tv=0.01441 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `52e69ccf` | **PASS** | `+0.000` | 1.94 kJ (J-to-PASS) | diag_ood_disp_ratio=1.809, diag_realized_step_max=0.03228, finite_fraction=1, mass_tv=0.05517 | [58cc4d1aaf694e6f9aee1119c9131b15.json](../technique-receipts/58cc4d1aaf694e6f9aee1119c9131b15.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `0a20398b` | **PASS** | `+0.000` | 1.26 kJ (J-to-PASS) | diag_ood_disp_ratio=1.915, diag_realized_step_max=0.03226, finite_fraction=1, mass_tv=0.07251 | [6d4a5086c25f4c67a4b481647e68b24b.json](../technique-receipts/6d4a5086c25f4c67a4b481647e68b24b.json) |
| `unified-v13` | `unified` | NVIDIA L4 | `5b567b33` | **PASS** | `+0.000` | 1.32 kJ (J-to-PASS) | diag_ood_disp_ratio=1.915, diag_realized_step_max=0.03226, finite_fraction=1, mass_tv=0.07251 | [336539c956484dae9cac31dccb6f1cdf.json](../technique-receipts/336539c956484dae9cac31dccb6f1cdf.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `050b13a9` | **PASS** | `+0.000` | 1.33 kJ (J-to-PASS) | diag_ood_disp_ratio=1.915, diag_realized_step_max=0.03226, finite_fraction=1, mass_tv=0.07251 | [dc73c539ddc4435681d404c651882456.json](../technique-receipts/dc73c539ddc4435681d404c651882456.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 1.09 kJ (J-to-PASS) | diag_ood_disp_ratio=1.466, diag_realized_step_max=0.02269, finite_fraction=1, mass_tv=0.007012 | [96b84a16f8364bba8e77bec6df5102b7.json](../technique-receipts/96b84a16f8364bba8e77bec6df5102b7.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf15177b` | **FAIL** | `-0.051` | 2.03 kJ | diag_ood_disp_ratio=1.946, diag_realized_step_max=0.009067, finite_fraction=1, mass_tv=0.03503 | [c5992cf0a6594fefa4f68c595bfa9445.json](../technique-receipts/c5992cf0a6594fefa4f68c595bfa9445.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `abe68798` | **FAIL** | `-0.291` | 2.55 kJ | diag_ood_disp_ratio=2.005, diag_realized_step_max=0.00174, finite_fraction=1, mass_tv=0.1291 | [a5e02197a0d74e429a3f199432b91a89.json](../technique-receipts/a5e02197a0d74e429a3f199432b91a89.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **FAIL** | `-0.620` | 5.39 kJ | diag_ood_disp_ratio=1.924, diag_realized_step_max=0.008407, finite_fraction=1, mass_tv=0.03698 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `a28991f1` | **FAIL** | `-0.647` | 2.24 kJ | diag_ood_disp_ratio=2.246, diag_realized_step_max=0.1742, finite_fraction=1, mass_tv=0.06738 | [ac319162d98444eca5f035cea62738e1.json](../technique-receipts/ac319162d98444eca5f035cea62738e1.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `335db402` | **FAIL** | `-0.750` | 800 J | diag_ood_disp_ratio=6.701, diag_realized_step_max=0.03526, finite_fraction=1, mass_tv=0.175 | [744b95de2b7344a79704d1db53362c39.json](../technique-receipts/744b95de2b7344a79704d1db53362c39.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `41ad9bbc` | **FAIL** | `-1.000` | 938 J | diag_ood_disp_ratio=8.11, diag_realized_step_max=0.005101, finite_fraction=1, mass_tv=0.1825 | [239908ac244f48c8a597765d6aa0f067.json](../technique-receipts/239908ac244f48c8a597765d6aa0f067.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `b76e48cb` | **FAIL** | `-1.000` | 982 J | diag_ood_disp_ratio=7.702, diag_realized_step_max=0.00521, finite_fraction=1, mass_tv=0.181 | [daaf79789e4444fb9b92dcbe8f0e865c.json](../technique-receipts/daaf79789e4444fb9b92dcbe8f0e865c.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `6de41695` | **FAIL** | `-1.000` | 815 J | diag_ood_disp_ratio=1.816, diag_realized_step_max=0.06702, finite_fraction=1, mass_tv=0.02661 | [f055fd2415074923a2b56c8f023767d0.json](../technique-receipts/f055fd2415074923a2b56c8f023767d0.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `1e028ce6` | **FAIL** | `-1.000` | 2.07 kJ | diag_ood_disp_ratio=0.04849, diag_realized_step_max=5.719e-06, finite_fraction=1, mass_tv=0.1068 | [94d4cbcec9cc4ae2a8b42f4fb2069641.json](../technique-receipts/94d4cbcec9cc4ae2a8b42f4fb2069641.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `949efef9` | **FAIL** | `-1.006` | 1.81 kJ | diag_ood_disp_ratio=1.239, diag_realized_step_max=0.1226, finite_fraction=1, mass_tv=0.2006 | [b0f371c49bdf42779995a52dfadcd190.json](../technique-receipts/b0f371c49bdf42779995a52dfadcd190.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `3b2457e9` | **FAIL** | `-1.336` | 1.65 kJ | diag_ood_disp_ratio=1.31, diag_realized_step_max=0.0001521, finite_fraction=1, mass_tv=0.2336 | [db03c89262ad4daaa49fe6e210755f02.json](../technique-receipts/db03c89262ad4daaa49fe6e210755f02.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law41_trust_rare1pct_tanh"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law41_trust_rare1pct_tanh")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law41_trust_rare1pct_tanh.json](../../../configs/forge/task-documentation/fl_law41_trust_rare1pct_tanh.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
