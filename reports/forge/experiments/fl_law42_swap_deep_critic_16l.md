<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic) (`fl_law42_swap_deep_critic_16l`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) · [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `deep-critic-16l` `deep-spectral-contraction` `ring-mixture` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `four_laws` / `fl_law42_swap_deep_critic_16l` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Inverts depth asymmetry onto the critic: pairs a shallow 3-layer MLP generator with a deep 16-layer skip-free LeakyReLU critic (fourier=0) on an 8-mode 2D ring. Tests whether spectral conditioning rescues deep critics as well as deep generators.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence diagnostic probe (800 updates, 8-mode ring R=2.5, valley_fraction <= 0.05).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.
- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `deep-critic-16l`, `deep-spectral-contraction`, `ring-mixture`

## Common Failure Mode

Without Law 4.2 spectral conditioning on D, the 16-layer critic's input Jacobian contracts to ~5e-7, leaving one-sided upper slope caps inactive and starving the generator of any useful force field.

## Visual Schematic

![Target and protocol schematic for fl_law42_swap_deep_critic_16l](assets/fl_law42_swap_deep_critic_16l.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic: 16-Layer Skip-Free LeakyReLU (F0)"]
    D --> Gate["Gate: fl_law42_swap_deep_critic_16l (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=simple_mlp, g_hidden=64, g_layers=3, out_dim=2, discriminator_family=deep_skipfree_mlp, d_hidden=64, d_layers=16, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `8` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.12` |
| `valley_fraction` | `<=` | `0.05` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law42_swap_deep_critic_16l.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_swap_deep_critic_16l) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law42_swap_deep_critic_16l.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law42_swap_deep_critic_16l.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | four_laws task fl_law42_swap_deep_critic_16l requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **E22** | `e22` | `BLOCKED` | fl_law42_swap_deep_critic_16l: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.175` | 817 J (J-to-PASS) | diag_critic_r_stable=1.057, diag_valley_sep=0.502, final_min_margin=0.1759, finite_fraction=1 | [92cfef8752f04562913d561d2020fa69.json](../technique-receipts/92cfef8752f04562913d561d2020fa69.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.175` | 737 J (J-to-PASS) | diag_critic_r_stable=1.057, diag_valley_sep=0.502, final_min_margin=0.1759, finite_fraction=1 | [216a742e131048bebe06221e623749f0.json](../technique-receipts/216a742e131048bebe06221e623749f0.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.175` | 767 J (J-to-PASS) | diag_critic_r_stable=1.013, diag_valley_sep=0.3887, final_min_margin=0.1759, finite_fraction=1 | [64a6b2d3cc0d49059667a13c9a8e2dcc.json](../technique-receipts/64a6b2d3cc0d49059667a13c9a8e2dcc.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.175` | 998 J (J-to-PASS) | diag_critic_r_stable=1.001, diag_valley_sep=0.5, final_min_margin=0.1756, finite_fraction=1 | [97b0fe836bf0467d86a72f934410130a.json](../technique-receipts/97b0fe836bf0467d86a72f934410130a.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.174` | 615 J (J-to-PASS) | diag_critic_r_stable=1.01, diag_valley_sep=0.4766, final_min_margin=0.1759, finite_fraction=1 | [ab97dbb78a284cb9b9f3bc52b98a500c.json](../technique-receipts/ab97dbb78a284cb9b9f3bc52b98a500c.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.173` | 573 J (J-to-PASS) | diag_critic_r_stable=1.209, diag_valley_sep=0.502, final_min_margin=0.1759, finite_fraction=1 | [90afd6be13c04c1986fbdc1ac17c375e.json](../technique-receipts/90afd6be13c04c1986fbdc1ac17c375e.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.173` | 584 J (J-to-PASS) | diag_critic_r_stable=1.209, diag_valley_sep=0.502, final_min_margin=0.1759, finite_fraction=1 | [913f13402c2341bf8fd8ae2ba34b3363.json](../technique-receipts/913f13402c2341bf8fd8ae2ba34b3363.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.165` | 1.37 kJ (J-to-PASS) | diag_critic_r_stable=1.09, diag_valley_sep=0.5449, final_min_margin=0.1687, finite_fraction=1 | [def0559d4a784a6387b1dad833007de6.json](../technique-receipts/def0559d4a784a6387b1dad833007de6.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.089` | 2.38 kJ (J-to-PASS) | diag_critic_r_stable=1, diag_valley_sep=1, final_min_margin=0.1337, finite_fraction=1 | [554deb04bf5c4aae92300e1547779e74.json](../technique-receipts/554deb04bf5c4aae92300e1547779e74.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.080` | 1.73 kJ (J-to-PASS) | diag_critic_r_stable=1.004, diag_valley_sep=1, final_min_margin=0.1182, finite_fraction=1 | [b1a7719c9990462f9b9837bc72246939.json](../technique-receipts/b1a7719c9990462f9b9837bc72246939.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf15177b` | **PASS** | `+0.000` | 845 J (J-to-PASS) | diag_critic_r_stable=1, diag_valley_sep=0.668, finite_fraction=1, hq=0.9851 | [0adf7fa8d27844af8aaac980f820ba25.json](../technique-receipts/0adf7fa8d27844af8aaac980f820ba25.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | `+0.000` | 2.14 kJ (J-to-PASS) | diag_critic_r_stable=1.001, diag_valley_sep=0.6387, finite_fraction=1, hq=1 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | `+0.000` | 1.07 kJ (J-to-PASS) | diag_critic_r_stable=1, diag_valley_sep=0.5996, finite_fraction=1, hq=0.9956 | [1c787932396946dfb19e15e54ea1686e.json](../technique-receipts/1c787932396946dfb19e15e54ea1686e.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | `+0.000` | 1.83 kJ (J-to-PASS) | diag_critic_r_stable=1, diag_valley_sep=0.5781, finite_fraction=1, hq=0.9905 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `abe68798` | **PASS** | `+0.000` | 2.03 kJ (J-to-PASS) | diag_critic_r_stable=1.078, diag_valley_sep=0.5391, finite_fraction=1, hq=1 | [be358e85f54f4fe7865713de3a8fbb0c.json](../technique-receipts/be358e85f54f4fe7865713de3a8fbb0c.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `41ad9bbc` | **PASS** | `+0.000` | 1.51 kJ (J-to-PASS) | diag_critic_r_stable=1.153, diag_valley_sep=0.7793, finite_fraction=1, hq=0.8997 | [55224c993b964e7db2d5c3c44aaf617a.json](../technique-receipts/55224c993b964e7db2d5c3c44aaf617a.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `b76e48cb` | **PASS** | `+0.000` | 1.59 kJ (J-to-PASS) | diag_critic_r_stable=1.101, diag_valley_sep=0.793, finite_fraction=1, hq=0.896 | [ea52a6624e5843c1bfee55939257a244.json](../technique-receipts/ea52a6624e5843c1bfee55939257a244.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `52e69ccf` | **PASS** | `+0.000` | 1.47 kJ (J-to-PASS) | diag_critic_r_stable=1.037, diag_valley_sep=0.4512, finite_fraction=1, hq=1 | [25e26d6d20ca4527a6262888c42af5f6.json](../technique-receipts/25e26d6d20ca4527a6262888c42af5f6.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `0a20398b` | **PASS** | `+0.000` | 1.09 kJ (J-to-PASS) | diag_critic_r_stable=1.008, diag_valley_sep=0.4961, finite_fraction=1, hq=1 | [8a5971f1c22c4d689749572fb2512c5d.json](../technique-receipts/8a5971f1c22c4d689749572fb2512c5d.json) |
| `unified-v13` | `unified` | NVIDIA L4 | `5b567b33` | **PASS** | `+0.000` | 1.01 kJ (J-to-PASS) | diag_critic_r_stable=1.008, diag_valley_sep=0.4961, finite_fraction=1, hq=1 | [dfc82b3daec543fc91296d6939ee5b5d.json](../technique-receipts/dfc82b3daec543fc91296d6939ee5b5d.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `050b13a9` | **PASS** | `+0.000` | 1.13 kJ (J-to-PASS) | diag_critic_r_stable=1.008, diag_valley_sep=0.4961, finite_fraction=1, hq=1 | [bbe5537d119f4cfc913753d0865f2e11.json](../technique-receipts/bbe5537d119f4cfc913753d0865f2e11.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | `+0.000` | 836 J (J-to-PASS) | diag_critic_r_stable=1.013, diag_valley_sep=0.5527, finite_fraction=1, hq=0.999 | [01744afd7a644405963f0feaf917fc66.json](../technique-receipts/01744afd7a644405963f0feaf917fc66.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `6de41695` | **FAIL** | `-1.388` | 1.14 kJ | diag_critic_r_stable=1.056, diag_valley_sep=0.5293, finite_fraction=1, hq=0.1277 | [eb0e06fbfc364c9b8033c58f2f157c68.json](../technique-receipts/eb0e06fbfc364c9b8033c58f2f157c68.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `a28991f1` | **FAIL** | `-5.250` | 2.99 kJ | diag_critic_r_stable=1, diag_valley_sep=0.5117, finite_fraction=1, hq=0 | [6623278427d54893a344ec47d2216fe0.json](../technique-receipts/6623278427d54893a344ec47d2216fe0.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `3b2457e9` | **FAIL** | `-5.250` | 2.95 kJ | diag_critic_r_stable=1, diag_valley_sep=0.5195, finite_fraction=1, hq=0 | [106c47182e7145dc9b86d77bca688753.json](../technique-receipts/106c47182e7145dc9b86d77bca688753.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `949efef9` | **FAIL** | `-5.250` | 2.46 kJ | diag_critic_r_stable=1, diag_valley_sep=0.5195, finite_fraction=1, hq=0 | [f8ac5538a24f42429c582914cabff018.json](../technique-receipts/f8ac5538a24f42429c582914cabff018.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `1e028ce6` | **FAIL** | `-5.250` | 2.37 kJ | diag_critic_r_stable=1, diag_valley_sep=0.541, finite_fraction=1, hq=0 | [723a020b07c7445799fafd2afe9e7964.json](../technique-receipts/723a020b07c7445799fafd2afe9e7964.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `335db402` | **FAIL** | `-6.292` | 1.18 kJ | diag_critic_r_stable=1.01, diag_valley_sep=0.5156, finite_fraction=1, hq=0 | [60615b5ef5324777a3f0e4ea389235ab.json](../technique-receipts/60615b5ef5324777a3f0e4ea389235ab.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law42_swap_deep_critic_16l"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law42_swap_deep_critic_16l")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law42_swap_deep_critic_16l.json](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json)
- Source code: [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py)
- Source code: [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law42_swap_deep_critic_16l.json](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law42_swap_deep_critic_16l.json](../../../configs/forge/task-documentation/fl_law42_swap_deep_critic_16l.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_4.py](../../../benchmarks/toy_audit/api_four_laws_4.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/four_laws.py](../../../experiments/forge/four_laws.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
