<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC (`fl_law4_cond_swap_deep_critic_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 2.1](../LAWS_HUB.md#law2_slope) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* |
| **Context only** | [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`potential-force`](../LAWS_HUB.md#domain-potential-force) *(exercises)* · [`pullback-geometry`](../LAWS_HUB.md#domain-pullback-geometry) *(exercises)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `deep-16-layer-critic` `rank-collapse` `dead-critic-ot-loophole` `skip-free-conditioning` |
| **Primary View (`discriminator_stability`)** | Tier 2 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_cond_swap_deep_critic_v2` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Train a three-layer generator and a 16-layer skip-free critic on an eight-mode ring. Grade generated samples and require the critic's best observed core-versus-valley AUC to reach 0.85 during training.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 800 updates, B=256, P=256, gates trajectory peak_critic_valley_auc >= 0.85).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`maintain_scale_equivariant_critic_slope`](../capabilities/maintain_scale_equivariant_critic_slope.md) — Scale-Equivariant Critic Slope & Logit Gauge Stability** (`adversarial`) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Communicate informative, non-saturating, scale-equivariant spatial critic forces (s_data * ||grad_x D|| = O(1)) with bounded logistic margins and an anchored additive logit gauge across coordinate rescalings, high-dimensional Euclidean data radii, diverse normalization/attention/zero-norm sequence-Transformer critics, and 2D/3D/4D tensor reshapes.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`recover_deep_spectral_conditioning`](../capabilities/recover_deep_spectral_conditioning.md) — Deep-Network Rotated Spectral Conditioning** (`general_dl`) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Recover collapsed subdominant singular directions along their true rotated singular basis in deep skip-free networks (symmetrically across deep generators and deep critics) without off-basis distortion or destructive spatial force-field jitter on healthy shallow layers.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 2.1: Scale-Equivariant Whitened Slope & Logit Gauge](../LAWS_HUB.md#law2_slope)** — `Exercises` [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md) ([Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md) ([Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Potential Force and Dissipation Geometry](../LAWS_HUB.md#domain-potential-force)** (`potential-force`) — `Exercises` ([potential-force theory](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)) — Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?
- **Theory Domain [Pullback Geometry and Operator Conditioning](../LAWS_HUB.md#domain-pullback-geometry)** (`pullback-geometry`) — `Exercises` ([pullback-geometry theory](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) — Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `deep-16-layer-critic`, `rank-collapse`, `dead-critic-ot-loophole`, `skip-free-conditioning`

## Common Failure Mode

A critic that always scores cores and valleys equally fails the peak AUC gate. Once the peak crosses the threshold, weaker later discrimination can still pass. Layer singular values are unmeasured.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Deep 16-layer skip-free critics suffer severe gradient vanishing/explosion or under-conditioned first layers so either the generator fails to separate modes or the critic stays flat below peak_critic_valley_auc >= 0.85 (even when v3's relaxed AUC schedule or wider budgets pass).

- *Recommended research focus:* Improve early-trajectory deep skip-free critic conditioning so Unified and Axiom achieve peak_critic_valley_auc >= 0.85 without destabilizing narrow/deep networks.

## Visual Schematic

![Target and protocol schematic for fl_law4_cond_swap_deep_critic_v2](assets/fl_law4_cond_swap_deep_critic_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_cond_swap_deep_critic_v2 (800 steps, 5 sustained)"]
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
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `discriminator_stability` (T2 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `8` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.12` |
| `valley_fraction` | `<=` | `0.05` |
| `peak_critic_valley_auc` | `>=` | `0.85` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed peak_critic_valley_auc >= 0.85 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/fl_law4_cond_swap_deep_critic_v2.gif) |
| **Unified** | `unified-v22` | **FAIL** | Missed peak_critic_valley_auc >= 0.85 | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law4_cond_swap_deep_critic_v2.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | recomputed fl_law4_cond_swap_deep_critic_v2 gates (5/5 terminal checks passed) | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/fl_law4_cond_swap_deep_critic_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | aligned_laws task fl_law4_cond_swap_deep_critic_v2 requires prior kind 'mog' | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **E22** | `e22` | `BLOCKED` | fl_law4_cond_swap_deep_critic_v2: clean/live scoring has no declared policy-control eviden | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | — |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **PASS** | `+0.085` | 1.38 kJ (J-to-PASS) | critic_valley_auc=1, final_min_margin=0.1409, finite_fraction=1, hq=0.9697 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.077` | 1.68 kJ (J-to-PASS) | critic_valley_auc=0.9999, final_min_margin=0.1285, finite_fraction=1, hq=0.9592 | [16f25f4fa0114948ac42d5ef880a4488.json](../technique-receipts/16f25f4fa0114948ac42d5ef880a4488.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.084` | 2.48 kJ | critic_valley_auc=0.4171, final_min_margin=-0.08431, finite_fraction=1, hq=0.9985 | [a6417cc3ac5445bba9730cea4e2b177d.json](../technique-receipts/a6417cc3ac5445bba9730cea4e2b177d.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | `-0.087` | 3.49 kJ | critic_valley_auc=0.4648, final_min_margin=-0.0874, finite_fraction=1, hq=0.9988 | [b36e4dc0a8ce40999d17586222c3974f.json](../technique-receipts/b36e4dc0a8ce40999d17586222c3974f.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | `-0.087` | 3.05 kJ | critic_valley_auc=0.4648, final_min_margin=-0.0874, finite_fraction=1, hq=0.9988 | [4d00fd2adb014806bc91635f6c2d6f50.json](../technique-receipts/4d00fd2adb014806bc91635f6c2d6f50.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.143` | 2.37 kJ | critic_valley_auc=0.4416, final_min_margin=-0.143, finite_fraction=1, hq=0.9988 | [1bfe09ffdf444eddb5e66d94d5ff7801.json](../technique-receipts/1bfe09ffdf444eddb5e66d94d5ff7801.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.143` | 2.58 kJ | critic_valley_auc=0.4416, final_min_margin=-0.143, finite_fraction=1, hq=0.9988 | [83c674c11734448fa278d6f494e6422c.json](../technique-receipts/83c674c11734448fa278d6f494e6422c.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-0.147` | 4.12 kJ | critic_valley_auc=0.6758, final_min_margin=-0.1467, finite_fraction=1, hq=0.999 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.199` | 3.61 kJ | critic_valley_auc=0.5184, final_min_margin=-0.1989, finite_fraction=1, hq=0.9988 | [6c5cc379361e4e088e2828d63390c69a.json](../technique-receipts/6c5cc379361e4e088e2828d63390c69a.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **FAIL** | `-0.208` | 4.62 kJ | critic_valley_auc=0.5593, final_min_margin=-0.2077, finite_fraction=1, hq=0.9951 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **FAIL** | `-0.208` | 4.45 kJ | critic_valley_auc=0.5593, final_min_margin=-0.2077, finite_fraction=1, hq=0.9951 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-0.310` | 5.56 kJ | critic_valley_auc=0.6139, final_min_margin=-0.2778, finite_fraction=1, hq=0.99 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.328` | 4.30 kJ | critic_valley_auc=0.5884, final_min_margin=-0.3077, finite_fraction=1, hq=0.9897 | [38a97d041df84533b136ca1375a266ff.json](../technique-receipts/38a97d041df84533b136ca1375a266ff.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-5.250` | 5.36 kJ | critic_valley_auc=0.5133, final_min_margin=-5.25, finite_fraction=1, hq=0 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **PASS** | `+0.077` | 1.68 kJ (J-to-PASS) | critic_valley_auc=0.9999, final_min_margin=0.1285, finite_fraction=1, hq=0.9592 | [16f25f4fa0114948ac42d5ef880a4488.json](../technique-receipts/16f25f4fa0114948ac42d5ef880a4488.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **FAIL** | `-0.084` | 2.48 kJ | critic_valley_auc=0.4171, final_min_margin=-0.08431, finite_fraction=1, hq=0.9985 | [a6417cc3ac5445bba9730cea4e2b177d.json](../technique-receipts/a6417cc3ac5445bba9730cea4e2b177d.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **FAIL** | `-0.087` | 3.49 kJ | critic_valley_auc=0.4648, final_min_margin=-0.0874, finite_fraction=1, hq=0.9988 | [b36e4dc0a8ce40999d17586222c3974f.json](../technique-receipts/b36e4dc0a8ce40999d17586222c3974f.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **FAIL** | `-0.087` | 3.05 kJ | critic_valley_auc=0.4648, final_min_margin=-0.0874, finite_fraction=1, hq=0.9988 | [4d00fd2adb014806bc91635f6c2d6f50.json](../technique-receipts/4d00fd2adb014806bc91635f6c2d6f50.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **FAIL** | `-0.143` | 2.37 kJ | critic_valley_auc=0.4416, final_min_margin=-0.143, finite_fraction=1, hq=0.9988 | [1bfe09ffdf444eddb5e66d94d5ff7801.json](../technique-receipts/1bfe09ffdf444eddb5e66d94d5ff7801.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **FAIL** | `-0.143` | 2.58 kJ | critic_valley_auc=0.4416, final_min_margin=-0.143, finite_fraction=1, hq=0.9988 | [83c674c11734448fa278d6f494e6422c.json](../technique-receipts/83c674c11734448fa278d6f494e6422c.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **FAIL** | `-0.146` | 3.69 kJ | critic_valley_auc=0.3645, final_min_margin=-0.1456, finite_fraction=1, hq=0.9985 | [968473a14e134ce3b2d9c9f42aa802ab.json](../technique-receipts/968473a14e134ce3b2d9c9f42aa802ab.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **FAIL** | `-0.199` | 3.61 kJ | critic_valley_auc=0.5184, final_min_margin=-0.1989, finite_fraction=1, hq=0.9988 | [6c5cc379361e4e088e2828d63390c69a.json](../technique-receipts/6c5cc379361e4e088e2828d63390c69a.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **FAIL** | `-0.328` | 4.30 kJ | critic_valley_auc=0.5884, final_min_margin=-0.3077, finite_fraction=1, hq=0.9897 | [38a97d041df84533b136ca1375a266ff.json](../technique-receipts/38a97d041df84533b136ca1375a266ff.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law4_cond_swap_deep_critic_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "fl_law4_cond_swap_deep_critic_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/task-documentation/fl_law4_cond_swap_deep_critic_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
