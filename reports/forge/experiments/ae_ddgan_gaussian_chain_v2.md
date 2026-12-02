<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain (`ae_ddgan_gaussian_chain_v2`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) · [Law 1.1a](../LAWS_HUB.md#law1_aniso) · [Law 4.3](../LAWS_HUB.md#law4_game) |
| **Edge Cases** | `conditional-chain` `latent-diffusion` `multi-objective-conflict` `oracle-free` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | Yes (60-test active runnable denominator) |
| **Adapter / Domain** | `public_api_model_toy_v2` / `transfer_sustained` |
| **Prior** | `mog` (sigma=`0.25`, standardize=`False`) |
| **Update Budget** | `2500` steps |

## What This Experiment Tests

Clean oracle-free v2 AE-DDGAN Gaussian chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and zero host-owned whitening, target-mean cluster tethering, or div_loss.

> [!NOTE]
> **Protocol notes:** Four Laws Adherence v2 Law 3 anchor (2,500 updates, 600s timeout); preserves legacy model_ae_ddgan_gaussian_chain untouched.

## Laws & Edge Cases Targeted

- **[Law 3.3a: Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#law3_cond_fiber)** ([Law 3.3a theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** ([Law 1.1a theory](../../../docs/four-laws.md#law-1--representational--chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** ([Law 4.3 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `conditional-chain`, `latent-diffusion`, `multi-objective-conflict`, `oracle-free`

## Common Failure Mode

Removing host-side cluster tethering exposes true AE-DDGAN coordinate drift: recipes must maintain faithful conditioned transition slices and ancestral distributions through the public API alone.

## Visual Schematic

![Target and protocol schematic for ae_ddgan_gaussian_chain_v2](assets/ae_ddgan_gaussian_chain_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    X["Real Data x0"] --> E["Particle AE Encoder E(x)"]
    E --> P["Prior: mog (sigma=0.25, P=128, z=4)"]
    P --> G["4-Step Latent DDGAN Chain G(x_t, z, t)"]
    G --> Dec["AE Decoder"]
    Dec --> D["Conditional Critic D(x_{t-1}, x_t, t)"]
    D --> Gate["Gate: transfer_sustained (2500 steps, 1 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.25`, standardize=`False`) |
| Update Budget | `2500` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=128` / `z_dim=4` |
| Sampling Law | `task_model_kernel_and_posterior_without_serving_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `final_projection_cdf` | `<=` | `0.2` |
| `final_normalized_mean` | `<=` | `0.45` |
| `final_covariance_eigen_min` | `>=` | `0.65` |
| `final_covariance_eigen_max` | `<=` | `1.4` |
| `t1_q0_projection_cdf` | `<=` | `0.26` |
| `t1_q0_normalized_mean` | `<=` | `0.65` |
| `t1_q0_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q0_covariance_eigen_max` | `<=` | `1.8` |
| `t1_q1_projection_cdf` | `<=` | `0.26` |
| `t1_q1_normalized_mean` | `<=` | `0.65` |
| `t1_q1_covariance_eigen_min` | `>=` | `0.4` |
| `t1_q1_covariance_eigen_max` | `<=` | `1.8` |
| `t2_q0_projection_cdf` | `<=` | `0.2` |
| `t2_q0_normalized_mean` | `<=` | `0.35` |
| `t2_q0_covariance_eigen_min` | `>=` | `0.6` |
| `t2_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t2_q1_projection_cdf` | `<=` | `0.2` |
| `t2_q1_normalized_mean` | `<=` | `0.35` |
| `t2_q1_covariance_eigen_min` | `>=` | `0.6` |
| `t2_q1_covariance_eigen_max` | `<=` | `1.4` |
| `t3_q0_projection_cdf` | `<=` | `0.12` |
| `t3_q0_normalized_mean` | `<=` | `0.25` |
| `t3_q0_covariance_eigen_min` | `>=` | `0.65` |
| `t3_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t3_q1_projection_cdf` | `<=` | `0.12` |
| `t3_q1_normalized_mean` | `<=` | `0.25` |
| `t3_q1_covariance_eigen_min` | `>=` | `0.65` |
| `t3_q1_covariance_eigen_max` | `<=` | `1.4` |
| `t4_q0_projection_cdf` | `<=` | `0.12` |
| `t4_q0_normalized_mean` | `<=` | `0.25` |
| `t4_q0_covariance_eigen_min` | `>=` | `0.65` |
| `t4_q0_covariance_eigen_max` | `<=` | `1.4` |
| `t4_q1_projection_cdf` | `<=` | `0.12` |
| `t4_q1_normalized_mean` | `<=` | `0.25` |
| `t4_q1_covariance_eigen_min` | `>=` | `0.65` |
| `t4_q1_covariance_eigen_max` | `<=` | `1.4` |
| `panel_count` | `==` | `8` |
| `samples_per_panel` | `>=` | `2048` |
| `paired_nmse` | `<=` | `0.1` |
| `paired_worst_axis_nrmse` | `<=` | `0.25` |
| `paired_shuffled_gain` | `>=` | `3.0` |
| `paired_reverse_steps` | `==` | `4` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Unified** | `unified-v15` | **PASS** | recomputed complete live curve and terminal suffix | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v15/ae_ddgan_gaussian_chain_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | **FAIL** | recomputed complete live curve and terminal suffix | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/ae_ddgan_gaussian_chain_v2.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **E22** | `e22` | `BLOCKED` | ae_ddgan_gaussian_chain_v2: clean/live scoring has no declared policy-control evidence and | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/ae_ddgan_gaussian_chain_v2.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `BLOCKED` | DDGAN caller-owned transition host does not bind adaptive row/serving/noise/transport/stri | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/ae_ddgan_gaussian_chain_v2.gif) |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/ae_ddgan_gaussian_chain_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | recomputed complete live curve and terminal suffix | [WFR-Core](../families/wfr_core.md#cohort-cuda-42a130a78fc3) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/ae_ddgan_gaussian_chain_v2.gif) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v11` | `unified` | NVIDIA L4 | `c6f6651e` | **PASS** | — | 8.63 kJ (J-to-PASS) | final_covariance_eigen_max=0.9428, final_covariance_eigen_min=0.9265, final_normalized_mean=0.03915, final_projection_cdf=0.03377 | [42a1db892453480b9b8d2ef04b5bf574.json](../technique-receipts/42a1db892453480b9b8d2ef04b5bf574.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 4.17 kJ (J-to-PASS) | final_covariance_eigen_max=0.9605, final_covariance_eigen_min=0.8782, final_normalized_mean=0.1048, final_projection_cdf=0.06108 | [089d7796a19446a893b8ee7cfd714acf.json](../technique-receipts/089d7796a19446a893b8ee7cfd714acf.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf6b5d98` | **FAIL** | — | 7.54 kJ | final_covariance_eigen_max=0.9594, final_covariance_eigen_min=0.8659, final_normalized_mean=0.01502, final_projection_cdf=0.04216 | [f5e78f4d23834e75b3e9961aab87e101.json](../technique-receipts/f5e78f4d23834e75b3e9961aab87e101.json) |
| `axiom-v6` | `axiom` | NVIDIA L4 | `f9361991` | **FAIL** | — | 10.43 kJ | final_covariance_eigen_max=0.7042, final_covariance_eigen_min=0.6529, final_normalized_mean=0.04004, final_projection_cdf=0.07513 | [e705c553a4c9438fb7cc1a5ed2f34bcc.json](../technique-receipts/e705c553a4c9438fb7cc1a5ed2f34bcc.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **FAIL** | — | 12.53 kJ | final_covariance_eigen_max=0.9298, final_covariance_eigen_min=0.8894, final_normalized_mean=0.1001, final_projection_cdf=0.05115 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `e30329d8` | **FAIL** | — | 4.06 kJ | final_covariance_eigen_max=0.9809, final_covariance_eigen_min=0.5678, final_normalized_mean=0.2326, final_projection_cdf=0.1583 | [49ede7701bce4303b21e09e1ea16498d.json](../technique-receipts/49ede7701bce4303b21e09e1ea16498d.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `374b2492` | **FAIL** | — | 3.27 kJ | final_covariance_eigen_max=1.324, final_covariance_eigen_min=0.6328, final_normalized_mean=0.6094, final_projection_cdf=0.2123 | [3d1dfef2c5df4807b5840ba35988cb64.json](../technique-receipts/3d1dfef2c5df4807b5840ba35988cb64.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `cc68bd15` | **FAIL** | — | 2.25 kJ | final_covariance_eigen_max=1.072, final_covariance_eigen_min=0.7876, final_normalized_mean=0.524, final_projection_cdf=0.1962 | [f4d034c2258346cfa0ce2dbf7f790b66.json](../technique-receipts/f4d034c2258346cfa0ce2dbf7f790b66.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `b4d5261a` | **FAIL** | — | 2.37 kJ | final_covariance_eigen_max=1.061, final_covariance_eigen_min=0.7316, final_normalized_mean=0.09696, final_projection_cdf=0.06021 | [d4a5c14e429f4e6a9cb10575cd652bdf.json](../technique-receipts/d4a5c14e429f4e6a9cb10575cd652bdf.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `37933515` | **FAIL** | — | 5.04 kJ | final_covariance_eigen_max=0.8775, final_covariance_eigen_min=0.7038, final_normalized_mean=0.05992, final_projection_cdf=0.07545 | [67b2e0a196654240a71924220fb36258.json](../technique-receipts/67b2e0a196654240a71924220fb36258.json) |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view discriminator_stability --candidate unified-v12 --tasks ae_ddgan_gaussian_chain_v2
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json)
- Source code: [benchmarks/toy_audit/api_model_ae_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ae_ddgan_v2.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_model_ae_ddgan.py](../../../benchmarks/toy_audit/api_model_ae_ddgan.py)
- Source code: [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py)
- Source code: [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/ae_ddgan_gaussian_chain_v2.json](../../../configs/forge/task-documentation/ae_ddgan_gaussian_chain_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ae_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ae_ddgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ae_ddgan.py](../../../benchmarks/toy_audit/api_model_ae_ddgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan.py](../../../benchmarks/toy_audit/api_model_ddgan.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_ddgan_v2.py](../../../benchmarks/toy_audit/api_model_ddgan_v2.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/model_toy_v2_adapter.py](../../../experiments/forge/model_toy_v2_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
