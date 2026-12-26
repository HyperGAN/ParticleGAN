<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.3b Probe: Continuous 4-Mode Joint BiGAN Round-Trip Inversion (`fl_law3_bigan_continuous_inv`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) *(exercises)* |
| **Context only** | [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* |
| **Edge Cases** | `continuous-bigan-inversion` `discrete-center-snapping` `joint-encoder-discriminator` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_bigan_continuous_inv` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Standalone Law 3.3b bidirectional fiber inversion probe training a 4-mode continuous 2D joint BiGAN (G(z), E(x), D(x,z)) via public components, gating all 4 modes, sample quality (bigan_hq >= 0.88), and continuous intra-mode round-trip reconstruction G(E(x)) (bigan_recon_rmse <= 0.12).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 1,000 updates, B=64, P=64, public_components; decoupled from conditional tail fibers).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`invert_bidirectional_encoder_fibers`](../capabilities/invert_bidirectional_encoder_fibers.md) — Bidirectional Encoder Fiber Inversion & Posterior Preservation** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Maintain faithful bidirectional encoder-generator correspondence (E(x) <-> G(z)), including continuous intra-mode round-trip inversion G(E(x)) approx x without centroid snapping, discrete 1-to-1 bijection, and variational/autoencoder posterior non-collapse and KL-ELBO identity.

## Laws & Edge Cases Targeted

- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** — `Exercises` [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability))
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `continuous-bigan-inversion`, `discrete-center-snapping`, `joint-encoder-discriminator`

## Common Failure Mode

Snapping both coordinates to mode centers fails the reconstruction bound. Snapping a single coordinate can pass while losing that entire dimension of within-mode variation.

## Visual Schematic

![Target and protocol schematic for fl_law3_bigan_continuous_inv](assets/fl_law3_bigan_continuous_inv.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.1, P=64, z=2)"] --> G["Generator G(z)"]
    X["Real Data x"] --> E["Encoder E(x)"]
    G --> D["Joint Critic D(x, z)"]
    E --> D
    X --> D
    D --> Gate["Gate: fl_law3_bigan_continuous_inv (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.1`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=64` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=bigan_continuous_joint_mlp, hidden=64, layers=2, out_dim=2, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `bigan_modes` | `==` | `4` |
| `bigan_hq` | `>=` | `0.88` |
| `bigan_recon_rmse` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |
| **Unified** | `unified-v22` | `DIAG_PASS` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_bigan_continuous_inv) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/fl_law3_bigan_continuous_inv.gif) |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.072` | 1.47 kJ (J-to-PASS) | bigan_hq=0.9536, bigan_modes=4, bigan_recon_rmse=0.09461, final_min_margin=0.08365 | [5083343f60b244a6b4d82631d07202b5.json](../technique-receipts/5083343f60b244a6b4d82631d07202b5.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.057` | 1.12 kJ (J-to-PASS) | bigan_hq=0.9326, bigan_modes=4, bigan_recon_rmse=0.0846, final_min_margin=0.05979 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.041` | 946 J (J-to-PASS) | bigan_hq=0.9175, bigan_modes=4, bigan_recon_rmse=0.08254, final_min_margin=0.04259 | [79d393fc114a4267909ff829de21528b.json](../technique-receipts/79d393fc114a4267909ff829de21528b.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.041` | 1.26 kJ (J-to-PASS) | bigan_hq=0.938, bigan_modes=4, bigan_recon_rmse=0.08187, final_min_margin=0.0659 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.009` | 1.02 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [dc672a1896934ac9843730c61af3dce7.json](../technique-receipts/dc672a1896934ac9843730c61af3dce7.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.009` | 1.03 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [d80ef6044821459aac1250be4256ba6f.json](../technique-receipts/d80ef6044821459aac1250be4256ba6f.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.009` | 1.00 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [48dbf96ee378427d9305aec65e352109.json](../technique-receipts/48dbf96ee378427d9305aec65e352109.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.072` | 1.47 kJ (J-to-PASS) | bigan_hq=0.9536, bigan_modes=4, bigan_recon_rmse=0.09461, final_min_margin=0.08365 | [5083343f60b244a6b4d82631d07202b5.json](../technique-receipts/5083343f60b244a6b4d82631d07202b5.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.057` | 1.16 kJ (J-to-PASS) | bigan_hq=0.9326, bigan_modes=4, bigan_recon_rmse=0.0846, final_min_margin=0.05979 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.057` | 1.12 kJ (J-to-PASS) | bigan_hq=0.9326, bigan_modes=4, bigan_recon_rmse=0.0846, final_min_margin=0.05979 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.041` | 946 J (J-to-PASS) | bigan_hq=0.9175, bigan_modes=4, bigan_recon_rmse=0.08254, final_min_margin=0.04259 | [79d393fc114a4267909ff829de21528b.json](../technique-receipts/79d393fc114a4267909ff829de21528b.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.009` | 1.02 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [dc672a1896934ac9843730c61af3dce7.json](../technique-receipts/dc672a1896934ac9843730c61af3dce7.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.009` | 1.03 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [d80ef6044821459aac1250be4256ba6f.json](../technique-receipts/d80ef6044821459aac1250be4256ba6f.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.009` | 1.00 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [48dbf96ee378427d9305aec65e352109.json](../technique-receipts/48dbf96ee378427d9305aec65e352109.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.330` | 2.55 kJ | bigan_hq=0.6001, bigan_modes=4, bigan_recon_rmse=0.06261, final_min_margin=-0.3181 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **FAIL** | `-1.434` | 2.55 kJ | bigan_hq=0.979, bigan_modes=4, bigan_recon_rmse=0.1678, final_min_margin=-0.3987 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-2.506` | 2.34 kJ | bigan_hq=0.8896, bigan_modes=4, bigan_recon_rmse=0.3852, final_min_margin=-2.21 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **FAIL** | `-13.824` | 2.69 kJ | bigan_hq=0.03613, bigan_modes=0, bigan_recon_rmse=1.779, final_min_margin=-13.82 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.072` | 1.47 kJ (J-to-PASS) | bigan_hq=0.9536, bigan_modes=4, bigan_recon_rmse=0.09461, final_min_margin=0.08365 | [5083343f60b244a6b4d82631d07202b5.json](../technique-receipts/5083343f60b244a6b4d82631d07202b5.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.041` | 946 J (J-to-PASS) | bigan_hq=0.9175, bigan_modes=4, bigan_recon_rmse=0.08254, final_min_margin=0.04259 | [79d393fc114a4267909ff829de21528b.json](../technique-receipts/79d393fc114a4267909ff829de21528b.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.009` | 1.02 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [dc672a1896934ac9843730c61af3dce7.json](../technique-receipts/dc672a1896934ac9843730c61af3dce7.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.009` | 1.03 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [d80ef6044821459aac1250be4256ba6f.json](../technique-receipts/d80ef6044821459aac1250be4256ba6f.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.009` | 1.00 kJ (J-to-PASS) | bigan_hq=0.9009, bigan_modes=4, bigan_recon_rmse=0.08928, final_min_margin=0.02373 | [48dbf96ee378427d9305aec65e352109.json](../technique-receipts/48dbf96ee378427d9305aec65e352109.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["fl_law3_bigan_continuous_inv"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view aligned-laws-v4 --all-tiers | jq '.tasks[] | select(.task == "fl_law3_bigan_continuous_inv")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law3_bigan_continuous_inv.json](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law3_bigan_continuous_inv.json](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law3_bigan_continuous_inv.json](../../../configs/forge/task-documentation/fl_law3_bigan_continuous_inv.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_123.py](../../../benchmarks/toy_audit/api_aligned_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
