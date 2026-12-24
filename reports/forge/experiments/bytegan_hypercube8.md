<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# ByteGAN: 256-Mode 8D Binary Hypercube Codebook (`bytegan_hypercube8`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Direct tests** | [Can every byte get its own distinct code?](../capabilities/recover_exact_discrete_codebook.md) |
| **Context only** | [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `discrete-atomic` `8d-hypercube` `exact-capacity-prior` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `bytegan` / `bytegan_hypercube8` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `4000` steps |

## What This Experiment Tests

Tests exact discrete atomic bijection on all 256 uniform uint8 bytes encoded at the corners of {-1, +1}^8 using an exact-capacity 256-particle zero-sigma prior: requires 256/256 unique valid bytes, zero collisions, and rms_bit_error <= 0.12.

> [!NOTE]
> **Protocol notes:** Tier-2 stretch task and Four Laws Adherence Law 1 anchor (4,000 updates, zero-sigma 256-particle prior).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`recover_exact_discrete_codebook`](../capabilities/recover_exact_discrete_codebook.md) — Exact Discrete Codebook Recovery** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover every symbol of a finite noiseless target with a distinct valid generated code at the declared capacity and decoding tolerance.
  Declared gate metrics include `valid_unique_bytes`, `valid_particle_fraction`, `rms_bit_error`.

### Exercises (Contextual)

- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`preserve_codebook_recovery_across_noise_scales`](../capabilities/preserve_codebook_recovery_across_noise_scales.md) — Codebook Recovery Across Noise Scales** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Preserve codebook coverage and mass fidelity as observation noise increases from zero through small positive fractions of the inter-atom separation on the same target codebook.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` [Can every byte get its own distinct code?](../capabilities/recover_exact_discrete_codebook.md) · `Exercises` [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `discrete-atomic`, `8d-hypercube`, `exact-capacity-prior`

## Common Failure Mode

Without atomic bijection support, streaming prototype priors suffer collisions and collapse to ~139/256 unique bytes (as historically observed on `unified-v12` before opt-in `feydy_atomic`).

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Exact-capacity discrete codebook learning (256 particles for 256 equiprobable corners of an 8-dimensional hypercube) has zero slack for collisions, orphan corners, faint-sign barycentric ghosts, or amplitude blowup. No ordinary selected-family full-budget CUDA measurement has been registered yet.

- *Recommended research focus:* Measure unchanged global family recipes on the `bytegan_stretch` diagnostic view under protocol seed 0 and diagnose whether failures stem from particle collisions, orphan modes, or bit-amplitude drift.

## Visual Schematic

![Target and protocol schematic for bytegan_hypercube8](assets/bytegan_hypercube8.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=256, z=8)"] --> G["Generator: 2L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: bytegan_hypercube8 (4000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `4000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=256` / `z_dim=8` |
| Sampling Law | `enumerated_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=2, out_dim=8, fourier=2` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic), `aligned-laws-v5` (T1 diagnostic), `bytegan_stretch` (T1 diagnostic), `discriminator_stability` (T2 required), `four-laws-adherence-v2` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `valid_particle_fraction` | `==` | `1.0` |
| `valid_unique_bytes` | `==` | `256` |
| `rms_bit_error` | `<=` | `0.12` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed bytegan_hypercube8 gates (5/5 terminal checks passed) | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/bytegan_hypercube8.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed bytegan_hypercube8 gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/bytegan_hypercube8.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed valid_particle_fraction == 1.0, valid_unique_bytes == 256 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/bytegan_hypercube8.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **E22** | `e22` | `BLOCKED` | bytegan_hypercube8: clean/live scoring has no declared policy-control evidence and served- | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | — |

### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.622` | 5.81 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [6c2eb84404934dce87f37dc94441e8a9.json](../technique-receipts/6c2eb84404934dce87f37dc94441e8a9.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.622` | 5.78 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [51a1bbe74a8f4694bc6821ddb7755009.json](../technique-receipts/51a1bbe74a8f4694bc6821ddb7755009.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.622` | 5.33 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [46c93586b7b54bb99af56d23da677299.json](../technique-receipts/46c93586b7b54bb99af56d23da677299.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.614` | 4.41 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6265, finite_fraction=1, latent_nn_hamming_mean=1.035 | [ae171148edb14bd795db017bdb88a2ed.json](../technique-receipts/ae171148edb14bd795db017bdb88a2ed.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.607` | 6.46 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6275, finite_fraction=1, latent_nn_hamming_mean=1.039 | [readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.605` | 7.44 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6055, finite_fraction=1, latent_nn_hamming_mean=1.07 | [b31ab156b42b4368a5f646c0b5a3bc57.json](../technique-receipts/b31ab156b42b4368a5f646c0b5a3bc57.json) |
| `unified-v19` | `unified` | NVIDIA L4 | `91679ec7` | **PASS** | `+0.596` | 6.76 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6441, finite_fraction=1, latent_nn_hamming_mean=1.07 | [readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json) |

### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)

*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.971` | 7.62 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.9714, finite_fraction=1, latent_nn_hamming_mean=1 | [979b9faca8414a4a8edb17a5f14dce05.json](../technique-receipts/979b9faca8414a4a8edb17a5f14dce05.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `1fb841ac` | **PASS** | `+0.968` | 10.68 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.9683, finite_fraction=1, latent_nn_hamming_mean=1 | [readout-1daae7030712a4eef8be4fbe.json](../records/readout-1daae7030712a4eef8be4fbe.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.622` | 5.81 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [6c2eb84404934dce87f37dc94441e8a9.json](../technique-receipts/6c2eb84404934dce87f37dc94441e8a9.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.622` | 5.78 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [51a1bbe74a8f4694bc6821ddb7755009.json](../technique-receipts/51a1bbe74a8f4694bc6821ddb7755009.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.622` | 5.33 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [46c93586b7b54bb99af56d23da677299.json](../technique-receipts/46c93586b7b54bb99af56d23da677299.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.614` | 4.93 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6265, finite_fraction=1, latent_nn_hamming_mean=1.035 | [6679ea6b69fd4be98ec10c62d0c41893.json](../technique-receipts/6679ea6b69fd4be98ec10c62d0c41893.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.614` | 4.41 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6265, finite_fraction=1, latent_nn_hamming_mean=1.035 | [ae171148edb14bd795db017bdb88a2ed.json](../technique-receipts/ae171148edb14bd795db017bdb88a2ed.json) |
| `unified-v16` | `unified` | NVIDIA RTX A6000 | `592d733c` | **PASS** | `+0.607` | 6.26 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6275, finite_fraction=1, latent_nn_hamming_mean=1.039 | [readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json) |
| `unified-v17` | `unified` | NVIDIA RTX A6000 | `4e999f2f` | **PASS** | `+0.607` | 6.46 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6275, finite_fraction=1, latent_nn_hamming_mean=1.039 | [readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.605` | 7.44 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6055, finite_fraction=1, latent_nn_hamming_mean=1.07 | [b31ab156b42b4368a5f646c0b5a3bc57.json](../technique-receipts/b31ab156b42b4368a5f646c0b5a3bc57.json) |
| `unified-v15` | `unified` | NVIDIA RTX A6000 | `71a16197` | **PASS** | `+0.603` | 6.23 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6337, finite_fraction=1, latent_nn_hamming_mean=1.031 | [readout-a46a31757d886cd253ca1716.json](../records/readout-a46a31757d886cd253ca1716.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.281` | 4.95 kJ | collision_count=60, final_min_margin=-0.2383, finite_fraction=1, latent_nn_hamming_mean=0.5703 | [e7fe0740270c474d85c4e8fedf88c210.json](../technique-receipts/e7fe0740270c474d85c4e8fedf88c210.json) |
| `wfr-core` | `wfr_core` | NVIDIA RTX A6000 | `b9ed6efa` | **FAIL** | `-0.285` | 6.01 kJ | collision_count=68, final_min_margin=-0.2852, finite_fraction=1, latent_nn_hamming_mean=0.5195 | [readout-f8b0220736a87ab39c69ea30.json](../records/readout-f8b0220736a87ab39c69ea30.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA RTX A6000 | `46c6e8ae` | **FAIL** | `-0.832` | 11.50 kJ | collision_count=213, final_min_margin=-0.832, finite_fraction=1, latent_nn_hamming_mean=0.07422 | [readout-10a88aa93ccce17fdc479ddd.json](../records/readout-10a88aa93ccce17fdc479ddd.json) |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | `+0.971` | 7.62 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.9714, finite_fraction=1, latent_nn_hamming_mean=1 | [979b9faca8414a4a8edb17a5f14dce05.json](../technique-receipts/979b9faca8414a4a8edb17a5f14dce05.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | `+0.622` | 5.81 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [6c2eb84404934dce87f37dc94441e8a9.json](../technique-receipts/6c2eb84404934dce87f37dc94441e8a9.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | `+0.622` | 5.78 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [51a1bbe74a8f4694bc6821ddb7755009.json](../technique-receipts/51a1bbe74a8f4694bc6821ddb7755009.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | `+0.622` | 5.33 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6278, finite_fraction=1, latent_nn_hamming_mean=1.059 | [46c93586b7b54bb99af56d23da677299.json](../technique-receipts/46c93586b7b54bb99af56d23da677299.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | `+0.614` | 4.93 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6265, finite_fraction=1, latent_nn_hamming_mean=1.035 | [6679ea6b69fd4be98ec10c62d0c41893.json](../technique-receipts/6679ea6b69fd4be98ec10c62d0c41893.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | `+0.614` | 4.41 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6265, finite_fraction=1, latent_nn_hamming_mean=1.035 | [ae171148edb14bd795db017bdb88a2ed.json](../technique-receipts/ae171148edb14bd795db017bdb88a2ed.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | `+0.605` | 7.44 kJ (J-to-PASS) | collision_count=0, final_min_margin=0.6055, finite_fraction=1, latent_nn_hamming_mean=1.07 | [b31ab156b42b4368a5f646c0b5a3bc57.json](../technique-receipts/b31ab156b42b4368a5f646c0b5a3bc57.json) |
| `axiom-v4` | `axiom` | NVIDIA L4 | `cf15177b` | **PASS** | — | 2.77 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.039, mass_tv=0 | [420a96196e63413faf636eea84e56e14.json](../technique-receipts/420a96196e63413faf636eea84e56e14.json) |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 8.04 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.035, mass_tv=0 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `84a96f24` | **PASS** | — | 3.09 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.094, mass_tv=0 | [ca97d2776d2e49fd9cc1cbf48045dab9.json](../technique-receipts/ca97d2776d2e49fd9cc1cbf48045dab9.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 6.44 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.02, mass_tv=0 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `unified-v13` | `unified` | NVIDIA L4 | `b3f40059` | **PASS** | — | 5.33 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.059, mass_tv=0 | [80dc3923025f41cab0e45b7caedc9f52.json](../technique-receipts/80dc3923025f41cab0e45b7caedc9f52.json) |
| `unified-v14` | `unified` | NVIDIA L4 | `265936a4` | **PASS** | — | 7.13 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.059, mass_tv=0 | [e613162ae630405b9b6b9b25c7702b83.json](../technique-receipts/e613162ae630405b9b6b9b25c7702b83.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 4.79 kJ (J-to-PASS) | collision_count=0, finite_fraction=1, latent_nn_hamming_mean=1.039, mass_tv=0 | [85a7ee516e4c4f3dac7bb10401c1764d.json](../technique-receipts/85a7ee516e4c4f3dac7bb10401c1764d.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | `-0.281` | 4.95 kJ | collision_count=60, final_min_margin=-0.2383, finite_fraction=1, latent_nn_hamming_mean=0.5703 | [e7fe0740270c474d85c4e8fedf88c210.json](../technique-receipts/e7fe0740270c474d85c4e8fedf88c210.json) |
| `atlas-particle-normal-v4` | `atlas` | NVIDIA L4 | `2804a5e9` | **FAIL** | — | 4.85 kJ | collision_count=251, finite_fraction=1, latent_nn_hamming_mean=0.02734, mass_tv=0.9512 | [29c63454d5264f249a9b3cdb9c3d3105.json](../technique-receipts/29c63454d5264f249a9b3cdb9c3d3105.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `5b648487` | **FAIL** | — | 6.30 kJ | collision_count=202, finite_fraction=1, latent_nn_hamming_mean=0.9844, mass_tv=0.7734 | [01d79df6167b485987a8b8c7b1c7ae11.json](../technique-receipts/01d79df6167b485987a8b8c7b1c7ae11.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `d01fe6f8` | **FAIL** | — | 5.44 kJ | collision_count=220, finite_fraction=1, latent_nn_hamming_mean=0.07422, mass_tv=0.8555 | [2bd9f00c704e4427af5d39533bb5bb0d.json](../technique-receipts/2bd9f00c704e4427af5d39533bb5bb0d.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7c868f9e` | **FAIL** | — | 7.91 kJ | collision_count=68, finite_fraction=1, latent_nn_hamming_mean=0.6641, mass_tv=0.3184 | [1e3d404cf45d4447976d18dafc3329d0.json](../technique-receipts/1e3d404cf45d4447976d18dafc3329d0.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `bbccd4a1` | **FAIL** | — | 4.84 kJ | collision_count=172, finite_fraction=1, latent_nn_hamming_mean=0.2031, mass_tv=0.6777 | [9f51b50fba5547ff8047c402d6995ef5.json](../technique-receipts/9f51b50fba5547ff8047c402d6995ef5.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `fcfc46cf` | **FAIL** | — | 2.70 kJ | collision_count=180, finite_fraction=1, latent_nn_hamming_mean=0.2812, mass_tv=0.7031 | [d70e447e7f29442b9a1c089171293e50.json](../technique-receipts/d70e447e7f29442b9a1c089171293e50.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `8b20500c` | **FAIL** | — | 2.98 kJ | collision_count=182, finite_fraction=1, latent_nn_hamming_mean=0.3047, mass_tv=0.7168 | [eba0337fea974ce79b6014be5984db0b.json](../technique-receipts/eba0337fea974ce79b6014be5984db0b.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `35364705` | **FAIL** | — | 2.06 kJ | collision_count=203, finite_fraction=1, latent_nn_hamming_mean=0.1523, mass_tv=0.7773 | [603658014ba445d2936e6291ff5722f3.json](../technique-receipts/603658014ba445d2936e6291ff5722f3.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `632c8cd2` | **FAIL** | — | 2.07 kJ | collision_count=202, finite_fraction=1, latent_nn_hamming_mean=0.2148, mass_tv=0.7031 | [db45cd86fb354b76899614af93ef1d83.json](../technique-receipts/db45cd86fb354b76899614af93ef1d83.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `f81a2da2` | **FAIL** | — | 15.10 kJ | collision_count=131, finite_fraction=1, latent_nn_hamming_mean=0.3398, mass_tv=0.4902 | [223f1f23f6c645638571613e8602c673.json](../technique-receipts/223f1f23f6c645638571613e8602c673.json) |
| `unified-v11` | `unified` | NVIDIA L4 | `f9c30105` | **FAIL** | — | 19.11 kJ | collision_count=111, finite_fraction=1, latent_nn_hamming_mean=0.2891, mass_tv=0.418 | [a6b4d33aba6943eda1e376b0bf5b844f.json](../technique-receipts/a6b4d33aba6943eda1e376b0bf5b844f.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `e6e775fc` | **FAIL** | — | 17.48 kJ | collision_count=101, finite_fraction=1, latent_nn_hamming_mean=0.3828, mass_tv=0.373 | [4cbcb43f206c4c668c381b268d433d50.json](../technique-receipts/4cbcb43f206c4c668c381b268d433d50.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../bytegan-stretch/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["bytegan_hypercube8"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/bytegan_hypercube8.json](../../../configs/forge/tasks/bytegan_hypercube8.json)
- Source code: [benchmarks/toy_audit/api_bytegan.py](../../../benchmarks/toy_audit/api_bytegan.py)
- Source code: [experiments/forge/bytegan.py](../../../experiments/forge/bytegan.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/bytegan_hypercube8.json](../../../configs/forge/tasks/bytegan_hypercube8.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/bytegan_hypercube8.json](../../../configs/forge/task-documentation/bytegan_hypercube8.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_bytegan.py](../../../benchmarks/toy_audit/api_bytegan.py) (AST symbols: `__doc__`, `THRESHOLDS`, `HOST_DEFINITIONS`)
- **Read-only Python AST source:** [experiments/forge/bytegan.py](../../../experiments/forge/bytegan.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
