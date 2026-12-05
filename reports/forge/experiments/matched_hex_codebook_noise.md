<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Matched hexagonal codebook recovery at zero and positive jitter (`matched_hex_codebook_noise`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`preserve_codebook_recovery_across_noise_scales`](../LAWS_HUB.md#cap-preserve_codebook_recovery_across_noise_scales) · **Exercises:** [`resolve_noisy_discrete_atomic_support`](../LAWS_HUB.md#cap-resolve_noisy_discrete_atomic_support), [`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(isolates)* |
| **Edge Cases** | `matched-observation-noise` `skewed-codebook` `shared-atom-coverage` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `matched_codebook` / `matched_hex_codebook_noise` |
| **Prior** | `mog` (sigma=`0.01`, standardize=`False`) |
| **Update Budget** | `1600` steps |

## What This Experiment Tests

Train two copies on identical hexagonal atom identities with zero and 2% within-atom jitter. Measure how many of the same atoms both recover and how closely their mass profiles agree.

[Research readout](../matched-codebook-noise/README.md)

> [!NOTE]
> **Protocol notes:** One seed-0 paired diagnostic with 1,600 updates per arm and 4,096 clean live samples per observation. The final five of 24 observations must all meet the gates.

## Problem Capabilities

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`preserve_codebook_recovery_across_noise_scales`](../LAWS_HUB.md#cap-preserve_codebook_recovery_across_noise_scales) — Codebook Recovery Across Noise Scales** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Preserve codebook coverage and mass fidelity as observation noise increases from zero through small positive fractions of the inter-atom separation on the same target codebook.
  Declared gate metrics include `shared_atom_recall`, `max_mass_tv`, `cross_endpoint_mass_tv`, `max_rms_nearest_dist`, `max_outlier_rate`.

### Exercises (Contextual)

- **[`resolve_noisy_discrete_atomic_support`](../LAWS_HUB.md#cap-resolve_noisy_discrete_atomic_support) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
- **[`represent_disconnected_multimodal_support`](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) — Disconnected Multimodal Support Representation** (`generative`) ([theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` ([Law 1.1a theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Isolates` ([Law 1.2 theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Isolates` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Edge-case tags:** `matched-observation-noise`, `skewed-codebook`, `shared-atom-coverage`

## Common Failure Mode

Disjoint omitted atoms or a changed mass profile can defeat recovery across endpoints even when each arm looks individually plausible.

## Visual Schematic

![Target and protocol schematic for matched_hex_codebook_noise](assets/matched_hex_codebook_noise.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.01, P=160, z=4)"] --> G["Generator: 3L MLP (h=128)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: matched_hex_codebook_noise (1600 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.01`, standardize=`False`) |
| Update Budget | `1600` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=160` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=simple_mlp, hidden=128, layers=3, out_dim=2, in_dim=2, fourier=3` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `matched_codebook_noise_diagnostic` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `min_finite_fraction` | `==` | `1.0` |
| `shared_atom_recall` | `>=` | `0.96` |
| `max_mass_tv` | `<=` | `0.15` |
| `cross_endpoint_mass_tv` | `<=` | `0.1` |
| `max_rms_nearest_dist` | `<=` | `0.08` |
| `max_outlier_rate` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0) | — |
| **Unified** | `unified-v17` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-09ccd56831f0) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0) | — |

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view matched_codebook_noise_diagnostic --candidate unified-v12 --tasks matched_hex_codebook_noise
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/matched_hex_codebook_noise.json](../../../configs/forge/tasks/matched_hex_codebook_noise.json)
- Source code: [benchmarks/toy_audit/api_matched_codebook.py](../../../benchmarks/toy_audit/api_matched_codebook.py)
- Source code: [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py)
- Source code: [experiments/forge/matched_codebook.py](../../../experiments/forge/matched_codebook.py)
- Source code: [experiments/forge/matched_codebook_evidence.py](../../../experiments/forge/matched_codebook_evidence.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/matched_hex_codebook_noise.json](../../../configs/forge/tasks/matched_hex_codebook_noise.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/matched_hex_codebook_noise.json](../../../configs/forge/task-documentation/matched_hex_codebook_noise.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_matched_codebook.py](../../../benchmarks/toy_audit/api_matched_codebook.py) (AST symbols: `__doc__`, `THRESHOLDS`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_four_laws_123.py](../../../benchmarks/toy_audit/api_four_laws_123.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/matched_codebook.py](../../../experiments/forge/matched_codebook.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/matched_codebook_evidence.py](../../../experiments/forge/matched_codebook_evidence.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
