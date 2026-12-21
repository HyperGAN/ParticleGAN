<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap) (`five_word_joint_smoke_1800s`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 1.2](../LAWS_HUB.md#law1_chart) *(exercises)* · [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) *(exercises)* · [Law 5.2](../LAWS_HUB.md#law5_action) *(exercises)* |
| **Context only** | [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) · [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) · [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(exercises)* · [`energy-action`](../LAWS_HUB.md#domain-energy-action) *(exercises)* |
| **Edge Cases** | `discrete-vocabulary` `bidirectional-encoder` `exact-capacity-prior` |
| **Primary View (`discriminator_stability`)** | Tier 2 (required) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `word_joint` / `word_smoke` |
| **Prior** | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| **Update Budget** | `20001` steps |

## What This Experiment Tests

Calibrated 1,800-second wall-cap variant of `five_word_joint_smoke` testing whether public joint BiGAN training with 5 learned 2D particles acquires all five words and reconstructs every paired input at one independently confirmed state over 20,001 updates.

> [!NOTE]
> **Protocol notes:** Calibrated 1800s timeout variant preserving legacy `five_word_joint_smoke` at 900s byte-identical.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`resolve_noisy_discrete_atomic_support`](../capabilities/resolve_noisy_discrete_atomic_support.md) — Noisy Discrete Atomic Codebook Resolution** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Recover distinct atomic centers and their masses at the declared positive within-atom noise level, including low-frequency atoms on skewed codebooks.
- **[`invert_bidirectional_encoder_fibers`](../capabilities/invert_bidirectional_encoder_fibers.md) — Bidirectional Encoder Fiber Inversion & Posterior Preservation** (`generative`) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Maintain faithful bidirectional encoder-generator correspondence (E(x) <-> G(z)), including continuous intra-mode round-trip inversion G(E(x)) approx x without centroid snapping, discrete 1-to-1 bijection, and variational/autoencoder posterior non-collapse and KL-ELBO identity.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.
- **[`minimize_finite_horizon_energy_to_quality`](../capabilities/minimize_finite_horizon_energy_to_quality.md) — Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield** (`variational_work`) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)) — Reach and sustain declared target quality gates with minimal integrated cohort-isolated physical hardware energy (J-to-Q) and bounded update/wall-clock horizons without sacrificing mathematical validity or amortized reliability.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 1.2: Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)](../LAWS_HUB.md#law1_chart)** — `Exercises` [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** — `Exercises` [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) ([What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability))
- **[Law 5.2: Finite-Horizon J-to-Q & Amortized Suite Yield](../LAWS_HUB.md#law5_action)** — `Exercises` [How much energy does it take to reach and sustain quality?](../capabilities/minimize_finite_horizon_energy_to_quality.md) ([Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Exercises` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Energy-Optimal Learning (J-to-Q)](../LAWS_HUB.md#domain-energy-action)** (`energy-action`) — `Exercises` ([energy-action theory](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action)) — Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?
- **Edge-case tags:** `discrete-vocabulary`, `bidirectional-encoder`, `exact-capacity-prior`

## Common Failure Mode

Two words collide onto one particle or encoder inversion drifts before all five discrete words settle cleanly; separates true numerical failures from 900s wall-time timeouts on slower GPUs.

## Visual Schematic

![Target and protocol schematic for five_word_joint_smoke_1800s](assets/five_word_joint_smoke_1800s.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: particle_cloud (sigma=0.0, P=5, z=2)"] --> G["Generator G(z)"]
    X["Real Data x"] --> E["Encoder E(x)"]
    G --> D["Joint Critic D(x, z)"]
    E --> D
    X --> D
    D --> Gate["Gate: word_smoke (20001 steps, clean)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `particle_cloud` (sigma=`0.0`, standardize=`False`) |
| Update Budget | `20001` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=5` / `z_dim=2` |
| Sampling Law | `generated_and_paired_reconstructed_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `mechanism_exercised`, `rng_isolation`, `exact_optimizer_updates` |
| Assigned Views | `discriminator_stability` (T2 required), `r4-occam-ablation-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `sample_count` | `>=` | `1024` |
| `quality_fraction` | `>=` | `0.95` |
| `modes` | `==` | `5` |
| `mass_tv` | `<=` | `0.1` |
| `reconstruction_exact` | `==` | `1` |
| `minimum_reconstruction_token_probability` | `>=` | `0.9` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | any scheduled full joint pass plus independent same-state confirmation | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/five_word_joint_smoke_1800s.gif) |
| **Unified** | `unified-v21` | **PASS** | any scheduled full joint pass plus independent same-state confirmation | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_smoke_1800s) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/five_word_joint_smoke_1800s.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | any scheduled full joint pass plus independent same-state confirmation | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/five_word_joint_smoke_1800s.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **E22** | `e22` | `BLOCKED` | five_word_joint_smoke_1800s: clean/live scoring has no declared policy-control evidence an | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

[Research readout and reproduction instructions](../../axiom/axiom-v4-failure-analysis.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["five_word_joint_smoke_1800s"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/five_word_joint_smoke_1800s.json](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json)
- Source code: [benchmarks/toy_audit/api_images.py](../../../benchmarks/toy_audit/api_images.py)
- Source code: [benchmarks/locked_shared/baseline.py](../../../benchmarks/locked_shared/baseline.py)
- Source code: [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py)
- Source code: [benchmarks/toy_audit/definition_quality.py](../../../benchmarks/toy_audit/definition_quality.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py)
- Source code: [experiments/forge/behavior_adapters.py](../../../experiments/forge/behavior_adapters.py)
- Source code: [experiments/forge/word_adapter.py](../../../experiments/forge/word_adapter.py)
- Source code: [experiments/forge/word_tasks.py](../../../experiments/forge/word_tasks.py)
- Source code: [particlegan/conditional_transport.py](../../../particlegan/conditional_transport.py)
- Source code: [particlegan/kinetic_transport.py](../../../particlegan/kinetic_transport.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/five_word_joint_smoke_1800s.json](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/five_word_joint_smoke_1800s.json](../../../configs/forge/task-documentation/five_word_joint_smoke_1800s.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_images.py](../../../benchmarks/toy_audit/api_images.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/baseline.py](../../../benchmarks/locked_shared/baseline.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/locked_shared/observation.py](../../../benchmarks/locked_shared/observation.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/definition_quality.py](../../../benchmarks/toy_audit/definition_quality.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/transfer_suite/protocol.py](../../../benchmarks/transfer_suite/protocol.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/behavior_adapters.py](../../../experiments/forge/behavior_adapters.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/word_adapter.py](../../../experiments/forge/word_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/word_tasks.py](../../../experiments/forge/word_tasks.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/conditional_transport.py](../../../particlegan/conditional_transport.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/kinetic_transport.py](../../../particlegan/kinetic_transport.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
