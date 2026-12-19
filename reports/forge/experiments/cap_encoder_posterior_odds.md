<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Categorical encoder posterior odds on two latent causes (`cap_encoder_posterior_odds`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) *(isolates)* |
| **Direct tests** | [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md) |
| **Theory Domains** | [`identifiability`](../LAWS_HUB.md#domain-identifiability) *(isolates)* |
| **Edge Cases** | `likelihood-overlap` `same-particle-local-noise` `marginal-preserving-routing-damage` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `public_api_model_toy` / `encoder_posterior_odds` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `1200` steps |

## What This Experiment Tests

A fair choice between two latent codes gives exact posterior odds from their decoder likelihoods. The public encoder must match those conditional odds on held-out observations.

> [!NOTE]
> **Protocol notes:** Replay 25 live checkpoint states of the unchanged 1200-update categorical VAE. Score 4096 conditional pairs in each arm and enforce both mean total variation bounds for five terminal checks. Check sufficient informative and ambiguous pairs first.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`invert_bidirectional_encoder_fibers`](../capabilities/invert_bidirectional_encoder_fibers.md) — Bidirectional Encoder Fiber Inversion & Posterior Preservation** (`generative`) ([theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Maintain faithful bidirectional encoder-generator correspondence (E(x) <-> G(z)), including continuous intra-mode round-trip inversion G(E(x)) approx x without centroid snapping, discrete 1-to-1 bijection, and variational/autoencoder posterior non-collapse and KL-ELBO identity.
  Declared gate metrics include `different_rows_mean_tv`, `same_row_mean_tv`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** — `Isolates` ([Law 3.3b theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Theory Domain [Observation, Metric, and Fiber Identifiability](../LAWS_HUB.md#domain-identifiability)** (`identifiability`) — `Isolates` ([identifiability theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `likelihood-overlap`, `same-particle-local-noise`, `marginal-preserving-routing-damage`

## Common Failure Mode

A decoder can reconstruct its inputs while the encoder allocates incorrect relative mass to different latent causes. Preserving the pooled component distribution also permits this error.

## Visual Schematic

![Target and protocol schematic for cap_encoder_posterior_odds](assets/cap_encoder_posterior_odds.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=16, z=2)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: encoder_posterior_odds (1200 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `1200` steps |
| Batch Size | `64` |
| Particles / Latent Dim | `P=16` / `z_dim=2` |
| Sampling Law | `paired_latent_candidates_with_decoder_likelihood_and_encoder_routing` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Integrity Guards | `finite_state`, `rng_isolation`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised` |
| Assigned Views | `encoder_posterior_odds` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `different_rows_mean_tv` | `<=` | `0.1` |
| `same_row_mean_tv` | `<=` | `0.1` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **Axiom** | `axiom-v6` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **E22** | `e22` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |
| **Unified** | `unified-v21` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_encoder_posterior_odds) | — |
| **WFR-Core** | `wfr-core` | `NOT MEASURED` | No recorded result for this selected configuration and source. | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | — |

## Reproduce This Experiment

[Research readout and reproduction instructions](../encoder-posterior-odds/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_encoder_posterior_odds"]'
# Inspect the candidate, task, compute cohort and budget
python -m experiments.forge plan bispf-optimized-quintic-v1 --study bispf-categorical-posterior-odds-v1
# Execute the declared study
python -m experiments.forge run bispf-optimized-quintic-v1 --study bispf-categorical-posterior-odds-v1 --gpus cpu
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_encoder_posterior_odds.json](../../../configs/forge/tasks/cap_encoder_posterior_odds.json)
- Reproduction study: [bispf-categorical-posterior-odds-v1](../../../configs/forge/studies/bispf-categorical-posterior-odds-v1.json)
- Source code: [benchmarks/toy_audit/api_model_vae.py](../../../benchmarks/toy_audit/api_model_vae.py)
- Source code: [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py)
- Source code: [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py)
- Source code: [benchmarks/toy_audit/encoder_posterior_odds.py](../../../benchmarks/toy_audit/encoder_posterior_odds.py)
- Source code: [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py)
- Source code: [experiments/forge/encoder_posterior_odds.py](../../../experiments/forge/encoder_posterior_odds.py)
- Source code: [experiments/forge/model_toy_adapter.py](../../../experiments/forge/model_toy_adapter.py)
- Source code: [experiments/forge/observation_checkpoints.py](../../../experiments/forge/observation_checkpoints.py)
- Source code: [particlegan/policy.py](../../../particlegan/policy.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_encoder_posterior_odds.json](../../../configs/forge/tasks/cap_encoder_posterior_odds.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_encoder_posterior_odds.json](../../../configs/forge/task-documentation/cap_encoder_posterior_odds.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_model_vae.py](../../../benchmarks/toy_audit/api_model_vae.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_contract.py](../../../benchmarks/toy_audit/api_contract.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_run.py](../../../benchmarks/toy_audit/api_run.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/encoder_posterior_odds.py](../../../benchmarks/toy_audit/encoder_posterior_odds.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [benchmarks/toy_audit/reproducibility.py](../../../benchmarks/toy_audit/reproducibility.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/encoder_posterior_odds.py](../../../experiments/forge/encoder_posterior_odds.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/model_toy_adapter.py](../../../experiments/forge/model_toy_adapter.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [experiments/forge/observation_checkpoints.py](../../../experiments/forge/observation_checkpoints.py) (AST symbols: `__doc__`)
- **Read-only Python AST source:** [particlegan/policy.py](../../../particlegan/policy.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
