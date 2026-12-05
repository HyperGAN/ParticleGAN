<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Categorical encoder posterior odds on two latent causes (`cap_encoder_posterior_odds`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) *(isolates)* |
| **Problem Capabilities** | **Isolates:** [`invert_bidirectional_encoder_fibers`](../LAWS_HUB.md#cap-invert_bidirectional_encoder_fibers) · **Exercises:** *(none)* |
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

*Implementation-independent problem-side capabilities demanded by this task (laws and principles below are derived dynamically via `configs/forge/laws.json`):*

### Isolates (Discriminating)

- **[`invert_bidirectional_encoder_fibers`](../LAWS_HUB.md#cap-invert_bidirectional_encoder_fibers) — Bidirectional Encoder Fiber Inversion & Posterior Preservation** (`generative`) ([theory](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)) — Maintain faithful bidirectional encoder-generator correspondence (E(x) <-> G(z)), including continuous intra-mode round-trip inversion G(E(x)) approx x without centroid snapping, discrete 1-to-1 bijection, and variational/autoencoder posterior non-collapse and KL-ELBO identity.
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

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

[Research readout and reproduction instructions](../encoder-posterior-odds/README.md)

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_encoder_posterior_odds"]'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_encoder_posterior_odds.json](../../../configs/forge/tasks/cap_encoder_posterior_odds.json)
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
