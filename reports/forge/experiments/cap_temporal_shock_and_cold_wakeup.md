<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Capability Probe: Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup (`cap_temporal_shock_and_cold_wakeup`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) |
| **Context only** | [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) |
| **Theory Domains** | [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Cross-Cutting Principles** | [`gauge-invariance`](../LAWS_HUB.md#principle-gauge-invariance) |
| **Edge Cases** | `non-stationary-scale-shock` `late-cold-coordinate-wakeup` `peak-norm-freeze` `output-only-metrics` |
| **Primary View (`discriminator_stability`)** | Tier 1 (stretch) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `capability_probe` / `cap_temporal_shock_and_cold_wakeup` |
| **Prior** | `mog` (sigma=`0.05`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Explicitly scoped non-stationary two-arm public-API toy probe (strictly outside stationary views, 100% output-space metrics): Arm A trains on a 2D 4-corner Gaussian at scale 10.0 for 400 steps then jumps abruptly 1000x down to scale 0.01 at step 401; Arm B holds coordinate x_2 identically zero for 400 steps before activating symmetrically at step 401, gating both post-transition 4-mode recovery and bounded immediate wakeup excursion.

> [!NOTE]
> **Protocol notes:** Explicit non-stationary temporal-filtering capability probe (1,000 updates, transition at step 401, B=128, P=128, MoG prior sigma=0.05, protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs across the step 400->401 boundary, actual-training goal.gif).

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`filter_nonstationary_shocks_and_cold_wakeups`](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) — Non-Stationary Scale-Shock, Ramp vs. Spike & Cold-Wakeup Filtering** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Recover rapidly from abrupt sustained magnitude shifts, reject isolated 1-step transient spikes while adapting rapidly to confirmed multi-step upward curvature ramps, and bound both early and late sparse cold-coordinate wakeup amplification.
  Declared gate metrics include `shock_modes`, `shock_hq`, `shock_var_ratio_err`, `wakeup_modes`, `wakeup_hq`, `wakeup_excursion_ratio`.

### Exercises (Contextual)

- **[`preserve_multi_decade_scale_homogeneity`](../capabilities/preserve_multi_decade_scale_homogeneity.md) — Multi-Decade Coordinate & Gradient Scale Homogeneity** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Produce trajectory degree-0 scale-invariant learning dynamics across many orders of magnitude in coordinate and gradient scale while simultaneously escaping vanishing saturation rails and settling smoothly at equilibrium without fixed additive-floor deadlocks or memoryless limit-cycle chatter.

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) · `Exercises` [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance))
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Cross-Cutting Principle [Coordinate, Representation & Gauge Invariance](../LAWS_HUB.md#principle-gauge-invariance)** (`gauge-invariance`) — `Exercises` ([gauge-invariance theory](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) — Do coordinate rescalings, orthogonal rotations, tensor reshapes, redundant network reparameterizations, or additive potential shifts leave trajectories in probability-distribution space invariant?
- **Edge-case tags:** `non-stationary-scale-shock`, `late-cold-coordinate-wakeup`, `peak-norm-freeze`, `output-only-metrics`

## Common Failure Mode

Monotonic peak-norm filters or sluggish second-moment trackers freeze after the 1000x downward shock (failing shock_modes/shock_hq); unguarded late cold-coordinate wakeups suffer the (1 - beta_1)/sqrt(1 - beta_2) step explosion on x_2 (failing wakeup_excursion_ratio <= 3.5) or fail to activate x_2.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Slow exponential moving averages or unadapted second-moment buffers retain stale 10^6x variance memory after a 1000x downward scale shock (freezing step sizes) or explode when a previously cold zero-variance coordinate wakes up with tiny denominator state.

- *Recommended research focus:* Design a scale-homogeneous, clock-free temporal filter that tracks abrupt 1000x downward scale shocks and bounds cold-coordinate wakeups without breaking stationary stability or restart invariance.

## Visual Schematic

![Target and protocol schematic for cap_temporal_shock_and_cold_wakeup](assets/cap_temporal_shock_and_cold_wakeup.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.05, P=128, z=2)"] --> G["Generator: 2L MLP (h=64)"]
    G --> M["Target Shift @ Step 401"]
    M --> D["Critic D(x)"]
    D --> Gate["Gate: cap_temporal_shock_and_cold_wakeup (1000 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.05`, standardize=`False`) |
| Update Budget | `1000` steps |
| Batch Size | `128` |
| Particles / Latent Dim | `P=128` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `family=paired_nonstationary_mlp, hidden=64, layers=2, dim=2, fourier=0` |
| Shift Step | `401` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `discriminator_stability` (T1 stretch) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `shock_modes` | `==` | `4` |
| `shock_hq` | `>=` | `0.85` |
| `shock_var_ratio_err` | `<=` | `0.3` |
| `wakeup_modes` | `==` | `4` |
| `wakeup_hq` | `>=` | `0.85` |
| `wakeup_excursion_ratio` | `<=` | `3.5` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3, wakeup_modes == 4, wakeup_hq >= 0.85 | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/cap_temporal_shock_and_cold_wakeup.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3, wakeup_modes == 4, wakeup_hq >= 0.85 | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3, wakeup_hq >= 0.85 | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **EMPF** | `empf-v8` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/cap_temporal_shock_and_cold_wakeup.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/cap_temporal_shock_and_cold_wakeup.gif) |
| **RHBI** | `rhbi-v12` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3 | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/cap_temporal_shock_and_cold_wakeup.gif) |
| **Unified** | `unified-v21` | **PASS** | recomputed cap_temporal_shock_and_cold_wakeup gates (5/5 terminal checks passed) | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/cap_temporal_shock_and_cold_wakeup.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | Missed shock_modes == 4, shock_hq >= 0.85 | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/cap_temporal_shock_and_cold_wakeup.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `BLOCKED` | capability_probe task cap_temporal_shock_and_cold_wakeup requires effective mog(sigma=0.05 | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | — |
| **E22** | `e22` | `BLOCKED` | cap_temporal_shock_and_cold_wakeup: clean/live scoring has no declared policy-control evid | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | — |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["cap_temporal_shock_and_cold_wakeup"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "cap_temporal_shock_and_cold_wakeup")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json)
- Source code: [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py)
- Source code: [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/cap_temporal_shock_and_cold_wakeup.json](../../../configs/forge/task-documentation/cap_temporal_shock_and_cold_wakeup.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_capability_probes.py](../../../benchmarks/toy_audit/api_capability_probes.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/capability_probe_adapter.py](../../../experiments/forge/capability_probe_adapter.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
