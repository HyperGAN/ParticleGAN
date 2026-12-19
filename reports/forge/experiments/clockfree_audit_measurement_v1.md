<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Clock-Free & Restart Invariance Measurement (`clockfree_audit_measurement_v1`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) *(isolates)* |
| **Direct tests** | [Does the training path depend on the clock or a restart?](../capabilities/preserve_clockfree_restart_invariance.md) |
| **Theory Domains** | [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(isolates)* |
| **Edge Cases** | `clock-invariance` `restart-parity` `state-hygiene` |
| **Primary View (`discriminator_stability`)** | Tier 1 (required) |
| **Fixed Full-Suite Denominator** | Yes (77-test active runnable denominator) |
| **Adapter / Domain** | `clockfree_audit` / `clockfree_parity` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `24` steps |

## What This Experiment Tests

Diagnostic measurement version of `clockfree_audit` that executes all four clock/restart parity perturbations even on explicitly scheduled recipes so hidden clock dependencies are transparently measured rather than refused.

> [!NOTE]
> **Protocol notes:** Tier-1 diagnostic and Four Laws Adherence Law 4 anchor; pins `clockfree_audit.json` verbatim.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- **[`preserve_clockfree_restart_invariance`](../capabilities/preserve_clockfree_restart_invariance.md) — Horizon-Free & Checkpoint-Restart Invariance** (`general_dl`) ([theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Maintain strictly horizon-free, step-counter-free learning dynamics whose trajectories remain invariant under horizon perturbations, step-label shifts, and checkpoint-and-resume continuation across phase boundaries.
  Declared gate metrics include `parity.step_label`, `parity.horizon`, `parity.evaluation_cadence`, `parity.restart`.

### Exercises (Contextual)

- *(None)*

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Isolates` ([Law 4.2 theory](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Isolates` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Edge-case tags:** `clock-invariance`, `restart-parity`, `state-hygiene`

## Common Failure Mode

Scheduled baselines (e.g., cosine decay or lazy penalty intervals) diverge across horizon and step-label perturbations, exposing non-stationary clock dependence.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): The recorded scheduled K3P, KA2, R1/R2 and GAN v3 recipes depend on step or horizon through annealing. Good numerical fits do not satisfy this separate invariance requirement.

- *Recommended research focus:* Use saved internal state rather than external labels for adaptation, or explicitly version the desired policy. Do not silently treat an annealed recipe as clock-free.

## Visual Schematic

![Target and protocol schematic for clockfree_audit_measurement_v1](assets/clockfree_audit_measurement_v1.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025, P=16, z=2)"] --> R["Reference Run (24 steps)"]
    R --> C1["Perturb: Step Label (+8192)"]
    R --> C2["Perturb: Horizon (4096)"]
    R --> C3["Perturb: Eval Cadence"]
    R --> C4["Perturb: Checkpoint Restart"]
    C1 --> H["Exact State-Hash Parity Gate"]
    C2 --> H
    C3 --> H
    C4 --> H
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `24` steps |
| Batch Size | `8` |
| Particles / Latent Dim | `P=16` / `z_dim=2` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `fourier=2, hidden=16, layers=2` |
| Assigned Views | `clockfree_continuous` (T1 required), `discriminator_stability` (T1 required), `four-laws-adherence-v2` (T1 diagnostic), `t4-strange-architectures-v1` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `parity.step_label` | `==` | `exact state hash` |
| `parity.horizon` | `==` | `exact state hash` |
| `parity.evaluation_cadence` | `==` | `exact state hash` |
| `parity.restart` | `==` | `exact state hash` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Atlas** | `atlas-particle-normal-v4` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/atlas/atlas-particle-normal-v4/clockfree_audit_measurement_v1.gif) |
| **Axiom** | `axiom-v6` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/clockfree_audit_measurement_v1.gif) |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bcap-pure/recipe-prior-refactor-bcap-pure-v1/clockfree_audit_measurement_v1.gif) |
| **BISPF** | `bispf-optimized-quintic-v1` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/bispf/bispf-optimized-quintic-v1/clockfree_audit_measurement_v1.gif) |
| **EMPF** | `empf-v8` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/empf/empf-v8/clockfree_audit_measurement_v1.gif) |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | **FAIL** | step_label changed the update or common-prefix state | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/release07-gan-v3/recipe-prior-refactor-release07-gan-v3-v1/clockfree_audit_measurement_v1.gif) |
| **K3P** | `recipe-prior-refactor-k3p-v1` | **FAIL** | step_label changed the update or common-prefix state | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/k3p/recipe-prior-refactor-k3p-v1/clockfree_audit_measurement_v1.gif) |
| **KA2** | `recipe-prior-refactor-ka2-v1` | **FAIL** | step_label changed the update or common-prefix state | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/ka2/recipe-prior-refactor-ka2-v1/clockfree_audit_measurement_v1.gif) |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | **FAIL** | step_label changed the update or common-prefix state | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/r1r2/recipe-prior-refactor-r1r2-v1/clockfree_audit_measurement_v1.gif) |
| **RHBI** | `rhbi-v12` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/rhbi/rhbi-v12/clockfree_audit_measurement_v1.gif) |
| **Unified** | `unified-v21` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/clockfree_audit_measurement_v1.gif) |
| **WFR-Core** | `wfr-core` | **PASS** | declared state/horizon/cadence/restart comparisons agree; source audit bound | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/clockfree_audit_measurement_v1.gif) |
| **E22** | `e22` | `BLOCKED` | clockfree_audit_measurement_v1: clean/live scoring has no declared policy-control evidence | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v4` | `axiom` | NVIDIA RTX A6000 | `0e31275c` | **PASS** | — | 342 J | parity_comparisons=4 | [readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json) |
| `axiom-v5` | `axiom` | NVIDIA L4 | `b63d3c0d` | **PASS** | — | 120 J | parity_comparisons=4 | [a3745a0e1b004aaaa5925f3609676ef2.json](../technique-receipts/a3745a0e1b004aaaa5925f3609676ef2.json) |
| `axiom-v6` | `axiom` | NVIDIA RTX A6000 | `29cfbe70` | **PASS** | — | 185 J | parity_comparisons=4 | [readout-69f7d043a14e2780fb2cdd4a.json](../records/readout-69f7d043a14e2780fb2cdd4a.json) |
| `bispf-optimized-quintic-v1` | `bispf` | NVIDIA L4 | `965fc8f0` | **PASS** | — | 63 J | parity_comparisons=4 | [9972ce079bfd4e819394a65269fec2f9.json](../technique-receipts/9972ce079bfd4e819394a65269fec2f9.json) |
| `empf-v8` | `empf` | NVIDIA L4 | `901ea8f3` | **PASS** | — | 66 J | parity_comparisons=4 | [16281b1549d34d3983f9a75dc88a4aee.json](../technique-receipts/16281b1549d34d3983f9a75dc88a4aee.json) |
| `law4-energy-v11` | `unified` | NVIDIA L4 | `6164a16a` | **PASS** | — | 76 J | parity_comparisons=4 | [764aa2f860084bb79dc376e84b46b560.json](../technique-receipts/764aa2f860084bb79dc376e84b46b560.json) |
| `minimal-v2` | `minimal` | NVIDIA L4 | `7a2805eb` | **PASS** | — | 112 J | parity_comparisons=4 | [f93d7a2caf7b458b9a62d99f4b5bac66.json](../technique-receipts/f93d7a2caf7b458b9a62d99f4b5bac66.json) |
| `recipe-prior-refactor-bcap-pure-v1` | `bcap-dualnorm` | NVIDIA L4 | `ab69cbd5` | **PASS** | — | 53 J | parity_comparisons=4 | [f067607db4a7460a8083e24942647c28.json](../technique-receipts/f067607db4a7460a8083e24942647c28.json) |
| `rhbi-v12` | `rhbi` | NVIDIA L4 | `6dcc6e50` | **PASS** | — | 77 J | parity_comparisons=4 | [cb8d592efccb441ba4f9bc4748817198.json](../technique-receipts/cb8d592efccb441ba4f9bc4748817198.json) |
| `unified-v12` | `unified` | NVIDIA L4 | `34d0c04a` | **PASS** | — | 88 J | parity_comparisons=4 | [df76048f9461415b85ea0d921e20f419.json](../technique-receipts/df76048f9461415b85ea0d921e20f419.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 104 J | parity_comparisons=4 | [afd769e9e74b4c6589e6ec0a4fe142a2.json](../technique-receipts/afd769e9e74b4c6589e6ec0a4fe142a2.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 108 J | parity_comparisons=4 | [818e8bd8a20d4296b229817d182eca80.json](../technique-receipts/818e8bd8a20d4296b229817d182eca80.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 101 J | parity_comparisons=4 | [6d78e33a51314bad892b11b162d561dd.json](../technique-receipts/6d78e33a51314bad892b11b162d561dd.json) |
| `recipe-prior-refactor-k3p-v1` | `k3p` | NVIDIA L4 | `08c3d754` | **FAIL** | — | 57 J | — | [b18d2f813f4d480284c28682171a503e.json](../technique-receipts/b18d2f813f4d480284c28682171a503e.json) |
| `recipe-prior-refactor-ka2-v1` | `ka2` | NVIDIA L4 | `2dfa4d81` | **FAIL** | — | 56 J | — | [3ab00aec6eb8478bac415e1c1da17437.json](../technique-receipts/3ab00aec6eb8478bac415e1c1da17437.json) |
| `recipe-prior-refactor-r1r2-v1` | `r1r2` | NVIDIA L4 | `ae60fe82` | **FAIL** | — | 48 J | — | [6b3380a68d794fdfb95625bec64fcbf1.json](../technique-receipts/6b3380a68d794fdfb95625bec64fcbf1.json) |
| `recipe-prior-refactor-release07-gan-v3-v1` | `release07-gan-v3` | NVIDIA L4 | `e9b4ef6a` | **FAIL** | — | 53 J | — | [ebc6818b717440d48a490acb2c55d020.json](../technique-receipts/ebc6818b717440d48a490acb2c55d020.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["clockfree_audit_measurement_v1"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v21 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "clockfree_audit_measurement_v1")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/clockfree_audit_measurement_v1.json](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/clockfree_audit_measurement_v1.json](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/clockfree_audit_measurement_v1.json](../../../configs/forge/task-documentation/clockfree_audit_measurement_v1.json)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
