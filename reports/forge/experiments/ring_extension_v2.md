<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# 8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300) (`ring_extension_v2`)

[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · [Inspect the task](#reproduce-this-experiment)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 1.1a](../LAWS_HUB.md#law1_aniso) *(exercises)* · [Law 4.2](../LAWS_HUB.md#law4_cond) *(exercises)* · [Law 4.3](../LAWS_HUB.md#law4_game) *(exercises)* |
| **Context only** | [Does the training path depend on the clock or a restart?](../capabilities/preserve_clockfree_restart_invariance.md) · [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) · [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) · [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) |
| **Theory Domains** | [`representational-chart`](../LAWS_HUB.md#domain-representational-chart) *(exercises)* · [`temporal-filtering`](../LAWS_HUB.md#domain-temporal-filtering) *(exercises)* · [`symplectic-game`](../LAWS_HUB.md#domain-symplectic-game) *(exercises)* |
| **Edge Cases** | `long-horizon-stability` `dense-convergence-gate` `mode-retention` |
| **Primary View (`discriminator_stability`)** | Tier 3 (required) |
| **Fixed Full-Suite Denominator** | Yes (86-test active runnable denominator) |
| **Adapter / Domain** | `ring_endurance` / `ring_extension` |
| **Prior** | `mog` (sigma=`0.025`, standardize=`False`) |
| **Update Budget** | `7500` steps |

## What This Experiment Tests

Standalone uninterrupted 8-mode 2D Gaussian ring endurance benchmark (up to 7,500 updates): enforces the full dense ConvergenceGate (start_step=1200, 200 consecutive confirmation checks within 4,800 settling steps, 1,200 consecutive hold checks, plus 300 immediate extension checks) without requiring separate ring_hold or mode_hold prerequisites.

> [!NOTE]
> **Protocol notes:** Tier-3 required standalone endurance task (v2); zero dependencies, full 200+1200+300 dense ConvergenceGate on clean live public prior samples.

## Problem Capabilities

A direct test isolates a capability by checking for shortcuts. A contextual task exercises the capability but leaves other explanations open. Select a capability to compare the evidence.

### Isolates (Discriminating)

- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*

### Exercises (Contextual)

- **[`preserve_clockfree_restart_invariance`](../capabilities/preserve_clockfree_restart_invariance.md) — Horizon-Free & Checkpoint-Restart Invariance** (`general_dl`) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Maintain strictly horizon-free, step-counter-free learning dynamics whose trajectories remain invariant under horizon perturbations, step-label shifts, and checkpoint-and-resume continuation across phase boundaries.
- **[`contract_pure_adversarial_rotation`](../capabilities/contract_pure_adversarial_rotation.md) — Pure Adversarial Symplectic Rotational Contraction** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Contract skew-symmetric rotational minimax orbits around adversarial equilibria (including overlapping or codimension-1 supports) without persistent limit cycles or momentum-shrunk stability ceiling divergence.
- **[`maintain_two_player_timescale_balance`](../capabilities/maintain_two_player_timescale_balance.md) — Closed-Loop Two-Player Timescale & Capacity Balance** (`adversarial`) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Maintain coupled equilibrium between severely mismatched adversarial players (e.g., > 600x capacity/gain imbalance or asymmetric minibatch gradient noise) without uncoupled rate modulation starving or saturating either player.
- **[`represent_disconnected_multimodal_support`](../capabilities/represent_disconnected_multimodal_support.md) — Disconnected Multimodal Support Representation** (`generative`) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Represent separated multimodal target distributions with full mode coverage, accurate mode-mass allocation (including unequal weights and small minibatches B < K), and minimal inter-mode valley ghost mass without excessive generator Lipschitz stretching.

## Laws & Edge Cases Targeted

- **[Law 1.1a: Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)](../LAWS_HUB.md#law1_aniso)** — `Exercises` [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md) ([Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy))
- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** — `Exercises` [Does the training path depend on the clock or a restart?](../capabilities/preserve_clockfree_restart_invariance.md) ([Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory))
- **[Law 4.3: Coupled Multi-Player & Multi-Objective Contraction](../LAWS_HUB.md#law4_game)** — `Exercises` [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md) [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md) ([Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics))
- **Theory Domain [Representational and Chart Economy](../LAWS_HUB.md#domain-representational-chart)** (`representational-chart`) — `Exercises` ([representational-chart theory](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)) — Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?
- **Theory Domain [Online Temporal Filtering and Scale Memory](../LAWS_HUB.md#domain-temporal-filtering)** (`temporal-filtering`) — `Exercises` ([temporal-filtering theory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) — Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?
- **Theory Domain [Symplectic Multi-Player and Multi-Objective Game Dynamics](../LAWS_HUB.md#domain-symplectic-game)** (`symplectic-game`) — `Exercises` ([symplectic-game theory](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) — Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?
- **Edge-case tags:** `long-horizon-stability`, `dense-convergence-gate`, `mode-retention`

## Common Failure Mode

Slow prior drift, step-size decay artifacts, or undamped minimax cycles cause delayed mode collapse or quality dips below 0.90 across the dense 1,700-step sustained window.

**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): Slow prior drift, step-size decay artifacts, or undamped minimax cycles cause delayed mode collapse or quality dips below 0.90 across the dense 1,700-step sustained window.

- *Recommended research focus:* Close the remaining numerical gate failures on ring_extension_v2 with one global recipe while preserving full-suite coverage.

## Visual Schematic

![Target and protocol schematic for ring_extension_v2](assets/ring_extension_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.025)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: ring_extension (7500 steps, clean)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.025`, standardize=`False`) |
| Update Budget | `7500` steps |
| Batch Size | `host-declared` |
| Particles / Latent Dim | `P=host` / `z_dim=host` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Assigned Views | `clockfree_continuous` (T3 required), `discriminator_stability` (T3 required), `formulation_comparison` (T3 required), `four-laws-adherence-v2` (T1 diagnostic), `host_profile_transfer` (T3 required) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `modes` | `==` | `8` |
| `hq` | `>=` | `0.9` |
| `hq` | `<=` | `1.0` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |
| --- | --- | :---: | --- | --- | --- |
| **Axiom** | `axiom-v6` | **PASS** | recomputed every extension observation without selecting another window | [Axiom](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/axiom/axiom-v6/ring_extension_v2.gif) |
| **Unified** | `unified-v22` | **PASS** | recomputed every extension observation without selecting another window | [Unified](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/unified/unified-v21/ring_extension_v2.gif) |
| **WFR-Core** | `wfr-core` | **FAIL** | first qualifying window failed acquisition or uninterrupted hold | [WFR-Core](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [HF GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/main/media/forge/leaderboard/wfr_core/wfr-core/ring_extension_v2.gif) |
| **Atlas** | `atlas-particle-normal-v4` | `NOT MEASURED` | no compatible result | [Atlas](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **BCAP** | `recipe-prior-refactor-bcap-pure-v1` | `NOT MEASURED` | no compatible result | [BCAP](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **BISPF** | `bispf-optimized-quintic-v1` | `NOT MEASURED` | no compatible result | [BISPF](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **E22** | `e22` | `BLOCKED` | ring_extension_v2: clean/live scoring has no declared policy-control evidence and served-s | [E22](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **EMPF** | `empf-v8` | `NOT MEASURED` | no compatible result | [EMPF](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **GAN v3 release 0.7** | `recipe-prior-refactor-release07-gan-v3-v1` | `NOT MEASURED` | no compatible result | [GAN v3 release 0.7](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **K3P** | `recipe-prior-refactor-k3p-v1` | `NOT MEASURED` | no compatible result | [K3P](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **KA2** | `recipe-prior-refactor-ka2-v1` | `NOT MEASURED` | no compatible result | [KA2](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **R1/R2** | `recipe-prior-refactor-r1r2-v1` | `NOT MEASURED` | no compatible result | [R1/R2](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |
| **RHBI** | `rhbi-v12` | `NOT MEASURED` | no compatible result | [RHBI](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | — |

### Four Laws Adherence Diagnostic Receipts (Separate Cohort)

*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*

| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |
| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |
| `axiom-v6` | `axiom` | NVIDIA L4 | `c8eb538f` | **PASS** | — | 4.02 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [3e097368583945cbb24353a99bedc9e4.json](../technique-receipts/3e097368583945cbb24353a99bedc9e4.json) |
| `unified-v15` | `unified` | NVIDIA L4 | `f71b71c6` | **PASS** | — | 3.12 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [af53d0c13c6a44da886eb7f034e5fe0c.json](../technique-receipts/af53d0c13c6a44da886eb7f034e5fe0c.json) |
| `unified-v16` | `unified` | NVIDIA L4 | `592d733c` | **PASS** | — | 3.27 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [3133cc7fa8434f75a01a1d4351aa0a3e.json](../technique-receipts/3133cc7fa8434f75a01a1d4351aa0a3e.json) |
| `unified-v17` | `unified` | NVIDIA L4 | `db4612e6` | **PASS** | — | 3.07 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [8bcd911a5bf1484384bebb47ee6d2d67.json](../technique-receipts/8bcd911a5bf1484384bebb47ee6d2d67.json) |
| `unified-v18` | `unified` | NVIDIA L4 | `ca4944ad` | **PASS** | — | 3.52 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [d436311647ea4085a917004f349453d4.json](../technique-receipts/d436311647ea4085a917004f349453d4.json) |
| `unified-v20` | `unified` | NVIDIA L4 | `851e3532` | **PASS** | — | 2.81 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [2002dd0ffab048ffbdf491e87d3e9e11.json](../technique-receipts/2002dd0ffab048ffbdf491e87d3e9e11.json) |
| `unified-v21` | `unified` | NVIDIA L4 | `4c9bd0d3` | **PASS** | — | 2.98 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [64287be2f7f946879bcb55dc521e89c3.json](../technique-receipts/64287be2f7f946879bcb55dc521e89c3.json) |
| `unified-v22` | `unified` | NVIDIA L4 | `11dc4372` | **PASS** | — | 2.76 kJ (J-to-PASS) | confirmation_checks=200, converged_step=1400, extension_checks=300, extension_passing=300 | [3b91228c910d4f1da6354ebfcdea7d78.json](../technique-receipts/3b91228c910d4f1da6354ebfcdea7d78.json) |
| `wfr-core` | `wfr_core` | NVIDIA L4 | `30a996c1` | **FAIL** | — | 7.47 kJ | confirmation_checks=200, hold_budget=1200, hold_checks=0, longest_settling_streak=27 | [0ecdef620680461f932641a7cc55a3b8.json](../technique-receipts/0ecdef620680461f932641a7cc55a3b8.json) |

<a name="reproduce-this-experiment"></a>

## Inspect the task and plan

These commands inspect the current checkout without training. For the recorded result, follow the family link to the original run and its source.

```bash
# Inspect this task's capability bindings and declared isolation gates
python -m experiments.forge alignment --details | jq '.by_task["ring_extension_v2"]'
# Inspect the selected Unified recipe's plan in this view
python -m experiments.forge plan unified-v22 --view discriminator_stability --all-tiers | jq '.tasks[] | select(.task == "ring_extension_v2")'
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/ring_extension_v2.json](../../../configs/forge/tasks/ring_extension_v2.json)
- Source code: [reports/toy100/gap-fill-20260925/sources/k3p/convergence_gate.py](../../toy100/gap-fill-20260925/sources/k3p/convergence_gate.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/ring_extension_v2.json](../../../configs/forge/tasks/ring_extension_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/ring_extension_v2.json](../../../configs/forge/task-documentation/ring_extension_v2.json)
- **Read-only Python AST source:** [reports/toy100/gap-fill-20260925/sources/k3p/convergence_gate.py](../../toy100/gap-fill-20260925/sources/k3p/convergence_gate.py) (AST symbols: `__doc__`)
- **Problem-side capabilities registry:** [configs/forge/capabilities.json](../../../configs/forge/capabilities.json)
