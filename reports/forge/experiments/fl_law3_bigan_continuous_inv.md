<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 3.3b Probe: Continuous 4-Mode Joint BiGAN Round-Trip Inversion (`fl_law3_bigan_continuous_inv`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) |
| **Edge Cases** | `continuous-bigan-inversion` `discrete-center-snapping` `joint-encoder-discriminator` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law3_bigan_continuous_inv` |
| **Prior** | `mog` (sigma=`0.1`, standardize=`False`) |
| **Update Budget** | `1000` steps |

## What This Experiment Tests

Standalone Law 3.3b bidirectional fiber inversion probe training a 4-mode continuous 2D joint BiGAN (G(z), E(x), D(x,z)) via public components, gating all 4 modes, sample quality (bigan_hq >= 0.88), and continuous intra-mode round-trip reconstruction G(E(x)) (bigan_recon_rmse <= 0.12).

> [!NOTE]
> **Protocol notes:** Aligned Laws v4 standalone probe (`aligned-laws-v4`, 1,000 updates, B=64, P=64, public_components; decoupled from conditional tail fibers).

## Laws & Edge Cases Targeted

- **[Law 3.3b: Bidirectional Continuous Fiber Inversion](../LAWS_HUB.md#law3_bigan_inv)** ([Law 3.3b theory](../../../docs/four-laws.md#law-3--observation-metric--fiber-identifiability)) — Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?
- **Edge-case tags:** `continuous-bigan-inversion`, `discrete-center-snapping`, `joint-encoder-discriminator`

## Common Failure Mode

Discrete codebook-snapping encoders collapse intra-mode variation onto 4 mode centers (failing bigan_recon_rmse <= 0.12 even when sample quality passes), while unstable joint critics drop modes.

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
| Assigned Views | `aligned-laws-v4` (T1 diagnostic) |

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

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v4 --candidate unified-v12 --tasks fl_law3_bigan_continuous_inv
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
