<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · [Explore by Laws](../LAWS_HUB.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC (`fl_law4_cond_swap_deep_critic_v2`)

| Field | Value |
| --- | --- |
| **Laws Tested** | [Law 4.2](../LAWS_HUB.md#law4_cond) |
| **Edge Cases** | `deep-16-layer-critic` `rank-collapse` `dead-critic-ot-loophole` `skip-free-conditioning` |
| **Primary View (`discriminator_stability`)** | Not in `discriminator_stability` |
| **Four Laws Adherence Role** | — |
| **Fixed Full-Suite Denominator** | No (diagnostic / auxiliary cohort) |
| **Adapter / Domain** | `aligned_laws` / `fl_law4_cond_swap_deep_critic_v2` |
| **Prior** | `mog` (sigma=`0.08`, standardize=`False`) |
| **Update Budget** | `800` steps |

## What This Experiment Tests

Calibrated Law 4.2 deep-critic conditioning probe on an 8-mode 2D ring (3L G + 16L skip-free D, fourier=0) that closes the direct-OT dead-critic loophole without the Nash-equilibrium terminal-decay paradox: gates running trajectory peak held-out D(x) core-vs-valley ROC-AUC (peak_critic_valley_auc >= 0.85) alongside terminal generated mode/HQ/valley metrics.

> [!NOTE]
> **Protocol notes:** Aligned Laws v4/v3 diagnostic probe (`aligned-laws-v4`, 800 updates, B=256, P=256, gates trajectory peak_critic_valley_auc >= 0.85).

## Laws & Edge Cases Targeted

- **[Law 4.2: Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning](../LAWS_HUB.md#law4_cond)** ([Law 4.2 theory](../../../docs/four-laws.md#law-4--realizable-conditioned-contractive-dynamics)) — Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?
- **Edge-case tags:** `deep-16-layer-critic`, `rank-collapse`, `dead-critic-ot-loophole`, `skip-free-conditioning`

## Common Failure Mode

Unconditioned 16-layer skip-free critics suffer rank-1 singular collapse; even if sample-space OT masks generator quality, the dead critic stays near ~0.50 peak core-vs-valley ROC-AUC across training and fails.

## Visual Schematic

![Target and protocol schematic for fl_law4_cond_swap_deep_critic_v2](assets/fl_law4_cond_swap_deep_critic_v2.svg)

*Target & Protocol Schematic · not training output — generated deterministically from the declared task contract.*

## Protocol & Architecture Diagram

```mermaid
flowchart LR
    P["Prior: mog (sigma=0.08, P=256, z=4)"] --> G["Generator G(z)"]
    G --> D["Critic D(x)"]
    D --> Gate["Gate: fl_law4_cond_swap_deep_critic_v2 (800 steps, 5 sustained)"]
```

## Task Contract & Numerical Gates

### Execution & Sampling Contract

| Contract Field | Declared Value |
| --- | --- |
| Initializer | `deterministic_orthogonal` |
| Prior | `mog` (sigma=`0.08`, standardize=`False`) |
| Update Budget | `800` steps |
| Batch Size | `256` |
| Particles / Latent Dim | `P=256` / `z_dim=4` |
| Sampling Law | `public_prior_without_output_noise` |
| Evaluation Output Noise | `clean` |
| Scoring Weights | `live` |
| Architecture | `generator_family=simple_mlp, g_hidden=64, g_layers=3, out_dim=2, discriminator_family=deep_skipfree_mlp, d_hidden=64, d_layers=16, fourier=0` |
| Integrity Guards | `finite_state`, `optimizer_roles`, `exact_optimizer_updates`, `mechanism_exercised`, `rng_isolation` |
| Assigned Views | `aligned-laws-v3` (T1 diagnostic), `aligned-laws-v4` (T1 diagnostic) |

### Numerical Pass/Fail Thresholds

| Metric | Operator | Threshold |
| --- | :---: | ---: |
| `finite_fraction` | `==` | `1.0` |
| `modes` | `==` | `8` |
| `hq` | `>=` | `0.85` |
| `mass_tv` | `<=` | `0.12` |
| `valley_fraction` | `<=` | `0.05` |
| `peak_critic_valley_auc` | `>=` | `0.85` |

## Recorded Family Results

> [!IMPORTANT]
> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. `NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — and confer no pass or qualification credit.

No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.

## Reproduce This Experiment

```bash
# Validate this task declaration and inspect planned dependencies
python -m experiments.forge validate
python -m experiments.forge plan --view aligned-laws-v3 --candidate unified-v12 --tasks fl_law4_cond_swap_deep_critic_v2
```

**Declaration & Source Files:**

- Task contract: [configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json)
- Source code: [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py)
- Source code: [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py)

## Annotation Provenance

This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:

- **Task contract JSON:** [configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json)
- **Editorial task documentation sidecar:** [configs/forge/task-documentation/fl_law4_cond_swap_deep_critic_v2.json](../../../configs/forge/task-documentation/fl_law4_cond_swap_deep_critic_v2.json)
- **Read-only Python AST source:** [benchmarks/toy_audit/api_aligned_laws_45.py](../../../benchmarks/toy_audit/api_aligned_laws_45.py) (AST symbols: `__doc__`, `THRESHOLDS`, `SPECS`)
- **Read-only Python AST source:** [experiments/forge/aligned_laws_adapter.py](../../../experiments/forge/aligned_laws_adapter.py) (AST symbols: `__doc__`)
