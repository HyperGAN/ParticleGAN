# Problem-Side Learning Capabilities (`Law ↔ Capability ↔ Experiment`)

Forge decouples evolving mathematical learning laws from concrete benchmark tasks through an intermediate **problem-side `Capability` layer** — following a role-based disintermediation model:

```mermaid
flowchart LR
    L["Laws, Sub-Laws & Cross-Cutting Principles (configs/forge/laws.json)"] -->|"govern / explain"| C["Problem-Side Capabilities (configs/forge/capabilities.json)"]
    T["Forge Tasks & Sidecars (configs/forge/task-documentation/*.json)"] -->|"isolates / exercises"| C
    L -.->|"deduced automatically (zero task edits on law refactor)"| T
```

## 1. Strict Problem-Side vs. Solution-Side Boundary

A **Capability** is an observable, implementation-independent learning demand posed by a task or problem — **what a learner must be able to do**, never **how** a specific trainer chooses to do it:

- **Valid problem-side capabilities:** `recover_anisotropic_local_covariance`, `sustain_manifold_normal_dissipation`, `recover_deep_spectral_conditioning`, `preserve_multi_decade_scale_homogeneity`, `contract_pure_adversarial_rotation`.
- **Forbidden solution-side mechanisms:** concrete recipe presets, algorithm families, optimizers, or regularizer implementations (such as Newton–Schulz iterations, Laguerre priors, forward-mode AD dispatch, Sinkhorn solvers, or family names). `experiments/forge/capabilities.py` enforces an automated **solution-mechanism bleed guard** rejecting recipe/mechanism identifiers in capability IDs and titles.

## 2. `isolates` vs. `exercises` and Honest Blind-Spot Detection

Each task documentation sidecar declares a disjoint pair of capability lists under `"capabilities"`:

- **`isolates`:** Capabilities that the task is specifically constructed to discriminate without known bypass shortcuts (e.g., disabling parallel direct data-space transport when probing deep-critic spectral recovery, or pairing scale-matched multi-decade twins).
- **`exercises`:** Capabilities that participate in the task in practice alongside other demands, or where a known cross-law compensation shortcut (recorded in `bypass_risks`) can mask absence of the capability.

Compound, diagnostic, and bypassable tasks legitimately declare `"isolates": []` with a non-empty `"exercises"` list. Never fabricate `isolates` tags to hide coverage gaps: `deduce_law_experiments()` surfaces every capability with zero isolating tasks in **`unisolated_capabilities`** (and zero isolating or exercising tasks in **`unexercised_capabilities`**) so test-suite blind spots remain explicitly visible.

## 3. Why RBAC Disintermediation Matters

Mathematical taxonomies evolve (see [`docs/theory-laws.md` §1](theory-laws.md#1-preamble-scope-and-open-ended-taxonomy)). For example, `configs/forge/laws.json` currently groups both deep-network spectral conditioning and temporal scale/quantization filtering under operational sub-law `law4_cond`, while [`docs/theory-laws.md`](theory-laws.md) separates them into distinct theoretical laws (`pullback-geometry` §3.4 vs. `temporal-filtering` §3.5).

Because tasks bind to **capabilities** rather than directly to law IDs — and `configs/forge/laws.json` binds every operational sub-law (`law1`–`law5`), every cross-cutting principle (`gauge-invariance`, `plug-in-bias`, `empirical-generalization`), and every canonical refactored theory domain (`theory_domains`: `representational-chart`, `potential-force`, `identifiability`, `pullback-geometry`, `temporal-filtering`, `symplectic-game`, `energy-action`) to its governed capabilities — splitting `law4_cond`, adding a new law, or introducing a new cross-cutting principle requires editing **only `configs/forge/laws.json`**. `deduce_task_laws()` and `deduce_law_experiments()` immediately re-derive every task's isolated and exercised laws, sub-laws, theory domains, and principles with zero edits to task files.

The canonical catalog declares **26 problem-side capabilities** (including dedicated public-API probes for curved-manifold normal dissipation `cap_curved_normal_dissipation`, non-stationary scale shocks & late cold-coordinate wakeups `cap_temporal_shock_and_cold_wakeup`, pure adversarial symplectic rotational contraction `cap_pure_adversarial_rotation`, and finite-sample overcapacity critic generalization `resist_finite_sample_critic_memorization`).

## 4. Canonical Problem-Side Capability Catalog (26 Capabilities)

The machine-readable source of truth is [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) (`schema_version: 1`, validated by `experiments/forge/capabilities.py` during `python -m experiments.forge validate`).

| Theory Domain | Capability ID | Scope | Bound `laws.json` Sub-Law | Cross-Cutting Principles |
| :--- | :--- | :--- | :--- | :--- |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | `represent_disconnected_multimodal_support` | `generative` | `law1_aniso` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | `recover_anisotropic_local_covariance` | `generative` | `law1_aniso` | `gauge-invariance` |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | `preserve_highd_full_rank_covariance` | `generative` | `law1_highd_rank` | `plug-in-bias` |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | `interpolate_smooth_curved_manifold` | `generative` | `law1_chart` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | `resolve_noisy_discrete_atomic_support` | `generative` | `law1_chart` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | `maintain_scale_equivariant_critic_slope` | `adversarial` | `law2_slope` | `gauge-invariance` |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | `sustain_manifold_normal_dissipation` | `adversarial` | `law2_dissip` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | `preserve_mixed_derivative_faithfulness` | `adversarial` | `law2_deriv` | `plug-in-bias` |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | `resist_finite_sample_critic_memorization` | `adversarial` | `law2_gen` | `empirical-generalization` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | `recover_partially_observed_distribution` | `generative` | `law3_obs` | `plug-in-bias` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | `resolve_multiscale_and_intrinsic_subspace_metric` | `generative` | `law3_metric` | `gauge-invariance` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | `transport_across_beyond_horizon_valleys` | `generative` | `law3_metric` | — |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | `deconfound_conditional_fiber_and_tails` | `generative` | `law3_cond_fiber` | `plug-in-bias` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | `invert_bidirectional_encoder_fibers` | `generative` | `law3_bigan_inv` | — |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | `control_functional_trust_and_kreiss_transients` | `general_dl` | `law4_narrow_trust` | `gauge-invariance`, `plug-in-bias` |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | `preserve_operator_and_norm_realization_parity` | `general_dl` | `law4_bn_conv` | `gauge-invariance` |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | `recover_deep_spectral_conditioning` | `general_dl` | `law4_cond` | `gauge-invariance` |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | `preserve_multi_decade_scale_homogeneity` | `general_dl` | `law4_cond` | `gauge-invariance` |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | `filter_nonstationary_shocks_and_cold_wakeups` | `general_dl` | `law4_cond` | — |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | `preserve_clockfree_restart_invariance` | `general_dl` | `law4_cond` | — |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | `tolerate_low_precision_quantization_noise` | `general_dl` | `law4_cond` | — |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | `contract_pure_adversarial_rotation` | `adversarial` | `law4_game` | — |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | `maintain_two_player_timescale_balance` | `adversarial` | `law4_game` | — |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | `resolve_multi_objective_pareto_conflict` | `adversarial` | `law4_game` | — |
| [`energy-action`](theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting) | `minimize_per_step_compute_and_memory_overhead` | `variational_work` | `law5_step` | — |
| [`energy-action`](theory-laws.md#41-formal-variational-objective-energy-action) | `minimize_finite_horizon_energy_to_quality` | `variational_work` | `law5_action` | — |

## 5. Related References

- **Pure mathematical theory:** [`docs/theory-laws.md`](theory-laws.md)
- **Empirical learnings & falsified-claims record:** [`docs/theory-learnings.md`](theory-learnings.md)
- **Repeatable Theory-to-Experiment hill-climb playbook:** [`docs/forge-hill-climb-process.md`](forge-hill-climb-process.md)
- **Family & law reporting maintenance:** [`docs/forge-family-reporting.md`](forge-family-reporting.md)
- **Canonical terminology & ownership rules:** [`RESEARCH_GLOSSARY.md`](../RESEARCH_GLOSSARY.md)
- **Machine-readable registries:** [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) · [`configs/forge/laws.json`](../configs/forge/laws.json)
