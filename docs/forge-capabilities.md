# Problem-Side Learning Capabilities (`Law ↔ Capability ↔ Experiment`)

A capability names an observable demand on a learner, such as generalizing beyond a fixed training set. Different recipes can meet the same demand in different ways. The capability lets us compare their behavior even as our explanation of that behavior changes.

[Choose a capability by question](../reports/forge/capabilities/README.md) · [Follow the critic example](forge-hill-climb-process.md#why-a-passing-control-changed-the-question) · [Check its three results](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md#family-unified)

```mermaid
flowchart TD
    L["Working theory"] -->|"predicts a difficulty"| C["Capability"]
    C -->|"guides test design"| T["Experiment"]
    T -->|"reveals a new demand"| C
    C -->|"challenges a prediction"| L
```

The [theory registry](../configs/forge/laws.json) links explanations to
[capabilities](../configs/forge/capabilities.json). Each [task annotation](../configs/forge/task-documentation/cap_finite_sample_critic_memorization.json)
names the capabilities it isolates or exercises. Forge follows these links to
derive the task's theory labels. A [study](forge-studies.md) supplies the
candidate recipe, control, prediction and falsifier.

In a task or recipe, `requires_capabilities` lists **execution prerequisites**
such as named random streams. Those tell you whether the host can run the test.

## 1. Strict Problem-Side vs. Solution-Side Boundary

A **Capability** is an observable, implementation-independent learning demand posed by a task or problem — **what a learner must be able to do**, never **how** a specific trainer chooses to do it:

- **Valid problem-side capabilities:** `recover_anisotropic_local_covariance`, `sustain_manifold_normal_dissipation`, `recover_deep_spectral_conditioning`, `preserve_multi_decade_scale_homogeneity`, `contract_pure_adversarial_rotation`.
- **Forbidden solution-side mechanisms:** concrete recipe presets, algorithm families, optimizers, or regularizer implementations (such as Newton–Schulz iterations, Laguerre priors, forward-mode AD dispatch, Sinkhorn solvers, or family names). `experiments/forge/capabilities.py` enforces an automated **solution-mechanism bleed guard** rejecting recipe/mechanism identifiers in capability IDs and titles.

## 2. `isolates` vs. `exercises` and Honest Blind-Spot Detection

Each task documentation sidecar declares a disjoint pair of capability lists under `"capabilities"`:

- **`isolates`** lists capabilities distinguished by a direct gate and controls for relevant shortcuts. For example, the eight-ellipse scorer rejects a spherical replacement even when all eight modes and their masses are correct.
- **`exercises`** lists capabilities that participate but can be masked by other behavior. The three-ellipse scorer can still pass when all off-diagonal covariance is erased. That test alone leaves recovery of the tilt unresolved.

The [Laws Hub](../reports/forge/LAWS_HUB.md) shows **test coverage** across the
catalog, including diagnostics. The [capability matrix](../reports/forge/technique-inventory.md#capability-matrix)
shows **whole-task results** on the active isolating probes for each selected
recipe. A capability can have a diagnostic test and a blank matrix row.
When a task tests several things, [inspect the failed gate](forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell)
before attributing the failure.

A compound or bypassable test can declare an empty `isolates` list and report the capabilities it exercises. Forge lists registered capabilities with no isolating task under `unisolated_capabilities`, and those with neither kind of task under `unexercised_capabilities`. Record what evidence or control could close each relevant gap. A capability can have `theory_anchors: []` while its explanation is open. An observation whose learning demand is still uncertain belongs in the study readout. [Study guide](forge-studies.md)

<a id="3-why-rbac-disintermediation-matters"></a>

## 3. How experiments stay comparable as the theory changes

The registry groups spectral conditioning and temporal filtering together under operational sub-law `law4_cond`. The working theory discusses those two obstructions separately. Both explanations can refer to the same experiments through their capability bindings. To change a theoretical grouping, update the supported bindings in the registry. A probe's gate or evidence identity changes only when its scientific contract changes. [Theory crosswalk](theory-laws.md) · [Registry](../configs/forge/laws.json)

<a id="4-canonical-problem-side-capability-catalog-26-capabilities"></a>

## 4. Problem-side capability catalog

The machine-readable source of truth is [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) (`schema_version: 1`, validated by `experiments/forge/capabilities.py` during `python -m experiments.forge validate`).

| Theory Domain | Capability ID | Scope | Bound `laws.json` Sub-Law | Cross-Cutting Principles |
| :--- | :--- | :--- | :--- | :--- |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`represent_disconnected_multimodal_support`](../reports/forge/capabilities/represent_disconnected_multimodal_support.md) | `generative` | `law1_aniso` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`recover_anisotropic_local_covariance`](../reports/forge/capabilities/recover_anisotropic_local_covariance.md) | `generative` | `law1_aniso` | `gauge-invariance` |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`preserve_highd_full_rank_covariance`](../reports/forge/capabilities/preserve_highd_full_rank_covariance.md) | `generative` | `law1_highd_rank` | `plug-in-bias` |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`interpolate_smooth_curved_manifold`](../reports/forge/capabilities/interpolate_smooth_curved_manifold.md) | `generative` | `law1_chart` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`recover_exact_discrete_codebook`](../reports/forge/capabilities/recover_exact_discrete_codebook.md) | `generative` | `law1_chart` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`resolve_noisy_discrete_atomic_support`](../reports/forge/capabilities/resolve_noisy_discrete_atomic_support.md) | `generative` | `law1_chart` | — |
| [`representational-chart`](theory-laws.md#31-representational-chart-representational-and-chart-economy) | [`preserve_codebook_recovery_across_noise_scales`](../reports/forge/capabilities/preserve_codebook_recovery_across_noise_scales.md) | `generative` | `law1_chart` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`bound_critic_slope_and_logit_gauge`](../reports/forge/capabilities/bound_critic_slope_and_logit_gauge.md) | `adversarial` | `law2_slope` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`maintain_scale_equivariant_critic_slope`](../reports/forge/capabilities/maintain_scale_equivariant_critic_slope.md) | `adversarial` | `law2_slope` | `gauge-invariance` |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`prevent_sparse_highd_critic_collapse`](../reports/forge/capabilities/prevent_sparse_highd_critic_collapse.md) | `adversarial` | `law2_slope` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`sustain_manifold_normal_dissipation`](../reports/forge/capabilities/sustain_manifold_normal_dissipation.md) | `adversarial` | `law2_dissip` | — |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`preserve_mixed_derivative_faithfulness`](../reports/forge/capabilities/preserve_mixed_derivative_faithfulness.md) | `adversarial` | `law2_deriv` | `plug-in-bias` |
| [`potential-force`](theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | [`resist_finite_sample_critic_memorization`](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md) | `adversarial` | `law2_gen` | `empirical-generalization` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`recover_partially_observed_distribution`](../reports/forge/capabilities/recover_partially_observed_distribution.md) | `generative` | `law3_obs` | `plug-in-bias` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`recover_cost_conditioned_optima`](../reports/forge/capabilities/recover_cost_conditioned_optima.md) | `generative` | `law3_obs` | — |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`resolve_multiscale_and_intrinsic_subspace_metric`](../reports/forge/capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md) | `generative` | `law3_metric` | `gauge-invariance` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`transport_across_beyond_horizon_valleys`](../reports/forge/capabilities/transport_across_beyond_horizon_valleys.md) | `generative` | `law3_metric` | — |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`deconfound_conditional_fiber_and_tails`](../reports/forge/capabilities/deconfound_conditional_fiber_and_tails.md) | `generative` | `law3_cond_fiber` | `plug-in-bias` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`preserve_high_cardinality_discrete_conditional_diversity`](../reports/forge/capabilities/preserve_high_cardinality_discrete_conditional_diversity.md) | `generative` | `law3_cond_fiber` | `plug-in-bias` |
| [`identifiability`](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | [`invert_bidirectional_encoder_fibers`](../reports/forge/capabilities/invert_bidirectional_encoder_fibers.md) | `generative` | `law3_bigan_inv` | — |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | [`control_functional_trust_and_kreiss_transients`](../reports/forge/capabilities/control_functional_trust_and_kreiss_transients.md) | `general_dl` | `law4_narrow_trust` | `gauge-invariance`, `plug-in-bias` |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | [`preserve_operator_and_norm_realization_parity`](../reports/forge/capabilities/preserve_operator_and_norm_realization_parity.md) | `general_dl` | `law4_bn_conv` | `gauge-invariance` |
| [`pullback-geometry`](theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) | [`recover_deep_spectral_conditioning`](../reports/forge/capabilities/recover_deep_spectral_conditioning.md) | `general_dl` | `law4_cond` | `gauge-invariance` |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | [`preserve_multi_decade_scale_homogeneity`](../reports/forge/capabilities/preserve_multi_decade_scale_homogeneity.md) | `general_dl` | `law4_cond` | `gauge-invariance` |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | [`filter_nonstationary_shocks_and_cold_wakeups`](../reports/forge/capabilities/filter_nonstationary_shocks_and_cold_wakeups.md) | `general_dl` | `law4_cond` | — |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | [`preserve_clockfree_restart_invariance`](../reports/forge/capabilities/preserve_clockfree_restart_invariance.md) | `general_dl` | `law4_cond` | — |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | [`tolerate_low_precision_quantization_noise`](../reports/forge/capabilities/tolerate_low_precision_quantization_noise.md) | `general_dl` | `law4_cond` | — |
| [`temporal-filtering`](theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) | [`sustain_conditioned_equilibrium_settling`](../reports/forge/capabilities/sustain_conditioned_equilibrium_settling.md) | `general_dl` | `law4_cond` | `gauge-invariance` |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | [`contract_pure_adversarial_rotation`](../reports/forge/capabilities/contract_pure_adversarial_rotation.md) | `adversarial` | `law4_game` | — |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | [`maintain_two_player_timescale_balance`](../reports/forge/capabilities/maintain_two_player_timescale_balance.md) | `adversarial` | `law4_game` | — |
| [`symplectic-game`](theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) | [`resolve_multi_objective_pareto_conflict`](../reports/forge/capabilities/resolve_multi_objective_pareto_conflict.md) | `adversarial` | `law4_game` | — |
| [`energy-action`](theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting) | [`minimize_per_step_compute_and_memory_overhead`](../reports/forge/capabilities/minimize_per_step_compute_and_memory_overhead.md) | `variational_work` | `law5_step` | — |
| [`energy-action`](theory-laws.md#41-formal-variational-objective-energy-action) | [`minimize_finite_horizon_energy_to_quality`](../reports/forge/capabilities/minimize_finite_horizon_energy_to_quality.md) | `variational_work` | `law5_action` | — |

To edit a question or clarify a control, update
[`docs/capability-questions.json`](capability-questions.json). The
[guide generator](../experiments/forge/capability_docs.py) joins that text
with the same selected outcomes as the matrix. Rebuild the guides with
`python reports/forge/regenerate_technique_inventory.py`, then refresh the
experiment links with `python -m experiments.forge.experiment_docs`.
The text never sets thresholds, selects a recipe or changes a grade.

## 5. Audit the mapping

```sh
python -m experiments.forge alignment
python -m experiments.forge alignment --check-crosswalk --require-isolation
python -m experiments.forge alignment --details | jq '.by_task.global_minima_lp_polytope'
python -m experiments.forge alignment --details | jq '.coverage.by_sub_law.law2_slope'
python -m experiments.forge validate
```

The audit starts from the base declarations in `configs/forge/tasks`. It resolves inline editorial fields over their sidecars, retains the two task roles on every edge and checks sidecar identities against real tasks. The detailed JSON includes the inverse indexes and capabilities awaiting an explanation. The command exits nonzero for an unannotated task, an invalid reference or an isolation claim missing a gate binding. The summary lists missing bindings by task in `unbound_isolation_pairs`. With `--check-crosswalk`, a difference between a domain’s direct operational-law list and the laws reached through its capabilities also returns nonzero. Open scientific questions and differences from legacy tags appear as findings. Historical view assignments keep their original meaning.

Use `--require-isolation` to check coverage across the whole catalog. It exits nonzero if any capability lacks an isolating task, even when several tasks exercise it. This checks the declared measurement. The study readout records the actual outcome for each recipe.

For every isolated capability, record the gate names in the sidecar’s `isolation_metrics` object. Forge resolves a threshold name to every matching operator and bound in that task. Native accuracy gates use `coverage.<threshold>` and `accuracy.<limit>`. The clock-free evaluator uses `parity.<condition>` for exact comparisons of saved state and output digests. Exercise-only entries carry no gate binding. Use a contrasting pair of scorer inputs to check whether the observed grade distinguishes the claimed capability. Both `alignment` and `validate` surface missing gate bindings, including after a gate is renamed.

### Scope corrections from the 2026-12-05 review

The starting catalog at `a118933b1` linked 90 base tasks to 26 capabilities and listed an isolator for each. Reviewing the following scorer controls changed what those links support.

| Observation | Supported attribution | Remaining question |
| --- | --- | --- |
| Both ByteGAN scorers require 256 distinct valid bytes on a noiseless target. A collision fails complete recovery. | Exact codebook recovery. The jittered hexagonal tasks supply the noisy-atom probes. | At the time of the review the catalog had no matched endpoints. The follow-up trains on the same codebook, weights and capacity at zero and 2% jitter. [Matched codebook study](../reports/forge/matched-codebook-noise/README.md) [ByteGAN scorer](../benchmarks/toy_audit/api_bytegan.py) · [Noisy codebook task](../reports/forge/experiments/fl_law1_noisy_atomic_codebook_v2.md) |
| The two-scale scorers consume generated samples. They can award full sample quality without receiving a critic. The sprite scorer rejects a dead or exploding critic at one scale. | Sample-scale homogeneity and fixed-scale slope/gauge bounds have separate witnesses. At the time of the review no probe compared the two live critics directly. | The follow-up measures both critics on corresponding points, then damages the gain of one critic with the sample tensor held fixed. Its scope is one pointwise MLP in two coordinate units. [Paired critic study](../reports/forge/paired-scale-critic/README.md) [Stationary scorer](../benchmarks/toy_audit/api_four_laws_4.py) · [Scale twins](../benchmarks/toy_audit/api_aligned_laws_45.py) · [Critic controls](../benchmarks/toy_audit/api_aligned_laws_123.py) |
| Shuffling optimal vertices among cost vectors preserves both marginals and feasibility but fails the paired LP scorer. | Cost-conditioned optimum recovery has a discriminating control. The task also exercises support and dissipation capabilities. | The control identifies a wrong cost–solution pairing. It leaves open whether an existing conditional-fiber explanation predicts when training will recover it. [LP scorer and controls](../benchmarks/toy_audit/api_global_minima.py) · [Prospective predictions for wrong vertices](lp-cost-pairing.md) |

These are corrections to the interpretation of the base-task declarations at the reviewed revision. Per-recipe measurements, gates and historical receipts retain their source identities. The current capability matrix projects the corrected isolating links onto its selected active-suite cohorts. The Laws Hub also includes diagnostic tasks. [Capability matrix](../reports/forge/technique-inventory.md#capability-matrix) · [Laws Hub](../reports/forge/LAWS_HUB.md)

### Audit of the 74 remaining isolation claims

At `095503620`, 74 task–capability pairs still lacked gate bindings. The review covered all 61 affected tasks, including 26 required and 24 stretch pairs in revision 25 of the discriminator-stability view. Of those 74 pairs, 23 have a direct gate and a control that distinguishes the claimed behavior. The other 51 moved to `exercises`. Each decision records the scorer, the control or the observed shortcut, and the applicable bounds. The original nine bound pairs remain in the catalog. [Per-pair decisions](../reports/forge/isolation-claim-audit-2026-12-05.json)

| Scored object | Result under the reviewed gates | Consequence |
| --- | --- | --- |
| Generated clusters | Giving all four unequal-width modes a common standard deviation of 0.118 passes. Erasing every off-diagonal covariance passes the three-ellipse task. The separate eight-ellipse scorer rejects an isotropic replacement. | Only the eight-ellipse task provides isolation evidence for anisotropic covariance. |
| Interpolated paths | Reflecting interiors while preserving every vertex passes all three sparse interpolation tasks. Shuffling chord interiors also passes the compound chart task. | Smooth interpolation needs a gate comparing each path with its own endpoints. |
| Conditional and bidirectional samples | A rank-one reconstruction passes the continuous ring BiGAN. Decoding each VAE class to a single point passes both posterior gates. Swapping fixed conditional panels fails both DDGAN transition tasks. | The DDGAN bindings cover the registered reverse-transition panels. The broader inversion and continuous-variation claims have open measurement gaps. |
| Optimizer and critic observations | Multiplying the mixed derivative by 100 preserves the registered cosine. Nesting the same optimizer tensor drops counted storage from 32 to 0 bytes per parameter. Slowing a valid DCGAN trace increases its latency while preserving its completion grade. | The slope direction, shallow state counter and completion checks provide narrower evidence than derivative fidelity or resource minimization. |

On this reviewed set of 90 tasks, all 32 retained isolation pairs have gate bindings. Sixty-one tasks exercise capabilities without isolating one, and 12 of the 30 capabilities have no isolating task. Whole-task grades retain their original source and meaning. The paired critic and matched codebook studies add two tasks that directly measure the earlier gaps. At that revision the catalog had 34 gate-bound pairs across 92 tasks, with ten capabilities awaiting an isolator.

### Measurements on the ten remaining capabilities

At `ac2fbcf6b`, six research tasks brought coverage to 26 of 30 capabilities, with 40 gate-bound pairs across 98 tasks. The table records the evidence available at that revision.

| Capability | Evidence and remaining scope |
| --- | --- |
| Smooth curved interpolation | On a 270° arc, BISPF met all endpoint gates at update 863. Of 46 well-separated pairs, 42 missed the paired position bound. The new gate measures nine ordered positions per path. [Paired arc](../reports/forge/paired-arc/README.md) |
| Mixed derivative faithfulness | The live R1/R2 gradient agreed with a double-precision reference in direction and magnitude across 18,497 entries. Increasing gain by 100 broke magnitude agreement. Other penalties need their own reference. [Gradient replay](../reports/forge/mixed-derivative-fidelity/README.md) |
| Bidirectional encoder fibers | An exact two-candidate posterior exposed cross-particle odds errors on three eligible archived trajectories. A new full BISPF run passed the original VAE gates and failed posterior odds. This measures a categorical VAE with the declared Gaussian likelihood. [Encoder odds](../reports/forge/encoder-posterior-odds/README.md) |
| Operator and normalization parity | Axiom passed the eight-update, matched Linear/1×1 Conv2d gate on a residual RMSNorm network. Permuting query correspondence failed. Strided operators and other normalizations remain open. [Layer parity](../reports/forge/law4-observable-controls/README.md) |
| Deep spectral conditioning | Two initially weak modes stayed near their initial gains after 800 BISPF updates, while the matched healthy layer remained well conditioned. The gate covers one specified layer of a 16-layer critic. [Rotated critic](../reports/forge/rotated-critic/README.md) |
| Multi-objective Pareto conflict | At gradient cosine −0.98, the BISPF optimizer decreased both objectives on every eligible update of a two-parameter fixture. The four-mode AE-GAN furnished zero near-opposing decoder steps in 1,200 updates. [Controlled conflict](../reports/forge/pareto-conflict/README.md) · [Natural exposure](../reports/forge/ae-objective-conflict/README.md) |
| Functional trust and Kreiss transients | A perturbation grew 3.15× despite accurate one-step predictions. This tests two output-bias directions over a short trajectory. A broader registered transient bound still needs perturbation and horizon coverage. [Impulse response](../reports/forge/law4-observable-controls/functional_trust.md) |
| Two-player timescale balance | One of four first-update sensitivity tests passed on the two capacity-imbalanced hosts. Rewinding the critic left 4,096 generator samples unchanged. A trajectory-wide test needs signed player responses and evidence that the critic influences the generator. [Player response](../reports/forge/law4-observable-controls/two_player_readout.md) |
| Per-step compute and memory overhead | Five matched R256 cohorts support scoped timing and energy comparisons. Broader overhead comparisons need matched work with complete optimizer-state and synchronization accounting. [Resource audit](../reports/forge/law5-hardware/README.md) |
| Finite-horizon energy to quality | Eight sustained-quality outcomes retained direct gross energy readings. All lacked the idle baseline and separately metered Conv64 work needed for the strict comparison. [Checkpoint energy audit](../reports/forge/law5-hardware/README.md) |

The four capabilities in the last four rows received dedicated studies in the next round. The LP capability already had a discriminating cost–vertex gate and gained a theory binding to observation injectivity. Its two proposed explanations for trained errors remain open. [LP evidence](lp-cost-pairing.md)

### Isolation coverage across the full catalog

At `c39219f4c`, all 30 capabilities had a direct numerical gate. The 102 base tasks included 44 isolating task–capability pairs, counting research diagnostics. For current counts, run `python -m experiments.forge alignment --check-crosswalk --require-isolation`.

| Capability | Frozen measurement and result |
| --- | --- |
| Functional trust and Kreiss transients | After two training updates, perturb three output-bias directions in both signs and follow each fork for eight more updates. BISPF met the local step bounds, yet the largest perturbation gain was 26.17× against a 2× limit. [Matched trajectories](../reports/forge/functional-trust/README.md) |
| Two-player timescale balance | Measure both players’ signed contributions to the same held-out logit margin and replay a generator update with its critic gradient removed. T4-Nash failed all eight four-update windows across the two capacity orderings. Both hosts had measurable critic influence at the final probe. [Signed work and causal control](../reports/forge/two-player-balance/README.md) |
| Per-step compute and memory overhead | A warmed CPU Adam update passed the time, dense-matrix work, temporary allocation and persistent-state limits on the fixed dense regression task. Population error fell from 0.9021 to 0.3107. Added work and memory controls reproduced the trained weights and broke their respective resource bounds. [CPU resource measurement](../reports/forge/cpu-update-overhead/README.md) |
| Finite-horizon energy to quality | Unified v16 reached its fifth consecutive passing quality check at update 292 on the 25-mode grid. The RTX A6000 recorded 1,297.434 gross J against a 6,000 J ceiling, or 397.752 J after subtracting the measured idle baseline. All 24 observations across 1,000 updates were retained. [Meter and quality study](../reports/forge/grid25-energy/README.md) |

## 6. Related References

- **Working theory of adversarial learning.** [`docs/theory-laws.md`](theory-laws.md)
- **GAN stabilization findings and open questions.** [`docs/theory-learnings.md`](theory-learnings.md)
- **The agent research loop for GAN stabilization.** [`docs/forge-hill-climb-process.md`](forge-hill-climb-process.md)
- **Family & law reporting maintenance:** [`docs/forge-family-reporting.md`](forge-family-reporting.md)
- **Canonical terminology & ownership rules:** [`RESEARCH_GLOSSARY.md`](../RESEARCH_GLOSSARY.md)
- **Machine-readable registries:** [`configs/forge/capabilities.json`](../configs/forge/capabilities.json) · [`configs/forge/laws.json`](../configs/forge/laws.json)
