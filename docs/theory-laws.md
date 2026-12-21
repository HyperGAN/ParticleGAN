# Working theory of adversarial learning

<a id="laws-of-adversarial-generative-learning"></a>

A useful theory predicts when a learner will fail, under which conditions the failure disappears, and what would disprove the explanation. Experiments can reveal a capability that the present theory has yet to explain. The aim is reliable adversarial learning at the lowest energy required to reach and sustain quality. The set of laws remains open.

**How to read the map.** A capability describes something a learner must do,
such as generalizing beyond a finite training set. A theory explains when that
demand becomes difficult. An experiment can challenge the explanation while
its original measurements stay intact. [Follow one example in both directions](forge-hill-climb-process.md#why-a-passing-control-changed-the-question),
[browse capabilities by question](../reports/forge/capabilities/README.md)
or [read the empirical findings](theory-learnings.md).

**Why the numbers differ.** This document separates six learning laws (§3)
and one energy objective (§4). Those are the seven theory domains. Three
principles (§2) apply across domains. Forge groups experiments under five
operational labels to keep earlier studies comparable. Laws 1–3 correspond
to §§3.1–3.3, Law 4 groups §§3.4–3.6, and Law 5 tracks the energy objective.
Use the [mapping table](#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies)
to look up a numbered label. For example, the critic's ability to generalize
appears under Law 2.4 (`law2_gen`), §3.2 (`potential-force`) and Principle C.

---

## 1. Preamble, Scope, and Open-Ended Taxonomy

### 1.1 Purpose and Strict Decoupling

This document is the canonical, **implementation-independent mathematical theory** of adversarial generative learning. It states cross-cutting symmetries and estimation obstructions, modular learning laws, formal mathematical definitions and theorems, prior literature, operational criteria, falsification criteria, and open theoretical questions — with **zero dependence on concrete algorithm recipes, internal source files, or benchmark run tables**.

All empirical verification, controlled audit measurements, falsified-claim postmortems, recipe-specific defect analyses, hardware-cohort energy decompositions, and immutable receipt provenance live separately in the companion empirical record: **[`docs/theory-learnings.md`](theory-learnings.md)**.

This separation serves two design principles:
1. **A researcher unfamiliar with any specific codebase** can read this document from start to finish to understand the mathematical obstructions governing adversarial generative learning, which obstructions apply to general deep networks versus generative transport versus uniquely adversarial games, where those obstructions break down, and precisely how to falsify or supersede them.
2. **An algorithm designer building a new generative learning family** can reason directly from invariant principles and falsifiable mathematical criteria without inheriting any legacy engineering workaround as dogma.

Every claim in this document obeys strict epistemic boundaries (documented in full in [`docs/theory-learnings.md` §1](theory-learnings.md#1-epistemic-governance-and-experimental-scope)):
- **Proof vs. empirical evidence:** Proven mathematical theorems and information-theoretic obstructions are kept strictly separate from operational criteria, conjectures, and open questions. Passing an operational proxy or benchmark gate never proves a mathematical property.
- **No fixed law count:** The taxonomy below is provisional and open-ended. Laws may be added, split, merged, or retired whenever mathematical counterexamples or prospective experimental evidence demand it.
- **Prospective-prediction standard:** Moving a hypothesis into canonical theory never elevates its empirical standing; upgrading a theoretical diagnosis from retrospective explanation to scientific prediction requires preregistered prospective predictions on genuinely untouched tasks (specifying expected failure mode, competing hypothesis, discriminating observable, targeted single intervention, and falsification criterion *before* inspecting results).

### 1.2 Architecture of the Theory

The current account organizes mathematical principles, learning obstructions and the physical objective by the questions they answer.

1. **Cross-Cutting Mathematical Principles ([§2](#2-cross-cutting-mathematical-principles)):** Recurring symmetry, finite-batch estimation, and finite-dataset generalization obstructions that cut across multiple laws — promoted to top-level principles so they are stated once cleanly rather than re-derived across multiple domains:
   - `gauge-invariance` — **Coordinate, Representation & Gauge Invariance**
   - `plug-in-bias` — **Finite-Sample Nonlinear Estimation (Plug-in) Bias** *(finite-batch / low-rank / stochastic-probe variance, vanishing as $`B \to \infty, K \to d`$)*
   - `empirical-generalization` — **Finite-Dataset Empirical-Support Generalization** *(empirical measure $`\hat{P}_N = \frac{1}{N}\sum_{i=1}^N \delta_{x_i}`$ vs. continuous population $`P_Y`$, persisting even at full-batch $`B = N`$ and exact $`K = d`$)*
2. **Modular Learning Laws ([§3](#3-modular-learning-laws)):** Distinct mathematical obstructions indexed by semantic identifiers, explicitly separating general deep-network optimization from generative transport and uniquely adversarial phenomena:
   - `representational-chart` — **Representational & Chart Economy** *(Generative Pushforward)*
   - `potential-force` — **Potential Force & Dissipation Geometry** *(Uniquely Adversarial)*
   - `identifiability` — **Observation, Metric & Fiber Identifiability** *(Generative Statistical & Transport)*
   - `pullback-geometry` — **Pullback Geometry & Operator Conditioning** *(General Deep Networks + Adversarial Force Sensitivity)*
   - `temporal-filtering` — **Online Temporal Filtering & Scale Memory** *(General Online Deep Optimization + Adaptive Priors)*
   - `symplectic-game` — **Symplectic Multi-Player & Multi-Objective Game Dynamics** *(Uniquely Adversarial & Multi-Objective)*
3. **Overarching Variational Action Functional ([§4](#4-overarching-variational-action-functional-energy-optimal-learning)):**
   - `energy-action` — **Energy-Optimal Learning (`J-to-Q`)**: the finite-horizon physical work functional minimized *subject to* the mathematical obstructions above, rather than a sibling mathematical law.

| Layer & Semantic ID | Domain Title | Primary Scope | Fundamental Question | What Satisfying It Does *Not* Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| **Principle A** (`gauge-invariance`) | Coordinate, Representation & Gauge Invariance | Cross-cutting | *Do units, basis rotations, tensor reshapes, redundant parameterizations, and additive offsets leave distribution-space trajectories undistorted?* | Statistical identifiability, nonlinear convergence, or finite-sample unbiasedness |
| **Principle B** (`plug-in-bias`) | Finite-Sample Nonlinear Estimation Bias | Cross-cutting | *Do finite-batch, low-rank, or stochastically probed nonlinear functionals avoid systematic plug-in shrinkage, false triggering, or rare-mode blindness?* | Exact population injectivity, finite-dataset generalization at $`B = N`$, stability, or hardware efficiency |
| **Principle C** (`empirical-generalization`) | Finite-Dataset Empirical-Support Generalization | Cross-cutting | *Does a high-capacity learner trained on a finite sample $`\mathcal{D}_N \sim P_Y`$ generalize to the continuous population $`P_Y`$ rather than memorizing empirical atoms $`\hat{P}_N`$, even at full-batch $`B = N`$?* | Minibatch unbiasedness (`plug-in-bias`), coordinate gauge invariance (`gauge-invariance`), discrete atomic resolution, or game contraction |
| **Law 3.1** (`representational-chart`) | Representational & Chart Economy | Generative Pushforward | *Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?* | Useful critic forces (`potential-force`), observation/transport identifiability (`identifiability`), stable dynamics, or low physical Joules |
| **Law 3.2** (`potential-force`) | Potential Force & Dissipation Geometry | Uniquely Adversarial | *Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?* | Global 1-Lip certification from finite chords, transport identifiability (`identifiability`), spectral/game contraction, or optimal AD dispatch cost |
| **Law 3.3** (`identifiability`) | Observation, Metric & Fiber Identifiability | Generative Statistical & Transport | *Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?* | Smooth pushforward topology (`representational-chart`), bounded critic forces (`potential-force`), realizable/contractive updates, or finite-horizon energy efficiency |
| **Law 3.4** (`pullback-geometry`) | Pullback Geometry & Operator Conditioning | General Deep Nets + Adversarial | *Do discrete parameter updates across widths and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?* | Representational compatibility, unbiased transport targets, temporal scale memory, or global nonlinear convergence |
| **Law 3.5** (`temporal-filtering`) | Online Temporal Filtering & Scale Memory | General Online Optimization | *Can causal, strictly homogeneous state track gradients across wide magnitude spans, low-precision grids, spikes, ramps, and cold wakeups without freezing or chattering?* | Spectral rank conditioning (`pullback-geometry`), rotational game contraction (`symplectic-game`), or statistical identifiability |
| **Law 3.6** (`symplectic-game`) | Symplectic Multi-Player & Multi-Objective Game Dynamics | Uniquely Adversarial & Multi-Objective | *Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?* | Global non-convex convergence, well-conditioned deep Jacobians, or representational coverage |
| **Action Functional** (`energy-action`) | Energy-Optimal Learning (`J-to-Q`) | Overarching Variational Cost | *Does the learning system minimize integrated finite-horizon physical energy to reach and sustain declared quality gates without sacrificing mathematical validity?* | Mathematical identifiability or convergence by itself (a collapsed cheap baseline has zero yield and infinite `J-to-Q`) |

### 1.3 Traceability Crosswalk to Active Registry (`configs/forge/laws.json`) and Legacy Taxonomies

The [Forge registry](../configs/forge/laws.json) divides its five operational
groups into 17 sub-laws. Read across a row to find the observable capability
and its empirical record. The aliases let you interpret older audit labels.

| Theory Domain (Canonical Semantic ID) | Sub-Domain Scope | Active `laws.json` v2 Parent & Sub-Law IDs (17) | Problem-Side Capabilities (`configs/forge/capabilities.json`) | Retired v1 / Audit Aliases (`legacy_aliases`) | Empirical Record |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`representational-chart`** (§3.1) | Low-D anisotropic local metric & mass/variance conservation | `law1` → `law1_aniso` (1.1a) | `represent_disconnected_multimodal_support`, `recover_anisotropic_local_covariance` | `law1a`, `law1_metric` | [`theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy) |
| **`representational-chart`** (§3.1) | High-D ($`d \ge 32`$) full-rank unbiased covariance sketching | `law1` → `law1_highd_rank` (1.1b) | `preserve_highd_full_rank_covariance` | `law1a`, `law1_metric` | [`theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy) |
| **`representational-chart`** (§3.1) | Discrete–continuous chart duality & phase continuity | `law1` → `law1_chart` (1.2) | `interpolate_smooth_curved_manifold`, `recover_exact_discrete_codebook`, `resolve_noisy_discrete_atomic_support`, `preserve_codebook_recovery_across_noise_scales` | `law1b` | [`theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy) |
| **`potential-force`** (§3.2) | Scale-equivariant whitened slope, non-degeneracy & additive logit gauge | `law2` → `law2_slope` (2.1) | `bound_critic_slope_and_logit_gauge`, `maintain_scale_equivariant_critic_slope`, `prevent_sparse_highd_critic_collapse` | *(split from `law2`)* | [`theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry) |
| **`potential-force`** (§3.2) | Dimension-independent pointwise normal-bundle dissipation | `law2` → `law2_dissip` (2.2) | `sustain_manifold_normal_dissipation` | *(split from `law2`)* | [`theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry) |
| **`potential-force`** (§3.2) | Unbiased mixed second-order derivative faithfulness | `law2` → `law2_deriv` (2.3) | `preserve_mixed_derivative_faithfulness` | *(split from `law2`)* | [`theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry) |
| **`potential-force`** (§3.2) | Finite-sample potential generalization & empirical-peak smoothness | `law2` → `law2_gen` (2.4) | `resist_finite_sample_critic_memorization` | *(extended under `law2`)* | [`theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry) |
| **`identifiability`** (§3.3) | Partial & corrupted observation injectivity / co-observed coupling | `law3` → `law3_obs` (3.1) | `recover_partially_observed_distribution`, `recover_cost_conditioned_optima` | `law5a` | [`theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability) |
| **`identifiability`** (§3.3) | Intrinsic/feature-space scale & non-local transport identifiability | `law3` → `law3_metric` (3.2) | `resolve_multiscale_and_intrinsic_subspace_metric`, `transport_across_beyond_horizon_valleys` | `law3a`, `law5b` | [`theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability) |
| **`identifiability`** (§3.3) | Conditional fiber, singleton discrete context & outer-tail deconfounding | `law3` → `law3_cond_fiber` (3.3a) | `deconfound_conditional_fiber_and_tails`, `preserve_high_cardinality_discrete_conditional_diversity` | `law3b`, `law5c`, `law3_fiber` | [`theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability) |
| **`identifiability`** (§3.3) | Bidirectional continuous fiber inversion | `law3` → `law3_bigan_inv` (3.3b) | `invert_bidirectional_encoder_fibers` | `law3b`, `law5c`, `law3_fiber` | [`theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability) |
| **`pullback-geometry`** (§3.4) | Width- & trust-calibrated functional realization & Kreiss control | `law4` → `law4_narrow_trust` (4.1a) | `control_functional_trust_and_kreiss_transients` | `law4_1`, `law4_realize` | [`theory-learnings.md` §3.4](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) |
| **`pullback-geometry`** (§3.4) | BatchNorm & convolutional operator stability & 1D affine parity | `law4` → `law4_bn_conv` (4.1b) | `preserve_operator_and_norm_realization_parity` | `law4_3`, `law4_realize` | [`theory-learnings.md` §3.4](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) |
| **`pullback-geometry`** (§3.4) | Pathology-witnessed rotated spectral conditioning | `law4` → `law4_cond` (4.2, spectral) | `recover_deep_spectral_conditioning` | `law4_2` | [`theory-learnings.md` §3.4](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) |
| **`temporal-filtering`** (§3.5) | Homogeneous scale memory, shock/wakeup filtering, conditioned settling, clock-free restart & low-precision tolerance | `law4` → `law4_cond` (4.2, temporal) | `preserve_multi_decade_scale_homogeneity`, `filter_nonstationary_shocks_and_cold_wakeups`, `preserve_clockfree_restart_invariance`, `tolerate_low_precision_quantization_noise`, `sustain_conditioned_equilibrium_settling` | `law4_4` | [`theory-learnings.md` §3.5](theory-learnings.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) |
| **`symplectic-game`** (§3.6) | Coupled multi-player rotation, timescale balance & Pareto non-ascent | `law4` → `law4_game` (4.3) | `contract_pure_adversarial_rotation`, `maintain_two_player_timescale_balance`, `resolve_multi_objective_pareto_conflict` | `law4_5` | [`theory-learnings.md` §3.6](theory-learnings.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) |
| **`energy-action`** (§4) | Per-step compute, AD dispatch & memory-sync economy | `law5` → `law5_step` (5.1) | `minimize_per_step_compute_and_memory_overhead` | *(elevated from overarching cost)* | [`theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings) |
| **`energy-action`** (§4) | Finite-horizon `J-to-Q` & amortized suite yield | `law5` → `law5_action` (5.2) | `minimize_finite_horizon_energy_to_quality` | *(elevated from overarching cost)* | [`theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings) |

A *capability* is an observable learning demand. The registry binds theory domains and cross-cutting principles to capabilities. Tasks declare which capabilities they isolate or exercise. That lets an experiment keep its identity when the theoretical account changes. A capability with no isolating test is a coverage gap. An observation outside the current catalog can motivate a new demand or a revision of the theory. [Capability guide](forge-capabilities.md) · [Capability declarations](../configs/forge/capabilities.json) · [Theory bindings](../configs/forge/laws.json)


---

## 2. Cross-Cutting Mathematical Principles

Three recurring mathematical obstructions appear across representation, critic geometry, statistical identifiability, parameter-to-function pullback, temporal filtering, and multi-player dynamics. Promoting them to cross-cutting principles avoids duplicating the same symmetry, minibatch-estimation, and empirical-generalization motifs across individual laws.

### Principle A (`gauge-invariance`) — Coordinate, Representation & Gauge Invariance

**Principle:** *Changing coordinate units, orthogonal bases, tensor reshapes, redundant network parameterizations, or additive potential constants should not distort trajectories in probability-distribution space.*

Let $`\mathcal{G}`$ denote a symmetry group acting on data coordinates, latent coordinates, potential offsets, or parameter representations without changing the underlying statistical problem $`P_Y`$. Any objective, regularizer, metric, or discrete update rule that breaks $`\mathcal{G}`$-equivariance injects arbitrary geometric distortion whenever a task is rescaled, rotated, reshaped, widened, or reparameterized. Seven concrete manifestations govern the individual laws:

1. **Orthogonal $`O(d)`$ covariance equivariance ([§3.1](#31-representational-chart-representational-and-chart-economy)):** Replacing full or low-rank local covariance $`\Sigma_k`$ with an isotropic scalar trace $`v_k I_d`$ or an axis-aligned diagonal estimator breaks rotational invariance in $`O(d)`$ and collapses anisotropic supports.
2. **Dimensionless whitened critic slope & additive logit gauge ([§3.2](#32-potential-force-potential-force-and-dissipation-geometry)):** Under coordinate rescaling $`x \mapsto s_{\text{data}} \tilde{x}`$ with $`\tilde{D}_\psi(\tilde{x}) := D_\psi(s_{\text{data}}\tilde{x})`$, spatial gradients scale as $`\nabla_{\tilde{x}} \tilde{D}_\psi(\tilde{x}) = s_{\text{data}} \nabla_x D_\psi(x)`$. Slope regularity must therefore constrain the dimensionless product $`s_{\text{data}} \lVert \nabla_x D_\psi(x) \rVert_2 \le \kappa`$ rather than raw $`\lVert \nabla_x D_\psi(x) \rVert_2 \le \kappa`$, while explicitly anchoring the additive logit gauge $`D_\psi \mapsto D_\psi + c`$ that leaves $`\nabla_x D_\psi`$ and relativistic differences $`D_\psi(x_r) - D_\psi(x_f)`$ invariant.
3. **Whitening-invariant intrinsic metrics & 2D/3D/4D reshape parity ([§3.2](#32-potential-force-potential-force-and-dissipation-geometry), [§3.3](#33-identifiability-observation-metric-and-fiber-identifiability)):** Statistical transport metrics and slope diagnostics must operate in whitening-invariant intrinsic or feature coordinates free of arbitrary ambient-dimension cutoffs and strictly invariant across flattened 2D tensors, reshaped 3D sequence tensors $`[B, L, D]`$, and reshaped 4D spatial tensors.
4. **Internal homogeneous reparameterization & external output gain ([§3.4](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)):** In positively homogeneous networks, rescaling $`W_1' = \alpha W_1, W_2' = \alpha^{-1} W_2`$ ($`\alpha > 0`$) leaves the represented function identical while distorting raw Euclidean parameter updates; rescaling external output gain $`f' = \gamma f`$ amplifies uncalibrated parameter steps superlinearly in $`\gamma`$.
5. **Width & operator-class functional parity ([§3.4](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)):** Realized hidden feature displacement $`\lVert \Delta h_\ell \rVert_{\text{RMS}}`$ depends on effective receptive fan-in $`n_{\text{in,eff}}`$ for matrix, 1D sequence convolutional, 2D spatial convolutional, and attention projection operators (with exact parity between 2D Linear, 3D $`1\times 1`$ 1D-Conv, and 4D $`1\times 1`$ 2D-Conv operators) and is strictly independent of parameter count $`\mathrm{numel}`$ for 1D biases and normalization affine scales.
6. **Singular-basis equivariance ([§3.4](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)):** Spectral preconditioning of matrix gradients $`G = U \Sigma V^\top`$ must act equivariantly under $`G \mapsto Q_L G Q_R^\top`$ ($`Q_L \in O(m), Q_R \in O(n)`$), amplifying collapsed subdominant singular modes along their true rotated singular basis rather than along coordinate axes.
7. **Trajectory degree-0 gradient scaling, strict state homogeneity & conditioning-modality invariance ([§3.5](#35-temporal-filtering-online-temporal-filtering-and-scale-memory)):** Rescaling an entire gradient history $`(g_1, \dots, g_t) \mapsto (c g_1, \dots, c g_t)`$ ($`c > 0`$) should leave causal stateful updates invariant ($`U_t(c g_1, \dots, c g_t) = U_t(g_1, \dots, g_t)`$), forbidding unscaled additive constants ($`\varepsilon > 0`$) in optimizer, prior, or critic-scale state; likewise, passing conditioning metadata as discrete integer tokens versus continuous embeddings must not silence equilibrium settling.

*Problem-side capabilities governed (8):* [`recover_anisotropic_local_covariance`](../reports/forge/capabilities/recover_anisotropic_local_covariance.md), [`maintain_scale_equivariant_critic_slope`](../reports/forge/capabilities/maintain_scale_equivariant_critic_slope.md), [`resolve_multiscale_and_intrinsic_subspace_metric`](../reports/forge/capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md), [`control_functional_trust_and_kreiss_transients`](../reports/forge/capabilities/control_functional_trust_and_kreiss_transients.md), [`preserve_operator_and_norm_realization_parity`](../reports/forge/capabilities/preserve_operator_and_norm_realization_parity.md), [`recover_deep_spectral_conditioning`](../reports/forge/capabilities/recover_deep_spectral_conditioning.md), [`preserve_multi_decade_scale_homogeneity`](../reports/forge/capabilities/preserve_multi_decade_scale_homogeneity.md), [`sustain_conditioned_equilibrium_settling`](../reports/forge/capabilities/sustain_conditioned_equilibrium_settling.md).

### Principle B (`plug-in-bias`) — Finite-Sample Nonlinear Estimation (Plug-in) Bias

**Principle:** *Substituting a finite-sample, low-rank, or stochastically probed unbiased estimator $`\hat{\theta}`$ into a nonlinear functional $`\Psi(\hat{\theta})`$ generically incurs systematic bias $`\mathbb{E}[\Psi(\hat{\theta})] \neq \Psi(\mathbb{E}[\hat{\theta}])`$, variance-driven shrinkage, or rare-event blindness whenever sample count or probe rank is small relative to ambient dimension, mode count, or stratum count.*

For any smooth nonlinear functional $`\Psi`$ and unbiased estimator $`\hat{\theta}`$ with covariance $`\mathrm{Cov}(\hat{\theta}) = \Sigma_{\hat{\theta}}`$, a second-order expansion around $`\theta = \mathbb{E}[\hat{\theta}]`$ gives the generic plug-in bias:

$$
\mathbb{E}\left[\Psi(\hat{\theta})\right] - \Psi(\theta) \enspace\approx\enspace \frac{1}{2}\thinspace\mathrm{tr}\left(\nabla^2 \Psi(\theta)\thinspace\Sigma_{\hat{\theta}}\right),
$$

with exact Jensen sign reversals whenever $`\Psi`$ is strictly concave ($`\nabla^2 \Psi \prec 0`$, systematic downward bias) versus strictly convex ($`\nabla^2 \Psi \succ 0`$, systematic upward bias / false triggering), and exact quadratic variance terms whenever $`\Psi(\hat{\theta}) = \lVert \hat{\theta} - \theta_\star \rVert^2`$ is minimized over a parameter entering $`\Sigma_{\hat{\theta}}`$. Five recurring obstructions across the laws are direct instances of Principle B:

1. **Rank-deficient single-sketch Frobenius shrinkage ([§3.1](#31-representational-chart-representational-and-chart-economy)):** Minimizing $`\mathbb{E}_U[\lVert \hat{\Sigma}_U - \Sigma_k \rVert_F^2]`$ with a single rank-$`n_{\text{dirs}} < d_z`$ sketch adds a positive $`\Sigma`$-dependent variance penalty that biases the minimizer down to $`\Sigma^\star = \frac{n_{\text{dirs}}}{d_z} v I_{d_z}`$; replacing the single-sketch square with a **two-independent-sketch U-statistic** ($`U_1 \perp U_2`$) eliminates the bias identically for all $`n_{\text{dirs}} \ge 1`$.
2. **Nonlinear slope-penalty Jensen bias under stochastic probes ([§3.2](#32-potential-force-potential-force-and-dissipation-geometry)):** Evaluating $`\Phi(s_{\text{data}}^2 \hat{s})`$ on a $`K`$-probe unbiased squared-norm estimator $`\hat{s}`$ incurs strict negative bias for strictly concave $`\Phi`$ and strict positive over-penalization / false triggering below threshold $`\kappa`$ for convex cap penalties.
3. **Finite-batch independent-mask $`L_2^2`$ shrinkage ([§3.3](#33-identifiability-observation-metric-and-fiber-identifiability)):** Even though population $`W_2^2(M_1 \odot X, M_2 \odot Y) = 0`$ uniquely identifies $`X \stackrel{d}{=} Y`$, finite batches with $`B \ll \binom{D}{pD}`$ pair independent masks $`M_1 \perp M_2`$, biasing the expected squared Euclidean coupling minimizer to $`X^\star = p\,\mathbb{E}[Y]`$ unless distances are normalized over co-observed coordinate intersections.
4. **Sparse-stratum outer-tail leverage starvation ([§3.3](#33-identifiability-observation-metric-and-fiber-identifiability)):** Under $`T`$ conditional strata and batch size $`B`$, outer-$`\alpha`$ tails receive only $`\mathbb{E}[n_{t,\alpha}] \approx \alpha B / T`$ samples per batch; when $`\alpha B / T \lesssim 1`$, single-batch local regression suffers $`\Omega(p/n_t)`$ leverage inflation and hat-matrix attenuation, requiring cross-batch statistical aggregation and equal-weight midpoint residualization.
5. **Small probe-batch rare-mode blindness & nullspace leakage ([§3.4](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)):** Evaluating realized functional displacement on a probe batch of size $`B_p`$ misses minority modes of probability mass $`p`$ with probability $`(1 - p)^{B_p}`$, dilutes single-mode spikes by $`1/\sqrt{B_p}`$ under unweighted RMS, and leaves an unmonitored probe-Jacobian nullspace of dimension at least $`P - B_p d_{\text{out}}`$.
6. **Singleton- and small-stratum discrete conditional repulsion collapse ([§3.3](#33-identifiability-observation-metric-and-fiber-identifiability)):** When high-cardinality discrete contexts ($`\lvert \mathcal{C} \rvert \gg B`$) yield singleton batch strata ($`n_c = 1`$ almost surely), exact-match within-stratum transport has zero off-diagonal fake–fake pairs ($`n_c(n_c - 1) = 0`$), eliminating repulsion and collapsing stochastic multimodal conditional fibers $`P(Y \mid c)`$ into pointwise conditional-mean regression; even for finite small strata ($`2 \le n_c \le 20`$), non-hollow self-coupling dumps most of $`P_{xx}`$ onto the zero-cost diagonal, so post-hoc diagonal deletion contracts conditional dispersion unless hollow self-coupling is applied uniformly across dimensions.

*Problem-side capabilities governed (6):* [`preserve_highd_full_rank_covariance`](../reports/forge/capabilities/preserve_highd_full_rank_covariance.md), [`preserve_mixed_derivative_faithfulness`](../reports/forge/capabilities/preserve_mixed_derivative_faithfulness.md), [`recover_partially_observed_distribution`](../reports/forge/capabilities/recover_partially_observed_distribution.md), [`deconfound_conditional_fiber_and_tails`](../reports/forge/capabilities/deconfound_conditional_fiber_and_tails.md), [`preserve_high_cardinality_discrete_conditional_diversity`](../reports/forge/capabilities/preserve_high_cardinality_discrete_conditional_diversity.md), [`control_functional_trust_and_kreiss_transients`](../reports/forge/capabilities/control_functional_trust_and_kreiss_transients.md).

### Principle C (`empirical-generalization`) — Finite-Dataset Empirical-Support Generalization

**Principle:** *Training an overcapacity adversary or transport learner against a fixed finite empirical measure $`\hat{P}_N = \frac{1}{N}\sum_{i=1}^N \delta_{x_i}`$ drawn from a continuous population distribution $`P_Y`$ faces a fundamental empirical–population support singularity that persists even at full-batch $`B = N`$ and exact deterministic differentiation $`K = d`$ — strictly distinct from Principle B's finite-batch plug-in variance, which vanishes as $`B \to \infty, K \to d`$.*

#### Theorem C.1 (Empirical–Population Support Singularity & Full-Batch Persistence)

Let $`P_Y`$ be an atomless (continuous) probability measure on $`\mathbb{R}^d`$, and let $`\mathcal{D}_N = \{x_1, \dots, x_N\} \stackrel{\text{i.i.d.}}{\sim} P_Y`$ define the empirical measure $`\hat{P}_N := \frac{1}{N}\sum_{i=1}^N \delta_{x_i}`$.

1. **Mutual singularity & full-batch persistence:** Because $`P_Y(\mathcal{D}_N) = 0`$ while $`\hat{P}_N(\mathcal{D}_N) = 1`$, $`\hat{P}_N \perp P_Y`$ are mutually singular ($`\mathrm{TV}(\hat{P}_N, P_Y) = 1`$). Even under full-batch training ($`B = N`$, zero minibatch sampling variance) and exact deterministic gradients ($`K = d`$, zero stochastic probe bias), every [Principle B (`plug-in-bias`)](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias) variance term vanishes identically while the empirical–population discrepancy remains nonzero.
2. **Capacity–sample generalization bound:** For any symmetric bounded critic function class $`\mathcal{F}_D = -\mathcal{F}_D \subset \{D: \mathbb{R}^d \to [-M, M]\}`$ with empirical Rademacher complexity $`\mathfrak{R}_N(\mathcal{F}_D) := \mathbb{E}_{\mathcal{D}_N, \varepsilon}\!\left[\sup_{D \in \mathcal{F}_D} \frac{1}{N}\sum_{i=1}^N \varepsilon_i D(x_i)\right]`$, symmetrization yields with probability at least $`1 - \delta`$:

$$
\sup_{D \in \mathcal{F}_D} \left\lvert \mathbb{E}_{\hat{P}_N}[D] - \mathbb{E}_{P_Y}[D] \right\rvert \enspace\le\enspace 2\thinspace \mathfrak{R}_N(\mathcal{F}_D) + 2M\sqrt{\frac{\ln(2/\delta)}{2N}}.
$$

   When critic capacity $`P_D`$ is small relative to $`N`$ ($`\mathfrak{R}_N(\mathcal{F}_D) \ll M`$), empirical and population adversarial objectives agree closely. When $`P_D \gg N`$ permits interpolating $`\mathcal{D}_N`$ ($`\mathfrak{R}_N(\mathcal{F}_D) = \Theta(M)`$), **even at the exact population optimum $`P_G = P_Y`$**, an unconstrained or endpoint-only constrained critic separates $`\hat{P}_N`$ from both $`P_Y`$ and $`P_G`$ by erecting localized peaks on $`\mathcal{D}_N`$.
3. **Scale-invariant overfitting ratio $`r_v`$:** Define the dimensionless critic overfitting ratio (Karras et al., 2020):

$$
r_v(D) \enspace:=\enspace \frac{\mathbb{E}_{\hat{P}_N}[D] - \mathbb{E}_{P_Y}[D]}{\mathbb{E}_{\hat{P}_N}[D] - \mathbb{E}_{P_G}[D]} \qquad \left(\mathbb{E}_{\hat{P}_N}[D] > \mathbb{E}_{P_G}[D]\right).
$$

   Unlike raw logit separation $`\Delta_{\text{gen}}(D) := \mathbb{E}_{\hat{P}_N}[D] - \mathbb{E}_{P_Y}[D]`$ — which can be artificially shrunk by compressing logit scale ($`D \mapsto \epsilon D`$) without reducing memorization — $`r_v`$ is strictly affine-invariant ($`r_v(cD + b) = r_v(D)`$ for all $`c > 0, b \in \mathbb{R}`$), satisfies $`r_v = 0`$ identically under infinite streaming data ($`N = \infty`$) or perfect generalization, surges toward $`r_v \to 1`$ as held-out population logits $`D(x_{\text{test}})`$ collapse toward fake logits $`D(x_{\text{fake}})`$, and **exceeds $`r_v > 1`$** ($`\mathbb{E}_{P_Y}[D] < \mathbb{E}_{P_G}[D] < \mathbb{E}_{\hat{P}_N}[D]`$) whenever a memorizing critic pulls $`P_G`$ to copy finite training atoms $`\mathcal{D}_N`$ more closely than held-out draws from $`P_Y`$ (collapsing the nearest-neighbor train-vs-held-out novelty ratio below $`1`$ even while coarse low-dimensional feature moments appear deceptively accurate).
4. **Discrete-atomic boundary (non-blurring duality):** If $`P_Y = \sum_{m=1}^M w_m \delta_{a_m}`$ is genuinely discrete atomic with finite cardinality $`M \ll N`$, then $`P_Y(\mathcal{D}_N) \to 1`$ and $`\hat{P}_N`$ shares exact support with $`P_Y`$ ($`r_v \to 0`$ even for sharp critics). Empirical-generalization regularization must therefore separate empirical-atom memorization of continuous $`P_Y`$ from legitimate atomic support resolution ([§3.1](#31-representational-chart-representational-and-chart-economy)), without indiscriminately blurring discrete targets or throttling healthy overcapacity critics when $`N = \infty`$.

Four cross-law manifestations anchor Principle C across the modular laws:
1. **Endpoint-blind peaks & high-D Lipschitz slack ([§3.2](#32-potential-force-potential-force-and-dissipation-geometry)):** Overcapacity critics memorize $`\mathcal{D}_N`$ via smooth zero-gradient peaks invisible to endpoint-only gradient penalties (`Theorem 2.4A`) and exploit $`O(\sqrt{d})`$ raw-vs-whitened Lipschitz slack (`Theorem 2.4B`).
2. **Empirical vs. population IPM identifiability ([§3.3](#33-identifiability-observation-metric-and-fiber-identifiability)):** Without complexity control on $`\mathcal{F}_D`$, empirical IPM divergence between $`\hat{P}_N`$ and $`P_G`$ does not vanish at $`P_G = P_Y`$.
3. **Discrete–continuous support duality & prior-mediated copying ([§3.1](#31-representational-chart-representational-and-chart-economy)):** Indiscriminate smoothing destroys genuinely atomic supports ($`P_Y = \hat{P}_N`$). Conversely, while overcapacity critic memorization occurs even under a fixed unimodal Gaussian prior (stalling held-out $`P_Y`$ quality with $`r_v \in (0, 1)`$), expressive adaptive multimodal priors allow the generator to track memorized empirical peaks directly — converting held-out quality stall into training-atom copying ($`r_v > 1`$, nearest-neighbor novelty collapse).
4. **Runaway adversarial breakout feedback ([§3.6](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)):** Rising $`r_v`$ degrades generator alignment with $`P_Y`$, stalling $`P_G`$ and handing the critic a nearly stationary empirical separation task over repeated epochs that triggers abrupt late-epoch memorization breakout.

*Problem-side capabilities governed (1):* [`resist_finite_sample_critic_memorization`](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md).

---

## 3. Modular Learning Laws

Each law below follows a uniform seven-part theoretical specification (*Statement*, *Motivation*, *Mathematical Formulation*, *Prior Literature*, *Operational Criteria*, *Falsification Criteria*, *Open Questions*) followed by a direct link to its empirical verification and failure postmortems in [`docs/theory-learnings.md`](theory-learnings.md).

---

### 3.1 [`representational-chart`] Representational and Chart Economy

*Scope: Generative Pushforward Models · Registry mapping: `law1` (`law1_aniso`, `law1_highd_rank`, `law1_chart`)*  
*Fundamental question: Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*  
*Problem-side capabilities governed (7):* [`represent_disconnected_multimodal_support`](../reports/forge/capabilities/represent_disconnected_multimodal_support.md), [`recover_anisotropic_local_covariance`](../reports/forge/capabilities/recover_anisotropic_local_covariance.md), [`preserve_highd_full_rank_covariance`](../reports/forge/capabilities/preserve_highd_full_rank_covariance.md), [`interpolate_smooth_curved_manifold`](../reports/forge/capabilities/interpolate_smooth_curved_manifold.md), [`recover_exact_discrete_codebook`](../reports/forge/capabilities/recover_exact_discrete_codebook.md), [`resolve_noisy_discrete_atomic_support`](../reports/forge/capabilities/resolve_noisy_discrete_atomic_support.md), [`preserve_codebook_recovery_across_noise_scales`](../reports/forge/capabilities/preserve_codebook_recovery_across_noise_scales.md).

#### Statement

Whenever a generative system represents a target probability measure $`P_Y`$ by pushing a latent measure $`P_Z`$ through a continuous map $`G_\theta`$, topological and metric mismatch between $`\mathrm{supp}(P_Z)`$ and $`\mathrm{supp}(P_Y)`$ imposes a sharp, adversary-independent trade-off between valley probability mass ("ghost" samples), transport approximation error, and generator Jacobian magnitude $`\lVert J_G \rVert_\infty`$. Minimizing representational chart action $`\mathcal{A}_{\text{WFR}} / \mathcal{A}_{\min}`$ requires balancing the geometric burden carried by $`G_\theta`$ against the statistical, memory, and synchronization burden carried by $`P_Z`$ — separating *where* disconnected probability mass resides from *how* local geometry is transformed on separated targets while preserving smooth tangent charts on connected manifolds.

Three sub-conditions formalize `representational-chart`:
- **Anisotropic Local Metric & Mass/Variance Conservation (`law1_aniso`):** By [Principle A (`gauge-invariance`)](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance), local pushforward regularization must preserve **full or low-rank local covariance** $`\Sigma_k`$ ($`\kappa_k \gg 1`$) and conserve probability mass ($`\sum_k w_k = 1`$) and variance across merges, splits, and small-batch ($`B < K`$) updates rather than collapsing local geometry onto a scalar trace $`v_k I_d`$.
- **High-Dimensional Full-Rank Covariance Conservation (`law1_highd_rank`):** By [Principle B (`plug-in-bias`)](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias), whenever stochastic Jacobian-covariance matching operates with fewer probe directions than latent dimension ($`n_{\text{dirs}} < d_z`$), the objective must use an **unbiased two-independent-sketch U-statistic** (or exact Gram trace identity) rather than a single-sketch squared Frobenius norm, eliminating quadratic shrinkage bias across all coordinates.
- **Discrete–Continuous Chart Duality (`law1_chart`):** Representational behavior across the continuum from discrete atomic supports to smooth connected manifolds must exhibit a **continuous phase response** as within-cluster spread relative to inter-cluster spacing ($`\sigma_{\text{intra}} / \Delta_{\text{inter}} \in [0, 1]`$) varies — avoiding discontinuous cliffs as $`\sigma_{\text{intra}} \to 0^+`$ under small observation noise while maintaining smooth tangent geodesic and barycentric interpolation on connected curved manifolds without straight off-manifold chord ghosts. Computing a specific summary statistic such as the dimensionless annular-gap ratio $`\rho_{\text{atom}} := \sigma_{\text{intra}} / \Delta_{\text{inter}}`$ is one plausible engineering parameterization of this trade-off, not a universal requirement imposed on every successful trainer.

#### Motivation

Generative models are commonly constructed from a fixed isotropic Gaussian prior $`P_Z = \mathcal{N}(0, I_{d_z})`$ and a continuous neural map $`G_\theta`$. On separated multimodal targets, forcing a single connected latent space to traverse low-density valleys compels $`G_\theta`$ to concentrate extreme local stretching along thin latent boundaries, inflating gradient norms, wasting network capacity, and leaving visible probability mass in empty inter-mode valleys.

At the same time, adaptive or multimodal priors are **not free**: maintaining a streaming prior incurs bookkeeping, assignment, memory, and synchronization costs, finite-batch variance when minibatch size $`B`$ is smaller than mode count $`M`$, and granularity artifacts on smooth connected manifolds. Equally, isotropic local variance trackers ($`v_k I_d`$), single-sketch quadratic pullback estimators when $`n_{\text{dirs}} < d_z`$, and hard zero-radius discrete switches each induce distinct representational failures on anisotropic supports, high-dimensional clusters, and noisy codebooks. `representational-chart` therefore frames representation as a **division-of-labor, local-metric faithfulness, phase-continuity, and total-cost trade-off**, not an unconditional mandate for disconnected priors.

#### Mathematical Formulation

Let $`(Z, P_Z)`$ be a latent probability space with full topological support $`\mathrm{supp}(P_Z) = Z`$, let $`G_\theta: Z \to \mathbb{R}^d`$ be a continuous map with global Lipschitz constant $`L := \sup_{z \neq z'} \lVert G_\theta(z) - G_\theta(z') \rVert_2 / \lVert z - z' \rVert_2`$ ($`= \sup_z \lVert J_G(z) \rVert_2`$ for $`C^1`$ maps), and let $`P_G := (G_\theta)_\# P_Z`$ be the pushforward measure.

Let $`P_Y = \sum_{m=1}^M w_m P_m`$ ($`w_m > 0, \sum_{m=1}^M w_m = 1`$) be a target measure whose high-probability mode cores $`K_1, \dots, K_M \subset \mathbb{R}^d`$ have pairwise separation $`\Delta := \min_{i \neq j} \mathrm{dist}(K_i, K_j) > 0`$, defining the inter-mode valley $`V := \mathbb{R}^d \setminus \bigcup_{m=1}^M K_m`$ and valley bridge mass $`p_{\text{bridge}} := P_G(V)`$.

1. **Topological Support Impossibility vs. Quantitative Lipschitz Cliffs:**
   - *Exact disconnected support:* When $`\mathrm{supp}(P_Y) = \bigcup_{m=1}^M K_m`$ ($`M \ge 2, \Delta > 0`$) is compact and disconnected while $`Z`$ is connected, $`\mathrm{supp}(P_G) = \overline{G_\theta(Z)}`$ is connected, forcing $`P_G \neq P_Y`$ and $`D_{\mathrm{KL}}(P_G \Vert P_Y) = +\infty`$ identically for every mode-covering continuous $`G_\theta`$.
   - *Connected-support mixtures (e.g., Gaussian mixtures):* Because every non-degenerate Gaussian mixture has connected support $`\mathbb{R}^d`$, topological connectedness does **not** forbid exact $`C^\infty`$ pushforwards; instead, exact transport (such as the 1D Brenier map) incurs a super-exponential quantitative slope cliff scaling as $`\exp(\Omega((\Delta/\sigma)^2))`$ across deep valleys.
   - *Arbitrary metric approximation is achievable:* Even on strictly disconnected compact supports, continuous pushforwards approximate $`P_Y`$ arbitrarily closely in $`W_1, W_2, \mathrm{TV}, \mathrm{MMD}`$, and $`p_{\text{bridge}} \le \alpha`$ for every $`\alpha > 0`$ (constructively attained for $`M = 2`$ by a piecewise-linear ramp $`G_\delta(z_1) = \mathrm{clamp}(\frac{\Delta}{2\delta} z_1, -\frac{\Delta}{2}, \frac{\Delta}{2})`$), at the price of blowing up $`L = \Theta(\Delta/\delta)`$.
   - *Sharp dimension-free Borell–TIS lower bounds ($`\forall d_z \ge 1`$):* Pushing $`P_Z = \mathcal{N}(0, I_{d_z})`$ to cover $`M`$ equal-mass separated cores with $`p_{\text{bridge}} \le \alpha`$ forces:

$$
\lVert J_G \rVert_\infty \enspace\ge\enspace \frac{\Delta}{2\left(\Phi^{-1}(1/M) - \Phi^{-1}((1 - \alpha)/M)\right)} \enspace\sim\enspace \frac{\sqrt{2\ln M}}{2\ln(1/(1-\alpha))}\thinspace\Delta \qquad (M \to \infty,\enspace \text{fixed }\alpha),
$$

   reducing for $`M = 2`$ to $`L \ge \Delta / [2\Phi^{-1}((1+\alpha)/2)]`$, with attained minimax metric lower bounds $`W_1(P_G, P_Y) \gtrsim \frac{\Delta^2}{4\sqrt{2\pi}L}`$ ($`L = \Omega(\Delta^2/\varepsilon)`$) and $`W_2^2(P_G, P_Y) \gtrsim \frac{\Delta^3}{12\sqrt{2\pi}L}`$ ($`L = \Omega(\Delta^3/\varepsilon^2)`$). Independently of valleys, the Gaussian Poincaré inequality enforces the macroscopic spread bound $`\lambda_{\max}(\mathrm{Cov}(G(Z))) \le \mathbb{E}[\lVert J_G(Z) \rVert_2^2] \le L^2`$.

2. **Anisotropic Local Metric & Two-Sketch Unbiased Covariance Matching ([Principles A & B](#2-cross-cutting-mathematical-principles)):**
   - Local pushforward covariance $`\Sigma_{\text{push}}(z) = J_G(z)\Sigma_Z(z)J_G(z)^\top`$ must match full (low-D) or low-rank-plus-diagonal local target covariance $`\Sigma_k`$ ($`\kappa_k = \lambda_{\max}(\Sigma_k)/\lambda_{\min}(\Sigma_k) \gg 1`$). Collapsing an anisotropic 2D covariance with aspect ratio $`\kappa`$ onto its isotropic scalar trace $`v I_2`$ incurs exact relative Frobenius error $`\frac{\kappa^2 - 1}{\sqrt{2(\kappa^4 + 1)}}`$ and loses overlap/connectivity above the critical aspect ratio $`\kappa^*(2) = 8.665`$.
   - Approximating $`\Sigma := \Sigma_{\text{push}}`$ via a rank-$`n_{\text{dirs}}`$ orthonormal sketch $`\hat{\Sigma}_U = \frac{d_z}{n_{\text{dirs}}}\sum_{a=1}^{n_{\text{dirs}}} (J_G u_a)(J_G u_a)^\top`$ with $`n_{\text{dirs}} < d_z`$ under a single-sketch squared Frobenius objective incurs exact quadratic plug-in bias for Haar-orthonormal $`U`$:

$$
\mathbb{E}_U\left[\lVert \hat{\Sigma}_U - v I_{d_z} \rVert_F^2\right] \enspace=\enspace \lVert \Sigma - v I_{d_z} \rVert_F^2 \enspace+\enspace \frac{d_z - n_{\text{dirs}}}{n_{\text{dirs}}(d_z - 1)(d_z + 2)}\left[(d_z - 2)\thinspace\mathrm{tr}(\Sigma^2) + d_z\thinspace(\mathrm{tr}\thinspace\Sigma)^2\right],
$$

   which reduces deterministically on any isotropic $`\Sigma = c I_{d_z}`$ (for every rank-$`n_{\text{dirs}}`$ orthonormal sketch) to $`\lVert \Sigma - v I_{d_z} \rVert_F^2 + \frac{d_z - n_{\text{dirs}}}{n_{\text{dirs}}}\,\mathrm{tr}(\Sigma^2)`$, shifting the exact global minimizer to **$`\Sigma^\star = \frac{n_{\text{dirs}}}{d_z}\,v I_{d_z}`$**. Unbiased stochastic covariance matching requires a **two-independent-sketch U-statistic** ($`U_1 \perp U_2`$):

$$
\mathcal{L}_{\text{U-cov}}(\Sigma; \Sigma_k) \enspace=\enspace \mathbb{E}_{U_1 \perp U_2}\left[\langle \hat{\Sigma}_{U_1} - \Sigma_k,\enspace \hat{\Sigma}_{U_2} - \Sigma_k \rangle_F\right] \enspace=\enspace \lVert \Sigma - \Sigma_k \rVert_F^2,
$$

   whose unique minimizer is $`\Sigma^\star = \Sigma_k`$ for all $`n_{\text{dirs}} \ge 1`$.

3. **Continuous Discrete–Continuous Phase Response & Finite-Batch Mass Conservation:**
   - As an example dimensionless order parameter characterizing target granularity, define the **annular-gap ratio** $`\rho_{\text{atom}} := \sigma_{\text{intra}} / \Delta_{\text{inter}} \in [0, 1]`$, comparing intra-cluster dispersion $`\sigma_{\text{intra}}`$ against nearest inter-cluster spacing $`\Delta_{\text{inter}}`$. Exact atomic codebooks occupy $`\rho_{\text{atom}} = 0`$, noisy discrete codebooks occupy $`0 < \rho_{\text{atom}} \ll 1`$, and smooth continuous manifolds satisfy $`\rho_{\text{atom}} \sim 1`$. The problem invariant is smooth representational response across $`\sigma_{\text{intra}} / \Delta_{\text{inter}} \in [0, 1]`$ with no hard discontinuity at an arbitrary near-zero cutoff $`\tau_0 \to 0^+`$ (whether realized implicitly by a unified transport geometry or explicitly via an estimator such as $`\rho_{\text{atom}}`$).
   - A matched pair of jitter levels can falsify a joint atom-recovery requirement at those endpoints. Both a steep continuous response and a discontinuity can fit the same two observations. [Matched codebook observations](../reports/forge/matched-codebook-noise/README.md)
   - Streaming representations must conserve total probability mass $`\sum_{k=1}^K w_k = 1`$ ($`w_k \ge 0`$) across splits, merges, and unequal mode weights when minibatch size $`B < M`$.

#### Prior Literature

- *Gaussian isoperimetry & continuous-pushforward cliffs:* Borell (1975) and Sudakov–Tsirelson established the sharp Gaussian isoperimetric inequality $`\gamma_{d_z}(A^r) \ge \Phi(\Phi^{-1}(\gamma_{d_z}(A)) + r)`$. Tanielian et al. (ICML 2020) derived the resulting bimodal precision–recall / Lipschitz bound for continuous pushforwards of $`\mathcal{N}(0, I_{d_z})`$. Cornish et al. (ICML 2020) proved bi-Lipschitz blowup of continuous bijective normalizing flows on disconnected supports.
- *Multimodal priors:* Gurumurthy et al. (DeLiGAN, CVPR 2017) and Khayatkhoei et al. (NeurIPS 2018) showed empirically that mixture priors and disconnected generators alleviate mode-bridging failures on separated targets.
- *Macroscopic spread lower bound:* By the Gaussian Poincaré inequality, $`\lambda_{\max}(\mathrm{Cov}(G(Z))) \le \mathbb{E}[\lVert J_G(Z) \rVert_2^2] \le L^2`$ independently of inter-mode valleys.

#### Operational Criteria

- A curved interpolation claim needs a correspondence between each endpoint pair, each latent interpolation time and its target position. Constant angular speed is an explicit choice of parametrization on a circular arc. Paired finite differences can test step size and direction on the declared grid. Smoothness between sampled times remains open. [Trained arc test](../reports/forge/paired-arc/README.md)


- Valley bridge mass $`p_{\text{bridge}}`$, discrete mode coverage, and mode-mass total variation on separated multimodal targets.
- Empirical generator Jacobian spectrum ($`\max_z \lVert J_G(z) \rVert_2`$, 95th-percentile condition number $`\kappa(J_G)`$) and per-mode local covariance distortion on rotated anisotropic multi-mode mixtures ($`\kappa \gg 1`$) and rank-deficient sketching regimes ($`n_{\text{dirs}} < d_z`$, verifying $`\lambda_{\min}(\Sigma_{\text{push}})/\lambda_{\min}(\Sigma_Y)`$ avoids $`n_{\text{dirs}}/d_z`$ collapse).
- Smooth discrete–continuous phase continuity across noisy atomic sweeps ($`\sigma_{\text{intra}} / \Delta_{\text{inter}} \in [0, 0.05]`$) with zero recall cliff, paired with sharp on-manifold interpolation on curved connected surfaces (ruling out double-exposure chord ghosts).
- Exact mass conservation error $`\lvert \sum_k w_k - 1 \rvert`$ verified across both real-support and generated-occupancy trackers during splits, merges, and revivals.
- Explicit prior-side computational accounting: per-step wall time, memory footprint, and host–device synchronization count of prior maintenance relative to backbone cost.

#### Falsification Criteria

- **Requirement unnecessary:** A target family supported on a single connected, well-conditioned smooth manifold (where unimodal priors incur no Borell–TIS cliff and discrete priors degrade interpolation), OR a non-pushforward generative paradigm (e.g., discrete autoregressive models or unconstrained continuous-time score/flow ODEs without global Lipschitz pushforward constraints).
- **Mechanism insufficient:** An adaptive anisotropic prior with unbiased two-sketch covariance matching, smooth discrete–continuous chart response, exact mass conservation, and $`\lVert J_G \rVert = O(1)`$ that still fails convergence because critic forces blow up or lose scale equivariance ([`potential-force`](#32-potential-force-potential-force-and-dissipation-geometry)), observations or metrics are non-identifiable ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)), or minimax dynamics oscillate ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)).
- **Formulation too broad:** Claiming disconnected priors are universally required across all generative problems, or claiming Gaussian mixtures suffer topological impossibility rather than a quantitative Lipschitz cliff.
- **Effect belongs to another law:** Mode collapse caused by deep-network spectral contraction ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)), beyond-horizon $`W_1`$ screening or partial-observation non-injectivity ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)), or non-normal Kreiss blowups ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) when the latent prior is already topologically compatible.

#### Open Questions

1. What are the tight non-asymptotic Gaussian Voronoi packing constants for $`M`$-mode lattices in $`d_z \ge 2`$ bridging the dimension-free Borell–TIS union bound and 1D exact packing?
2. Can a hybrid continuous-manifold plus discrete-component prior preserve massive ghost-mass reductions on disconnected supports *without* degrading continuous geodesic and barycentric interpolation?
3. How should adaptive anisotropic representational charts scale to high-dimensional natural-image manifolds ($`d \sim 10^5`$) where ambient Euclidean prototype atlases fail (interfacing with [`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability))?
4. What minimal low-variance estimator of target granularity maintains clean recall across skewed unequal-weight noisy discrete codebooks without merging rare adjacent atoms?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.1](theory-learnings.md#31-representational-chart-representational-and-chart-economy).

---

### 3.2 [`potential-force`] Potential Force and Dissipation Geometry

*Scope: Uniquely Adversarial · Registry mapping: `law2` (`law2_slope`, `law2_dissip`, `law2_deriv`, `law2_gen`)*  
*Fundamental question: Does the critic potential communicate scale-equivariant, informative, unbiased, finite-sample-generalizing forces with dimension-independent normal-bundle dissipation?*  
*Problem-side capabilities governed (6):* [`bound_critic_slope_and_logit_gauge`](../reports/forge/capabilities/bound_critic_slope_and_logit_gauge.md), [`maintain_scale_equivariant_critic_slope`](../reports/forge/capabilities/maintain_scale_equivariant_critic_slope.md), [`prevent_sparse_highd_critic_collapse`](../reports/forge/capabilities/prevent_sparse_highd_critic_collapse.md), [`sustain_manifold_normal_dissipation`](../reports/forge/capabilities/sustain_manifold_normal_dissipation.md), [`preserve_mixed_derivative_faithfulness`](../reports/forge/capabilities/preserve_mixed_derivative_faithfulness.md), [`resist_finite_sample_critic_memorization`](../reports/forge/capabilities/resist_finite_sample_critic_memorization.md).

#### Statement

Adversarial transport relies on a critic potential $`D_\psi: \mathbb{R}^d \to \mathbb{R}`$ whose spatial force field $`\nabla_x D_\psi(x)`$ remains simultaneously **informative** (non-collapsed direction and magnitude on active supports), **scale-equivariant**, **geometrically controlled** under an anchored logit gauge removing additive offset freedom ($`D_\psi \mapsto D_\psi + c`$), and **generalizing from finite empirical support $`\hat{P}_N`$ to continuous population support $`P_Y`$**. Four sub-conditions factor potential geometry cleanly from both coupled game dynamics ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) and hardware autodiff dispatch cost ([`energy-action`](#4-overarching-variational-action-functional-energy-optimal-learning)):

- **Scale-Equivariant Whitened Slope & Logit Gauge (`law2_slope`).** A bound on the raw slope gives different bounds on logit differences as the physical units change. For a positive data scale $`s_{\text{data}}`$, [Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) gives the dimensionless slope condition

$$
s_{\text{data}} \thinspace\lVert \nabla_x D_\psi(x) \rVert_2 \enspace\le\enspace \kappa.
$$

  If the bound holds along the chord from $`x`$ to $`y`$, then $`|D_\psi(y)-D_\psi(x)| \le \kappa \lVert y-x\rVert_2/s_{\text{data}}`$. Adding a constant to the critic preserves every such difference and slope. Its additive offset therefore needs an independent reference, such as the mean logit on a fixed panel. For two critics in units related by $`s>0`$, the identity $`D_s(sx)=D_1(x)+c_s`$ implies $`s\nabla D_s(sx)=\nabla D_1(x)`$ by the chain rule. Two critics can each satisfy the upper bound and still disagree at corresponding points. A claim of equivalence under a 2D-to-4D reshape likewise requires comparing the critic under that tensor map. [Paired scale measurements and controls](../reports/forge/paired-scale-critic/README.md)
- **Dimension-Independent Equilibrium Normal-Bundle Dissipation (`law2_dissip`):** Near equilibrium $`D_{\psi^*} \equiv 0`$ on an immersed smooth data support manifold $`\mathcal{M} = \mathrm{supp}(P_Y)`$, whenever no explicit non-dissipative game-contraction rule (extragradient, $`\lambda = 1`$ OGDA, negative momentum) independently supplies contraction, the potential regularizer must preserve non-vanishing equilibrium curvature $`\mu_D > 0`$ along **parameter-space perturbations that vanish identically on $`\mathcal{M}`$ while inducing nonzero normal forces along the pointwise normal bundle $`N_x\mathcal{M} := (T_x\mathcal{M})^\perp`$** — without diluting as $`O(1/d_{\text{amb}})`$ at high ambient resolution. Identifying normal directions with the global covariance nullspace $`\ker(\Sigma_Y)`$ holds only when $`\mathcal{M}`$ is an affine subspace with nondegenerate tangential covariance, and fails on curved manifolds such as the circle $`S^1_R`$ where $`\ker(\Sigma_Y) = \{0\}`$.
- **Unbiased Mixed Second-Order Derivative Faithfulness (`law2_deriv`):** Enforcing any smooth spatial slope regularizer $`\Phi(s_{\text{data}}^2 \lVert \nabla_x D_\psi(x) \rVert_2^2)`$ with respect to $`\psi`$ **mathematically requires mixed second-order derivatives** $`\frac{\partial^2 D_\psi}{\partial \psi\,\partial x}\nabla_x D_\psi`$. Whatever differentiation strategy is chosen for hardware efficiency under [`energy-action`](#4-overarching-variational-action-functional-energy-optimal-learning) — reverse-over-forward (`RoF`), reverse-over-reverse (`RoR`), precision-aware central secant fallback, or structurally Lipschitz layers — its parameter-gradient estimator must remain faithful to the exact mixed derivative in target precision, controlling piecewise-linear kink impulses, low-precision ULP rounding loss, probe variance, and opposite-signed Jensen bias ([Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)). A cosine score of one survives any positive rescaling of a nonzero derivative estimate. A fidelity test must also measure its magnitude against a reference. [Factor-of-100 control](forge-capabilities.md#audit-of-the-74-remaining-isolation-claims)
- **Finite-Sample Potential Generalization & Empirical-Peak Smoothness (`law2_gen`):** By [Principle C (`empirical-generalization`)](#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization), when an overcapacity critic ($`P_D \gg N`$) trains on a fixed finite dataset $`\mathcal{D}_N \sim P_Y`$ from a continuous high-dimensional distribution $`P_Y`$, endpoint-only gradient penalties (`law2_slope` / `law2_dissip` evaluated solely at $`\{x_r, x_f\}`$) are blind to smooth localized memorization peaks centered on $`\mathcal{D}_N`$ (`Theorem 2.4A`) and per-coordinate slope bounds leave $`\Theta(\kappa\sqrt{d}\,N^{-1/d_{\text{int}}})`$ ambient Lipschitz slack (`Theorem 2.4B`). Sustaining informative population transport requires controlling off-atom / local-concavity peak formation and effective critic complexity so $`r_v`$ stays bounded and held-out $`P_Y`$ generation quality improves rather than stalling — without throttling streaming ($`N = \infty`$) critics or blurring genuinely discrete atomic targets ($`P_Y = \hat{P}_N`$).

**Explicit decoupling from [`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics):** `potential-force` governs force-field regularity, normal-bundle curvature supply, mixed-derivative faithfulness, and finite-dataset empirical-peak smoothness of $`D_\psi`$ and $`\nabla_x D_\psi`$; coupled multi-player contraction and timescale balance belong to `symplectic-game`. Zero-centered quadratic or concave spatial gradient penalties serve *both* laws simultaneously — a property of multi-law mechanisms, not an identity between the two laws.

#### Motivation

In adversarial learning, the generator moves along the spatial force field $`\nabla_x D_\psi(G_\theta(z))`$, never along $`D_\psi(x)`$ directly. Unbounded whitened slopes inject violent generator impulses; unscaled slope caps blind the critic whenever target coordinates live at small scales; unchecked additive drift saturates non-linear losses. Meanwhile, naively regularizing $`s_{\text{data}}\lVert \nabla_x D_\psi \rVert_2`$ via double-backpropagation (`RoR`) can dominate compute and memory on high-resolution convolutional critics, yet naive micro-secants or uncalibrated stochastic probes suffer catastrophic ULP collapse in low precision, piecewise-linear kink spikes, separable-probe variance blowup, and opposite-signed Jensen bias. Separating *eliminating double-backward graph retention* from *eliminating second-order derivatives* clarifies both the mathematics and the hardware trade-off.

#### Mathematical Formulation

Let $`D_\psi: \mathbb{R}^d \to \mathbb{R}`$ be a differentiable (or almost-everywhere differentiable piecewise-linear) potential with force field $`g(x) := \nabla_x D_\psi(x)`$, characteristic data dispersion scale $`s_{\text{data}} > 0`$, and global Lipschitz constant $`\mathrm{Lip}(D_\psi) := \sup_{x \neq y} \lvert D_\psi(x) - D_\psi(y) \rvert / \lVert x - y \rVert_2`$.

1. **Whitened Slope Regularity, Dimension-Radius Margin Corridor & Sparse Non-Degeneracy ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)):**
   Under $`x \mapsto s_{\text{data}} \tilde{x}`$, enforcing $`s_{\text{data}} \lVert \nabla_x D_\psi(x) \rVert_2 \le \kappa`$ (paired with innovation-responsive $`s_{\text{data}}`$ tracking from [`temporal-filtering`](#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) maintains $`\lvert D_\psi(x_1) - D_\psi(x_2) \rvert \le \kappa\,\lVert x_1 - x_2 \rVert_2 / s_{\text{data}} = O(1)`$ across arbitrary coordinate rescalings. Adding an explicit gauge anchor such as $`\frac{\gamma}{2}(\mathbb{E}[D_\psi])^2`$ fixes the additive constant $`c`$ in $`D_\psi + c`$ without altering $`\nabla_x D_\psi`$.
   - *Upper corridor — High-dimensional logistic margin saturation:* When target vectors have full Euclidean RMS spread $`R_{\text{data}} = \sqrt{\mathbb{E}\lVert X - \mathbb{E}[X] \rVert_2^2} = \sqrt{d}\,\sigma_{\text{coord}} \gg 1`$ (as on high-dimensional sequences or 3D tensors $`[B, L, D]`$), an unnormalized Euclidean cap $`\lVert \nabla_x D_\psi \rVert_2 \le \kappa`$ remains inactive whenever raw slope lies below $`\kappa`$ while legally admitting typical logit margins $`m = \Theta(\kappa R_{\text{data}}) \gg 1`$. Under logistic or relativistic losses $`\ell(m) = \log(1 + e^{-m})`$, margin saturation drives $`\sigma(-m) = e^{-m} \to 0`$ and extinguishes generator gradients, especially on non-convolutional or normless attention critics whose capacity is invisible to 4D convolutional proxies. Bounding the dimensionless span $`R_{\text{data}}\lVert \nabla_x D_\psi \rVert_2`$ (coupled with non-saturating margin feedback uniformly across MLP, 1D-Conv, 2D-Conv, and Transformer operators) prevents saturation without over-damping low-margin warmup.
   - *Lower corridor — Sparse background-mean absorbing flat-critic saddle:* Conversely, on sparse high-dimensional or 3D one-hot supports whose per-coordinate variance satisfies $`\sigma_{\text{coord}}^2 = O(1/V) \ll 1`$, a generator matching only the constant background mean $`\mathbb{E}[Y]`$ shrinks per-coordinate discrepancy to $`O(1/V)`$ while remaining completely collapsed. Under an unconditional quadratic gradient-penalty floor $`\lambda_{\text{floor}}\lVert \nabla_x D_\psi \rVert_2^2`$, a weak critic can decay into an absorbing flat-critic saddle ($`m \approx 0, \lVert \nabla_x D_\psi \rVert_2 \approx 0`$) unless a scale-invariant, energy-bounded non-degeneracy revival force operates independently of auxiliary transport-bank initialization.

2. **Pointwise Normal Bundle $`N_x\mathcal{M}`$ & Parameter-Space Normal-Force Curvature:**
   Let $`\mathcal{M} = \mathrm{supp}(P_Y)`$ be an immersed smooth data manifold with pointwise tangent space $`T_x\mathcal{M}`$, normal space $`N_x\mathcal{M} := (T_x\mathcal{M})^\perp`$, and orthogonal projection $`\Pi_{N_x\mathcal{M}}`$. Near equilibrium $`D_{\psi^*} \equiv 0`$, define the **parameter-space normal-force perturbation subspace**:

$$
V_\perp \enspace:=\enspace \left\lbrace\delta\psi \in \mathbb{R}^P : \langle \nabla_\psi D_{\psi^*}(x),\thinspace \delta\psi \rangle = 0 \enspace\enspace\forall x \in \mathcal{M},\quad \Pi_{N_x\mathcal{M}}\thinspace\nabla_x\langle \nabla_\psi D_{\psi^*}(x),\thinspace \delta\psi \rangle \not\equiv 0\right\rbrace.
$$

   Because every $`\delta\psi \in V_\perp`$ leaves logits identically zero on $`\mathcal{M}`$, the adversarial loss supplies zero second-order curvature along $`V_\perp`$; equilibrium normal dissipation requires $`\mu_D := \lambda_{\min}\!\left(\nabla^2_{\psi\psi}\mathcal{R}\big|_{D=0,\, V_\perp}\right) > 0`$. Pure upper-bound caps inactive on $`s_{\text{data}}\lVert \nabla_x D \rVert_2 < \kappa`$ have $`\mu_D = 0`$ (satisfying slope boundedness while supplying zero rotational dissipation to `symplectic-game`).
   - *Curved-manifold counterexample refuting $`\ker(\Sigma_Y)`$:* On the uniform circle $`\mathcal{M} = S^1_R \subset \mathbb{R}^2`$, global covariance is $`\Sigma_Y = \frac{R^2}{2} I_2 \succ 0`$ with trivial nullspace $`\ker(\Sigma_Y) = \{0\}`$, yet every $`x \in S^1_R`$ has unit normal $`\hat{n}_x = x / R \in N_x S^1_R`$. The explicit potential $`D_a(x) = a(\lVert x \rVert_2^2 - R^2)`$ satisfies $`D_a(x) = 0`$ for all $`x \in S^1_R`$ and every $`a \in \mathbb{R}`$ (zero adversarial curvature in $`a`$) while exerting radial normal force $`\nabla_x D_a(x) \cdot \hat{n}_x = 2aR`$ everywhere on $`S^1_R`$. Restricting diagnostics or regularization to $`\ker(\Sigma_Y)`$ misses this force for every $`a`$; $`N_x\mathcal{M}`$ reduces to $`\ker(\Sigma_Y)`$ only when $`\mathcal{M}`$ is an affine subspace with nondegenerate tangential covariance.

3. **Exact Mixed Second-Order Derivatives & Stochastic Estimator Obstructions ([Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)):**
   For any smooth outer penalty $`\Phi: \mathbb{R}_{\ge 0} \to \mathbb{R}`$ with $`\mathcal{R}(\psi) = \mathbb{E}_x[\Phi(s_{\text{data}}^2 \lVert \nabla_x D_\psi(x) \rVert_2^2)]`$ and mixed Hessian $`H_{\psi x}(x) := \frac{\partial^2 D_\psi(x)}{\partial \psi\,\partial x} \in \mathbb{R}^{P \times d}`$:

$$
\nabla_\psi \mathcal{R}(\psi) \enspace=\enspace 2 s_{\text{data}}^2\thinspace\mathbb{E}_x\left[\Phi'\left(s_{\text{data}}^2 \lVert \nabla_x D_\psi(x) \rVert_2^2\right) H_{\psi x}(x)\thinspace\nabla_x D_\psi(x)\right].
$$

   - *Reverse-over-forward (`RoF`) vs. reverse-over-reverse (`RoR`):* Evaluating primal and directional tangent $`(D_\psi(x), \tau(\psi, x; u))`$ with $`\tau = \langle \nabla_x D_\psi(x), u \rangle`$ via forward-mode dual numbers and backpropagating $`\Phi(s_{\text{data}}^2 \hat{s})`$ with $`\hat{s} = \frac{d}{K}\sum_{k=1}^K \tau(\psi, x; u_k)^2`$ computes exact mixed second-order contractions $`H_{\psi x} u_k`$ at the exact primal activation mask (even on piecewise-linear networks where $`H_{xx} = 0`$ a.e. yet $`H_{\psi x}\nabla_x D \neq 0`$). Exact-basis `RoF` equals `RoR` identically; `RoF` avoids double-backward graph retention rather than lowering derivative order.
   - *Finite-difference kinks & ULP collapse:* Straddling piecewise-linear activation hyperplanes injects unbounded $`O(1/\delta)`$ parameter-gradient impulses; whenever per-coordinate perturbation $`\delta/\sqrt{d} < \frac{1}{2}\mathrm{ULP}(x)`$, finite-difference perturbations round identically to zero in floating point.
   - *Opposite-signed Jensen bias:* Composing an unbiased $`K`$-probe estimator $`\hat{s}`$ with strictly concave $`\Phi`$ (e.g., Born–Infeld $`\frac{\sqrt{1+\beta s} - 1}{\beta}`$) yields strict negative expected-gradient bias (asymptotic single-probe factors $`\sqrt{2/\pi} \approx 0.798`$ for dense probes and $`2/\pi \approx 0.637`$ for rank-1 separable probes); composing $`\hat{s}`$ with a convex upper-cap penalty yields strict positive false triggering even when the true slope lies strictly below $`\kappa`$.
   - *Probe-distribution & macro-chord pathology:* Two-way separable Rademacher probes inflate variance as $`(2 + 6 / r_{\text{eff},2}(G))\lVert G \rVert_F^4`$ on low-effective-rank spatial gradients; low-rank chained Householder orthogonalizations fix a $`(d - 2)`$-dimensional subspace; macro-chords cancel identically on symmetric flanks, average out oscillatory functions, and attenuate as $`\Theta(d^{-1/2})`$ in high dimension.

4. **Finite-Sample Critic Memorization Obstructions (`law2_gen`, [Principle C](#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)):**
   Let $`\mathcal{D}_N = \{x_1, \dots, x_N\} \stackrel{\text{i.i.d.}}{\sim} P_Y`$ have minimum pairwise spacing $`\Delta_{\text{NN}} := \min_{i \neq j} \lVert x_i - x_j \rVert_2 > 0`$. Two geometric blind spots allow overcapacity critics ($`P_D \gg N`$) to memorize $`\mathcal{D}_N`$ even while passing endpoint-only or per-coordinate slope gates:
   - **Theorem 2.4A (Endpoint-Only Gradient Penalty Peak Blindness):** Consider the smooth radial memorization potential centered on training atoms $`\mathcal{D}_N`$:

$$
D_{\text{mem}}(x) \enspace=\enspace -b + A \sum_{i=1}^N \exp\left(-\frac{\lVert x - x_i \rVert_2^2}{2\sigma_b^2}\right), \qquad A > 0,\enspace 0 < \sigma_b \ll \Delta_{\text{NN}}.
$$

     At every training endpoint $`x_k \in \mathcal{D}_N`$, the exact spatial gradient vanishes super-exponentially, $`\lVert \nabla_x D_{\text{mem}}(x_k) \rVert_2 = O\!\left(N A \frac{\Delta_{\text{NN}}}{\sigma_b^2} e^{-\Delta_{\text{NN}}^2 / (2\sigma_b^2)}\right) \to 0`$ (identically $`0`$ for a single bump or any compactly supported $`C^2`$ bump of radius $`< \Delta_{\text{NN}}`$), and likewise vanishes at generated endpoints $`x_f \notin \bigcup_i B_{O(\sigma_b)}(x_i)`$. Simultaneously, the empirical-to-population gap equals $`\Delta_{\text{gen}} = A`$, the peak Hessian is strictly negative-definite $`H_{xx}(x_k) \approx -\frac{A}{\sigma_b^2} I_d \prec 0`$ with positive symmetric local bump drop along any unit perturbation $`u \in S^{d-1}`$:

$$
\delta_{\text{bump}}(x_k; \sigma, u) \enspace:=\enspace D_{\text{mem}}(x_k) - \frac{1}{2}\Big[D_{\text{mem}}(x_k + \sigma u) + D_{\text{mem}}(x_k - \sigma u)\Big] \enspace=\enspace A\left(1 - e^{-\sigma^2 / (2\sigma_b^2)}\right) \enspace\approx\enspace \frac{A\sigma^2}{2\sigma_b^2} > 0,
$$

     and the maximum spatial slope occurs **off-atom** at radius $`r = \sigma_b`$ with exact magnitude $`\max_x \lVert \nabla_x D_{\text{mem}}(x) \rVert_2 = \frac{A}{\sqrt{e}\,\sigma_b}`$. Hence any slope regularizer evaluated exclusively at endpoints $`\{x_r, x_f\}`$ is mathematically blind to localized smooth memorization peaks centered on $`\mathcal{D}_N`$.
   - **Theorem 2.4B (High-Dimensional Raw vs. Whitened Lipschitz Slack):** Suppose $`P_Y`$ is supported on a $`d_{\text{int}}`$-dimensional continuous manifold $`\mathcal{M} \subset \mathbb{R}^d`$ with per-coordinate RMS scale $`\sigma_{\text{coord}} := \sqrt{\frac{1}{d}\mathbb{E}\lVert X - \mathbb{E}[X] \rVert_2^2}`$ and full Euclidean RMS spread $`R_{\text{data}} := \sqrt{\mathbb{E}\lVert X - \mathbb{E}[X] \rVert_2^2} = \sqrt{d}\,\sigma_{\text{coord}}`$, so typical nearest-neighbor spacing in $`\mathcal{D}_N`$ scales as $`\Delta_{\text{NN}}(N) = \Theta(R_{\text{data}}\,N^{-1/d_{\text{int}}}) = \Theta(\sqrt{d}\,\sigma_{\text{coord}}\,N^{-1/d_{\text{int}}})`$. The globally $`L`$-Lipschitz nearest-atom potential $`D_L(x) := A - L\min_{i \in [N]} \lVert x - x_i \rVert_2`$ (clipped to $`[-A, A]`$) satisfies $`\lVert \nabla_x D_L(x) \rVert_2 \le L`$ almost everywhere on $`\mathbb{R}^d`$, yet achieves typical train-to-held-out memorization margin:

$$
\Delta D_{\max}^{\text{coord}} \enspace=\enspace \frac{\kappa}{\sigma_{\text{coord}}}\thinspace \Delta_{\text{NN}}(N) \enspace=\enspace \Theta\left(\kappa\sqrt{d}\thinspace N^{-1/d_{\text{int}}}\right) \qquad \text{vs.} \qquad \Delta D_{\max}^{\text{full}} \enspace=\enspace \frac{\kappa}{R_{\text{data}}}\thinspace \Delta_{\text{NN}}(N) \enspace=\enspace \Theta\left(\kappa\thinspace N^{-1/d_{\text{int}}}\right).
$$

     Thus per-coordinate slope bounds $`\sigma_{\text{coord}}\lVert \nabla_x D \rVert_2 \le \kappa`$ (which match full-vector scaling in $`d = 1`$ but diverge by $`\sqrt{d}`$ in high-dimensional spatial tensors) leave an $`O(\sqrt{d})`$ ambient memorization slack even under a *global* Lipschitz constraint. Enforcing full-vector whitened slope regularity $`R_{\text{data}}\lVert \nabla_x D \rVert_2 \le \kappa`$ eliminates the ambient $`\sqrt{d}`$ factor while exposing the irreducible intrinsic-dimension slack $`N^{-1/d_{\text{int}}}`$, which requires explicit critic complexity / off-atom smoothness regularization whenever $`P_D \gg N`$ and $`d_{\text{int}}`$ is non-trivial.

#### Prior Literature

- *Lipschitz critics & global certification:* Arjovsky et al. (2017) WGAN; Gulrajani et al. (2017) WGAN-GP; Miyato et al. (2018) Spectral Normalization; Anil et al. (2019) GroupSort 1-Lipschitz architectures; Fazlyab et al. (2019) LipSDP (showing local sampled gradients cannot certify global Lipschitz constants).
- *Equilibrium normal-bundle curvature:* Mescheder, Geiger & Nowozin (ICML 2018) proved that logistic GAN losses supply intrinsic equilibrium curvature only along parameter perturbations that vary logits on $`\mathcal{M}`$, leaving normal-force perturbations in $`V_\perp`$ undamped unless regularized (e.g., R1/R2).
- *Mixed-derivative automatic differentiation & stochastic trace estimation:* Pearlmutter (1994) and Griewank & Walther (2008, *Evaluating Derivatives*) established exact `RoF` mixed second-order derivatives and the Cheap Gradient Principle (`RoR` cost is $`O(1)`$ in input dimension $`d`$, whereas full-basis `RoF` scales as $`O(d)`$); Hutchinson (1989) characterized quadratic-form trace variance.
- *Finite-sample GAN generalization & discriminator overfitting:* Arora, Ge, Liang, Ma & Zhang (ICML 2017, *Generalization and Equilibrium in Generative Adversarial Nets*, Neural Net Distance Rademacher bounds); Zhang et al. (2018) discrimination-generalization trade-offs; Karras et al. (NeurIPS 2020, ADA — scale-invariant overfitting heuristic $`r_v`$) and Zhao et al. (NeurIPS 2020, DiffAugment); Tseng et al. (CVPR 2021, LeCam regularization for limited-data GANs).

#### Operational Criteria

- **Multi-quantile whitened slope & normal-bundle diagnostics:** Sampled `max`, `p99`, and `median` of $`s_{\text{data}}\lVert \nabla_x D_\psi(x) \rVert_2`$ across real samples, generated samples, chords, and local perturbations — supplemented on known curved codimension-$`k`$ supports (such as $`S^1_R`$) by pointwise normal-bundle force telemetry $`\lvert \nabla_x D_\psi(x) \cdot \hat{n}_x \rvert`$ for $`\hat{n}_x \in N_x\mathcal{M}`$.
- **Scale-equivariance check:** Critic logit separation $`\Delta D = O(1)`$ and trajectories remain invariant across coordinate rescalings $`s_{\text{data}} \in [10^{-6}, 10^{+6}]`$.
- **Informativeness lower bound:** Non-vanishing whitened gradient norm on mismatched supports so dead critics are never mistaken for well-regularized critics.
- **Gauge drift:** $`\lvert \mathbb{E}[D_\psi(x_{\text{real}})] + \mathbb{E}[D_\psi(x_{\text{fake}})] \rvert / 2`$ anchored near zero.
- **Mixed-derivative faithfulness:** Parameter-gradient cosine alignment against exact `RoR` in target precision, plus bounded Jensen bias and probe variance budget.
- **Finite-sample critic generalization & 3-curve isolation (`law2_gen`):** Bounded affine-invariant overfitting ratio $`r_v`$, held-out $`\mathcal{D}_{\text{test}}`$ generation quality and **nearest-neighbor train-vs-held-out novelty ratio** (guarding against generator training-atom copying that masks coarse feature-distribution error and drives $`r_v > 1`$), local concavity / symmetric bump-drop $`\delta_{\text{bump}}(x_r; \sigma, u)`$ and off-atom flank slope diagnostics, verified across the 3-curve contrast (`Large D / N = ∞` PASS, `Small D / finite N` PASS, `Large D / finite N` PASS) paired with non-blurring discrete-atomic controls.

#### Falsification Criteria

- **Requirement unnecessary:** Non-adversarial generative models (exact likelihood, Sinkhorn OT, flow matching) that use no learned adversarial critic; structurally 1-Lipschitz architectures maintaining bounded, informative gradients without an explicit input-gradient penalty (provided [`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics) contraction is supplied independently); or for `law2_gen` specifically, streaming infinite-data regimes ($`N = \infty`$), strongly under-capacity critics ($`P_D \ll N`$), and genuinely discrete atomic supports with $`M \ll N`$ where $`P_Y = \hat{P}_N`$.
- **Mechanism insufficient:** A provably globally Lipschitz zero-mean critic still failing multi-scale width recovery or beyond-horizon orphan transport ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)), a provably 1-Lipschitz critic with $`\mu_D = 0`$ orbiting indefinitely under zero-momentum updates ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)), or an endpoint-only / per-coordinate slope penalty failing finite-$`N`$ generalization when $`P_D \gg N`$.
- **Formulation too broad:** Claiming forward-mode dual numbers eliminate second-order derivatives, claiming `RoF` universally dominates `RoR` across all architectures and probe counts, claiming finite-sampled median chords certify a global Lipschitz constant, or claiming indiscriminate input/target smoothing solves `law2_gen` when it degrades discrete atomic targets or streaming $`N = \infty`$ convergence.
- **Effect belongs to another law:** Attributing coupled rotational stabilization or infinite-$`N`$ capacity imbalance ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) purely to an upper slope cap or `law2_gen`, or attributing deep-critic vanishing gradients ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) to `potential-force`.

#### Open Questions

1. Can a low-probe ($`K = 1`$ or $`K = 2`$) debiased mixed-derivative estimator retain `RoF`'s high-resolution convolutional efficiency while eliminating convex-cap false triggering below threshold $`\kappa`$?
2. How does lazy amortization of critic gradient regularization affect equilibrium normal-bundle dissipation and long-horizon image quality?
3. When ambient dimension is very large ($`d \sim 10^5`$), what minimal dimension-independent normal-bundle dissipation strength $`\mu_D`$ prevents slow normal-direction limit cycles without over-damping tangent learning?
4. How does the `RoF` vs. `RoR` compute/memory crossover shift under kernel fusion, low-precision tensor cores, and native forward-mode JVP kernels for attention operators?
5. What minimal clock-free, augmentation-free, zero-SN critic-generalization mechanism closes endpoint-only peak blindness (`Theorem 2.4A`) and high-D Lipschitz slack (`Theorem 2.4B`) across $`P_D \gg N`$ regimes while maintaining zero regression on genuinely discrete atomic targets ($`P_Y = \hat{P}_N`$) and infinite-stream ($`N = \infty`$) overpowered critics?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.2](theory-learnings.md#32-potential-force-potential-force-and-dissipation-geometry).

---

### 3.3 [`identifiability`] Observation, Metric, and Fiber Identifiability

*Scope: Generative Statistical & Transport Models · Registry mapping: `law3` (`law3_obs`, `law3_metric`, `law3_cond_fiber`, `law3_bigan_inv`)*  
*Fundamental question: Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*  
*Problem-side capabilities governed (7):* [`recover_cost_conditioned_optima`](../reports/forge/capabilities/recover_cost_conditioned_optima.md), [`recover_partially_observed_distribution`](../reports/forge/capabilities/recover_partially_observed_distribution.md), [`resolve_multiscale_and_intrinsic_subspace_metric`](../reports/forge/capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md), [`transport_across_beyond_horizon_valleys`](../reports/forge/capabilities/transport_across_beyond_horizon_valleys.md), [`deconfound_conditional_fiber_and_tails`](../reports/forge/capabilities/deconfound_conditional_fiber_and_tails.md), [`preserve_high_cardinality_discrete_conditional_diversity`](../reports/forge/capabilities/preserve_high_cardinality_discrete_conditional_diversity.md), [`invert_bidirectional_encoder_fibers`](../reports/forge/capabilities/invert_bidirectional_encoder_fibers.md).

#### Statement

Even when representational topology is removed completely ($`G = \mathrm{Id}`$) and critic regularity holds globally ($`s_{\text{data}} \sup_{x \in \mathbb{R}^d} \lVert \nabla_x D(x) \rVert_2 \le 1`$, zero-mean gauge), **recovery of $`P_Y`$ depends strictly on the information channel $`\mathcal{O}`$ available to the update — the observation operator, statistical transport metric, and conditional/bidirectional fiber operator**. Every impossibility claim under `identifiability` is therefore explicitly indexed by the update's information channel: given only a static or locally observed 1-Lipschitz ($`W_1`$) critic $`D^\star`$ and its gradient $`\nabla_x D^\star`$ on the generator's support, distinct target widths can induce the exact same force field everywhere on active samples so no learning-rate schedule can recover the missing width; conversely, expanding the update's information channel — for example, re-solving the global empirical transport problem afresh per batch with adaptive per-particle step history, or supplying an unconstrained $`W_2`$ Brenier scalar potential — breaks the ambiguity cleanly.

Four non-overlapping sub-conditions govern the information floor $`\mathbf{I}_{\text{ident}}`$:
- **Partial & Corrupted Observation Injectivity (`law3_obs`):** Whenever observations pass through a partial or corrupted operator $`\mathcal{A}`$ (random coordinate masking, block dropout, additive noise, scale-erasing normalizers, or non-invertible projections), recovering $`P_Y`$ requires both (i) **population-level injectivity** of $`\mathcal{A}_\#`$ on the model class $`\mathcal{P}`$ (exposing mask/observation metadata explicitly without scale-erasing normalizers), and (ii) **finite-batch observation-consistent coupling** (such as co-observed intersection distances) eliminating independent-mask expected-$`L_2^2`$ shrinkage collapse $`X^\star = p\,\mathbb{E}[Y]`$ ([Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)).
- **Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability (`law3_metric`):** A static or locally observed 1-Lipschitz ($`W_1`$) Kantorovich potential encodes unit transport ray direction only, leaving local component scale, mass split, step length, and orthogonal beyond-horizon orphan subspaces mathematically non-identifiable; pairing it with a fixed ambient Euclidean horizon couples multi-scale variance collapse with orphan stranding and degrades toward $`O(n^{-1/d_{\text{amb}}})`$ concentration whenever $`d_{\text{amb}} \gg d_{\text{int}}`$. Resolving `law3_metric` requires scale-invariant local support geometry and non-local deficit coupling in an **observation-consistent, whitening-invariant intrinsic or feature-space metric** ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) with zero arbitrary ambient-dimension cutoffs and continuous screening-to-macro handoff.
- **Conditional Fiber & Outer-Tail Deconfounding (`law3_cond_fiber`):** Independently of `law3_metric` — persisting even under an exact non-adversarial $`W_2`$ Brenier oracle per batch — stratified conditional generation suffers (i) base-manifold mean-drift confounding into apparent fiber variance under unresidualized local context smoothing ($`\Sigma_0 + A V_w A^\top`$), and (ii) outer-quantile tail leverage starvation whenever per-stratum batch count $`n_t \approx B/T`$ satisfies $`\alpha B / T \lesssim 1`$ ([Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)). Resolving `law3_cond_fiber` requires paired-context equal-weight midpoint residualization, cross-batch statistical aggregation, and same-class horizon conditioning for discrete labels.
- **Bidirectional Continuous Fiber Inversion (`law3_bigan_inv`):** Bidirectional inference ($`(x, E(x)) \leftrightarrow (G(z), z)`$) requires continuous intra-mode fiber preservation rather than snapping $`E(x)`$ onto discrete prototype centroids, ensuring faithful round-trip inversion $`G(E(x)) \approx x`$ across continuous intra-mode coordinates.

**Explicit decoupling from dynamical laws ([§3.4](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)–[§3.6](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)):** `identifiability` asks whether the learning signal *contains sufficient statistical information* to uniquely specify the target measure and transport; the dynamical laws ask whether discrete parameter updates *can realize and stabilize* that transport.

#### Motivation

When a generative model collapses unequal-width mixtures, strands orphan modes across empty valleys, shrinks partially observed coordinates toward zero, or inflates conditional tail variance along reverse-diffusion chains, the root cause is often misattributed to optimizer hyperparameters or critic capacity. Yet if the observation and transport channel maps two distinct target distributions to identical gradients on the generator's support, no memoryless step-size adjustment can distinguish them. Equally, sweeping claims that "scalar potentials lack geometry" conflate channel-specific $`W_1`$ ray degeneracy with unconstrained $`W_2`$ potentials and conditional regression bias. Indexing each obstruction to its exact information channel reveals the minimal additional information required to restore identifiability.

#### Mathematical Formulation

Let $`\mathcal{O}(P_G, P_Y)`$ denote the observation and transport information channel available to the update at step $`t`$.

1. **Dual Scalar Potentials & Screened Horizons (`law3_metric`):**
   - *Unconstrained $`W_2`$ Brenier channel:* The optimal convex potential $`\psi(x) = \frac{1}{2}\lVert x \rVert_2^2 - \varphi(x)`$ yields $`T^\star(x) = x - \nabla\varphi(x)`$, so $`\lVert \nabla\varphi(x) \rVert_2 = \lVert x - T^\star(x) \rVert_2`$ directly encodes exact transport distance and local covariance precisely because $`\mathrm{Lip}(\varphi)`$ is unconstrained ($`\sup \lVert \nabla\varphi \rVert_2 > 1`$).
   - *Static/local 1-Lipschitz ($`W_1`$) channel $`\mathcal{O}_{\text{1-Lip}}`$:* Any optimal Kantorovich potential satisfies $`\mathrm{Lip}(D^\star) \le 1`$ and $`\lVert \nabla D^\star(x) \rVert_2 = 1`$ along active transport rays, erasing ray length, local component width, mass split, and orthogonal beyond-horizon directions $`v \perp e_1`$.
   - *Fixed-horizon screened transport $`\mathcal{O}_{\text{loc}}(\ell, \rho)`$:* Unbalanced entropic or bounded-cost screened optimal transport with global Euclidean scale $`\ell`$ and cutoff $`c_{\text{screen}}`$ suppresses pairs beyond screening radius $`r_{\text{screen}} = \ell\sqrt{(c_{\text{screen}} + 1)^2 - 1}`$. When component widths span $`\sigma_{\min} \ll \sigma_{\max}`$ and inter-mode separation satisfies $`\Delta \gg r_{\text{screen}}`$, a single global $`\ell`$ couples intra-mode scale recovery antagonistically against non-local orphan rescue across the shared screening boundary.
   - *Intrinsic vs. ambient sample complexity:* For measures supported near a $`d_{\text{int}}`$-dimensional manifold embedded in $`\mathbb{R}^{d_{\text{amb}}}`$ ($`d_{\text{amb}} \gg d_{\text{int}}`$), raw ambient empirical $`W_p`$ degrades toward $`O(n^{-1/d_{\text{amb}}})`$ under nuisance variance; evaluating discrepancies through an observation-consistent, whitening-invariant intrinsic or feature representation $`\phi: \mathcal{Y}_{\text{obs}} \to \mathbb{R}^k`$ ($`k = O(d_{\text{int}})`$) recovers $`O(n^{-1/d_{\text{int}}})`$ rates provided $`\phi_\#`$ remains injective on $`\mathcal{P}`$.

2. **Partial/Corrupted Observations & Finite-Batch Independent-Mask Shrinkage (`law3_obs`, [Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)):**
   - *Population injectivity:* For observation channel $`\mathcal{A}: \mathcal{Y} \times \Omega \to \mathcal{Y}_{\text{obs}}`$, if $`\exists P_X \neq P_Y`$ in $`\mathcal{P}`$ with $`\mathcal{A}_\# P_X = \mathcal{A}_\# P_Y`$, then $`W_2(\mathcal{A}_\# P_X, \mathcal{A}_\# P_Y) = 0`$ fails to identify $`P_Y`$.
   - *Cost–solution pairing:* Let $`C`$ be uniform on the unit circle and $`V^*(C)`$ the optimal vertex of a convex polygon for the minimization of $`C^T v`$. The six-vertex task has unique optima almost surely. Observing cost and vertex marginals separately gives exactly the same data law for the optimal coupling and for independently drawn costs and feasible vertices with those marginals. Under independence the probability of an optimal pairing is $`\sum_i p_i^2`$, where $`p_i`$ is vertex $`i`$'s normal-cone mass. For this polygon that probability is 0.17294. Mean objective regret is zero under the optimal coupling and 1.12947 under independence. To see the latter, mean cost is zero, so the independent expected objective is zero. Integrating the support function of the polygon over each vertex's arc of outward normals and summing telescopes to its perimeter. By circle symmetry the expected optimum is minus perimeter divided by $`2\pi`$. Thus a paired objective or an equivalent coupling-sensitive observable is necessary to identify recovery from these samples. This binding describes the information discarded by marginal scoring. Predicting a trained generator's error locations needs additional evidence. [LP predictions and controls](lp-cost-pairing.md)
   - *Population vs. realizable finite-batch independent-mask identity:* Let $`M_1, M_2 \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)^{\otimes D}`$ be random masks independent of $`(X, Y)`$. At the **population** level, $`W_2^2(M_1 \odot X, M_2 \odot Y) = 0`$ is uniquely minimized at $`X \stackrel{d}{=} Y`$ (not at $`p\,\mathbb{E}[Y]`$). Yet in any realizable finite batch with $`B \ll \binom{D}{pD}`$, paired samples face independent masks $`M_1 \perp M_2`$ overlapping on only a fraction $`p^2`$ of coordinates:

$$
\mathbb{E}_{M_1 \perp M_2}\left[\lVert M_1 \odot X - M_2 \odot Y \rVert_2^2 \mid X, Y\right] \enspace=\enspace p\thinspace\lVert X - p Y \rVert_2^2 \enspace+\enspace p(1 - p^2)\lVert Y \rVert_2^2,
$$

   whose unique minimizer over $`X`$ is **$`X^\star = p\,\mathbb{E}[Y]`$** (shrinking mode centers by $`p`$ and covariance by $`p^2`$). Conversely, co-observed intersection distances normalized by overlap count $`c_{ij} = \sum_a M_{1,a} M_{2,a}`$ cancel unobserved coordinates identically and remain unbiased under $`M_1 \perp M_2`$.

3. **Conditional Fiber Drift–Variance Confounding & Generalized Midpoint Identity (`law3_cond_fiber`, [Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)):**
   - For conditional law $`Y \mid c \sim \mathcal{N}(Ac, \Sigma_0)`$ with base drift $`A \neq 0`$, smoothing with any local context kernel $`w_j(c_0)`$ having zero first moment and context covariance $`V_w \succ 0`$ produces apparent covariance $`\mathrm{Cov}_{\text{smooth}}(Y \mid c_0) = \Sigma_0 + A V_w A^\top`$, confounding drift $`A`$ with inflated fiber variance.
   - Under $`T`$ strata and batch size $`B`$ ($`n_t \approx B/T`$), outer-$`\alpha`$ radial tails receive $`\mathbb{E}[n_{t,\alpha}] \approx \alpha B / T`$ samples per batch, incurring $`\Omega(p/n_t)`$ leverage variance when $`\alpha B / T \lesssim 1`$.
   - For paired conditional draws $`(X, Y)`$ at identical context $`c`$ with conditional means $`m_X(c), m_Y(c)`$ ($`\Delta := m_X - m_Y`$) and covariances $`\Sigma_X(c), \Sigma_Y(c)`$, any deterministic centering estimate $`m(c)`$ with midpoint error $`\delta_m := \frac{1}{2}(m_X + m_Y) - m`$ satisfies the exact identity:

$$
\mathbb{E}\left[(X - m)(X - m)^\top - (Y - m)(Y - m)^\top \mid c\right] \enspace=\enspace (\Sigma_X - \Sigma_Y) + \delta_m \Delta^\top + \Delta \delta_m^\top,
$$

   whose cross-term vanishes identically for all $`\Delta`$ **if and only if** $`m = \frac{1}{2}(m_X + m_Y)`$ (equal-weight midpoint). For an in-sample linear smoother $`\hat{m}_{\text{pool}} = \frac{1}{2} H (X + Y)`$, the exact expectation at sample $`j`$ is $`(1 - h_{jj})(\Sigma_{X,j} - \Sigma_{Y,j}) + \delta_{m,j}\Delta_j^\top + \Delta_j \delta_{m,j}^\top`$, yielding zero equilibrium bias at $`\Sigma_X = \Sigma_Y`$.
   - *Singleton-stratum paired transport degeneracy (high-cardinality discrete contexts):* When conditioning contexts are drawn from a high-cardinality discrete space $`\mathcal{C}`$ with $`\lvert \mathcal{C} \rvert \gg B`$ (for example multi-token prefixes $`c \in \{0, \dots, V-1\}^W`$), within-batch exact-match strata satisfy $`n_c = 1`$ almost surely. Any exact-match within-stratum coupling has zero off-diagonal fake–fake pairs ($`P_{xx} \equiv 0`$) and degenerates to a pointwise 1-to-1 sample regression objective $`\frac{1}{B}\sum_{i=1}^B \rho(G_\theta(z_i, c_i) - y_i)`$, whose Bayes minimizer is the deterministic conditional Fréchet center $`g^\star(z, c) \equiv m(c)`$ independent of $`z`$ — destroying conditional multimodality and latent diversity unless singleton strata defer to conditional adversarial coupling or cross-context distribution matching.
   - *Small-stratum diagonal-leakage contraction (`2 <= n_c <= 20`, all dimensions):* In the intermediate regime between abundant low-cardinality strata ($`n_c \gg 1`$) and singleton contexts ($`n_c = 1`$), non-hollow Sinkhorn self-coupling on a finite stratum of size $`n_c \ge 2`$ assigns self-mass fraction $`\approx [1 + (n_c - 1)e^{-\bar{c}/\varepsilon}]^{-1}`$ to the zero-cost diagonal $`c(x_i, x_i) = 0`$ (50%–90% at $`n_c \in [2, 20]`$ and $`d \gtrsim 8`$). Post-hoc diagonal deletion then violates repulsion–attraction conservation ($`\sum P_{xx}^{\text{off}} \ll \sum P_{xy}`$), contracting conditional fibers toward $`\mathbb{E}[Y \mid c]`$ unless hollow self-coupling is applied uniformly across dimensions without arbitrary ambient-dimension cutoffs ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance), [Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)).

4. **Continuous Bidirectional Fiber Inversion (`law3_bigan_inv`):**
   Matching joint laws $`(X, E(X)) \stackrel{d}{=} (G(Z), Z)`$ requires $`E`$ to invert continuous intra-mode coordinates on each mode's fiber rather than quantizing $`E(x)`$ onto discrete component centroids, preserving local diffeomorphic round-trip consistency $`G(E(x)) \approx x`$.

#### Prior Literature

- *Optimal transport duality & ray degeneracy:* Brenier (1991), McCann (1995), Villani (2009) ($`W_2`$ scalar potential sufficiency); Kantorovich–Rubinstein duality, Evans & Gangbo (1999), Ambrosio (2003), Santambrogio (2015) ($`W_1`$ transport-ray non-uniqueness); Stanczuk et al. (2021) (WGAN vs. exact $`W_1`$).
- *Unbalanced & self-tuning transport:* Chizat et al. (2018) unbalanced OT screening; Feydy et al. (2019) Sinkhorn divergences; Zelnik-Manor & Perona (2004) local $`k`$-NN scale; Weed & Bach (2019) $`O(n^{-1/d})`$ empirical Wasserstein sample complexity.
- *Conditional regression & diffusion GANs:* Fan & Gijbels (1996) local linear deconfounding; Hoaglin & Welsch (1978) hat-matrix leverage; Song et al. (2009) conditional kernel embeddings; Xiao et al. (2022) DDGAN.
- *Partially observed & bidirectional generative modeling:* Li et al. (2019) MisGAN; Donahue et al. (2017) & Dumoulin et al. (2017) BiGAN / ALI.

#### Operational Criteria

- Generator-free ($`G = \mathrm{Id}`$) isolation tests paired with **provably globally Lipschitz analytical critics** ($`\sup \lVert \nabla D \rVert_2 \le \kappa`$), measuring minimum per-mode covariance eigenvalue recovery on multi-scale unequal-width mixtures, mode recovery and mass balance on equidistant beyond-horizon orphan targets, and outer-$`\alpha`$ conditional tail covariance across sparse strata.
- **Partial-observation unbiasedness:** Recovery of unshrunk mode means and covariances under high random-masking rates ($`p \ll 1`$), verifying absence of $`X^\star = p\,\mathbb{E}[Y]`$ shrinkage.
- **Dimension-free & rotation-invariant continuity:** Zero performance cliff across spatial/ambient dimension sweeps when intrinsic manifold dimension is fixed, plus invariance under orthogonal embeddings $`Q \in O(d_{\text{amb}})`$.
- **Screening-to-macro boundary continuity:** Zero handoff dead zone across the screening radius separating local and non-local transport.
- **Bidirectional continuous inversion:** Bounded round-trip reconstruction error $`\lVert G(E(x)) - x \rVert`$ across continuous intra-mode variations, not just discrete mode identities.

#### Falsification Criteria

- **Requirement unnecessary:** Replacing the static/local 1-Lipschitz ($`W_1`$) channel with an unconstrained $`W_2`$ Brenier potential or explicit conditional score field (resolving `law3_metric` without local-horizon/macro modules); solving $`O(B^3)`$ global empirical batch $`W_1`$ LPs with per-particle adaptive memory; fully observed noiseless tasks (`law3_obs` vacuous); or unconditional / high-$`B/T`$ tasks with zero drift $`A = 0`$ (`law3_cond_fiber` vacuous).
- **Mechanism insufficient:** Supplying exact statistical identifiability while deep-network spectral contraction ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) or minimax oscillation ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) prevents parameter updates from realizing the transport.
- **Formulation too broad:** Claiming "scalar potentials are inherently insufficient" (refuted by $`W_2`$ Brenier potentials), or claiming local-scale recovery and macro orphan rescue are mutually independent rather than coupled across the screening boundary.
- **Effect belongs to another law:** Attributing Frobenius–spectral critic conditioning failures ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) or mixed-AD estimator gauge differences ([`potential-force`](#32-potential-force-potential-force-and-dissipation-geometry)) solely to `identifiability`.

#### Open Questions

1. How can multi-scale local covariance and beyond-horizon orphan modes be identified in high-dimensional spaces ($`d \gg 16`$, e.g., natural images) via learned feature manifolds without incurring ambient $`O(n^{-1/d})`$ concentration or discriminative feature collapse?
2. Does a shared neural generator $`G_\theta`$ under dynamically re-solved global batch $`W_1`$ LPs plus adaptive moment updates preserve generator-free scale recovery, or does parameter sharing re-introduce scale ambiguity?
3. What minimal boundary formulation closes the local-screening-to-macro-rescue dead zone without re-introducing antagonistic coupling on anisotropic mixtures?
4. What conditional fiber estimator remains numerically stable across runtime/hardware cohorts on multimodal conditional reverse-diffusion chains?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.3](theory-learnings.md#33-identifiability-observation-metric-and-fiber-identifiability).

---

### 3.4 [`pullback-geometry`] Pullback Geometry and Operator Conditioning

*Scope: General Deep Networks + Adversarial Force-Field Sensitivity · Registry mapping: `law4` (`law4_narrow_trust`, `law4_bn_conv`, and the spectral/operator component of `law4_cond`)*  
*Fundamental question: Do discrete parameter updates across widths, depths, and operator classes realize controlled, spectrally conditioned, Kreiss-bounded functional motion?*  
*Problem-side capabilities governed (3):* [`control_functional_trust_and_kreiss_transients`](../reports/forge/capabilities/control_functional_trust_and_kreiss_transients.md), [`preserve_operator_and_norm_realization_parity`](../reports/forge/capabilities/preserve_operator_and_norm_realization_parity.md), [`recover_deep_spectral_conditioning`](../reports/forge/capabilities/recover_deep_spectral_conditioning.md).

#### Statement

Neural training optimizes over functions and probability measures while taking discrete steps in parameter coordinates ($`\Delta\theta, \Delta\psi`$). Even with an informative target gradient, the pullback map from parameter steps to function-space motion can be severely distorted by homogeneous reparameterization ($`\alpha`$), output gain ($`\gamma`$), width and operator-class fan-in mismatches, deep layerwise spectral contraction, and non-normal finite-time transient amplification.

Three geometric conditions govern `pullback-geometry`:
- **Width- & Trust-Calibrated Functional Realization (`law4_narrow_trust`):** Parameter updates must be calibrated through the **functional change they actually realize** ($`\Delta f \approx J_\theta f\,\Delta\theta`$ plus nonlinear remainder characterized by gap ratio $`\Gamma = \delta_{\text{real}} / \delta_{\text{lin}}`$), respecting internal homogeneous layer symmetries ($`\alpha`$) and external output gains ($`\gamma`$, [Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)). In non-Lyapunov games where monotone loss backtracking is unavailable, verified residual-normalized function-space displacement control ($`\lVert \Delta y_i \rVert / \max(s_{\text{coord}},\, c \cdot r_i)`$) prevents destructive nonlinear jumps ($`\Gamma \gg 1`$) and non-normal Kreiss transients ($`\sup_k \lVert M^k \rVert_2 = \Theta(\rho)`$) without throttling rare-mode tail escape — while explicitly recognizing that **bounded displacement implies boundedness, NOT asymptotic convergence**.
- **Operator-Class & Normalization Realization Parity (`law4_bn_conv`):** Across matrix/convolutional operators (governed by effective receptive fan-in $`n_{\text{in,eff}}`$, including stride in transposed convolutions, and exact 2D-Linear vs. 4D $`1\times 1`$-Conv parity) versus elementwise 1D biases and normalization affine scales, realized hidden feature displacement $`\lVert \Delta h_\ell \rVert_{\text{RMS}}`$ depends on $`n_{\text{in,eff}}`$ for matrix operators (with full width-invariant scaling coupled to initialization geometry rather than acting independently of task-owned initialization) while remaining strictly independent of parameter count $`\mathrm{numel}`$ for 1D affine parameters.
- **Pathology-Witnessed Spectral Conditioning (spectral part of `law4_cond`):** Matrix updates must amplify rotated subdominant singular directions **along their true singular basis without off-basis distortion** ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)) whenever depth or architectural contraction collapses effective rank ($`r_{\text{stable}} \to 1`$), while avoiding redundant spectral whitening and spatial force-field jitter on healthy or already-diverse layers. Spectral conditioning need is governed by **architectural/spectral pathology, NOT inherent generator-versus-critic role**, with **Cross-Operator Homogeneity** across linear, convolutional, attention, normalization, and bias layers and **strictly pathology-witnessed** critic activation.

**Discriminating attribution discipline (anti-catch-all guard):** Because pullback, temporal-filtering, and game-dynamics mechanisms interact closely, attributing a training failure to `pullback-geometry` requires a **within-task single-factor swap or discriminating intervention** predicting which player or operator class recovers when conditioned, rather than post-hoc labeling.

#### Motivation

Euclidean parameter optimizers implicitly assume all weight coordinates exert uniform, isotropic, well-conditioned functional influence. Deep neural networks violate this across every axis: rescaling adjacent layers alters parameter norms without changing the function; scaling 1D biases by parameter-count heuristics overdrives narrow or scalar parameters relative to wide matrices; deep skip-free layers collapse gradients onto rotated rank-1 cones while orthogonal whitening on healthy shallow critics amplifies spatial force-field jitter $`\nabla_x D`$ far more strongly than logit changes $`D(x)`$; and large player capacity ratios induce hundredfold finite-time non-normal transients even when asymptotic eigenvalues are strictly contracting.

#### Mathematical Formulation

1. **Pullback Jacobian, Nonlinearity Gap & Gauge Scaling ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)):**
   For network $`f_\theta: \mathcal{X} \to \mathbb{R}^{d_{\text{out}}}`$ ($`\theta \in \mathbb{R}^P`$) and probe batch $`X`$ of size $`B_p`$, define the linearized JVP semi-norm $`\delta_{\text{lin}}(\Delta\theta; X) := \lVert J_\theta f_\theta\,\Delta\theta \rVert_{L_2(\hat{\mu}_X)}`$, realized nonlinear displacement $`\delta_{\text{real}}(\Delta\theta; X) := \lVert f_{\theta + \Delta\theta} - f_\theta \rVert_{L_2(\hat{\mu}_X)}`$, and nonlinearity gap ratio $`\Gamma(\Delta\theta; X) := \delta_{\text{real}} / \delta_{\text{lin}}`$.
   - In an $`H`$-unit positively homogeneous ReLU network, scaling symmetries $`W_1' = \alpha W_1, W_2' = \alpha^{-1} W_2`$ force Jacobian rank deficiency $`\mathrm{rank}(J_\theta f_\theta) \le P - H < P`$, breaking strict $`\alpha^0`$ invariance of undamped pseudoinverse updates while layerwise norm-relative scaling preserves both displacement and layer-ratio $`\alpha^0`$ invariance.
   - Under external output gain $`f' = \gamma f`$, raw unnormalized gradient steps scale as $`\Theta(\gamma^5)`$ in realized output change and coordinate-normalized steps scale as $`\Theta(\gamma)`$, requiring realized displacement control to achieve simultaneous $`\alpha^0`$-invariance and $`O(\gamma^0)`$-boundedness.

2. **Width, Effective Fan-In & 1D-Affine Algebraic Contradiction (`law4_bn_conv`):**
   For a coordinate-normalized parameter step $`\Delta W_\ell = -\eta_\ell U_\ell`$ with $`\lVert U_\ell \rVert_{\text{RMS}} = \Theta(1)`$ acting on unit-RMS activations $`\lVert h_{\ell-1} \rVert_{\text{RMS}} = \Theta(1)`$:
   - For linear or spatial-kernel operators with effective input receptive fan-in $`n_{\text{in,eff}}`$ ($`n_{\text{in}}`$ for linear maps, $`C_{\text{in}} k_h k_w`$ for standard convolutions, and stride-adjusted $`C_{\text{in}} (k_h / s_h)(k_w / s_w)`$ for transposed convolutions):

$$
\lVert \Delta h_\ell \rVert_{\text{RMS}} \enspace=\enspace \begin{cases} \Theta\left(\eta_\ell \sqrt{n_{\text{in,eff}}}\right) & \text{(uncorrelated step } U_\ell \perp h_{\ell-1}\text{)}, \\ \Theta\left(\eta_\ell\thinspace n_{\text{in,eff}}\right) & \text{(activation-aligned step)}. \end{cases}
$$

     Holding $`\lVert \Delta h_\ell \rVert_{\text{RMS}} = \Theta(\eta_0)`$ invariant across width sweeps (as in Maximal Update Parameterization, $`\mu\text{P}`$) requires pairing inverse-fan-in step scaling with **matching initialization scaling** rather than applying $`\eta_\ell \propto n_{\text{in,eff}}^{-1}`$ independently of task-owned initialization.
   - For any elementwise 1D or scalar parameter $`b_\ell \in \mathbb{R}^C`$ acting as a bias ($`h_\ell \mapsto h_\ell + b_\ell`$) or normalization affine transform ($`h_\ell \mapsto \gamma_\ell \odot \hat{h}_\ell + \beta_\ell`$), $`\lVert \Delta h_\ell \rVert_{\text{RMS}} = \Theta(\lVert \Delta b_\ell \rVert_{\text{RMS}}) = \Theta(\eta_{1\text{D}})`$ is **strictly independent of $`C = \mathrm{numel}(b_\ell)`$**. Two algebraic theorems follow immediately:
     1. Parameter-count heuristics such as $`1/\sqrt{\mathrm{numel}}`$ spuriously overdrive narrow or scalar biases relative to wide vectors and reduce 1-element scalars under per-step RMS normalization to unsmoothed sign steps at $`\pm \eta_{1\text{D}}`$.
     2. Simultaneously demanding width-invariant hidden feature updates $`\lVert \Delta h_\ell \rVert_{\text{RMS}} = \Theta(\eta_0)`$ across wide matrices ($`n_{\text{in,eff}} \gg 1`$) and 1D parameters *together* with a fixed $`O(1)`$ parameter-step ratio $`\eta_{1\text{D}} / \eta_{\text{mat}}`$ is **algebraically contradictory**, because matching feature impact across width forces $`\eta_{1\text{D}} / \eta_{\text{mat}}`$ to grow as $`\Theta(\sqrt{n_{\text{in,eff}}})`$ (uncorrelated) to $`\Theta(n_{\text{in,eff}})`$ (aligned).

3. **Non-Normal Kreiss Transients & Probe-Batch Limits ([Principle B](#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)):**
   Under coupled player capacity/gain ratio $`\rho \gg 1`$, the linearized discrete update matrix $`M`$ exhibits departure from normality $`\lVert J_F J_F^\top - J_F^\top J_F \rVert_F = \Theta(\rho^2)`$ and finite-time transient amplification governed by the **Kreiss Matrix Theorem**:

$$
\mathcal{K}(M) \enspace\le\enspace \sup_{k \ge 0} \lVert M^k \rVert_2 \enspace\le\enspace e\thinspace n\thinspace\mathcal{K}(M), \qquad \mathcal{K}(M) \enspace:=\enspace \sup_{\lvert z \rvert > 1} (\lvert z \rvert - 1)\lVert (zI - M)^{-1} \rVert_2.
$$

   Even when spectral radius $`\rho(M) < 1`$, finite-time amplification scales as $`\Theta(\rho)`$. On any finite probe set $`X_{\text{probe}}`$ of size $`B_p`$, minority modes of mass $`p`$ are missed with probability $`(1 - p)^{B_p}`$, unweighted RMS dilutes single-mode spikes by $`1/\sqrt{B_p}`$, and overparameterized models ($`P > B_p d_{\text{out}}`$) possess an unmonitored probe-Jacobian nullspace $`\dim\ker(J_{\text{probe}}) \ge P - B_p d_{\text{out}}`$.

   Along an actual time-varying training trajectory the linear response over several updates involves a product of successive update Jacobians. A local linearization of the realized step can be accurate while that product amplifies a perturbation. Measuring growth for a fixed perturbation subspace can falsify a proposed bound when exceeded. Passing on those directions leaves the worst-case transient and the Kreiss constant of a fixed linearization undetermined. [Trained impulse response](../reports/forge/law4-observable-controls/functional_trust.md)


4. **Spectral Conditioning Algebra & the Irreducible Frobenius–Spectral Dilemma:**
   For nonzero matrix gradient $`G \in \mathbb{R}^{m \times n}`$ with singular values $`\sigma_1 \ge \dots \ge \sigma_r > 0`$, $`p_i = \sigma_i / \sum_j \sigma_j`$, and $`q_i = \sigma_i^2 / \sum_j \sigma_j^2`$, four rank functionals obey the strict chain:

$$
1 \enspace\le\enspace \underbrace{\frac{\lVert G \rVert_F^2}{\sigma_1^2}}_{r_{\text{stable}}(G)} \enspace\le\enspace \underbrace{\frac{\lVert G \rVert_F^4}{\lVert G G^\top \rVert_F^2}}_{\mathrm{PR}(G)} \enspace\le\enspace \exp(H_1(q)) \enspace\le\enspace \underbrace{\exp(H_1(p))}_{\mathrm{erank}_{\text{RV}}(G)} \enspace\le\enspace \mathrm{rank}(G) \enspace\le\enspace \min(m, n).
$$

   - *Exact-rank algebra (exact arithmetic):* Invertible separable scaling $`D_L G D_R`$, invertible Kronecker scaling $`L G R`$ (including 1-step Shampoo $`(G G^\top + s^2 I)^{-1/4} G (G^\top G + s^2 I)^{-1/4} \equiv G(G^\top G + s^2 I)^{-1/2}`$), and odd-polynomial or fused Tikhonov $`Z = [X, Y]`$ polar iterations (such as Newton–Schulz) all preserve column/row subspaces ($`\mathrm{Col}(X_k) \subseteq \mathrm{Col}(G)`$, $`\mathrm{rank}(X_k) \le \mathrm{rank}(G)`$). Conversely, arbitrary non-separable Hadamard scaling $`S \odot G`$ (coordinatewise adaptive denominators or coordinate sign updates on rank $`\ge 2`$) **breaks exact rank** and injects off-basis distortion; any orthogonal leakage observed in low-precision polar iterations is numerical rounding noise, not algebraic rank inflation.
   - *Irreducible Frobenius–Spectral Dilemma:* Any scalar-rescaled update $`\Delta W^{(\alpha)} = -\alpha G`$ locks the Frobenius-to-operator norm ratio $`\lVert \Delta W^{(\alpha)} \rVert_F / \lVert \Delta W^{(\alpha)} \rVert_2 \equiv \sqrt{r_{\text{stable}}(G)}`$, whereas polar orthogonalization yields $`\sqrt{\mathrm{rank}(G)}`$. Whenever $`r_{\text{stable}}(G) \ll m`$, no scalar factor can simultaneously match both spectral operator norm and Frobenius norm.
   - *Role-agnostic symmetry & secondary structural nuances:* Spectral collapse is an architectural depth/contraction pathology applicable symmetrically to generators and critics alike. Secondary structural distinctions explain why naive critic whitening often hurts healthy shallow critics: (i) linear scalar-output ($`d_{\text{out}} = 1`$) critics have exact $`\mathrm{rank}(G_{W_\ell}) \le 1`$ even with spatial gradient penalties and nonzero biases; (ii) contrastive real-minus-fake cancellation reduces shallow positive-cone alignment skew without curing deep layerwise contraction; and (iii) orthogonal whitening perturbs spatial force fields $`\nabla_x D`$ substantially more strongly than scalar logits $`D(x)`$.

#### Prior Literature

- *Function-space & width/layerwise scaling:* Amari (1998) Natural Gradient; Martens & Grosse (2015) K-FAC; Schulman et al. (2015) TRPO (realized nonlinear backtracking); Benjamin et al. (2019), Sun et al. (2019), Rudner et al. (2022) function-space regularization and measurement-set OOD blind spots; You et al. (2017, 2020) LARS/LAMB; Yang et al. (2021–2022) $`\mu\text{P}`$; Armijo (1966) line search.
- *Spectral preconditioning & deep rank collapse:* Higham (2008) polar decomposition & Newton–Schulz; Gupta et al. (2018) Shampoo; Bernstein & Newhouse (2024) Modular Duality; Jordan et al. (2024) Muon; Daneshmand et al. (2020) deep positive-cone alignment.
- *Non-normality & pseudospectra:* Trefethen & Embree (2005) Kreiss Matrix Theorem & pseudospectra.

#### Operational Criteria

- Realized-to-JVP nonlinearity ratio $`\Gamma`$, post-backtracking trust violation count (`0` required), $`\alpha`$-reparameterization layer balance, $`\gamma`$-output-gain boundedness, Kreiss recovery under large player capacity ratios, and residual-normalized trust verifying zero global step-gain collapse during low-mass tail escape.
- Width and operator-class functional realization parity: controlled $`\lVert \Delta h_\ell \rVert_{\text{RMS}}`$ when initialization and step scaling are jointly matched, exact 2D-Linear vs. 4D $`1\times 1`$-Conv parity, and absence of $`1/\sqrt{\mathrm{numel}}`$ 1D bias/norm overdrive without imposing the algebraically contradictory $`O(1)`$ parameter-step ratio at large width.
- Per-layer $`r_{\text{stable}}`$, $`\mathrm{erank}_{\text{RV}}`$, true subdominant singular-mode alignment, off-basis energy share, spatial force-field jitter $`\Delta(\nabla_x D)/\Delta D`$, swapped-pathology symmetry (deep-collapsed generator + shallow critic AND shallow generator + deep-collapsed critic under pure adversarial coupling), and cross-operator damping parity across heterogeneous stacks.

#### Falsification Criteria

- **Requirement unnecessary:** Smooth single-objective Lyapunov minimization (where Armijo backtracking outperforms output-space trust); fixed-width single-architecture deployment (width transfer irrelevant); or shallow, skip-connected, and normalization-stabilized stacks with diverse spectra (where spectral whitening wastes energy and adds force-field jitter).
- **Mechanism insufficient:** Bounding $`\delta_{\text{real}} \le \delta_{\max}`$ alone without game contraction ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)); global scalar trust alone without layerwise gauge equilibration; or naive low-threshold stable-rank gating without a contraction witness.
- **Formulation too broad:** Claiming role-intrinsic generator-vs-critic spectral asymmetry; claiming polar iterations increase exact rank or Hadamard scaling preserves exact rank; claiming realized trust supersedes Armijo/Natural Gradient in supervised learning; claiming $`1/\sqrt{\mathrm{numel}}`$ preserves 1D functional realization; or demanding simultaneous width-invariant $`\lVert \Delta h_\ell \rVert_{\text{RMS}}`$ and fixed $`O(1)`$ 1D-to-matrix parameter-step ratios at large widths.
- **Effect belongs to another law:** Attributing disconnected-support ghost mass ([`representational-chart`](#31-representational-chart-representational-and-chart-economy)), $`W_1`$ ray ambiguity ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)), or uncoupled temporal damping bugs ([`temporal-filtering`](#35-temporal-filtering-online-temporal-filtering-and-scale-memory), [`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) to `pullback-geometry`.

#### Open Questions

1. Can a compound pathology detector (combining $`r_{\text{stable}}`$ with inter-layer contraction/skew witnesses and bounded Frobenius–spectral interpolation) eliminate false triggers on healthy shallow critics while covering deep-generator, deep-critic, imbalanced-capacity, and generator-free regimes simultaneously?
2. Under task-owned orthogonal initialization (rather than $`\mu\text{P}`$ initialization), what bounded width- and operator-class step-scaling rule reconciles fast narrow-network convergence with wide convolutional and transformer models under one unchanged global configuration?
3. Do very deep ($`\ge 16`$-layer) skip-free convolutional networks without normalization require spectral conditioning symmetrically on both generator and critic?
4. What nonlinear global convergence guarantees exist when iterative function-space trust interacts with adaptive multimodal priors and piecewise-linear critics?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.4](theory-learnings.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning).

---

### 3.5 [`temporal-filtering`] Online Temporal Filtering and Scale Memory

*Scope: General Online Deep Optimization & Adaptive Priors · Registry mapping: `law4` (scale, transient & quantization component of `law4_cond`)*  
*Fundamental question: Can causal, strictly homogeneous temporal state track gradients across wide magnitude spans, low-precision quantization grids, spikes, ramps, and sparse wakeups without freezing or chattering?*  
*Problem-side capabilities governed (5):* [`preserve_multi_decade_scale_homogeneity`](../reports/forge/capabilities/preserve_multi_decade_scale_homogeneity.md), [`filter_nonstationary_shocks_and_cold_wakeups`](../reports/forge/capabilities/filter_nonstationary_shocks_and_cold_wakeups.md), [`preserve_clockfree_restart_invariance`](../reports/forge/capabilities/preserve_clockfree_restart_invariance.md), [`tolerate_low_precision_quantization_noise`](../reports/forge/capabilities/tolerate_low_precision_quantization_noise.md), [`sustain_conditioned_equilibrium_settling`](../reports/forge/capabilities/sustain_conditioned_equilibrium_settling.md).

#### Statement

Clock-free online optimization across many decades of gradient magnitude (e.g., saturation rails at $`10^{-12}`$ through active curvature regimes at $`10^{+2}`$), coarse low-precision floating-point or block-quantized formats (`BF16`, `FP8`, 4-bit microscaling), abrupt magnitude shocks, sustained curvature ramps, and sparse coordinate wakeups faces strict impossibility barriers for both memoryless scale-invariant rules and fixed additive floors $`\varepsilon > 0`$.

By [Principle A (`gauge-invariance`)](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance), achieving clock-free scale invariance together with equilibrium settling and non-stationary tracking requires:
- **Strictly homogeneous causal stateful scale memory** with zero unscaled additive constants across optimizer, prior, and critic-scale state;
- **Shock-triggered fast reset across all second-order statistics** when sustained scale jumps occur;
- **Bounded early and late cold-coordinate wakeups** via a strictly homogeneous isotropic variance floor scaled to the layer's aggregate second moment;
- **Decoupled 1-step transient spike rejection vs. multi-step confirmed upward ramp tracking** alongside preserved cross-step downward SNR braking; and
- **Bandwidth-aware settling** for adaptive latent priors, scaling prior displacement by gradient SNR relative to latent bandwidth $`\sigma_{\text{prior}}`$; and
- **Conditioning-modality invariance of equilibrium settling ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)):** Equilibrium-chatter observers must operate uniformly across unconditional, continuous-conditioned, low-cardinality discrete, and high-cardinality multi-token discrete contexts (including 3D sequence tensors), guarding against premature cooling when conditional discrepancy remains nonzero while cooling converged discrete-conditioned equilibria without leaving settling permanently disabled.

#### Motivation

Real training trajectories traverse extreme non-stationary magnitude regimes: vanishing gradients on saturated activation rails, sudden magnitude shocks after distribution shifts or learning-phase transitions, sparse coordinates that remain silent for thousands of updates before activating, and steady downward gradient decay as iterates approach equilibrium. A fixed additive stabilizer $`\varepsilon > 0`$ either deadlocks on tiny rail gradients or fails to dampen equilibrium noise; conversely, normalizing every gradient memorylessly to unit norm escapes rails cleanly yet chatters forever in an $`\Omega(\eta)`$ limit cycle around equilibrium. Understanding the exact information-theoretic and algebraic limits of causal scale filters prevents trading one failure mode for another.

#### Mathematical Formulation

1. **Hierarchy of Positive 0-Homogeneity ([Principle A](#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)):**
   Distinguish three strictly nested symmetries for an update operator $`U_t`$:
   - *Memoryless positive 0-homogeneity:* $`U(c g) = U(g)`$ for all $`c > 0`$.
   - *Causal stateful trajectory positive 0-homogeneity:* $`U_t(c g_1, \dots, c g_t) = U_t(g_1, \dots, g_t)`$ for all $`c > 0`$.
   - *Time-varying positive 0-homogeneity:* $`U_t(c_1 g_1, \dots, c_t g_t) = U_t(g_1, \dots, g_t)`$ for all $`c_1, \dots, c_t > 0`$.

2. **Four Core Obstruction Theorems:**
   - **Memoryless Degree-0 Impossibility:** Every nontrivial memoryless positive 0-homogeneous operator $`U(cg) = U(g)`$ is discontinuous at $`g = 0`$ ($`\liminf_{c \to 0^+} \lVert U(cg) \rVert > 0`$) and therefore chatters in an $`\Omega(\eta)`$ limit cycle around any smooth equilibrium.
   - **Fixed-$`\varepsilon`$ Impossibility Band:** For any monotone damping profile $`\phi(g/\varepsilon)`$, whenever the rail-to-equilibrium gradient ratio satisfies $`g_{\text{rail}} / g_{\text{eq}} < \phi^{-1}(1 - \delta) / \phi^{-1}(\tau)`$, no fixed $`\varepsilon > 0`$ simultaneously achieves $`(1 - \delta)`$ rail escape and $`\le \tau`$ equilibrium settling.
   - **Causal Stateful Trajectory Degree-0 Compatibility & Trade-Offs:** Maintaining causal positive 1-homogeneous state $`(F_t, S_t)`$ reconciles static trajectory degree-0 invariance across arbitrary global rescalings with rail-escape-then-settling — subject to exact structural trade-offs:
     - Monotonic peak norms ($`\gamma = 1`$) settle cleanly on smooth decay yet permanently freeze after isolated spikes or downward scale shifts.
     - Exponentially decaying peak norms ($`\gamma < 1`$) anti-settle on all polynomial decay rates $`t^{-p}`$ while stalling for $`O((1 - \gamma)^{-1} \ln M)`$ steps after a magnitude-$`M`$ spike.
     - Finite sliding windows never settle asymptotically on smooth decay.
     - Fixed-$`\beta_1`$ momentum-coherence ratios converge to strictly positive noise floors $`\sqrt{(1 - \beta_1)/(1 + \beta_1)}`$ under i.i.d. noise and $`(1 - \beta_1)/(1 + \beta_1)`$ under alternating sign flips, approaching $`1`$ on slow rotation.
   - **Information-Theoretic Limits:** Every first-order trajectory-degree-0 operator suffers an inevitable step-1 near-equilibrium kick (since a single gradient conveys zero scale history), and **no gradient-only causal operator can be invariant to arbitrary time-varying rescalings $`c_t > 0`$ while settling on $`g_t = \lambda^t e_1 \to 0`$** (because rescaling $`c_t = \lambda^{-t}`$ maps the decaying trajectory onto the constant trajectory $`e_1`$). Distinguishing spikes, shifts, decay, and rotation therefore requires non-magnitude channels (unit-gradient sign flips, $`(\Delta\theta, \Delta g)`$ secants, or data-space transport residuals).

3. **Cold-Coordinate Wakeup Amplification:**
   For coordinatewise exponential moving averages $`m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t`$ and $`v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2`$, suppose coordinate $`j`$ is silent for $`s < t`$ ($`g_s[j] = 0`$) and activates at step $`t`$ with $`g_t[j] = g_0 \neq 0`$. Without an isotropic variance prior or bias correction (for instance, initializing $`v_1 = g_1^2`$ at step 1), the wakeup step ratio is identically:

$$
\frac{\lvert m_t[j] \rvert}{\sqrt{v_t[j]}} \enspace=\enspace \frac{1 - \beta_1}{\sqrt{1 - \beta_2}} \qquad \Big(\approx 31.62\text{ at }\beta_1 = 0,\enspace 15.81\text{ at }\beta_1 = 0.5\text{ for }\beta_2 = 0.999\Big),
$$

   while also polluting non-uniform step-1 coordinate scales over $`O((1 - \beta_2)^{-1})`$ steps. Standard global step-count bias correction ($`\hat{m}_t = m_t / (1 - \beta_1^t)`$, $`\hat{v}_t = v_t / (1 - \beta_2^t)`$) yields:

$$
\frac{\lvert \hat{m}_t[j] \rvert}{\sqrt{\hat{v}_t[j]}} \enspace=\enspace \frac{1 - \beta_1}{1 - \beta_1^t}\sqrt{\frac{1 - \beta_2^t}{1 - \beta_2}},
$$

   which protects **early** steps ($`t = 2`$: $`\sqrt{1 + \beta_2} \approx 1.414`$ at $`\beta_1 = 0`$) yet **still converges to $`\frac{1 - \beta_1}{\sqrt{1 - \beta_2}}`$ for late sparse wakeups** ($`t \gg (1 - \beta_2)^{-1}`$) unless bounded by a strictly homogeneous isotropic variance floor scaled to the layer's aggregate second moment (e.g., $`v_{\text{eff}} = \max(v_t,\, c_{\text{iso}}\,\mathrm{mean}(v_t))`$).

4. **Cross-Step SNR Braking, Ramp-vs-Spike Asymmetry & Bandwidth-Aware Prior Settling:**
   - Pre-normalizing $`g_t / \lVert g_t \rVert_{\text{RMS}}`$ *before* updating $`v_t`$ discards cross-step gradient-magnitude memory and erases automatic downward SNR braking as gradients weaken.
   - Clamping upward log-scale increments $`\Delta \log_2 s`$ *before* $`\beta_2`$-blending multiplies the maximum upward tracking rate by $`O(1 - \beta_2)`$ (for example, clamping $`+0.25`$ bits before $`\beta_2 = 0.999`$ caps upward adaptation at $`\approx 3 \times 10^{-4}`$ bits/step, requiring $`> 3{,}300`$ steps per $`2\times`$ upward ramp). Separating 1-step transient spike rejection from multi-step confirmed upward ramp tracking resolves both failure modes without sacrificing homogeneity.
   - For adaptive particle priors with local bandwidth $`\sigma_{\text{prior}}`$, injecting constant Euclidean displacement $`\eta_{\text{prior}} / \sigma_{\text{prior}}`$ causes persistent jitter at equilibrium; prior displacement must attenuate with gradient SNR relative to $`\sigma_{\text{prior}}`$.

#### Prior Literature

- *Scale-free & parameter-free online learning:* Orabona & Pál (2018); Cutkosky & Orabona (2018); Ivgi et al. (2023, DoG).
- *Underflow-safe floating-point norm scaling:* LAPACK `SLASSQ` / Blue's algorithm for overflow/underflow-safe Euclidean norms.
- *Adaptive moment estimation & bias correction:* Kingma & Ba (2015) Adam; Reddi et al. (2018) AMSGrad (monotonic second-moment non-recovery trade-off).

#### Operational Criteria

- Multi-decade trajectory scale-invariance parity ($`10^{-12}`$ to $`10^{12}`$) with underflow-safe norm computation and strictly zero unscaled additive constants in optimizer, prior, and critic-scale state.
- Combined five-regime temporal stress battery: global rescaling, deep saturation-rail escape, polynomial $`t^{-p}`$ equilibrium settling, isolated $`10^4\times`$ spike and distribution-shift recovery, and pure rotational forcing.
- Bounded cold-coordinate wakeup ratio on **both** early ($`t = 2`$) and late ($`t \gg (1 - \beta_2)^{-1}`$) sparse activations while preserving exact degree-0 homogeneity.
- Decoupled ramp-vs-spike tracking: $`\le 2`$-step rejection of isolated $`10^4\times`$ spikes paired with rapid adaptation to sustained $`2\times\text{–}10\times`$ upward curvature ramps and automatic downward SNR braking.
- Full-state shock reset verified across *all* second-order statistics (optimizer, prior, critic scale) at extreme coordinate scales ($`s_{\text{data}} \ll 1`$) and low-precision quantization grids.
- Bandwidth-aware adaptive-prior settling verifying displacement attenuation relative to $`\sigma_{\text{prior}}`$ as gradient SNR declines.

#### Falsification Criteria

- **Requirement unnecessary:** Known, fixed, well-scaled smooth objectives where a constant calibrated learning rate and standard floating-point precision never encounter rails, scale shifts, coarse quantization, or sparse coordinate wakeups.
- **Mechanism insufficient:** Trajectory-degree-0 scale memory alone without non-magnitude equilibrium channels (unable to separate time-varying rescalings from genuine decay), without pullback conditioning ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)), or without rotational game contraction ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)).
- **Formulation too broad:** Claiming a memoryless degree-0 operator can settle continuously at equilibrium, claiming a single fixed $`\varepsilon > 0`$ handles arbitrarily wide rail-to-equilibrium ratios, or claiming global step-count bias correction alone bounds late sparse coordinate wakeups.
- **Effect belongs to another law:** Attributing structural non-identifiability ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)), deep spectral rank collapse ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)), or uncoupled two-player timescale inversion ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)) to `temporal-filtering`.

#### Open Questions

1. What minimal $`O(P)`$ clock-free, strictly homogeneous scale-and-settling filter simultaneously passes all five temporal regimes, bounds early and late cold wakeups, tracks sustained upward ramps within $`\le 10`$ steps while rejecting 1-step spikes, and scales adaptive-prior displacement by gradient SNR?
2. What non-magnitude equilibrium signals (unit-gradient sign coherence, $`(\Delta\theta, \Delta g)`$ secants, or data-space transport residuals) achieve the lowest false-settling rate under high minibatch variance?
3. How do coarse block-floating-point quantization grids (`FP8` / 4-bit microscaling) interact with mantissa–exponent scale tracking near the subnormal boundary?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.5](theory-learnings.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory).

---

### 3.6 [`symplectic-game`] Symplectic Multi-Player and Multi-Objective Game Dynamics

*Scope: Uniquely Adversarial & Multi-Objective Optimization · Registry mapping: `law4` (`law4_game`)*  
*Fundamental question: Do coupled multi-player and multi-objective updates contract rotational modes, maintain closed-loop timescale balance, and avoid Pareto stalls?*  
*Problem-side capabilities governed (3):* [`contract_pure_adversarial_rotation`](../reports/forge/capabilities/contract_pure_adversarial_rotation.md), [`maintain_two_player_timescale_balance`](../reports/forge/capabilities/maintain_two_player_timescale_balance.md), [`resolve_multi_objective_pareto_conflict`](../reports/forge/capabilities/resolve_multi_objective_pareto_conflict.md).

#### Statement

Minimax and multi-player adversarial vector fields $`F(\theta, \psi) = (\nabla_\theta \mathcal{L}_G, \nabla_\psi \mathcal{L}_D)`$ (for zero-sum games $`\mathcal{L}_D = -\mathcal{L}_G + \mathcal{R}(D)`$, equivalently $`F = (\nabla_\theta \mathcal{L}, -\nabla_\psi \mathcal{L} + \nabla_\psi \mathcal{R})`$) possess skew-symmetric rotational Jacobian components ($`J_F = S + A`$, $`A^\top = -A`$). Because simultaneous Euclidean gradient descent on a pure symplectic vector field expands orbits at every positive step size, **local asymptotic convergence requires an explicit discrete-time game-contraction mechanism**:
- either normal-bundle equilibrium dissipation ($`\mu_D > 0`$, supplied by [`potential-force`](#32-potential-force-potential-force-and-dissipation-geometry)) paired with appropriate update ordering (such as 1:1 alternation) and zero or negative momentum,
- OR an explicit game-contractive update rule (extragradient, classical $`\lambda = 1`$ optimistic gradient descent-ascent, consensus optimization, negative momentum, or non-adversarial coupling).

Three further coupled-game requirements govern practical stability:
- **Exact momentum–variance trade-off:** Positive Heavy-Ball momentum $`\beta_1 \in (0, 1)`$ reduces *gradient-EMA variance* $`\mathrm{Var}(m_t)`$ by $`(1 - \beta_1)/(1 + \beta_1)`$ while shrinking the asymptotic rotational stability step ceiling $`\eta_{\max}(\beta_1)/\eta_{\max}(0)`$ by the **exact constant factor $`(1 + \beta_1)/(1 - \beta_1)^2`$** as rotational stiffness $`\omega / \gamma \to \infty`$.
- **Closed-loop two-player effective-timescale equilibrium:** Whenever adaptive controllers modulate per-player effective rates $`\eta_D^{\text{eff}} = c_D \eta_D`$ and $`\eta_G^{\text{eff}} = c_G \eta_G`$, maintaining coupled equilibrium requires separating stochastic minibatch variance from coherent oscillatory chatter so uncoupled throttling cannot drive $`c_D / c_G \to 0`$ (critic starvation) or $`c_D / c_G \gg 1`$ (critic saturation).
- **Multi-objective Pareto non-ascent:** On composite hosts (such as autoencoder-GAN, VAE-GAN, or auxiliary-loss architectures), assess each protected objective along the applied shared-parameter displacement. A positive common descent margin measures progress when the gradients conflict and a common descent direction exists.

#### Motivation

Single-objective optimization relies on a scalar Lyapunov energy that decreases along negative gradients, making positive Heavy-Ball momentum a nearly universal accelerator. Adversarial games possess no such Lyapunov function: their skew-symmetric coupling rotates trajectories around equilibria, turning positive momentum into a severe destabilizer on stiff rotational modes, converting pure upper-bound critic caps ($`\mu_D = 0`$) into persistent limit cycles, and allowing uncoupled per-player chatter controllers to asymmetrically starve the noisier player even when each player's step appears individually bounded.

#### Mathematical Formulation

1. **Symplectic Game Jacobian & Alternation:**
   Near a stationary point $`x^* = (\theta^*, \psi^*)`$ of $`F(\theta, \psi) = (\nabla_\theta \mathcal{L}_G, \nabla_\psi \mathcal{L}_D)`$, decompose the linearized game Jacobian into symmetric (potential) and skew-symmetric (Hamiltonian/symplectic) parts, with canonical 2D block:

$$
J_F \enspace=\enspace \begin{pmatrix} J_{GG} & J_{GD} \\ J_{DG} & J_{DD} \end{pmatrix} \enspace=\enspace S + A, \qquad J_F(\mu_D, \omega, \rho) \enspace=\enspace \begin{pmatrix} 0 & -\omega \rho \\ \omega / \rho & \mu_D \end{pmatrix}.
$$

   Under 1:1 alternating critic-then-generator updates with step sizes $`(\eta_D, \eta_G)`$, the discrete transition matrix $`M_{\text{alt}}`$ satisfies $`\det(M_{\text{alt}}) = 1 - \eta_D \mu_D`$ identically: even weak positive normal-bundle dissipation $`\mu_D > 0`$ converts simultaneous divergence into strict contraction when paired with alternation and bounded step size.

2. **Exact Schur–Cohn Momentum Ceiling vs. Gradient-EMA Variance Reduction:**
   Under simultaneous Heavy-Ball momentum $`\beta_1 \in (-1, 1)`$ on a complex eigenmode $`\lambda = \gamma \pm i\omega`$ ($`\gamma > 0`$), the exact Schur–Cohn stability ceiling is:

$$
\eta_{\max}(\beta_1; \gamma, \omega) \enspace=\enspace \frac{2\gamma(1 + \beta_1)(1 - \beta_1)^2}{\gamma^2(1 - \beta_1)^2 + \omega^2(1 + \beta_1)^2}.
$$

   Dividing by the zero-momentum ceiling $`\eta_{\max}(0; \gamma, \omega) = \frac{2\gamma}{\gamma^2 + \omega^2}`$ gives the exact ratio:

$$
\frac{\eta_{\max}(\beta_1; \gamma, \omega)}{\eta_{\max}(0; \gamma, \omega)} \enspace=\enspace \frac{(1 + \beta_1)(1 - \beta_1)^2\big(1 + (\omega/\gamma)^2\big)}{(1 - \beta_1)^2 + (1 + \beta_1)^2(\omega/\gamma)^2} \enspace\xrightarrow{\enspace\omega/\gamma \to \infty\enspace}\enspace \frac{(1 - \beta_1)^2}{1 + \beta_1}.
$$

   Hence as $`\omega / \gamma \to \infty`$, positive momentum $`\beta_1 \in (0, 1)`$ shrinks the stable step ceiling by the **exact constant factor $`\frac{1 + \beta_1}{(1 - \beta_1)^2}`$** ($`6.00\times`$ at $`\beta_1 = 0.5`$, $`82.2\times`$ at $`\beta_1 = 0.85`$, $`190\times`$ at $`\beta_1 = 0.90`$; negative momentum $`\beta_1 = -0.5`$ expands it $`4.50\times`$) — not quadratically in $`\omega/\gamma`$, as both ceilings already scale as $`2\gamma/\omega^2`$. Under additive i.i.d. zero-mean gradient noise $`\xi_k`$ with variance $`\sigma_\xi^2`$, first-moment EMA $`m_k = \beta_1 m_{k-1} + (1 - \beta_1)(F(x_k) + \xi_k)`$ reduces **gradient-EMA variance** $`\mathrm{Var}(m_\infty) = \frac{1 - \beta_1}{1 + \beta_1}\sigma_\xi^2`$ (damping step-to-step direction chatter entering coherence diagnostics) rather than reducing leading-order small-$`\eta`$ stationary iterate variance $`\mathrm{Var}(x_\infty)`$.

3. **Extrapolated / Optimistic Updates & Closed-Loop Timescale Equilibrium:**
   - Under simultaneous optimistic gradient descent-ascent (OGDA), $`x_{k+1} = x_k - \eta((1 + \lambda) F(x_k) - \lambda F(x_{k-1}))`$, at $`\mu_D = 0`$ the dominant characteristic root obeys $`\lvert z_1 \rvert^2 = 1 + (1 - 2\lambda)\eta^2\omega^2 + O(\eta^4)`$: $`\lambda = 0.5`$ sits on the exact $`O(\eta^2)`$ neutral boundary, whereas classical $`\lambda = 1`$ strictly contracts even at $`\mu_D = 0`$ (at $`5\times`$ i.i.d. gradient-noise variance).
   - For adaptive per-player damping factors $`c_D, c_G \in (0, 1]`$ yielding $`\eta_D^{\text{eff}} = c_D \eta_D`$ and $`\eta_G^{\text{eff}} = c_G \eta_G`$, uncoupled throttling allows $`c_D / c_G \to 0`$ (critic starvation and margin inversion) or $`c_D / c_G \gg 1`$ (critic saturation extinguishing generator gradients); closed-loop balance keeps $`c_D / c_G`$ bounded by distinguishing incoherent minibatch variance from coherent oscillatory reversals.

4. **Multi-Objective Pareto Non-Ascent Projection:**
   When a shared parameter block minimizes protected objectives $`(\mathcal{L}_1, \dots, \mathcal{L}_K)`$ with scale-normalized gradients $`\hat{g}_1, \dots, \hat{g}_K`$, projecting the combined update direction $`d`$ onto the dual non-ascent cone ($`\langle d, \hat{g}_k \rangle \ge 0`$ for all active protected $`k`$) guarantees no protected objective suffers first-order ascent under near-antiparallel conflict ($`\langle \hat{g}_i, \hat{g}_j \rangle < 0`$).

   For an applied unit displacement $`s`$, two unit gradients $`u,v`$ have best common first-order decrease $`\max_{\|s\|=1}\min(-u^Ts,-v^Ts)=\sqrt{(1+u^Tv)/2}`$ for $`u^Tv>-1`$. The smaller decrease is bounded above by their average, and moving along the negative normalized sum attains equality. Exact opposition precludes strict descent on both losses. Zero displacement always satisfies non-ascent. To test conflict resolution, measure exposure, actual displacement magnitude, and realized progress relative to the attainable margin. Finite-step descent also depends on curvature.

##### Explicit Distinction of Dynamical Regimes

Clear dynamical reasoning requires separating five properties that are frequently conflated:

| Dynamical Property | Mathematical Meaning | When Expected Under This Theory | What Does *Not* Imply It |
| :--- | :--- | :--- | :--- |
| **Boundedness** | Iterates remain in a compact set ($`\sup_t \lVert x_t \rVert < \infty`$) | Enforced by verified function-space displacement control ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) or compact constraints, even at $`\mu_D = 0`$ | Does **not** imply convergence (bounded trajectories can orbit indefinitely in limit cycles) |
| **Local Stability (Lyapunov)** | Trajectories starting near $`x^*`$ stay near $`x^*`$ ($`\rho(M) \le 1`$, no unstable Jordan blocks) | Neutral 1:1 alternation at $`\mu_D = 0`$ ($`\rho = 1`$), or contracting $`\rho(M) < 1`$ | Neutral stability ($`\rho = 1`$) does not contract; $`\rho(M) < 1`$ alone does not prevent $`\Theta(\rho)`$ Kreiss transients |
| **Local Asymptotic Convergence** | Trajectories in a neighborhood of $`x^*`$ satisfy $`x_t \to x^*`$ ($`\rho(M) < 1`$) | Smooth local games with strict game contraction ($`\mu_D > 0`$ + 1:1 alternation + $`\beta_1 \le 0`$, OR $`\lambda = 1`$ OGDA / extragradient / consensus / $`\beta_1 < 0`$) + controlled variance | Bounded displacement alone; memoryless degree-0 updates ($`\Omega(\eta)`$ chatter) |
| **Global Convergence** | Convergence to $`P_G = P_Y`$ from arbitrary initialization across nonlinear neural architectures | **NOT guaranteed by these laws**; requires global non-convex geometry, absence of spurious equilibria, and coupled nonlinear contraction (open) | Local Jacobian contraction ($`\rho(M) < 1`$) or empirical screening passes |
| **Non-Stationary Tracking** | Continuous recovery under distribution shifts, spikes, or moving targets $`P_Y^{(t)}`$ | Requires non-freezing scale memory ([`temporal-filtering`](#35-temporal-filtering-online-temporal-filtering-and-scale-memory)) + non-local orphan detection ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)) + bounded displacement ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)); trades off against monotonic peak-norm settling | Monotonic $`\gamma = 1`$ peak-norm settling (which permanently freezes after spikes or scale drops) |

#### Prior Literature

- *Momentum & game dynamics:* Polyak (1964) Heavy-Ball momentum; Mescheder, Geiger & Nowozin (ICML 2018) local convergence of GAN training; Balduzzi et al. (ICML 2018) symplectic game decomposition; Daskalakis et al. (ICLR 2018) OGDA; Gidel et al. (ICLR 2019) negative momentum and alternating updates; Bailey et al. (2020) finite-regret dynamics in games.
- *Multi-objective Pareto optimization:* Désidéri (2012) Multiple-Gradient Descent Algorithm (MGDA); Yu et al. (NeurIPS 2020) PCGrad.

#### Operational Criteria

- Pure-adversarial zero-auxiliary rotational contraction controls (removing direct data-space transport crutches so game contraction is genuinely tested).
- Local linearized game-Jacobian spectral radius $`\rho(M) < 1`$ with explicit declaration of update order and dissipation or extrapolation mechanism.
- Verified Schur–Cohn stability margins across rotational stiffness $`\omega/\gamma`$ and stochastic gradient-noise variance $`\sigma_\xi^2`$.
- Closed-loop two-player effective-timescale balance verifying that adaptive damping cannot drive $`c_D / c_G \ll 1`$ (margin inversion) or $`c_D / c_G \gg 1`$ (vanishing generator gradients) across both noisy convolutional critics and stiff feature-critic / transformer games.
- Multi-objective conflict tests verifying simultaneous progress on protected reconstruction and adversarial losses under near-antiparallel gradients.

#### Falsification Criteria

- **Requirement unnecessary:** Single-objective smooth Lyapunov minimization ($`\omega = 0`$, where positive Polyak momentum accelerates convergence and rotational game contraction is vacuous), or purely non-adversarial generative training (exact likelihood, Sinkhorn OT, flow matching).
- **Mechanism insufficient:** Local Jacobian contraction ($`\rho(M) < 1`$) alone without bounded Kreiss transients or pullback conditioning ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)), without temporal scale memory ([`temporal-filtering`](#35-temporal-filtering-online-temporal-filtering-and-scale-memory)), or without statistical identifiability ([`identifiability`](#33-identifiability-observation-metric-and-fiber-identifiability)).
- **Formulation too broad:** Elevating quadratic critic dissipation ($`\mu_D > 0`$) into a universal law when extragradient, $`\lambda = 1`$ OGDA, consensus optimization, negative momentum, or non-adversarial coupling achieve contraction without quadratic penalties; or claiming positive momentum shrinks the rotational ceiling quadratically in $`\omega/\gamma`$ rather than by the exact constant factor $`(1 + \beta_1)/(1 - \beta_1)^2`$.
- **Effect belongs to another law:** Blaming `symplectic-game` for uncoupled 1D parameter overdrive ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)), cold-coordinate or scale-clamp temporal bugs ([`temporal-filtering`](#35-temporal-filtering-online-temporal-filtering-and-scale-memory)), or masked critic collapse compensated by parallel direct data-space transport ([§5.2](#52-cross-law-couplings-and-multi-law-mechanisms)).

#### Open Questions

1. What minimal closed-loop two-player timescale regulator and stochastic-vs-oscillatory chatter detector prevents asymmetric critic starvation on high-variance convolutional critics without destabilizing stiff feature-critic or transformer games or doubling backward cost?
2. How can extragradient / optimistic contraction be realized with minimal variance amplification and without doubling forward/backward energy under [`energy-action`](#4-overarching-variational-action-functional-energy-optimal-learning)?
3. What global nonlinear Lyapunov or monotone-operator conditions guarantee convergence beyond local neighborhoods of $`x^*`$ when non-smooth piecewise-linear networks are trained adversarially?

*Empirical verification & failure postmortems:* [`docs/theory-learnings.md` §3.6](theory-learnings.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics).

---

## 4. Overarching Variational Action Functional: Energy-Optimal Learning

### 4.1 Formal Variational Objective (`energy-action`)

*Scope: Overarching Variational Physical Cost Functional · Registry mapping: `law5` (`law5_step`, `law5_action`)*  
*Problem-side capabilities governed (2):* [`minimize_per_step_compute_and_memory_overhead`](../reports/forge/capabilities/minimize_per_step_compute_and_memory_overhead.md), [`minimize_finite_horizon_energy_to_quality`](../reports/forge/capabilities/minimize_finite_horizon_energy_to_quality.md).

Raw wall-clock throughput (`ms/step`) or raw per-step energy (`J/step`) is a deeply flawed optimization objective: a dead, frozen, or nonconvergent algorithm achieves minimal `J/step` while delivering zero learning yield and infinite energy-to-quality. Conversely, an algorithm that satisfies the six mathematical laws asymptotically while burning order-of-magnitude excess steps, stalling on host–device synchronizations, dispatching the wrong autodiff mode for the active architecture, or holding avoidable optimizer state bandwidth fails physical efficiency in finite budgets.

Rather than functioning as a seventh sibling mathematical obstruction, **Finite-Action Physical Work Efficiency (`J-to-Q`)** is the **overarching variational cost/action functional** minimized *subject to* the mathematical constraints of [§2](#2-cross-cutting-mathematical-principles)–[§3](#3-modular-learning-laws):

$$
\min_{A \in \mathcal{A}} \enspace\mathbb{E}\left[\mathcal{E}(A, \mathcal{T};\thinspace Q, \delta, H)\right] \qquad \text{subject to} \qquad \mathbb{P}\left(\text{Quality}(A, \mathcal{T}) \ge Q\right) \ge 1 - \delta,
$$

where $`\mathcal{E}(A, \mathcal{T}; Q, \delta, H)`$ measures total integrated hardware energy (in Joules, recorded via hardware energy counters inside a fixed, uncontended hardware cohort $`H`$ with an explicit pre-run idle baseline $`P_{\text{idle}}(H)`$) required by algorithm $`A`$ on task distribution $`\mathcal{T}`$ to reach and sustain target quality $`Q`$ with reliability at least $`1 - \delta`$, **explicitly amortizing failed/divergent runs, shift recovery, and retuning**:

$$
\mathbb{E}\left[\mathcal{E}_{\text{total}}\right] \enspace=\enspace \mathcal{E}_{\text{converge}}(Q) \enspace+\enspace \frac{p_{\text{fail}}}{1 - p_{\text{fail}}}\thinspace\mathcal{E}_{\text{fail}} \enspace+\enspace \mathcal{E}_{\text{shift/recover}} \enspace+\enspace \mathcal{E}_{\text{retune}}.
$$

An algorithm that reduces `J/step` while failing a fraction of runs, inflating steps to sustained quality, or breaking under architecture transfer is **strictly worse** under this variational objective. Equally, stochastic probe budgets for mixed-derivative critic regularization must scale smoothly with effective batch-probe variance ($`B \cdot K`$) and critic operator complexity (such as $`O(L^2)`$ sequence self-attention on 3D tensors $`[B, L, D]`$) rather than suffering discontinuous ambient-dimension cliffs that multiply critic forward passes on smaller sequence inputs without improving mixed-derivative fidelity, and per-step conditional bookkeeping must remain stationary ($`O(B)`$) rather than growing monotonically with the number of active discrete strata or ring-buffer warmup under mixed continuous and high-cardinality discrete conditioning.

### 4.2 Conceptual WFR Dimensional Work-Efficiency Factorization & Epistemic Boundary

Along a single series adversarial transport pathway, the major structural obstruction and hardware waste channels organize conceptually into a dimensional work–efficiency factorization:

$$
\mathcal{E}(Q) \enspace\sim\enspace \underbrace{\mathbf{I}_{\text{ident}}^{-1}}_{\text{Identifiability}} \enspace\cdot\enspace \underbrace{\left(\frac{\mathcal{A}_{\text{WFR}}}{\mathcal{A}_{\min}}\right)}_{\text{Chart action}} \enspace\cdot\enspace \underbrace{\mathcal{F}_{\text{force}}}_{\text{Potential force}} \enspace\cdot\enspace \underbrace{\mathcal{C}_{\text{dyn}}}_{\substack{\text{Pullback, filtering} \\ \text{\& game conversion}}} \enspace\cdot\enspace \underbrace{\left\langle \frac{e_t}{\Delta\mathcal{W}_t} \right\rangle}_{\text{Hardware work / progress}}.
$$

> [!NOTE]
> **Explicit epistemic & parallel-channel boundary:** This factorization is a **conceptual and dimensional organizing map** of failure-obstruction and waste channels along a single series adversarial pathway (where each dimensionless factor is $`\ge 1`$ when well-defined). It is **NOT** a proven universal physical hardware lower bound, **NOT** a global sufficiency theorem, and **NOT** yet a predictive formula until its factors can be estimated independently *before* a run and tested against a falsifiable energy ordering on genuinely untouched tasks. Hardware memory hierarchy, kernel fusion, low-precision arithmetic (`BF16`/`FP8`/`FP4`), compiler scheduling, and architectural inductive bias shift physical Joules by orders of magnitude orthogonally to the mathematical laws. Furthermore, when a trainer adds a **parallel direct data-space transport channel** that can recover target modes despite a collapsed critic (see [§5.2](#52-cross-law-couplings-and-multi-law-mechanisms)), force and dynamical factors act across parallel pathways rather than as a strict series product. Accordingly, **cohort-isolated joules to sustained quality (`J-to-Q`)** with declared quality gates and hardware cohorts remains the primary empirical comparison objective.

### 4.3 Cohort-Isolated `J-to-Q`, Amortized Yield, and Per-Step Resource Accounting

Let algorithm $`A`$ execute discrete updates $`t = 1, \dots, T`$ inside an uncontended hardware cohort $`H`$ with pre-run idle baseline power $`P_{\text{idle}}(H)`$. Denote per-step total hardware energy by $`e_t`$ and dynamic active energy by $`e_t^{\text{dyn}} = \max(0,\, e_t - P_{\text{idle}}(H)\,\Delta\tau_t)`$.

1. **Finite-Horizon Energy-to-Sustained-Quality (`J-to-Q`):** Let $`\tau_{\text{first}}(Q)`$ be the first evaluation satisfying quality gate $`Q`$ and $`\tau_{\text{sust}}(Q)`$ be the first terminal sustained-pass checkpoint satisfying all consecutive stability checks:

$$
\mathcal{E}_{\text{sust}}(A, \mathcal{T}; Q, H) \enspace=\enspace \sum_{t=1}^{\tau_{\text{sust}}(Q)} e_t.
$$

2. **Suite-Amortized Yield & Wasted-Energy Fraction:** Across a benchmark suite $`\mathcal{S}`$ with passing subset $`\mathcal{S}_{\text{pass}} \subseteq \mathcal{S}`$:

$$
\mathrm{kJ/PASS}(\mathcal{S}, H) \enspace=\enspace \frac{\sum_{s \in \mathcal{S}} \mathcal{E}_s}{1000 \cdot \lvert \mathcal{S}_{\text{pass}} \rvert}, \qquad f_{\text{waste}}(\mathcal{S}, H) \enspace=\enspace \frac{\sum_{s \notin \mathcal{S}_{\text{pass}}} \mathcal{E}_s}{\sum_{s \in \mathcal{S}} \mathcal{E}_s}.
$$

3. **Per-Step Compute, AD Dispatch, Bandwidth & Sync Accounting:** Per-step physical cost decomposes into:
   - backbone forward/backward FLOPs and activation traffic;
   - mixed-derivative regularization dispatch (`RoF` vs. `RoR` vs. structural Lipschitzness — governed by the Cheap Gradient Principle: `RoR` scales as $`O(1)`$ in input dimension $`d`$ while full-basis `RoF` scales as $`O(d)`$, whereas 1-probe `RoF` avoids double-backward activation retention on compute-bound high-resolution spatial stacks);
   - optimizer state bandwidth in bytes per parameter ($`B_{\text{state}}/P`$, e.g., stateless $`0`$, single-moment $`4`$, or dual-moment $`8`$ bytes/param in FP32); and
   - synchronous host–device stalls (`syncs_per_step`) plus auxiliary pairwise-distance or probe-forward overhead.

**Mapping to Forge operational energy gates (`configs/forge/laws.json`):** Although `energy-action` is mathematically the overarching variational cost functional rather than a sibling geometric/dynamical law, leaving physical work ungraded allows order-of-magnitude energy regressions, slow convergence rates, and host–device sync stalls to pass structural gates unnoticed. The active Forge registry ([`configs/forge/laws.json`](../configs/forge/laws.json), `schema_version: 2`) therefore operationalizes `energy-action` as graded `law5` via two non-overlapping operational gates:
- **`law5_step` (Per-Step Compute, AD Dispatch & Memory-Sync Economy):** bounds state bandwidth, synchronization cadence, and architecture-matched AD/conditioning overhead.
- **`law5_action` (Finite-Horizon `J-to-Q` & Amortized Suite Yield):** grades hardware-cohort-isolated `joules_to_sustained_pass`, `kj_per_pass`, and `wasted_joule_fraction`, keeping slow rate/suffix misses explicitly distinct from structural numerical collapse.

### 4.4 The Minimum-Energy Mechanism Principle

A recurring mistake in generative modeling is treating the elimination of expensive primitives ("zero double-backprop", "zero spectral orthogonalization", "zero gradient penalty") as an end in itself. Under `energy-action`, **the goal is never to remove a mechanism blindly — it is to identify the exact mathematical function that mechanism serves under [§3](#3-modular-learning-laws), and select the minimum-energy mechanism that fulfills that function in the active regime**:
- **Critic regularization (`RoF` vs. `RoR` vs. structural Lipschitzness):** Serves (i) whitened spatial slope regularity ([`potential-force`](#32-potential-force-potential-force-and-dissipation-geometry)) and (ii) normal-bundle dissipation $`\mu_D > 0`$ when no non-dissipative game-contraction rule is active ([`symplectic-game`](#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)). On compute-bound high-resolution convolutions with $`K = 1`$, interleaved `RoF` saves substantial energy over `RoR`; on low-dimensional MLPs, low-resolution convolutions, normalization-heavy residual stacks, or multi-probe $`K \ge 4`$, exact `RoR` is the minimum-energy mechanism.
- **Spectral conditioning (polar / Kronecker vs. scalar normalization):** Rescues rotated effective-rank collapse ([`pullback-geometry`](#34-pullback-geometry-pullback-geometry-and-operator-conditioning)) without violating the Frobenius–Spectral Dilemma. Paying iterative spectral-equalization energy is necessary on collapsed deep skip-free stacks (generator or critic alike), whereas paying it on well-conditioned normalized convolutional stacks or healthy shallow critics wastes energy and injects force-field jitter.

### 4.5 Prior Literature, Operational & Falsification Criteria, and Open Questions

- **Prior Literature:** Griewank & Walther (2008, *Evaluating Derivatives*) and Pearlmutter (1994) (mixed-AD complexity & Cheap Gradient Principle); Strubell et al. (2019) (energy accounting in deep learning); Dao et al. (2022, IO-aware attention); Shazeer & Stern (2018, Adafactor sublinear optimizer state).
- **Operational Criteria:**
  - *Hardware-independent efficiency gates:* Quality gates paired with bounded normalized time-to-first-pass (`first_pass_step_fraction`), bounded optimizer state bytes per parameter, and bounded host–device synchronization count.
  - *Hardware-cohort-isolated energy gates:* Strictly within identical uncontended GPU cohorts with explicit pre-run idle baseline $`P_{\text{idle}}(H)`$, reporting total `joules_to_sustained_pass`, `joules_per_step`, and `dynamic_joules_total`; uncalibrated or contended runs report `UNCALIBRATED_COHORT` rather than fabricating a `PASS` or `FAIL`.
  - *Rate/suffix miss vs. structural collapse separation:* Report terminal margin alongside sustained-suffix margin so rate-starved near-passes remain distinct from structural failure.
  - *Prospective falsifiable prediction bar:* Preregister expected failure mode, competing hypothesis, discriminating measurement, single targeted intervention, and falsification criterion on a genuinely untouched task *before* execution.
- **Falsification Criteria:**
  - *Unnecessary:* Purely asymptotic convergence proofs or toy feasibility studies where compute, memory bandwidth, and hardware energy are explicitly out of scope.
  - *Insufficient:* Minimizing `J/step`, state bytes, or sync counts while violating the mathematical laws (yielding zero passes and infinite `J-to-Q`).
  - *Too broad:* Claiming a universal hardware lower bound independent of precision, kernel fusion, or hardware architecture; pooling Joules across heterogeneous GPUs; or equating `J/step` minimization with `J-to-Q` optimality.
  - *Effect belongs to another law:* Blaming physical efficiency for non-convergence caused by representational collapse, scale-blind slopes, non-injective observations, or unconditioned spectral/game dynamics.
- **Open Questions:**
  1. What is the empirical Pareto frontier between stateless, single-moment, and dual-moment optimizer state on large-scale natural-image energy-to-FID?
  2. How much `J-to-Q` reduction can lazy critic regularization, within-step distance caching, and kernel fusion deliver without breaking clock-free determinism?
  3. What minimal cohort-calibration protocol transfers hardware energy profiles cleanly across new accelerator generations without overfitting thresholds?

*Empirical energy decomposition & hardware-cohort measurements:* [`docs/theory-learnings.md` §4](theory-learnings.md#4-physical-energy-decomposition-and-hardware-cohort-findings).

---

## 5. Cross-Law Couplings, Scope Boundaries, and Limits of Sufficiency

### 5.1 General Deep Networks vs. Generative Transport vs. Uniquely Adversarial Scope

Decomposing dynamics into three mathematical peers clarifies which obstructions are shared with general deep learning and which are uniquely adversarial:

| Mathematical Domain | Applies to General Deep Networks? | Applies to Non-Adversarial Generative Models? | Uniquely Adversarial? |
| :--- | :---: | :---: | :---: |
| **Principles A, B & C** (`gauge-invariance`, `plug-in-bias`, `empirical-generalization`) | Yes | Yes | No (universal; Principle C triggers uniquely runaway feedback in adversarial games) |
| **`pullback-geometry`** (§3.4) | Yes (width/fan-in, spectral collapse, trust) | Yes | Secondary nuance (spatial force-field jitter $`\nabla_x D`$ & Kreiss player-imbalance) |
| **`temporal-filtering`** (§3.5) | Yes (rails, scale shifts, quantization, cold wakeups) | Yes (plus adaptive prior settling) | No |
| **`representational-chart`** (§3.1) | No | Yes (pushforward flows, VAEs, Sinkhorn OT) | No (adversary-independent) |
| **`identifiability`** (§3.3) | Partial (observation injectivity) | Yes ($`W_1/W_2`$ channels, conditional fibers, BiGAN) | Channel-specific ($`W_1`$ critic rays) |
| **`potential-force`** (§3.2) | No | No | **Yes** (critic force field $`\nabla_x D_\psi`$, normal-bundle $`\mu_D`$, & finite-$`N`$ peak generalization) |
| **`symplectic-game`** (§3.6) | Multi-objective Pareto only | Multi-objective only | **Yes** (skew-symmetric minimax $`J_F = S + A`$, Schur–Cohn ceiling, two-player balance) |
| **`energy-action`** (§4) | Yes (`J-to-Q` variational cost) | Yes | AD crossover & two-player budget coupling |

### 5.2 Cross-Law Couplings and Multi-Law Mechanisms

The modular laws are **not** hermetically sealed, orthogonal axioms. Mathematical analysis identifies **seven explicit cross-law couplings/leaks** (empirical confounders documented in [`docs/theory-learnings.md` §3.7](theory-learnings.md#37-cross-law-compensation-and-experimental-confounders)):

```mermaid
flowchart TD
    PA["Principle A: Gauge Invariance"]
    PB["Principle B: Plug-in Bias (B < inf, K < d)"]
    PC["Principle C: Empirical Generalization (N < inf, P_D >> N)"]

    ID["3.3 identifiability (Obs Injectivity, Intrinsic Metric, Cond & BiGAN Fibers)"]
    RC["3.1 representational-chart (Anisotropic Metric, 2-Sketch U-Stat, Chart Duality)"]
    PF["3.2 potential-force (Whitened Slope/Gauge, Normal Bundle N_xM, Mixed AD, Peak Gen)"]
    PG["3.4 pullback-geometry (Width/Fan-In, Kreiss Trust, Pathology-Witnessed Spectral)"]
    TF["3.5 temporal-filtering (Homogeneous Scale Memory, Cold Wakeups, Ramp vs Spike)"]
    SG["3.6 symplectic-game (Symplectic J_F, Schur-Cohn Ceiling, Two-Player Balance, Pareto)"]
    EA["4. energy-action (Overarching J-to-Q Variational Action Functional)"]

    PA -.->|"Governs symmetries across all laws"| RC & PF & ID & PG & TF
    PB -.->|"Governs finite-batch / low-rank estimators"| RC & PF & ID & PG
    PC -.->|"Governs finite-dataset P_hat_N vs P_Y generalization"| RC & PF & ID & SG

    ID -->|"Defines identifiable observation channel & intrinsic metric"| RC
    ID -->|"Feeds observation-consistent representation"| PF
    RC -->|"Leak 1: Valley support coupling & local horizon scaling"| ID
    RC -->|"Leak 2: Parallel direct data-space OT injects J_GG > 0 & masks deep-D collapse"| SG
    PF -->|"Leak 3 (CRITICAL): Equilibrium normal-bundle curvature mu_D > 0 sets J_DD"| SG
    PF -.->|"Leak 4: Mixed-AD estimator bias & logit gauge shift multi-scale coupling"| ID
    ID -->|"Leak 5: Data-space residual supplies non-magnitude settling signal"| TF
    TF -.->|"Leak 6: Innovation-responsive s_data keeps critic slope dimensionless"| PF
    PF -.->|"Leak 7: Memorizing D (r_v -> 1) stalls G on P_Y & drives runaway epoch breakout"| SG
    PG -->|"Conditions player Jacobians & bounds Kreiss transients"| SG
    TF -->|"Governs effective step rates & shock recovery"| PG & SG

    RC & PF & ID & PG & TF & SG -->|"Constrain finite-horizon physical work"| EA
```

Two practical consequences follow directly from these couplings:
- **Cross-law compensation:** A strong mechanism at one level (such as a parallel direct data-space optimal-transport channel) can mask catastrophic collapse at another level (such as a spectrally collapsed critic or near-zero high-resolution normal-bundle dissipation), creating severe experimental confounders unless tested under isolated pure-adversarial controls.
- **Multi-law mechanisms:** Single engineering mechanisms routinely serve multiple laws simultaneously — scale-equivariant zero-centered spatial gradient penalties serve `potential-force` (slope regularity and normal-bundle $`\mu_D > 0`$) and `symplectic-game` (rotational dissipation); adaptive prototype or discrete-atomic transport couplings affect `representational-chart` (chart economy), `identifiability` (non-local valley coupling), and `temporal-filtering` (data-space settling). Confusing a multi-law mechanism with a single law is a primary source of false theoretical attribution.

### 5.3 What Additional Assumptions Would Be Required for Sufficiency?

We explicitly **do NOT claim or manufacture a sufficiency theorem**. Even when every law in [§3](#3-modular-learning-laws) is satisfied operationally, global convergence of nonlinear adversarial neural training remains unproved. Bridging from isolated mathematical obstructions and local stability to global sufficiency would additionally require at least:
1. **Global non-convex optimization geometry:** Absence of spurious local Nash equilibria, saddle traps, and mode-permutation deadlocks in deep non-convex parameterizations $`(G_\theta, D_\psi)`$.
2. **Non-asymptotic finite-sample statistical consistency under learned features:** Quantitative guarantees ensuring learned feature metrics $`\phi_\psi`$ remain injective without collapsing onto discriminative shortcuts while achieving intrinsic $`O(n^{-1/d_{\text{int}}})`$ convergence rates.
3. **Coupled nonlinear contraction across interacting components:** A joint Lyapunov or monotone-operator proof encompassing simultaneous adaptive anisotropic prior updates $`(C_k, w_k, \Sigma_k, \psi_k)`$, non-smooth piecewise-linear neural networks, finite-sample stochastic variance, and iterative nonlinear trust control.
4. **Guaranteed probe support coverage:** Ruling out rare-mode blindness and $`\ker(J_{\text{probe}})`$ out-of-distribution blind spots throughout training.

---

## 6. Companion Empirical Record and Registry Links

- **[`docs/theory-learnings.md`](theory-learnings.md)** — Complete empirical companion: epistemic governance caveats, falsified/narrowed claims ledger, controlled audit verification (`P0`–`P10`), concrete recipe failure postmortems, nine-category hardware energy decomposition, and companion report index.
- **[`configs/forge/laws.json`](../configs/forge/laws.json)** — Active machine-readable Forge laws registry (`schema_version: 2`, 5 operational groupings, 17 sub-laws, 3 cross-cutting principles, `energy_policy`, and `legacy_aliases`).
- **[`RESEARCH_GLOSSARY.md`](../RESEARCH_GLOSSARY.md)** — Canonical terminology and ownership boundaries.
- **[`docs/api.md`](api.md#recipes-and-defaults)** — Public API reference and recipe contracts.
