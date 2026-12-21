<!-- Generated Forge family report -->

# K3P without training output noise

[← Family leaderboard](../technique-inventory.md) · [Capabilities by question](../capabilities/README.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `k3p-no-output-noise-diagnostic` |
| Distinct full-suite outcomes | **0 PASS** · **1 FAIL** · 85 not measured (of 86 distinct tests; fixed list `technique-inventory-full-suite-2026-12-21`) |
| Counted view requirements | Tier 1: 0/34 (32 not run) · Tier 2: 0/72 (72 not run) · Tier 3: 0/7 (7 not run) · Tier 4: 0/0 · Total: 0/113 (111 not run) |
| DCGAN r256 speed | unknown |
| Screening status | Measured (1 fail) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [structural-ablation](../technique-inventory.md#tag-structural-ablation) |

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [structural-ablation](../technique-inventory.md#tag-structural-ablation)

## Technique overview

Despite its broad historical family label, this variant removes only additive noise on generated outputs in the discriminator and generator training objectives. It retains critic-input noise and any noise intrinsic to the task's prior. The critic penalty, optimizer controls and learning-rate schedules remain. Clean public sampling was already separate from noisy training.

<a name="how-it-addresses-laws"></a>

## How K3P without training output noise addresses the current laws

> *"We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Working theory of adversarial learning](../../../docs/theory-laws.md).

These mechanisms describe the recipe's design. Check the test results to see where it worked.

| Law | Mechanism coverage | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) | No mechanism described | No multimodal prototype atlas or prior regularizer (K3P structural ablation) |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | Partial mechanism | Inherited K3P LR-coupled phased critic penalty + EMA anchor (RoR) |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | No mechanism described | Paired relativistic scalar critic only |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies) | Partial mechanism | K3P beta1=0 Adam wrappers + spike guard + split cosine LR (k3p-no-training-noise) |

<a name="mechanism-law1"></a>

### Law 1 — Representational & Chart Economy (No mechanism described)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

- **Mechanism:** No multimodal prototype atlas or prior regularizer (K3P structural ablation)
- **How it works:** Relies on the task-declared prior without adaptive prototype charts or pullback isometry.
- **Known limits:** Separated multimodal supports incur continuous-pushforward stretching and ghost mass.

<a name="mechanism-law2"></a>

### Law 2 — Potential Force & Dissipation Geometry (Partial mechanism)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

- **Mechanism:** Inherited K3P LR-coupled phased critic penalty + EMA anchor (RoR)
- **How it works:** Retains K3P's LR-coupled handover between early RMS R1/fake-cap and late L2 caps plus EMA critic anchor via exact RoR.
- **Known limits:** Requires LR schedule decay for handover, lacks a zero-mean logit gauge, and incurs exact-RoR cost.

<a name="mechanism-law3"></a>

### Law 3 — Observation, Metric & Fiber Identifiability (No mechanism described)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

- **Mechanism:** Paired relativistic scalar critic only
- **How it works:** Lacks multi-scale OT horizons, orphan macro-transport, and conditional fiber deconfounding.
- **Known limits:** Cannot identify heteroscedastic widths, beyond-horizon orphans, or conditional fiber variance.

<a name="mechanism-law4"></a>

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Partial mechanism)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

- **Mechanism:** K3P beta1=0 Adam wrappers + spike guard + split cosine LR (k3p-no-training-noise)
- **How it works:** Retains K3P Adam, spike guard, A2 damping, and cosine LR while removing additive generator-output noise.
- **Known limits:** Clock-dependent schedules; ordinary Adam lacks spectral conditioning (4.2), pushforward trust (4.1/4.3), and scale-free settling (4.4).

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior, $x$ a real batch, $z\sim P$ a latent batch and $y$ the generated batch, including any declared output noise. $C$ is the critic actually evaluated: $C=D$ without input noise; otherwise every forward evaluates $`D(u+\epsilon_{\mathrm{in}})`$ with a fresh draw. $\mathbb E$ means a sample mean, $\lVert\cdot\rVert_2$ is the Euclidean norm, $`(a)_+=\max(a,0)`$ and $\mathrm{softplus}(a)=\log(1+e^a)$. The scalar sketch detaches $y$ during the critic update and resamples differentiable $y$ after that update; joint and auxiliary hosts retain task-owned objectives. $g_r=\nabla_x C(x)$ and $g_f=\nabla_y C(y)$ are per-sample input gradients; $d$ counts critic-input coordinates. $\lambda$ is penalty strength and $\kappa$ the cap threshold. $\bar C$ evaluates the critic parameter EMA with the same fresh-input-noise law as $C$. $A$ is the early RMS-scaled penalty, $`B_{\mathrm{cap}}`$ the late L2 cap term and $`P_{\mathrm{anchor}}`$ the dimension-normalized gradient proximity. $w$ is the configured anchor weight. $r$ is last applied critic LR divided by its largest recorded LR; $f$ is the resolved network LR floor fraction; $s$ is the early-penalty weight. $h_i$ is latent row $i$'s current gradient, $h_i^{\mathrm{prev}}$ its last observed gradient, $\rho_i$ the A2 response multiplier and $\Delta z_i$ the corresponding row update. $\mathrm{cos}$ denotes the implementation's bounded cosine similarity, including its handling of zero-length history. Generated-output training noise is zero in this ablation; scheduled critic-input noise and task-prior sampling noise remain.

**Default paired adversarial loss**

$$
\begin{aligned}\ell_D&=\mathbb E\left[\mathrm{softplus}(C(y)-C(x))\right],\\\ell_G&=\mathbb E\left[\mathrm{softplus}(C(x)-C(y))\right].\end{aligned}
$$

These scalar losses are minimized. The critic objective is $\ell_D+R$; the generator adds only its declared auxiliary objectives. Critic fakes are detached, and generator fakes and both scores are recomputed after the critic step. $C$ includes any declared fresh input noise.

**Early, capped and anchor terms**

$$
\begin{aligned} A&=\mathbb E\left[\frac{\lVert g_r\rVert_2^2}{d}\right]+\mathbb E\left[\left(\frac{\lVert g_f\rVert_2}{\sqrt d}-\kappa\right)_+^2\right],\\ B_{\mathrm{cap}}&=\mathbb E\left[(\lVert g_r\rVert_2-\kappa)_+^2\right]+\mathbb E\left[(\lVert g_f\rVert_2-\kappa)_+^2\right],\\ P_{\mathrm{anchor}}&=\mathbb E\left[\frac{\lVert g_r-\nabla_x\bar C(x)\rVert_2^2}{d}\right].\end{aligned}
$$

$A$ uses RMS input-gradient units; $`B_{\mathrm{cap}}`$ uses unnormalized L2 caps. When the anchor first starts, copy the live critic and set $`P_{\mathrm{anchor}}=0`$ for that call. Subsequent calls evaluate its EMA; its fresh input-noise draws follow the same law as the live critic.

**K3P learning-rate handover**

$$
\begin{aligned}s&=\frac{\max\left(0,\min(1,2r)-2f\right)}{1-2f},\\R_{\mathrm{K3P}}&=\frac{\lambda}{2}\left[sA+(1-s)\left(B_{\mathrm{cap}}+wP_{\mathrm{anchor}}\right)\right].\end{aligned}
$$

Before the first critic step, $s=1$. At $s=1$ evaluate $A$ alone; start the anchor only when $`s<1`$. Constant critic LR keeps the early term active. Lazy cadence $k$ applies $`kR_{\mathrm{K3P}}`$ every $`k`$th scheduled call and zero otherwise.

**A2 sparse-row response**

$$
\begin{aligned}\rho_i&=\begin{cases}0.75+0.25\mathrm{cos}(h_i,h_i^{\mathrm{prev}}),&\text{with row history},\\1,&\text{without row history},\end{cases}\\\Delta z_i^{\mathrm{A2}}&=\rho_i\Delta z_i^{\mathrm{Adam}}.\end{aligned}
$$

A2 acts only on an eligible row-local table with existing Adam state, some zero-gradient rows, and cumulative observed-row fraction below the configured cutoff (baseline $0.5$). Then $\rho_i\in[0.5,1]$. Adam still accumulates the raw gradient second moment; unsupported or ineligible hosts keep their ordinary response.

## Simplified pseudocode

```text
Start from the K3P recipe and apply: generated_output_noise_std = 0
For each training iteration:
  Set G/D learning rates from their network schedule; set prior rate from its full-budget schedule.
  Draw real x and latent z from the task; fake = stop_gradient(G(z)) for the critic update.
  Evaluate D through the scheduled input-noise wrapper (fresh noise per forward); do not add generated-output noise.
  Compute the paired critic adversarial loss shown above.
  g_r = gradient of D(x) with respect to x; g_f = gradient of D(fake) with respect to fake.
  Compute the early RMS-scaled real-gradient/fake-cap term A shown above.
  r = last applied critic LR / largest applied critic LR; f = network LR floor.
  Compute the early-penalty blend weight from the applied critic LR ratio and network floor; use s=1 before the first critic step.
  If s < 1 first occurs, copy D into D_bar and set proximal_term = 0; subsequently use
    Measure dimension-normalized real-gradient proximity and multiply by the configured anchor weight.
  Combine the late real/fake cap term with the active proximal term.
  Every k-th scheduled penalty call, add k times the blended penalty; add zero on other calls (default k=1).
  Backpropagate L_D; after warmup, scale each critic gradient tensor down if its RMS exceeds
    guard_ratio * RMS expected from Adam's bias-corrected second moment; take the critic Adam step.
  Once the anchor has started, update its declared critic parameter EMA after each critic step.
  Resample latent input and recompute differentiable fake and critic scores using the updated D; retain declared training noise.
  Compute the paired generator adversarial loss from the updated critic; backpropagate through G and learned prior with D fixed.
  If some latent rows have zero gradient, the cumulative observed-row fraction is below max_rate, and Adam history exists:
    Scale observed-row Adam responses using the A2 cosine-agreement rule; leave rows without history unchanged.
  Otherwise leave the latent-row Adam response unchanged.
  Retain any host-eligible direct-particle response gain; update G and prior.
  Maintain any configured moving averages; score with the task's declared weights and sampling law.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Paired relativistic logistic by default: critic $\mathbb E[\mathrm{softplus}(C(y)-C(x))]$; generator reverses that score difference. Task-owned joint or reconstruction terms remain separate. |
| Optimizer | Inherited K3P Adam wrappers for critic and generator/prior, with recipe-specific moments and per-role rates. This ablation does not switch to native Adam without interventions. |
| Learning rates and annealing | Inherited scheduled training. $G$ and $D$ use the network cosine schedule, capped at a configured horizon; the learned prior uses its full-budget cosine schedule. In the public baseline, rates hold through $`60\%`$ of their horizon before decaying to their floors. Resolved recorded configurations own exact rates and horizons. |
| Parameter-gradient clipping | Adaptive per-tensor critic gradient scaling remains via the spike guard; it is clipping-like and uses Adam second-moment history rather than a fixed global norm threshold. No generic global gradient-norm clipping is added by this candidate. Input-gradient penalties regularize the objective separately. |
| Critic penalties and anchors | Enabled: learning-rate-dependent K3P blend of early real-gradient regularization/fake caps and late real/fake caps plus a critic-gradient anchor. With lazy cadence k, apply k times this penalty every k-th call and zero otherwise; default k=$`1`$. |
| Damping and update guards | A2 acts only on eligible sparse latent rows: responses are scaled within $[0.5,1]$ according to consecutive gradient agreement, while Adam's second moment still tracks the raw gradient. The critic spike guard remains. Direct sample-particle gain is a separate inherited, host-dependent mechanism; it does not automatically apply to every learned prior. A2 activates only when some rows have zero gradient, the cumulative observed-row fraction is below the configured max_rate (baseline $0.5$), and Adam state exists; missing row history gives scale $1$. |
| Training and sampling noise | Generated-output training noise is disabled. Scheduled critic-input noise remains; task-declared learned-MoG kernel noise also remains. Clean and noisy evaluation are separate cohorts. Critic-input noise is independently drawn on each forward of the wrapped critic, including gradient-penalty evaluation. |
| Parameter averaging and serving | The critic anchor and optional generator/prior moving averages remain. Live clean scoring stays separate from averaging and from any separately declared noisy evaluation. |

## Configuration differences

- The candidate makes one named mechanism removal; it does not replace task priors, initialization, training budgets, or numerical criteria.
- Settings above describe the declared ablation and public K3P baseline. Each recorded result retains its executed recipe/source; current implementation descriptions do not requalify historical measurements.
- Penalty laziness, exact noise magnitudes, role-specific rates, moment settings, and host-eligible controls must be read from the selected configuration bindings rather than assumed to be identical across tasks.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [configs/forge/ideas/k3p-no-output-noise-diagnostic.json](../../../configs/forge/ideas/k3p-no-output-noise-diagnostic.json)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [particlegan/k3p.py](../../../particlegan/k3p.py)
- [particlegan/grad_regularizers.py](../../../particlegan/grad_regularizers.py)
- [particlegan/gan_loss.py](../../../particlegan/gan_loss.py)
- [particlegan/training.py](../../../particlegan/training.py)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

**Historical cohort navigation.** This original recipe/prior row is retained for existing links. [Current GAN v3 solution family](release07-gan-v3.md) uses one whole selected configuration and task-declared priors; these historical cells are not pooled into it.

<a name="cohort-cuda-c195899a64af"></a>

## CUDA results

Runtime: **cuda**. Selected configuration: [k3p-no-output-noise-diagnostic](../../../configs/forge/ideas/k3p-no-output-noise-diagnostic.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 28, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `d276c5a7344fab6ec5de7b314d3982af5b0ef8027c8b89c01376ae366844a9cb`. Candidate revision: `df841678e66285b5d3241bb39a1c0e47dc02c1e6c774b5db588c2110f6cb5c43`. Runtime cohort: `6a1d5fd17804976bb70758f193642ec04824dc5e3c62581b802e5caf82995434`.

[Frozen numerical evidence](../technique-evidence/83f549889bf36b44bda98c8fe4c0f1600ef0cdd1d12c529f9e480ffcfdc93512.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Preserve the exact archived revision-7 measurement and its original policy qualification; no current-policy measurement or default-adoption credit.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous) | [0/5 (4 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) | [0/2 (2 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-4) | [0/18 (17 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous) | — |
| [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability) | [0/17 (16 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | [0/28 (28 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | [0/3 (3 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | [0/48 (47 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability) | [0/38 (38 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-held) |
| [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) | [0/1 (1 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-4) | [0/16 (16 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison) | — |
| [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) | [0/1 (1 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-4) | [0/16 (16 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer) | — |
| [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-4) | [0/15 (15 not run)](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-c195899a64af-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_cond_diversity) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_tensor_reshape_and_op_parity) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_transformer_margin_saturation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | FAIL | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | changed since run |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm 3D [B,16,8] (128D > 64) equilibrium-settling probe comparing 4-class discrete, multi-token int64[B,8] discrete, and unconditional arms to isolate sustain_conditioned_equilibrium_settling (Law 4.2). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired mixed continuous + discrete 3D [B,3,4] probe (K=256 vs identical-FLOP K=2 at B=128) with deterministic ATen dispatch-scaling ratios isolating minimize_per_step_compute_and_memory_overhead (Law 5.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired below-vs-above-1024D 1D-RoPE Sequence Transformer probe ([B=64,48,8] 384D vs [B=64,48,24] 1152D) with batch-normalized critic forward accounting and stateless exact-RoR fidelity isolating minimize_per_step_compute_and_memory_overhead. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Small-stratum (dim <= 64, K=16, B=64, mean n_c=4) 3D [B,4,6] discrete conditional bimodal dispersion probe isolating preserve_high_cardinality_discrete_conditional_diversity against diagonal-leakage repulsion collapse (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired sparse high-D discrete-conditioned one-hot revival probe (3D [B,36,128] 4608D {0,1} and flat [B,1152] {-1,+1} exceeding transport dim caps) isolating prevent_sparse_highd_critic_collapse (Law 2.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound mini-ParticleLLM 3D [B,32,16] (512D, R=22.6) zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] conditioning combining shape parity, discrete diversity, unsaturated margins, sparse revival, settling, and probe economy. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting 3D sequence-Transformer regimes alongside every counted tier. |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

<a name="cohort-cuda-c195899a64af-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-c195899a64af-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-c195899a64af-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-c195899a64af-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-c195899a64af-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | diagnostic | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | diagnostic | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-c195899a64af-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-c195899a64af-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | FAIL | changed since run |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-coupled_player_balance"></a>

## coupled_player_balance

**coupled_player_balance — revision 1**. [View declaration](../../../configs/forge/views/coupled_player_balance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two fixed hostile architectures and an early training horizon. Threshold calibration and cross-task transfer remain open.

<a name="cohort-cuda-c195899a64af-coupled_player_balance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [two_player_balance_windows](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-coupled_player_balance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-coupled_player_balance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-coupled_player_balance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-cpu_step_resources"></a>

## cpu_step_resources

**cpu_step_resources — revision 1**. [View declaration](../../../configs/forge/views/cpu_step_resources.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-cpu_step_resources-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cpu_update_overhead](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-cpu_step_resources-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-cpu_step_resources-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-cpu_step_resources-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 28**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **17 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 20 / 0 / 14**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (21 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | FAIL | changed since run |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_tensor_reshape_and_op_parity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_cond_diversity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_transformer_margin_saturation) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (49 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_sparse_critic_revival) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_thermal_settling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_seq_probe_efficiency) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_small_strata_dispersion) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_mixed_cond_stratum_scaling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-seq3d_bytegan_transformer_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-encoder_posterior_odds"></a>

## encoder_posterior_odds

**encoder_posterior_odds — revision 1**. [View declaration](../../../configs/forge/views/encoder_posterior_odds.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-encoder_posterior_odds-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_encoder_posterior_odds](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-encoder_posterior_odds-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-encoder_posterior_odds-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-encoder_posterior_odds-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | FAIL | changed since run |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-functional_trust_diagnostic"></a>

## functional_trust_diagnostic

**functional_trust_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/functional_trust_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [functional_trust_trajectory](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-global_minima_stretch"></a>

## global_minima_stretch

**global_minima_stretch — revision 1**. [View declaration](../../../configs/forge/views/global_minima_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two global-minima stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-c195899a64af-global_minima_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-global_minima_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-global_minima_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-global_minima_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-grid25_energy_diagnostic"></a>

## grid25_energy_diagnostic

**grid25_energy_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/grid25_energy_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [grid25_energy_to_quality](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic"></a>

## matched_codebook_noise_diagnostic

**matched_codebook_noise_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/matched_codebook_noise_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two matched observation-noise endpoints supply diagnostic evidence for this geometry, recipe and budget.

<a name="cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [matched_hex_codebook_noise](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-mixed_derivative_fidelity"></a>

## mixed_derivative_fidelity

**mixed_derivative_fidelity — revision 1**. [View declaration](../../../configs/forge/views/mixed_derivative_fidelity.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [mixed_derivative_r1r2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-operator_realization_diagnostic"></a>

## operator_realization_diagnostic

**operator_realization_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/operator_realization_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [operator_parity_residual_rmsnorm_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_arc_diagnostic"></a>

## paired_arc_diagnostic

**paired_arc_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/paired_arc_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The paired arc study measures one geometry and budget; adoption requires independent references and calibration.

<a name="cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_paired_arc](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_scale_critic"></a>

## paired_scale_critic

**paired_scale_critic — revision 1**. [View declaration](../../../configs/forge/views/paired_scale_critic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-paired_scale_critic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_paired_scale_critic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-paired_scale_critic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_scale_critic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-paired_scale_critic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-pareto_conflict"></a>

## pareto_conflict

**pareto_conflict — revision 1**. [View declaration](../../../configs/forge/views/pareto_conflict.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-pareto_conflict-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_pareto_conflict](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-pareto_conflict-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-pareto_conflict-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-pareto_conflict-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | diagnostic | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-rotated_critic_diagnostic"></a>

## rotated_critic_diagnostic

**rotated_critic_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/rotated_critic_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The experiment addresses one intervention, layer and training budget. Independent calibration and transfer are open.

<a name="cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [rotated_critic_mode_recovery](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-sequence_3d_coverage_rev28"></a>

## sequence_3d_coverage_rev28

**sequence_3d_coverage_rev28 — revision 1**. [View declaration](../../../configs/forge/views/sequence_3d_coverage_rev28.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 9-task 3D-sequence diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (9 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_tensor_reshape_and_op_parity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_cond_diversity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_transformer_margin_saturation) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_sparse_critic_revival) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_discrete_thermal_settling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_seq_probe_efficiency) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_small_strata_dispersion) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_3d_mixed_cond_stratum_scaling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-seq3d_bytegan_transformer_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-slider_coverage_rev27"></a>

## slider_coverage_rev27

**slider_coverage_rev27 — revision 1**. [View declaration](../../../configs/forge/views/slider_coverage_rev27.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 7-task slider-coverage diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (7 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-slider_coverage_rev27-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-slider_coverage_rev27-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-slider_coverage_rev27-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | FAIL | changed since run |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-c195899a64af-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-c195899a64af-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-c195899a64af-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-c195899a64af-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ae_ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.2 |
| final_normalized_mean | <= 0.45 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.65 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.8 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.65 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.8 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| feature_fid | <= 55 |
| pixel_diversity_ratio | >= 0.7 |
| pixel_diversity_ratio | <= 1.3 |
| class_coverage | >= 0.9 |
| class_mass_tv | <= 0.25 |
| spectral_l1 | <= 0.04 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |
| recon_valid_exact_bytes | == 256 |
| recon_rms_bit_error | <= 0.12 |
| encoder_particle_bijection_bytes | == 256 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 6000 updates; timeout 900 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_discrete_cond_diversity"></a>

### cap_3d_discrete_cond_diversity

**cap_3d_discrete_cond_diversity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json) · [Experiment page](../experiments/cap_3d_discrete_cond_diversity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hc_cond_template_cos | >= 0.9 |
| hc_cond_mode_hq | >= 0.85 |
| hc_cond_z_diversity_ratio | >= 0.65 |
| hc_cond_sign_balance | >= 0.3 |
| hc_critic_slope_med | >= 0.01 |
| lc_cond_mode_hq | >= 0.85 |
| lc_cond_z_diversity_ratio | >= 0.65 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_discrete_thermal_settling"></a>

### cap_3d_discrete_thermal_settling

**cap_3d_discrete_thermal_settling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json) · [Experiment page](../experiments/cap_3d_discrete_thermal_settling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| lc_mean_err | <= 0.1 |
| lc_cov_err | <= 0.25 |
| lc_late_mean_ptp | <= 0.05 |
| lc_late_step_jitter_rms | <= 0.012 |
| mt_mean_err | <= 0.1 |
| mt_cov_err | <= 0.25 |
| mt_late_mean_ptp | <= 0.05 |
| mt_late_step_jitter_rms | <= 0.012 |
| uc_mean_err | <= 0.1 |
| uc_cov_err | <= 0.25 |
| uc_late_mean_ptp | <= 0.05 |
| uc_late_step_jitter_rms | <= 0.012 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.4); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_mixed_cond_stratum_scaling"></a>

### cap_3d_mixed_cond_stratum_scaling

**cap_3d_mixed_cond_stratum_scaling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json) · [Experiment page](../experiments/cap_3d_mixed_cond_stratum_scaling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| high_k_cont_r2 | >= 0.75 |
| high_k_disc_cos | >= 0.85 |
| high_k_amp_ratio | >= 0.75 |
| high_k_amp_ratio | <= 1.25 |
| low_k_cont_r2 | >= 0.75 |
| low_k_disc_cos | >= 0.85 |
| high_k_late_to_early_op_ratio | <= 1.5 |
| high_k_over_low_k_op_ratio | <= 1.75 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 280 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_seq_probe_efficiency"></a>

### cap_3d_seq_probe_efficiency

**cap_3d_seq_probe_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_seq_probe_efficiency.json) · [Experiment page](../experiments/cap_3d_seq_probe_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| a_modes | == 4 |
| a_seq_hq | >= 0.85 |
| a_mass_tv | <= 0.15 |
| b_modes | == 4 |
| b_seq_hq | >= 0.85 |
| a_penalty_grad_cos_ror | >= 0.88 |
| a_penalty_grad_norm_ratio | >= 0.5 |
| a_penalty_grad_norm_ratio | <= 2 |
| a_d_forwards_per_step | <= 8.5 |
| cliff_d_forward_ratio | <= 1.25 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_small_strata_dispersion"></a>

### cap_3d_small_strata_dispersion

**cap_3d_small_strata_dispersion: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_small_strata_dispersion.json) · [Experiment page](../experiments/cap_3d_small_strata_dispersion.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_mean_cos | >= 0.9 |
| cond_amp_ratio | >= 0.8 |
| cond_amp_ratio | <= 1.2 |
| cond_z_diversity_ratio | >= 0.7 |
| cond_pairwise_div_ratio | >= 0.75 |
| cond_pairwise_div_ratio | <= 1.25 |
| cond_sign_balance | >= 0.3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_sparse_critic_revival"></a>

### cap_3d_sparse_critic_revival

**cap_3d_sparse_critic_revival: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_sparse_critic_revival.json) · [Experiment page](../experiments/cap_3d_sparse_critic_revival.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| s01_token_peak_acc | >= 0.8 |
| s01_active_peak_height | >= 0.65 |
| s01_cond_pattern_acc | >= 0.85 |
| s01_critic_whitened_slope_med | >= 0.01 |
| pm1_token_peak_acc | >= 0.8 |
| pm1_active_peak_height | >= 0.5 |
| pm1_cond_pattern_acc | >= 0.85 |
| pm1_critic_whitened_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1400 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.2); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_tensor_reshape_and_op_parity"></a>

### cap_3d_tensor_reshape_and_op_parity

**cap_3d_tensor_reshape_and_op_parity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_tensor_reshape_and_op_parity.json) · [Experiment page](../experiments/cap_3d_tensor_reshape_and_op_parity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| seq3d_modes | == 16 |
| seq3d_hq | >= 0.85 |
| seq3d_sw1 | <= 0.12 |
| flat2d_modes | == 16 |
| flat2d_hq | >= 0.85 |
| flat2d_sw1 | <= 0.12 |
| sw1_abs_diff | <= 0.025 |
| critic_slope_parity_log2 | <= 0.5 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_3d_transformer_margin_saturation"></a>

### cap_3d_transformer_margin_saturation

**cap_3d_transformer_margin_saturation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_transformer_margin_saturation.json) · [Experiment page](../experiments/cap_3d_transformer_margin_saturation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hr_modes | == 16 |
| hr_seq_hq | >= 0.85 |
| hr_mass_tv | <= 0.15 |
| hr_margin_p95 | <= 6 |
| hr_logit_sat_frac | <= 0.15 |
| hr_whitened_slope_med | >= 0.05 |
| hr_whitened_slope_p95 | <= 8 |
| hr_logit_gauge_abs | <= 1.5 |
| ur_modes | == 16 |
| ur_seq_hq | >= 0.85 |
| ur_whitened_slope_med | >= 0.05 |
| scale_pair_margin_ratio | <= 3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| direct_rel_delta_l2_err | <= 0.2 |
| direct_delta_cos | >= 0.96 |
| direct_min_step_scale_while_err_ge_0_50 | >= 0.5 |
| direct_critic_slope_med | >= 0.01 |
| residual_rel_delta_l2_err | <= 0.2 |
| residual_delta_cos | >= 0.96 |
| residual_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det"></a>

### cap_cond_fiber_bipolar_det

**cap_cond_fiber_bipolar_det: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json) · [Experiment page](../experiments/cap_cond_fiber_bipolar_det.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| const_spurious_z_spread_ratio | <= 0.1 |
| const_orth_z_spread_ratio | <= 0.08 |
| const_rel_delta_l2_err | <= 0.25 |
| const_critic_slope_med | >= 0.01 |
| nl_spurious_z_spread_ratio | <= 0.1 |
| nl_orth_z_spread_ratio | <= 0.08 |
| nl_rel_delta_l2_err | <= 0.25 |
| nl_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization"></a>

### cap_cond_finite_sample_memorization

**cap_cond_finite_sample_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json) · [Experiment page](../experiments/cap_cond_finite_sample_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_a_cond_color_corr | >= 0.7 |
| arm_a_critic_slope_med | >= 0.01 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_b_cond_color_corr | >= 0.65 |
| arm_b_critic_slope_med | >= 0.01 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_cond_color_corr | >= 0.7 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal"></a>

### cap_cond_secant_and_thermal

**cap_cond_secant_and_thermal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_secant_and_thermal.json) · [Experiment page](../experiments/cap_cond_secant_and_thermal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_mode_coverage_frac | == 1 |
| cond_hq_fraction | >= 0.85 |
| cond_mass_tv | <= 0.15 |
| cond_sw1 | <= 0.15 |
| cond_overshoot_frac | <= 0.05 |
| cond_max_delta_rel | <= 2 |
| cond_critic_slope_med | >= 0.01 |
| hook_mode_coverage_frac | == 1 |
| hook_hq_fraction | >= 0.8 |
| hook_mass_tv | <= 0.15 |
| hook_sw1 | <= 0.22 |
| hook_overshoot_frac | <= 0.05 |
| hook_max_delta_rel | <= 2 |
| hook_critic_slope_med | >= 0.01 |
| thermal_mean_err | <= 0.08 |
| thermal_cov_err | <= 0.2 |
| thermal_late_mean_ptp | <= 0.05 |
| thermal_late_step_jitter_rms | <= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.08 |
| normal_harmonic_ptp | <= 0.14 |
| manifold_coverage | >= 0.9375 |
| critic_whitened_slope_med | >= 0.005 |
| critic_whitened_slope_p99 | <= 12 |
| critic_logit_gauge_abs | <= 1.5 |
| eq_normal_grad_decay | <= 0.65 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_encoder_posterior_odds"></a>

### cap_encoder_posterior_odds

**cap_encoder_posterior_odds: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Experiment page](../experiments/cap_encoder_posterior_odds.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-encoder_posterior_odds-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| different_rows_mean_tv | <= 0.1 |
| same_row_mean_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); paired_latent_candidates_with_decoder_likelihood_and_encoder_routing; weights live; output noise clean.

[Explanation and existing training artifacts](../encoder-posterior-odds/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization"></a>

### cap_finite_sample_critic_memorization

**cap_finite_sample_critic_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank"></a>

### cap_highd_cond_fiber_bank

**cap_highd_cond_fiber_bank: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_highd_cond_fiber_bank.json) · [Experiment page](../experiments/cap_highd_cond_fiber_bank.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| hiboth_cond_mean_nmse | <= 0.15 |
| hiboth_fiber_std_ratio_err | <= 0.25 |
| hiboth_tail_cov_eig_max | <= 1.45 |
| hiboth_tail_cov_eig_min | >= 0.55 |
| hiboth_critic_slope_med | >= 0.01 |
| hidx_cond_mean_nmse | <= 0.15 |
| hidx_fiber_std_ratio_err | <= 0.25 |
| hidx_tail_cov_eig_max | <= 1.45 |
| hidx_tail_cov_eig_min | >= 0.55 |
| hidx_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-paired_scale_critic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_arm_median_scaled_slope | >= 0.05 |
| max_arm_p99_scaled_slope | <= 4 |
| p90_paired_log2_slope_error | <= 1 |
| max_abs_mean_logit | <= 0.5 |
| paired_mean_logit_gap | <= 0.25 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 96 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-scale-critic/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_pareto_conflict"></a>

### cap_pareto_conflict

**cap_pareto_conflict: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Experiment page](../experiments/cap_pareto_conflict.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-pareto_conflict-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_margin_fraction | >= 0.5 |
| min_finite_progress | >= 0.0001 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True; rng isolation = True.

Declared budget: 8 updates; timeout 60 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../pareto-conflict/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| live_mean_err | <= 0.15 |
| live_std_ratio_err | <= 0.3 |
| critic_logit_gauge_abs | <= 1.5 |
| rot_radius_ratio | <= 0.45 |
| rot_tail_ptp | <= 0.15 |
| rot_final_theta_err | <= 0.35 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization"></a>

### cap_small_batch_critic_generalization

**cap_small_batch_critic_generalization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json) · [Experiment page](../experiments/cap_small_batch_critic_generalization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| stream_b4_feature_fid | <= 45 |
| stream_b4_class_coverage | >= 0.9 |
| stream_b4_nn_gen_ratio | >= 0.85 |
| stream_b4_critic_slope_med | >= 0.01 |
| finite_b4_feature_fid | <= 45 |
| finite_b4_pixel_diversity_ratio | >= 0.75 |
| finite_b4_pixel_diversity_ratio | <= 1.25 |
| finite_b4_class_coverage | >= 0.9 |
| finite_b4_nn_gen_ratio | >= 0.85 |
| finite_b4_r_v | <= 0.45 |
| finite_b4_acc_gap | <= 0.25 |
| finite_b4_critic_slope_med | >= 0.01 |
| finite_b2_feature_fid | <= 45 |
| finite_b2_pixel_diversity_ratio | >= 0.75 |
| finite_b2_pixel_diversity_ratio | <= 1.25 |
| finite_b2_class_coverage | >= 0.9 |
| finite_b2_nn_gen_ratio | >= 0.85 |
| finite_b2_r_v | <= 0.45 |
| finite_b2_acc_gap | <= 0.25 |
| finite_b2_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 3200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| shock_modes | == 4 |
| shock_hq | >= 0.85 |
| shock_var_ratio_err | <= 0.3 |
| wakeup_modes | == 4 |
| wakeup_hq | >= 0.85 |
| wakeup_excursion_ratio | <= 3.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| classes_covered | == 4 |
| class_mass_tv | <= 0.08 |
| mean_center_err | <= 0.12 |
| min_cov_eig_ratio | >= 0.6 |
| max_cov_eig_ratio | <= 1.5 |
| overlap_density_ratio | >= 0.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 3000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · step_label changed the update or common-prefix state

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

[Compact metrics and receipt provenance](../technique-receipts/4159bc41192f4084ad6f4a1e926a93a5.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-cpu_update_overhead"></a>

### cpu_update_overhead

**cpu_update_overhead: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cpu_update_overhead.json) · [Experiment page](../experiments/cpu_update_overhead.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-cpu_step_resources-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| optimizer_cpu_ratio | <= 1 |
| dense_mm_ratio | <= 1 |
| peak_extra_bytes_per_param | <= 8.1 |
| optimizer_state_bytes_per_param | <= 8.1 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True.

Declared budget: 28 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../cpu-update-overhead/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.12 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.45 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.4 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.45 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.4 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = False.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Dependencies: five_word_joint_smoke_1800s (checkpoint).

</details>

<a name="cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = True.

Declared budget: 20001 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| mode_recall | >= 1 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| min_cov_eig_ratio | >= 0.35 |
| max_cov_eig_ratio | <= 2.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |
| saddle_bary_hq | >= 0.72 |
| noisy_atom_recall | >= 0.94 |
| noisy_mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| core_eig_min | >= 0.25 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1400 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| atom_recall | >= 0.96 |
| mass_tv | <= 0.15 |
| rms_nearest_dist | <= 0.08 |
| outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| penalty_grad_cos_ror | >= 0.9 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.06 |
| normal_harmonic_ptp | <= 0.1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1500 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_orbit_r_tail | <= 0.06 |
| normal_orbit_ptp | <= 0.12 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| canon_plane_eig_min | >= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| intrinsic_hq | >= 0.85 |
| intrinsic_core_eig_min | >= 0.3 |
| mass_tv | <= 0.14 |
| nuisance_rms_ratio | >= 0.6 |
| nuisance_rms_ratio | <= 1.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| core_scale_ratio_err | <= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.2 |
| center_shrinkage_err | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| rare_mode_recall | >= 0.45 |
| precision | >= 0.85 |
| mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_modes | == 4 |
| low_hq | >= 0.85 |
| low_sw1 | <= 0.25 |
| low_mass_tv | <= 0.15 |
| high_modes | == 4 |
| high_hq | >= 0.85 |
| high_sw1 | <= 0.25 |
| high_mass_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_scale_modes | == 4 |
| low_scale_hq | >= 0.85 |
| high_scale_modes | == 4 |
| high_scale_hq | >= 0.85 |
| scale_sw1_parity | <= 0.08 |
| nvfp4_ks | <= 0.08 |
| nvfp4_std_ratio | >= 0.85 |
| nvfp4_std_ratio | <= 1.2 |
| nvfp4_mean_err | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| peak_critic_valley_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| valley_arm_critic_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 25 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| first_pass_step_fraction | <= 0.6 |
| conv_opt_state_bytes_per_param | <= 8 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| intrinsic_hq | >= 0.85 |
| mass_tv | <= 0.14 |
| intrinsic_sw1 | <= 0.2 |
| nuisance_rms_ratio | >= 0.5 |
| nuisance_rms_ratio | <= 1.6 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-functional_trust_trajectory"></a>

### functional_trust_trajectory

**functional_trust_trajectory: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/functional_trust_trajectory.json) · [Experiment page](../experiments/functional_trust_trajectory.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| peak_impulse_gain | <= 2 |
| horizon_impulse_gain | <= 1.5 |
| peak_realized_rms | <= 0.5 |
| peak_realized_over_jvp | <= 2 |
| min_player_peak_motion | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 10 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.08); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../functional-trust/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; mechanism exercised = True; exact optimizer updates = True; optimizer roles = generator, discriminator, prior.

Declared budget: 1000 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net"></a>

### global_minima_algebraic_net

**global_minima_algebraic_net: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| algebraic_rms_err | <= 0.06 |
| algebraic_p99_err | <= 0.18 |
| input_mean_err | <= 0.12 |
| input_cov_err | <= 0.25 |
| input_sw1 | <= 0.12 |
| quadrant_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope"></a>

### global_minima_lp_polytope

**global_minima_lp_polytope: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cost_norm_rms_err | <= 0.08 |
| cost_angle_ks | <= 0.08 |
| lp_feas_violation_mean | <= 0.04 |
| lp_feas_violation_p95 | <= 0.12 |
| lp_abs_opt_gap_mean | <= 0.06 |
| lp_vertex_rms_err | <= 0.15 |
| vertices_covered | == 6 |
| vertex_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid100"></a>

### grid100

**grid100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 14000 updates; timeout 7200 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (checkpoint), clockfree_audit_measurement_v1 (gate).

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 10000 updates; timeout 5400 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency"></a>

### grid25_convergence_efficiency

**grid25_convergence_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |
| confirmation_step | <= 250 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-grid25_energy_to_quality"></a>

### grid25_energy_to_quality

**grid25_energy_to_quality: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_energy_to_quality.json) · [Experiment page](../experiments/grid25_energy_to_quality.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../grid25-energy/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-img_bars4"></a>

### img_bars4

**img_bars4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_rmse | <= 0.09 |
| interp_rmse | <= 0.1 |
| interp_peak | >= 0.78 |
| quadrant_coverage | == 4 |
| midpoint_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-interp_paired_arc"></a>

### interp_paired_arc

**interp_paired_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Experiment page](../experiments/interp_paired_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| endpoint_bins | >= 10 |
| wide_pair_count | >= 24 |
| max_paired_position_error | <= 0.16 |
| max_paired_step_error | <= 0.16 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_and_paired_latent_paths_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-arc/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_surface_mae | <= 0.08 |
| barycenter_surface_mae | <= 0.09 |
| barycenter_hq | >= 0.72 |
| xy_bins_covered | >= 12 |
| barycenter_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-matched_hex_codebook_noise"></a>

### matched_hex_codebook_noise

**matched_hex_codebook_noise: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Experiment page](../experiments/matched_hex_codebook_noise.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_finite_fraction | == 1 |
| shared_atom_recall | >= 0.96 |
| max_mass_tv | <= 0.15 |
| cross_endpoint_mass_tv | <= 0.1 |
| max_rms_nearest_dist | <= 0.08 |
| max_outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../matched-codebook-noise/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-mixed_derivative_r1r2"></a>

### mixed_derivative_r1r2

**mixed_derivative_r1r2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Experiment page](../experiments/mixed_derivative_r1r2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| gradient_cosine | >= 0.999 |
| gradient_norm_ratio | >= 0.99 |
| gradient_norm_ratio | <= 1.01 |
| relative_gradient_error | <= 0.005 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 32 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.05); training_update_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../mixed-derivative-fidelity/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |
| modes | >= 4 |
| precision | >= 0.9 |
| mass_tv | <= 0.15 |
| component_min_eigen_ratio | >= 0.1 |
| component_max_eigen_ratio | <= 4 |
| component_center_rms_sigma | <= 1 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior; exact optimizer updates = True; mechanism exercised = False.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../misgan-bispf/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.8 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 0.98 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.72 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 1.28 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| min_mass_ratio | >= 0.6 |
| hq | >= 0.82 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.16 |
| resolved_core_covariance_error | <= 0.65 |
| resolved_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1100 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-operator_parity_residual_rmsnorm_v1"></a>

### operator_parity_residual_rmsnorm_v1

**operator_parity_residual_rmsnorm_v1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Experiment page](../experiments/operator_parity_residual_rmsnorm_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| max_relative_step_error | <= 0.05 |
| generator_peak_rms_step | >= 1e-06 |
| critic_peak_rms_step | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 8 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../law4-observable-controls/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| modes | >= 16 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 16 |
| hq | >= 0.85 |
| mass_tv | <= 0.15 |
| recon_rmse | <= 0.12 |
| mode_consistency | >= 0.98 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | == 8 |
| hq | >= 0.9 |
| hq | <= 1 |

Confirmation checks: 200.
Hold updates: 1200.
Extension updates: 300.

Declared budget: 7500 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-rotated100"></a>

### rotated100

**rotated100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-rotated_critic_mode_recovery"></a>

### rotated_critic_mode_recovery

**rotated_critic_mode_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated_critic_mode_recovery.json) · [Experiment page](../experiments/rotated_critic_mode_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_weak_aligned_gain | >= 0.5 |
| max_weak_orthogonal_gain | <= 0.25 |
| min_bulk_singular_gain | >= 0.25 |
| max_bulk_singular_gain | <= 2 |
| complement_arm_difference | <= 0.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../rotated-critic/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-seq3d_bytegan_transformer_stretch"></a>

### seq3d_bytegan_transformer_stretch

**seq3d_bytegan_transformer_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/seq3d_bytegan_transformer_stretch.json) · [Experiment page](../experiments/seq3d_bytegan_transformer_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_template_cos | >= 0.88 |
| cond_mode_hq | >= 0.85 |
| cond_z_diversity_ratio | >= 0.65 |
| cond_sign_balance | >= 0.3 |
| token_bit_acc | >= 0.88 |
| margin_p95 | <= 6 |
| logit_sat_frac | <= 0.15 |
| critic_whitened_slope_med | >= 0.01 |
| late_step_jitter_rms | <= 0.02 |
| d_forwards_per_step | <= 8.5 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| combined_rel_delta_l2_err | <= 0.25 |
| combined_delta_cos | >= 0.94 |
| combined_r_v | <= 0.45 |
| combined_acc_gap | <= 0.25 |
| combined_spurious_z_spread_ratio | <= 0.1 |
| combined_orth_z_spread_ratio | <= 0.08 |
| combined_overshoot_frac | <= 0.05 |
| combined_critic_slope_med | >= 0.01 |
| combined_min_step_scale_while_err_ge_0_40 | >= 0.5 |
| ctrl_rel_delta_l2_err | <= 0.25 |
| ctrl_delta_cos | >= 0.94 |
| ctrl_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-staggered100"></a>

### staggered100

**staggered100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| init_control_modes | == 2 |
| modes | == 4 |
| mass_tv | <= 0.12 |
| hq | >= 0.92 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| modes | == 4 |
| mass_tv | <= 0.1 |
| hq | >= 0.94 |
| core_component_covariance_error | <= 0.45 |
| core_min_eigen_ratio | >= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../studies/t3-third-piece-proof.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-two_player_balance_windows"></a>

### two_player_balance_windows

**two_player_balance_windows: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/two_player_balance_windows.json) · [Experiment page](../experiments/two_player_balance_windows.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-coupled_player_balance-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_signed_work_per_update | >= 0.0001 |
| min_signed_work_share | >= 0.1 |
| min_critic_influence_fraction | >= 0.05 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; rng isolation = True.

Declared budget: 32 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../two-player-balance/README.md)

</details>

<a name="cohort-cuda-c195899a64af-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |
| min_mass_ratio | >= 0.25 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-c195899a64af-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| mean_abs_error | <= 0.005 |
| rms_error | <= 0.01 |
| p99_abs_error | <= 0.025 |
| saturated_fraction | == 0 |


Declared budget: 1000 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights unbound; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5"></a>

## CUDA results

Runtime: **cuda**. Selected configuration: [k3p-no-output-noise-diagnostic](../../../configs/forge/ideas/k3p-no-output-noise-diagnostic.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 28, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `21ec7e3f89402b5d0c77669d5fba0e36bcf4e690069cfdceab383520006c525f`. Candidate revision: `897508cbe0391de6cd90c7042c8991a15a35971dd85d1d86f2bc95754f84fbee`. Runtime cohort: `03c79722db9abe1daa6c02f9a6377f95e5b2368df608d4dc46b064be3e46eb33`.

[Frozen numerical evidence](../technique-evidence/ddde64ee936114becac42863847a51e88ec0301bad9f7f69767d0a2fbc3f3d69.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Retain the exact complete measurement under its original joint-word evaluator source binding. The current v4 evaluator contract differs; this archived evidence grants no current-measurement or default-adoption claim.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | [0/5 (4 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) | [0/2 (2 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-4) | [0/18 (17 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | — |
| [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [0/17 (16 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | [0/28 (28 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | [0/3 (3 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | [0/48 (47 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [0/38 (38 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-held) |
| [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) | [0/1 (1 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-4) | [0/16 (16 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison) | — |
| [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) | [0/1 (1 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-4) | [0/16 (16 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | — |
| [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage) | [0/4 (4 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | [0/11 (11 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-3) | [0/0](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-4) | [0/15 (15 not run)](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-0d83d78027c5-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_cond_diversity) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_tensor_reshape_and_op_parity) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_transformer_margin_saturation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | FAIL | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | changed since run |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | [clockfree_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3), [formulation_comparison](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3), [host_profile_transfer](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | [discriminator_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm 3D [B,16,8] (128D > 64) equilibrium-settling probe comparing 4-class discrete, multi-token int64[B,8] discrete, and unconditional arms to isolate sustain_conditioned_equilibrium_settling (Law 4.2). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired mixed continuous + discrete 3D [B,3,4] probe (K=256 vs identical-FLOP K=2 at B=128) with deterministic ATen dispatch-scaling ratios isolating minimize_per_step_compute_and_memory_overhead (Law 5.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired below-vs-above-1024D 1D-RoPE Sequence Transformer probe ([B=64,48,8] 384D vs [B=64,48,24] 1152D) with batch-normalized critic forward accounting and stateless exact-RoR fidelity isolating minimize_per_step_compute_and_memory_overhead. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Small-stratum (dim <= 64, K=16, B=64, mean n_c=4) 3D [B,4,6] discrete conditional bimodal dispersion probe isolating preserve_high_cardinality_discrete_conditional_diversity against diagonal-leakage repulsion collapse (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired sparse high-D discrete-conditioned one-hot revival probe (3D [B,36,128] 4608D {0,1} and flat [B,1152] {-1,+1} exceeding transport dim caps) isolating prevent_sparse_highd_critic_collapse (Law 2.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound mini-ParticleLLM 3D [B,32,16] (512D, R=22.6) zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] conditioning combining shape parity, discrete diversity, unsaturated margins, sparse revival, settling, and probe economy. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting 3D sequence-Transformer regimes alongside every counted tier. |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | diagnostic | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | diagnostic | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | FAIL | changed since run |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-coupled_player_balance"></a>

## coupled_player_balance

**coupled_player_balance — revision 1**. [View declaration](../../../configs/forge/views/coupled_player_balance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two fixed hostile architectures and an early training horizon. Threshold calibration and cross-task transfer remain open.

<a name="cohort-cuda-0d83d78027c5-coupled_player_balance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [two_player_balance_windows](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-coupled_player_balance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-coupled_player_balance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-coupled_player_balance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-cpu_step_resources"></a>

## cpu_step_resources

**cpu_step_resources — revision 1**. [View declaration](../../../configs/forge/views/cpu_step_resources.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-cpu_step_resources-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cpu_update_overhead](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-cpu_step_resources-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-cpu_step_resources-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-cpu_step_resources-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 28**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **17 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 20 / 0 / 14**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (21 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | FAIL | changed since run |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_tensor_reshape_and_op_parity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_cond_diversity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_transformer_margin_saturation) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (49 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_sparse_critic_revival) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_thermal_settling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_seq_probe_efficiency) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_small_strata_dispersion) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_mixed_cond_stratum_scaling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-seq3d_bytegan_transformer_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-encoder_posterior_odds"></a>

## encoder_posterior_odds

**encoder_posterior_odds — revision 1**. [View declaration](../../../configs/forge/views/encoder_posterior_odds.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_encoder_posterior_odds](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | FAIL | changed since run |
| [fl_law41_trust_rare1pct_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-functional_trust_diagnostic"></a>

## functional_trust_diagnostic

**functional_trust_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/functional_trust_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [functional_trust_trajectory](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-global_minima_stretch"></a>

## global_minima_stretch

**global_minima_stretch — revision 1**. [View declaration](../../../configs/forge/views/global_minima_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two global-minima stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [global_minima_algebraic_net](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-global_minima_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-global_minima_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-global_minima_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-grid25_energy_diagnostic"></a>

## grid25_energy_diagnostic

**grid25_energy_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/grid25_energy_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [grid25_energy_to_quality](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic"></a>

## matched_codebook_noise_diagnostic

**matched_codebook_noise_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/matched_codebook_noise_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two matched observation-noise endpoints supply diagnostic evidence for this geometry, recipe and budget.

<a name="cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [matched_hex_codebook_noise](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-mixed_derivative_fidelity"></a>

## mixed_derivative_fidelity

**mixed_derivative_fidelity — revision 1**. [View declaration](../../../configs/forge/views/mixed_derivative_fidelity.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [mixed_derivative_r1r2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-operator_realization_diagnostic"></a>

## operator_realization_diagnostic

**operator_realization_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/operator_realization_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [operator_parity_residual_rmsnorm_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_arc_diagnostic"></a>

## paired_arc_diagnostic

**paired_arc_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/paired_arc_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The paired arc study measures one geometry and budget; adoption requires independent references and calibration.

<a name="cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_paired_arc](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_scale_critic"></a>

## paired_scale_critic

**paired_scale_critic — revision 1**. [View declaration](../../../configs/forge/views/paired_scale_critic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-paired_scale_critic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_paired_scale_critic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-paired_scale_critic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_scale_critic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-paired_scale_critic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-pareto_conflict"></a>

## pareto_conflict

**pareto_conflict — revision 1**. [View declaration](../../../configs/forge/views/pareto_conflict.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-pareto_conflict-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_pareto_conflict](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-pareto_conflict-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-pareto_conflict-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-pareto_conflict-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | diagnostic | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [ddgan_gaussian_chain_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-rotated_critic_diagnostic"></a>

## rotated_critic_diagnostic

**rotated_critic_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/rotated_critic_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The experiment addresses one intervention, layer and training budget. Independent calibration and transfer are open.

<a name="cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [rotated_critic_mode_recovery](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28"></a>

## sequence_3d_coverage_rev28

**sequence_3d_coverage_rev28 — revision 1**. [View declaration](../../../configs/forge/views/sequence_3d_coverage_rev28.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 9-task 3D-sequence diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (9 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_tensor_reshape_and_op_parity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_tensor_reshape_and_op_parity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_cond_diversity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_transformer_margin_saturation) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_sparse_critic_revival) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_thermal_settling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_seq_probe_efficiency) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_small_strata_dispersion) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_3d_mixed_cond_stratum_scaling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-seq3d_bytegan_transformer_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-slider_coverage_rev27"></a>

## slider_coverage_rev27

**slider_coverage_rev27 — revision 1**. [View declaration](../../../configs/forge/views/slider_coverage_rev27.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 7-task slider-coverage diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (7 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | FAIL | changed since run |
| [zero_tanh_smoke](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [grid100_mlp16_10k](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-0d83d78027c5-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ae_ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.2 |
| final_normalized_mean | <= 0.45 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.65 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.8 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.65 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.8 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| feature_fid | <= 55 |
| pixel_diversity_ratio | >= 0.7 |
| pixel_diversity_ratio | <= 1.3 |
| class_coverage | >= 0.9 |
| class_mass_tv | <= 0.25 |
| spectral_l1 | <= 0.04 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |
| recon_valid_exact_bytes | == 256 |
| recon_rms_bit_error | <= 0.12 |
| encoder_particle_bijection_bytes | == 256 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 6000 updates; timeout 900 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_cond_diversity"></a>

### cap_3d_discrete_cond_diversity

**cap_3d_discrete_cond_diversity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json) · [Experiment page](../experiments/cap_3d_discrete_cond_diversity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hc_cond_template_cos | >= 0.9 |
| hc_cond_mode_hq | >= 0.85 |
| hc_cond_z_diversity_ratio | >= 0.65 |
| hc_cond_sign_balance | >= 0.3 |
| hc_critic_slope_med | >= 0.01 |
| lc_cond_mode_hq | >= 0.85 |
| lc_cond_z_diversity_ratio | >= 0.65 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_discrete_thermal_settling"></a>

### cap_3d_discrete_thermal_settling

**cap_3d_discrete_thermal_settling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json) · [Experiment page](../experiments/cap_3d_discrete_thermal_settling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| lc_mean_err | <= 0.1 |
| lc_cov_err | <= 0.25 |
| lc_late_mean_ptp | <= 0.05 |
| lc_late_step_jitter_rms | <= 0.012 |
| mt_mean_err | <= 0.1 |
| mt_cov_err | <= 0.25 |
| mt_late_mean_ptp | <= 0.05 |
| mt_late_step_jitter_rms | <= 0.012 |
| uc_mean_err | <= 0.1 |
| uc_cov_err | <= 0.25 |
| uc_late_mean_ptp | <= 0.05 |
| uc_late_step_jitter_rms | <= 0.012 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.4); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_mixed_cond_stratum_scaling"></a>

### cap_3d_mixed_cond_stratum_scaling

**cap_3d_mixed_cond_stratum_scaling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json) · [Experiment page](../experiments/cap_3d_mixed_cond_stratum_scaling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| high_k_cont_r2 | >= 0.75 |
| high_k_disc_cos | >= 0.85 |
| high_k_amp_ratio | >= 0.75 |
| high_k_amp_ratio | <= 1.25 |
| low_k_cont_r2 | >= 0.75 |
| low_k_disc_cos | >= 0.85 |
| high_k_late_to_early_op_ratio | <= 1.5 |
| high_k_over_low_k_op_ratio | <= 1.75 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 280 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_seq_probe_efficiency"></a>

### cap_3d_seq_probe_efficiency

**cap_3d_seq_probe_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_seq_probe_efficiency.json) · [Experiment page](../experiments/cap_3d_seq_probe_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| a_modes | == 4 |
| a_seq_hq | >= 0.85 |
| a_mass_tv | <= 0.15 |
| b_modes | == 4 |
| b_seq_hq | >= 0.85 |
| a_penalty_grad_cos_ror | >= 0.88 |
| a_penalty_grad_norm_ratio | >= 0.5 |
| a_penalty_grad_norm_ratio | <= 2 |
| a_d_forwards_per_step | <= 8.5 |
| cliff_d_forward_ratio | <= 1.25 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_small_strata_dispersion"></a>

### cap_3d_small_strata_dispersion

**cap_3d_small_strata_dispersion: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_small_strata_dispersion.json) · [Experiment page](../experiments/cap_3d_small_strata_dispersion.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_mean_cos | >= 0.9 |
| cond_amp_ratio | >= 0.8 |
| cond_amp_ratio | <= 1.2 |
| cond_z_diversity_ratio | >= 0.7 |
| cond_pairwise_div_ratio | >= 0.75 |
| cond_pairwise_div_ratio | <= 1.25 |
| cond_sign_balance | >= 0.3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_sparse_critic_revival"></a>

### cap_3d_sparse_critic_revival

**cap_3d_sparse_critic_revival: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_sparse_critic_revival.json) · [Experiment page](../experiments/cap_3d_sparse_critic_revival.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| s01_token_peak_acc | >= 0.8 |
| s01_active_peak_height | >= 0.65 |
| s01_cond_pattern_acc | >= 0.85 |
| s01_critic_whitened_slope_med | >= 0.01 |
| pm1_token_peak_acc | >= 0.8 |
| pm1_active_peak_height | >= 0.5 |
| pm1_cond_pattern_acc | >= 0.85 |
| pm1_critic_whitened_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1400 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.2); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_tensor_reshape_and_op_parity"></a>

### cap_3d_tensor_reshape_and_op_parity

**cap_3d_tensor_reshape_and_op_parity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_tensor_reshape_and_op_parity.json) · [Experiment page](../experiments/cap_3d_tensor_reshape_and_op_parity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| seq3d_modes | == 16 |
| seq3d_hq | >= 0.85 |
| seq3d_sw1 | <= 0.12 |
| flat2d_modes | == 16 |
| flat2d_hq | >= 0.85 |
| flat2d_sw1 | <= 0.12 |
| sw1_abs_diff | <= 0.025 |
| critic_slope_parity_log2 | <= 0.5 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_3d_transformer_margin_saturation"></a>

### cap_3d_transformer_margin_saturation

**cap_3d_transformer_margin_saturation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_transformer_margin_saturation.json) · [Experiment page](../experiments/cap_3d_transformer_margin_saturation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hr_modes | == 16 |
| hr_seq_hq | >= 0.85 |
| hr_mass_tv | <= 0.15 |
| hr_margin_p95 | <= 6 |
| hr_logit_sat_frac | <= 0.15 |
| hr_whitened_slope_med | >= 0.05 |
| hr_whitened_slope_p95 | <= 8 |
| hr_logit_gauge_abs | <= 1.5 |
| ur_modes | == 16 |
| ur_seq_hq | >= 0.85 |
| ur_whitened_slope_med | >= 0.05 |
| scale_pair_margin_ratio | <= 3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| direct_rel_delta_l2_err | <= 0.2 |
| direct_delta_cos | >= 0.96 |
| direct_min_step_scale_while_err_ge_0_50 | >= 0.5 |
| direct_critic_slope_med | >= 0.01 |
| residual_rel_delta_l2_err | <= 0.2 |
| residual_delta_cos | >= 0.96 |
| residual_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det"></a>

### cap_cond_fiber_bipolar_det

**cap_cond_fiber_bipolar_det: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json) · [Experiment page](../experiments/cap_cond_fiber_bipolar_det.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| const_spurious_z_spread_ratio | <= 0.1 |
| const_orth_z_spread_ratio | <= 0.08 |
| const_rel_delta_l2_err | <= 0.25 |
| const_critic_slope_med | >= 0.01 |
| nl_spurious_z_spread_ratio | <= 0.1 |
| nl_orth_z_spread_ratio | <= 0.08 |
| nl_rel_delta_l2_err | <= 0.25 |
| nl_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization"></a>

### cap_cond_finite_sample_memorization

**cap_cond_finite_sample_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json) · [Experiment page](../experiments/cap_cond_finite_sample_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_a_cond_color_corr | >= 0.7 |
| arm_a_critic_slope_med | >= 0.01 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_b_cond_color_corr | >= 0.65 |
| arm_b_critic_slope_med | >= 0.01 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_cond_color_corr | >= 0.7 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal"></a>

### cap_cond_secant_and_thermal

**cap_cond_secant_and_thermal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_secant_and_thermal.json) · [Experiment page](../experiments/cap_cond_secant_and_thermal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_mode_coverage_frac | == 1 |
| cond_hq_fraction | >= 0.85 |
| cond_mass_tv | <= 0.15 |
| cond_sw1 | <= 0.15 |
| cond_overshoot_frac | <= 0.05 |
| cond_max_delta_rel | <= 2 |
| cond_critic_slope_med | >= 0.01 |
| hook_mode_coverage_frac | == 1 |
| hook_hq_fraction | >= 0.8 |
| hook_mass_tv | <= 0.15 |
| hook_sw1 | <= 0.22 |
| hook_overshoot_frac | <= 0.05 |
| hook_max_delta_rel | <= 2 |
| hook_critic_slope_med | >= 0.01 |
| thermal_mean_err | <= 0.08 |
| thermal_cov_err | <= 0.2 |
| thermal_late_mean_ptp | <= 0.05 |
| thermal_late_step_jitter_rms | <= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.08 |
| normal_harmonic_ptp | <= 0.14 |
| manifold_coverage | >= 0.9375 |
| critic_whitened_slope_med | >= 0.005 |
| critic_whitened_slope_p99 | <= 12 |
| critic_logit_gauge_abs | <= 1.5 |
| eq_normal_grad_decay | <= 0.65 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_encoder_posterior_odds"></a>

### cap_encoder_posterior_odds

**cap_encoder_posterior_odds: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Experiment page](../experiments/cap_encoder_posterior_odds.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| different_rows_mean_tv | <= 0.1 |
| same_row_mean_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); paired_latent_candidates_with_decoder_likelihood_and_encoder_routing; weights live; output noise clean.

[Explanation and existing training artifacts](../encoder-posterior-odds/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization"></a>

### cap_finite_sample_critic_memorization

**cap_finite_sample_critic_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank"></a>

### cap_highd_cond_fiber_bank

**cap_highd_cond_fiber_bank: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_highd_cond_fiber_bank.json) · [Experiment page](../experiments/cap_highd_cond_fiber_bank.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| hiboth_cond_mean_nmse | <= 0.15 |
| hiboth_fiber_std_ratio_err | <= 0.25 |
| hiboth_tail_cov_eig_max | <= 1.45 |
| hiboth_tail_cov_eig_min | >= 0.55 |
| hiboth_critic_slope_med | >= 0.01 |
| hidx_cond_mean_nmse | <= 0.15 |
| hidx_fiber_std_ratio_err | <= 0.25 |
| hidx_tail_cov_eig_max | <= 1.45 |
| hidx_tail_cov_eig_min | >= 0.55 |
| hidx_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-paired_scale_critic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_arm_median_scaled_slope | >= 0.05 |
| max_arm_p99_scaled_slope | <= 4 |
| p90_paired_log2_slope_error | <= 1 |
| max_abs_mean_logit | <= 0.5 |
| paired_mean_logit_gap | <= 0.25 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 96 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-scale-critic/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_pareto_conflict"></a>

### cap_pareto_conflict

**cap_pareto_conflict: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Experiment page](../experiments/cap_pareto_conflict.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-pareto_conflict-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_margin_fraction | >= 0.5 |
| min_finite_progress | >= 0.0001 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True; rng isolation = True.

Declared budget: 8 updates; timeout 60 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../pareto-conflict/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| live_mean_err | <= 0.15 |
| live_std_ratio_err | <= 0.3 |
| critic_logit_gauge_abs | <= 1.5 |
| rot_radius_ratio | <= 0.45 |
| rot_tail_ptp | <= 0.15 |
| rot_final_theta_err | <= 0.35 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization"></a>

### cap_small_batch_critic_generalization

**cap_small_batch_critic_generalization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json) · [Experiment page](../experiments/cap_small_batch_critic_generalization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| stream_b4_feature_fid | <= 45 |
| stream_b4_class_coverage | >= 0.9 |
| stream_b4_nn_gen_ratio | >= 0.85 |
| stream_b4_critic_slope_med | >= 0.01 |
| finite_b4_feature_fid | <= 45 |
| finite_b4_pixel_diversity_ratio | >= 0.75 |
| finite_b4_pixel_diversity_ratio | <= 1.25 |
| finite_b4_class_coverage | >= 0.9 |
| finite_b4_nn_gen_ratio | >= 0.85 |
| finite_b4_r_v | <= 0.45 |
| finite_b4_acc_gap | <= 0.25 |
| finite_b4_critic_slope_med | >= 0.01 |
| finite_b2_feature_fid | <= 45 |
| finite_b2_pixel_diversity_ratio | >= 0.75 |
| finite_b2_pixel_diversity_ratio | <= 1.25 |
| finite_b2_class_coverage | >= 0.9 |
| finite_b2_nn_gen_ratio | >= 0.85 |
| finite_b2_r_v | <= 0.45 |
| finite_b2_acc_gap | <= 0.25 |
| finite_b2_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 3200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| shock_modes | == 4 |
| shock_hq | >= 0.85 |
| shock_var_ratio_err | <= 0.3 |
| wakeup_modes | == 4 |
| wakeup_hq | >= 0.85 |
| wakeup_excursion_ratio | <= 3.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| classes_covered | == 4 |
| class_mass_tv | <= 0.08 |
| mean_center_err | <= 0.12 |
| min_cov_eig_ratio | >= 0.6 |
| max_cov_eig_ratio | <= 1.5 |
| overlap_density_ratio | >= 0.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 3000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · step_label changed the update or common-prefix state

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

[Compact metrics and receipt provenance](../technique-receipts/39568145a2a24c5291060e6ab48b23a8.json)

[Actual-training GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/25f915a0f166e4f57a271f352a5c89447bd33c1a/media/forge/tier1-completion/media/k3p-no-training-noise/39568145a2a24c5291060e6ab48b23a8/clockfree_audit_measurement_v1.gif); 4 saved observations; no new optimizer updates or sampling draws.

Recorded clock parity diagnostics:

| Condition | Exact state digest equality |
| --- | --- |
| evaluation_cadence | equal |
| horizon | different |
| restart | equal |
| step_label | different |

Recorded unexplained clock dependencies: **3**.

- learning-rate annealing depends on completed steps and horizon
- input-noise annealing depends on completed steps and horizon
- critic guard releases at a fixed minimum update count

[Certified parity digests and source audit](../tier1-completion/scoped-evidence.json). These display diagnostics preserve the recorded gate FAIL.

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-cpu_update_overhead"></a>

### cpu_update_overhead

**cpu_update_overhead: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cpu_update_overhead.json) · [Experiment page](../experiments/cpu_update_overhead.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-cpu_step_resources-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| optimizer_cpu_ratio | <= 1 |
| dense_mm_ratio | <= 1 |
| peak_extra_bytes_per_param | <= 8.1 |
| optimizer_state_bytes_per_param | <= 8.1 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True.

Declared budget: 28 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../cpu-update-overhead/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.12 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.45 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.4 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.45 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.4 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = False.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Dependencies: five_word_joint_smoke_1800s (checkpoint).

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = True.

Declared budget: 20001 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| mode_recall | >= 1 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| min_cov_eig_ratio | >= 0.35 |
| max_cov_eig_ratio | <= 2.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |
| saddle_bary_hq | >= 0.72 |
| noisy_atom_recall | >= 0.94 |
| noisy_mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| core_eig_min | >= 0.25 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1400 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| atom_recall | >= 0.96 |
| mass_tv | <= 0.15 |
| rms_nearest_dist | <= 0.08 |
| outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| penalty_grad_cos_ror | >= 0.9 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.06 |
| normal_harmonic_ptp | <= 0.1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1500 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_orbit_r_tail | <= 0.06 |
| normal_orbit_ptp | <= 0.12 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| canon_plane_eig_min | >= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| intrinsic_hq | >= 0.85 |
| intrinsic_core_eig_min | >= 0.3 |
| mass_tv | <= 0.14 |
| nuisance_rms_ratio | >= 0.6 |
| nuisance_rms_ratio | <= 1.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| core_scale_ratio_err | <= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.2 |
| center_shrinkage_err | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| rare_mode_recall | >= 0.45 |
| precision | >= 0.85 |
| mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_modes | == 4 |
| low_hq | >= 0.85 |
| low_sw1 | <= 0.25 |
| low_mass_tv | <= 0.15 |
| high_modes | == 4 |
| high_hq | >= 0.85 |
| high_sw1 | <= 0.25 |
| high_mass_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_scale_modes | == 4 |
| low_scale_hq | >= 0.85 |
| high_scale_modes | == 4 |
| high_scale_hq | >= 0.85 |
| scale_sw1_parity | <= 0.08 |
| nvfp4_ks | <= 0.08 |
| nvfp4_std_ratio | >= 0.85 |
| nvfp4_std_ratio | <= 1.2 |
| nvfp4_mean_err | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| peak_critic_valley_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| valley_arm_critic_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 25 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| first_pass_step_fraction | <= 0.6 |
| conv_opt_state_bytes_per_param | <= 8 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| intrinsic_hq | >= 0.85 |
| mass_tv | <= 0.14 |
| intrinsic_sw1 | <= 0.2 |
| nuisance_rms_ratio | >= 0.5 |
| nuisance_rms_ratio | <= 1.6 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-functional_trust_trajectory"></a>

### functional_trust_trajectory

**functional_trust_trajectory: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/functional_trust_trajectory.json) · [Experiment page](../experiments/functional_trust_trajectory.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| peak_impulse_gain | <= 2 |
| horizon_impulse_gain | <= 1.5 |
| peak_realized_rms | <= 0.5 |
| peak_realized_over_jvp | <= 2 |
| min_player_peak_motion | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 10 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.08); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../functional-trust/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; mechanism exercised = True; exact optimizer updates = True; optimizer roles = generator, discriminator, prior.

Declared budget: 1000 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net"></a>

### global_minima_algebraic_net

**global_minima_algebraic_net: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| algebraic_rms_err | <= 0.06 |
| algebraic_p99_err | <= 0.18 |
| input_mean_err | <= 0.12 |
| input_cov_err | <= 0.25 |
| input_sw1 | <= 0.12 |
| quadrant_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope"></a>

### global_minima_lp_polytope

**global_minima_lp_polytope: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cost_norm_rms_err | <= 0.08 |
| cost_angle_ks | <= 0.08 |
| lp_feas_violation_mean | <= 0.04 |
| lp_feas_violation_p95 | <= 0.12 |
| lp_abs_opt_gap_mean | <= 0.06 |
| lp_vertex_rms_err | <= 0.15 |
| vertices_covered | == 6 |
| vertex_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid100"></a>

### grid100

**grid100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 14000 updates; timeout 7200 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (checkpoint), clockfree_audit_measurement_v1 (gate).

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 10000 updates; timeout 5400 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency"></a>

### grid25_convergence_efficiency

**grid25_convergence_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |
| confirmation_step | <= 250 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-grid25_energy_to_quality"></a>

### grid25_energy_to_quality

**grid25_energy_to_quality: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_energy_to_quality.json) · [Experiment page](../experiments/grid25_energy_to_quality.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../grid25-energy/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-img_bars4"></a>

### img_bars4

**img_bars4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_rmse | <= 0.09 |
| interp_rmse | <= 0.1 |
| interp_peak | >= 0.78 |
| quadrant_coverage | == 4 |
| midpoint_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-interp_paired_arc"></a>

### interp_paired_arc

**interp_paired_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Experiment page](../experiments/interp_paired_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| endpoint_bins | >= 10 |
| wide_pair_count | >= 24 |
| max_paired_position_error | <= 0.16 |
| max_paired_step_error | <= 0.16 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_and_paired_latent_paths_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-arc/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_surface_mae | <= 0.08 |
| barycenter_surface_mae | <= 0.09 |
| barycenter_hq | >= 0.72 |
| xy_bins_covered | >= 12 |
| barycenter_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-matched_hex_codebook_noise"></a>

### matched_hex_codebook_noise

**matched_hex_codebook_noise: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Experiment page](../experiments/matched_hex_codebook_noise.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_finite_fraction | == 1 |
| shared_atom_recall | >= 0.96 |
| max_mass_tv | <= 0.15 |
| cross_endpoint_mass_tv | <= 0.1 |
| max_rms_nearest_dist | <= 0.08 |
| max_outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../matched-codebook-noise/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-mixed_derivative_r1r2"></a>

### mixed_derivative_r1r2

**mixed_derivative_r1r2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Experiment page](../experiments/mixed_derivative_r1r2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| gradient_cosine | >= 0.999 |
| gradient_norm_ratio | >= 0.99 |
| gradient_norm_ratio | <= 1.01 |
| relative_gradient_error | <= 0.005 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 32 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.05); training_update_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../mixed-derivative-fidelity/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |
| modes | >= 4 |
| precision | >= 0.9 |
| mass_tv | <= 0.15 |
| component_min_eigen_ratio | >= 0.1 |
| component_max_eigen_ratio | <= 4 |
| component_center_rms_sigma | <= 1 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior; exact optimizer updates = True; mechanism exercised = False.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../misgan-bispf/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.8 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 0.98 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.72 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 1.28 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| min_mass_ratio | >= 0.6 |
| hq | >= 0.82 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.16 |
| resolved_core_covariance_error | <= 0.65 |
| resolved_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1100 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-operator_parity_residual_rmsnorm_v1"></a>

### operator_parity_residual_rmsnorm_v1

**operator_parity_residual_rmsnorm_v1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Experiment page](../experiments/operator_parity_residual_rmsnorm_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| max_relative_step_error | <= 0.05 |
| generator_peak_rms_step | >= 1e-06 |
| critic_peak_rms_step | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 8 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../law4-observable-controls/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| modes | >= 16 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 16 |
| hq | >= 0.85 |
| mass_tv | <= 0.15 |
| recon_rmse | <= 0.12 |
| mode_consistency | >= 0.98 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | == 8 |
| hq | >= 0.9 |
| hq | <= 1 |

Confirmation checks: 200.
Hold updates: 1200.
Extension updates: 300.

Declared budget: 7500 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-rotated100"></a>

### rotated100

**rotated100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-rotated_critic_mode_recovery"></a>

### rotated_critic_mode_recovery

**rotated_critic_mode_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated_critic_mode_recovery.json) · [Experiment page](../experiments/rotated_critic_mode_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_weak_aligned_gain | >= 0.5 |
| max_weak_orthogonal_gain | <= 0.25 |
| min_bulk_singular_gain | >= 0.25 |
| max_bulk_singular_gain | <= 2 |
| complement_arm_difference | <= 0.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../rotated-critic/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-seq3d_bytegan_transformer_stretch"></a>

### seq3d_bytegan_transformer_stretch

**seq3d_bytegan_transformer_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/seq3d_bytegan_transformer_stretch.json) · [Experiment page](../experiments/seq3d_bytegan_transformer_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [sequence_3d_coverage_rev28 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_template_cos | >= 0.88 |
| cond_mode_hq | >= 0.85 |
| cond_z_diversity_ratio | >= 0.65 |
| cond_sign_balance | >= 0.3 |
| token_bit_acc | >= 0.88 |
| margin_p95 | <= 6 |
| logit_sat_frac | <= 0.15 |
| critic_whitened_slope_med | >= 0.01 |
| late_step_jitter_rms | <= 0.02 |
| d_forwards_per_step | <= 8.5 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| combined_rel_delta_l2_err | <= 0.25 |
| combined_delta_cos | >= 0.94 |
| combined_r_v | <= 0.45 |
| combined_acc_gap | <= 0.25 |
| combined_spurious_z_spread_ratio | <= 0.1 |
| combined_orth_z_spread_ratio | <= 0.08 |
| combined_overshoot_frac | <= 0.05 |
| combined_critic_slope_med | >= 0.01 |
| combined_min_step_scale_while_err_ge_0_40 | >= 0.5 |
| ctrl_rel_delta_l2_err | <= 0.25 |
| ctrl_delta_cos | >= 0.94 |
| ctrl_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-staggered100"></a>

### staggered100

**staggered100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| init_control_modes | == 2 |
| modes | == 4 |
| mass_tv | <= 0.12 |
| hq | >= 0.92 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| modes | == 4 |
| mass_tv | <= 0.1 |
| hq | >= 0.94 |
| core_component_covariance_error | <= 0.45 |
| core_min_eigen_ratio | >= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../studies/t3-third-piece-proof.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-two_player_balance_windows"></a>

### two_player_balance_windows

**two_player_balance_windows: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/two_player_balance_windows.json) · [Experiment page](../experiments/two_player_balance_windows.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-coupled_player_balance-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_signed_work_per_update | >= 0.0001 |
| min_signed_work_share | >= 0.1 |
| min_critic_influence_fraction | >= 0.05 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; rng isolation = True.

Declared budget: 32 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../two-player-balance/README.md)

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |
| min_mass_ratio | >= 0.25 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](k3p-no-training-noise.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| mean_abs_error | <= 0.005 |
| rms_error | <= 0.01 |
| p99_abs_error | <= 0.025 |
| saturated_fraction | == 0 |


Declared budget: 1000 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights unbound; output noise clean.

</details>

## Historical and diagnostic evidence

Separate configurations, API variants and serving laws retain their own scopes and supply no cells above.

- [Other configurations and original evidence bindings](../technique-inventory.json)
- [Compiled experiment memory](../EXPERIMENT_MEMORY.md)

## Refresh

```sh
python reports/forge/regenerate_technique_inventory.py
```

This page is generated alongside the leaderboard. Register new source evidence before refreshing; editing a page cannot change a verdict or earn qualification.

## References

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). Base optimizer; the spike guard, A2 rule and K3P handover are repository-specific additions.
- [The relativistic discriminator: a key element missing from standard GAN](https://arxiv.org/abs/1807.00734). Paired relativistic adversarial loss.
- [Which Training Methods for GANs do actually Converge?](https://arxiv.org/abs/1801.04406). Related work on zero-centered input-gradient regularization; it is not a paper specifying the full K3P mechanism or this ablation.
