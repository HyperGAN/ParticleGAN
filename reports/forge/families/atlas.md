<!-- Generated Forge family report -->

# Atlas

[← Family leaderboard](../technique-inventory.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `atlas-particle-normal-v4` |
| Distinct full-suite outcomes | **5 PASS** · **5 FAIL** · 33 not measured (of 70 distinct tests; fixed list `technique-inventory-full-suite-2026-12-06`) |
| Counted view requirements | Tier 1: 14/28 (1 incompatible) · Tier 2: 0/72 (62 not run, 10 incompatible) · Tier 3: 0/7 (7 not run) · Tier 4: 0/0 · Total: 14/107 (69 not run, 11 incompatible) |
| DCGAN r256 speed | [265.83 ms/step](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_r256-6b6e3b67ab525b9b.json) |
| Screening status | Measured (5 fails) |
| Tags | [adaptive-training-policy](../technique-inventory.md#tag-adaptive-training-policy) · [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) |

### Quickstart

Public preset: `atlas`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

recipe = get_recipe('atlas', num_particles=256, z_dim=2, batch_size=128)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0, max_steps=1000)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adaptive-training-policy](../technique-inventory.md#tag-adaptive-training-policy) · [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions)

## Technique overview

Atlas extends E22's independent-row policy with automatic selection of a bounded critic-feature birth/death backend and a settled-state guard on surprise reopening. It retains KA2 critic regularization, adaptive per-group stationarity rates, row evidence, and state-selected serving without introducing a new adversarial loss. Selected Atlas (`atlas-particle-normal-v4`) pairs an unstandardized `particles` prior plus `NormalNoiseManipulator(sigma=0.0065)` (`birth_death_cells=256`) with clean fixed output noise (`0.0`), clock-free critic acquisition (`d_guard_ratio=0.0`, `d_guard_min_steps=0`), and a KA2 pre-anchor critic-only `LossSurprise` reopen guard.

<a name="how-it-addresses-laws"></a>

## How Atlas addresses the current laws

> *"We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Working theory of adversarial learning](../../../docs/theory-laws.md).

| Law | Status | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) | 🟡 Partial | Unstandardized ParticlePrior + NormalNoiseManipulator + automatic bounded critic-feature birth/death |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | 🟡 Partial | KA2 readiness-gated R1/fake-cap handover + moment-surprise-gated EMA critic-gradient anchor (RoR) |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | ⬜ Unaddressed | Paired relativistic scalar critic + critic-feature support turnover only |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies) | 🟡 Partial | Schedule-free stationarity LR ladders + AMSGrad (beta1=0) + RowEvidence + SettledReopenGuard + A2 |

### Law 1 — Representational & Chart Economy (Partial)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

- **Mechanism:** Unstandardized ParticlePrior + NormalNoiseManipulator + automatic bounded critic-feature birth/death
- **How it works:** Combines an unstandardized particle table and additive normal latent perturbation (`sigma=0.0065` in selected `atlas-particle-normal-v4`) with automatic selection of bounded critic-feature cell or k-NN birth/death (`birth_death_cells=256`) that clones well-supported rows over poorly supported ones.
- **Known limits:** Birth/death operates in learned critic feature space rather than a mass-conserving data-space Laguerre atlas with pullback isometry, and its policy contract restricts transfer across heterogeneous frozen or non-particle hosts.

### Law 2 — Potential Force & Dissipation Geometry (Partial)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

- **Mechanism:** KA2 readiness-gated R1/fake-cap handover + moment-surprise-gated EMA critic-gradient anchor (RoR)
- **How it works:** Regularizes critic input gradients via KA2 (`lambda=3, kappa=1`), switching from early RMS-scaled real R1 / fake cap to an equal blend with unnormalized L2 caps and an adaptive EMA critic-gradient proximity anchor once Adam second-moment readiness reaches 0.55085.
- **Known limits:** Uses exact reverse-over-reverse double-backward (high Conv2d cost), omits an explicit zero-mean logit gauge anchor, and relies on complex readiness/surprise gating.

### Law 3 — Observation, Metric & Fiber Identifiability (Unaddressed)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

- **Mechanism:** Paired relativistic scalar critic + critic-feature support turnover only
- **How it works:** Evaluates paired relativistic logistic loss without conformal multi-scale OT horizons, beyond-horizon density-ratio orphan macro-transport, or a cross-batch conditional fiber drift-variance bank.
- **Known limits:** Does not resolve static W1 ray-length ambiguity on generator-free multi-scale probes or sparse-stratum conditional reverse-diffusion chains.

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Partial)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

- **Mechanism:** Schedule-free stationarity LR ladders + AMSGrad (beta1=0) + RowEvidence + SettledReopenGuard + A2
- **How it works:** Adapts per-group learning rates via two-scale displacement tests without a total-step schedule, damps critic rate by payoff error, gates inconsistent rows with RowEvidence and A2 cosine damping, filters spurious pre-anchor reopens with `SettledReopenGuard`, and selects fast vs. block-averaged serving weights.
- **Known limits:** Uses coordinatewise Adam/AMSGrad without matrix spectral conditioning (Law 4.2) or realized generator pushforward trust (4.1/4.3); deep skip-free networks and extreme capacity-imbalanced games remain unaddressed.

## Update loop diagram

```mermaid
flowchart TD
    Policy["Law 4.4: Stationarity LR Ladder + SettledReopenGuard"] --> Draw["Draw x & z + NormalNoise (sigma=0.0065)"]
    Draw --> KA2["Law 2: KA2 Readiness-Gated Penalty + EMA Anchor (RoR)"]
    KA2 --> StepD["Law 4: KA2 AMSGrad D Step + Payoff Damping"]
    StepD --> ReGen["Resample z, Recompute y = G(z)"]
    ReGen --> Evid["Law 4: A2 Sparse-Row Damping + RowEvidence Hot-Row Gate"]
    Evid --> StepG["K3P AMSGrad G & P Step + Block Serving Average"]
    StepG --> BD["Law 1: Auto Feature-Cell / kNN Birth-Death Turnover"]
    BD --> Policy
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior, $x$ a real batch, $z\sim P$ a latent batch and $y$ the generated batch, including any declared output noise. $C$ is the critic actually evaluated: $C=D$ without input noise; otherwise every forward evaluates $`D(u+\epsilon_{\mathrm{in}})`$ with a fresh draw. $\mathbb E$ means a sample mean, $\lVert\cdot\rVert_2$ is the Euclidean norm, $`(a)_+=\max(a,0)`$ and $\mathrm{softplus}(a)=\log(1+e^a)$. The scalar sketch detaches $y$ during the critic update and resamples differentiable $y$ after that update; joint and auxiliary hosts retain task-owned objectives. $g_r=\nabla_x C(x)$ and $g_f=\nabla_y C(y)$ are per-sample input gradients; $d$ counts critic-input coordinates. $\lambda$ is penalty strength and $\kappa$ the cap threshold. $\bar C$ evaluates the critic parameter EMA with the same fresh-input-noise law as $C$. $A$ is the early RMS-scaled penalty, $`B_{\mathrm{cap}}`$ the late L2 cap term and $`P_{\mathrm{anchor}}`$ the dimension-normalized gradient proximity. $w$ is the configured anchor weight. $t$ is the critic Adam step state with second-moment decay $\beta_2$ and readiness $1-\beta_2^t$, $n$ counts applied penalty calls, $`W\in\{0,1\}`$ releases or restores the anchor, and $\alpha\in[0,1]$ is the moment-surprise tracking state. $\delta$ is critic EMA decay and $\theta$ the live critic parameters. Moment surprise compares critic gradient RMS with completed Adam second-moment RMS. $j$ indexes optimizer groups, $\eta_j^{(0)}$ is a group's base LR, $s_j$ its adaptive multiplier and $b$ the stationarity block size in intrinsic time. Intrinsic time accumulates applied LR divided by base LR. Game trust is policy confidence derived from optimizer surprise; drift means statistically detected change in update behavior. KA2 anchors critic input gradients; A2 separately dampens sparse latent-row responses. $h_i$ is latent row $i$'s current gradient, $h_i^{\mathrm{prev}}$ its last observed gradient, $\rho_i$ the A2 response multiplier and $\Delta z_i$ the corresponding row update. $\mathrm{cos}$ denotes the implementation's bounded cosine similarity, including its handling of zero-length history.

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

**KA2 second-moment readiness handover**

$$
R_{\mathrm{KA2}}=\begin{cases}\dfrac{\lambda}{2}A,&1-\beta_2^t<0.55085,\\\dfrac{\lambda}{2}\left[\dfrac12 A+\dfrac12\left(B_{\mathrm{cap}}+WwP_{\mathrm{anchor}}\right)\right],&1-\beta_2^t\ge0.55085.\end{cases}
$$

Current KA2 gates the Phase A to blend transition by optimizer second-moment readiness $1-\beta_2^t$ without an explicit step-count clock; at $\beta_2=0.999$, $`1-\beta_2^t<0.55085`$ holds for steps $1\dots 799$ and the equal blend starts at step $800$ (matching the historical $`n<800`$ applied-call warmup). Moment-surprise ratios release $W$ above $3$ and restore it below $1.75$ once reference history exists. Lazy skips do not increment $n$; an applied lazy penalty includes its cadence multiplier. The independent-row preset uses $\lambda=3$, $\kappa=1$, $w=1$; game trust and drift evidence also modulate anchor release/tracking.

**Stationarity learning-rate ladder**

$$
\eta_j=\eta_j^{(0)}s_j,\qquad s_j^{\mathrm{next}}=\begin{cases}s_j/2,&\text{stationary},\\\min(1,2s_j),&\text{drift},\\s_j,&\text{no accepted rate change}.\end{cases}
$$

This is the stationarity ladder before policy corrections. Displacement tests use scales $b$ and $2b$; mixed or inconclusive evidence enlarges the observation window. Row-evidence holds, critic payoff damping and its relative table-rate floor can modify the applied rate. Optimizer surprise can reopen a ladder; Atlas additionally requires its settled-state guard.

## Simplified pseudocode

```text
For each training iteration:
  Select a supported feature backend automatically (256 feature cells in selected atlas-particle-normal-v4; 128 in base Atlas).
  Restore the fast training state if the previous inference state used averages.
  Set stationarity LRs; permit surprise reopen only when the settled guard (and pre-anchor critic-only filter) admits the excursion.
  Damp only the critic's rate using payoff error; retain the policy's floor relative to table motion.
  Draw real x and prior z (with additive NormalNoiseManipulator sigma=0.0065 in selected v4); generate detached fake with the declared output-noise law.
  Compute the paired critic loss and add KA2 regularization shown above.
    g_r and g_f are gradients of the critic with respect to its detached real/fake inputs.
    Compute the early RMS-scaled real-gradient/fake-cap term A shown above.
    Compute the late unnormalized real/fake cap term B_caps shown above.
    Measure real-input gradient proximity to the critic average; use zero when the anchor first starts.
    Use early-only KA2 while optimizer second-moment readiness 1 - beta_2^t < 0.55085 (steps 1..799 at beta_2=0.999), then the equal early/late blend.
    Its gradient anchor release/tracking also reads the policy's game-trust and drift evidence.
  Backpropagate; apply any configured critic spike guard (disabled in selected v4), take its Adam/AMSGrad step, record surprise.
  Freeze D parameters; draw fresh latent rows, regenerate fake and recompute both scores.
  Compute the paired generator adversarial loss from the updated critic; backpropagate through G, latent rows and any learnable output-noise parameter.
  Observe row gradients. A2 applies when some rows have zero gradient, cumulative observed fraction < .5, and Adam state exists:
    Scale observed-row Adam responses using the A2 cosine-agreement rule; leave rows without history unchanged.
  Apply the policy corrections to statistically flagged hot rows and exclude those rows from settling tests.
  Update G/prior; record applied displacements for the next stationarity decision.
  Update G/prior averages over the table tester's declared serving window.
  Use support evidence to clone/replace eligible particle rows; copy optimizer/history and rebase affected tests.
  Serve the averaged state only when the policy's settlement condition allows it; otherwise serve the fast state.
  Preserve the declared served sampling noise and state-selection identity in evaluation.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Paired relativistic logistic with KA2 input-gradient regularization. Selected `atlas-particle-normal-v4` fixes generated-output noise at zero; base Atlas jointly learns the generated-output noise scale through the generator loss. Caller-owned joint/conditional objectives must explicitly bind their roles and guard contexts. |
| Optimizer | KA2 critic Adam and shared K3P generator/prior Adam, with AMSGrad enabled and $\beta_1=0$, $\beta_2=0.999$ in the independent-row preset. AMSGrad keeps a running maximum second moment; the policy also owns per-group stationarity, row evidence and restart state. |
| Learning rates and annealing | Base LR $0.00425$, critic multiplier $1$, latent-prior multiplier $2$. No total training horizon drives the LR: per-group two-scale displacement tests halve settled rates, restore rates on drift and enlarge inconclusive observation windows. Surprise detectors can reopen the ladders and restart generator moments when admitted by the settled guard. The critic also receives payoff-error damping; external update/time limits are budgets, not LR schedules. |
| Parameter-gradient clipping | Selected `atlas-particle-normal-v4` disables the step-gated critic spike guard (`d_guard_ratio=0.0`, `d_guard_min_steps=0`) for clock-free critic acquisition. Base Atlas retains the inherited guard: after $200$ Adam steps, clip each tensor relative to $5$ times its bias-corrected second-moment RMS, using the running maximum denominator under AMSGrad. Row-evidence corrections and A2 modify other responses separately; there is no added fixed global norm clip. |
| Critic penalties and anchors | KA2 $\lambda=3$ and $\kappa=1$, using early real R1/fake RMS caps followed by an equal early/late blend and adaptive critic-gradient anchoring. Current KA2 gates the Phase A to blend handover by optimizer second-moment readiness $`1-\beta_2^t<0.55085`$ (matching $800$ steps under $\beta_2=0.999$ without an explicit step-count clock). The policy modulates anchor release and EMA tracking using its own evidence. |
| Damping and update guards | A2 dampens eligible sparse latent-row Adam responses by gradient agreement, with scale $0.75+0.25\mathrm{cos}(h_i,h_i^{\mathrm{prev}})$ in $[0.5,1]$. It activates only when some rows have zero gradient, cumulative observed-row fraction is below $0.5$, and Adam state exists; missing row history gives scale $1$. RowEvidence identifies unusually inconsistent transport, can hold table LR descent, excludes flagged rows from settling tests and corrects hot-row motion. Birth/death uses real-support evidence in standardized critic features and copies/rebases state after a move. Atlas adds `reopen_guard='settled'`: a surprise excursion must begin after network contraction, with known KA2 loss epochs rebased, and `atlas-particle-normal-v4` folds pre-anchor (`ka2_anchor_started=False`) critic-only `LossSurprise` witnesses into the calm baseline while preserving post-anchor shift detection. Automatic feature selection (`birth_death_cells=256` in selected v4; `128` in base Atlas) chooses a feature-cell, kNN, or population-bypassed path and records the resolved backend. |
| Training and sampling noise | Critic-input noise is zero. Selected `atlas-particle-normal-v4` pairs an unstandardized `particles` prior with additive `NormalNoiseManipulator` ($\sigma=0.0065$) and fixed zero generated-output noise (`output_noise_mode='fixed'`, `output_noise_std=0.0`). Base Atlas uses learnable generated-output noise initialized at standard deviation $0.029$ with a settlement/mobility-dependent floor. DV12 also perturbs latent rows from support statistics during turnover. Clean and noisy served laws remain separate cohorts. |
| Parameter averaging and serving | serve_average=$`4`$ maintains generator/prior averages over four table-tester blocks. The update rate is table LR scale / ($4$ times block size), with the $0.995$ EMA fallback when no tester rate is available. Serving selects fast or averaged state according to settlement evidence; the critic's adaptive gradient anchor is a separate average. A selected feature-cell backend has its own paired-average eligibility check; the recorded backend decides when average serving is valid. |

## Configuration differences

- Each result retains its executed source, recipe, task prior, initialization, budget and sampling law. These descriptions do not change or requalify recorded measurements.
- Task-owned objectives and active components matter: direct sample particles, learned latent rows and a generator network are different parameter roles. A declared recipe switch does not imply that every host can apply it.
- Selected Atlas (`atlas-particle-normal-v4`) pairs the `particles` prior with `NormalNoiseManipulator(sigma=0.0065)` (`standardize=False`), `birth_death_cells=256`, clean fixed output noise (`output_noise_mode='fixed'`, `output_noise_std=0.0`), clock-free critic acquisition (`d_guard_ratio=0.0`, `d_guard_min_steps=0`), and a KA2 pre-anchor critic-only `LossSurprise` reopen guard. Historical particle-cloud incumbents and served/noisy-sampling cohorts remain separate.
- Base Atlas differs from E22 through `birth_death_backend='auto'`, `birth_death_cells=128` (`256` in `atlas-particle-normal-v4`, routing `N=256` vector hosts past under-resolved `k=7` kNN turnover) and `reopen_guard='settled'`. Automatic selection is capability/evidence constrained; the configured cell count is a threshold/grid preset, not a promise that every host uses feature cells.
- The settled reopen guard suppresses acquisition-time and known-loss-epoch excursions from looking like a moved target, and `atlas-particle-normal-v4` folds critic-only `SettledReopenGuard` witnesses before `ka2_anchor_started` into the calm baseline while preserving post-anchor shift detection. Current KA2 gates its Phase A to blend handover on optimizer second-moment readiness $`1-\beta_2^t<0.55085`$ (equivalent to $800$ steps at $\beta_2=0.999$ without an explicit call-count clock), while archived snapshots retain their original executed source contracts.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [configs/forge/ideas/atlas-particle-normal-v4.json](../../../configs/forge/ideas/atlas-particle-normal-v4.json)
- [configs/forge/ideas/atlas.json](../../../configs/forge/ideas/atlas.json)
- [particlegan/priors.py](../../../particlegan/priors.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [particlegan/policy.py](../../../particlegan/policy.py)
- [particlegan/continuous.py](../../../particlegan/continuous.py)
- [particlegan/feature_policy.py](../../../particlegan/feature_policy.py)
- [particlegan/birth_death.py](../../../particlegan/birth_death.py)
- [particlegan/row_evidence.py](../../../particlegan/row_evidence.py)
- [particlegan/ka2.py](../../../particlegan/ka2.py)
- [reports/forge/family-winner-round1/E22_POLICY_READOUT.md](../family-winner-round1/E22_POLICY_READOUT.md)
- [https://github.com/255BITS/ParticleGAN/blob/928b485ffbe6e17d79b41d307ae8b6275489b37a/particlegan/recipes.py](https://github.com/255BITS/ParticleGAN/blob/928b485ffbe6e17d79b41d307ae8b6275489b37a/particlegan/recipes.py)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

**Atlas measured evidence — separate configurations and contracts.** [Retained live-clean common-26 diagnostic: HALTED_INCOMPLETE](../common26-full-original-diagnostic-20261005/README.md) · [Restored native Atlas — raw particles, public selected/noisy: grid100 PASS, rotated100 PASS, staggered100 PASS](../atlas-native-restoration-checkpoint-20261005/README.md) · [Repaired Atlas AE — auxiliary MoG, live scheduled-noise: ae_gan_hold PASS](../atlas-ae-sourceguard-checkpoint-20261005/README.md) · [Atlas inventory gaps and bounded next steps](../atlas-inventory-next-steps-20261005.md). These records do not add cells to the selected Atlas row or grant prerequisite credit, default adoption or speed ranking.

**Archived first Full Atlas case: two_pole FAIL.** mean_abs 0.00244565 >= 0.3 (FAIL); grad_med 0.010897 <= 1 (PASS). This accepted first case completed 80 updates and 24 ordinary live observations at seed 0. [Archived first-case result and goal GIF](../common26-first-two-pole-full-atlas-20261004/README.md) · [Pinned result, full Recipe and source](../common26-first-two-pole-full-atlas-20261004/results.json). Its first-case status does not describe the later diagnostic scopes or the canonical Atlas configuration selected in the recorded table. No selected-table cells, prerequisite credit, default adoption or speed ranking are awarded.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

### NVIDIA RTX A6000 · GPU-548116b7-9dbe-de58-b3d9-a6e27b0f74ce

Performance source `243b8746446b` (commit `d438ade7020f07a8d8518ade2babeffc8dc5d2b3`); runtime `8be0f1612c1a`; torch.float32; PyTorch 2.15.0+cu132; 48592.125 MiB device memory.

Task prior: particle_cloud, sigma 0.0, 256 initial locations. The common finite-table performance exception retains each recipe's prior update policy and regularizer. Exact prior and resource specifications remain part of every task key.

| Family / recipe | Task (RGB size, batch, width) | Execution | Median / p95 update ms | Images/s | GPU peak allocated / reserved MiB | Contention | Matched key / evidence |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_r32: 32², B16, W64 | COMPLETE | 22.19 / 23.49 | 716.61 | 132.36 / 172.00 | clear | `b23130f46ae9` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_r32-bbbfffa04a46278c.json) |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_r64: 64², B16, W64 | COMPLETE | 38.33 / 39.28 | 416.10 | 392.82 / 458.00 | clear | `8224f2b29e8f` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_r64-c4ce7fa265726071.json) |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_w128: 64², B16, W128 | COMPLETE | 69.50 / 70.71 | 230.37 | 1,143.49 / 1,380.00 | clear | `dea8c1563dc2` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_w128-470a6300a8eda921.json) |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_b64: 64², B64, W64 | COMPLETE | 75.27 / 76.30 | 852.40 | 725.53 / 764.00 | clear | `29a528c7ad6b` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_b64-0aa210dabe4d3f1e.json) |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_r128: 128², B16, W64 | COMPLETE | 84.31 / 85.79 | 189.18 | 1,030.02 / 1,160.00 | clear | `fb14c59178bb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_r128-54c6a95e40b06e19.json) |
| Atlas · `atlas-particle-normal-v4` | dcgan_performance_r256: 256², B16, W64 | COMPLETE | 265.83 / 266.85 | 60.23 | 2,715.02 / 2,812.00 | clear | `5b379f921afb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/atlas-dcgan_performance_r256-6b6e3b67ab525b9b.json) |

<a name="cohort-cuda-09ccd56831f0"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [atlas-particle-normal-v4](../../../configs/forge/ideas/atlas-particle-normal-v4.json).

Recorded qualification: **tier 0**, discriminator_stability revision 23. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 26, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 23 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `c50b9254b61510f9c65d47269ff96cf6433bf5733cad8c1b44d9443ddacacad6`. Candidate revision: `f14607edd00dd02cba7d7a040ced9d65f04994e1dcbb431dd621721716c62f1f`. Runtime cohort: `5b975c0ef862913b9f871937cf37c188705ba5ffe15bee41803c60f998d9bd23`.

[Frozen numerical evidence](../technique-evidence/57edc432bfe7df9895c47c7f4da17c617fdaa54e5f27f123ab18495327332ce6.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Retain the previously selected configuration in its verified new-policy source cohort; no outcome-based recipe reselection, qualification transfer or default adoption.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | [3/5](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) | [0/11 (11 not run)](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) | [0/2 (2 not run)](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4) | [3/18 (13 not run)](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | — |
| [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [5/11 (1 incompatible)](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | [0/28 (18 not run, 10 incompatible)](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | [0/3 (3 not run)](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | [5/42 (21 not run, 11 incompatible)](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [0/28 (12 not run, 16 incompatible)](atlas.md#cohort-cuda-09ccd56831f0-held) |
| [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison) | [2/4](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) | [0/11 (11 not run)](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-4) | [2/16 (12 not run)](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison) | — |
| [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | [2/4](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) | [0/11 (11 not run)](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4) | [2/16 (12 not run)](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | — |
| [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage) | [2/4](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | [0/11 (11 not run)](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-3) | [0/0](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-4) | [2/15 (11 not run)](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-09ccd56831f0-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_reconstruction](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_vae_hard](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | matches recorded run |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | matches recorded run |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |
| [interp_img_patch_shift](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | DIAG_PASS | matches recorded run |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [grid100_14k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [clockfree_continuous](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3), [formulation_comparison](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3), [host_profile_transfer](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | BLOCKED | matches recorded run |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | BLOCKED | matches recorded run |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | BLOCKED | matches recorded run |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | BLOCKED | matches recorded run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | BLOCKED | matches recorded run |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | BLOCKED | matches recorded run |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | BLOCKED | matches recorded run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | diagnostic | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | diagnostic | DIAG_PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | DIAG_PASS | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | DIAG_PASS | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance"></a>

## coupled_player_balance

**coupled_player_balance — revision 1**. [View declaration](../../../configs/forge/views/coupled_player_balance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two fixed hostile architectures and an early training horizon. Threshold calibration and cross-task transfer remain open.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [two_player_balance_windows](atlas.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources"></a>

## cpu_step_resources

**cpu_step_resources — revision 1**. [View declaration](../../../configs/forge/views/cpu_step_resources.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cpu_update_overhead](atlas.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 26**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 12 / 0 / 12**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (15 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | required | BLOCKED | matches recorded run |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | required | PASS | matches recorded run |
| [model_vae_categorical](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | required | FAIL | matches recorded run |
| [interp_sparse_arc](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | required | FAIL | matches recorded run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | required | FAIL | matches recorded run |
| [model_ae_reconstruction](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (41 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | DIAG_PASS | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | DIAG_PASS | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | required | BLOCKED | matches recorded run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | required | BLOCKED | matches recorded run |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | required | BLOCKED | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | required | UNKNOWN | matches recorded run |
| [interp_img_patch_shift](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | required | DIAG_PASS | matches recorded run |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | required | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | BLOCKED | matches recorded run |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | required | BLOCKED | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | required | BLOCKED | matches recorded run |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | required | BLOCKED | matches recorded run |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | required | BLOCKED | matches recorded run |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | required | BLOCKED | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | required | BLOCKED | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | matches recorded run |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | BLOCKED | matches recorded run |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | BLOCKED | matches recorded run |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | BLOCKED | matches recorded run |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds"></a>

## encoder_posterior_odds

**encoder_posterior_odds — revision 1**. [View declaration](../../../configs/forge/views/encoder_posterior_odds.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_encoder_posterior_odds](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | DIAG_PASS | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | DIAG_PASS | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |
| [interp_sparse_arc](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | BLOCKED | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | BLOCKED | matches recorded run |
| [dcgan_performance_r256](atlas.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | BLOCKED | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | BLOCKED | matches recorded run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | BLOCKED | matches recorded run |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | BLOCKED | matches recorded run |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | diagnostic | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | BLOCKED | matches recorded run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | BLOCKED | matches recorded run |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | BLOCKED | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | BLOCKED | matches recorded run |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic"></a>

## functional_trust_diagnostic

**functional_trust_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/functional_trust_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [functional_trust_trajectory](atlas.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch"></a>

## global_minima_stretch

**global_minima_stretch — revision 1**. [View declaration](../../../configs/forge/views/global_minima_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two global-minima stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic"></a>

## grid25_energy_diagnostic

**grid25_energy_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/grid25_energy_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [grid25_energy_to_quality](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | DIAG_PASS | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | DIAG_PASS | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic"></a>

## matched_codebook_noise_diagnostic

**matched_codebook_noise_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/matched_codebook_noise_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two matched observation-noise endpoints supply diagnostic evidence for this geometry, recipe and budget.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [matched_hex_codebook_noise](atlas.md#cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity"></a>

## mixed_derivative_fidelity

**mixed_derivative_fidelity — revision 1**. [View declaration](../../../configs/forge/views/mixed_derivative_fidelity.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [mixed_derivative_r1r2](atlas.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic"></a>

## operator_realization_diagnostic

**operator_realization_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/operator_realization_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [operator_parity_residual_rmsnorm_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic"></a>

## paired_arc_diagnostic

**paired_arc_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/paired_arc_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The paired arc study measures one geometry and budget; adoption requires independent references and calibration.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_paired_arc](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic"></a>

## paired_scale_critic

**paired_scale_critic — revision 1**. [View declaration](../../../configs/forge/views/paired_scale_critic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_paired_scale_critic](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict"></a>

## pareto_conflict

**pareto_conflict — revision 1**. [View declaration](../../../configs/forge/views/pareto_conflict.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_pareto_conflict](atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_img_patch_shift](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | diagnostic | DIAG_PASS | matches recorded run |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | DIAG_PASS | matches recorded run |
| [vector_anisotropic](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | DIAG_PASS | matches recorded run |
| [vector_overlap](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | DIAG_PASS | matches recorded run |
| [img_blobs4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_width](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | diagnostic | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | matches recorded run |
| [img_bars4](atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | BLOCKED | matches recorded run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | BLOCKED | matches recorded run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | BLOCKED | matches recorded run |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic"></a>

## rotated_critic_diagnostic

**rotated_critic_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/rotated_critic_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The experiment addresses one intervention, layer and training budget. Independent calibration and transfer are open.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [rotated_critic_mode_recovery](atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | BLOCKED | matches recorded run |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | BLOCKED | matches recorded run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | BLOCKED | matches recorded run |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | diagnostic | FAIL | matches recorded run |
| [model_vae_categorical](atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. bn_dcgan_rgb32_b256_diagnostic: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. capability_probe task cap_curved_normal_dissipation requires effective mog(sigma=0.05, standardize=False)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds"></a>

### cap_encoder_posterior_odds

**cap_encoder_posterior_odds: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Experiment page](../experiments/cap_encoder_posterior_odds.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization"></a>

### cap_finite_sample_critic_memorization

**cap_finite_sample_critic_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict"></a>

### cap_pareto_conflict

**cap_pareto_conflict: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Experiment page](../experiments/cap_pareto_conflict.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-pareto_conflict-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. capability_probe task cap_pure_adversarial_rotation requires effective mog(sigma=0.05, standardize=False)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. capability_probe task cap_temporal_shock_and_cold_wakeup requires effective mog(sigma=0.05, standardize=False)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. cgan_overlap requires an effective MoGParticlePrior(sigma=0.025)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. declared state/horizon/cadence/restart comparisons agree; source audit bound

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/ed47362cc94646708f2ebf444e04ed65.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead"></a>

### cpu_update_overhead

**cpu_update_overhead: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cpu_update_overhead.json) · [Experiment page](../experiments/cpu_update_overhead.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-ff53c8e071687458a4c51315](../records/readout-ff53c8e071687458a4c51315.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-ff53c8e071687458a4c51315](../records/readout-ff53c8e071687458a4c51315.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-ff53c8e071687458a4c51315](../records/readout-ff53c8e071687458a4c51315.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-ff53c8e071687458a4c51315](../records/readout-ff53c8e071687458a4c51315.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law1_aniso_unequal_modes requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law1_highd_rank_d32_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law1_noisy_atomic_codebook_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. aligned_laws task fl_law2_deriv_smooth_vit requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law2_groupnorm_and_vit_sprites_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law2_pure_adversarial_codim1 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law3_highd_orphan_d32_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law41_trust_rare1pct_tanh requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law42_deep_resbn_and_conv1x1_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law42_swap_deep_critic_16l requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four_laws task fl_law44_two_scale_stationary requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. aligned_laws task fl_law4_cond_swap_deep_critic_v2 requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. aligned_laws task fl_law5_energy_action_frontier requires prior kind 'mog'

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. law5_probe task fl_law5a_masked_obs_recovery requires effective mog(sigma=0.05)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. law5_probe task fl_law5b_intrinsic_subspace_d64 requires effective mog(sigma=0.05)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory"></a>

### functional_trust_trajectory

**functional_trust_trajectory: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/functional_trust_trajectory.json) · [Experiment page](../experiments/functional_trust_trajectory.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0677686 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0504208 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.00251 | <= 1.2 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/6cba52b5e8df48c28aff4abaa31451ed.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net"></a>

### global_minima_algebraic_net

**global_minima_algebraic_net: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope"></a>

### global_minima_lp_polytope

**global_minima_lp_polytope: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-grid100"></a>

### grid100

**grid100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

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

Declared budget: 14000 updates; timeout 7200 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (checkpoint), clockfree_audit_measurement_v1 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

Declared budget: 10000 updates; timeout 5400 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency"></a>

### grid25_convergence_efficiency

**grid25_convergence_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality"></a>

### grid25_energy_to_quality

**grid25_energy_to_quality: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_energy_to_quality.json) · [Experiment page](../experiments/grid25_energy_to_quality.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_bars4"></a>

### img_bars4

**img_bars4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-423f82f13ee30c0a95fd266a](../records/readout-423f82f13ee30c0a95fd266a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **17**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/8a554fc542bb4f8db43debbe9ff50719.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-669ead9699347bdcc998eb81](../records/readout-669ead9699347bdcc998eb81.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-interp_paired_arc"></a>

### interp_paired_arc

**interp_paired_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Experiment page](../experiments/interp_paired_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_sparse_arc thresholds: endpoint_hq >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.558333 |
| edge_count | 29 |
| endpoint_arc_bins | 14 |
| endpoint_hq | 0.9375 |
| final_min_margin | 0.102941 |
| finite_fraction | 1 |
| interp_arc_bins | 31 |
| interp_hq | 1 |
| interp_mean_dist | 0.0240936 |
| midpoint_novelty | 1.50549 |
| min_margin | -0.117647 |
| output_knn_interp_hq | 1 |
| step | 900 |
| suffix_min_margin | -0.117647 |

[Compact metrics and receipt provenance](../technique-receipts/7cde3d83aadf4381b22b85606bd4e641.json)

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise"></a>

### matched_hex_codebook_noise

**matched_hex_codebook_noise: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Experiment page](../experiments/matched_hex_codebook_noise.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2"></a>

### mixed_derivative_r1r2

**mixed_derivative_r1r2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Experiment page](../experiments/mixed_derivative_r1r2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.552385 | <= 1 | PASS |
| component_max_eigen_ratio | 1.89417 | <= 4 | PASS |
| component_min_eigen_ratio | 1.01615 | >= 0.1 | PASS |
| mass_tv | 0.0219727 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.937988 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00548355 | <= 0.025 | PASS |

Recorded terminal passing observations: **6**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/aaf85c55c2b449c284fc87278e51595a.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00415382 | <= 0.025 | PASS |

Recorded terminal passing observations: **23**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c3f5d6a1881245278b876318ad4b1dec.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. four-mode MisGAN cannot execute the intact recipe mechanisms: latent_damping_max_rate

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.674072 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.325928 | <= 0.15 | FAIL |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 4.44089e-16 | <= 0.0001 | PASS |
| kl_identity_error | 6.4025e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.67334 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.32666 | <= 0.15 | FAIL |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.698042 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.00343397 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 659.334 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e5245761dd184d2e8bc99174661f3af7.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.732178 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.267822 | <= 0.15 | FAIL |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 8.88178e-16 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.726318 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.273682 | <= 0.15 | FAIL |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 1.53011 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00280796 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 795.569 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/5531f298afb140ada12cffbfa789b872.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. imbalance_nash requires an effective MoGParticlePrior

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. imbalance_nash requires an effective MoGParticlePrior

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. imbalance_nash requires an effective MoGParticlePrior

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1"></a>

### operator_parity_residual_rmsnorm_v1

**operator_parity_residual_rmsnorm_v1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Experiment page](../experiments/operator_parity_residual_rmsnorm_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.805504 | <= 0.5 | FAIL |
| component_core_min_eigen_ratio | 0.0857092 | >= 0.15 | FAIL |
| hq | 0.942627 | >= 0.85 | PASS |
| mass_tv | 0.0349121 | <= 0.15 | PASS |
| max_component_spill | 0.227437 | <= 0.05 | FAIL |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/a101f4d8b6304e65844598d706413dc0.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. bigan_continuous requires an effective MoGParticlePrior(sigma=0.1)

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.1); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-rotated100"></a>

### rotated100

**rotated100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery"></a>

### rotated_critic_mode_recovery

**rotated_critic_mode_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated_critic_mode_recovery.json) · [Experiment page](../experiments/rotated_critic_mode_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-staggered100"></a>

### staggered100

**staggered100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. t3_iso_beyond_horizon_init: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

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

<a name="cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. t3_iso_scale_mass_8x: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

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

<a name="cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows"></a>

### two_player_balance_windows

**two_player_balance_windows: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/two_player_balance_windows.json) · [Experiment page](../experiments/two_player_balance_windows.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-423f82f13ee30c0a95fd266a](../records/readout-423f82f13ee30c0a95fd266a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-423f82f13ee30c0a95fd266a](../records/readout-423f82f13ee30c0a95fd266a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-423f82f13ee30c0a95fd266a](../records/readout-423f82f13ee30c0a95fd266a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-423f82f13ee30c0a95fd266a](../records/readout-423f82f13ee30c0a95fd266a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: PASS**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed the declared final zero-tanh bounds

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.00199619 | <= 0.005 | PASS |
| p99_abs_error | 0.00761781 | <= 0.025 | PASS |
| rms_error | 0.00250778 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/db4e98e0f38642699f277f3b7374be17.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights unavailable; output noise clean.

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

<a name="cohort-cuda-c195899a64af"></a>

## Archived runtime cohort

Runtime: **cuda**. Selected configuration: [atlas](../../../configs/forge/ideas/atlas.json).

Recorded qualification: **tier 0**, discriminator_stability revision 23. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 26, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 23 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `d276c5a7344fab6ec5de7b314d3982af5b0ef8027c8b89c01376ae366844a9cb`. Candidate revision: `e6e54eac004e29f826627be2410bf64b59475443340387f6d0deee667178bb6c`. Runtime cohort: `8dc147191bfc2772cb2f23970506a979ad355b7801d69db357b50b1863f525fa`.

[Frozen numerical evidence](../technique-evidence/83f549889bf36b44bda98c8fe4c0f1600ef0cdd1d12c529f9e480ffcfdc93512.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Current-source pre-run whole candidate choice is partially BLOCKED or unmeasured; retain exact display evidence with no complete current-measurement, qualification or default-adoption credit.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous) | [0/5 (3 not run, 2 incompatible)](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) | [0/2 (2 not run)](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) | [0/0](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-4) | [0/18 (6 not run, 12 incompatible)](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous) | — |
| [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability) | [0/11 (9 not run, 2 incompatible)](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | [0/28 (18 not run, 10 incompatible)](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | [0/3 (3 not run)](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | [0/0](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | [0/42 (30 not run, 12 incompatible)](atlas.md#cohort-cuda-c195899a64af-discriminator_stability) | [0/28 (28 not run)](atlas.md#cohort-cuda-c195899a64af-held) |
| [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) | [0/0](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-4) | [0/16 (5 not run, 11 incompatible)](atlas.md#cohort-cuda-c195899a64af-formulation_comparison) | — |
| [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | [0/0](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-4) | [0/16 (5 not run, 11 incompatible)](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer) | — |
| [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | [0/0](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-3) | [0/0](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-4) | [0/15 (4 not run, 11 incompatible)](atlas.md#cohort-cuda-c195899a64af-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-c195899a64af-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | BLOCKED | changed since run |
| [interp_sparse_arc](atlas.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](atlas.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [interp_img_patch_shift](atlas.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | BLOCKED | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | [clockfree_continuous](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3), [formulation_comparison](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3), [host_profile_transfer](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | diagnostic | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | diagnostic | BLOCKED | changed since run |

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
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | BLOCKED | changed since run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | BLOCKED | changed since run |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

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
| [two_player_balance_windows](atlas.md#cohort-cuda-c195899a64af-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](atlas.md#cohort-cuda-c195899a64af-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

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

**discriminator_stability — revision 26**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 12 / 0 / 12**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (15 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | BLOCKED | changed since run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](atlas.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [model_vae_hard](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](atlas.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (41 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | BLOCKED | changed since run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](atlas.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](atlas.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |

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
| [cap_encoder_posterior_odds](atlas.md#cohort-cuda-c195899a64af-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | BLOCKED | changed since run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](atlas.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | BLOCKED | changed since run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | BLOCKED | changed since run |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [functional_trust_trajectory](atlas.md#cohort-cuda-c195899a64af-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [grid25_energy_to_quality](atlas.md#cohort-cuda-c195899a64af-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | BLOCKED | changed since run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [matched_hex_codebook_noise](atlas.md#cohort-cuda-c195899a64af-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](atlas.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [mixed_derivative_r1r2](atlas.md#cohort-cuda-c195899a64af-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](atlas.md#cohort-cuda-c195899a64af-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](atlas.md#cohort-cuda-c195899a64af-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](atlas.md#cohort-cuda-c195899a64af-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](atlas.md#cohort-cuda-c195899a64af-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](atlas.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](atlas.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | BLOCKED | changed since run |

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
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | diagnostic | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](atlas.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [rotated_critic_mode_recovery](atlas.md#cohort-cuda-c195899a64af-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | BLOCKED | changed since run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_vae_hard](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](atlas.md#cohort-cuda-c195899a64af-encoder_posterior_odds-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

<a name="cohort-cuda-c195899a64af-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](atlas.md#cohort-cuda-c195899a64af-paired_scale_critic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](atlas.md#cohort-cuda-c195899a64af-pareto_conflict-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

<a name="cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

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

**clockfree_audit_measurement_v1: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. clockfree_audit_measurement_v1: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](atlas.md#cohort-cuda-c195899a64af-cpu_step_resources-tier-1).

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

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](atlas.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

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

**grid100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. grid100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-1).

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

**img_bars4: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_bars4: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2).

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

**img_blobs4: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_blobs4: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

**img_intensity2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_intensity2: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

**img_stripes2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_stripes2: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](atlas.md#cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3).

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

**rotated100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. rotated100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](atlas.md#cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-c195899a64af-experiment-staggered100"></a>

### staggered100

**staggered100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. staggered100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](atlas.md#cohort-cuda-c195899a64af-coupled_player_balance-tier-1).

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

**vector_anisotropic: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_anisotropic: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

**vector_overlap: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_overlap: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

**vector_spiral: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_spiral: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

**vector_unequal_width: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_unequal_width: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

## Archived runtime cohort

Runtime: **cuda**. Selected configuration: [atlas](../../../configs/forge/ideas/atlas.json).

Recorded qualification: **tier 0**, discriminator_stability revision 23. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 26, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 23 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `21ec7e3f89402b5d0c77669d5fba0e36bcf4e690069cfdceab383520006c525f`. Candidate revision: `2f2806b54846656bc87e008e616f8fc7eae9b1f24e080f4eeaaf88bf3fb4b098`. Runtime cohort: `01b933360e24e554b4965d036ad47f6b011d8bd6cdb15d7f6d56d8822192b6aa`.

[Frozen numerical evidence](../technique-evidence/ddde64ee936114becac42863847a51e88ec0301bad9f7f69767d0a2fbc3f3d69.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Exact executed-source parent cohort remains blocked. Separate selected-policy/cloud measurements grant no parent clean qualification.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | [0/5 (3 not run, 2 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) | [0/2 (2 not run)](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-4) | [0/18 (6 not run, 12 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | — |
| [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [0/11 (9 not run, 2 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | [0/28 (18 not run, 10 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | [0/3 (3 not run)](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | [0/42 (30 not run, 12 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [0/28 (28 not run)](atlas.md#cohort-cuda-0d83d78027c5-held) |
| [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-4) | [0/16 (5 not run, 11 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison) | — |
| [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) | [0/1 (1 not run)](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-4) | [0/16 (5 not run, 11 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | — |
| [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage) | [0/4 (3 not run, 1 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | [0/11 (1 not run, 10 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-3) | [0/0](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-4) | [0/15 (4 not run, 11 incompatible)](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-0d83d78027c5-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | BLOCKED | changed since run |
| [interp_sparse_arc](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [interp_img_patch_shift](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | BLOCKED | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | [clockfree_continuous](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3), [formulation_comparison](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3), [host_profile_transfer](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | diagnostic | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | diagnostic | BLOCKED | changed since run |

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
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | BLOCKED | changed since run |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | BLOCKED | changed since run |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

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
| [two_player_balance_windows](atlas.md#cohort-cuda-0d83d78027c5-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](atlas.md#cohort-cuda-0d83d78027c5-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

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

**discriminator_stability — revision 26**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 12 / 0 / 12**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (15 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | BLOCKED | changed since run |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [model_vae_hard](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (41 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | BLOCKED | changed since run |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](atlas.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](atlas.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](atlas.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |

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
| [cap_encoder_posterior_odds](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | BLOCKED | changed since run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | diagnostic | BLOCKED | changed since run |
| [bytegan_hypercube8](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](atlas.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | BLOCKED | changed since run |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](atlas.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | BLOCKED | changed since run |
| [fl_law41_trust_rare1pct_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](atlas.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [functional_trust_trajectory](atlas.md#cohort-cuda-0d83d78027c5-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](atlas.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [grid25_energy_to_quality](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | BLOCKED | changed since run |
| [img_bars4_residual16_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [matched_hex_codebook_noise](atlas.md#cohort-cuda-0d83d78027c5-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [mixed_derivative_r1r2](atlas.md#cohort-cuda-0d83d78027c5-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](atlas.md#cohort-cuda-0d83d78027c5-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](atlas.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | BLOCKED | changed since run |
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | BLOCKED | changed since run |
| [vector_anisotropic](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | BLOCKED | changed since run |
| [vector_overlap](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | BLOCKED | changed since run |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | BLOCKED | changed since run |
| [img_intensity2](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | BLOCKED | changed since run |
| [img_blobs4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | BLOCKED | changed since run |
| [rotated100](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | BLOCKED | changed since run |
| [staggered100](atlas.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | BLOCKED | changed since run |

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
| [gaussian1d_smoke_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | diagnostic | BLOCKED | changed since run |
| [vector_unequal_mass_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](atlas.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | BLOCKED | changed since run |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [ddgan_gaussian_chain_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](atlas.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [rotated_critic_mode_recovery](atlas.md#cohort-cuda-0d83d78027c5-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [t3_iso_scale_mass_8x](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](atlas.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](atlas.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | BLOCKED | changed since run |
| [zero_tanh_smoke](atlas.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | BLOCKED | changed since run |
| [grid100_mlp16_10k](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](atlas.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [nash_overpowered_critic_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](atlas.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_vae_hard](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](atlas.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

<a name="cohort-cuda-0d83d78027c5-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-paired_scale_critic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-pareto_conflict-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

<a name="cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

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

**clockfree_audit_measurement_v1: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. clockfree_audit_measurement_v1: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-cpu_step_resources-tier-1).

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

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-99058c02555c6e8edcc6e461](../records/readout-99058c02555c6e8edcc6e461.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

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

**grid100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. grid100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-1).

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

**img_bars4: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_bars4: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2).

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

**img_blobs4: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_blobs4: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

**img_intensity2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_intensity2: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

**img_stripes2: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. img_stripes2: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [bcap_convolution_images / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3).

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

**rotated100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. rotated100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-0d83d78027c5-experiment-staggered100"></a>

### staggered100

**staggered100: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. staggered100: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-coupled_player_balance-tier-1).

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

**vector_anisotropic: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_anisotropic: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

**vector_overlap: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_overlap: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

**vector_spiral: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_spiral: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

**vector_unequal_width: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget). Earlier verdict preserved. vector_unequal_width: clean/live scoring has no declared policy-control evidence and served-sampling contract; freeze a policy-aware task before reservation

Execution: **incompatible; skipped**.

Used by: [clockfree_continuous / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](atlas.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

## Preserved Atlas scores — separate original cohorts

PR404's selected-policy particle-cloud scope has **0 PASS / 1 FAIL / 2 INCOMPLETE / 4 BLOCKED across 7 questions**. The three started runs and four unstarted questions remain distinct. These scores add no ordinary MoG/live qualification or default-adoption credit. [Original receipts](https://github.com/255BITS/ParticleGAN/blob/3f970e106f66051c0054719b12c068681505da1a/reports/forge/atlas-compatible-coverage-20261013/results.json).

| Started question | Original gate | Completed / declared updates | Original measured score |
|---|---|---:|---|
| `gaussian1d_acquisition_tier1_policy_selected_cloud_v1` | INCOMPLETE | 1000/1000 | Logged CDF KS 0.029021; diagnostic only, checkpoint export ERROR |
| `ring16_acquisition_tier1_policy_selected_cloud_v1` | INCOMPLETE | 1600/1600 | Logged component covariance error 1.812179; diagnostic only, checkpoint export ERROR |
| `clockfree_audit_tier1_policy_selected_cloud_v1` | FAIL | 24/24 | 2/4 state-digest comparisons match; step-label and restart differ |

Unstarted BLOCKED questions: two-pole, unused-token hold, AE hold, and five-word joint acquisition.

The historical adapted RA14 panel reported **7 PASS / 4 FAIL across 11 cases**. These are its original reported verdicts: Blobs stopped at 300/600 updates and remains incomplete under its full horizon. Width/anisotropic transfers are counted once. This different source/prior/serving cohort cannot fill current cells. [Historical report](https://github.com/255BITS/ParticleGAN/blob/3f970e106f66051c0054719b12c068681505da1a/reports/forge/atlas-compatible-coverage-20261013/historical/FAST_PANEL_REPORT.md).

| Historical case | Reported verdict | Passing checks / observations | Actual / original updates |
|---|---|---:|---:|
| `vector_unequal_width` | PASS | 20/24 | 1200/1200 |
| `vector_anisotropic` | PASS | 20/24 | 1200/1200 |
| `vector_two_broad` | PASS | 23/24 | 1200/1200 |
| `vector_unequal_mass` | PASS | 20/24 | 1200/1200 |
| `vector_overlap` | PASS | 23/24 | 1200/1200 |
| `vector_spiral` | PASS | 23/24 | 1600/1600 |
| `img_stripes2` | PASS | 14/24 | 600/600 |
| `img_intensity2` | FAIL | 0/24 | 600/600 |
| `img_bars4` | FAIL | 0/24 | 600/600 |
| `img_blobs4` | FAIL; full horizon incomplete | 0/12 | 300/600 |
| `ring16_acquisition` | FAIL | 4/24 | 400/400 |

The separate native seed-0 two-pole pilot retains a local RMS-cap win at its original **80-update** horizon; call-800 behavior and transfer were unmeasured. [Pilot receipts](https://github.com/255BITS/ParticleGAN/blob/3f970e106f66051c0054719b12c068681505da1a/reports/forge/atlas-compatible-coverage-20261013/historical/native-real-cap/INVENTORY-RECEIPT-PACKET.json).

| Native pilot arm | Original gate | Passing checks / observations | Final mean absolute position (≥0.3) | Final median critic gradient (≤1) |
|---|---|---:|---:|---:|
| `squared` | FAIL | 0/24 | 0.005321 | 0.012204 |
| `rms_cap` | PASS | 8/24 | 0.460720 | 0.405106 |

<a name="pr399-retained-research"></a>

## PR399 retained research

Each tier row keeps its original recipe, source and seed. The task-name projection into the recorded revision 9 tiers is archival research; it grants no current qualification. Final metrics and observation checks never override the original full task gate.

The seed-0 80-update diagnostics retain **1 PASS / 2 FAIL**. The separate dynamics-only ablation retains **1 PASS / 1 FAIL / 4 INCOMPLETE**. Saved ring samples are diagnostics; they cannot repair missing lifecycle/optimizer metadata or grant a full task pass. The earlier cumulative 66-attempt packet is not pooled into a qualification score.

### atlas-seed0-diagnostics-3-20261013

[Compact evidence](../test-performance-evidence/pr399-retained-atlas-seed0-diagnostics-3.json) · [immutable original](https://github.com/255BITS/ParticleGAN/blob/e71cd6ea13f841092ed346b3217ecee0c4d53d29/reports/forge/test-performance-evidence/atlas-seed0-diagnostics-3.json) · original blob `7f3b983c45aa6b3e8b5affea1182d3ac2251a9ad`, SHA-256 `0fde5927e4225eaba30aa25ff034f5a49166203f7a544b2528373ed267c9237a`. Full original contracts and per-observation diagnostics remain in that archive; compact receipts retain their exact hashes and all final grades, costs and artifact pins.

| Recipe / source | Task | Original gate | Completed lifecycle / optimizer updates | Final metrics / observations | Queue seconds |
| --- | --- | --- | --- | --- | ---: |
| `astra-atlas-squared` / `5bc17f2a` | `two_pole` | FAIL | 80 / {'discriminator': 80, 'prior': 80} | grad_med=0.0122044; mean_abs=0.00532108 | 9.312965 |
| `astra-atlas-rms-cap` / `5bc17f2a` | `two_pole` | PASS | 80 / {'discriminator': 80, 'prior': 80} | grad_med=0.405106; mean_abs=0.46072 | 9.177725 |
| `sol-atlas-paired-score-center-one` / `3591a661` | `two_pole` | FAIL | 80 / {'discriminator': 80, 'prior': 80} | grad_med=0.00142884; mean_abs=0.00343568 | 9.472804 |

### atlas-dynamics-6-20261013

[Compact evidence](../test-performance-evidence/pr399-retained-atlas-dynamics-6.json) · [immutable original](https://github.com/255BITS/ParticleGAN/blob/e71cd6ea13f841092ed346b3217ecee0c4d53d29/reports/forge/test-performance-evidence/atlas-dynamics-6.json) · original blob `93d58e3179cfed988fa0e7a7529430c18381d8b3`, SHA-256 `4e4ccfdf6749c9e596e84d72b0673c267062f14b22cf5bf62493bbf8c3686a0c`. Full original contracts and per-observation diagnostics remain in that archive; compact receipts retain their exact hashes and all final grades, costs and artifact pins.

| Recipe / source | Task | Original gate | Completed lifecycle / optimizer updates | Final metrics / observations | Queue seconds |
| --- | --- | --- | --- | --- | ---: |
| `sol-atlas-dynamics-squared` / `e873af38` | `ring16_acquisition` | INCOMPLETE | unknown / unknown | regraded_observations=96; passing=0; suffix=0; qualification=False | 41.438168 |
| `sol-atlas-dynamics-rms-cap` / `e873af38` | `gaussian1d_smoke` | INCOMPLETE | unknown / unknown | Full final metrics and original grade in compact evidence | 6.028719 |
| `sol-atlas-dynamics-squared` / `e873af38` | `two_pole` | FAIL | 80 / unknown | Full final metrics and original grade in compact evidence | 9.753525 |
| `sol-atlas-dynamics-squared` / `e873af38` | `gaussian1d_smoke` | INCOMPLETE | unknown / unknown | Full final metrics and original grade in compact evidence | 6.098872 |
| `sol-atlas-dynamics-rms-cap` / `e873af38` | `ring16_acquisition` | INCOMPLETE | unknown / unknown | regraded_observations=96; passing=0; suffix=0; qualification=False | 41.454624 |
| `sol-atlas-dynamics-rms-cap` / `e873af38` | `two_pole` | PASS | 80 / unknown | Full final metrics and original grade in compact evidence | 9.539622 |

- [Original Atlas recipe and serving-law evidence](../continuous-baseline-20261003/README.md)
- [fresh_retest](../pr223-original-full-retest-stopped17-20261004/README.md)
- [native3_continuation](../pr223-native3-first-invalid-20261004/README.md)
- [native3_repaired_continuation](../pr223-native3-repaired-20261004/README.md)
- [Atlas diagnostic](../atlas-current-gpu-diagnostics-native-v2-20261003/README.md)
- [Atlas diagnostic](../atlas-named-gpu-diagnostics-native-v3-20261003/README.md)
- [Atlas diagnostic](../atlas-named-gpu-diagnostics-native-v3-20261003/README.md)
- [Atlas diagnostic](../atlas-named-gpu-diagnostics-native-v4b-20261004/README.md)
- [Atlas diagnostic](../atlas-named-gpu-diagnostics-native-v4b-20261004/README.md)
- [Atlas diagnostic](../atlas-named-gpu-diagnostics-native-v4b-20261004/README.md)
- [Atlas diagnostic](../atlas-word-retained-context-20261004/README.md)
- [C6 baseline selection and retained diagnosis](../c6-baseline-debug-20261003/README.md)
- [Word half-base rate contrast](../word-half-base-20261004/README.md)
- [atlas19_original](../continuous-baseline-20261003/README.md)
- [c6_hold](../continuous-baseline-20261003/README.md)
- [critic_balance](../critic-balance-20261003/README.md)
- [generator_step](../generator-step-20261003/README.md)
- [Other configurations and original evidence bindings](../technique-inventory.json)
- [Compiled experiment memory](../EXPERIMENT_MEMORY.md)

## Refresh

```sh
python reports/forge/regenerate_technique_inventory.py
```

This page is generated alongside the leaderboard. Register new source evidence before refreshing; editing a page cannot change a verdict or earn qualification.

## References

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). Base optimizer. Guard, damping and controller rules are repository additions.
- [The relativistic discriminator: a key element missing from standard GAN](https://arxiv.org/abs/1807.00734). Related paired relativistic adversarial objective.
- [Which Training Methods for GANs do actually Converge?](https://arxiv.org/abs/1801.04406). Zero-centered input-gradient regularization; not the full repository formulation.
- [Using Statistics to Automate Stochastic Optimization](https://papers.neurips.cc/paper_files/paper/2019/hash/e1054bf2d703bca1e8fe101d3ac5efcd-Abstract.html). Related statistical learning-rate adaptation. The repository uses its own displacement tests and policy.
