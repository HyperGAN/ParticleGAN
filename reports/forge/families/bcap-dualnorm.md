<!-- Generated Forge family report -->

# BCAP dualnorm (experimental starting point)

[← Family leaderboard](../technique-inventory.md) · [Capabilities by question](../capabilities/README.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `recipe-prior-refactor-bcap-pure-v1` |
| Distinct full-suite outcomes | **7 PASS** · **8 FAIL** · 62 not measured (of 77 distinct tests; fixed list `technique-inventory-full-suite-2026-12-16`) |
| Counted view requirements | Tier 1: 16/31 (3 not run) · Tier 2: 0/72 (72 not run) · Tier 3: 0/7 (7 not run) · Tier 4: 0/0 · Total: 16/110 (82 not run) |
| DCGAN r256 speed | [3,116.94 ms/step](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_r256-cc9cb926156132e3.json) |
| Screening status | Measured (8 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) |

### Quickstart

Public preset: `bcap`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

recipe = get_recipe('bcap', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions)

## Technique overview

BCAP with public Recipe.optimizer_family=dualnorm. The focused study changes only the optimizer rule and its rates from current pure BCAP. It retains the relativistic objective, fixed real/fake cap penalty and each task-owned auxiliary objective. Outcomes remain pending until compatible ordinary receipts are measured.

<a name="how-it-addresses-laws"></a>

## How BCAP dualnorm (experimental starting point) addresses the current laws

> *"We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Working theory of adversarial learning](../../../docs/theory-laws.md).

These mechanisms describe the recipe's design. Check the test results to see where it worked.

| Law | Mechanism coverage | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) | No mechanism described | Task-declared prior with sampled-row normalized steps only (no adaptive chart or prior regularizer) |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | Partial mechanism | Fixed real/fake one-sided squared L2 input-gradient cap (RoR) |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | No mechanism described | Standard scalar adversarial critic loss only (no transport horizon, orphan rescue, or fiber bank) |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies) | Partial mechanism | Zero-momentum DualNorm polar orthogonalization + per-offset conv + direction_blend |

<a name="mechanism-law1"></a>

### Law 1 — Representational & Chart Economy (No mechanism described)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

- **Mechanism:** Task-declared prior with sampled-row normalized steps only (no adaptive chart or prior regularizer)
- **How it works:** Updates only sampled rows of `prior.z` via independent normalized-gradient steps without constructing a multimodal prototype atlas, pullback isometry, or latent spread regularizer.
- **Known limits:** Continuous pushforwards of unimodal or unregularized priors bridge separated valleys and lose rare-mode or unequal-width fidelity (`vector_unequal_mass`, `img_bars4`, `img_blobs4`).

<a name="mechanism-law2"></a>

### Law 2 — Potential Force & Dissipation Geometry (Partial mechanism)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

- **Mechanism:** Fixed real/fake one-sided squared L2 input-gradient cap (RoR)
- **How it works:** Retains BCAP's fixed `lambda=1, kappa=1` one-sided squared L2 penalty on real and fake critic input gradients via exact RoR without an EMA critic anchor.
- **Known limits:** Exact zero normal-direction curvature (`mu_D = 0.0`) on `||grad D||_2 < 1` leaves pure adversarial games orbiting without an independent contraction mechanism (P3); omits a zero-mean logit gauge anchor and incurs expensive exact RoR double-backward cost on high-resolution Conv2d.

<a name="mechanism-law3"></a>

### Law 3 — Observation, Metric & Fiber Identifiability (No mechanism described)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

- **Mechanism:** Standard scalar adversarial critic loss only (no transport horizon, orphan rescue, or fiber bank)
- **How it works:** Uses scalar non-saturating or paired relativistic adversarial losses with no conformal local horizon, no beyond-horizon orphan macro-transport, and no conditional fiber bank.
- **Known limits:** Cannot identify multi-scale mode widths, beyond-horizon shifted modes, or sparse-stratum conditional variance; fails heteroscedastic vector tasks and DDGAN chains.

<a name="mechanism-law4"></a>

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Partial mechanism)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

- **Mechanism:** Zero-momentum DualNorm polar orthogonalization + per-offset conv + direction_blend
- **How it works:** Preconditions matrix weights via smoothed polar orthogonalization `sqrt(max(1, fan_out/fan_in)) * polar(g)` (Law 4.2), normalizes bias vectors and sampled prior rows independently, blends conflicting protected objectives, and runs 1:1 alternation with `mu = 0` at constant learning rates.
- **Known limits:** Lacks realized generator pushforward secant trust (4.1/4.3), lacks dynamic-1e-38 scale and settling control (4.4), and `mu_D = 0` provides no normal-direction rotational dissipation (4.5); exact SVD on large matrices is slow on DCGAN r256.

## Update loop diagram

```mermaid
flowchart TD
    Batch["Real x & Task Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Batch --> BCap["Law 2: Fixed One-Sided BCAP Penalty (lambda=1, kappa=1, RoR)"]
    Gen --> BCap
    BCap --> StepD["Law 4.2: DualNorm Polar Step on D (mu=0, lr_D=0.018)"]
    StepD --> ReGen["Resample z ~ P, Recompute y = G(z)"]
    ReGen --> GLoss["Adversarial_G + Task Aux Losses"]
    GLoss --> Blend["Law 4: direction_blend + DualNorm Polar G & RowNorm Prior"]
    Blend --> Batch
```

## Simplified pseudocode

G is the generator, E an encoder when present, D the critic, P the task-declared prior, g the loss gradient, m a momentum buffer, mu its coefficient, eta_P the player step size and epsilon the numerical floor. G and E share one player for global normalization. All updates descend their existing public losses.

```text
For each unchanged task update:
  Compute the existing critic loss plus fixed BCAP penalty; backpropagate D.
  Apply the selected optimizer rule to D.
  Compute the existing G/E/prior loss through the updated critic, retaining task auxiliary terms.
  Record actual G-sampled prior rows when the selected optimizer consumes a row mask.
  Apply the selected optimizer rule to G/E/prior.
  Apply the existing schedule multiplier and score with the frozen task sampling/evaluation law.
Selected rule: For matrix weights, use momentum m=mu*m+g and the polar update sqrt(max(1, fan_out/fan_in))*polar(m). Normalize bias/vector momentum per tensor. Skip matrix gradients below epsilon. Sampled prior rows receive independent normalized-gradient steps with no momentum; unsampled rows do not move. No Adam components.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Current BCAP paired relativistic logistic; joint hosts retain their explicit two-stream generator/encoder objective and existing auxiliary terms. |
| Optimizer | For matrix weights, use momentum m=mu*m+g and the polar update sqrt(max(1, fan_out/fan_in))*polar(m). Normalize bias/vector momentum per tensor. Skip matrix gradients below epsilon. Sampled prior rows receive independent normalized-gradient steps with no momentum; unsampled rows do not move. No Adam components. |
| Learning rates and annealing | etaG in {0.003, 0.01, 0.03, 0.1}, D/G=1.5, absolute etaPrior=0.03. Positive mu in {0.5, 0.9}; mu=0 has a separate structural base/search. The BCAP baseline schedule has network/prior floors 1, so its declared schedule multiplier stays constant; changing the optimizer does not change that shape. |
| Parameter-gradient clipping | No added parameter-gradient clipping. Normalization defines the optimizer step; the existing BCAP term remains a loss penalty on critic input gradients. |
| Critic penalties and anchors | Unchanged b_cap coefficient 1 and cap 1, applied to real/fake L2 input-gradient norms; no added critic anchor. |
| Damping and update guards | Existing BCAP disables A2, direct-particle gain and critic spike guard; no replacement intervention is introduced. |
| Training and sampling noise | Zero additive training input/output noise. Task-declared prior sampling, named streams and data batches remain unchanged. |
| Parameter averaging and serving | Current BCAP EMA decay 0 and live serving/scoring; this focused study does not substitute the pasted historical EMA/cosine example recipe. |

## Configuration differences

- The initial optimizer campaign has exactly 41 whole recipes and reserves 103320 seconds (2520 per recipe); every recipe retains all six required Tier 1 tasks plus the existing diagnostic.
- Each candidate uses one global configuration across tasks, protocol seed 0 and the public deterministic initializer. Independent runnable current-tier peers finish despite another required failure.
- No measured result or qualification is inferred from these mechanism descriptions. Existing task failures, archived source cohorts and the incumbent remain intact.
- Five-seed inference, the R1/R2 axis, native examples and width/depth transfer are deferred by the focused study scope; P1-P6 cannot be statistically falsified by this screen.
- Consult the single current goal leaderboard reports/forge/technique-inventory.md and the registered search for compatible measured results.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/optim/dualnorm.py](../../../particlegan/optim/dualnorm.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [particlegan/gan_loss.py](../../../particlegan/gan_loss.py)
- [particlegan/grad_regularizers.py](../../../particlegan/grad_regularizers.py)
- [configs/forge/ideas/bcap-dualnorm-momentum-v1.json](../../../configs/forge/ideas/bcap-dualnorm-momentum-v1.json)
- [configs/forge/searches/bcap-optim-dualnorm-momentum-tier1-v1.json](../../../configs/forge/searches/bcap-optim-dualnorm-momentum-tier1-v1.json)
- [configs/forge/campaigns/bcap-dualnorm-tier1-v1.json](../../../configs/forge/campaigns/bcap-dualnorm-tier1-v1.json)
- [reports/forge/technique-inventory.md](../technique-inventory.md)
- [configs/forge/ideas/bcap-dualnorm-zero-v1.json](../../../configs/forge/ideas/bcap-dualnorm-zero-v1.json)
- [configs/forge/searches/bcap-optim-dualnorm-zero-tier1-v1.json](../../../configs/forge/searches/bcap-optim-dualnorm-zero-tier1-v1.json)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

**Configuration detail for [BCAP](bcap-pure.md).** Its optimizer or settings do not create a separate solution family. This page preserves the original configuration evidence and diagnostics.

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
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_r32: 32², B16, W64 | COMPLETE | 276.43 / 282.10 | 57.75 | 223.12 / 278.00 | clear | `b23130f46ae9` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_r32-3f21c7a46fffbfde.json) |
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_r64: 64², B16, W64 | COMPLETE | 602.43 / 651.93 | 26.22 | 295.46 / 404.00 | clear | `8224f2b29e8f` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_r64-d4b8614586dede76.json) |
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_w128: 64², B16, W128 | COMPLETE | 1,479.06 / 1,951.69 | 10.29 | 674.18 / 1,066.00 | clear | `dea8c1563dc2` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_w128-ff97a92f38c59325.json) |
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_b64: 64², B64, W64 | COMPLETE | 671.12 / 674.22 | 95.53 | 521.22 / 714.00 | clear | `29a528c7ad6b` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_b64-e4e3cbf54e493633.json) |
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_r128: 128², B16, W64 | COMPLETE | 2,071.28 / 2,288.82 | 7.57 | 598.24 / 806.00 | clear | `fb14c59178bb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_r128-d62c92a44ab8db38.json) |
| bcap-dualnorm · `recipe-prior-refactor-bcap-pure-v1` | dcgan_performance_r256: 256², B16, W64 | COMPLETE | 3,116.94 / 3,390.28 | 5.04 | 2,086.28 / 2,282.00 | clear | `5b379f921afb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bcap-dualnorm-dcgan_performance_r256-cc9cb926156132e3.json) |

<a name="cohort-cuda-09ccd56831f0"></a>

## CUDA results

Runtime: **cuda**. Selected configuration: [recipe-prior-refactor-bcap-pure-v1](../../../configs/forge/ideas/recipe-prior-refactor-bcap-pure-v1.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 27, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `bf6cb960e5101bce729b233e81a143124418b1401b4beef9f723e5d27c95d1f8`. Candidate revision: `ca786846ff26e39ff08b7232dd2b46eb0601f4201417d49bc0be270cdb120b48`. Runtime cohort: `ff90c07119c880d2aeac5ae5465524ef1e42e26f363882fb3f9fa5d2ef81ef95`.

[Frozen numerical evidence](../technique-evidence/c4000402c6e0bd3b3f983a08429a0f69a604588ec03dd49049fb49b058843f43.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: recorded_source_measurement. Recorded source-bound original measurement retained; stale against current task contracts. No current measurement, qualification reuse or comparable live ranking. Original selection: Retain the previously selected configuration in its verified new-policy source cohort; no outcome-based recipe reselection, qualification transfer or default adoption.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | [3/5](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) | [0/2 (2 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4) | [3/18 (13 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | — |
| [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [7/14 (3 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | [0/28 (28 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | [0/3 (3 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | [7/45 (34 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [0/32 (28 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-held) |
| [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison) | [2/4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-4) | [2/16 (12 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison) | — |
| [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | [2/4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4) | [2/16 (12 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | — |
| [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage) | [2/4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-4) | [2/15 (11 not run)](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-09ccd56831f0-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | DIAG_PASS | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-09ccd56831f0-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | DIAG_PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | DIAG_PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | DIAG_PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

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
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | diagnostic | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | diagnostic | UNKNOWN | matches recorded run |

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
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | DIAG_PASS | matches recorded run |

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
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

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
| [two_player_balance_windows](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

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

**discriminator_stability — revision 27**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **14 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 15 / 0 / 13**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (18 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | required | FAIL | matches recorded run |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | required | PASS | matches recorded run |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | required | PASS | matches recorded run |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | required | FAIL | matches recorded run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | required | PASS | matches recorded run |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (44 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | matches recorded run |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | required | UNKNOWN | matches recorded run |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | required | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | required | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | DIAG_PASS | matches recorded run |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | matches recorded run |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [precision_gaussian_fp32](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | matches recorded run |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | matches recorded run |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (13 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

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
| [cap_encoder_posterior_odds](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | matches recorded run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | diagnostic | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | matches recorded run |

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
| [functional_trust_trajectory](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | matches recorded run |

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
| [grid25_energy_to_quality](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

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
| [matched_hex_codebook_noise](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |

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
| [mixed_derivative_r1r2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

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
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | diagnostic | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | matches recorded run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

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
| [rotated_critic_mode_recovery](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27"></a>

## slider_coverage_rev27

**slider_coverage_rev27 — revision 1**. [View declaration](../../../configs/forge/views/slider_coverage_rev27.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 7-task slider-coverage diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (7 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-4"></a>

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
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | matches recorded run |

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
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | matches recorded run |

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
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | diagnostic | PASS | matches recorded run |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | diagnostic | PASS | matches recorded run |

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**bn_dcgan_rgb32_b256_diagnostic: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-10a88aa93ccce17fdc479ddd](../records/readout-10a88aa93ccce17fdc479ddd.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det"></a>

### cap_cond_fiber_bipolar_det

**cap_cond_fiber_bipolar_det: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json) · [Experiment page](../experiments/cap_cond_fiber_bipolar_det.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization"></a>

### cap_cond_finite_sample_memorization

**cap_cond_finite_sample_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json) · [Experiment page](../experiments/cap_cond_finite_sample_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal"></a>

### cap_cond_secant_and_thermal

**cap_cond_secant_and_thermal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_secant_and_thermal.json) · [Experiment page](../experiments/cap_cond_secant_and_thermal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_curved_normal_dissipation thresholds: normal_harmonic_ptp <= 0.14, eq_normal_grad_decay <= 0.65

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.0147113 |
| critic_normal_grad_med | 0.236387 |
| critic_whitened_slope_med | 0.231541 |
| critic_whitened_slope_p99 | 1.11235 |
| eq_normal_grad_decay | 1.00003 |
| final_min_margin | -0.538503 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| min_margin | -0.541375 |
| normal_harmonic_ptp | 0.129121 |
| normal_rms_tail | 0.0667222 |
| step | 1000 |
| suffix_min_margin | -0.541375 |

[Compact metrics and receipt provenance](../technique-receipts/de099616f38f4741b190cd9becf302a7.json)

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank"></a>

### cap_highd_cond_fiber_bank

**cap_highd_cond_fiber_bank: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_highd_cond_fiber_bank.json) · [Experiment page](../experiments/cap_highd_cond_fiber_bank.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-pareto_conflict-tier-1).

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

**cap_pure_adversarial_rotation: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_pure_adversarial_rotation thresholds: live_mean_err <= 0.15, live_std_ratio_err <= 0.3, rot_tail_ptp <= 0.15

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.00820121 |
| final_min_margin | -0.402469 |
| finite_fraction | 1 |
| live_mean_err | 0.21037 |
| live_std_ratio_err | 0.0239571 |
| min_margin | -0.657885 |
| rot_final_theta_err | 0.218652 |
| rot_radius_ratio | 0.262107 |
| rot_tail_ptp | 0.17168 |
| step | 800 |
| suffix_min_margin | -0.657885 |

[Compact metrics and receipt provenance](../technique-receipts/623b34987c10404a9d918928f5250d55.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization"></a>

### cap_small_batch_critic_generalization

**cap_small_batch_critic_generalization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json) · [Experiment page](../experiments/cap_small_batch_critic_generalization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_temporal_shock_and_cold_wakeup thresholds: shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3, wakeup_modes == 4, wakeup_hq >= 0.85

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | -0.946002 |
| finite_fraction | 1 |
| min_margin | -7.00169 |
| shock_hq | 0.0458984 |
| shock_modes | 1 |
| shock_var_ratio_err | 0.195601 |
| step | 1000 |
| suffix_min_margin | -7.00169 |
| wakeup_excursion_ratio | 1.04775 |
| wakeup_hq | 0.900391 |
| wakeup_modes | 4 |

[Compact metrics and receipt provenance](../technique-receipts/82d99dc520da42eeb2ca71e2726ee6fd.json)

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

**cgan_overlapping_classes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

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

**Recorded outcome** · declared state/horizon/cadence/restart comparisons agree; source audit bound

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/fd7251af94824045a3fdc44a0dd8a2cb.json)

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f878dc3aade4f1e6cc109a58](../records/readout-f878dc3aade4f1e6cc109a58.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f878dc3aade4f1e6cc109a58](../records/readout-f878dc3aade4f1e6cc109a58.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f878dc3aade4f1e6cc109a58](../records/readout-f878dc3aade4f1e6cc109a58.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f878dc3aade4f1e6cc109a58](../records/readout-f878dc3aade4f1e6cc109a58.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

**fl_law1_aniso_unequal_modes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law1_highd_rank_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law1_noisy_atomic_codebook_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law2_deriv_smooth_vit: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law2_groupnorm_and_vit_sprites_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law2_pure_adversarial_codim1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

**fl_law3_highd_orphan_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law41_trust_rare1pct_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law42_deep_resbn_and_conv1x1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law42_swap_deep_critic_16l: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law44_two_scale_stationary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

**fl_law4_bn_conv_stability: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-10a88aa93ccce17fdc479ddd](../records/readout-10a88aa93ccce17fdc479ddd.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law4_cond_resbn_conv1x1_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-10a88aa93ccce17fdc479ddd](../records/readout-10a88aa93ccce17fdc479ddd.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law4_cond_swap_deep_critic_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

**fl_law5_energy_action_frontier: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**fl_law5a_masked_obs_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**fl_law5b_intrinsic_subspace_d64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1).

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

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.241607 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.513237 | <= 0.2 | FAIL |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.03587 | <= 1.2 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/8783e84c218442c1aa2f647e06981c3b.json)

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**img_intensity2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **12**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/33be6e3c971346bab4f3dc6f8aad9ccf.json)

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

**interp_img_patch_shift: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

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

**Recorded outcome** · failed interp_sparse_arc thresholds: endpoint_hq >= 0.85, interp_hq >= 0.8, interp_arc_bins >= 22

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.35 |
| edge_count | 27 |
| endpoint_arc_bins | 14 |
| endpoint_hq | 0.875 |
| final_min_margin | 0.0294118 |
| finite_fraction | 1 |
| interp_arc_bins | 29 |
| interp_hq | 0.876543 |
| interp_mean_dist | 0.0407515 |
| midpoint_novelty | 0.413979 |
| min_margin | -0.354839 |
| output_knn_interp_hq | 0.821429 |
| step | 900 |
| suffix_min_margin | -0.354839 |

[Compact metrics and receipt provenance](../technique-receipts/8b6473f73734431da08e22f96f9eeccf.json)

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1).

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

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.881384 | <= 1 | PASS |
| component_max_eigen_ratio | 1.11952 | <= 4 | PASS |
| component_min_eigen_ratio | 0.228609 | >= 0.1 | PASS |
| mass_tv | 0.0480957 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.98877 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 0.999023 | >= 0.98 | PASS |
| reconstruction_mse | 0.00921536 | <= 0.025 | PASS |

Recorded terminal passing observations: **12**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/0daea395970940fc985a6761f44cd76d.json)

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

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00589326 | <= 0.025 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/2b48e75518bf42cbbd3c1c8f22c10a35.json)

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

**model_misgan_four_mode: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**model_vae_categorical: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.936279 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.0637207 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 5.57744e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.940918 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.065918 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.692575 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.0106148 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 215.261 | >= 5 | PASS |

Recorded terminal passing observations: **14**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/b92bc49428484adbb0b6aef1c35b801b.json)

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

**model_vae_hard: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 1 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.00366211 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 8.88178e-16 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.999023 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.00439453 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 2.50918 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00221951 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 1027.79 | >= 5 | PASS |

Recorded terminal passing observations: **14**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/4c195ebfc2e747c2a5c31f27c91eba05.json)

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

**nash_overpowered_critic_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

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

**nash_overpowered_generator_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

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

**nash_unequal_width_hostile_imbalance: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.492895 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.423194 | >= 0.15 | PASS |
| hq | 0.94043 | >= 0.85 | PASS |
| mass_tv | 0.0576172 | <= 0.15 | PASS |
| max_component_spill | 0.160173 | <= 0.05 | FAIL |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9834f354cba548b79fe3210a0314620c.json)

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

**ring16_bigan_continuous: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-09ccd56831f0-experiment-staggered100"></a>

### staggered100

**staggered100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**t3_iso_beyond_horizon_init: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed t3_iso_beyond_horizon_init thresholds: mass_tv <= 0.12

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.659648 |
| core_min_eigen_ratio | 0.0155732 |
| critic_grad_med | 0.156038 |
| final_min_margin | 0.0105299 |
| finite_fraction | 1 |
| hq | 0.929688 |
| init_control_modes | 2 |
| mass_tv | 0.117188 |
| min_margin | -0.0416667 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | -0.0416667 |

[Compact metrics and receipt provenance](../technique-receipts/4cb7bac559a94a9ca773c99fc08d588d.json)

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

**t3_iso_scale_mass_8x: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed t3_iso_scale_mass_8x thresholds: core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.578863 |
| core_min_eigen_ratio | 0.0983865 |
| critic_grad_med | 0.176699 |
| final_min_margin | -0.781363 |
| finite_fraction | 1 |
| full_component_covariance_error | 0.795853 |
| hq | 0.994141 |
| mass_tv | 0.0290625 |
| min_margin | -0.781363 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | -0.781363 |

[Compact metrics and receipt provenance](../technique-receipts/938b73c64c62498498fb4f5257693d8b.json)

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

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1).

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

**vector_anisotropic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**vector_overlap: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**vector_spiral: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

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

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

**vector_unequal_width: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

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

**Recorded outcome** · recomputed the declared final zero-tanh bounds

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.0020232 | <= 0.005 | PASS |
| p99_abs_error | 0.00801609 | <= 0.025 | PASS |
| rms_error | 0.00269448 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/78f0612769b94800a836459734f99de7.json)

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

## CUDA results

Runtime: **cuda**. Selected configuration: [bcap-dualnorm · 7beb7378d81d](../../../configs/forge/configurations/bcap-dualnorm--7beb7378d81dc3be2c648438661e0376fe2805298232f5c2398be835ddaad6f9.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 27, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `d276c5a7344fab6ec5de7b314d3982af5b0ef8027c8b89c01376ae366844a9cb`. Candidate revision: `e90fc925c996dccff3a054913a040cd4b3b76023972294062139fe5815d7db50`. Runtime cohort: `3d893da675b93bf5455b1e4cfce6a61ea5f6a4847613c80a985e1a2cfb497533`.

[Frozen numerical evidence](../technique-evidence/83f549889bf36b44bda98c8fe4c0f1600ef0cdd1d12c529f9e480ffcfdc93512.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Preserve the exact archived revision-7 measurement and its original policy qualification; no current-policy measurement or default-adoption credit.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous) | [1/5 (4 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) | [0/2 (2 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-4) | [1/18 (17 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous) | — |
| [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability) | [1/14 (13 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | [0/28 (28 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | [0/3 (3 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | [1/45 (44 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability) | [0/32 (32 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-held) |
| [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-4) | [0/16 (16 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison) | — |
| [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-4) | [0/16 (16 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer) | — |
| [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-4) | [0/15 (15 not run)](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-c195899a64af-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | PASS | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | changed since run |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) | UNKNOWN | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-c195899a64af-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | diagnostic | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | diagnostic | UNKNOWN | changed since run |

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
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-c195899a64af-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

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
| [two_player_balance_windows](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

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

**discriminator_stability — revision 27**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **14 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 15 / 0 / 13**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (18 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (44 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (13 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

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
| [cap_encoder_posterior_odds](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [functional_trust_trajectory](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [grid25_energy_to_quality](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [matched_hex_codebook_noise](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [mixed_derivative_r1r2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-c195899a64af-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-staggered100) | required | UNKNOWN | changed since run |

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
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_width) | diagnostic | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [rotated_critic_mode_recovery](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-c195899a64af-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-c195899a64af-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Used by: [encoder_posterior_odds / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-encoder_posterior_odds-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [paired_scale_critic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-paired_scale_critic-tier-1).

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

Used by: [pareto_conflict / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-pareto_conflict-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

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

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · declared state/horizon/cadence/restart comparisons agree; source audit bound

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/5025a283230e4a99b5cf862b2dae9973.json)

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

Used by: [cpu_step_resources / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-cpu_step_resources-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-dcgan_performance-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [functional_trust_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-functional_trust_diagnostic-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-global_minima_stretch-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [grid25_energy_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-grid25_energy_diagnostic-tier-1).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Used by: [paired_arc_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-paired_arc_diagnostic-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-particle_interpolation_stretch-tier-1).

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

Used by: [matched_codebook_noise_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-matched_codebook_noise_diagnostic-tier-1).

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

Used by: [mixed_derivative_fidelity / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-mixed_derivative_fidelity-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-misgan-bispf-research-v1-tier-1).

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

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-vaegan_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4_imbalance_nash_stretch-tier-1).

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

Used by: [operator_realization_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-operator_realization_diagnostic-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2).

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

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4).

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

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-3).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [rotated_critic_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-c195899a64af-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-slider_coverage_rev27-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t3_causal_isolation_stretch-tier-1).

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

Used by: [coupled_player_balance / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-coupled_player_balance-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-c195899a64af-t4-strange-architectures-v1-tier-1).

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

Runtime: **cuda**. Selected configuration: [bcap-dualnorm · 7beb7378d81d](../../../configs/forge/configurations/bcap-dualnorm--7beb7378d81dc3be2c648438661e0376fe2805298232f5c2398be835ddaad6f9.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 27, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `f1755b1b5538901ffd4882f196bfd475030b06df16fd940c9b839eff86dc8226`. Candidate revision: `6430011183321a16041366052d5b572f377c402230cd76804ca14634296b81db`. Runtime cohort: `379559f2c6894ee7dba43bfd13b755a3f963dd4be2f479b538a5e2ad2da2f0be`.

[Frozen numerical evidence](../technique-evidence/e09c650155820e13454549d67238e1ea27df10061265a297c3311087afbcf921.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: historical_incumbent. Preserve the exact archived revision-5 measurement and its original policy qualification; no current-policy measurement or default-adoption credit.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | [1/5 (4 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) | [0/2 (2 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-4) | [1/18 (17 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous) | — |
| [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [1/14 (13 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | [0/28 (28 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | [0/3 (3 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | [1/45 (44 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability) | [0/32 (32 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-held) |
| [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-4) | [0/16 (16 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison) | — |
| [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) | [0/1 (1 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-4) | [0/16 (16 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer) | — |
| [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage) | [0/4 (4 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | [0/11 (11 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-3) | [0/0](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-4) | [0/15 (15 not run)](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-0d83d78027c5-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | PASS | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | changed since run |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2), [quality_coverage](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) | UNKNOWN | changed since run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | [clockfree_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3), [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3), [formulation_comparison](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3), [host_profile_transfer](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | [discriminator_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-0d83d78027c5-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_realize_width_trust_kreiss](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_chart_smooth_and_atomic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_dissip_codim1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_narrow_trust_kreiss](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | diagnostic | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | diagnostic | UNKNOWN | changed since run |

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
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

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
| [two_player_balance_windows](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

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

**discriminator_stability — revision 27**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **14 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 15 / 0 / 13**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (18 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_gan_multimodal](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_ae_gan_multimodal) | required | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | required | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | required | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | required | UNKNOWN | recorded definition unavailable |
| [model_ae_reconstruction](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_ae_reconstruction) | required | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_curved_normal_dissipation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (44 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | required | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | required | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | required | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5a_masked_obs_recovery](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_nvfp4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid25_convergence_efficiency](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_14k) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (13 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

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
| [cap_encoder_posterior_odds](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | diagnostic | UNKNOWN | changed since run |
| [bytegan_hypercube8](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bytegan_bigan_dictionary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | diagnostic | UNKNOWN | changed since run |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [fl_law41_trust_rare1pct_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [functional_trust_trajectory](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | recorded definition unavailable |
| [global_minima_lp_polytope](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [grid25_energy_to_quality](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |
| [img_bars4_residual16_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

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
| [matched_hex_codebook_noise](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [mixed_derivative_r1r2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_sparse_arc) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_img_patch_shift](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | recorded definition unavailable |
| [interp_saddle_barycentric](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_stripes2) | required | UNKNOWN | changed since run |
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-0d83d78027c5-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | required | UNKNOWN | changed since run |
| [vector_anisotropic](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_anisotropic) | required | UNKNOWN | changed since run |
| [vector_overlap](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_overlap) | required | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_spiral) | required | UNKNOWN | changed since run |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | required | UNKNOWN | changed since run |
| [img_intensity2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_intensity2) | required | UNKNOWN | changed since run |
| [img_blobs4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_blobs4) | required | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | required | UNKNOWN | changed since run |
| [rotated100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated100) | required | UNKNOWN | changed since run |
| [staggered100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-staggered100) | required | UNKNOWN | changed since run |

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
| [gaussian1d_smoke_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring16_acquisition_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_width) | diagnostic | UNKNOWN | changed since run |
| [vector_unequal_mass_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-img_bars4) | diagnostic | UNKNOWN | changed since run |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [ddgan_gaussian_chain_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [rotated_critic_mode_recovery](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_cond_carrier_lockdown](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [t3_iso_scale_mass_8x](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_scale_mass_8x) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [zero_tanh_smoke](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-zero_tanh_smoke) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100) | diagnostic | UNKNOWN | changed since run |
| [grid100_mlp16_10k](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [nash_overpowered_critic_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_generator_ring16](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_vae_hard](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_hard) | diagnostic | UNKNOWN | recorded definition unavailable |
| [model_vae_categorical](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-experiment-model_vae_categorical) | diagnostic | UNKNOWN | recorded definition unavailable |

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-0d83d78027c5-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Used by: [encoder_posterior_odds / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-encoder_posterior_odds-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [paired_scale_critic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-paired_scale_critic-tier-1).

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

Used by: [pareto_conflict / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-pareto_conflict-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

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

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · declared state/horizon/cadence/restart comparisons agree; source audit bound

Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/d65c42ebe0954685a2fa89b10da95364.json)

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

Used by: [cpu_step_resources / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-cpu_step_resources-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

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

Used by: [dcgan_performance / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-dcgan_performance-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [functional_trust_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-functional_trust_diagnostic-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-global_minima_stretch-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [grid25_energy_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-grid25_energy_diagnostic-tier-1).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [bcap_convolution_images / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Used by: [paired_arc_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-paired_arc_diagnostic-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-particle_interpolation_stretch-tier-1).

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

Used by: [matched_codebook_noise_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-matched_codebook_noise_diagnostic-tier-1).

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

Used by: [mixed_derivative_fidelity / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-mixed_derivative_fidelity-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-misgan-bispf-research-v1-tier-1).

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

Used by: [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-vaegan_coverage-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4_imbalance_nash_stretch-tier-1).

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

Used by: [operator_realization_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-operator_realization_diagnostic-tier-1).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2).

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

Used by: [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4).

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

Used by: [clockfree_continuous / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-3).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [rotated_critic_diagnostic / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-0d83d78027c5-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-slider_coverage_rev27-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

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

Used by: [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t3_causal_isolation_stretch-tier-1).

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

Used by: [coupled_player_balance / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-coupled_player_balance-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [clockfree_continuous / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bcap-dualnorm.md#cohort-cuda-0d83d78027c5-t4-strange-architectures-v1-tier-1).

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

This technique is repository-specific; no dedicated paper reference is declared. Its implementation and recipe sources are linked above.
