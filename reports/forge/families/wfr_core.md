<!-- Generated Forge family report -->

# WFR-Core

[← Family leaderboard](../technique-inventory.md) · [Explore by Laws](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `wfr-core` |
| Distinct full-suite outcomes | **19 PASS** · **35 FAIL** · 12 not measured (of 66 distinct tests; fixed list `technique-inventory-full-suite-2026-12-02`) |
| Counted view requirements | Tier 1: 18/28 · Tier 2: 29/72 (1 not run) · Tier 3: 1/7 (2 not run) · Tier 4: 0/0 · Total: 48/107 (3 not run) |
| DCGAN r256 speed | 41.67 ms/step |
| Screening status | Measured (35 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `wfr_core`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

# Minimal first-principles WFR-Core M2.2 family (1,655 LOC, RpGAN + fwAD/MATH-SDPA RoR + Sharp Sinkhorn + ME-Adam).
recipe = get_recipe('wfr_core', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

WFR-Core M2.2 (`preset="wfr_core"`, candidate `wfr-core`, clean-slate `1,655 LOC` across 7 acyclic modules under `particlegan/_wfr_core/` plus 33 LOC facade `particlegan/wfr_core.py`, zero legacy sibling imports, zero `svd`/`eigh`/`pinv`/`torch.compile`/weighted-`bincount`, zero eval-mode hooks, zero new `Recipe` fields = 179 exact, strictly clock-free `SCHEMA_VERSION = 2` checkpointing) implements a unified scale-equivariant Wasserstein-Fisher-Rao saddle action coupling Relativistic Paired GAN (RpGAN), exact `fwAD` + Frobenius normal-bundle probe + `SDPBackend.MATH` Rayleigh-Ritz RoR potential regularization, isotropic sharp debiased Sinkhorn + deterministic 4x4 spatial pool + 2D-simplex chart + PT-Resid continuous conditional fiber transport, and Mantissa-Exponent Adam (`ME-Adam`, `lr=8e-4`, `d_lr_mult=1.15`, `prior_lr_mult=50.0`, `betas=(0.5, 0.999)`, `d_betas=prior_betas=(0.0, 0.999)`, `6.0 B/p` avg conv state) with depth-gated (`L>=8`) FP32 Quintic Polar (`optimizer_smoothing=0.05`). `DEFAULT_RECIPE = "axiom"` remains untouched and `default_adoption: false` applies pending full official Forge screening and calibration.

<a name="how-it-addresses-laws"></a>

## How WFR-Core addresses the current laws

> *"Our goal is not to preserve the four laws. Our goal is to discover the laws of learning, even if doing so ultimately requires abandoning the current four."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Explore by Laws hub](../LAWS_HUB.md) · [Current laws framework](../../../docs/four-laws.md).

| Law | Status | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/four-laws.md) | 🟡 Partial | Isotropic warm-started (8,6) sharp debiased Sinkhorn + 64-slice critic-guided SW2 (d<=64) + 4x4 spatial pooled Feydy Sinkhorn (4D d>64) + sparse zero-sigma 1D-edge & 2D-simplex triangle barycenter chart smoothness |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/four-laws.md) | ✅ Addressed | RpGAN + 0.1 zero-mean logit gauge + exact alpha^0 data-chord (90%) and Frobenius-scaled normal (10%) fwAD R1/R2 (reg_coeff=0.05) with shared real-only Rayleigh-Ritz SDPBackend.MATH RoR fallback |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/four-laws.md) | ✅ Addressed | Unified transport covering co-observed masked energy, PT-Resid local-linear whitened continuous conditional fiber Sinkhorn, discrete conditional kernel energy, and symmetric Cholesky BiGAN Sinkhorn+SW2 |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/four-laws.md) | ✅ Addressed | Clean ME-Adam (betas=(0.5,0.999), d_betas=prior_betas=(0.0,0.999)) with 4x spike-clipped ramp tracking, 0.05*v_mean floor, bounded Glorot-depth scaling (cap 1.5), L>=8 FP32 Quintic Polar (0.05), and zero-pinv Pareto non-ascent |
| [Law 5: Finite-Action Physical Work Efficiency](../../../docs/four-laws.md) | ✅ Addressed | Compact 1,655 LOC core, 6.0 B/p avg conv optimizer state (zero D/prior m_unit), device-resident FP64 log2_ref, per-param fused _foreach fast path, 1-probe sub-batched fwAD, and BF16 channels-last Conv2d |

### Law 1 — Representational & Chart Economy (Partial)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

- **Mechanism:** Isotropic warm-started (8,6) sharp debiased Sinkhorn + 64-slice critic-guided SW2 (d<=64) + 4x4 spatial pooled Feydy Sinkhorn (4D d>64) + sparse zero-sigma 1D-edge & 2D-simplex triangle barycenter chart smoothness
- **How it works:** Replaces PrototypeAtlas and finite-difference pullback with a 512-point circular FIFO real reservoir, isotropic RMS standardization, warm-started (8,6) sharp debiased Sinkhorn (pure Feydy on 4D images and cascaded 4x4 spatial pools; 0.75 continuum-diag Sinkhorn + 0.25 64-slice critic-guided/Weyl-random W2^2 on vectors), and k=3-NN in-manifold 1D-edge Dirichlet + 2D-simplex triangle barycenter curvature/critic smoothness on discrete zero-sigma priors.
- **Known limits:** Open Law 1.1 gaps: global isotropic scaling omits per-mode local anisotropic covariance / Burg metric matching and explicit prototype splitting (prior_regularizer="coulomb", prior_reg=0.0 default), so strongly anisotropic multi-mode and high-D full-rank covariance tasks (fl_law1_aniso_unequal_modes, fl_law1_highd_rank_d32_v2, t3_iso_scale_mass_8x) remain honest open frontiers pending official Forge screening.

### Law 2 — Potential Force & Dissipation Geometry (Addressed)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

- **Mechanism:** RpGAN + 0.1 zero-mean logit gauge + exact alpha^0 data-chord (90%) and Frobenius-scaled normal (10%) fwAD R1/R2 (reg_coeff=0.05) with shared real-only Rayleigh-Ritz SDPBackend.MATH RoR fallback
- **How it works:** Eliminates central secants, EMA hinges, and d_eff/dim_x cliffs. Computes exact directional derivatives via 1-probe fwAD on MLPs/ConvNets using Frobenius normal scale s_frob = sqrt(s_iso * s_eff) (sub-batched on d>256) and falls back automatically to exact torch.autograd.grad RoR inside sdpa_kernel(SDPBackend.MATH) sharing real-only Rayleigh-Ritz tangent variance s_eff^2 across real/fake slopes for attention/ViT critics.
- **Known limits:** Pending full official Forge aligned-laws-v4 and discriminator_stability screening across all Law-2 tasks and high-resolution spatial critics.

### Law 3 — Observation, Metric & Fiber Identifiability (Addressed)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

- **Mechanism:** Unified transport covering co-observed masked energy, PT-Resid local-linear whitened continuous conditional fiber Sinkhorn, discrete conditional kernel energy, and symmetric Cholesky BiGAN Sinkhorn+SW2
- **How it works:** Detects strict zero-imputed binary masks via extract_masked_observation for disjoint-pair-safe co_observed_sq_dist backed by the R=512 (x, mask) FIFO reservoir; fits k<=48 ridge-regularized FP64 Cholesky local linear frames + residual whiteners (PT-Resid) for continuous conditional fibers without CPU syncs; aligns BiGAN (G(z), z) and (x, E(x)) continuously via Cholesky-whitened Sinkhorn + SW2.
- **Known limits:** Transport is gated to 0.0 on unmasked non-spatial d>64 tasks and on 4D images with C*16 > 64; full official Forge Law-3 cohort receipts are pending clean-commit execution.

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Addressed)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

- **Mechanism:** Clean ME-Adam (betas=(0.5,0.999), d_betas=prior_betas=(0.0,0.999)) with 4x spike-clipped ramp tracking, 0.05*v_mean floor, bounded Glorot-depth scaling (cap 1.5), L>=8 FP32 Quintic Polar (0.05), and zero-pinv Pareto non-ascent
- **How it works:** Preserves cross-step SNR equilibrium braking, 76-decade scale invariance, 1e4x single-step spike immunity, and row-local sparse prior updates without log2_damp collapse or eval_probe_forward trust loops; applies FP32 Quintic Polar only to deep (L>=8) 2D Linear and 4D 1x1 Conv2d layers while keeping 3x3/4x4 convs and BN on the fused _foreach fast path.
- **Known limits:** Full official Forge screening on deep 16-layer MLP/ResNet and scale-shock/NVFP4 tasks is pending clean-commit execution.

### Law 5 — Finite-Action Physical Work Efficiency (Addressed)

*Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?*

- **Mechanism:** Compact 1,655 LOC core, 6.0 B/p avg conv optimizer state (zero D/prior m_unit), device-resident FP64 log2_ref, per-param fused _foreach fast path, 1-probe sub-batched fwAD, and BF16 channels-last Conv2d
- **How it works:** Sheds PrototypeAtlas, CondFiberBank, 2*d_z pullback finite differences, and eval_probe_forward trust replays; uses d_betas=(0.0,0.999) and prior_betas=(0.0,0.999) to avoid momentum allocations on critic/prior while keeping 3x3/4x4 convs fused for lean step time and low J-to-PASS energy.
- **Known limits:** Official uncontended NVML J-to-PASS and DCGAN r256 throughput cohort receipts require clean-commit Forge screening runs.

## Update loop diagram

```mermaid
flowchart TD
    Data["Real batch x & Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Data --> CritD["RpGAN Critic D(x), D(stop_grad(y)) + R=512 FIFO Reservoir (Schema 2)"]
    Gen --> CritD
    CritD --> Law2["Law 2: Data-Chord + Frobenius Normal fwAD / MATH-SDPA Exact RoR R1+R2 + 0.1 Gauge"]
    Law2 --> StepD["Law 4: ME-Adam D Step (d_betas=(0,0.999), Glorot+Depth, L>=8 Polar)"]
    StepD --> Resample["Resample z ~ P, Recompute y = G(z)"]
    Resample --> Law13["Laws 1 & 3: Sharp Sinkhorn + 64-Slice SW2 / 4x4 Pool / PT-Resid / 2D-Simplex Chart"]
    Law13 --> Blend["Law 4: Streaming Zero-Pinv 2-Constraint Non-Ascent Projection"]
    Blend --> StepG["Law 4/5: ME-Adam G & Sparse Prior P Step"]
    StepG --> Data
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior in $`\mathbb{R}^{d_z}`$, $x$ a real batch, $y = G(z)$ a generated batch, $\mathcal{R}$ the circular FIFO real reservoir ($R=512$, checkpointed in `SCHEMA_VERSION = 2`), $`(s_{\mathrm{iso}}^2, s_{\mathrm{eff}}^2)`$ the isotropic and Rayleigh-Ritz tangent variances yielding Frobenius normal scale $`s_{\mathrm{frob}} = (s_{\mathrm{iso}} s_{\mathrm{eff}})^{1/2}`$, $`\mathcal{S}_{\varepsilon}`$ warm-started `(8, 6)` debiased sharp Sinkhorn divergence over isotropically standardized or locally parallel-transported coordinates, and $`(m_{\mathrm{unit}}, v_{\mathrm{unit}}, \log_2 s_{\mathrm{ref}})`$ the ME-Adam FP32 mantissas and shared FP64 device exponent.

**Scale-Equivariant Data-Chord + Frobenius Normal-Bundle Potential Penalty**

$$
R_{\mathrm{WFR}}(D) = \frac{\lambda_D}{2}\left(\mathbb{E}[(v_r^\top \nabla_x D)^2] + \mathbb{E}[(v_f^\top \nabla_y D)^2]\right) + \frac{\gamma}{2}(\bar{D}_r + \bar{D}_f)^2,\quad s_{\mathrm{frob}} = (s_{\mathrm{iso}}\thinspace s_{\mathrm{eff}})^{1/2}
$$

Evaluated via 1-probe fwAD on 90% real data-chords + 10% Frobenius-scaled normal probes (reg_coeff=0.05, gamma=0.1) with exact autograd.grad RoR fallback inside sdpa_kernel(SDPBackend.MATH) sharing real-only Rayleigh-Ritz s_eff^2 = ||G||_F^2 / tr(G) when fwAD is unsupported.

**Isotropic Sharp Debiased Sinkhorn + Critic-Guided SW2 & PT-Resid Fiber Transport**

$$
\mathcal{T}(P, Q) = \lambda_{\mathrm{tr}}\left(0.75\thinspace\mathcal{S}_{\varepsilon_{\mathrm{lo}}}(\tilde{P}, \tilde{Q}) + 0.25\thinspace\frac{1}{64}\sum_{k=1}^{64} W_2^2(\theta_k^\top \tilde{P}, \theta_k^\top \tilde{Q})\right)
$$

Uses R=512 FIFO reservoir isotropic RMS standardization with warm-started (8,6) sharp Sinkhorn scaled by 0.5/sqrt(d) on d<=64 vectors (pure Feydy Sinkhorn on 4D d<=64 and deterministic 4x4 spatial pools for 4D d>64 with C*16<=64; 0.0 on non-spatial d>64), extended to PT-Resid local-linear whitened continuous conditional fibers and 1D-edge + 2D-simplex sparse chart smoothness.

**Mantissa-Exponent Adam (ME-Adam) with Bounded Glorot-Depth Scaling & L>=8 Polar**

$$
\tilde{g}_t = \mathrm{ldexp}(g_t, -\log_2 s_{\mathrm{ref}}),\quad \Delta\theta_t = -\eta\thinspace s_{\mathrm{op}}(p)\thinspace\frac{\hat{m}_t}{\sqrt{\max(\hat{v}_t, 0.05\thinspace\bar{v}_t)} + \varepsilon}
$$

Clips >4x single-step gradient spikes outside beta2 EMA, preserves cross-step SNR braking and 76-decade scale invariance, uses d_betas=prior_betas=(0.0, 0.999) (6.0 B/p avg conv state), caps op_scale at 1.5, and applies depth-gated (L>=8) FP32 Quintic Polar (optimizer_smoothing=0.05) only to 2D Linear / 1x1 Conv2d layers.

## Simplified pseudocode

```text
Fix one unchanged global clock-free recipe (`preset="wfr_core"`, RpGAN, ME-Adam lr=8e-4, d_lr_mult=1.15, prior_lr_mult=50.0, betas=(0.5, 0.999), d_betas=prior_betas=(0.0, 0.999), optimizer_smoothing=0.05, strictly constant learning rates).
For each task-owned training update:
  Evaluate D(x) and D(stop_grad(y)) under RpGAN loss and push real low-D (d<=64), masked (x, mask), or continuous-conditioned (x, c) batches into the circular FIFO real reservoir (R=512, SCHEMA_VERSION=2).
  Compute scale-equivariant R1/R2 penalty (reg_coeff=0.05) + 0.1 zero-mean logit gauge using 1-probe data-chord (90%) + Frobenius-scaled normal (10%, s_frob = sqrt(s_iso * s_eff)) fwAD (sub-batched on d>256 images) with exact autograd.grad RoR fallback inside sdpa_kernel(SDPBackend.MATH) sharing real-only Rayleigh-Ritz s_eff^2 for attention/ViT critics.
  Step D via WFRCoreOptimizer (ME-Adam with d_betas=(0.0, 0.999), spike-clipped ramp tracking, homogeneous 0.05*v_mean cold-coordinate floor, bounded Glorot-width+depth scaling capped at 1.5, and depth-gated L>=8 FP32 Quintic Polar on 2D/1x1 layers).
  With D fixed in G-step mode, evaluate RpGAN g_loss plus WFRCoreTransport (0.0 on non-spatial d>64; 0.35*lambda_tr exact Feydy Sinkhorn on cascaded 4x4 spatial pools for 4D d>64 with C*16<=64; lambda_tr=0.35 isotropic warm-started (8,6) sharp Sinkhorn with pure Feydy on 4D d<=64 or 0.75 continuum-diag Sinkhorn + 0.25 64-slice critic-guided SW2 on d<=64 vectors; unified co-observed masked energy, PT-Resid local-linear whitened continuous conditional fiber, symmetric Cholesky BiGAN joint alignment, and sparse zero-sigma 1D-edge + 2D-simplex triangle barycenter chart smoothness).
  Project conflicting protected losses via streaming zero-pinv 1x1/2x2 non-ascent QP and step G, trainable prior P (row-local sparse updates), and optional encoder E via WFRCoreOptimizer.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Relativistic paired logistic loss (`loss="relativistic"`, RpGAN) augmented with `lambda_tr=0.35` WFRCoreTransport: strictly `0.0` on unmasked non-spatial `d > 64`; deterministic cascaded `F.avg_pool2d` to `4x4` + `0.35 * lambda_tr` exact Feydy-2019 debiased sharp Sinkhorn on 4D spatial images with `d > 64` and `C*16 <= 64`; isotropic warm-started `(8, 6)` sharp debiased Sinkhorn (`diag_med=False` on 4D `d <= 64`, `0.75` continuum-diagonal `diag_med=True` Sinkhorn + `0.25` 64-slice critic-guided/random `W_2^2` on `d <= 64` vectors); co-observed masked multi-scale energy; PT-Resid local-linear ridge-whitened continuous conditional fiber Sinkhorn (`k <= 48`) and discrete conditional kernel energy; symmetric Cholesky BiGAN joint Sinkhorn+SW2; and `chart_weight=0.25` sparse zero-sigma `k=3`-NN 1D-edge + 2D-simplex triangle barycenter chart smoothness. |
| Optimizer | WFRCoreOptimizer (`optimizer_family="wfr_core"`, `particlegan/_wfr_core/optimizer.py`): clean Mantissa-Exponent Adam (`betas=(0.5, 0.999)`, `d_betas=(0.0, 0.999)`, `prior_betas=(0.0, 0.999)`, `~6.0 B/p` average conv optimizer state across G and D with zero `m_unit` allocated whenever `beta1 == 0`) with device FP64 `log2_ref`, 4x spike-clipped sustained ramp tracking, homogeneous `0.05 * mean(v_hat)` cold-coordinate variance floor preserving cross-step SNR braking, row-local sparse prior updates, bounded Glorot-width+depth scaling (`op_scale` capped at `1.5`), depth-gated (`L>=8`) FP32 Quintic Polar (`optimizer_smoothing=0.05`) on 2D Linear and 4D `1x1` Conv2d layers with per-param fast-path split keeping `3x3`/`4x4` convs and BN fused, and zero-pinv streaming 2-constraint Pareto non-ascent. |
| Learning rates and annealing | Strictly constant (`lr_floor=1.0`, `network_lr_floor=1.0`): global base LR `8e-4`, critic multiplier `1.15`, prior multiplier `50.0`, modulated per layer by bounded Glorot width and depth (`op_scale` capped at `1.5`) with zero step-count annealing. |
| Parameter-gradient clipping | None. Spike immunity operates through ME-Adam's 4x relative RMS clipping outside the `beta2` EMA and clamped `log2_ref` shifts without hard gradient clipping or step-size damping collapse. |
| Critic penalties and anchors | Scale-equivariant R1/R2 potential regularizer (`critic_formulation="wfr_core"`, `reg_coeff=0.05`, `gamma_gauge=0.1`, `chord_mix=0.9`, `reg_every=1`): 1-probe `fwAD` primary on 90% real data-chords + 10% Frobenius-scaled normal probes (`s_frob = sqrt(s_iso * s_eff)`, sub-batched `max(8, B//4)` for `d > 256`) plus exact `torch.autograd.grad` RoR fallback inside `sdpa_kernel(SDPBackend.MATH)` sharing real-only Rayleigh-Ritz `s_eff^2 = \|\|G\|\|_F^2 / tr(G)` across real/fake slopes when `fwAD` is unsupported (e.g. ViT SDPA), with zero central secants, zero EMA hinge, and zero `d_eff` cliffs. |
| Damping and update guards | Strictly clock-free `SCHEMA_VERSION = 2` checkpointed state (`WFRCoreState`: circular FIFO real reservoir `R=512` for `(res_x, res_c, res_m)`, `chord_phase`, `ema_data_scale`; `WFRCoreOptimizer`: FP32 mantissas, FP64 `log2_ref`, optional pending Pareto normals). Fail-closed validation rejects schema-1 or mismatched keys/dtypes/NaNs and forbids `m_unit` when `beta1 == 0`. Zero eval-mode forward hooks, zero `log2_damp`, zero `eval_probe_forward` trust backtracking. |
| Training and sampling noise | Zero scheduled additive critic-input or generator-output training noise (`input_noise_std=0.0`, `output_noise_std=0.0`). Task-declared MoG intrinsic sigma and serving contracts are preserved unchanged. |
| Parameter averaging and serving | Generator EMA decay=`0.995` declared in recipe metadata with `serve_average=0.0`; all evaluations score live unaveraged weights. |

## Configuration differences

- Minimal first-principles M2.2 package: 7 acyclic modules under `particlegan/_wfr_core/` (`__init__.py`, `core_math.py`, `state.py`, `potential.py`, `transport.py`, `optimizer.py`, `loss.py`, exact `1,655 LOC`) plus 33 LOC facade `particlegan/wfr_core.py`, well inside the `<= 3,000 LOC` ceiling with Ruff `C901 <= 10`, Radon `BoolCC <= 15`, `<= 120` chars/line, zero semicolons, zero `svd`/`eigh`/`pinv`/`torch.compile`/weighted-`bincount`, zero legacy sibling imports, strictly Torch-free `particlegan/recipes.py`, and zero new `Recipe` fields (179 exact).
- Opt-in research family (`preset="wfr_core"`, candidate `wfr-core`, `SCHEMA_VERSION = 2`): leaves `DEFAULT_RECIPE = "axiom"`, `particlegan/_axiom/`, and `particlegan/_axiom_v7/` bit-for-bit untouched; `default_adoption: false` applies until full official Forge screening and calibration complete.
- Honest open Law 1.1 gaps: global isotropic standardization (`_iso_standardize`) omits per-mode local anisotropic covariance / Burg metric matching and explicit prototype splitting (`prior_regularizer="coulomb"`, `prior_reg=0.0`), leaving strongly anisotropic or full-32D covariance probes (`fl_law1_aniso_unequal_modes`, `fl_law1_highd_rank_d32_v2`, `t3_iso_scale_mass_8x`) as explicit open Law 1.1 frontiers.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/wfr_core.py](../../../particlegan/wfr_core.py)
- [particlegan/_wfr_core/__init__.py](../../../particlegan/_wfr_core/__init__.py)
- [particlegan/_wfr_core/core_math.py](../../../particlegan/_wfr_core/core_math.py)
- [particlegan/_wfr_core/state.py](../../../particlegan/_wfr_core/state.py)
- [particlegan/_wfr_core/potential.py](../../../particlegan/_wfr_core/potential.py)
- [particlegan/_wfr_core/transport.py](../../../particlegan/_wfr_core/transport.py)
- [particlegan/_wfr_core/optimizer.py](../../../particlegan/_wfr_core/optimizer.py)
- [particlegan/_wfr_core/loss.py](../../../particlegan/_wfr_core/loss.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [configs/forge/ideas/wfr-core.json](../../../configs/forge/ideas/wfr-core.json)
- [reports/me-adam-bn-2026-11-28.md](../../me-adam-bn-2026-11-28.md)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

No current selected-recipe update timings are measured. Missing timing cells remain **unknown**.

<a name="cohort-cuda-42a130a78fc3"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [wfr-core](../../../configs/forge/ideas/wfr-core.json).

Recorded qualification: **tier 0**, discriminator_stability revision 22. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 23, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 22 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `77b18c0c2940eb5b92cd81a76384d0fa345263e3a0993babd29e2013a9171106`. Candidate revision: `b9ed6efad2c8b1992e37a7bdbcad9a676f4ddbd4b1df44fdc8e69cad8f480da1`. Runtime cohort: `59f433735c7bab7e71bb00a0a6e680470c703c8b40a375edd0e9b6b09b42057a`.

[Frozen numerical evidence](../technique-evidence/9a3ef84f8a695d3a7813bc32925165f60c0adc1abf8675ce737e913f9ab0cebb.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: current_measurement. Promote wfr-core as the selected wfr_core configuration following ordinary clean-commit discriminator_stability CUDA measurement on NVIDIA RTX A6000 (5/11 Tier 1 PASS; 19/55 executed tasks PASS; honest numerical failures: ae_ddgan_gaussian_chain_v2, bn_dcgan_rgb32_b256_diagnostic, bytegan_bigan_dictionary, bytegan_hypercube8, ddgan_gaussian_chain_v2, fl_law1_aniso_unequal_modes, fl_law1_highd_rank_d32_v2, fl_law1_noisy_atomic_codebook_v2, fl_law2_pure_adversarial_codim1, fl_law3_highd_orphan_d32_v2, fl_law42_deep_resbn_and_conv1x1_v2, fl_law44_two_scale_stationary, fl_law5a_masked_obs_recovery, grid100, img_blobs4, img_intensity2, interp_img_patch_shift, interp_saddle_barycentric, interp_sparse_arc, model_ae_gan_multimodal, model_misgan_four_mode, model_vae_categorical, model_vae_hard, nash_overpowered_critic_ring16, nash_overpowered_generator_ring16, precision_gaussian_fp32, precision_gaussian_mxfp8, precision_gaussian_nvfp4, ring16_acquisition_v2, ring16_bigan_continuous, ring_extension_v2, rotated100, staggered100, t3_iso_beyond_horizon_init, t3_iso_scale_mass_8x, vector_unequal_mass_v2). Actual executed-policy qualification retains its exact source-bound proof; screening calibration remains BLOCKED under criteria-v1.json and this pin carries no calibrated default_adoption claim.

</details>

Complete current Tier 1 measurement in: discriminator_stability. PASS and FAIL are both measured outcomes; other cohorts retain their own required cells.

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous) | [4/5](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) | [5/11](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) | [0/2 (1 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-4) | [9/18 (1 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous) | — |
| [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability) | [5/11](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | [9/28 (1 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | [1/3 (1 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | [15/42 (2 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability) | [4/24 (10 not run)](wfr_core.md#cohort-cuda-42a130a78fc3-held) |
| [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison) | [3/4](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) | [5/11](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) | [0/1](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-4) | [8/16](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison) | — |
| [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer) | [3/4](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) | [5/11](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) | [0/1](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-4) | [8/16](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer) | — |
| [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage) | [3/4](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | [5/11](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-3) | [0/0](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-4) | [8/15](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-42a130a78fc3-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | PASS | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_gan_multimodal](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_reconstruction](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_vae_hard](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_curved_normal_dissipation) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | matches recorded run |

<a name="cohort-cuda-42a130a78fc3-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [ddgan_bimodal_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [five_word_joint_smoke_1800s](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law2_pure_adversarial_codim1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law5a_masked_obs_recovery](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [interp_img_patch_shift](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [interp_saddle_barycentric](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [nash_overpowered_critic_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [nash_overpowered_generator_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | FAIL | matches recorded run |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law2_deriv_smooth_vit](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | DIAG_PASS | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_mxfp8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | matches recorded run |

<a name="cohort-cuda-42a130a78fc3-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | PASS | matches recorded run |
| [grid100_14k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | [clockfree_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3), [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3), [formulation_comparison](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3), [host_profile_transfer](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3) | FAIL | matches recorded run |

<a name="cohort-cuda-42a130a78fc3-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [cgan_overlapping_classes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | changed since run |
| [nash_unequal_width_hostile_imbalance](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [ring16_bigan_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [discriminator_stability](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | matches recorded run |

<a name="cohort-cuda-42a130a78fc3-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [precision_gaussian_mxfp8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | FAIL | matches recorded run |
| [fl_law2_dissip_codim1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | diagnostic | FAIL | changed since run |
| [fl_law3_obs_indep_mask_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | diagnostic | FAIL | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | FAIL | matches recorded run |
| [fl_law2_dissip_codim1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | diagnostic | FAIL | changed since run |
| [fl_law3_obs_indep_mask_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | diagnostic | FAIL | matches recorded run |
| [fl_law4_narrow_trust_kreiss](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | FAIL | matches recorded run |
| [fl_law2_dissip_codim1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [model_misgan_four_mode_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | diagnostic | FAIL | matches recorded run |
| [fl_law4_narrow_trust_kreiss](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | diagnostic | FAIL | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | FAIL | matches recorded run |
| [bytegan_bigan_dictionary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | FAIL | matches recorded run |
| [grid100_14k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 23**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 8 / 0 / 12**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (15 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | required | FAIL | matches recorded run |
| [model_ae_gan_multimodal](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal) | required | FAIL | matches recorded run |
| [model_vae_categorical](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | required | FAIL | matches recorded run |
| [interp_sparse_arc](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | required | FAIL | matches recorded run |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | required | FAIL | matches recorded run |
| [model_ae_reconstruction](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_curved_normal_dissipation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_temporal_shock_and_cold_wakeup](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_pure_adversarial_rotation](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (37 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | FAIL | matches recorded run |
| [nash_overpowered_generator_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | required | FAIL | matches recorded run |
| [nash_overpowered_critic_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | required | FAIL | matches recorded run |
| [fl_law2_pure_adversarial_codim1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | required | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | required | FAIL | matches recorded run |
| [interp_img_patch_shift](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | required | FAIL | matches recorded run |
| [interp_saddle_barycentric](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | required | FAIL | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | FAIL | matches recorded run |
| [five_word_joint_smoke_1800s](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | required | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | required | FAIL | matches recorded run |
| [ddgan_bimodal_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | required | FAIL | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | required | FAIL | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | required | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | required | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | required | FAIL | matches recorded run |
| [fl_law5a_masked_obs_recovery](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5a_masked_obs_recovery) | required | FAIL | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5b_intrinsic_subspace_d64) | required | PASS | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [precision_gaussian_mxfp8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | FAIL | matches recorded run |
| [precision_gaussian_nvfp4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | FAIL | matches recorded run |
| [fl_law2_deriv_smooth_vit](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_fp32) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | FAIL | matches recorded run |
| [five_word_joint_hold_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2) | required | PASS | matches recorded run |
| [grid100_14k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | PASS | matches recorded run |
| [bytegan_bigan_dictionary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | FAIL | matches recorded run |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [grid100_res16_scaled_tanh_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cgan_overlapping_classes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | FAIL | changed since run |
| [ring16_bigan_continuous](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | FAIL | matches recorded run |
| [img_bars4_residual16_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | diagnostic | FAIL | matches recorded run |
| [bytegan_hypercube8](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | FAIL | matches recorded run |
| [bytegan_bigan_dictionary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |
| [interp_sparse_arc](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | diagnostic | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | FAIL | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | FAIL | matches recorded run |
| [dcgan_performance_r256](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | FAIL | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | diagnostic | FAIL | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | FAIL | matches recorded run |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [clockfree_audit_measurement_v1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law44_two_scale_stationary](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | FAIL | matches recorded run |
| [img_bars4_residual16_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | diagnostic | FAIL | changed since run |

</details>

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_img_patch_shift](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | FAIL | matches recorded run |
| [rotated100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | FAIL | matches recorded run |
| [staggered100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_width](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | diagnostic | PASS | matches recorded run |
| [vector_unequal_mass_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | diagnostic | FAIL | matches recorded run |
| [img_bars4](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [ddgan_gaussian_chain_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [five_word_joint_smoke_1800s](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | FAIL | matches recorded run |
| [nash_overpowered_generator_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | diagnostic | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | FAIL | matches recorded run |
| [grid100_mlp16_10k](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | FAIL | matches recorded run |
| [nash_overpowered_generator_ring16](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | diagnostic | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | diagnostic | FAIL | matches recorded run |
| [model_vae_categorical](wfr_core.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.770103 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.667248 | >= 0.65 | PASS |
| final_normalized_mean | 0.18367 | <= 0.45 | PASS |
| final_projection_cdf | 0.109785 | <= 0.2 | PASS |
| paired_nmse | 0.0418089 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 47.5552 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.226736 | <= 0.25 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.9068 | <= 1.8 | FAIL |
| t1_q0_covariance_eigen_min | 0.866612 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 1.4341 | <= 0.65 | FAIL |
| t1_q0_projection_cdf | 0.483659 | <= 0.26 | FAIL |
| t1_q1_covariance_eigen_max | 0.820947 | <= 1.8 | PASS |
| t1_q1_covariance_eigen_min | 0.769195 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.181515 | <= 0.65 | PASS |
| t1_q1_projection_cdf | 0.134375 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.987089 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.757789 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.193812 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.0852699 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.846511 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.701787 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.193242 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.11015 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.98868 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.940522 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.182382 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.078089 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 0.982452 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.929514 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0258639 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0228805 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03451 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.996188 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0485464 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0336238 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.0151 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.954904 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0249814 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.028111 | <= 0.12 | PASS |

Recorded terminal passing observations: **0**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/d6ad60ab79ed4084b29e377d124d82ba.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed bn_dcgan_rgb32_b256_diagnostic guard: feature_fid <= 55

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_coverage | 1 |
| class_entropy_norm | 0.988204 |
| class_mass_tv | 0.102539 |
| completed_updates | 1200 |
| critic_accuracy | 0.5 |
| critic_fake_mean | 0.438552 |
| critic_logit_std | 0.142066 |
| critic_margin | 0.0463186 |
| critic_pair_acc | 0.636719 |
| critic_real_mean | 0.48487 |
| cuda_latency_enforced | False |
| cuda_latency_gate_status | telemetry_pass |
| data_pooled8_med_nn_ratio | 0.591383 |
| feature_fid | 39.7374 |
| finite_fraction | 1 |
| images_per_second | 11562 |
| measured_updates | 1192 |
| min_class_mass | 0.0693359 |
| pixel_diversity_ratio | 0.959756 |
| runtime_device_type | cuda |
| sample_count | 1024 |
| spectral_l1 | 0.0103825 |
| step | 1200 |
| update_ms_median | 21.8824 |
| update_ms_p95 | 23.7143 |

[Compact metrics and receipt provenance](../technique-receipts/3dfc44f39b884b6d8008e4f99dd9cd4b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed bytegan_bigan_dictionary thresholds: valid_particle_fraction == 1.0, valid_unique_bytes == 256, rms_bit_error <= 0.12, recon_valid_exact_bytes == 256, recon_rms_bit_error <= 0.12, encoder_particle_bijection_bytes == 256

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 148 |
| encoder_cycle_match_bytes | 104 |
| encoder_nearest_dist_mean | 0.257932 |
| encoder_particle_bijection_bytes | 158 |
| final_min_margin | -1.96187 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 0.160156 |
| mass_tv | 0.4375 |
| max_bit_error | 2.09103 |
| mean_abs_bit | 0.943879 |
| min_bit_margin | 0.0085263 |
| min_margin | -2.87835 |
| orphan_count | 179 |
| recon_max_bit_error | 1.17415 |
| recon_rms_bit_error | 0.355424 |
| recon_sign_exact_bytes | 161 |
| recon_valid_exact_bytes | 128 |
| rms_bit_error | 0.224062 |
| step | 6000 |
| suffix_min_margin | -2.87835 |
| unique_bytes | 108 |
| valid_collision_count | 45 |
| valid_particle_fraction | 0.476562 |
| valid_unique_bytes | 77 |

[Compact metrics and receipt provenance](../technique-receipts/42ae1dac2d95437db94d5eff45683b4d.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed bytegan_hypercube8 thresholds: valid_particle_fraction == 1.0, valid_unique_bytes == 256

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 68 |
| final_min_margin | -0.285156 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 0.519531 |
| mass_tv | 0.273438 |
| max_bit_error | 0.899517 |
| mean_abs_bit | 0.97886 |
| min_bit_margin | 0.100483 |
| min_margin | -0.285156 |
| orphan_count | 73 |
| rms_bit_error | 0.0582844 |
| step | 4000 |
| suffix_min_margin | -0.285156 |
| unique_bytes | 188 |
| valid_collision_count | 67 |
| valid_particle_fraction | 0.976562 |
| valid_unique_bytes | 183 |

[Compact metrics and receipt provenance](../technique-receipts/15e452b4433749ca97bb57c5cea10f7c.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cgan_overlapping_classes gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_mass_tv | 0.0283203 |
| classes_covered | 4 |
| final_min_margin | 0.191635 |
| max_cov_eig_ratio | 1.21255 |
| mean_center_err | 0.0494109 |
| min_cov_eig_ratio | 0.962118 |
| min_margin | 0.147698 |
| overlap_density_ratio | 1.00058 |
| step | 3000 |
| suffix_min_margin | 0.147698 |

[Compact metrics and receipt provenance](../technique-receipts/a706b402d18f469986cca2eef1c633b9.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. declared state/horizon/cadence/restart comparisons agree; source audit bound

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/29dce83d0289420ea9f6c88d558fa0ff.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [16e7f052f7544819a55f9126b3abd2a3](../technique-receipts/16e7f052f7544819a55f9126b3abd2a3.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [83bf9d85ea7e46449bc143bbabe6b34f](../technique-receipts/83bf9d85ea7e46449bc143bbabe6b34f.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [88ba1b41e4714e3d9ddcf81864a64a41](../technique-receipts/88ba1b41e4714e3d9ddcf81864a64a41.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [21a65ae9451e43b9b3dc371c29c75382](../technique-receipts/21a65ae9451e43b9b3dc371c29c75382.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 1.13431 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.922018 | >= 0.65 | PASS |
| final_normalized_mean | 0.24899 | <= 0.25 | PASS |
| final_projection_cdf | 0.0835058 | <= 0.12 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.54409 | <= 1.4 | FAIL |
| t1_q0_covariance_eigen_min | 0.98062 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.546557 | <= 0.45 | FAIL |
| t1_q0_projection_cdf | 0.220722 | <= 0.26 | PASS |
| t1_q1_covariance_eigen_max | 1.17424 | <= 1.4 | PASS |
| t1_q1_covariance_eigen_min | 0.748495 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.336911 | <= 0.45 | PASS |
| t1_q1_projection_cdf | 0.170647 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.965057 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.68391 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.463334 | <= 0.35 | FAIL |
| t2_q0_projection_cdf | 0.209229 | <= 0.2 | FAIL |
| t2_q1_covariance_eigen_max | 0.871021 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.634793 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.159839 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.0925827 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.970025 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.950824 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.232097 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0992628 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 0.964048 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.904129 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0430423 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0289624 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03434 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.998409 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0258284 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0203698 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01862 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.95477 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0268138 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0277221 | <= 0.12 | PASS |

Recorded terminal passing observations: **0**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/576a93c088bf45c39be88a5185bcea25.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. every joint generation/inverse check throughout the fixed continuation window

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 5667 |
| mass_apple | 0.182617 |
| mass_berry | 0.188477 |
| mass_grape | 0.223633 |
| mass_lemon | 0.194336 |
| mass_melon | 0.210938 |
| mass_tv | 0.0345703 |
| minimum_reconstruction_token_probability | 0.998115 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 0.000464076 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 5667 |

[Compact metrics and receipt provenance](../technique-receipts/8424d30ead6c42f89b4ee0970ea7303d.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. any scheduled full joint pass plus independent same-state confirmation

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 20001 |
| mass_apple | 0.198242 |
| mass_berry | 0.195312 |
| mass_grape | 0.1875 |
| mass_lemon | 0.210938 |
| mass_melon | 0.208008 |
| mass_tv | 0.0189453 |
| minimum_reconstruction_token_probability | 0.999895 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 2.05522e-05 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 20001 |

[Compact metrics and receipt provenance](../technique-receipts/6563e6996ae545e888dcabb45b94cdd4.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_aniso_unequal_modes thresholds: mode_recall >= 1.0, precision >= 0.85, max_cov_eig_ratio <= 2.2, min_cov_eig_ratio >= 0.35

Actual task device: `1` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | -44 |
| finite_fraction | 1 |
| mass_tv | 0.0246582 |
| max_cov_eig_ratio | 99 |
| mean_aspect_ratio | 4.25444 |
| min_cov_eig_ratio | 0 |
| min_margin | -44 |
| mode_recall | 0.125 |
| modes | 1 |
| precision | 0.298096 |
| step | 1500 |
| suffix_min_margin | -44 |

[Compact metrics and receipt provenance](../technique-receipts/d143a5602b874743a6240c9da0fe2e9c.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_highd_rank_d32_v2 thresholds: core_eig_min >= 0.25, modes == 5, precision >= 0.85

Actual task device: `1` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.375154 |
| core_eig_max | 7.36288 |
| core_eig_min | 0.000589818 |
| final_min_margin | -0.997641 |
| finite_fraction | 1 |
| mass_tv | 0.0123372 |
| min_margin | -0.998897 |
| modes | 5 |
| orphan_recall | 0.811768 |
| precision | 0.849935 |
| step | 1400 |
| suffix_min_margin | -0.998897 |

[Compact metrics and receipt provenance](../technique-receipts/cff13d2deb1a4f8e86d76492cba49cd7.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_noisy_atomic_codebook_v2 thresholds: rms_nearest_dist <= 0.08, outlier_rate <= 0.1, atom_recall >= 0.96

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| atom_recall | 0.96875 |
| captured_atoms | 62 |
| final_min_margin | -0.891015 |
| finite_fraction | 1 |
| mass_tv | 0.102449 |
| min_margin | -1.53174 |
| outlier_rate | 0.158447 |
| rms_nearest_dist | 0.151281 |
| step | 1600 |
| suffix_min_margin | -1.53174 |

[Compact metrics and receipt provenance](../technique-receipts/60e6a4303d37485f91f4b3e690e6110a.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-f8b0220736a87ab39c69ea30](../records/readout-f8b0220736a87ab39c69ea30.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-f8b0220736a87ab39c69ea30](../records/readout-f8b0220736a87ab39c69ea30.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_groupnorm_and_vit_sprites_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_grad_max | 0.0164534 |
| critic_grad_med | 0.0141734 |
| final_min_margin | 0.176471 |
| finite_fraction | 1 |
| mass_tv | 0.0527344 |
| mean_step_ms | 43.0838 |
| min_margin | 0.176471 |
| mode_coverage | 1 |
| modes | 4 |
| sprite_hq | 1 |
| step | 1600 |
| suffix_min_margin | 0.176471 |
| template_rmse | 0.0495706 |

[Compact metrics and receipt provenance](../technique-receipts/2f8e681955d8404193fa9d6f01cb7c36.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law2_pure_adversarial_codim1 thresholds: manifold_mae <= 0.06

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| angular_tv | 0.0683594 |
| final_min_margin | 0.0666667 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| manifold_mae | 0.0528644 |
| min_margin | -0.103763 |
| normal_grad_max | 0.0323927 |
| normal_grad_norm | 0.0113481 |
| normal_orbit_ptp | 0.0407505 |
| normal_orbit_r_tail | 0.00812423 |
| step | 1200 |
| suffix_min_margin | -0.103763 |

[Compact metrics and receipt provenance](../technique-receipts/b36871a6e9b14cbcbc836b88b9a7d71a.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law3_highd_orphan_d32_v2 thresholds: precision >= 0.85, modes == 5, orphan_recall >= 0.5

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.276595 |
| core_eig_max | 4.0945 |
| core_eig_min | 4.56755e-05 |
| final_min_margin | -0.418131 |
| finite_fraction | 1 |
| mass_tv | 0.0073177 |
| min_margin | -0.418131 |
| modes | 4 |
| orphan_recall | 0.290934 |
| precision | 0.948079 |
| step | 1200 |
| suffix_min_margin | -0.418131 |

[Compact metrics and receipt provenance](../technique-receipts/a5f8737bab7e466196e767ce2f1cd629.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_ood_disp_ratio | 1.61242 |
| diag_realized_step_max | 0.138175 |
| final_min_margin | 0.121898 |
| finite_fraction | 1 |
| mass_tv | 0.016792 |
| min_margin | 0.1196 |
| modes | 5 |
| precision | 0.953613 |
| rare_mode_recall | 1.06201 |
| step | 800 |
| suffix_min_margin | 0.1196 |

[Compact metrics and receipt provenance](../technique-receipts/32b29e7039484a7aabf022b4ca34d4c4.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law42_deep_resbn_and_conv1x1_v2 thresholds: sw1 <= 0.1, var_ratio_err <= 0.25, conv1x1_sw1 <= 0.1, conv1x1_sw1_abs_diff <= 0.015

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv1x1_sw1 | 0.233345 |
| conv1x1_sw1_abs_diff | 0.00265048 |
| conv1x1_sw1_ratio | 0.988769 |
| diag_d_max_s1 | 1.17662 |
| diag_s_therm | 1 |
| diag_stiff_gate_mean | 0 |
| final_min_margin | -19.1573 |
| finite_fraction | 1 |
| min_margin | -19.8482 |
| step | 500 |
| suffix_min_margin | -19.8482 |
| sw1 | 0.235995 |
| var_ratio | 6.03932 |
| var_ratio_err | 5.03932 |

[Compact metrics and receipt provenance](../technique-receipts/13055bf809fd4c0ca783b103c8d0952d.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_critic_r_stable | 1.00007 |
| diag_valley_sep | 1 |
| final_min_margin | 0.133674 |
| finite_fraction | 1 |
| hq | 0.963623 |
| mass_tv | 0.0302734 |
| min_margin | 0.0891544 |
| modes | 8 |
| step | 800 |
| suffix_min_margin | 0.0891544 |
| valley_fraction | 0.000244141 |

[Compact metrics and receipt provenance](../technique-receipts/554deb04bf5c4aae92300e1547779e74.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law44_two_scale_stationary thresholds: low_hq >= 0.85, high_modes == 4, high_hq >= 0.85, high_sw1 <= 0.25

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_scale_sw1_abs_diff | 0.200799 |
| final_min_margin | -0.617417 |
| finite_fraction | 1 |
| high_hq | 0.325195 |
| high_mass_tv | 0.105469 |
| high_modes | 3 |
| high_sw1 | 0.312256 |
| low_hq | 0.795898 |
| low_mass_tv | 0.0244141 |
| low_modes | 4 |
| low_sw1 | 0.111457 |
| min_margin | -0.617417 |
| step | 800 |
| suffix_min_margin | -0.617417 |

[Compact metrics and receipt provenance](../technique-receipts/3bf0f7f509244c9e9befe906897e61a5.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-f8b0220736a87ab39c69ea30](../records/readout-f8b0220736a87ab39c69ea30.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-f8b0220736a87ab39c69ea30](../records/readout-f8b0220736a87ab39c69ea30.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-f8b0220736a87ab39c69ea30](../records/readout-f8b0220736a87ab39c69ea30.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law5a_masked_obs_recovery thresholds: hq >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.0627298 |
| finite_fraction | 1 |
| hq | 0.90332 |
| mass_tv | 0.0219727 |
| min_margin | -0.149816 |
| modes | 4 |
| off_plane_rms | 0.0385758 |
| step | 1200 |
| suffix_min_margin | -0.149816 |
| var_ratio_err | 0.000451288 |

[Compact metrics and receipt provenance](../technique-receipts/c7bf107b99604df992a688bac73e7bce.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.133961 |
| finite_fraction | 1 |
| intrinsic_hq | 0.963867 |
| intrinsic_sw1 | 0.0746353 |
| mass_tv | 0.0356445 |
| min_margin | 0.0661765 |
| modes | 4 |
| nuisance_rms_ratio | 0.827081 |
| step | 1000 |
| suffix_min_margin | 0.0661765 |

[Compact metrics and receipt provenance](../technique-receipts/7d092fd24df44516b76fe6823c340d87.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0321286 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0526347 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.04721 | <= 1.2 | PASS |

Recorded terminal passing observations: **5**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1e9337d104dd41f1acf6344991770f1b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100"></a>

### grid100

**grid100: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.811588 |
| accuracy_pass | False |
| accuracy_score | 5.94092 |
| all_finite | True |
| center_max_sigma | 1.45834 |
| center_rms_sigma | 0.869559 |
| cov_frob_rms | 0.870779 |
| cov_trace_bias | 0.811588 |
| frozen_pass | False |
| mass_tv | 0.08902 |
| n | 100000 |
| passed | False |
| precision | 0.30378 |
| precision_gap | 0.685111 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.392654 |
| valid_n | 100000 |
| within_radius_n | 30378 |

[Compact metrics and receipt provenance](../technique-receipts/059aa5af2de44af99d3db90788f086a5.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_bars4"></a>

### img_bars4

**img_bars4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **21**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/2f06eab55862446f9d5e5be0aeb1958f.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/30f76eed22434c3fb8f7aa3b58ba29f4.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **4**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/2a59fdda7048413aae38f897fadda461.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.125 | >= 0.9 | FAIL |
| modes | 0 | >= 2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/3df26efaedbe47ac8f3b1c3dea2214bb.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/7197f940e8a34ed58b5cb85e6993731b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_img_patch_shift thresholds: interp_peak >= 0.78

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_rmse | 0.158547 |
| edge_count | 20 |
| endpoint_hq | 0.8125 |
| endpoint_rmse | 0.0771659 |
| final_min_margin | -0.0937666 |
| finite_fraction | 1 |
| interp_hq | 0.783333 |
| interp_peak | 0.706862 |
| interp_rmse | 0.0844258 |
| midpoint_novelty | 0.566324 |
| min_margin | -0.0937666 |
| output_knn_interp_peak | 0.36512 |
| output_knn_interp_rmse | 0.140877 |
| quadrant_coverage | 4 |
| step | 800 |
| suffix_min_margin | -0.0937666 |

[Compact metrics and receipt provenance](../technique-receipts/42cfd5113a46491c9fc89994050997d3.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_saddle_barycentric thresholds: endpoint_surface_mae <= 0.08, barycenter_surface_mae <= 0.09, barycenter_hq >= 0.72

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| barycenter_hq | 0.543478 |
| barycenter_novelty | 0.674852 |
| barycenter_surface_mae | 0.113947 |
| edge_midpoint_surface_mae | 0.110071 |
| endpoint_hq | 0.75 |
| endpoint_surface_mae | 0.0792144 |
| final_min_margin | -0.266076 |
| finite_fraction | 1 |
| min_margin | -1.29934 |
| output_knn_barycenter_mae | 0.0863086 |
| step | 1000 |
| suffix_min_margin | -1.29934 |
| triangle_count | 92 |
| xy_bins_covered | 16 |

[Compact metrics and receipt provenance](../technique-receipts/44b85db4c9e8449b93ab587d627c71d3.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_sparse_arc thresholds: interp_hq >= 0.8, endpoint_hq >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.15 |
| edge_count | 29 |
| endpoint_arc_bins | 13 |
| endpoint_hq | 0.8125 |
| final_min_margin | -0.166667 |
| finite_fraction | 1 |
| interp_arc_bins | 24 |
| interp_hq | 0.666667 |
| interp_mean_dist | 0.0711327 |
| midpoint_novelty | 0.376924 |
| min_margin | -0.166667 |
| output_knn_interp_hq | 0.62069 |
| step | 900 |
| suffix_min_margin | -0.166667 |

[Compact metrics and receipt provenance](../technique-receipts/7582ca94eae54357860cd357e5a5f987.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.459289 | <= 1 | PASS |
| component_max_eigen_ratio | 3.32798 | <= 4 | PASS |
| component_min_eigen_ratio | 1.63885 | >= 0.1 | PASS |
| mass_tv | 0.0371094 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.909912 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00636222 | <= 0.025 | PASS |

Recorded terminal passing observations: **2**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/273534a97bac408c89f5a55f8263262c.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00403045 | <= 0.025 | PASS |

Recorded terminal passing observations: **23**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/593cec3e450e4afb93c8b879f0793f87.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| ambiguous_hq | 0.000488281 | >= 0.9 | FAIL |
| ambiguous_mass_tv | 0.261719 | <= 0.12 | FAIL |
| ambiguous_query_coverage | 1 | >= 0.9 | PASS |
| ambiguous_std_ratio | 0.302024 | <= 1.3 | PASS |
| hq | 0.0339355 | >= 0.9 | FAIL |
| imputer_accuracy | 0.946045 | >= 0.94 | PASS |
| imputer_observed_error | 0 | <= 1e-06 | PASS |
| mask_tv | 0.0620606 | <= 0.05 | FAIL |
| mass_tv | 0.111572 | <= 0.1 | FAIL |
| modes | 3 | >= 4 | FAIL |
| off_plane | 0.0779176 | <= 0.04 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/12f31e570774440887e682269fa9d1dc.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.506104 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.493896 | <= 0.15 | FAIL |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 8.88178e-16 | <= 0.0001 | PASS |
| kl_identity_error | 5.62118e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.526123 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.473877 | <= 0.15 | FAIL |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.695019 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.00761234 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 301.004 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/83c22e99f44c491f950a00bfc12b2b33.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.51001 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.48999 | <= 0.15 | FAIL |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 4.44089e-16 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.508789 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.491211 | <= 0.15 | FAIL |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.932552 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00309016 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 718.368 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/823310b97a5a4d8f98698e6974287767.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed nash_overpowered_critic_ring16 thresholds: hq >= 0.8, component_core_covariance_error <= 0.98

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 1.06459 |
| component_core_min_eigen_ratio | 0.775441 |
| component_covariance_error | 2.7224 |
| component_min_eigen_ratio | 0.956487 |
| covariance_error | 0.075141 |
| final_min_margin | -0.0863139 |
| finite_fraction | 1 |
| hq | 0.805908 |
| mass_tv | 0.0507812 |
| max_component_spill | 0.280899 |
| mean_error | 0.0226592 |
| min_hq_mass_ratio | 0.671875 |
| min_margin | -0.294618 |
| min_mass_ratio | 0.722656 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | -0.294618 |
| sw1_normalized | 0.0309889 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/83a872d5b3864a3f9dd8a9a4dee7008e.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed nash_overpowered_generator_ring16 thresholds: modes == 16, hq >= 0.72, component_core_covariance_error <= 1.28, component_core_min_eigen_ratio >= 0.15, sw1_normalized <= 0.12

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 1.53401 |
| component_core_min_eigen_ratio | 0 |
| component_covariance_error | 6.84084 |
| component_min_eigen_ratio | 0.306811 |
| covariance_error | 0.155422 |
| final_min_margin | -1 |
| finite_fraction | 1 |
| hq | 0.258057 |
| mass_tv | 0.108887 |
| max_component_spill | 0.994186 |
| mean_error | 0.170104 |
| min_hq_mass_ratio | 0.00390625 |
| min_margin | -1 |
| min_mass_ratio | 0.449219 |
| modes | 6 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | -1 |
| sw1_normalized | 0.121219 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/cd590158200c4e8a90026cf57db3ca62.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_unequal_width_hostile_imbalance gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.562166 |
| component_core_min_eigen_ratio | 0.898988 |
| component_covariance_error | 5.91972 |
| component_min_eigen_ratio | 0.883577 |
| covariance_error | 0.27615 |
| final_min_margin | 0.0551639 |
| finite_fraction | 1 |
| hq | 0.865234 |
| mass_tv | 0.14209 |
| max_component_spill | 0.251867 |
| mean_error | 0.113719 |
| min_margin | 0.00423177 |
| min_mass_ratio | 0.686523 |
| resolved_core_covariance_error | 0.562166 |
| resolved_core_min_eigen_ratio | 0.898988 |
| resolved_max_component_spill | 0.251867 |
| sample_count | 4096 |
| step | 1100 |
| suffix_min_margin | 0.00423177 |
| sw1_normalized | 0.10961 |
| target_scale | 2.1344 |

[Compact metrics and receipt provenance](../technique-receipts/0bfbc63cf1e54e929d6a015c6b1d6ac1.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0227395 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.027541 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.03029 | <= 1.2 | PASS |

Recorded terminal passing observations: **1**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/ecc15e0678fa4ffca1bb9b63f1b7d47b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0294984 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0287895 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.0499 | <= 1.2 | PASS |

Recorded terminal passing observations: **1**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/ebd2bfee72f7435fa096096669376d8f.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0560135 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0704079 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.05132 | <= 1.2 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d7968defd9b6427dab1209fedf8945e8.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.504785 | <= 0.5 | FAIL |
| component_core_min_eigen_ratio | 0.739658 | >= 0.15 | PASS |
| hq | 0.901611 | >= 0.85 | PASS |
| mass_tv | 0.0375977 | <= 0.15 | PASS |
| max_component_spill | 0.175258 | <= 0.05 | FAIL |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/f443a79cab8e49febcae5eb801a750db.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed ring16_bigan_continuous thresholds: hq >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| consistency | 1 |
| final_min_margin | -0.708755 |
| hq | 0.247559 |
| mass_tv | 0.067431 |
| min_margin | -0.732307 |
| mode_consistency | 1 |
| modes | 16 |
| recon_rmse | 0.0354607 |
| step | 4000 |
| suffix_min_margin | -0.732307 |

[Compact metrics and receipt provenance](../technique-receipts/e4c2468c1dd3471bade7df8e0cecaf5c.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. first qualifying window failed acquisition or uninterrupted hold

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| confirmation_checks | 200 |
| converged_step | unavailable |
| convergence | first consecutive qualifying window; operational quality criterion |
| first_hold_failure | unavailable |
| frozen_toy_verdicts_unchanged | True |
| hold | the next updates, disjoint from confirmation; no restart after failure |
| hold_budget | 1200 |
| hold_budget_complete | False |
| hold_checks | 0 |
| longest_settling_streak | 26 |
| min_hq | 0.9 |
| modes | 8 |
| name | first_convergence_then_hold_v1 |
| settling_budget | 4800 |
| settling_checks | 4800 |
| settling_failures | 2570 |
| start_step | 1200 |
| status | NOT_CONVERGED |
| training_feedback | False |

[Compact metrics and receipt provenance](../technique-receipts/91ec1cf7f3b74f76bcc7c0d26f69988f.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-rotated100"></a>

### rotated100

**rotated100: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.819575 |
| accuracy_pass | False |
| accuracy_score | 5.74542 |
| all_finite | True |
| center_max_sigma | 1.6412 |
| center_rms_sigma | 0.862431 |
| cov_frob_rms | 0.870798 |
| cov_trace_bias | 0.819575 |
| frozen_pass | False |
| mass_tv | 0.03117 |
| n | 100000 |
| passed | False |
| precision | 0.31657 |
| precision_gap | 0.672321 |
| problem | rotated100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.398171 |
| valid_n | 100000 |
| within_radius_n | 31657 |

[Compact metrics and receipt provenance](../technique-receipts/2bf8790c28c34fe5875d7b94c154ceb4.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-staggered100"></a>

### staggered100

**staggered100: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.725861 |
| accuracy_pass | False |
| accuracy_score | 5.74009 |
| all_finite | True |
| center_max_sigma | 1.61696 |
| center_rms_sigma | 0.961157 |
| cov_frob_rms | 0.787539 |
| cov_trace_bias | 0.725861 |
| frozen_pass | False |
| mass_tv | 0.05157 |
| n | 100000 |
| passed | False |
| precision | 0.34886 |
| precision_gap | 0.640031 |
| problem | staggered100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.401459 |
| valid_n | 100000 |
| within_radius_n | 34886 |

[Compact metrics and receipt provenance](../technique-receipts/faf358373df644aba752d2ea531341b1.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed t3_iso_beyond_horizon_init thresholds: hq >= 0.92

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.523462 |
| core_min_eigen_ratio | 0.443286 |
| critic_grad_med | 0.0448044 |
| final_min_margin | -0.159307 |
| finite_fraction | 1 |
| hq | 0.773438 |
| init_control_modes | 2 |
| mass_tv | 0.0546875 |
| min_margin | -0.286685 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | -0.286685 |

[Compact metrics and receipt provenance](../technique-receipts/fe7941497e5048158ff73b3b48c98665.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed t3_iso_scale_mass_8x thresholds: hq >= 0.94, core_component_covariance_error <= 0.45

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.757537 |
| core_min_eigen_ratio | 0.856901 |
| critic_grad_med | 0.0446327 |
| final_min_margin | -0.683415 |
| finite_fraction | 1 |
| full_component_covariance_error | 1.85493 |
| hq | 0.886719 |
| mass_tv | 0.0229687 |
| min_margin | -0.834867 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | -0.834867 |

[Compact metrics and receipt provenance](../technique-receipts/7f8da366ecc9430795304ef08e6e24eb.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.365589 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.768549 | >= 0.15 | PASS |
| hq | 0.976318 | >= 0.85 | PASS |
| mass_tv | 0.0362956 | <= 0.15 | PASS |
| sw1_normalized | 0.0402511 | <= 0.18 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/a33930726f22410684d88b6e355309b0.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.139083 | <= 0.45 | PASS |
| mean_error | 0.0412071 | <= 0.15 | PASS |
| sw1_normalized | 0.0487048 | <= 0.18 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/ea9b9741d1d349fe89d88b932d574e70.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.0556414 | <= 0.45 | PASS |
| mean_error | 0.0483104 | <= 0.15 | PASS |
| sw1_normalized | 0.0354423 | <= 0.18 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/84d93627e9bf4653a33365de54ed5cc5.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.571393 | <= 0.5 | FAIL |
| component_core_min_eigen_ratio | 0.184342 | >= 0.15 | PASS |
| hq | 0.942627 | >= 0.85 | PASS |
| mass_tv | 0.0128906 | <= 0.15 | PASS |
| max_component_spill | 0.238636 | <= 0.05 | FAIL |
| min_mass_ratio | 0.976562 | >= 0.25 | PASS |
| sw1_normalized | 0.0576947 | <= 0.18 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c2163df509a0478cbb27123f86889fbd.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.269982 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.825005 | >= 0.15 | PASS |
| hq | 0.97998 | >= 0.85 | PASS |
| mass_tv | 0.0141602 | <= 0.15 | PASS |
| sw1_normalized | 0.0321204 | <= 0.18 | PASS |

Recorded terminal passing observations: **21**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c76549bdff064171b005bd788b7417de.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: PASS**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed the declared final zero-tanh bounds

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](wfr_core.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.00458881 | <= 0.005 | PASS |
| p99_abs_error | 0.020362 | <= 0.025 | PASS |
| rms_error | 0.0062966 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/f806d2f7b5a2425085c4891deca54479.json)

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

- [The relativistic discriminator: a key element missing from standard GAN](https://arxiv.org/abs/1807.00734). Relativistic paired logistic adversarial objective (RpGAN) forming the Fisher-Rao potential coupling.
- [Interpolating between Optimal Transport and MMD using Sinkhorn Divergences](https://arxiv.org/abs/1810.08278). Debiased Sinkhorn divergence used in WFRCoreTransport across low-D vectors, 4x4 pooled spatial images, PT-Resid conditional fibers, and joint BiGAN coupling.
- [Energy Statistics: A Class of Statistics Based on Distances](https://doi.org/10.1016/j.jspi.2013.03.018). Strictly positive-definite multi-scale U-statistic energy distance for co-observed masked and discrete conditional transport.
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). Generalized into scale-invariant Mantissa-Exponent Adam (ME-Adam) with spike-clipped ramp tracking, homogeneous cold-coordinate floor, SNR braking, and depth-gated Quintic Polar.
