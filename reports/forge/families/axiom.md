<!-- Generated Forge family report -->

# Axiom

[← Family leaderboard](../technique-inventory.md) · [Explore by Laws](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `axiom-v6` |
| Distinct full-suite outcomes | **26 PASS** · **30 FAIL** · 4 not measured (of 60 distinct tests; fixed list `technique-inventory-full-suite-2026-11-29`) |
| Counted view requirements | Tier 1: 14/28 · Tier 2: 40/72 (3 not run) · Tier 3: 7/7 · Tier 4: 0/0 · Total: 61/107 (3 not run) |
| DCGAN r256 speed | unknown |
| Screening status | Measured (30 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `axiom`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

# Opt-in clean-slate 4-Law Axiom v6 family (ME-Adam, zero autograd.grad).
recipe = get_recipe('axiom', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

Axiom (`preset="axiom"`, promoted rev-21 candidate `axiom-v6`, clean-slate 9-module acyclic architecture under `particlegan/_axiom/` with zero sibling legacy imports, zero `torch.autograd.grad`/`svd`/`eigh`/`pinv`/`torch.compile`, zero new `Recipe` fields, and strictly clock-free schema-2 checkpointing) implements the revised provisional Four Laws of Adversarial Generative Learning (`docs/four-laws.md`, accompanied by provisional Law 5) paired with global architecture-agnostic Mantissa-Exponent Adam (`ME-Adam`: `lr=0.0002`, `d_lr_mult=1.0`, `prior_lr_mult=200.0`, `betas=d_betas=(0.5, 0.999)`). On `discriminator_stability` rev 21 (`NVIDIA L4`, frozen commit `67b6a4cf7`), `axiom-v6` achieves **26 PASS / 31 FAIL / 2 UNKNOWN (gated)** on the 59-task suite (`26/58` active quality/frontier + `0/1` diagnostic `precision_gaussian_fp32`), **sweeps 3/3 Tier-3 Required long-horizon endurance** (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`), passes all three `native100` grids (`grid100`, `rotated100`, `staggered100`), and **passes `bn_dcgan_rgb32_b256_diagnostic`** (`class_coverage=1.0`, `class_entropy_norm=0.985`, `class_mass_tv=0.106` — directly confirming the 32x32 CIFAR-10 Radford BN-DCGAN postmortem in `reports/me-adam-bn-2026-11-28.md`, where `ME-Adam` reached `41.32` `fid50k_train` @ 100k at `42.7 it/s` while `unified-v15` failed `bn_dcgan_rgb32_b256_diagnostic` and stalled at `239.66 @ 10k`). The uniform `lr=0.0002` stability trade-off slows short-horizon narrow-MLP tasks relative to Glorot-scaled high-LR steps, yielding honest rev-21 failures on 6/11 Tier-1 Required tasks (`gaussian1d_smoke_v2`, `model_ae_gan_multimodal`, `model_vae_categorical`, `model_vae_hard`, `ring16_acquisition_v2`, `t3_iso_scale_mass_8x`), both DDGAN chains (`ddgan_gaussian_chain_v2`, `ae_ddgan_gaussian_chain_v2`, gating their bimodal children), deep `grid100_*`, precision (`fp32`/`mxfp8`/`nvfp4`), and the 3 Tier-4 roadmap tasks (`cgan_overlapping_classes`, `model_misgan_four_mode`, `ring16_bigan_continuous`). Screening calibration remains BLOCKED under `criteria-v1.json`, `DEFAULT_RECIPE = "unified_v12"` stays untouched, and `default_adoption: false` applies.

<a name="how-it-addresses-laws"></a>

## How Axiom addresses the current laws

> *"Our goal is not to preserve the four laws. Our goal is to discover the laws of learning, even if doing so ultimately requires abandoning the current four."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Explore by Laws hub](../LAWS_HUB.md) · [Current laws framework](../../../docs/four-laws.md).

| Law | Status | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational Geometry](../../../docs/four-laws.md) | ✅ Addressed | Stationary-confidence anisotropic Laguerre prototype atlas (full SPD D<=64 / diagonal D>64) + Whitened Burg Log-Det pullback + continuous rho_atom & GPU Hamilton commitment ledger |
| [Law 2: Potential Geometry](../../../docs/four-laws.md) | ✅ Addressed | Zero-autograd.grad fwAD / precision-aware central secant R1+R2 + continuous K(d) & b_reg(B,d) probe law + U-statistic d_eff / image sqrt(dim_x) scaling + EMA hinge + zero-mean gauge |
| [Law 3: Transport Identifiability](../../../docs/four-laws.md) | ✅ Addressed | Dimension-free kappa_struct-gated conformal k=3 Voronoi + k=4 orphan rescue (3A) + dimension-agnostic FP64 Halley/coupled-NS conditional fiber bank (3B) |
| [Law 4: Functional and Game Dynamics](../../../docs/four-laws.md) | ✅ Addressed | Global architecture-agnostic Mantissa-Exponent Adam (ME-Adam) + prime-67 sketch chatter damping + fork_rng-isolated batch-RMS verified trust + streaming zero-pinv direction_blend |
| [Law 5: Observation & Statistical-Metric Identifiability (provisional)](../../../docs/four-laws.md) | 🟡 Partial | Dimension-agnostic FP64 Halley/coupled-NS conditional fiber deconfounding (5C/3B) and kappa_struct natural-image transport gating; partial-observation injectivity (5A) and learned intrinsic feature transport (5B) not yet implemented |

### Law 1 — Representational Geometry (Addressed)

*Can the system represent the required probability measure efficiently and faithfully?*

- **Mechanism:** Stationary-confidence anisotropic Laguerre prototype atlas (full SPD D<=64 / diagonal D>64) + Whitened Burg Log-Det pullback + continuous rho_atom & GPU Hamilton commitment ledger
- **How it works:** Maintains clock-free stationary hit confidence `n_k`, unbiased `b_k >= 1` anisotropic covariances with 100%-LTC merge/principal-axis split and Marchenko-Pastur shrinkage, continuous annular-gap ratio `rho_atom`, single GPU-vectorized Hamilton atomic commitment ledger (zero CPU bounce), and GL(D)-invariant Whitened Burg Log-Det pullback (`particlegan/_axiom/atlas.py`, `particlegan/_axiom/prior.py`). On `discriminator_stability` rev 21 (`NVIDIA L4`), passes `fl_law1_noisy_atomic_codebook_v2`, `bytegan_hypercube8`, all three `native100` grids (`grid100`, `rotated100`, `staggered100`), `grid100_14k`, `five_word_joint_smoke_1800s`, and `five_word_joint_hold_v2`.
- **Known limits:** Under uniform `lr=0.0002`, narrow short-horizon MLPs fail `ring16_acquisition_v2`, `gaussian1d_smoke_v2`, `t3_iso_scale_mass_8x`, `model_vae_categorical`, `model_vae_hard`, and `bytegan_bigan_dictionary` within rev-21 budgets, and Law-1 falsification probes `fl_law1_aniso_unequal_modes` and `fl_law1_highd_rank_d32_v2` remain honest numerical FAILs.

### Law 2 — Potential Geometry (Addressed)

*Does the critic communicate useful learning forces with appropriate geometric control and computational efficiency?*

- **Mechanism:** Zero-autograd.grad fwAD / precision-aware central secant R1+R2 + continuous K(d) & b_reg(B,d) probe law + U-statistic d_eff / image sqrt(dim_x) scaling + EMA hinge + zero-mean gauge
- **How it works:** Eliminates `torch.autograd.grad` and class-name sniffing in favor of `fwAD` primary + capability-based precision-aware central secant fallback, continuous element-budget probe sizing `K(d)` and `b_reg(B,d)`, U-statistic `d_eff` on vectors and `sqrt(dim_x)` scaling on 4D images with `dim_x > 256` (`particlegan/_axiom/critic.py`), zero-Jensen EMA hinge at `4*kappa^2`, and zero-mean logit gauge. Passes `fl_law2_pure_adversarial_codim1`, `bn_dcgan_rgb32_b256_diagnostic`, and `img_bars4_residual16_v2` on rev-21 `NVIDIA L4` while supporting `41.32` CIFAR-10 FID @ 100k.
- **Known limits:** Fails `fl_law2_groupnorm_and_vit_sprites_v2` under GroupNorm + ViT critics and fails `precision_gaussian_{fp32,mxfp8,nvfp4}` under rev-21 uniform `lr=0.0002` budgets.

### Law 3 — Transport Identifiability (Addressed)

*Does the learning system possess enough information to determine appropriate transport?*

- **Mechanism:** Dimension-free kappa_struct-gated conformal k=3 Voronoi + k=4 orphan rescue (3A) + dimension-agnostic FP64 Halley/coupled-NS conditional fiber bank (3B)
- **How it works:** Replaces hard `dim > 1024/4096` cliffs with dimension-free feature projection `P_feat`, continuous distance-contrast confidence `kappa_struct` (0.50 natural-image cutoff), scale-invariant BI-vs-critic balance, conformal `k=3` horizon & `k=4` orphan rescue, smoothly `g_conn`-gated simplicial interpolation (`particlegan/_axiom/transport.py`), and an O(dc)xO(dx)-equivariant FP64 conditional fiber bank using Halley eigensplit, coupled-NS whitening, equilibrium-unbiased mean, and `C1` chi-squared tail guard (`particlegan/_axiom/fiber.py`). Passes `t3_iso_beyond_horizon_init`, `interp_sparse_arc`, and 3/3 Tier-3 endurance (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`) on rev-21 `NVIDIA L4`.
- **Known limits:** Fails `ddgan_gaussian_chain_v2` and `ae_ddgan_gaussian_chain_v2` (gating both bimodal DDGAN children), `fl_law3_highd_orphan_d32_v2`, `interp_saddle_barycentric`, and `interp_img_patch_shift` under rev-21 `NVIDIA L4` budgets.

### Law 4 — Functional and Game Dynamics (Addressed)

*Can the learning system realize useful functional changes and exhibit appropriate coupled learning dynamics?*

- **Mechanism:** Global architecture-agnostic Mantissa-Exponent Adam (ME-Adam) + prime-67 sketch chatter damping + fork_rng-isolated batch-RMS verified trust + streaming zero-pinv direction_blend
- **How it works:** Eliminates `_bn_net_ids` and architecture hacks with global `ME-Adam` (`lr=0.0002`, `d_lr_mult=1.0`, `prior_lr_mult=200.0`, `betas=(0.5, 0.999)`), FP32 `m_unit`/`v_unit` under a clamped-upward FP64 `log2_ref` (36-decade scale invariance + automatic SNR braking), fused `_foreach_*` kernels, prime-67 coprime odd-stride sketch chatter damping, `fork_rng`-isolated batch-RMS trust, and streaming zero-pinv `direction_blend` (`particlegan/_axiom/optimizer.py`, `particlegan/_axiom/state.py`). Passes `bn_dcgan_rgb32_b256_diagnostic`, `fl_law41_trust_rare1pct_tanh`, `fl_law42_swap_deep_critic_16l`, `fl_law44_two_scale_stationary`, `img_bars4_residual16_v2`, `nash_*`, and 3/3 Tier-3 endurance while achieving `41.32` CIFAR-10 FID @ 100k with zero `log2_damp` collapse.
- **Known limits:** Uniform `lr=0.0002` without layer-width scaling advances narrow short-horizon MLPs more slowly than Glorot-scaled steps, failing deep `grid100_{mlp16_10k,res16_tanh,res16_scaled_tanh_v2}`, `fl_law42_deep_resbn_and_conv1x1_v2`, and `nash_unequal_width_hostile_imbalance` within rev-21 step budgets.

### Law 5 — Observation & Statistical-Metric Identifiability (Partial · provisional law)

*Is the target probability measure identifiable through the observation channel and statistical metric from finite batches?*

- **Mechanism:** Dimension-agnostic FP64 Halley/coupled-NS conditional fiber deconfounding (5C/3B) and kappa_struct natural-image transport gating; partial-observation injectivity (5A) and learned intrinsic feature transport (5B) not yet implemented
- **How it works:** Partially addresses provisional Law 5 via its dimension-agnostic conditional fiber operator bank (Law 5C, unifying Law 3B) in `particlegan/_axiom/fiber.py` and distance-contrast feature-projection gating `kappa_struct` in `particlegan/_axiom/transport.py` (which cleanly disengages Euclidean ambient transport on natural-image regimes like Radford BN-DCGAN). Assumes complete uncorrupted observations rather than mask-consistent or learned intrinsic feature-space transport.
- **Known limits:** Fails all three newly active rev-21 Tier-4 roadmap tasks (`cgan_overlapping_classes`, `model_misgan_four_mode`, `ring16_bigan_continuous`) and lacks public mask-aware MisGAN adapters for partial-observation injectivity (Law 5A).

## Update loop diagram

```mermaid
flowchart TD
    Data["Real batch x & Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Data --> CritD["Critic D(x), D(stop_grad(y)) + Capture Ring"]
    Gen --> CritD
    CritD --> Law2["Law 2: Zero-Autograd fwAD / Secant R1+R2 + EMA Hinge + Gauge"]
    Law2 --> StepD["Law 4: ME-Adam + Prime-67 Chatter Guard D Step"]
    StepD --> Resample["Resample z ~ P, Recompute y = G(z)"]
    Resample --> Law3["Law 3A/3B: kappa_struct Voronoi + k=4 Orphan + FP64 Fiber Bank"]
    Resample --> Law1["Law 1: Anisotropic Laguerre Atlas + Burg Pullback + GPU Hamilton Ledger"]
    Law3 --> Blend["Law 4.1/4.3: Streaming Zero-Pinv direction_blend + Batch-RMS Trust"]
    Law1 --> Blend
    Blend --> StepG["Law 4.2/4.4: Fused Foreach ME-Adam G & P Step"]
    StepG --> Data
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior with $M$ locations in $`\mathbb R^{d_z}`$, $x$ a real batch of size $`B_r`$, $z\sim P$ a latent batch, and $y=G(z)$ the generated batch of size $`B_f`$. $`(w_k, \mu_k, \Sigma_k, b_k)`$ are the stationary-confidence anisotropic Laguerre prototype weights, centers, covariances ($D\le 64$ full SPD, $D>64$ diagonal), and unbiased variance multipliers; $`s_t\in[10^{-6},1]`$ is the 6-channel shock-filtered thermal scale; $`\ell_t`$ is the Poisson-Weibull AKT conformal local horizon; and $`(m_{\mathrm{unit}}, v_{\mathrm{unit}}, \log_2 s_{\mathrm{ref}})`$ are the Mantissa-Exponent Adam per-parameter FP32 moment mantissas and shared FP64 exponent tracker.

**Anisotropic Laguerre Prototype Atlas & Whitened Burg Log-Det Pullback**

$$
\sum_{k=1}^{K} w_k = 1,\qquad b_k \ge 1,\qquad \mathcal L_{\mathrm{pull}} = \frac{1}{2}\left(\mathrm{tr}(\hat\Sigma_k^{-1} J_G J_G^{\top}) - \log\det(\hat\Sigma_k^{-1} J_G J_G^{\top}) - D\right)
$$

Maintains stationary-confidence anisotropic covariances (full SPD for D<=64, diagonal for D>64) with 100%-LTC merge/split and Marchenko-Pastur shrinkage, while curvature-compensated GL(D)-invariant Whitened Burg Log-Det pullback matches local generator covariance geometry.

**Zero-Autograd Scale-Equivariant Critic Regularizer**

$$
R_{\mathrm{axiom}}(D) = \lambda_{\mathrm{hinge}}(\hat s)\left(\mathbb E_x[\lVert\nabla_x D(x)\rVert_2^2] + \mathbb E_y[\lVert\nabla_y D(y)\rVert_2^2]\right) + \frac{\gamma_{\mathrm{gauge}}}{2}\bar D^2
$$

Uses fwAD primary probes with capability-based precision-aware central secant fallback (zero torch.autograd.grad), continuous element-budget K(d) & b_reg(B,d) probe sizing, U-statistic d_eff on vectors and sqrt(dim_x) on 4D images (dim_x>256), and zero-Jensen EMA hinge onset at 4*kappa^2.

**Mantissa-Exponent Adam (ME-Adam) Scale-Invariant Equilibration**

$$
\tilde g_t = \mathrm{ldexp}(g_t, -\log_2 s_{\mathrm{ref},t}),\qquad \Delta\theta_t = -\eta\thinspace\frac{m_{\mathrm{unit},t}}{\sqrt{v_{\mathrm{unit},t}} + \varepsilon}
$$

Tracks FP32 unit-mantissa moments (m_unit, v_unit) under a shared FP64 exponent log2_ref clamped to +0.25 bits/step upward (36-decade scale invariance and 2-step spike immunity) and unclamped downward (preserving Adam coordinate-wise SNR braking across wide Conv+BN GANs without _bn_net_ids hacks).

## Simplified pseudocode

```text
Fix one unchanged global clock-free recipe (`preset="axiom"`, ME-Adam lr=0.0002, d_lr_mult=1.0, prior_lr_mult=200.0, betas=d_betas=(0.5, 0.999), strictly constant learning rates).
For each task-owned training update:
  Sample real batch x and latent z from the task prior P; compute detached fake batch y_det = stop_grad(G(z)) and push compact feature projections into the detach-surviving capture ring.
  Evaluate critic loss plus zero-autograd.grad scale-equivariant R1+R2 penalty (fwAD primary + capability-based precision-aware central secant fallback, continuous element-budget K(d) & b_reg(B,d) probes, U-statistic d_eff on vectors and sqrt(dim_x) on 4D images with dim_x>256, EMA hinge onset at 4*kappa^2) and zero-mean logit gauge.
  Step D via AxiomOptimizer (global architecture-agnostic Mantissa-Exponent Adam: FP32 m_unit & v_unit with clamped log2_ref upward tracking, fused _foreach_* fast path, prime-67 coprime odd-stride sketch chatter damping, and 36-decade loss-scale invariance).
  With D fixed, recompute differentiable y = G(z) and evaluate generator loss: distance-contrast-gated (kappa_struct) conformal k=3 Voronoi Sinkhorn-debiased transport + k=4 orphan rescue + dimension-agnostic FP64 Halley/coupled-NS conditional fiber operator bank + GPU-vectorized Hamilton atomic commitment ledger + anisotropic Laguerre-Pythagorean prototype atlas & Whitened Burg Log-Det pullback isometry.
  Project conflicting protected objectives via streaming zero-pinv direction_blend and enforce fork_rng-isolated batch-RMS verified pushforward trust.
  Step G, trainable prior P, and optional encoder E via AxiomOptimizer's fused _foreach_* ME-Adam fast path.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Selectable non-saturating logistic adversarial loss augmented with distance-contrast-gated (`kappa_struct`) conformal k=3 Voronoi Sinkhorn-debiased relativistic transport, k=4 orphan rescue, dimension-agnostic O(dc)xO(dx)-equivariant FP64 Halley/coupled-NS conditional fiber operator matching on conditioned hosts, GPU-vectorized Hamilton atomic commitment ledger on discrete-atomic hosts, smoothly `g_conn`-gated simplicial manifold interpolation, and anisotropic Laguerre-Pythagorean prototype & Whitened Burg Log-Det pullback isometry. |
| Optimizer | AxiomOptimizer (`optimizer_family="axiom"`, `particlegan/_axiom/optimizer.py`, `ME-Adam`, `betas=d_betas=(0.5, 0.999)`, `prior_betas=(0.0, 0.999)`, BF16 channels-last conv training, streaming zero-pinv `direction_blend`): global architecture-agnostic Mantissa-Exponent Adam tracking FP32 `m_unit` & `v_unit` under a shared FP64 exponent `log2_ref` (clamped `+0.25` bits/step upward for spike immunity, unclamped downward for automatic Adam SNR braking), fused `_foreach_*` kernels, prime-67 coprime odd-stride sketch chatter damping, 36-decade loss-scale invariance, and `fork_rng`-isolated batch-RMS verified pushforward trust (zero `_bn_net_ids` or architecture-sniffing hacks). |
| Learning rates and annealing | Strictly constant (`lr_floor=1.0`, `network_lr_floor=1.0`): global LR $0.0002$, critic multiplier $1.0$, and prior multiplier $200.0$ (`prior_reg=0.02`, `t1_prior_row_lr=0.06`), with zero step-count annealing. |
| Parameter-gradient clipping | None. Step equilibration operates through Mantissa-Exponent Adam's clamped upward `log2_ref` spike guard, prime-67 sketch chatter damping, and `fork_rng`-isolated batch-RMS pushforward trust without hard parameter clipping. |
| Critic penalties and anchors | Zero-`autograd.grad` scale-equivariant R1+R2 critic regularizer (`critic_formulation="axiom"`, `reg_coeff=1.0`, `reg_kappa=1.0`, `ema_decay=0.995`, zero-mean logit gauge): `fwAD` primary with capability-based precision-aware central secant fallback (no class-name sniffing), continuous element-budget `K(d)` and `b_reg(B, d)` probes, U-statistic intrinsic effective dimension `d_eff` on vectors/small tensors and `sqrt(dim_x)` coordinate scaling on 4D images with `dim_x > 256`, and zero-Jensen EMA hinge onset at `4.0 * kappa^2`. |
| Damping and update guards | Strictly clock-free, weak-registry attr-free schema-2 checkpointed state preserving FP32 optimizer mantissas across BF16/FP16 reload, carrying 6-channel thermal EMA (`kappa >= 0.5` observation guard), stationary-confidence anisotropic Laguerre prototype atlas (`b_k >= 1`, 100%-LTC merge/principal-axis split, directional LTC coalescence + Marchenko-Pastur shrinkage), continuous annular-gap ratio `rho_atom` + GPU Hamilton commitment ledger, detach-surviving capture ring, and `C1` chi-squared tail-guarded FP64 conditional fiber bank; zero global state and zero step counters. |
| Training and sampling noise | Zero scheduled additive critic-input or generator-output training noise (`input_noise_std=0.0`, `output_noise_std=0.0`). Task-declared MoG intrinsic sigma and serving contracts are preserved unchanged. |
| Parameter averaging and serving | Generator EMA decay=$`0.995`$ declared in recipe metadata with `serve_average=0.0`; all evaluations score live unaveraged weights. |

## Configuration differences

- Clean-slate modular architecture: 9 acyclic modules under `particlegan/_axiom/` (`math_ops.py`, `state.py`, `atlas.py`, `fiber.py`, `critic.py`, `optimizer.py`, `prior.py`, `transport.py`, `loss.py`) plus `particlegan/axiom.py`, enforcing Ruff C901 <= 10 and Radon BoolCC <= 15 with zero `autograd.grad`/`svd`/`eigh`/`pinv`/`torch.compile`, zero sibling legacy imports, and zero new `Recipe` fields (179 exact).
- Opt-in research/production family (`preset="axiom"`): keeps `DEFAULT_RECIPE = "unified_v12"` unchanged and carries `default_adoption: false`; Forge calibration acceptance remains BLOCKED under `configs/forge/calibration/criteria-v1.json`.
- Promoted `axiom-v6` `discriminator_stability` rev-21 NVIDIA L4 results (`67b6a4cf7`): **26 PASS / 31 FAIL / 2 UNKNOWN (gated)** on the 59-task suite (`26/58` active quality/frontier + `0/1` diagnostic `precision_gaussian_fp32`), **5/11** Tier-1 Required + **1/1** Tier-1 Stretch PASS (`t3_iso_beyond_horizon_init`), **3/3 (100%) Tier-3 Required long-horizon endurance sweep** (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`), **PASSED `bn_dcgan_rgb32_b256_diagnostic`** (`class_coverage=1.0`, `class_entropy_norm=0.985`, `class_mass_tv=0.106`), all 3 `native100` (`grid100`, `rotated100`, `staggered100`), `five_word_joint_smoke_1800s`, `bytegan_hypercube8`, `fl_law2_pure_adversarial_codim1`, `fl_law41_trust_rare1pct_tanh`, `fl_law42_swap_deep_critic_16l`, `fl_law1_noisy_atomic_codebook_v2`, `img_bars4_residual16_v2`, `fl_law44_two_scale_stationary`, and `nash_*`.
- Real-world BN-DCGAN postmortem (`reports/me-adam-bn-2026-11-28.md`, 32x32 CIFAR-10 Radford BN-DCGAN, `B=256`, `fid50k_train`): `axiom-v6` (`ME-Adam`, zero overrides) converged smoothly without spikes to **`41.32` FID @ 100k** (`57.85 @ 10k`, `42.48 @ 30k`, `42.7 it/s`, `opt_G/D.log2_damp = 0.00`), whereas Glorot per-step unit-RMS `beta1=0` stalled at `103.15 @ 10k -> 117.66 @ 30k` (`opt_D.log2_damp = -8.28`, `311x` critic slowdown) and `unified-v15` stalled at `239.66 @ 10k` (`9-15 it/s`, saturated critic `margin=+12.0`).
- Honest remaining rev-21 numerical failures on `axiom-v6` (`67b6a4cf7`, `NVIDIA L4`): uniform `lr=0.0002` slows narrow short-horizon MLPs, failing 6/11 Tier-1 Required tasks (`gaussian1d_smoke_v2`, `model_ae_gan_multimodal`, `model_vae_categorical`, `model_vae_hard`, `ring16_acquisition_v2`, `t3_iso_scale_mass_8x`), DDGAN chains (`ddgan_gaussian_chain_v2`, `ae_ddgan_gaussian_chain_v2` gating both bimodal children), deep `grid100_*`, `precision_gaussian_{fp32,mxfp8,nvfp4}`, `fl_law1_aniso_unequal_modes`, `fl_law1_highd_rank_d32_v2`, `fl_law2_groupnorm_and_vit_sprites_v2`, `fl_law3_highd_orphan_d32_v2`, `fl_law42_deep_resbn_and_conv1x1_v2`, and the 3 newly active Tier-4 roadmap tasks (`cgan_overlapping_classes`, `model_misgan_four_mode`, `ring16_bigan_continuous`). Historical `axiom-v5` rev-9 RTX A6000 results (`45 PASS / 2 FAIL`, `32.84 ms/step`, `8.254 J/step` idle NVML) remain preserved separately in archived policy cohorts and `reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json`.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/axiom.py](../../../particlegan/axiom.py)
- [particlegan/_axiom/__init__.py](../../../particlegan/_axiom/__init__.py)
- [particlegan/_axiom/math_ops.py](../../../particlegan/_axiom/math_ops.py)
- [particlegan/_axiom/state.py](../../../particlegan/_axiom/state.py)
- [particlegan/_axiom/atlas.py](../../../particlegan/_axiom/atlas.py)
- [particlegan/_axiom/fiber.py](../../../particlegan/_axiom/fiber.py)
- [particlegan/_axiom/prior.py](../../../particlegan/_axiom/prior.py)
- [particlegan/_axiom/critic.py](../../../particlegan/_axiom/critic.py)
- [particlegan/_axiom/loss.py](../../../particlegan/_axiom/loss.py)
- [particlegan/_axiom/transport.py](../../../particlegan/_axiom/transport.py)
- [particlegan/_axiom/optimizer.py](../../../particlegan/_axiom/optimizer.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [configs/forge/ideas/axiom-v1.json](../../../configs/forge/ideas/axiom-v1.json)
- [configs/forge/ideas/axiom-v4.json](../../../configs/forge/ideas/axiom-v4.json)
- [configs/forge/ideas/axiom-v5.json](../../../configs/forge/ideas/axiom-v5.json)
- [configs/forge/ideas/axiom-v6.json](../../../configs/forge/ideas/axiom-v6.json)
- [reports/me-adam-bn-2026-11-28.md](../../me-adam-bn-2026-11-28.md)
- [reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json](../studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json)
- [reports/axiom/axiom-study.md](../../axiom/axiom-study.md)
- [reports/axiom/axiom-v4-failure-analysis.md](../../axiom/axiom-v4-failure-analysis.md)
- [reports/axiom/design-spec.md](../../axiom/design-spec.md)
- [reports/axiom/four-laws-benchmark.md](../../axiom/four-laws-benchmark.md)
- [reports/axiom/gap-analysis.md](../../axiom/gap-analysis.md)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

No current selected-recipe update timings are measured. Missing timing cells remain **unknown**.

<a name="cohort-cuda-09ccd56831f0"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [axiom-v6](../../../configs/forge/ideas/axiom-v6.json).

Recorded qualification: **tier 0**, discriminator_stability revision 21. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 22, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 21 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `758adeb03dfc78d06d9007241b05062c7274bb70d0af4e31dc33466eb6db2fb2`. Candidate revision: `b69e0a86321118e5553994cc96b977ce9bf7c7f24249317f159ef01fff27c3d1`. Runtime cohort: `4469626f7b6c4cff679033d9b830435fd9b23935aa12ef58a0926f35bc73db2f`.

[Frozen numerical evidence](../technique-evidence/12a1d6d80c15d9644a081b0b597df932b3c222d007721c1d54a388b5da1a7e1a.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: current_measurement. Promote axiom-v6 (ME-Adam) as the selected axiom configuration following ordinary clean-commit discriminator_stability rev-21 CUDA measurement on NVIDIA L4 at 67b6a4cf718c (5/11 Tier 1 required PASS, 1/1 Tier 1 stretch PASS, 3/3 Tier 3 endurance PASS, bn_dcgan_rgb32_b256_diagnostic PASS, 26/57 executed tasks PASS; honest numerical failures on 31 tasks including narrow short-horizon MLP Tier-1 tasks and DDGAN chains). Actual executed-policy qualification retains its source-bound proof; screening calibration remains BLOCKED under criteria-v1.json and this pin carries no calibrated default_adoption claim.

</details>

Complete current Tier 1 measurement in: discriminator_stability. PASS and FAIL are both measured outcomes; other cohorts retain their own required cells.

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | [3/5](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) | [6/11](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) | [2/2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4) | [11/18](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | — |
| [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [5/11](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | [16/28 (3 not run)](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | [3/3](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | [24/42 (3 not run)](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [2/18 (1 not run)](axiom.md#cohort-cuda-09ccd56831f0-held) |
| [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison) | [2/4](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) | [6/11](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) | [1/1](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-4) | [9/16](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison) | — |
| [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | [2/4](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) | [6/11](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) | [1/1](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4) | [9/16](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | — |
| [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage) | [2/4](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | [6/11](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-3) | [0/0](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-4) | [8/15](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-09ccd56831f0-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_gan_multimodal](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_reconstruction](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_vae_hard](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [bytegan_hypercube8](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | FAIL | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | FAIL | matches recorded run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | FAIL | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | FAIL | matches recorded run |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | FAIL | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | PASS | matches recorded run |
| [grid100_14k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | PASS | matches recorded run |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [clockfree_continuous](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3), [formulation_comparison](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3), [host_profile_transfer](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [grid100_res16_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [model_misgan_four_mode](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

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
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | diagnostic | FAIL | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | diagnostic | FAIL | matches recorded run |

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
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |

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
| [bytegan_hypercube8](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |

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
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | FAIL | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [grid100_14k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4"></a>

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
| [dcgan_performance_r64](axiom.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](axiom.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](axiom.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](axiom.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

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

**discriminator_stability — revision 22**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **1 / 1 / 0 / 16**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | required | FAIL | matches recorded run |
| [model_ae_gan_multimodal](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | required | FAIL | matches recorded run |
| [model_vae_categorical](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | required | FAIL | matches recorded run |
| [interp_sparse_arc](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | required | FAIL | matches recorded run |
| [model_ae_reconstruction](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | FAIL | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | required | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | required | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | required | PASS | matches recorded run |
| [bytegan_hypercube8](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | required | PASS | matches recorded run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | required | FAIL | matches recorded run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | required | FAIL | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | required | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | required | FAIL | matches recorded run |
| [ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | required | FAIL | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | required | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | required | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | required | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | required | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | recorded definition unavailable |
| [fl_law5b_intrinsic_subspace_d64](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [five_word_joint_hold_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | required | PASS | matches recorded run |
| [grid100_14k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (17 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | FAIL | matches recorded run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [grid100_res16_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | FAIL | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [precision_gaussian_fp32](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32) | diagnostic | FAIL | matches recorded run |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | FAIL | matches recorded run |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | FAIL | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | FAIL | matches recorded run |
| [model_misgan_four_mode](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | FAIL | matches recorded run |

</details>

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
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | FAIL | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |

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
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |
| [interp_sparse_arc](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | FAIL | matches recorded run |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [dcgan_performance_r256](axiom.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | diagnostic | PASS | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | FAIL | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | FAIL | matches recorded run |
| [grid100_res16_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | FAIL | matches recorded run |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | diagnostic | PASS | matches recorded run |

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
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | FAIL | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4"></a>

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
| [model_misgan_four_mode](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |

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
| [interp_sparse_arc](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | FAIL | matches recorded run |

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
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | FAIL | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | FAIL | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | FAIL | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | FAIL | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |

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
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_width](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | diagnostic | FAIL | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | FAIL | matches recorded run |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | FAIL | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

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
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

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
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | FAIL | matches recorded run |
| [grid100_res16_tanh](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | FAIL | matches recorded run |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | FAIL | matches recorded run |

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
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | FAIL | matches recorded run |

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
| [model_vae_hard](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | diagnostic | FAIL | matches recorded run |
| [model_vae_categorical](axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | diagnostic | FAIL | matches recorded run |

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

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**ae_ddgan_gaussian_chain_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.670438 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.624908 | >= 0.65 | FAIL |
| final_normalized_mean | 0.0405044 | <= 0.45 | PASS |
| final_projection_cdf | 0.0796893 | <= 0.2 | PASS |
| paired_nmse | 0.0652866 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 30.5642 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.26366 | <= 0.25 | FAIL |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.22857 | <= 1.8 | PASS |
| t1_q0_covariance_eigen_min | 1.09886 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 1.92381 | <= 0.65 | FAIL |
| t1_q0_projection_cdf | 0.632796 | <= 0.26 | FAIL |
| t1_q1_covariance_eigen_max | 1.19934 | <= 1.8 | PASS |
| t1_q1_covariance_eigen_min | 1.05739 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.110131 | <= 0.65 | PASS |
| t1_q1_projection_cdf | 0.0665164 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.904334 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.72002 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0935049 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.0685494 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.888116 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.720583 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.235097 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.12921 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.980201 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.916405 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.222137 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0944995 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 0.976553 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.925452 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0883163 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0450945 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03491 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.991924 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0717291 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0395431 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01574 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.953199 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.00784154 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0183295 | <= 0.12 | PASS |

Recorded terminal passing observations: **0**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/4ccd639a671241979527190a09fbd354.json)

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

**bn_dcgan_rgb32_b256_diagnostic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bn_dcgan_rgb32_b256_diagnostic quality (3/3 terminal checks); B=256 latency telemetry 43.65ms (ref <= 38ms, status=telemetry_above_reference)

Actual task device: `0` (recorded execution receipt).

Used by: [bn_dcgan_b256_diagnostic / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_coverage | 1 |
| class_entropy_norm | 0.985262 |
| class_mass_tv | 0.106445 |
| completed_updates | 1200 |
| critic_accuracy | 0.650391 |
| critic_fake_mean | -1.23972 |
| critic_logit_std | 0.753515 |
| critic_margin | 0.916064 |
| critic_pair_acc | 0.84375 |
| critic_real_mean | -0.323661 |
| cuda_latency_enforced | False |
| cuda_latency_gate_status | telemetry_above_reference |
| data_pooled8_med_nn_ratio | 0.591383 |
| feature_fid | 18.5968 |
| finite_fraction | 1 |
| images_per_second | 5844.77 |
| measured_updates | 1192 |
| min_class_mass | 0.0585938 |
| pixel_diversity_ratio | 0.998946 |
| runtime_device_type | cuda |
| sample_count | 1024 |
| spectral_l1 | 0.0208229 |
| step | 1200 |
| update_ms_median | 43.648 |
| update_ms_p95 | 45.2172 |

[Compact metrics and receipt provenance](../technique-receipts/e2c605d2d1b440c9b544813f677746be.json)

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

**bytegan_bigan_dictionary: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed bytegan_bigan_dictionary thresholds: valid_particle_fraction == 1.0, valid_unique_bytes == 256, recon_valid_exact_bytes == 256

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 2 |
| encoder_cycle_match_bytes | 254 |
| encoder_nearest_dist_mean | 0.027965 |
| encoder_particle_bijection_bytes | 256 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 0.984375 |
| mass_tv | 0.00585938 |
| max_bit_error | 0.869221 |
| mean_abs_bit | 0.998931 |
| min_bit_margin | 0.130779 |
| orphan_count | 2 |
| recon_max_bit_error | 1.8987 |
| recon_rms_bit_error | 0.0827689 |
| recon_sign_exact_bytes | 254 |
| recon_valid_exact_bytes | 254 |
| rms_bit_error | 0.0262357 |
| step | 6000 |
| unique_bytes | 254 |
| valid_collision_count | 1 |
| valid_particle_fraction | 0.996094 |
| valid_unique_bytes | 254 |

[Compact metrics and receipt provenance](../technique-receipts/75fb44aa21394694a45ec6c19eb26545.json)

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

**bytegan_hypercube8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bytegan_hypercube8 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1 |
| mass_tv | 0 |
| max_bit_error | 0.000740886 |
| mean_abs_bit | 1.00021 |
| min_bit_margin | 0.999529 |
| orphan_count | 0 |
| rms_bit_error | 0.000247743 |
| step | 4000 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/8bfcd86a2e4b44588de17d2196bef83a.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed cgan_overlapping_classes thresholds: mean_center_err <= 0.12, min_cov_eig_ratio >= 0.6

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_mass_tv | 0.050293 |
| classes_covered | 4 |
| max_cov_eig_ratio | 1.1194 |
| mean_center_err | 0.0948254 |
| min_cov_eig_ratio | 0.595668 |
| overlap_density_ratio | 0.838017 |
| step | 3000 |

[Compact metrics and receipt provenance](../technique-receipts/93088f2daa2e494da4757f32df499c67.json)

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

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/4bfaf5effdc247fcb21fa0612e0e2d4d.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-2984c7ab5b4f026ba2e5d2f7](../records/readout-2984c7ab5b4f026ba2e5d2f7.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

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

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-69f7d043a14e2780fb2cdd4a](../records/readout-69f7d043a14e2780fb2cdd4a.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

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

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-2984c7ab5b4f026ba2e5d2f7](../records/readout-2984c7ab5b4f026ba2e5d2f7.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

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

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-2984c7ab5b4f026ba2e5d2f7](../records/readout-2984c7ab5b4f026ba2e5d2f7.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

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

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

**ddgan_gaussian_chain_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.735356 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.684236 | >= 0.65 | PASS |
| final_normalized_mean | 0.0413596 | <= 0.25 | PASS |
| final_projection_cdf | 0.0803841 | <= 0.12 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 0.794441 | <= 1.4 | PASS |
| t1_q0_covariance_eigen_min | 0.741193 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 1.42559 | <= 0.45 | FAIL |
| t1_q0_projection_cdf | 0.587442 | <= 0.26 | FAIL |
| t1_q1_covariance_eigen_max | 1.11097 | <= 1.4 | PASS |
| t1_q1_covariance_eigen_min | 0.960808 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.0688413 | <= 0.45 | PASS |
| t1_q1_projection_cdf | 0.0929738 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.780866 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.610193 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.33199 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.169422 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.857255 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.690749 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.181958 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.110094 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.95765 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.885289 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.325724 | <= 0.25 | FAIL |
| t3_q0_projection_cdf | 0.13532 | <= 0.12 | FAIL |
| t3_q1_covariance_eigen_max | 0.967071 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.913408 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0547252 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0309192 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03306 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.991832 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.103494 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0513338 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01897 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.952466 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0132995 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0260073 | <= 0.12 | PASS |

Recorded terminal passing observations: **0**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/f1e97a6bc7c541ff82afbd75a56a9ac5.json)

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

**five_word_joint_hold_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. every joint generation/inverse check throughout the fixed continuation window

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 4834 |
| mass_apple | 0.193359 |
| mass_berry | 0.191406 |
| mass_grape | 0.205078 |
| mass_lemon | 0.194336 |
| mass_melon | 0.21582 |
| mass_tv | 0.0208984 |
| minimum_reconstruction_token_probability | 0.951572 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 0.01967 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 4834 |

[Compact metrics and receipt provenance](../technique-receipts/f8bcb1d73f6a4170b161af995d015aec.json)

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

**five_word_joint_smoke_1800s: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. any scheduled full joint pass plus independent same-state confirmation

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 20001 |
| mass_apple | 0.208008 |
| mass_berry | 0.210938 |
| mass_grape | 0.195312 |
| mass_lemon | 0.198242 |
| mass_melon | 0.1875 |
| mass_tv | 0.0189453 |
| minimum_reconstruction_token_probability | 0.955477 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 0.018273 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 20001 |

[Compact metrics and receipt provenance](../technique-receipts/28613a36b50643c1be506b14b3195c17.json)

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

**fl_law1_aniso_unequal_modes: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_aniso_unequal_modes thresholds: mode_recall >= 1.0, precision >= 0.85, min_cov_eig_ratio >= 0.35, max_cov_eig_ratio <= 2.2

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| finite_fraction | 1 |
| mass_tv | 0.0427246 |
| max_cov_eig_ratio | 2.5041 |
| mean_aspect_ratio | 4.43148 |
| min_cov_eig_ratio | 0.184173 |
| min_margin | -0.47379 |
| mode_recall | 1 |
| modes | 8 |
| precision | 0.842773 |
| step | 1500 |

[Compact metrics and receipt provenance](../technique-receipts/0929d9d2caa44ea9ae3f84cc46b86de6.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_highd_rank_d32_v2 thresholds: core_eig_min >= 0.25

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.294253 |
| core_eig_max | 2.58111 |
| core_eig_min | 0.227539 |
| finite_fraction | 1 |
| mass_tv | 0.00541667 |
| min_margin | -0.0898444 |
| modes | 5 |
| orphan_recall | 0.907389 |
| precision | 0.968587 |
| step | 1400 |

[Compact metrics and receipt provenance](../technique-receipts/884387c3db854f24b71afdc14762954e.json)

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

**fl_law1_noisy_atomic_codebook_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law1_noisy_atomic_codebook_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| atom_recall | 1 |
| captured_atoms | 64 |
| finite_fraction | 1 |
| mass_tv | 0.0817039 |
| min_margin | 0 |
| outlier_rate | 0 |
| rms_nearest_dist | 0.0275499 |
| step | 1600 |

[Compact metrics and receipt provenance](../technique-receipts/54e49249b9854b81a90a36d0f801a450.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law2_groupnorm_and_vit_sprites_v2 thresholds: mode_coverage >= 1.0, mass_tv <= 0.14

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_grad_max | 0.702879 |
| critic_grad_med | 0.576849 |
| finite_fraction | 1 |
| mass_tv | 0.75 |
| mean_step_ms | 109.735 |
| min_margin | -4.35714 |
| mode_coverage | 0.25 |
| modes | 1 |
| sprite_hq | 1 |
| step | 1600 |
| template_rmse | 0.0915433 |

[Compact metrics and receipt provenance](../technique-receipts/1995d0f2c92048b39e9d0c5c035e8289.json)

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

**fl_law2_pure_adversarial_codim1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_pure_adversarial_codim1 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| angular_tv | 0.0712891 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| manifold_mae | 0.0162616 |
| min_margin | 0 |
| normal_grad_max | 0.22216 |
| normal_grad_norm | 0.204675 |
| normal_orbit_ptp | 0.0462287 |
| normal_orbit_r_tail | 0.00558505 |
| step | 1200 |

[Compact metrics and receipt provenance](../technique-receipts/296668d3e8044da9a330c04199bf0aee.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law3_highd_orphan_d32_v2 thresholds: canon_plane_eig_min >= 0.25

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.208595 |
| core_eig_max | 2.41489 |
| core_eig_min | 0.153943 |
| finite_fraction | 1 |
| mass_tv | 0.0121484 |
| min_margin | -0.16562 |
| modes | 5 |
| orphan_recall | 0.939941 |
| precision | 0.972819 |
| step | 1200 |

[Compact metrics and receipt provenance](../technique-receipts/61464c347a8444ae85fa91f104909137.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_ood_disp_ratio | 2.18328 |
| diag_realized_step_max | 0.000366729 |
| finite_fraction | 1 |
| mass_tv | 0.00731934 |
| min_margin | 0 |
| modes | 5 |
| precision | 0.989014 |
| rare_mode_recall | 0.793457 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/91f52a8d8d9d4dd1a64e85b9ae8bea67.json)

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

**fl_law42_deep_resbn_and_conv1x1_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law42_deep_resbn_and_conv1x1_v2 thresholds: var_ratio_err <= 0.25

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv1x1_sw1 | 0.0475763 |
| conv1x1_sw1_abs_diff | 0.00302385 |
| conv1x1_sw1_ratio | 1.06787 |
| diag_d_max_s1 | 1.67417 |
| diag_s_therm | 1 |
| diag_stiff_gate_mean | 0 |
| finite_fraction | 1 |
| min_margin | 0 |
| step | 500 |
| sw1 | 0.0445524 |
| var_ratio | 0.913798 |
| var_ratio_err | 0.0862018 |

[Compact metrics and receipt provenance](../technique-receipts/3bdf8b7e3ed743ae92c86ac429b818f7.json)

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

**fl_law42_swap_deep_critic_16l: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_critic_r_stable | 1.03476 |
| diag_valley_sep | 0.476562 |
| finite_fraction | 1 |
| hq | 0.99292 |
| mass_tv | 0.0175781 |
| min_margin | 0 |
| modes | 8 |
| step | 800 |
| valley_fraction | 0 |

[Compact metrics and receipt provenance](../technique-receipts/9978449c1d8b478581a693eb93612ebd.json)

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

**fl_law44_two_scale_stationary: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_scale_sw1_abs_diff | 0.00614553 |
| finite_fraction | 1 |
| high_hq | 0.998047 |
| high_mass_tv | 0.0258789 |
| high_modes | 4 |
| high_sw1 | 0.0488314 |
| low_hq | 0.986816 |
| low_mass_tv | 0.0249023 |
| low_modes | 4 |
| low_sw1 | 0.054977 |
| min_margin | 0 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/dad603952ece498d8cedc461c8acf0e8.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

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

<a name="cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0585183 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.273478 | <= 0.2 | FAIL |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.6436 | <= 1.2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/4a69fde4be9340558a28f69552893556.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-grid100"></a>

### grid100

**grid100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0315371 |
| accuracy_pass | True |
| accuracy_score | 0.349755 |
| all_finite | True |
| center_max_sigma | 0.133094 |
| center_rms_sigma | 0.0601072 |
| cov_frob_rms | 0.112329 |
| cov_trace_bias | 0.0315371 |
| frozen_pass | True |
| mass_tv | 0.02596 |
| n | 100000 |
| passed | True |
| precision | 0.97578 |
| precision_gap | 0.013111 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0140178 |
| valid_n | 100000 |
| within_radius_n | 97578 |

[Compact metrics and receipt provenance](../technique-receipts/96795d85acf94a94b3ff197c61933140.json)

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

**grid100_14k: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0257392 |
| accuracy_pass | True |
| accuracy_score | 0.308645 |
| all_finite | True |
| center_max_sigma | 0.171658 |
| center_rms_sigma | 0.0646918 |
| cov_frob_rms | 0.0782194 |
| cov_trace_bias | -0.0257392 |
| frozen_pass | True |
| mass_tv | 0.0227 |
| n | 100000 |
| passed | True |
| precision | 0.98581 |
| precision_gap | 0.003081 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0110159 |
| valid_n | 100000 |
| within_radius_n | 98581 |

[Compact metrics and receipt provenance](../technique-receipts/c5968699fae54beba8c1b72335e6c433.json)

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

**grid100_mlp16_10k: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | unavailable |
| accuracy_pass | False |
| accuracy_score | unavailable |
| all_finite | True |
| center_max_sigma | unavailable |
| center_rms_sigma | unavailable |
| cov_frob_rms | unavailable |
| cov_trace_bias | unavailable |
| frozen_pass | False |
| mass_tv | 0.02274 |
| n | 100000 |
| passed | False |
| precision | 0.925 |
| precision_gap | 0.063891 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | unavailable |
| valid_n | 100000 |
| within_radius_n | 92500 |

[Compact metrics and receipt provenance](../technique-receipts/786fa2a009634ce893dbba9287d32110.json)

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

**grid100_res16_scaled_tanh_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | unavailable |
| accuracy_pass | False |
| accuracy_score | unavailable |
| all_finite | True |
| center_max_sigma | unavailable |
| center_rms_sigma | unavailable |
| cov_frob_rms | unavailable |
| cov_trace_bias | unavailable |
| frozen_pass | False |
| mass_tv | 0.02188 |
| n | 100000 |
| passed | False |
| precision | 0.93782 |
| precision_gap | 0.051071 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | unavailable |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 93782 |

[Compact metrics and receipt provenance](../technique-receipts/fcd47a665d814af2bd43f8932245654c.json)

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

**grid100_res16_tanh: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. coverage, sustained live accuracy, or independent holdout failed

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.318563 |
| accuracy_pass | False |
| accuracy_score | 2.11411 |
| all_finite | True |
| center_max_sigma | 0.317729 |
| center_rms_sigma | 0.161488 |
| cov_frob_rms | 0.469151 |
| cov_trace_bias | -0.318563 |
| frozen_pass | False |
| mass_tv | 0.0186 |
| n | 100000 |
| passed | False |
| precision | 0.99168 |
| precision_gap | 0.002789 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.166135 |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 99168 |

[Compact metrics and receipt provenance](../technique-receipts/a8b6febb46374031a5d7a4967dcf9b9c.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-img_bars4"></a>

### img_bars4

**img_bars4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **11**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/27d2ef79d7c347d7bf7cfa5358fd896d.json)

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

**img_bars4_residual16_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e4258dbc2c5c4d748c50475be3e907e4.json)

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

**img_blobs4: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0 | >= 0.9 | FAIL |
| modes | 0 | >= 4 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1da4ef847cce474ca7a8c5598c243270.json)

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

**img_intensity2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.0625 | >= 0.9 | FAIL |
| modes | 0 | >= 2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c1bec1e67de94e36b9cb98ed68368857.json)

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

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **13**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e320d5f1172345e49558661ce70c5361.json)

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

**interp_img_patch_shift: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_img_patch_shift thresholds: endpoint_rmse <= 0.09, interp_rmse <= 0.1, interp_peak >= 0.78, quadrant_coverage == 4

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_rmse | 0.182191 |
| edge_count | 21 |
| endpoint_hq | 0 |
| endpoint_rmse | 0.198757 |
| finite_fraction | 1 |
| interp_hq | 0 |
| interp_peak | 0.0837193 |
| interp_rmse | 0.188672 |
| midpoint_novelty | 7.89105 |
| output_knn_interp_peak | 0.0948429 |
| output_knn_interp_rmse | 0.184634 |
| quadrant_coverage | 0 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/bed3adcd38d9401a8fdd7d10eb674705.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_saddle_barycentric thresholds: barycenter_surface_mae <= 0.09, barycenter_hq >= 0.72, endpoint_surface_mae <= 0.08

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| barycenter_hq | 0.698795 |
| barycenter_novelty | 0.901087 |
| barycenter_surface_mae | 0.0863981 |
| edge_midpoint_surface_mae | 0.0575244 |
| endpoint_hq | 0.78125 |
| endpoint_surface_mae | 0.0541115 |
| finite_fraction | 1 |
| output_knn_barycenter_mae | 0.0733706 |
| step | 1000 |
| triangle_count | 83 |
| xy_bins_covered | 15 |

[Compact metrics and receipt provenance](../technique-receipts/0981d809c808428db8dc040d738ac17a.json)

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

**interp_sparse_arc: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed interp_sparse_arc gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.225 |
| edge_count | 32 |
| endpoint_arc_bins | 15 |
| endpoint_hq | 0.9375 |
| finite_fraction | 1 |
| interp_arc_bins | 28 |
| interp_hq | 0.875 |
| interp_mean_dist | 0.115062 |
| midpoint_novelty | 0.46888 |
| output_knn_interp_hq | 0.793103 |
| step | 900 |

[Compact metrics and receipt provenance](../technique-receipts/3ce99ace925c479eb386a79b97bbe65b.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 1.82954 | <= 1 | FAIL |
| component_max_eigen_ratio | 82.9399 | <= 4 | FAIL |
| component_min_eigen_ratio | 5.22965 | >= 0.1 | PASS |
| mass_tv | 0.136719 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.573242 | >= 0.9 | FAIL |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.0121485 | <= 0.025 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/cfab369ef3dc4b32950f86d7fb0f641c.json)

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

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00668729 | <= 0.025 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/66e4e3357bea4043b0ea440a0ef0cd0b.json)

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

**model_misgan_four_mode: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| ambiguous_hq | 0.000976562 | >= 0.9 | FAIL |
| ambiguous_mass_tv | 0.737549 | <= 0.12 | FAIL |
| ambiguous_query_coverage | 0 | >= 0.9 | FAIL |
| ambiguous_std_ratio | 0.115086 | <= 1.3 | PASS |
| hq | 0.00170898 | >= 0.9 | FAIL |
| imputer_accuracy | 0.930176 | >= 0.94 | FAIL |
| imputer_observed_error | 0 | <= 1e-06 | PASS |
| mask_tv | 0.18877 | <= 0.05 | FAIL |
| mass_tv | 0.115967 | <= 0.1 | FAIL |
| modes | 0 | >= 4 | FAIL |
| off_plane | 0.134207 | <= 0.04 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/b762b0f98b0f49459dcd582b6719f23f.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.13208 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.86792 | <= 0.15 | FAIL |
| decoder_mean_modes | 0 | >= 2 | FAIL |
| elbo_identity_error | 7.10543e-15 | <= 0.0001 | PASS |
| kl_identity_error | 8.78479e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.131104 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.868896 | <= 0.15 | FAIL |
| likelihood_modes | 0 | >= 2 | FAIL |
| posterior_mutual_information | 0.694082 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.0523281 | <= 0.05 | FAIL |
| shuffle_reconstruction_ratio | 48.4425 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/23a49b25e2d043c59ca01bed60f62144.json)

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

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.13208 | >= 0.85 | FAIL |
| decoder_mean_mass_tv | 0.86792 | <= 0.15 | FAIL |
| decoder_mean_modes | 1 | >= 2 | FAIL |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.131592 | >= 0.85 | FAIL |
| likelihood_mass_tv | 0.868408 | <= 0.15 | FAIL |
| likelihood_modes | 1 | >= 2 | FAIL |
| posterior_mutual_information | 1.19089 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.140414 | <= 0.05 | FAIL |
| shuffle_reconstruction_ratio | 17.2565 | >= 5 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1c9dbf318ace43638983675d9956bc7d.json)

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

**nash_overpowered_critic_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_critic_ring16 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.285873 |
| component_core_min_eigen_ratio | 0.467279 |
| component_covariance_error | 0.865326 |
| component_min_eigen_ratio | 0.467279 |
| covariance_error | 0.0432722 |
| finite_fraction | 1 |
| hq | 0.9729 |
| mass_tv | 0.0224609 |
| max_component_spill | 0.0769231 |
| mean_error | 0.0122525 |
| min_hq_mass_ratio | 0.871094 |
| min_mass_ratio | 0.878906 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| sw1_normalized | 0.0158072 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/d7d8d1658d1d4a36af7545d6c3c76d2c.json)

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

**nash_overpowered_generator_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_generator_ring16 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.155203 |
| component_core_min_eigen_ratio | 0.72761 |
| component_covariance_error | 0.70035 |
| component_min_eigen_ratio | 0.72761 |
| covariance_error | 0.0278253 |
| finite_fraction | 1 |
| hq | 0.975098 |
| mass_tv | 0.0349121 |
| max_component_spill | 0.0798319 |
| mean_error | 0.0129831 |
| min_hq_mass_ratio | 0.855469 |
| min_mass_ratio | 0.871094 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| sw1_normalized | 0.0149073 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/6ef13d5d8e8b4af491a531fb6327b1bc.json)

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

**nash_unequal_width_hostile_imbalance: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed nash_unequal_width_hostile_imbalance thresholds: resolved_core_min_eigen_ratio >= 0.15, resolved_core_covariance_error <= 0.65

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.48788 |
| component_core_min_eigen_ratio | 0.349888 |
| component_covariance_error | 0.477416 |
| component_min_eigen_ratio | 0.349888 |
| covariance_error | 0.0270838 |
| finite_fraction | 1 |
| hq | 0.996582 |
| mass_tv | 0.00463867 |
| max_component_spill | 0.0134875 |
| mean_error | 0.0413165 |
| min_mass_ratio | 0.985352 |
| resolved_core_covariance_error | 0.48788 |
| resolved_core_min_eigen_ratio | 0.349888 |
| resolved_max_component_spill | 0.0134875 |
| sample_count | 4096 |
| step | 1100 |
| sw1_normalized | 0.0354221 |
| target_scale | 2.1344 |

[Compact metrics and receipt provenance](../technique-receipts/0d5ba772a73d40d9a6bb1c66655a8ca5.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0470113 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.26402 | <= 0.2 | FAIL |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.73939 | <= 1.2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/345f51e872794dddbf57b8f686d7c3f7.json)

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

**precision_gaussian_mxfp8: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0421602 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.165714 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 2.19389 | <= 1.2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/92e0f01cc73e438186275c71b6149832.json)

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

**precision_gaussian_nvfp4: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.050426 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.130974 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.82634 | <= 1.2 | FAIL |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/fab5978611e54a97bfb7a4a08963da20.json)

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

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.203047 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.650111 | >= 0.15 | PASS |
| hq | 0.973877 | >= 0.85 | PASS |
| mass_tv | 0.020752 | <= 0.15 | PASS |
| max_component_spill | 0.100402 | <= 0.05 | FAIL |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/97ff4b72ddcb4a379442f74d484ecd20.json)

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

**ring16_bigan_continuous: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed ring16_bigan_continuous thresholds: recon_rmse <= 0.12, mode_consistency >= 0.98

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| consistency | 0.929199 |
| hq | 0.967773 |
| mass_tv | 0.0337412 |
| mode_consistency | 0.929199 |
| modes | 16 |
| recon_rmse | 0.362855 |
| step | 4000 |

[Compact metrics and receipt provenance](../technique-receipts/8b9e619138834139b8e1aafd541529d5.json)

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

**ring_extension_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed every extension observation without selecting another window

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| confirmation_checks | 200 |
| converged_step | 1400 |
| convergence | first consecutive qualifying window; operational quality criterion |
| extension_checks | 300 |
| extension_passing | 300 |
| first_hold_failure | unavailable |
| frozen_toy_verdicts_unchanged | True |
| hold | the next updates, disjoint from confirmation; no restart after failure |
| hold_budget | 1200 |
| hold_budget_complete | True |
| hold_checks | 1200 |
| longest_settling_streak | 200 |
| min_hq | 0.9 |
| modes | 8 |
| name | first_convergence_then_hold_v1 |
| settling_budget | 4800 |
| settling_checks | 200 |
| settling_failures | 0 |
| start_step | 1200 |
| status | PASS |
| training_feedback | False |

[Compact metrics and receipt provenance](../technique-receipts/e0df187cb49d460f8192a009e05f56ed.json)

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

**rotated100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00860959 |
| accuracy_pass | True |
| accuracy_score | 0.223865 |
| all_finite | True |
| center_max_sigma | 0.145204 |
| center_rms_sigma | 0.061848 |
| cov_frob_rms | 0.101205 |
| cov_trace_bias | 0.00860959 |
| frozen_pass | True |
| mass_tv | 0.0223 |
| n | 100000 |
| passed | True |
| precision | 0.9767 |
| precision_gap | 0.012191 |
| problem | rotated100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00513823 |
| valid_n | 100000 |
| within_radius_n | 97670 |

[Compact metrics and receipt provenance](../technique-receipts/2f3c04840ab4494f8f0c02d68b4ab5b0.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-staggered100"></a>

### staggered100

**staggered100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0022765 |
| accuracy_pass | True |
| accuracy_score | 0.190376 |
| all_finite | True |
| center_max_sigma | 0.123251 |
| center_rms_sigma | 0.0556473 |
| cov_frob_rms | 0.0921421 |
| cov_trace_bias | -0.0022765 |
| frozen_pass | True |
| mass_tv | 0.02279 |
| n | 100000 |
| passed | True |
| precision | 0.98233 |
| precision_gap | 0.006561 |
| problem | staggered100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00322683 |
| valid_n | 100000 |
| within_radius_n | 98233 |

[Compact metrics and receipt provenance](../technique-receipts/fdfd65f1a9dd497c842b106bfb27c0f6.json)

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

**t3_iso_beyond_horizon_init: PASS**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed t3_iso_beyond_horizon_init gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.474638 |
| core_min_eigen_ratio | 0.379992 |
| critic_grad_med | 5.85595e-07 |
| finite_fraction | 1 |
| hq | 0.953125 |
| init_control_modes | 2 |
| mass_tv | 0.0078125 |
| modes | 4 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/93740c3407674fc08d6143de329cfb84.json)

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed t3_iso_scale_mass_8x thresholds: core_component_covariance_error <= 0.45

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.806158 |
| core_min_eigen_ratio | 0.567116 |
| critic_grad_med | 0.15291 |
| finite_fraction | 1 |
| full_component_covariance_error | 0.857303 |
| hq | 0.980469 |
| mass_tv | 0.0407812 |
| modes | 4 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/78691818b0ca44caaedd845f48f57d0e.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.40699 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.443719 | >= 0.15 | PASS |
| hq | 0.981445 | >= 0.85 | PASS |
| mass_tv | 0.0100911 | <= 0.15 | PASS |
| sw1_normalized | 0.0305274 | <= 0.18 | PASS |

Recorded terminal passing observations: **10**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/b589f760d2424fab9915070f124c6d4e.json)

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

**vector_overlap: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.139215 | <= 0.45 | PASS |
| mean_error | 0.0177616 | <= 0.15 | PASS |
| sw1_normalized | 0.0519626 | <= 0.18 | PASS |

Recorded terminal passing observations: **21**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/5d1161a579ae46c5896efc03824bd83e.json)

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

**vector_spiral: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.357174 | <= 0.45 | PASS |
| mean_error | 0.169954 | <= 0.15 | FAIL |
| sw1_normalized | 0.144941 | <= 0.18 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/b7dd8d04c8f64d32bd3c99ea4ae307cb.json)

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

**vector_unequal_mass_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.289247 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.281771 | >= 0.15 | PASS |
| hq | 0.993652 | >= 0.85 | PASS |
| mass_tv | 0.0057422 | <= 0.15 | PASS |
| max_component_spill | 0.0138436 | <= 0.05 | PASS |
| min_mass_ratio | 0.854492 | >= 0.25 | PASS |
| sw1_normalized | 0.027458 | <= 0.18 | PASS |

Recorded terminal passing observations: **2**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/7f5b2e8a71474a1591628b51c97802be.json)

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

**vector_unequal_width: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.391934 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.463364 | >= 0.15 | PASS |
| hq | 0.99292 | >= 0.85 | PASS |
| mass_tv | 0.012207 | <= 0.15 | PASS |
| sw1_normalized | 0.0263853 | <= 0.18 | PASS |

Recorded terminal passing observations: **2**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/6213b4ed1aea453db98c76372746d569.json)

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

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.00115917 | <= 0.005 | PASS |
| p99_abs_error | 0.0101487 | <= 0.025 | PASS |
| rms_error | 0.00225089 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/699ac5e20ae448cda9376810a44aa1bb.json)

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

- [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). Entropic Optimal Transport Sinkhorn-Knopp scaling used in conformal k=3 Voronoi debiased transport.
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). First/second moment adaptive stepping generalized into scale-invariant Mantissa-Exponent Adam (ME-Adam) with clamped upward log2_ref spike immunity and automatic SNR braking.
- [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501). Online prototype quantization adapted into the stationary-confidence anisotropic Laguerre-Pythagorean prototype atlas.
