<!-- Generated Forge family report -->

# Unified

[← Family leaderboard](../technique-inventory.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `unified-v20` |
| Distinct full-suite outcomes | **64 PASS** · **5 FAIL** · 7 not measured · 1 blocked (of 77 distinct tests; fixed list `technique-inventory-full-suite-2026-12-16`) |
| Counted view requirements | Tier 1: 28/31 (3 not run) · Tier 2: 67/72 · Tier 3: 7/7 · Tier 4: 0/0 · Total: 102/110 (3 not run) |
| DCGAN r256 speed | unknown |
| Screening status | Screening Tier 1 (5 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `unified_v20`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

# Selected research default ('unified_v20', DEFAULT_RECIPE = 'unified_v20');
# Forge screening calibration remains BLOCKED (default_adoption: false).
recipe = get_recipe('unified_v20', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

Unified (selected research default `DEFAULT_RECIPE = "unified_v20"` and promoted rev-26 screening leaderboard cohort `unified-v20`, with `default_adoption: false` while calibration remains `BLOCKED`; prior `0.17.0` default `unified-v19` and prior rev-26 cohort `unified-v18`; prior `0.16.x` default `unified_v17`; prior `0.15.0` default `unified_v16`; archived rev-22 selection `unified-v15`; see `minimal` for the compact zero-NS core) is a clock-free, constant-learning-rate ParticleGAN formulation uniting mechanisms across all five evolving learning laws with zero `torch.autograd.grad`, zero `torch.linalg.svd/svdvals`, zero `torch.linalg.eigh/eigvalsh`, and zero `torch.linalg.pinv`. The promoted `unified-v20` cohort (`particlegan/_unified_v20/`, verified rev-26 NVIDIA L4 receipts at `de32c8c19f67`) achieves **`Screening Tier 1`** (`15/15` Tier-1 PASS = `11/11` required + `4/4` stretch), **`41/42` required PASS** (tying published `unified-v19` while flipping T2 required **`interp_img_patch_shift`** and T4 stretch **`bytegan_bigan_dictionary`** UP to PASS; **`102/107`** counted view requirements: `28/28` T1, `67/72` T2, `7/7` T3), **`64/70` fixed full suite (`91.4%`) / `65/71` total (`65/70` non-blocked runnable = `92.9%`)** (`23/28` stretch + `1/1` diagnostic `bn_dcgan_rgb32_b256_diagnostic`, `0` INCOMPLETE/TIMEOUT), **`14/14` (`100%`) PASS** on NVIDIA L4 `r4-occam-ablation-v1`, **`3/3` PASS** on Tier-3 endurance (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`), and **`21/26` runnable PASS (`13/17` dynamical probes: `1/3` L1, `3/3` L2, `3/5` L3, `5/5` L4, `1/1` L5)** on Colab NVIDIA L4 `aligned-laws-v5` at **`78.45 kJ`** (-18.2% vs `unified-v19`'s `95.94 kJ`, matched 13-PASS sum J-to-PASS `20.09 kJ` vs `24.30 kJ`, -17.3%) — while slashing full rev-26 suite NVML energy by **`-16.2%` (`561.30 kJ` vs `669.94 kJ`, `-108.64 kJ` saved)** and runner wall by **`-10.0%` (`4.29 h` vs `4.76 h`)**. On uncontended Colab NVIDIA L4 NVML benchmarks (`l4-unified-v20-energy-benchmark.json`, `gpu_util_before=[0,0]`, `contended=false`), `unified-v20` sets new all-time L4 energy records across all three workloads: `dcgan_r256` at **`5.178 J/step` (`2.844 J/step` dynamic)** (-7.0% total / -8.7% dynamic vs published `v19`'s `5.565 / 3.114 J/step`; -35.6% / -36.5% vs HEAD `v19`'s `8.037 / 4.479 J/step`), `90.93 ms/step` med (`86.68 ms/step` mean, `184.59 img/s`, `80.27 ms/step` sync-audit), `805.3 MiB` alloc / `874.0 MiB` reserved (-280 MiB reserved vs `v19`), `284 KB` (`0.0121 B/param`) state, and `2.6 syncs/step`; `ring16_acquisition` at **`64.13 ms/step` / `1.959 J/step` / `2,482.1 J` sustained (`-39.3%` vs Pub `v19`) / `3,134.5 J` total (`-29.7%`)**; and `grid100` at **`65.56 ms/step` / `2.223 J/step` / `1,667.5 J` first-pass (`-35.7%`) / `5,558.3 J` sustained (`-8.2%`) / `15,563.2 J` total (`-35.7%`, `-8.65 kJ` saved; `prec=0.9880`)**. Prior presets `get_recipe("unified_v19")` (`0.17.0` default, `98ecdf47c2b3`), `get_recipe("unified_v18")` (`ff1aacf48df6`), `get_recipe("unified_v17")` (`0.16.x`, `63ffef5de68b`), `get_recipe("unified_v16")` (`0.15.0`), and `get_recipe("unified_v15")` remain explicitly available, with archived selections preserved byte-for-byte in `configs/forge/selections/history/` and `reports/forge/technique-evidence/manifest.json`. Forge screening calibration remains BLOCKED under `criteria-v1.json`, so `unified-v20` carries `default_adoption: false` and all remaining honest non-passes (`5` FAIL: `vector_anisotropic`, `fl_law4_cond_swap_deep_critic_v2`, `global_minima_algebraic_net`, `fl_law1_aniso_unequal_modes`, `model_misgan_four_mode` + `1` expected L4 hardware `BLOCKED` `grid25_convergence_efficiency`) stay explicitly visible.

<a name="how-it-addresses-laws"></a>

## How Unified addresses the current laws

> *"We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Working theory of adversarial learning](../../../docs/theory-laws.md).

| Law | Status | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) | ✅ Addressed | Streaming Laguerre-Pythagorean prototype atlas + orthogonal pullback covariance isometry |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | ✅ Addressed | Interleaved 1-probe RoF (fwAD) Elastic Born-Infeld secant penalty + zero-mean logit gauge + explicit floor |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | ✅ Addressed | Conformal local horizons + k=4 orphan macro-transport + intrinsic-subspace high-D rescue (3.2) + zero-eigh cross-batch conditional fiber bank (3.3); passes 5/5 Law 3 probes on `aligned-laws-v5` (RTX A6000 & L4) plus `cgan_overlapping_classes` and `ring16_bigan_continuous` on rev-23 L4 |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies) | ✅ Addressed | Dynamic-1e-38 MP + Quintic Tikhonov NS / Frob-MP (4.2) + pushforward secant trust (4.1) + 1:1 beta1=0 alternation (4.3) |
| [Law 5: Finite-Action Physical Work Efficiency](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) | ✅ Addressed | Algebraic K=1/sparse-aux `direction_blend` + spatial GramPE3 & fused NS5 + Weyl S6 deadband + H6 event-triggered secant probe + clock-free amortized `fwAD` + NumPy FP32/FP64 host fast paths (`unified-v20`: **`5.178 J/step` (`2.844` dyn) / `90.93 ms` med (`86.68` mean) / `874 MiB` res / `284 KB` state / `2.6` syncs** on L4 `r256`, **`-16.2%` rev-26 suite energy (`561.30` vs `669.94 kJ`)**, **`-39.3%` `ring16` J_sp**, **`-35.7%` `grid100` totJ**, `14/14` Occam L4, `0` wall-time timeouts) |

### Law 1 — Representational & Chart Economy (Addressed)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

- **Mechanism:** Streaming Laguerre-Pythagorean prototype atlas + orthogonal pullback covariance isometry
- **How it works:** Implements a streaming Laguerre-Pythagorean prototype atlas, scalar-trace LTV coalescence, quota/Moreau-Yosida Laguerre assignment, and orthogonal pullback covariance isometry (`particlegan/_unified_v11/prior.py`, `particlegan/_t1_coupling/charts.py`). Precursor and Round-4 Occam single-factor knockouts (RTX A6000, seed 0) established that `t1-prior-v2` moved Tier-2 held generalization from 0/7 (`empf-v8`) to 6/7 (`readout-379720b9`, `readout-c982ddf2`), `t1-coupling-v5` first passed 4/4 discrete images including `img_bars4` (`hq=0.9688, tv=0.1562`, `readout-b87c22fb`, `readout-cedd207f`), and knocking out Laguerre mass balancing (Arm 5 `readout-b27b2689`: 14/16 -> 7/15, `grid100 prec=0.2827`) or Pythagorean LTV coalescence (Arm 4 `readout-04bb3c21`: 14/16 -> 9/15) caused severe regressions while `d_z=2` isometry (Arm 3 `readout-44dbbe8a`) preserved `grid100` covariance. Opt-in `unified_v13` (`particlegan/_t1_coupling/atomic.py`, 451 LOC, `rhbi_self_coupling="feydy_atomic"`) adds a scale-invariant discrete-atomic support gate, persistent Hamilton-quota bijection ledger, atomic thermal residual, and joint BiGAN inverse codebook contraction, converting 8D 256-mode `ByteGAN` from 0/2 (`unified-v12`: 139/256 unique bytes, 0/256 exact BiGAN reconstructions) to 2/2 PASS (256/256 valid unique bytes, 0 collisions, 256/256 exact reconstructions, 3.39x lower energy 15,432 vs. 52,355 J) with 0.000e+00 bit-exact parity across 41 matched non-ByteGAN tasks (`reports/forge/studies/unified-bytegan-bijection.md`).
- **Known limits:** Discrete prototype granularity degrades continuous manifold interpolation (`interp_saddle_barycentric` `bhq=0.7027 < 0.78`; `interp_img_patch_shift` genuine double-exposure ghosting `interp_peak=0.4915 < 0.78, finite_fraction=1.0` in `readout-b51ab67c`). `_unified_v11/prior.py` cuts host syncs 5x-6x vs. `_unified_v4` (40 -> 8 pullback-only, 60 -> 10 full-step) rather than literal zero-sync; ambient O(BKD) pairwise distances disable pullback above dim > 1024. P7 audited `w_fake_ema` teleport mass drift (0.9714 in `v11`), Gersho-merge LTV omission (73.3% variance deficit), `0.65 * v` split loss (19% variance destroyed), Moreau-Yosida `tv_floor` deadband (TV=0.0395), `laguerre_hard_commitment` +13.05% suboptimality vs. Hungarian OT and `B_f < K` eviction (`charts.py:561`), scalar-trace anisotropic Frobenius error (62.5%-67.8% at kappa=3..5), O(sigma_z) forward-probe curvature bias, and surviving redundant `d_z=4` Radon-Hurwitz code (3 extra G forwards/step). `feydy_atomic` in opt-in `unified_v13` was engineered post-ByteGAN and targets exact discrete atomic supports (noisy/hybrid untested).

### Law 2 — Potential Force & Dissipation Geometry (Addressed)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

- **Mechanism:** Interleaved 1-probe RoF (fwAD) Elastic Born-Infeld secant penalty + zero-mean logit gauge + explicit floor
- **How it works:** Implements interleaved 1-probe reverse-over-forward (RoF, `fwAD.dual_level()` + `.backward()`) mixed second-order differentiation (`particlegan/_unified_v11/penalty.py:343-357,404-490,631-695`) across vectors (exact I_d for d <= 4, chained 2-Householder Q=H_2 H_1 for 5 <= d <= 8, Murmur3 Rademacher + k=32 Gaussian pooling for d > 8) and Conv2d images (`_eval_image_fwad_sq`, switching `BatchNorm2d` to `.eval()` with `_bn_dual_bf16_hook`, zero image micro-secants, live-endpoint reuse for zero-mean gauge), paired with convex-on-cap `softplus_12(||grad_x D|| - 1)^2` and explicit floor `lambda_floor=0.005` (mu_D=0.01 low-D). Verified in `t2-secant-v2`/`v5` (`readout-14cc2a44`, `readout-a2d41a67`), Round-4 Arm 7 (`readout-4b04c4bf`, `readout-b96faf85`: 1.48x faster r256 89.66 vs. 133.01 ms, -477.7 MiB VRAM vs. RoR), and P6 isolated 256^2 BF16 `DCGANCritic` (3.64x speedup 45.15 -> 12.40 ms, -33.1% VRAM, -66.4% NVML energy 11,301 -> 3,799 mJ/iter, 0 LeakyReLU flips, grad_cos=0.987-0.996).
- **Known limits:** Convex-on-cap EBI incurs severe positive Jensen false triggering (1,015x penalty / 275.8x gradient at true slope 0.8 < 1.0); 2-way separable Rademacher probes inflate variance 3.78x-4x on rank-1 stripe gradients; chained 2-Householder incurs rel_l2=0.341-0.415 spatial mixing error; `BN.eval()` shifts the operator vs. training-mode BN; hardcoded image floor `0.0005 / dim` dilutes to 2.54e-9 at 256x256x3; `d_penalty` remains the #1 non-backbone r256 cost (5.37 ms, 13.3% of step); multi-logit mean-vs-sum inconsistency and `pool_k=1` `IndexError` (`_t2_critic/penalty.py:240`) were audited in P6. Exact RoR beats `fwAD` on all GPU MLPs, 32^2-64^2 Conv2d, ResNet+GroupNorm, K >= 4 probes, `SDPBackend.MATH` attention, and `EmulatedLinear` FP8/FP4; legacy `t2_secant`/`unified_v4` BF16 micro-secants (`delta=0.02`) collapsed (95.2% pixels lost).

### Law 3 — Observation, Metric & Fiber Identifiability (Addressed)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

- **Mechanism:** Conformal local horizons + k=4 orphan macro-transport + intrinsic-subspace high-D rescue (3.2) + zero-eigh cross-batch conditional fiber bank (3.3); passes 5/5 Law 3 probes on `aligned-laws-v5` (RTX A6000 & L4) plus `cgan_overlapping_classes` and `ring16_bigan_continuous` on rev-23 L4
- **How it works:** Law 3.2 combines conformal local Sinkhorn horizons (`_t1_coupling/primitive.py:1017`, causally required in `v11`/`v12` on generator-free `t3_iso_scale_mass_8x`), 1D Weibull AKT scaling `max(0, 1/d - 0.5)` (Round-4 Arm 6 `readout-edffe8ce`, required for `gaussian1d_smoke`), and scale-invariant k=4 density-ratio orphan macro-transport + core-ball Burg covariance (`rgdt-v3` `readout-c30d4a58` and `unified-v11` `readout-d1e36bf5`: both 2/2 `t3_iso`), extended in `unified-v16`/`v17` to pass `fl_law3_highd_orphan_d32_v2` and `fl_law5b_intrinsic_subspace_d64`. Law 3.3 implements a swap-invariant cross-batch conditional fiber operator bank + 384-entry FIFO ring with zero-eigh cyclic-Jacobi whitening (`particlegan/_unified_v11/bank.py`, 745 LOC, <4.2e-15 spectral parity vs. `eigh` for d <= 16) plus a K=2 triangle-inequality radius, passing all 5/5 Law 3 probes on `aligned-laws-v5` (`readout-4073c1be` RTX A6000 and `63ffef5de68b` NVIDIA L4) as well as Tier-4 `cgan_overlapping_classes` and `ring16_bigan_continuous` on rev-23 NVIDIA L4.
- **Known limits:** Despite sweeping 5/5 Law 3 probes on `aligned-laws-v5`, `unified-v17` still honestly fails the missing-data imputation host `model_misgan_four_mode` (rev-23 L4) and `model_misgan_four_mode_v2` (`aligned-laws-v5` RTX A6000 & L4), as well as `model_ae_gan_multimodal` on rev-23 L4. Historical `unified-v11..v15` P2 audit findings (1.73x-2.41x handoff dead zone, unablated 745-LOC fiber bank complexity) remain preserved for lineage comparison.

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Addressed)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

- **Mechanism:** Dynamic-1e-38 MP + Quintic Tikhonov NS / Frob-MP (4.2) + pushforward secant trust (4.1) + 1:1 beta1=0 alternation (4.3)
- **How it works:** Combines underflow-safe 1e-38 dynamic scale normalization, capped `peak_rms` Tikhonov smoothing (`s_eff = min(0.0061, 0.50 * peak_rms)` in `unified-v12`), Modular-Duality/polar-matched operator scaling (`sqrt(max(1, r/c))` on 2D Gen NS, `sqrt(r)` on 2D neural-G Critic Frob-MP, stride-aware Frob-MP with 0 Conv2d NS in `unified-v12`), 5-step Quintic Tikhonov NS on 2D Gen (+ `_generator_free` 2D Critic NS fallback), one-shot `_band_scale` generator pushforward trust (`delta_g_max` + `_ema_func_gain`), zero-pinv analytic `direction_blend`, and prime-67 CountSketch period-2 flip scalar gain control (`particlegan/_unified_v12/optimizer.py`, `particlegan/_unified_v11/optimizer.py`) under 1:1 D-then-G alternation with beta1=0 (`b1_eff = 0.75 * stiff_gate` on stiff generators) plus `lambda_floor`/low-D `t1c` dissipation. Dropping 4D Conv2d NS collapsed `opt_d + opt_g` 16.2x on idle A6000 r256 (39.81 -> 2.45 ms; `unified-v12` `readout-59898e1a` 41.39 ms / 1,243.4 MiB; idle NVML 36.61 ms / 11.20 J/st total, 8.34 J/st dyn vs. `v11` 66.38 ms / 18.86 J/st; 4.72x lower J-to-PASS on `five_word_joint_smoke` 1,399 vs. 6,602 J). Round-4 Arms 1-2 (`readout-690dd40a`, `readout-0219c6e2`, `readout-4e2fd695`) confirmed 2D NS is essential for `grid100_mlp16` (0.9929 -> 0.0244) and `delta_g_max` for 548x Nash.
- **Known limits:** Syntactic `_generator_free = (total_gen_mats == 0)` (`recipes.py:2381-2388`) fails swapped deep-critic pure adversarial games (3L G + 16L D: `hq` drops 0.9055 -> 0.3701); BF16 `s=0` NS leaks 77.8%-86.8% orthogonal rounding noise and `target_frob=sqrt(m)` overshoots sigma_1 to 11.31 on rank-1 128^2 matrices; 5-step NS gain caps at 492.75; non-C^1 one-shot `_band_scale` violates delta_max by 2.65x-6.37x (14.17x-839x on amplification) and `b_p=2` image prefix probes (`_unified_v11/critic.py:701`) miss 90% of heavy-tail spikes (`0.05` `coord_scale` floor at `critic.py:347-348`); `min(s_base, c*peak_rms)` breaks degree-0 above 0.0122 (`v12`) / 0.0203 (`v11`) and `p_dec=1.0` permanently freezes after 10^4x spikes (`err=3.024`); `grid100_res16_tanh` exhibits a 1-ULP cliff; pure adversarial mu_D=0 games orbit (`B ptp=0.716`); and `v12` spans 8,579 direct LOC (1,062 AST branches, 9.54x `minimal-v2`) with surviving `w_sat_pt`/`d_z=4` RH epicycles and 6/7 unablated post-v10 mechanisms.

### Law 5 — Finite-Action Physical Work Efficiency (Addressed)

*Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?*

- **Mechanism:** Algebraic K=1/sparse-aux `direction_blend` + spatial GramPE3 & fused NS5 + Weyl S6 deadband + H6 event-triggered secant probe + clock-free amortized `fwAD` + NumPy FP32/FP64 host fast paths (`unified-v20`: **`5.178 J/step` (`2.844` dyn) / `90.93 ms` med (`86.68` mean) / `874 MiB` res / `284 KB` state / `2.6` syncs** on L4 `r256`, **`-16.2%` rev-26 suite energy (`561.30` vs `669.94 kJ`)**, **`-39.3%` `ring16` J_sp**, **`-35.7%` `grid100` totJ**, `14/14` Occam L4, `0` wall-time timeouts)
- **How it works:** In `unified-v20` (`particlegan/_unified_v20/{optimizer,penalty,critic,loss,charts,atomic,obs_metric,prior}.py`), Pillar A eliminates K=1 parameter/gradient clones and FP64 casts, fuses non-BN generator passes, replaces O(B^3) dense persistence/geodesic broadcasts with O(B^2) tiled/blocked equivalents, and moves small-D Sinkhorn/Cholesky/residual workloads to bit-exact NumPy FP32/FP64 host paths. Spec O adds G-only 4-quadrant HBSM (`<=284 KB` state) with multi-objective `direction_blend` bounce gating and deep-G cascade gating, spatial-only Gram-space Polar Express (`GramPE3`/`PE_2step`) paired with fused 5-step Quintic NS (`_quintic_ns5_fused`), 1-Gram Schatten-4 critic equilibration, exact Weyl S6 deadband skips, and H6 event-triggered generator secant probing; Spec P adds clock-free arc-length amortized `fwAD` (`j_tanh` guard, live-endpoint BN gauge reuse, persistent 6-slot `_ema6_t`) with high-D-only signal-exempt normal-bundle floor and exact isotropic low-D R1 floor. On uncontended Colab NVIDIA L4 (`l4-unified-v20-energy-benchmark.json`, `de32c8c19f67`, `gpu_util_before=[0,0]`, `contended=false`), `unified-v20` runs `dcgan_r256` at **`5.178 J/step` (`2.844` dyn)** (-7.0% / -8.7% vs published `v19`'s `5.565 / 3.114 J/step`; -35.6% / -36.5% vs HEAD `v19`'s `8.037 / 4.479 J/step`), `90.93 ms/step` med (`86.68` mean, `184.59 img/s`, `80.27 ms` sync-audit), `874.0 MiB` res (-280 MiB vs `v19`), `2.6 syncs/step` (-63%); `ring16_acquisition` at **`64.13 ms/step` / `1.959 J/step` / `2,482.1 J` sustained (-39.3%) / `3,134.5 J` total (-29.7%)**; and `grid100` at **`65.56 ms/step` / `2.223 J/step` / `1,667.5 J` first-pass (-35.7%) / `5,558.3 J` sustained (-8.2%) / `15,563.2 J` total (-35.7%, `-8.65 kJ` saved, `prec=0.9880`)** — cutting full 71-task rev-26 suite energy **`-16.2%` (`561.30` vs `669.94 kJ`)** and `aligned-laws-v5` 17-probe energy **`-18.2%` (`78.45` vs `95.94 kJ`)** while holding `14/14` (`100%`) L4 Occam.
- **Known limits:** Standalone `dcgan_performance_r256` inside `aligned-laws-v5` remains VRAM-budget-blocked (`24,576 MiB > 23,034 MiB`) on 24 GB NVIDIA L4 cards (covered separately by the uncontended NVML `dcgan_r256` benchmark in `l4-unified-v20-energy-benchmark.json`); `grid25_convergence_efficiency` remains hardware-blocked on L4 (standalone solo RTX A6000 NVML check on `de32c8c1` reached `1,004.5 J` gross / `246.3 J` dynamic / `25/25` modes / `hq=0.9976` / `mass_tv=0.0296`, missing `confirmation_step <= 250` by 1 check at step 292).

## Update loop diagram

```mermaid
flowchart TD
    Data["Real batch x & Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Data --> CritD["Critic forward D(x), D(stop_grad(y))"]
    Gen --> CritD
    CritD --> Law2["Law 2: 1-Probe RoF (fwAD) EBI + Floor + Gauge"]
    Law2 --> StepD["Law 4: 1e-38 MP + Equilibrated D Step (beta1=0)"]
    StepD --> Resample["Resample z ~ P, Recompute y = G(z)"]
    Resample --> Law3["Law 3A/3B: Debiased OT + k=4 Orphan + Cond Fiber Bank"]
    Resample --> Law1["Law 1: Laguerre Prototype Atlas + Pullback Isometry"]
    Law3 --> Blend["Law 4.1/4.3: Analytic direction_blend + Pushforward Trust"]
    Law1 --> Blend
    Blend --> StepG["Law 4.2/4.4: 2D Quintic NS / Frob-MP G & P Step"]
    StepG --> Data
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior with $M$ locations in $\mathbb R^{d_z}$, $x$ a real batch of size $B_r$, $z\sim P$ a latent batch, and $y=G(z)$ the generated batch of size $B_f$. $`r_{\mathrm{loc}}(y_j)=d_{k=4}(y_j,X_{\mathrm{fake}})/d_{k=4}(y_j,Y_{\mathrm{real}}\setminus\{y_j\})`$ is the scale-invariant local orphan density ratio, $`(W_t,S_c,S_y,S_{cc},S_{cy},S_{yy})`$ plus a paired-context FIFO ring ($M=384$) form the zero-eigh conditional fiber operator bank, $Z=[X,Y]\in\mathbb R^{m\times(n+m)}$ is the fused Tikhonov-augmented polar matrix, and $`\Delta D_{\mathrm{sec}}`$ is the first-order finite-difference / fwAD critic secant slope.

**Scale-Invariant Local k=4 Density-Ratio Orphan Gate**

$$
r_{\mathrm{loc}}(y_j)=\frac{d_{k=4}(y_j,X_{\mathrm{fake}})}{d_{k=4}(y_j,Y_{\mathrm{real}}\setminus\lbrace y_j\rbrace)},\qquad g_{\mathrm{orphan}}(y_j)=\mathrm{smoothstep}\left(\frac{r_{\mathrm{loc}}(y_j)-3.52}{1.30}\right)
$$

Detects genuinely uncaptured orphan modes invariant to per-component spatial scale, avoiding over-pulling small-scale components on heteroscedastic mixtures while rescuing equidistant shifted modes.

**Zero-eigh Conditional Fiber Operator Cooling Law**

$$
r_{\mathrm{cond}}=r_{\mathrm{imq}}+\min\left(0.5,\enspace0.11\thinspace\max(0,\enspace r_{\mathrm{op,worst}}-0.10)\right),\qquad s_{\mathrm{step}}=1-0.85\thinspace\mathrm{smoothstep}\left(\frac{0.050-\max(0,\bar r_{\mathrm{cond}})}{0.024}\right)
$$

Couples hollow multi-scale IMQ-CMMD with worst-stratum cyclic-Jacobi whitened operator discrepancy to stabilize conditional reverse-diffusion chains without torch.linalg.eigh.

## Simplified pseudocode

```text
Choose an adversarial loss and constant learning rates (lr=0.014, d_lr_mult=1.5, prior_lr_mult=2.9).
For each task-owned training update:
  Sample real x and latent z from the task prior P; compute y = G(z).
  Evaluate first-order Born-Infeld secant critic penalty (no torch.autograd.grad) on real/fake/chord perturbations plus zero-mean logit gauge and update instance-bound thermal scale.
  Backpropagate critic adversarial loss + secant penalty and step D via UnifiedV11EquilibratedOptimizer (dynamic-1e-38 MP scaling + fused Z=[X,Y] Quintic Tikhonov polar, zero SVD).
  With D fixed, recompute differentiable y = G(z) and evaluate generator loss: Sinkhorn-debiased relativistic + Born-Infeld transport + scale-invariant k=4 density-ratio orphan macro-transport + core-ball Burg covariance + zero-eigh cyclic-Jacobi conditional fiber operator matching (when conditioned) + UnifiedV11PriorRegularizer.
  When multiple protected objectives exist (e.g. residual_student or AE/VAE), evaluate protected normals via standard .backward(retain_graph=True) and project via closed-form 1x1/2x2 zero-pinv non-ascent direction_blend.
  Step G, trainable prior P (with Laguerre-Pythagorean pullback isometry), and encoder E when present using constant learning rates and realized generator pushforward secant trust.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Selectable non-saturating logistic (selected configuration) augmented with Sinkhorn-debiased relativistic transport, scale-invariant k=4 density-ratio orphan macro-transport, core-ball Burg covariance matching, and zero-eigh cross-batch conditional fiber operator matching (IMQ-CMMD + whitened stratum mean/covariance + paired-context ring local covariance) on conditioned hosts. |
| Optimizer | UnifiedV20Optimizer (promoted `optimizer_family="unified_v20_equil"`, fail-closed schema-4 checkpoints, smoothing 0.0061, BF16 channels-last conv training, algebraic K=1 / sparse-aux `direction_blend`): asymmetric G-only 4-quadrant HBSM capped at 131,072 elements (<=284 KB state on dcgan_r256) with multi-objective `direction_blend` e_ce bounce gating, deep (>=8L) non-spatial G H1 cascade gate, cooling fade, and Wiener SNR settling; spatial-only exact FP32 Gram-space Polar Express (GramPE3 / PE_2step) paired with fused 5-step Quintic NS (`_quintic_ns5_fused`, exact frob*1.02) and unconditional deep-critic depth scaling on non-spatial 2D/1x1 layers; 1-Gram Schatten-4 critic equilibration; Weyl deadband S6 certification; and H6 event-triggered generator secant trust probing (zero torch.linalg.svd/eigh/pinv). |
| Learning rates and annealing | Strictly constant (`lr_floor=1.0`, `network_lr_floor=1.0`): global LR $0.014$, critic multiplier $1.5$, and prior multiplier $2.9$ (`prior_reg=0.02`). |
| Parameter-gradient clipping | None. Step equilibration operates through dynamic-$`10^{-38}`$ scale normalization, spatial GramPE3 / fused Quintic Tikhonov polar projection, and H6 event-triggered pushforward secant trust without hard parameter clipping. |
| Critic penalties and anchors | First-order Born-Infeld secant / fwAD critic regularizer (`critic_formulation="unified_v20"`, `ebi_beta=12.0`, `reg_coeff=1.0`, `reg_kappa=1.0`, zero `torch.autograd.grad`) combining Zero-Jensen Causal Hill-Cap, exact isotropic low-D R1 floor + high-D (`dim > 16`) `g_thin` signal-exempt normal-bundle floor, Partition-of-Unity vector kink/outlier clamping at `1.0*kappa`, clock-free arc-length amortized `fwAD` (`j_tanh` guard + live-endpoint BN gauge reuse), and non-BN per-sample-norm parity across GN/LN/IN critics. |
| Damping and update guards | Instance-bound checkpointed step record carrying shock-filtered transport EMA, conditional fiber bank sufficient statistics and 384-pair FIFO ring, worst-stratum operator-gated conditional cooling, thermal-safe precision gating, and per-group depth accounting; zero global state and zero step counters. |
| Training and sampling noise | No scheduled additive critic-input or generator-output training noise (`input_noise_std=0.0`, `output_noise_std=0.0`). Task-declared MoG intrinsic sigma is preserved. |
| Parameter averaging and serving | Generator EMA decay=$`0`$ and serve_average=$`0`$; all evaluations score live unaveraged weights. |

## Configuration differences

- Unified combines the four independently isolated GAN laws (T1 prior topology & coupling, T2 first-order secant critic, T3 RGDT macro-transport & causal isolation, T4 Nash equilibration & deep-architecture transport) plus Round-3's conditional fiber operator matching into one zero-SVD / zero-eigh / zero-pinv / zero-autograd.grad global recipe.
- All bank tensors, FIFO rings, low-discrepancy phases, and thermal scalars live exclusively on instance-bound state dicts and travel bit-for-bit across fresh-process checkpoint save/load with tamper rejection.
- Honest governance disclosure (AGENTS.md): tuning budget spans 11 hand-declared unified-v1..v11 candidate cards across Round 2-4 studies (no registered grid search). Forge calibration acceptance remains BLOCKED under configs/forge/calibration/criteria-v1.json (see reports/forge/studies/r3-calibration-holdout.md and reports/forge/calibration/r3-calibration-holdout.json). Remaining honest numerical failures on unified-v11 (staggered100 / staggered100_14k, grid100_res16_tanh, five_word_joint_hold, model_ddgan_bimodal_chain, model_ae_ddgan_gaussian_chain, interp_img_patch_shift, interp_saddle_barycentric) and 12 unimplemented Tier-4 stretch hosts remain explicitly visible. For a compact <900-LOC zero-Newton-Schulz fast core (55.50 ms/step on DCGAN r256), see the separate Minimal family (preset="minimal").
- One global trainer configuration supplies every displayed result across Tier 1-4; task-owned architectures, priors, initializations, budgets, and gates remain fixed.
- Promoted screening cohort & public default: `configs/forge/selections/family-current-v1.json` pins `unified-v20` on `discriminator_stability` rev 26 (`NVIDIA L4` across all 13 families, `default_adoption: false`; `de32c8c19f67`: **`Screening Tier 1`**, **64/70** fixed full-suite = **91.4%** / **65/71** total / **65/70** non-blocked runnable = **92.9%**, **102/107** counted view requirements = `28/28` T1 + `67/72` T2 + `7/7` T3, **41/42** required flipping `interp_img_patch_shift` and `bytegan_bigan_dictionary` UP, **15/15** Tier-1 PASS, **14/14** L4 Occam, **21/26** runnable / **13/17** L4 `aligned-laws-v5` dynamical probes PASS at `78.45 kJ` [-18.2% vs `v19`], **`561.30 kJ`** total rev-26 suite energy [-16.2% vs `v19`'s `669.94 kJ`, -108.64 kJ saved], and all-time uncontended L4 energy records **`5.178 J/step` (`2.844` dyn) / `90.93 ms/step` med (`86.68` mean) / `874 MiB` res / `284 KB` state / `2.6` syncs** on `dcgan_r256`, **`2,482.1 J` sustained (-39.3%)** on `ring16`, and **`15,563.2 J` total (-35.7%)** on `grid100` in `l4-unified-v20-energy-benchmark.json`). `particlegan/recipes.py` promotes `DEFAULT_RECIPE = "unified_v20"` as the owner-selected research default while calibration remains `BLOCKED` (`default_adoption: false`); prior `0.17.0` default `get_recipe("unified_v19")` (`98ecdf47c2b3`), `unified-v18` (`ff1aacf48df6`), rev-23 (`unified-v17` at `63ffef5de68b`), and rev-22 (`unified-v15` at `87a3d9c7f8f6`) selections are preserved byte-for-byte in `configs/forge/selections/history/` and `manifest.json`.
- Committed `unified-v12` Forge receipts (4 files, RTX A6000 seed 0): `readout-b51ab67c` (46/48 `discriminator_stability`, 29/29 required), `readout-c1ee5c3b` (7/7 standalone `t4-arch`), `readout-624964f4` (16/16 Occam), and `readout-59898e1a` (6/6 uncontended `dcgan_performance`, 41.39 ms / 1,243.4 MiB `r256`). NVIDIA L4 cross-GPU waves exposed 5 numerical failures (`grid100_res16_tanh`, `rotated100_affine_square_named_v1`, `vector_unequal_width_published`, `interp_img_patch_shift`, `interp_saddle_barycentric`), 2 timeouts (`model_ae_ddgan_gaussian_chain`, 180.3s), and 2 runner errors.
- Direct Four-Law lineage cumulative selection budget audited in P8: 68 declared candidate cards, 190 concluded readouts, 2,143 task evaluations, and 78.27 GPU-hours to `unified-v12` (card #69 opt-in `unified-v13`), vs. 8.40 GPU-h for `empf`, 10.12 GPU-h for `rhbi`, and 2 cards for `minimal`. `r3-tier3-long-horizon-holdout-v1` overlaps active screening on 13/18 tasks (14/18 including shift recovery).

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/unified_v11.py](../../../particlegan/unified_v11.py)
- [particlegan/_unified_v11/__init__.py](../../../particlegan/_unified_v11/__init__.py)
- [particlegan/_unified_v11/bank.py](../../../particlegan/_unified_v11/bank.py)
- [particlegan/_unified_v11/critic.py](../../../particlegan/_unified_v11/critic.py)
- [particlegan/_unified_v11/loss.py](../../../particlegan/_unified_v11/loss.py)
- [particlegan/_unified_v11/optimizer.py](../../../particlegan/_unified_v11/optimizer.py)
- [particlegan/_unified_v11/penalty.py](../../../particlegan/_unified_v11/penalty.py)
- [particlegan/_unified_v11/prior.py](../../../particlegan/_unified_v11/prior.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [configs/forge/ideas/unified-v1.json](../../../configs/forge/ideas/unified-v1.json)
- [configs/forge/ideas/unified-v2.json](../../../configs/forge/ideas/unified-v2.json)
- [configs/forge/ideas/unified-v3.json](../../../configs/forge/ideas/unified-v3.json)
- [configs/forge/ideas/unified-v4.json](../../../configs/forge/ideas/unified-v4.json)
- [configs/forge/ideas/unified-v5.json](../../../configs/forge/ideas/unified-v5.json)
- [configs/forge/ideas/unified-v6.json](../../../configs/forge/ideas/unified-v6.json)
- [configs/forge/ideas/unified-v7.json](../../../configs/forge/ideas/unified-v7.json)
- [configs/forge/ideas/unified-v8.json](../../../configs/forge/ideas/unified-v8.json)
- [configs/forge/ideas/unified-v9.json](../../../configs/forge/ideas/unified-v9.json)
- [configs/forge/ideas/unified-v10.json](../../../configs/forge/ideas/unified-v10.json)
- [configs/forge/ideas/unified-v11.json](../../../configs/forge/ideas/unified-v11.json)
- [configs/forge/studies/unified-v11-study.json](../../../configs/forge/studies/unified-v11-study.json)
- [reports/forge/unified/README.md](../unified/README.md)
- [reports/forge/studies/r4-solution-complete.md](../studies/r4-solution-complete.md)
- [reports/forge/studies/r3-unified-v4.md](../studies/r3-unified-v4.md)
- [reports/forge/studies/r3-calibration-holdout.md](../studies/r3-calibration-holdout.md)
- [reports/forge/studies/r4-occam-ablation-razor.md](../studies/r4-occam-ablation-razor.md)
- [particlegan/_unified_v12/optimizer.py](../../../particlegan/_unified_v12/optimizer.py)
- [particlegan/_t1_coupling/atomic.py](../../../particlegan/_t1_coupling/atomic.py)
- [particlegan/_t1_coupling/charts.py](../../../particlegan/_t1_coupling/charts.py)
- [particlegan/_t1_coupling/primitive.py](../../../particlegan/_t1_coupling/primitive.py)
- [configs/forge/ideas/unified-v12.json](../../../configs/forge/ideas/unified-v12.json)
- [configs/forge/ideas/unified-v13.json](../../../configs/forge/ideas/unified-v13.json)
- [configs/forge/ideas/unified-v14.json](../../../configs/forge/ideas/unified-v14.json)
- [configs/forge/ideas/unified-v15.json](../../../configs/forge/ideas/unified-v15.json)
- [configs/forge/ideas/unified-v16.json](../../../configs/forge/ideas/unified-v16.json)
- [configs/forge/ideas/unified-v17.json](../../../configs/forge/ideas/unified-v17.json)
- [configs/forge/ideas/unified-v18.json](../../../configs/forge/ideas/unified-v18.json)
- [configs/forge/ideas/unified-v19.json](../../../configs/forge/ideas/unified-v19.json)
- [configs/forge/ideas/unified-v20.json](../../../configs/forge/ideas/unified-v20.json)
- [particlegan/_unified_v17/penalty.py](../../../particlegan/_unified_v17/penalty.py)
- [particlegan/_unified_v17/optimizer.py](../../../particlegan/_unified_v17/optimizer.py)
- [particlegan/_unified_v18/critic.py](../../../particlegan/_unified_v18/critic.py)
- [particlegan/_unified_v18/optimizer.py](../../../particlegan/_unified_v18/optimizer.py)
- [particlegan/_unified_v19/critic.py](../../../particlegan/_unified_v19/critic.py)
- [particlegan/_unified_v19/optimizer.py](../../../particlegan/_unified_v19/optimizer.py)
- [particlegan/_unified_v19/penalty.py](../../../particlegan/_unified_v19/penalty.py)
- [particlegan/_unified_v19/obs_metric.py](../../../particlegan/_unified_v19/obs_metric.py)
- [particlegan/_unified_v20/atomic.py](../../../particlegan/_unified_v20/atomic.py)
- [particlegan/_unified_v20/bank.py](../../../particlegan/_unified_v20/bank.py)
- [particlegan/_unified_v20/charts.py](../../../particlegan/_unified_v20/charts.py)
- [particlegan/_unified_v20/critic.py](../../../particlegan/_unified_v20/critic.py)
- [particlegan/_unified_v20/loss.py](../../../particlegan/_unified_v20/loss.py)
- [particlegan/_unified_v20/obs_metric.py](../../../particlegan/_unified_v20/obs_metric.py)
- [particlegan/_unified_v20/optimizer.py](../../../particlegan/_unified_v20/optimizer.py)
- [particlegan/_unified_v20/penalty.py](../../../particlegan/_unified_v20/penalty.py)
- [particlegan/_unified_v20/prior.py](../../../particlegan/_unified_v20/prior.py)
- [configs/forge/studies/unified-v15-disc-stab-rtx-study.json](../../../configs/forge/studies/unified-v15-disc-stab-rtx-study.json)
- [configs/forge/studies/unified-v17-aligned-laws-v5-rtx-final-study.json](../../../configs/forge/studies/unified-v17-aligned-laws-v5-rtx-final-study.json)
- [configs/forge/studies/unified-v17-aligned-laws-v4-rtx-study.json](../../../configs/forge/studies/unified-v17-aligned-laws-v4-rtx-study.json)
- [configs/forge/studies/unified-v17-rev23-l4.json](../../../configs/forge/studies/unified-v17-rev23-l4.json)
- [configs/forge/studies/unified-v18-rev26-l4.json](../../../configs/forge/studies/unified-v18-rev26-l4.json)
- [configs/forge/studies/unified-v19-rev26-l4.json](../../../configs/forge/studies/unified-v19-rev26-l4.json)
- [configs/forge/studies/unified-v19-aligned-laws-v5-l4.json](../../../configs/forge/studies/unified-v19-aligned-laws-v5-l4.json)
- [configs/forge/studies/unified-v20-rev26-l4.json](../../../configs/forge/studies/unified-v20-rev26-l4.json)
- [configs/forge/studies/unified-v20-aligned-laws-v5-l4.json](../../../configs/forge/studies/unified-v20-aligned-laws-v5-l4.json)
- [reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json](../studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json)
- [reports/forge/studies/rtx-a6000-unified-v16-energy-benchmark.json](../studies/rtx-a6000-unified-v16-energy-benchmark.json)
- [reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json](../studies/rtx-a6000-unified-v17-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v15-v16-v17-energy-benchmark.json](../studies/l4-unified-v15-v16-v17-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v18-energy-benchmark.json](../studies/l4-unified-v18-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v19-energy-benchmark.json](../studies/l4-unified-v19-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v20-energy-benchmark.json](../studies/l4-unified-v20-energy-benchmark.json)
- [reports/forge/records/readout-c79f36d7746376f5c6859dca.json](../records/readout-c79f36d7746376f5c6859dca.json)
- [reports/forge/records/readout-48782dd838eebf6031607db8.json](../records/readout-48782dd838eebf6031607db8.json)
- [reports/forge/records/readout-4073c1be2458b0743355360e.json](../records/readout-4073c1be2458b0743355360e.json)
- [reports/forge/records/readout-764d61e41d9a536ae8f20b45.json](../records/readout-764d61e41d9a536ae8f20b45.json)
- [reports/forge/studies/unified-bytegan-bijection.md](../studies/unified-bytegan-bijection.md)
- [reports/forge/studies/law4-optimizer-laws.md](../studies/law4-optimizer-laws.md)
- [reports/forge/records/readout-b51ab67c4d97526186e23651.json](../records/readout-b51ab67c4d97526186e23651.json)
- [reports/forge/records/readout-c1ee5c3bb7ac4f432532da63.json](../records/readout-c1ee5c3bb7ac4f432532da63.json)
- [reports/forge/records/readout-624964f4e46793593bc147e4.json](../records/readout-624964f4e46793593bc147e4.json)
- [reports/forge/records/readout-59898e1a77c4b179c9aebbc1.json](../records/readout-59898e1a77c4b179c9aebbc1.json)
- [reports/four-laws-audit/evidence-ledger-and-revisions.md](../../four-laws-audit/evidence-ledger-and-revisions.md)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

No current selected-recipe update timings are measured. Missing timing cells remain **unknown**.

<a name="cohort-cuda-9d2bdbde1716"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [unified-v20](../../../configs/forge/ideas/unified-v20.json).

Recorded qualification: **tier 1**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 27, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `5fa3dddf6103e8b1ec0d848f71372a6e88bce32655f928ca01c6da9161b31cde`. Candidate revision: `851e353204cfd927329fb13f7d255649eec1be07fa219898e514e84da894b23e`. Runtime cohort: `443782188d43de40d3d955616a09a8e96f7f965b1b40468a517b4875ce025deb`.

[Frozen numerical evidence](../technique-evidence/28cae0a3b788a2e38d81786b2c1cb80f110f3b9b8b299366b93cd09b00d88f95.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: current_measurement. Promote unified-v20 as the selected unified configuration following ordinary clean-commit discriminator_stability CUDA measurement on NVIDIA L4 (11/11 Tier 1 PASS; 65/71 executed tasks PASS; honest numerical failures: fl_law1_aniso_unequal_modes, fl_law4_cond_swap_deep_critic_v2, global_minima_algebraic_net, model_misgan_four_mode, vector_anisotropic). Actual executed-policy qualification retains its exact source-bound proof; screening calibration remains BLOCKED under criteria-v1.json and this pin carries no calibrated default_adoption claim.

</details>

Complete current Tier 1 measurement in: discriminator_stability. PASS and FAIL are both measured outcomes; other cohorts retain their own required cells.

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous) | [5/5](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) | [10/11](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) | [2/2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-4) | [17/18](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous) | — |
| [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability) | [11/14 (3 not run)](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | [27/28](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | [3/3](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | [41/45 (3 not run)](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability) | [23/32 (4 not run)](unified.md#cohort-cuda-9d2bdbde1716-held) |
| [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison) | [4/4](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1) | [10/11](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) | [1/1](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-3) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-4) | [15/16](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison) | — |
| [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer) | [4/4](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1) | [10/11](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) | [1/1](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-3) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-4) | [15/16](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer) | — |
| [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage) | [4/4](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) | [10/11](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-3) | [0/0](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-4) | [14/15](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-9d2bdbde1716-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_gan_multimodal](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_ae_gan_multimodal) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_reconstruction](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_ae_reconstruction) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_categorical) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_hard](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_hard) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | matches recorded run |

<a name="cohort-cuda-9d2bdbde1716-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [ddgan_bimodal_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [cap_cond_finite_sample_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [cap_highd_cond_fiber_bank](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [global_minima_algebraic_net](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_convergence_efficiency) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | matches recorded run |

<a name="cohort-cuda-9d2bdbde1716-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_hold_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3) | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_14k) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3) | PASS | matches recorded run |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | [clockfree_continuous](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3), [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3), [formulation_comparison](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-3), [host_profile_transfer](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-3) | PASS | matches recorded run |

<a name="cohort-cuda-9d2bdbde1716-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [cgan_overlapping_classes](unified.md#cohort-cuda-9d2bdbde1716-experiment-cgan_overlapping_classes) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [ring16_bigan_continuous](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_bigan_continuous) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | matches recorded run |
| [slider_adapter_combined_stretch](unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) | [discriminator_stability](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-9d2bdbde1716-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](unified.md#cohort-cuda-9d2bdbde1716-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [slider_adapter_combined_stretch](unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_bigan_continuous_inv) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_narrow_trust_kreiss](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_bn_conv_stability](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_bigan_continuous_inv) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_narrow_trust_kreiss](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_bn_conv_stability](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | diagnostic | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | required | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_14k) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-coupled_player_balance"></a>

## coupled_player_balance

**coupled_player_balance — revision 1**. [View declaration](../../../configs/forge/views/coupled_player_balance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two fixed hostile architectures and an early training horizon. Threshold calibration and cross-task transfer remain open.

<a name="cohort-cuda-9d2bdbde1716-coupled_player_balance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [two_player_balance_windows](unified.md#cohort-cuda-9d2bdbde1716-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-coupled_player_balance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-coupled_player_balance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-coupled_player_balance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-cpu_step_resources"></a>

## cpu_step_resources

**cpu_step_resources — revision 1**. [View declaration](../../../configs/forge/views/cpu_step_resources.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-cpu_step_resources-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cpu_update_overhead](unified.md#cohort-cuda-9d2bdbde1716-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-cpu_step_resources-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-cpu_step_resources-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-cpu_step_resources-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 27**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **14 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 15 / 0 / 13**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (18 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | required | PASS | matches recorded run |
| [model_ae_gan_multimodal](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_ae_gan_multimodal) | required | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_categorical) | required | PASS | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_hard) | required | PASS | matches recorded run |
| [model_ae_reconstruction](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_cond_carrier_lockdown](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (44 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | required | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | required | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16) | required | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | required | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1) | required | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | required | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift) | required | PASS | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) | required | PASS | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_smoke_1800s) | required | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | required | PASS | matches recorded run |
| [ddgan_bimodal_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_bimodal_chain_v2) | required | PASS | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2) | required | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2) | required | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law41_trust_rare1pct_tanh) | required | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_swap_deep_critic_16l) | required | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary) | required | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery) | required | PASS | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5b_intrinsic_subspace_d64) | required | PASS | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [global_minima_algebraic_net](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [precision_gaussian_fp32](unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_fp32) | diagnostic | PASS | matches recorded run |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | BLOCKED | matches recorded run |
| [cap_highd_cond_fiber_bank](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [five_word_joint_hold_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_hold_v2) | required | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_14k) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (13 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cgan_overlapping_classes](unified.md#cohort-cuda-9d2bdbde1716-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [ring16_bigan_continuous](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [slider_adapter_combined_stretch](unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-encoder_posterior_odds"></a>

## encoder_posterior_odds

**encoder_posterior_odds — revision 1**. [View declaration](../../../configs/forge/views/encoder_posterior_odds.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-encoder_posterior_odds-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_encoder_posterior_odds](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-encoder_posterior_odds-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-encoder_posterior_odds-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-encoder_posterior_odds-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | required | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) | diagnostic | PASS | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) | diagnostic | FAIL | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [dcgan_performance_r256](unified.md#cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | diagnostic | PASS | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) | diagnostic | PASS | matches recorded run |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-functional_trust_diagnostic"></a>

## functional_trust_diagnostic

**functional_trust_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/functional_trust_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-functional_trust_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [functional_trust_trajectory](unified.md#cohort-cuda-9d2bdbde1716-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-functional_trust_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-functional_trust_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-functional_trust_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-global_minima_stretch"></a>

## global_minima_stretch

**global_minima_stretch — revision 1**. [View declaration](../../../configs/forge/views/global_minima_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two global-minima stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [global_minima_algebraic_net](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) | diagnostic | FAIL | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic"></a>

## grid25_energy_diagnostic

**grid25_energy_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/grid25_energy_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [grid25_energy_to_quality](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | required | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic"></a>

## matched_codebook_noise_diagnostic

**matched_codebook_noise_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/matched_codebook_noise_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two matched observation-noise endpoints supply diagnostic evidence for this geometry, recipe and budget.

<a name="cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [matched_hex_codebook_noise](unified.md#cohort-cuda-9d2bdbde1716-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity"></a>

## mixed_derivative_fidelity

**mixed_derivative_fidelity — revision 1**. [View declaration](../../../configs/forge/views/mixed_derivative_fidelity.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [mixed_derivative_r1r2](unified.md#cohort-cuda-9d2bdbde1716-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-operator_realization_diagnostic"></a>

## operator_realization_diagnostic

**operator_realization_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/operator_realization_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-operator_realization_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [operator_parity_residual_rmsnorm_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-operator_realization_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-operator_realization_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-operator_realization_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_arc_diagnostic"></a>

## paired_arc_diagnostic

**paired_arc_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/paired_arc_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The paired arc study measures one geometry and budget; adoption requires independent references and calibration.

<a name="cohort-cuda-9d2bdbde1716-paired_arc_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_paired_arc](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-paired_arc_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_arc_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_arc_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_scale_critic"></a>

## paired_scale_critic

**paired_scale_critic — revision 1**. [View declaration](../../../configs/forge/views/paired_scale_critic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-paired_scale_critic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_paired_scale_critic](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-paired_scale_critic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_scale_critic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-paired_scale_critic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-pareto_conflict"></a>

## pareto_conflict

**pareto_conflict — revision 1**. [View declaration](../../../configs/forge/views/pareto_conflict.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-pareto_conflict-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_pareto_conflict](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-pareto_conflict-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-pareto_conflict-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-pareto_conflict-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift) | diagnostic | PASS | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-9d2bdbde1716-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) | required | FAIL | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) | diagnostic | PASS | matches recorded run |
| [vector_unequal_width](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) | diagnostic | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_smoke_1800s) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic"></a>

## rotated_critic_diagnostic

**rotated_critic_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/rotated_critic_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The experiment addresses one intervention, layer and training budget. Independent calibration and transfer are open.

<a name="cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [rotated_critic_mode_recovery](unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-slider_coverage_rev27"></a>

## slider_coverage_rev27

**slider_coverage_rev27 — revision 1**. [View declaration](../../../configs/forge/views/slider_coverage_rev27.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 7-task slider-coverage diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (7 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) | diagnostic | PASS | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_hard) | diagnostic | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_categorical) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-9d2bdbde1716-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.950402 | <= 2.6 | PASS |
| final_covariance_eigen_min | 0.884302 | >= 0.3 | PASS |
| final_hq | 0.953125 | >= 0.9 | PASS |
| final_local_covariance_max | 1.46065 | <= 2.05 | PASS |
| final_local_covariance_min | 0.860932 | >= 0.3 | PASS |
| final_local_mean_sigma | 0.213167 | <= 1.5 | PASS |
| final_mode_mass_tv | 0.00878906 | <= 0.1 | PASS |
| final_normalized_mean | 0.132176 | <= 0.25 | PASS |
| final_projection_cdf | 0.0536098 | <= 0.32 | PASS |
| paired_nmse | 0.0484983 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 40.3463 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.24985 | <= 0.25 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.7538 | <= 4.5 | PASS |
| t1_q0_covariance_eigen_min | 0.89418 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.192685 | <= 1.5 | PASS |
| t1_q0_projection_cdf | 0.0789923 | <= 0.75 | PASS |
| t1_q1_covariance_eigen_max | 2.63474 | <= 4.5 | PASS |
| t1_q1_covariance_eigen_min | 0.945164 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.211049 | <= 1.5 | PASS |
| t1_q1_projection_cdf | 0.0697011 | <= 0.75 | PASS |
| t2_q0_covariance_eigen_max | 0.979952 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.913144 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0844998 | <= 0.7 | PASS |
| t2_q0_projection_cdf | 0.0930615 | <= 0.28 | PASS |
| t2_q1_covariance_eigen_max | 0.983695 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.93162 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.116566 | <= 0.7 | PASS |
| t2_q1_projection_cdf | 0.068651 | <= 0.28 | PASS |
| t3_q0_covariance_eigen_max | 1.00328 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.929595 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0807998 | <= 0.5 | PASS |
| t3_q0_projection_cdf | 0.0468572 | <= 0.22 | PASS |
| t3_q1_covariance_eigen_max | 1.00251 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.908025 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.108519 | <= 0.5 | PASS |
| t3_q1_projection_cdf | 0.059472 | <= 0.22 | PASS |
| t4_q0_covariance_eigen_max | 1.03205 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.98833 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.024758 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0218338 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.0141 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.95382 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0403598 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0328718 | <= 0.12 | PASS |

Recorded terminal passing observations: **1**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/236d5ac4c0b44674affc3c62483607d4.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 1.00518 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.931211 | >= 0.65 | PASS |
| final_normalized_mean | 0.12505 | <= 0.45 | PASS |
| final_projection_cdf | 0.0637567 | <= 0.2 | PASS |
| paired_nmse | 0.0445665 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 44.7006 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.215532 | <= 0.25 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.63077 | <= 1.8 | PASS |
| t1_q0_covariance_eigen_min | 0.998137 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.417819 | <= 0.65 | PASS |
| t1_q0_projection_cdf | 0.177814 | <= 0.26 | PASS |
| t1_q1_covariance_eigen_max | 0.904735 | <= 1.8 | PASS |
| t1_q1_covariance_eigen_min | 0.867093 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.194504 | <= 0.65 | PASS |
| t1_q1_projection_cdf | 0.103059 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.965645 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.805348 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0921525 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.0502854 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.903064 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.727684 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.0355564 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.0475148 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.976265 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.922866 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0360944 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0318472 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 0.99432 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.940764 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0385459 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.032034 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03558 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.992044 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0179603 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0176176 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01659 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.951793 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0296907 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0271907 | <= 0.12 | PASS |

Recorded terminal passing observations: **2**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/7fc12d28bb9640b8a46f7c3832b3dad1.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bn_dcgan_rgb32_b256_diagnostic quality (3/3 terminal checks); B=256 latency telemetry 60.52ms (ref <= 38ms, status=telemetry_above_reference)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_coverage | 1 |
| class_entropy_norm | 0.983148 |
| class_mass_tv | 0.115234 |
| completed_updates | 1200 |
| critic_accuracy | 0.5 |
| critic_fake_mean | -0.250055 |
| critic_logit_std | 0.0313577 |
| critic_margin | -0.00131807 |
| critic_pair_acc | 0.492188 |
| critic_real_mean | -0.251373 |
| cuda_latency_enforced | False |
| cuda_latency_gate_status | telemetry_above_reference |
| data_pooled8_med_nn_ratio | 0.591383 |
| feature_fid | 20.4061 |
| finite_fraction | 1 |
| images_per_second | 3772.29 |
| measured_updates | 1192 |
| min_class_mass | 0.0673828 |
| pixel_diversity_ratio | 0.996488 |
| runtime_device_type | cuda |
| sample_count | 1024 |
| spectral_l1 | 0.0135249 |
| step | 1200 |
| update_ms_median | 60.5185 |
| update_ms_p95 | 87.914 |

[Compact metrics and receipt provenance](../technique-receipts/607851464e5f41d0a7d424c22f82688a.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bytegan_bigan_dictionary gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| encoder_cycle_match_bytes | 256 |
| encoder_nearest_dist_mean | 0.0935538 |
| encoder_particle_bijection_bytes | 256 |
| final_min_margin | 0.644858 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1.01562 |
| mass_tv | 0 |
| max_bit_error | 0.131701 |
| mean_abs_bit | 0.993079 |
| min_bit_margin | 0.879007 |
| min_margin | 0.543023 |
| orphan_count | 0 |
| recon_max_bit_error | 0.204651 |
| recon_rms_bit_error | 0.0426171 |
| recon_sign_exact_bytes | 256 |
| recon_valid_exact_bytes | 256 |
| rms_bit_error | 0.0338476 |
| step | 6000 |
| suffix_min_margin | 0.543023 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/47bee2448b5d409c9a8bae72acebc4a7.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bytegan_hypercube8 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| final_min_margin | 0.627822 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1.05859 |
| mass_tv | 0 |
| max_bit_error | 0.170686 |
| mean_abs_bit | 0.99098 |
| min_bit_margin | 0.829314 |
| min_margin | 0.622307 |
| orphan_count | 0 |
| rms_bit_error | 0.0446614 |
| step | 4000 |
| suffix_min_margin | 0.622307 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/6c2eb84404934dce87f37dc94441e8a9.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det"></a>

### cap_cond_fiber_bipolar_det

**cap_cond_fiber_bipolar_det: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json) · [Experiment page](../experiments/cap_cond_fiber_bipolar_det.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization"></a>

### cap_cond_finite_sample_memorization

**cap_cond_finite_sample_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json) · [Experiment page](../experiments/cap_cond_finite_sample_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_cond_secant_and_thermal"></a>

### cap_cond_secant_and_thermal

**cap_cond_secant_and_thermal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_secant_and_thermal.json) · [Experiment page](../experiments/cap_cond_secant_and_thermal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.00224415 |
| critic_normal_grad_med | 0.15134 |
| critic_whitened_slope_med | 0.161379 |
| critic_whitened_slope_p99 | 0.233327 |
| eq_normal_grad_decay | 0.0512887 |
| final_min_margin | 0.0666667 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| min_margin | 0.0666667 |
| normal_harmonic_ptp | 0.0207387 |
| normal_rms_tail | 0.0216764 |
| step | 1000 |
| suffix_min_margin | 0.0666667 |

[Compact metrics and receipt provenance](../technique-receipts/6da9370fe78543fc999d286e287844ca.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_encoder_posterior_odds"></a>

### cap_encoder_posterior_odds

**cap_encoder_posterior_odds: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Experiment page](../experiments/cap_encoder_posterior_odds.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-encoder_posterior_odds-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization"></a>

### cap_finite_sample_critic_memorization

**cap_finite_sample_critic_memorization: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_finite_sample_critic_memorization gates (3/3 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| arm_a_acc_gap | 0.00390625 |
| arm_a_acc_train_gt_fake | 0.679688 |
| arm_a_class_coverage | 1 |
| arm_a_class_mass_tv | 0.158008 |
| arm_a_critic_slope_med | 0.0208878 |
| arm_a_feature_fid | 26.218 |
| arm_a_nn_gen_ratio | 0.983006 |
| arm_a_pixel_diversity_ratio | 0.984534 |
| arm_a_r_v | -0.0554824 |
| arm_a_spectral_l1 | 0.0286134 |
| arm_a_test_recall_dist | 10.4923 |
| arm_a_train_fake_margin | 0.0162704 |
| arm_a_train_test_gap | -0.00090272 |
| arm_b_acc_gap | 0.046875 |
| arm_b_acc_train_gt_fake | 0.886719 |
| arm_b_class_coverage | 1 |
| arm_b_class_mass_tv | 0.18457 |
| arm_b_critic_slope_med | 1.12075 |
| arm_b_feature_fid | 47.9207 |
| arm_b_nn_gen_ratio | 0.959523 |
| arm_b_pixel_diversity_ratio | 0.976889 |
| arm_b_r_v | 0.140548 |
| arm_b_spectral_l1 | 0.0329472 |
| arm_b_test_recall_dist | 11.2163 |
| arm_b_train_fake_margin | 0.372447 |
| arm_b_train_test_gap | 0.0523466 |
| arm_c_acc_gap | 0.0234375 |
| arm_c_acc_train_gt_fake | 0.5 |
| arm_c_class_coverage | 1 |
| arm_c_class_mass_tv | 0.163477 |
| arm_c_critic_slope_med | 0.0172966 |
| arm_c_feature_fid | 32.7615 |
| arm_c_nn_gen_ratio | 0.97299 |
| arm_c_pixel_diversity_ratio | 0.975018 |
| arm_c_r_v | 0.333779 |
| arm_c_spectral_l1 | 0.036576 |
| arm_c_test_recall_dist | 10.7352 |
| arm_c_train_fake_margin | 0.00309863 |
| arm_c_train_test_gap | 0.00516557 |
| data_pooled8_med_nn_ratio | 0.591383 |
| data_spatial_contrast_confidence | 0 |
| final_min_margin | 0.111111 |
| finite_fraction | 1 |
| min_margin | 0 |
| step | 1600 |
| suffix_min_margin | 0 |

[Compact metrics and receipt provenance](../technique-receipts/8e787c2b47334d629575c96f1edecb4d.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank"></a>

### cap_highd_cond_fiber_bank

**cap_highd_cond_fiber_bank: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_highd_cond_fiber_bank.json) · [Experiment page](../experiments/cap_highd_cond_fiber_bank.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-paired_scale_critic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_pareto_conflict"></a>

### cap_pareto_conflict

**cap_pareto_conflict: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Experiment page](../experiments/cap_pareto_conflict.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-pareto_conflict-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.0115747 |
| final_min_margin | 0.484253 |
| finite_fraction | 1 |
| live_mean_err | 0.0225557 |
| live_std_ratio_err | 0.0502944 |
| min_margin | 0.0893309 |
| rot_final_theta_err | 0.02473 |
| rot_radius_ratio | 0.0468193 |
| rot_tail_ptp | 0.077362 |
| step | 800 |
| suffix_min_margin | 0.0893309 |

[Compact metrics and receipt provenance](../technique-receipts/4191001e736643459c3c259819ee7002.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization"></a>

### cap_small_batch_critic_generalization

**cap_small_batch_critic_generalization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json) · [Experiment page](../experiments/cap_small_batch_critic_generalization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_temporal_shock_and_cold_wakeup gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.130515 |
| finite_fraction | 1 |
| min_margin | 0.123621 |
| shock_hq | 0.998047 |
| shock_modes | 4 |
| shock_var_ratio_err | 0.0157966 |
| step | 1000 |
| suffix_min_margin | 0.123621 |
| wakeup_excursion_ratio | 1.00223 |
| wakeup_hq | 0.960938 |
| wakeup_modes | 4 |

[Compact metrics and receipt provenance](../technique-receipts/dfcb371ba5944627ab271e44ad4fb003.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cgan_overlapping_classes gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_mass_tv | 0.0131836 |
| classes_covered | 4 |
| final_min_margin | 0.263182 |
| max_cov_eig_ratio | 1.10523 |
| mean_center_err | 0.0316927 |
| min_cov_eig_ratio | 0.790786 |
| min_margin | 0.193357 |
| overlap_density_ratio | 0.920445 |
| step | 3000 |
| suffix_min_margin | 0.193357 |

[Compact metrics and receipt provenance](../technique-receipts/100b5087dcaa4c99a9baf4c433f5a024.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. declared state/horizon/cadence/restart comparisons agree; source audit bound

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/20b484ebf76c49f9909c65ca29fb11d8.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-9d2bdbde1716-experiment-cpu_update_overhead"></a>

### cpu_update_overhead

**cpu_update_overhead: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cpu_update_overhead.json) · [Experiment page](../experiments/cpu_update_overhead.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-cpu_step_resources-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-9d2bdbde1716-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-9d2bdbde1716-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.888891 | <= 2.6 | PASS |
| final_covariance_eigen_min | 0.834315 | >= 0.3 | PASS |
| final_hq | 0.960938 | >= 0.9 | PASS |
| final_local_covariance_max | 1.25218 | <= 2.05 | PASS |
| final_local_covariance_min | 0.775174 | >= 0.3 | PASS |
| final_local_mean_sigma | 0.598496 | <= 1.5 | PASS |
| final_mode_mass_tv | 0.0078125 | <= 0.1 | PASS |
| final_normalized_mean | 0.0951934 | <= 0.25 | PASS |
| final_projection_cdf | 0.124098 | <= 0.32 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 2.46867 | <= 4.5 | PASS |
| t1_q0_covariance_eigen_min | 0.83416 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.292328 | <= 1.5 | PASS |
| t1_q0_projection_cdf | 0.199704 | <= 0.75 | PASS |
| t1_q1_covariance_eigen_max | 2.65265 | <= 4.5 | PASS |
| t1_q1_covariance_eigen_min | 0.829587 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.987766 | <= 1.5 | PASS |
| t1_q1_projection_cdf | 0.320798 | <= 0.75 | PASS |
| t2_q0_covariance_eigen_max | 0.931267 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.695114 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.153059 | <= 0.7 | PASS |
| t2_q0_projection_cdf | 0.103536 | <= 0.28 | PASS |
| t2_q1_covariance_eigen_max | 0.865816 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.850603 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.0891902 | <= 0.7 | PASS |
| t2_q1_projection_cdf | 0.0675354 | <= 0.28 | PASS |
| t3_q0_covariance_eigen_max | 1.04416 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.946991 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0634414 | <= 0.5 | PASS |
| t3_q0_projection_cdf | 0.0423145 | <= 0.22 | PASS |
| t3_q1_covariance_eigen_max | 1.0249 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.957954 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0216458 | <= 0.5 | PASS |
| t3_q1_projection_cdf | 0.0287702 | <= 0.22 | PASS |
| t4_q0_covariance_eigen_max | 1.03227 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.994702 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0390988 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0266298 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01926 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.954512 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0124089 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0263656 | <= 0.12 | PASS |

Recorded terminal passing observations: **12**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/2a5298d0b86a4b09acddaf9555388552.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 1.11416 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.946996 | >= 0.65 | PASS |
| final_normalized_mean | 0.036634 | <= 0.25 | PASS |
| final_projection_cdf | 0.0320372 | <= 0.12 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.28624 | <= 1.4 | PASS |
| t1_q0_covariance_eigen_min | 0.95727 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.276547 | <= 0.45 | PASS |
| t1_q0_projection_cdf | 0.12269 | <= 0.26 | PASS |
| t1_q1_covariance_eigen_max | 1.08612 | <= 1.4 | PASS |
| t1_q1_covariance_eigen_min | 0.862144 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.116386 | <= 0.45 | PASS |
| t1_q1_projection_cdf | 0.0538081 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.926987 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.718258 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0781876 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.0702989 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.994267 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.822413 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.00987208 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.0334524 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 1.0098 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.947628 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.077993 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0520705 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 1.057 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.939174 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0146121 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0216667 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03459 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.999249 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.00633624 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0163429 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.02174 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.960656 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0202763 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0240688 | <= 0.12 | PASS |

Recorded terminal passing observations: **6**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/f6fd2aa225a14da0a2c85675fe5d0196.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. every joint generation/inverse check throughout the fixed continuation window

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 14001 |
| mass_apple | 0.178711 |
| mass_berry | 0.200195 |
| mass_grape | 0.226562 |
| mass_lemon | 0.201172 |
| mass_melon | 0.193359 |
| mass_tv | 0.0279297 |
| minimum_reconstruction_token_probability | 0.987613 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 0.000871531 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 14001 |

[Compact metrics and receipt provenance](../technique-receipts/4b3932641b9140b7a5e60b416c08469c.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: PASS**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. any scheduled full joint pass plus independent same-state confirmation

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 20001 |
| mass_apple | 0.210938 |
| mass_berry | 0.195312 |
| mass_grape | 0.198242 |
| mass_lemon | 0.208008 |
| mass_melon | 0.1875 |
| mass_tv | 0.0189453 |
| minimum_reconstruction_token_probability | 0.999987 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 1.99478e-06 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 20001 |

[Compact metrics and receipt provenance](../technique-receipts/046a9098c9ad4757aaae7048bdfcbb7d.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law1_aniso_unequal_modes thresholds: mode_recall >= 1.0, precision >= 0.85, min_cov_eig_ratio >= 0.35, max_cov_eig_ratio <= 2.2

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | -0.218549 |
| finite_fraction | 1 |
| mass_tv | 0.020752 |
| max_cov_eig_ratio | 2.68081 |
| mean_aspect_ratio | 6.45076 |
| min_cov_eig_ratio | 0.442663 |
| min_margin | -1.08373 |
| mode_recall | 0.875 |
| modes | 7 |
| precision | 0.800537 |
| step | 1500 |
| suffix_min_margin | -1.08373 |

[Compact metrics and receipt provenance](../technique-receipts/6f0d8184dbaa43d59514f7c542a37fc2.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law1_highd_rank_d32_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.758323 |
| core_eig_max | 1.92593 |
| core_eig_min | 0.540515 |
| final_min_margin | 0.149472 |
| finite_fraction | 1 |
| mass_tv | 0.0120898 |
| min_margin | 0.144876 |
| modes | 5 |
| orphan_recall | 1.08032 |
| precision | 0.977051 |
| step | 1400 |
| suffix_min_margin | 0.144876 |

[Compact metrics and receipt provenance](../technique-receipts/ecd05c500ee7490384548991da6d4457.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law1_noisy_atomic_codebook_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| atom_recall | 1 |
| captured_atoms | 64 |
| final_min_margin | 0.0416667 |
| finite_fraction | 1 |
| mass_tv | 0.0688107 |
| min_margin | 0.0416667 |
| outlier_rate | 0 |
| rms_nearest_dist | 0.0502561 |
| step | 1600 |
| suffix_min_margin | 0.0416667 |

[Compact metrics and receipt provenance](../technique-receipts/d7704c8b67a347eab7d6606c29de0a58.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [446fe5c11ed547fdbcdfd18716cca696](../technique-receipts/446fe5c11ed547fdbcdfd18716cca696.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_deriv_smooth_vit gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_logit_gauge_abs | 0.379443 |
| critic_whitened_slope_med | 0.0948331 |
| critic_whitened_slope_p99 | 0.3797 |
| final_min_margin | 0.10396 |
| finite_fraction | 1 |
| mass_tv | 0.0664062 |
| min_margin | 0.10396 |
| mode_coverage | 0.75 |
| penalty_grad_cos_ror | 0.993564 |
| sprite_hq | 0.816406 |
| step | 600 |
| suffix_min_margin | 0.10396 |
| template_rmse | 0.0971499 |

[Compact metrics and receipt provenance](../technique-receipts/fc3d17b7c1054db7be9b69b45635dd99.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [a1d0abed911f4580898f8b6478f2bff6](../technique-receipts/a1d0abed911f4580898f8b6478f2bff6.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_groupnorm_and_vit_sprites_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_grad_max | 0.416455 |
| critic_grad_med | 0.351118 |
| final_min_margin | 0.176471 |
| finite_fraction | 1 |
| mass_tv | 0.0214844 |
| mean_step_ms | 119.512 |
| min_margin | 0.176471 |
| mode_coverage | 1 |
| modes | 4 |
| sprite_hq | 1 |
| step | 1600 |
| suffix_min_margin | 0.176471 |
| template_rmse | 0.0889879 |

[Compact metrics and receipt provenance](../technique-receipts/7a6dd9985d684695b03abed081f199c0.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_pure_adversarial_codim1 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| angular_tv | 0.0410156 |
| final_min_margin | 0.0666667 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| manifold_mae | 0.0162131 |
| min_margin | 0.0666667 |
| normal_grad_max | 0.0623416 |
| normal_grad_norm | 0.0265894 |
| normal_orbit_ptp | 0.0113578 |
| normal_orbit_r_tail | 0.00239608 |
| step | 1200 |
| suffix_min_margin | 0.0666667 |

[Compact metrics and receipt provenance](../technique-receipts/2696d110679f45908992ecbc3339579c.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [dc672a1896934ac9843730c61af3dce7](../technique-receipts/dc672a1896934ac9843730c61af3dce7.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law3_highd_orphan_d32_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.731499 |
| core_eig_max | 1.90942 |
| core_eig_min | 0.557447 |
| final_min_margin | 0.137025 |
| finite_fraction | 1 |
| mass_tv | 0.0136133 |
| min_margin | 0.136068 |
| modes | 5 |
| orphan_recall | 1.07015 |
| precision | 0.966471 |
| step | 1200 |
| suffix_min_margin | 0.136068 |

[Compact metrics and receipt provenance](../technique-receipts/a1482a69c8e54b2e8d2de010614c8cf2.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [600a6a2a979243f189935188c39fc01e](../technique-receipts/600a6a2a979243f189935188c39fc01e.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [607997bc51ce4baab6e41f45da87a477](../technique-receipts/607997bc51ce4baab6e41f45da87a477.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_ood_disp_ratio | 2.03618 |
| diag_realized_step_max | 0.00786871 |
| final_min_margin | 0.168285 |
| finite_fraction | 1 |
| mass_tv | 0.00677246 |
| min_margin | 0.165987 |
| modes | 5 |
| precision | 0.993042 |
| rare_mode_recall | 0.878906 |
| step | 800 |
| suffix_min_margin | 0.165987 |

[Compact metrics and receipt provenance](../technique-receipts/1699a91487bf4462b0f12cda0a778b10.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law42_deep_resbn_and_conv1x1_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv1x1_sw1 | 0.0330139 |
| conv1x1_sw1_abs_diff | 0.0024775 |
| conv1x1_sw1_ratio | 0.930194 |
| diag_d_max_s1 | 1.16287 |
| diag_s_therm | 1 |
| diag_stiff_gate_mean | 0 |
| final_min_margin | 0.446715 |
| finite_fraction | 1 |
| min_margin | 0.0854562 |
| step | 500 |
| suffix_min_margin | 0.0854562 |
| sw1 | 0.0354914 |
| var_ratio | 0.861679 |
| var_ratio_err | 0.138321 |

[Compact metrics and receipt provenance](../technique-receipts/0fe6fdf09b81475bb178d1a292fd73dd.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law42_swap_deep_critic_16l gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_critic_r_stable | 1.20889 |
| diag_valley_sep | 0.501953 |
| final_min_margin | 0.175896 |
| finite_fraction | 1 |
| hq | 0.999512 |
| mass_tv | 0.0161133 |
| min_margin | 0.173311 |
| modes | 8 |
| step | 800 |
| suffix_min_margin | 0.173311 |
| valley_fraction | 0 |

[Compact metrics and receipt provenance](../technique-receipts/90afd6be13c04c1986fbdc1ac17c375e.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law44_two_scale_stationary gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_scale_sw1_abs_diff | 0.0147435 |
| final_min_margin | 0.166705 |
| finite_fraction | 1 |
| high_hq | 0.991699 |
| high_mass_tv | 0.00439453 |
| high_modes | 4 |
| high_sw1 | 0.0425991 |
| low_hq | 0.994141 |
| low_mass_tv | 0.0200195 |
| low_modes | 4 |
| low_sw1 | 0.0573427 |
| min_margin | 0.152918 |
| step | 800 |
| suffix_min_margin | 0.152918 |

[Compact metrics and receipt provenance](../technique-receipts/9be2e1f9f1544158b0db550c0acda114.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [f1e2b50a2b814752a18cfe7017a3af00](../technique-receipts/f1e2b50a2b814752a18cfe7017a3af00.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [bdea041939604ed0aa7c433adf02c080](../technique-receipts/bdea041939604ed0aa7c433adf02c080.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [11d320d00a754a39b42e9e952a99fc54](../technique-receipts/11d320d00a754a39b42e9e952a99fc54.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law4_cond_swap_deep_critic_v2 thresholds: peak_critic_valley_auc >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_valley_auc | 0.441605 |
| final_min_margin | -0.142977 |
| finite_fraction | 1 |
| hq | 0.998779 |
| mass_tv | 0.0202637 |
| min_margin | -0.142977 |
| modes | 8 |
| peak_critic_valley_auc | 0.72847 |
| step | 800 |
| suffix_min_margin | -0.142977 |
| valley_fraction | 0 |

[Compact metrics and receipt provenance](../technique-receipts/1bfe09ffdf444eddb5e66d94d5ff7801.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [da5dff5b76ad4a588bb7bbd1f6e497c5](../technique-receipts/da5dff5b76ad4a588bb7bbd1f6e497c5.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [cbc5de58fa9c441db6332171275e4904](../technique-receipts/cbc5de58fa9c441db6332171275e4904.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5_energy_action_frontier gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv_opt_state_bytes_per_param | 0.732643 |
| final_min_margin | 0.108398 |
| finite_fraction | 1 |
| first_pass_step_fraction | 0.125 |
| hq | 0.997559 |
| mass_tv | 0.0403027 |
| min_margin | 0.082628 |
| modes | 25 |
| step | 1000 |
| suffix_min_margin | 0.082628 |

[Compact metrics and receipt provenance](../technique-receipts/f0493db47e3946429679785f1c7c8361.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5a_masked_obs_recovery gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.161535 |
| finite_fraction | 1 |
| hq | 0.987305 |
| mass_tv | 0.0361328 |
| min_margin | 0.117302 |
| modes | 4 |
| off_plane_rms | 0.0312958 |
| step | 1200 |
| suffix_min_margin | 0.117302 |
| var_ratio_err | 0.00570973 |

[Compact metrics and receipt provenance](../technique-receipts/b99382a1b200418b9a078635fcb5f0b3.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.112132 |
| finite_fraction | 1 |
| intrinsic_hq | 0.945312 |
| intrinsic_sw1 | 0.0837015 |
| mass_tv | 0.0219727 |
| min_margin | 0.0259651 |
| modes | 4 |
| nuisance_rms_ratio | 0.882275 |
| step | 1000 |
| suffix_min_margin | 0.0259651 |

[Compact metrics and receipt provenance](../technique-receipts/d35bfcbb631a461ba035be7655019bf5.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-functional_trust_trajectory"></a>

### functional_trust_trajectory

**functional_trust_trajectory: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/functional_trust_trajectory.json) · [Experiment page](../experiments/functional_trust_trajectory.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-functional_trust_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0248889 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0450536 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.01733 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d48617c3da8640349e83f42a52c5ad7f.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net"></a>

### global_minima_algebraic_net

**global_minima_algebraic_net: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed global_minima_algebraic_net thresholds: algebraic_p99_err <= 0.18

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| add_rms_err | 0.000856776 |
| algebraic_p99_err | 0.221005 |
| algebraic_rms_err | 0.0266315 |
| final_min_margin | -0.227807 |
| finite_fraction | 1 |
| input_cov_err | 0.143812 |
| input_mean_err | 0.0644234 |
| input_sw1 | 0.0678144 |
| inter_rms_err | 0.0217739 |
| min_margin | -0.339651 |
| quadrant_mass_tv | 0.0400391 |
| step | 3000 |
| suffix_min_margin | -0.339651 |
| symdiff_rms_err | 0.0434835 |
| union_rms_err | 0.0217092 |

[Compact metrics and receipt provenance](../technique-receipts/a367ab3a5a38408bb321078d36ed5c67.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope"></a>

### global_minima_lp_polytope

**global_minima_lp_polytope: PASS**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed global_minima_lp_polytope gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-global_minima_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| cost_angle_ks | 0.0465063 |
| cost_norm_rms_err | 0.0349437 |
| final_min_margin | 0.216445 |
| finite_fraction | 1 |
| lp_abs_opt_gap_mean | 0.0436381 |
| lp_feas_violation_mean | 0.0168795 |
| lp_feas_violation_p95 | 0.056565 |
| lp_vertex_rms_err | 0.117533 |
| min_margin | 0.133241 |
| step | 3000 |
| suffix_min_margin | 0.133241 |
| vertex_mass_tv | 0.0703999 |
| vertices_covered | 6 |

[Compact metrics and receipt provenance](../technique-receipts/34c9fba7ac9e4c289c356749d60b0b8e.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid100"></a>

### grid100

**grid100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00819889 |
| accuracy_pass | True |
| accuracy_score | 0.354929 |
| all_finite | True |
| center_max_sigma | 0.296148 |
| center_rms_sigma | 0.125305 |
| cov_frob_rms | 0.0565766 |
| cov_trace_bias | -0.00819889 |
| frozen_pass | True |
| mass_tv | 0.03591 |
| n | 100000 |
| passed | True |
| precision | 0.98785 |
| precision_gap | 0.001041 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00450811 |
| valid_n | 100000 |
| within_radius_n | 98785 |

[Compact metrics and receipt provenance](../technique-receipts/6c855d5d1f99414a88b6e79fc36b985c.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00583195 |
| accuracy_pass | True |
| accuracy_score | 0.365782 |
| all_finite | True |
| center_max_sigma | 0.261697 |
| center_rms_sigma | 0.130748 |
| cov_frob_rms | 0.0521584 |
| cov_trace_bias | -0.00583195 |
| frozen_pass | True |
| mass_tv | 0.03668 |
| n | 100000 |
| passed | True |
| precision | 0.98869 |
| precision_gap | 0.000201003 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00558938 |
| valid_n | 100000 |
| within_radius_n | 98869 |

[Compact metrics and receipt provenance](../technique-receipts/cff5116598eb4d64816d2b41b109d7c1.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0195728 |
| accuracy_pass | True |
| accuracy_score | 0.342291 |
| all_finite | True |
| center_max_sigma | 0.156657 |
| center_rms_sigma | 0.0606111 |
| cov_frob_rms | 0.100347 |
| cov_trace_bias | -0.0195728 |
| frozen_pass | True |
| mass_tv | 0.03954 |
| n | 100000 |
| passed | True |
| precision | 0.96711 |
| precision_gap | 0.021781 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00845528 |
| valid_n | 100000 |
| within_radius_n | 96711 |

[Compact metrics and receipt provenance](../technique-receipts/0de6f86f31b14ff3985925c5cc8df066.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0475169 |
| accuracy_pass | True |
| accuracy_score | 0.479839 |
| all_finite | True |
| center_max_sigma | 0.329979 |
| center_rms_sigma | 0.0938188 |
| cov_frob_rms | 0.111975 |
| cov_trace_bias | -0.0475169 |
| frozen_pass | True |
| mass_tv | 0.03166 |
| n | 100000 |
| passed | True |
| precision | 0.98422 |
| precision_gap | 0.004671 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0178971 |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 98422 |

[Compact metrics and receipt provenance](../technique-receipts/4e420dee0eff4b249aa3a05f02f77628.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0556934 |
| accuracy_pass | True |
| accuracy_score | 0.518186 |
| all_finite | True |
| center_max_sigma | 0.217099 |
| center_rms_sigma | 0.101653 |
| cov_frob_rms | 0.154204 |
| cov_trace_bias | -0.0556934 |
| frozen_pass | True |
| mass_tv | 0.03063 |
| n | 100000 |
| passed | True |
| precision | 0.99038 |
| precision_gap | 0.001489 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0198818 |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 99038 |

[Compact metrics and receipt provenance](../technique-receipts/ee5c7ed9391045e8a52ed9c7d6a669b4.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid25_convergence_efficiency"></a>

### grid25_convergence_efficiency

**grid25_convergence_efficiency: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. requires a direct NVML counter on NVIDIA RTX A6000

Execution: **recorded**.
Attempt: `c7167f7217804352a414be4d5b6ccd06`; raw outcome: completed.
Recorded execution seconds: 20.5366; charged wall seconds: 20.5366 (shared execution is charged once to grid25_convergence_efficiency).

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

[Compact metrics and receipt provenance](../technique-receipts/c7167f7217804352a414be4d5b6ccd06.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-grid25_energy_to_quality"></a>

### grid25_energy_to_quality

**grid25_energy_to_quality: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_energy_to_quality.json) · [Experiment page](../experiments/grid25_energy_to_quality.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-grid25_energy_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-img_bars4"></a>

### img_bars4

**img_bars4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **19**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/cf6693f0dcfc4e7c9a9250df1f5b8a70.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.90625 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d9c872e280474f0a902a9adc40f094ab.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **20**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1048012b3a544af6a2825ebb61fcabf6.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/96297d9c9d0d404faeeb73ece0521ff3.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **21**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/0bf1e7d6e2884623852af9fa3244c7f3.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed interp_img_patch_shift gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_rmse | 0.0586683 |
| edge_count | 21 |
| endpoint_hq | 1 |
| endpoint_rmse | 0.0322565 |
| final_min_margin | 0.0958624 |
| finite_fraction | 1 |
| interp_hq | 1 |
| interp_peak | 0.854773 |
| interp_rmse | 0.0293702 |
| midpoint_novelty | 0.386172 |
| min_margin | 0.0341934 |
| output_knn_interp_peak | 0.858602 |
| output_knn_interp_rmse | 0.0288171 |
| quadrant_coverage | 4 |
| step | 800 |
| suffix_min_margin | 0.0341934 |

[Compact metrics and receipt provenance](../technique-receipts/17f8628d31f0496f93194178a08f0d9b.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-interp_paired_arc"></a>

### interp_paired_arc

**interp_paired_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Experiment page](../experiments/interp_paired_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-paired_arc_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed interp_saddle_barycentric gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| barycenter_hq | 0.804348 |
| barycenter_novelty | 0.611206 |
| barycenter_surface_mae | 0.0627466 |
| edge_midpoint_surface_mae | 0.0499062 |
| endpoint_hq | 0.90625 |
| endpoint_surface_mae | 0.0420622 |
| final_min_margin | 0.11715 |
| finite_fraction | 1 |
| min_margin | 0.102053 |
| output_knn_barycenter_mae | 0.0582008 |
| step | 1000 |
| suffix_min_margin | 0.102053 |
| triangle_count | 92 |
| xy_bins_covered | 16 |

[Compact metrics and receipt provenance](../technique-receipts/555cd333d4ca4e9db99eaf1e75567c88.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed interp_sparse_arc gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.25 |
| edge_count | 28 |
| endpoint_arc_bins | 16 |
| endpoint_hq | 1 |
| final_min_margin | 0.145833 |
| finite_fraction | 1 |
| interp_arc_bins | 31 |
| interp_hq | 0.916667 |
| interp_mean_dist | 0.0323239 |
| midpoint_novelty | 0.398881 |
| min_margin | 0.145833 |
| output_knn_interp_hq | 0.888889 |
| step | 900 |
| suffix_min_margin | 0.145833 |

[Compact metrics and receipt provenance](../technique-receipts/5c6a792ddaa74884be697f3a440da122.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-matched_hex_codebook_noise"></a>

### matched_hex_codebook_noise

**matched_hex_codebook_noise: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Experiment page](../experiments/matched_hex_codebook_noise.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-matched_codebook_noise_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-mixed_derivative_r1r2"></a>

### mixed_derivative_r1r2

**mixed_derivative_r1r2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Experiment page](../experiments/mixed_derivative_r1r2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-mixed_derivative_fidelity-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.835028 | <= 1 | PASS |
| component_max_eigen_ratio | 2.14454 | <= 4 | PASS |
| component_min_eigen_ratio | 0.599015 | >= 0.1 | PASS |
| mass_tv | 0.0817871 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.949951 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00708869 | <= 0.025 | PASS |

Recorded terminal passing observations: **9**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e5222d9cfc604b6ba68b26d42f5e241d.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00449083 | <= 0.025 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/daae925c6f654dd2a78d015bcf009c93.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-misgan-bispf-research-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| ambiguous_hq | 0.803467 | >= 0.9 | FAIL |
| ambiguous_mass_tv | 0.30835 | <= 0.12 | FAIL |
| ambiguous_query_coverage | 0.9375 | >= 0.9 | PASS |
| ambiguous_std_ratio | 0.75912 | <= 1.3 | PASS |
| hq | 0.431641 | >= 0.9 | FAIL |
| imputer_accuracy | 0.9729 | >= 0.94 | PASS |
| imputer_observed_error | 0 | <= 1e-06 | PASS |
| mask_tv | 0.0304199 | <= 0.05 | PASS |
| mass_tv | 0.0429688 | <= 0.1 | PASS |
| modes | 4 | >= 4 | PASS |
| off_plane | 0.00363022 | <= 0.04 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/75b66abf54c041a7a304e5e509b81260.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.877441 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.128662 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 5.62573e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.88916 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.114258 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.697871 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.00609234 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 380.369 | >= 5 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/bbdd70df83f042949b26ef4b9b626847.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.999268 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.00366211 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.996338 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.00366211 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.95098 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00401467 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 539.922 | >= 5 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9a3005b696ca4c5faab928a7c69e852f.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_critic_ring16 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.122847 |
| component_core_min_eigen_ratio | 0.739002 |
| component_covariance_error | 0.125551 |
| component_min_eigen_ratio | 0.739002 |
| covariance_error | 0.0203448 |
| final_min_margin | 0.234436 |
| finite_fraction | 1 |
| hq | 0.987549 |
| mass_tv | 0.0249023 |
| max_component_spill | 0.0258303 |
| mean_error | 0.0111047 |
| min_hq_mass_ratio | 0.898438 |
| min_margin | 0.234436 |
| min_mass_ratio | 0.90625 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | 0.234436 |
| sw1_normalized | 0.0109688 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/9b3058662b374d72bacfe30b1fe24834.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_generator_ring16 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.173501 |
| component_core_min_eigen_ratio | 0.701772 |
| component_covariance_error | 0.18348 |
| component_min_eigen_ratio | 0.701772 |
| covariance_error | 0.0268973 |
| final_min_margin | 0.371596 |
| finite_fraction | 1 |
| hq | 0.987549 |
| mass_tv | 0.0239258 |
| max_component_spill | 0.0515021 |
| mean_error | 0.0071437 |
| min_hq_mass_ratio | 0.863281 |
| min_margin | 0.365153 |
| min_mass_ratio | 0.910156 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | 0.365153 |
| sw1_normalized | 0.0106291 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/6aa7ded27ade40eea6eca89d964e4acd.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_unequal_width_hostile_imbalance gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.441893 |
| component_core_min_eigen_ratio | 0.499782 |
| component_covariance_error | 0.532809 |
| component_min_eigen_ratio | 0.499782 |
| covariance_error | 0.019811 |
| final_min_margin | 0.173661 |
| finite_fraction | 1 |
| hq | 0.962402 |
| mass_tv | 0.0144043 |
| max_component_spill | 0.115464 |
| mean_error | 0.0431218 |
| min_margin | 0.156988 |
| min_mass_ratio | 0.947266 |
| resolved_core_covariance_error | 0.441893 |
| resolved_core_min_eigen_ratio | 0.499782 |
| resolved_max_component_spill | 0.115464 |
| sample_count | 4096 |
| step | 1100 |
| suffix_min_margin | 0.156988 |
| sw1_normalized | 0.0347331 |
| target_scale | 2.1344 |

[Compact metrics and receipt provenance](../technique-receipts/0b00f70d974f4dae9284e47a15c86a4e.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-operator_parity_residual_rmsnorm_v1"></a>

### operator_parity_residual_rmsnorm_v1

**operator_parity_residual_rmsnorm_v1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Experiment page](../experiments/operator_parity_residual_rmsnorm_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-operator_realization_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0249638 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0403537 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.02769 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/4154eda1f0ee41ac8f484fab88d804bd.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.032576 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0297737 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.00454 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/a19164cbf0d84d20bfee741f77e61113.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0452632 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0475445 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.03628 | <= 1.2 | PASS |

Recorded terminal passing observations: **17**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/263fded9fc4c45fbbc37ef7a0cb9a19b.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.113811 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.742499 | >= 0.15 | PASS |
| hq | 0.988037 | >= 0.85 | PASS |
| mass_tv | 0.0322266 | <= 0.15 | PASS |
| max_component_spill | 0.0375587 | <= 0.05 | PASS |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **10**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/0effdcd1f7564bbe9321dbdc17bc1711.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed ring16_bigan_continuous gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| consistency | 1 |
| final_min_margin | 0 |
| hq | 0.968262 |
| mass_tv | 0.0955623 |
| min_margin | 0 |
| mode_consistency | 1 |
| modes | 16 |
| recon_rmse | 0.0673007 |
| step | 4000 |
| suffix_min_margin | 0 |

[Compact metrics and receipt provenance](../technique-receipts/0693253692ef4b899d54336a38df2765.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed every extension observation without selecting another window

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-3).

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

[Compact metrics and receipt provenance](../technique-receipts/2002dd0ffab048ffbdf491e87d3e9e11.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-rotated100"></a>

### rotated100

**rotated100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00792815 |
| accuracy_pass | True |
| accuracy_score | 0.365569 |
| all_finite | True |
| center_max_sigma | 0.274915 |
| center_rms_sigma | 0.133309 |
| cov_frob_rms | 0.0568214 |
| cov_trace_bias | -0.00792815 |
| frozen_pass | True |
| mass_tv | 0.03696 |
| n | 100000 |
| passed | True |
| precision | 0.96827 |
| precision_gap | 0.020621 |
| problem | rotated100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00401804 |
| valid_n | 100000 |
| within_radius_n | 96827 |

[Compact metrics and receipt provenance](../technique-receipts/8ef671d7867d4cb6817f3b77f273fcf3.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-rotated_critic_mode_recovery"></a>

### rotated_critic_mode_recovery

**rotated_critic_mode_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated_critic_mode_recovery.json) · [Experiment page](../experiments/rotated_critic_mode_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-rotated_critic_diagnostic-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-slider_coverage_rev27-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-staggered100"></a>

### staggered100

**staggered100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00939774 |
| accuracy_pass | True |
| accuracy_score | 0.338604 |
| all_finite | True |
| center_max_sigma | 0.210058 |
| center_rms_sigma | 0.107948 |
| cov_frob_rms | 0.0547977 |
| cov_trace_bias | -0.00939774 |
| frozen_pass | True |
| mass_tv | 0.03809 |
| n | 100000 |
| passed | True |
| precision | 0.98093 |
| precision_gap | 0.007961 |
| problem | staggered100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00343458 |
| valid_n | 100000 |
| within_radius_n | 98093 |

[Compact metrics and receipt provenance](../technique-receipts/fbfd3eb58cd44f5eae451a36433ff0b1.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: PASS**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed t3_iso_beyond_horizon_init gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.559841 |
| core_min_eigen_ratio | 0.170526 |
| critic_grad_med | 4.49379e-07 |
| final_min_margin | 0.0699728 |
| finite_fraction | 1 |
| hq | 0.984375 |
| init_control_modes | 2 |
| mass_tv | 0.046875 |
| min_margin | 0.0699728 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | 0.0699728 |

[Compact metrics and receipt provenance](../technique-receipts/3cc11a58c3e84c3b9ddf342e239bb68e.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: PASS**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed t3_iso_scale_mass_8x gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.29756 |
| core_min_eigen_ratio | 0.533288 |
| critic_grad_med | 6.17114e-07 |
| final_min_margin | 0.0139628 |
| finite_fraction | 1 |
| full_component_covariance_error | 2.57223 |
| hq | 0.953125 |
| mass_tv | 0.0155469 |
| min_margin | 0.0139628 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | 0.0139628 |

[Compact metrics and receipt provenance](../technique-receipts/e76059fe5cad4f7c9609b19c737801f5.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-two_player_balance_windows"></a>

### two_player_balance_windows

**two_player_balance_windows: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/two_player_balance_windows.json) · [Experiment page](../experiments/two_player_balance_windows.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-coupled_player_balance-tier-1).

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

<a name="cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.668629 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.132439 | >= 0.15 | FAIL |
| hq | 0.862305 | >= 0.85 | PASS |
| mass_tv | 0.0103353 | <= 0.15 | PASS |
| sw1_normalized | 0.0502205 | <= 0.18 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/7728ddbfbcf54c3f9f4930cc26de69ce.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.0709489 | <= 0.45 | PASS |
| mean_error | 0.061104 | <= 0.15 | PASS |
| sw1_normalized | 0.0508253 | <= 0.18 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/2b4d335247a84bd5a6dc718b8a584a85.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.216488 | <= 0.45 | PASS |
| mean_error | 0.0537872 | <= 0.15 | PASS |
| sw1_normalized | 0.074464 | <= 0.18 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/f5a1748c6a7644b09639b617fc235c99.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.134336 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.812416 | >= 0.15 | PASS |
| hq | 0.985596 | >= 0.85 | PASS |
| mass_tv | 0.0165527 | <= 0.15 | PASS |
| max_component_spill | 0.0210526 | <= 0.05 | PASS |
| min_mass_ratio | 0.969904 | >= 0.25 | PASS |
| sw1_normalized | 0.0270062 | <= 0.18 | PASS |

Recorded terminal passing observations: **20**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/37142af7d5a9461086420f353db93acc.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.100975 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.74592 | >= 0.15 | PASS |
| hq | 0.986328 | >= 0.85 | PASS |
| mass_tv | 0.0185547 | <= 0.15 | PASS |
| sw1_normalized | 0.0285871 | <= 0.18 | PASS |

Recorded terminal passing observations: **20**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/69ad92e4509b49fe8231cba7903316e3.json)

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

<a name="cohort-cuda-9d2bdbde1716-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: PASS**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed the declared final zero-tanh bounds

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-9d2bdbde1716-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 8.37003e-13 | <= 0.005 | PASS |
| p99_abs_error | 9.94544e-13 | <= 0.025 | PASS |
| rms_error | 8.39563e-13 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/39cf4cb4cbe9467caa527ce5cc3506db.json)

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

- [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). Entropic Optimal Transport Sinkhorn-Knopp coupling underlying the debiased transport and macro-transport terms.
- [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). Polynomial Newton-Schulz polar orthogonalization generalized here to fused Tikhonov-augmented Quintic polar equilibration without SVD.
- [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501). Online sufficient-statistics prototype updating adapted into the streaming Laguerre-Pythagorean prototype prior.
