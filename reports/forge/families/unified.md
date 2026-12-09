<!-- Generated Forge family report -->

# Unified

[← Family leaderboard](../technique-inventory.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `unified-v19` |
| Distinct full-suite outcomes | **65 PASS** · **4 FAIL** · 0 not measured (of 70 distinct tests; fixed list `technique-inventory-full-suite-2026-12-06`) |
| Counted view requirements | Tier 1: 28/28 · Tier 2: 71/72 · Tier 3: 7/7 · Tier 4: 0/0 · Total: 106/107 |
| DCGAN r256 speed | unknown |
| Screening status | Screening Tier 1 (4 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `unified_v19`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

# Current research default (DEFAULT_RECIPE = 'unified_v19');
# pass get_recipe('unified_v18') or get_recipe('unified_v17') for prior cohorts.
recipe = get_recipe('unified_v19', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

Unified (promoted rev-26 screening leaderboard cohort `unified-v19` and current research default `DEFAULT_RECIPE = "unified_v19"`; prior rev-26 cohort `unified-v18`; prior `0.16.x` default `unified_v17`; prior `0.15.0` default `unified_v16`; archived rev-22 selection `unified-v15`; see `minimal` for the compact zero-NS core) is a clock-free, constant-learning-rate ParticleGAN formulation uniting mechanisms across all five evolving learning laws with zero `torch.autograd.grad`, zero `torch.linalg.svd/svdvals`, zero `torch.linalg.eigh/eigvalsh`, and zero `torch.linalg.pinv`. The promoted `unified-v19` cohort (`particlegan/_unified_v19/`, verified rev-26 NVIDIA L4 receipts at `98ecdf47c2b3`) achieves **`Screening Tier 1`** (`15/15` Tier-1 PASS = `11/11` required + `4/4` stretch), sweeps **`17/17` (`100%`) dynamical probes PASS** (`25/26` runnable tasks PASS, `3/3` Law 1, `3/3` Law 2, `5/5` Law 3, `5/5` Law 4, `1/1` Law 5; `95.94 kJ`, **`0.00 kJ` wasted**, **`5.64 kJ/PASS`**, `readout-c79f36d7`) on Colab NVIDIA L4 `aligned-laws-v5`, **`10/10` (`100%`) PASS** on NVIDIA L4 `four-laws-adherence-v2` (`54.73 kJ`, -23.6% vs `unified-v18`), **`14/14` (`100%`) PASS** on NVIDIA L4 `r4-occam-ablation-v1`, **`3/3` PASS** on Tier-3 endurance (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`), and **`66/71` total PASS** on the promoted NVIDIA L4 `discriminator_stability` rev-26 leaderboard (**`65/70`** fixed full suite = **`92.9%`**, **`66/70`** non-blocked runnable = **`94.3%`**, **`106/107`** counted view requirements: `28/28` T1, `71/72` T2, `7/7` T3; `41/42` required, `24/27` active stretch + `1` A6000 `BLOCKED`, `1/1` diagnostic, `0` INCOMPLETE/TIMEOUT) — becoming the **first recipe in repository history to simultaneously PASS `global_minima_algebraic_net`, `global_minima_lp_polytope`, `cap_finite_sample_critic_memorization`, `ae_ddgan_bimodal_chain_v2`, and `cap_temporal_shock_and_cold_wakeup`**. On uncontended Colab NVIDIA L4 NVML benchmarks (`l4-unified-v19-energy-benchmark.json`, `gpu_util_before=[0,0]`, `contended=false`), `unified-v19` sets an all-time L4 `dcgan_r256` record at **`80.45 ms/step` median (`80.22 ms/step` mean) / `199.46 img/s` / `5.565 J/step` (`3.114 J/step` dynamic) / `769.77 MiB` / `8 B` total optimizer state (`0 B` critic state)** (-38.9% latency, -50.9% step energy, and -100% critic optimizer state vs `unified-v18`'s `131.66 ms/step / 11.342 J/step / 903.6 MiB / 89.25 MB`), `grid100` at **`2,594.3 J`** first-pass (step 750) / **`6,053.3 J`** sustained 5-check (step 1750, `prec=0.9813`), and `ring16_acquisition` at **`930.5 J`** first-pass (step 334) / **`4,086.8 J`** sustained 5-check (step 1467). Prior presets `get_recipe("unified_v18")` (`ff1aacf48df6`), `get_recipe("unified_v17")` (`0.16.x`, `63ffef5de68b`), `get_recipe("unified_v16")` (`0.15.0`), and `get_recipe("unified_v15")` remain explicitly available, with archived selections preserved byte-for-byte in `configs/forge/selections/history/` and `reports/forge/technique-evidence/manifest.json`. Forge screening calibration remains BLOCKED under `criteria-v1.json`, so `unified-v19` carries `default_adoption: false` and all remaining honest non-passes (`4` FAIL: `interp_img_patch_shift`, `bytegan_bigan_dictionary`, `fl_law4_cond_swap_deep_critic_v2`, `model_misgan_four_mode` + `1` expected L4 hardware `BLOCKED` `grid25_convergence_efficiency`) stay explicitly visible.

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
| [Law 5: Finite-Action Physical Work Efficiency](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) | ✅ Addressed | Zero-state 0-NS spatial Conv2d Frob-MP + cosine-tiered scalar bounce damping + single-backward `direction_blend` + batched attention `fwAD` & Sinkhorn (`unified-v19`: **`80.45 ms/step` / `199.46 img/s` / `5.565 J/step` / `769.77 MiB` / `8 B` total (`0 B` critic) state** on Colab NVIDIA L4 `r256`, `14/14` Occam L4, `17/17` AL5 probes PASS at `5.64 kJ/PASS`, `0` wall-time timeouts) |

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

- **Mechanism:** Zero-state 0-NS spatial Conv2d Frob-MP + cosine-tiered scalar bounce damping + single-backward `direction_blend` + batched attention `fwAD` & Sinkhorn (`unified-v19`: **`80.45 ms/step` / `199.46 img/s` / `5.565 J/step` / `769.77 MiB` / `8 B` total (`0 B` critic) state** on Colab NVIDIA L4 `r256`, `14/14` Occam L4, `17/17` AL5 probes PASS at `5.64 kJ/PASS`, `0` wall-time timeouts)
- **How it works:** In `unified-v19` (`particlegan/_unified_v19/{optimizer,penalty,critic,loss,charts,atomic,obs_metric,prior}.py`), ungrouped spatial `k > 1` Conv2d/ConvTranspose2d return to the 0-NS Frobenius-MP fast path (preserving `1x1 Conv2d == 2D Linear`), critic bounce EMA buffers (`89.25 MB` in `v18`) are replaced by zero-state cosine-tiered scalar whole-critic bounce damping (`0 B` critic state, `8 B` total), `direction_blend` uses single-backward `backward_with_protected`, attention `fwAD` probes and `(P_xy, P_xx)` Sinkhorn are batched, and settled Laguerre Sinkhorn / lazy generator probes / vectorized quota scans cut ops and GPU-CPU syncs. On uncontended Colab NVIDIA L4 (`l4-unified-v19-energy-benchmark.json`, `98ecdf47c2b3`, `gpu_util_before=[0,0]`, `contended=false`), `unified-v19` runs `dcgan_r256` at **`80.45 ms/step` median (`80.22 ms/step` mean) / `199.46 img/s` / `5.565 J/step` (`3.114 J/step` dynamic) / `769.77 MiB` / `8 B` optimizer state** (-38.9% latency, -50.9% step energy, and -100% critic state vs `unified-v18`; -12.7% latency and -13.9% step energy vs `unified-v17`'s `92.19 ms/step / 6.465 J/step`), `grid100` at **`2,594.3 J`** first-pass (step 750) / **`6,053.3 J`** sustained 5-check (step 1750, `prec=0.9813`), and `ring16_acquisition` at **`930.5 J`** first-pass / **`4,086.8 J`** sustained while holding **`14/14` (`100%`)** L4 Occam and **`17/17` (`100%`)** L4 `aligned-laws-v5` probes at `5.64 kJ/PASS` (`0.00 kJ` wasted).
- **Known limits:** Standalone `dcgan_performance_r256` inside `aligned-laws-v5` remains VRAM-budget-blocked (`24,576 MiB > 23,034 MiB`) on 24 GB NVIDIA L4 cards (covered separately by the uncontended NVML `dcgan_r256` benchmark in `l4-unified-v19-energy-benchmark.json`); RTX A6000 NVML energy measurements for `unified-v19` remain unmeasured separately from the matched Colab NVIDIA L4 cohort, and `grid25_convergence_efficiency` remains hardware-blocked on L4 (RTX A6000 NVML counter required).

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
| Optimizer | UnifiedV11EquilibratedOptimizer (optimizer_family="unified_v11_equil", zero momentum, smoothing 0.0061, BF16 channels-last conv training, direction_blend constraint geometry): dynamic-1e-38 Marchenko-Pastur scaling, fused Z=[X,Y] 5-step Quintic Tikhonov polar (FP32 for m<64, BF16 for 64<=m<=128, zero torch.linalg.svd/eigh/pinv), realized generator pushforward secant trust band, and closed-form 1x1/2x2 analytic non-ascent projection. |
| Learning rates and annealing | Strictly constant (`lr_floor=1.0`, `network_lr_floor=1.0`): global LR $0.014$, critic multiplier $1.5$, and prior multiplier $2.9$ (`prior_reg=0.02`). |
| Parameter-gradient clipping | None. Step equilibration operates through dynamic-$`10^{-38}`$ scale normalization, fused Quintic Tikhonov polar projection, and realized pushforward secant trust without hard parameter clipping. |
| Critic penalties and anchors | First-order Born-Infeld secant critic regularizer (`critic_formulation="unified_v11"`, `ebi_beta=12.0`, `reg_coeff=1.0`, `reg_kappa=1.0`, zero `torch.autograd.grad`) evaluated along endpoints and transport chords with zero-mean logit gauge and state-driven thermal settling. |
| Damping and update guards | Instance-bound checkpointed step record carrying shock-filtered transport EMA, conditional fiber bank sufficient statistics and 384-pair FIFO ring, worst-stratum operator-gated conditional cooling, thermal-safe precision gating, and per-group depth accounting; zero global state and zero step counters. |
| Training and sampling noise | No scheduled additive critic-input or generator-output training noise (`input_noise_std=0.0`, `output_noise_std=0.0`). Task-declared MoG intrinsic sigma is preserved. |
| Parameter averaging and serving | Generator EMA decay=$`0`$ and serve_average=$`0`$; all evaluations score live unaveraged weights. |

## Configuration differences

- Unified combines the four independently isolated GAN laws (T1 prior topology & coupling, T2 first-order secant critic, T3 RGDT macro-transport & causal isolation, T4 Nash equilibration & deep-architecture transport) plus Round-3's conditional fiber operator matching into one zero-SVD / zero-eigh / zero-pinv / zero-autograd.grad global recipe.
- All bank tensors, FIFO rings, low-discrepancy phases, and thermal scalars live exclusively on instance-bound state dicts and travel bit-for-bit across fresh-process checkpoint save/load with tamper rejection.
- Honest governance disclosure (AGENTS.md): tuning budget spans 11 hand-declared unified-v1..v11 candidate cards across Round 2-4 studies (no registered grid search). Forge calibration acceptance remains BLOCKED under configs/forge/calibration/criteria-v1.json (see reports/forge/studies/r3-calibration-holdout.md and reports/forge/calibration/r3-calibration-holdout.json). Remaining honest numerical failures on unified-v11 (staggered100 / staggered100_14k, grid100_res16_tanh, five_word_joint_hold, model_ddgan_bimodal_chain, model_ae_ddgan_gaussian_chain, interp_img_patch_shift, interp_saddle_barycentric) and 12 unimplemented Tier-4 stretch hosts remain explicitly visible. For a compact <900-LOC zero-Newton-Schulz fast core (55.50 ms/step on DCGAN r256), see the separate Minimal family (preset="minimal").
- One global trainer configuration supplies every displayed result across Tier 1-4; task-owned architectures, priors, initializations, budgets, and gates remain fixed.
- Promoted screening cohort & public default: `configs/forge/selections/family-current-v1.json` pins `unified-v19` on `discriminator_stability` rev 26 (`NVIDIA L4` across all 13 families, `default_adoption: false`; `98ecdf47c2b3`: **`Screening Tier 1`**, **65/70** fixed full-suite = **92.9%** / **66/71** total / **66/70** non-blocked runnable = **94.3%**, **106/107** counted view requirements = `28/28` T1 + `71/72` T2 + `7/7` T3, **15/15** Tier-1 PASS, **14/14** L4 Occam, **10/10** L4 `four-laws-adherence-v2` at `54.73 kJ`, **17/17** L4 `aligned-laws-v5` dynamical probes PASS at `95.94 kJ` / `0.00 kJ` wasted / `5.64 kJ/PASS` in `readout-c79f36d7`, first-ever passes on `global_minima_algebraic_net`, `global_minima_lp_polytope`, `cap_finite_sample_critic_memorization`, and `ae_ddgan_bimodal_chain_v2`, and **`80.45 ms/step` / `199.46 img/s` / `5.565 J/step` / `769.77 MiB` / `8 B` total (`0 B` critic) state** on uncontended Colab L4 `dcgan_r256` in `l4-unified-v19-energy-benchmark.json`), matching `DEFAULT_RECIPE = "unified_v19"` in `particlegan/recipes.py`. Prior rev-26 (`unified-v18` at `ff1aacf48df6`), rev-23 (`unified-v17` at `63ffef5de68b`), and rev-22 (`unified-v15` at `87a3d9c7f8f6`) selections are preserved byte-for-byte in `configs/forge/selections/history/` and `manifest.json`; explicit `get_recipe("unified_v18")` and `get_recipe("unified_v17")` retain earlier presets.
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
- [particlegan/_unified_v17/penalty.py](../../../particlegan/_unified_v17/penalty.py)
- [particlegan/_unified_v17/optimizer.py](../../../particlegan/_unified_v17/optimizer.py)
- [particlegan/_unified_v18/critic.py](../../../particlegan/_unified_v18/critic.py)
- [particlegan/_unified_v18/optimizer.py](../../../particlegan/_unified_v18/optimizer.py)
- [particlegan/_unified_v19/critic.py](../../../particlegan/_unified_v19/critic.py)
- [particlegan/_unified_v19/optimizer.py](../../../particlegan/_unified_v19/optimizer.py)
- [particlegan/_unified_v19/penalty.py](../../../particlegan/_unified_v19/penalty.py)
- [particlegan/_unified_v19/obs_metric.py](../../../particlegan/_unified_v19/obs_metric.py)
- [configs/forge/studies/unified-v15-disc-stab-rtx-study.json](../../../configs/forge/studies/unified-v15-disc-stab-rtx-study.json)
- [configs/forge/studies/unified-v17-aligned-laws-v5-rtx-final-study.json](../../../configs/forge/studies/unified-v17-aligned-laws-v5-rtx-final-study.json)
- [configs/forge/studies/unified-v17-aligned-laws-v4-rtx-study.json](../../../configs/forge/studies/unified-v17-aligned-laws-v4-rtx-study.json)
- [configs/forge/studies/unified-v17-rev23-l4.json](../../../configs/forge/studies/unified-v17-rev23-l4.json)
- [configs/forge/studies/unified-v18-rev26-l4.json](../../../configs/forge/studies/unified-v18-rev26-l4.json)
- [configs/forge/studies/unified-v19-rev26-l4.json](../../../configs/forge/studies/unified-v19-rev26-l4.json)
- [configs/forge/studies/unified-v19-aligned-laws-v5-l4.json](../../../configs/forge/studies/unified-v19-aligned-laws-v5-l4.json)
- [reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json](../studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json)
- [reports/forge/studies/rtx-a6000-unified-v16-energy-benchmark.json](../studies/rtx-a6000-unified-v16-energy-benchmark.json)
- [reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json](../studies/rtx-a6000-unified-v17-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v15-v16-v17-energy-benchmark.json](../studies/l4-unified-v15-v16-v17-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v18-energy-benchmark.json](../studies/l4-unified-v18-energy-benchmark.json)
- [reports/forge/studies/l4-unified-v19-energy-benchmark.json](../studies/l4-unified-v19-energy-benchmark.json)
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

<a name="cohort-cuda-09ccd56831f0"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [unified-v19](../../../configs/forge/ideas/unified-v19.json).

Recorded qualification: **tier 1**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `4235d858d4cb921bc6ce6b1cf66022956673e8b5ef74a6bd50a380f3ecd971db`. Candidate revision: `91679ec7df4129dda01728f4e5e82bce83c305e41349f68a9e78a9ab43878a7b`. Runtime cohort: `47b9c97e74aba51408e440ba7f83e4fa5fde1ea49d0bee0926f84a069566bdf2`.

[Frozen numerical evidence](../technique-evidence/3a497abdd39913e308bf2976d7c5790a438faa06aca8a26d5ec66ab9e4fadd31.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: current_measurement. Promote unified-v19 as the selected unified configuration following ordinary clean-commit discriminator_stability CUDA measurement on NVIDIA L4 (11/11 Tier 1 PASS; 66/71 executed tasks PASS; honest numerical failures: bytegan_bigan_dictionary, fl_law4_cond_swap_deep_critic_v2, interp_img_patch_shift, model_misgan_four_mode). Actual executed-policy qualification retains its exact source-bound proof; screening calibration remains BLOCKED under criteria-v1.json and this pin carries no calibrated default_adoption claim.

</details>

Complete current Tier 1 measurement in: discriminator_stability. PASS and FAIL are both measured outcomes; other cohorts retain their own required cells.

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | [5/5](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) | [11/11](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) | [2/2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) | [0/0](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4) | [18/18](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | — |
| [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [11/11](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | [27/28](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | [3/3](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | [0/0](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | [41/42](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [24/28](unified.md#cohort-cuda-09ccd56831f0-held) |
| [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison) | [4/4](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) | [11/11](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) | [1/1](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) | [0/0](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-4) | [16/16](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison) | — |
| [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | [4/4](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) | [11/11](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) | [1/1](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | [0/0](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4) | [16/16](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | — |
| [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage) | [4/4](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | [11/11](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | [0/0](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-3) | [0/0](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-4) | [15/15](unified.md#cohort-cuda-09ccd56831f0-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-09ccd56831f0-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_gan_multimodal](unified.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_ae_reconstruction](unified.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_hard](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [ddgan_bimodal_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | matches recorded run |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [global_minima_algebraic_net](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | matches recorded run |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | PASS | matches recorded run |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [clockfree_continuous](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3), [formulation_comparison](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3), [host_profile_transfer](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [cgan_overlapping_classes](unified.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |
| [ring16_bigan_continuous](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](unified.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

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
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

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
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_narrow_trust_kreiss](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_bn_conv_stability](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | FAIL | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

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
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |
| [fl_law2_dissip_codim1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [model_misgan_four_mode_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | PASS | matches recorded run |
| [fl_law4_narrow_trust_kreiss](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_bn_conv_stability](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | PASS | matches recorded run |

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
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | diagnostic | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | diagnostic | PASS | matches recorded run |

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
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | PASS | matches recorded run |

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
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |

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
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | PASS | matches recorded run |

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
| [two_player_balance_windows](unified.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cpu_update_overhead](unified.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [dcgan_performance_r64](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_b64](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_w128](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | required | PASS | matches recorded run |
| [model_ae_gan_multimodal](unified.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | required | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | required | PASS | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | required | PASS | matches recorded run |
| [model_ae_reconstruction](unified.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_curved_normal_dissipation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_pure_adversarial_rotation](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (41 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | required | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | required | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | required | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | required | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | required | FAIL | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | required | PASS | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](unified.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | required | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | required | PASS | matches recorded run |
| [ddgan_bimodal_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | required | PASS | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | required | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | required | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | required | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | required | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | required | PASS | matches recorded run |
| [fl_law5a_masked_obs_recovery](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | required | PASS | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | required | PASS | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [precision_gaussian_mxfp8](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [fl_law2_deriv_smooth_vit](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [fl_law5_energy_action_frontier](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cap_finite_sample_critic_memorization](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [global_minima_algebraic_net](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [precision_gaussian_fp32](unified.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32) | diagnostic | PASS | matches recorded run |
| [grid25_convergence_efficiency](unified.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | BLOCKED | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |
| [five_word_joint_hold_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | required | PASS | matches recorded run |
| [grid100_14k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | FAIL | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | PASS | matches recorded run |
| [cgan_overlapping_classes](unified.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [ring16_bigan_continuous](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | PASS | matches recorded run |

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
| [cap_encoder_posterior_odds](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |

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
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | PASS | matches recorded run |
| [bytegan_bigan_dictionary](unified.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | FAIL | matches recorded run |
| [interp_sparse_arc](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | PASS | matches recorded run |
| [fl_law1_aniso_unequal_modes](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | PASS | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | PASS | matches recorded run |
| [fl_law1_highd_rank_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [dcgan_performance_r256](unified.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | PASS | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | diagnostic | PASS | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | PASS | matches recorded run |
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | PASS | matches recorded run |
| [fl_law42_swap_deep_critic_16l](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | PASS | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | PASS | matches recorded run |
| [fl_law44_two_scale_stationary](unified.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | diagnostic | PASS | matches recorded run |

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
| [functional_trust_trajectory](unified.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [global_minima_algebraic_net](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | diagnostic | PASS | matches recorded run |
| [global_minima_lp_polytope](unified.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | diagnostic | PASS | matches recorded run |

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
| [grid25_energy_to_quality](unified.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | PASS | matches recorded run |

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
| [matched_hex_codebook_noise](unified.md#cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [model_misgan_four_mode](unified.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | FAIL | matches recorded run |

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
| [mixed_derivative_r1r2](unified.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [operator_parity_residual_rmsnorm_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_paired_arc](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_paired_scale_critic](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [cap_pareto_conflict](unified.md#cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [interp_sparse_arc](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | PASS | matches recorded run |
| [interp_img_patch_shift](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](unified.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | PASS | matches recorded run |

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
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | PASS | matches recorded run |
| [img_stripes2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | PASS | matches recorded run |
| [vector_spiral](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](unified.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](unified.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | PASS | matches recorded run |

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
| [gaussian1d_smoke_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | diagnostic | PASS | matches recorded run |
| [vector_unequal_width](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | diagnostic | PASS | matches recorded run |
| [vector_unequal_mass_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | diagnostic | PASS | matches recorded run |
| [img_bars4](unified.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | PASS | matches recorded run |
| [five_word_joint_smoke_1800s](unified.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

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
| [rotated_critic_mode_recovery](unified.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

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
| [t3_iso_scale_mass_8x](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](unified.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | PASS | matches recorded run |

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
| [clockfree_audit_measurement_v1](unified.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](unified.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | PASS | matches recorded run |
| [grid100_res16_tanh](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | PASS | matches recorded run |
| [grid100_res16_scaled_tanh_v2](unified.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | PASS | matches recorded run |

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
| [nash_overpowered_critic_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](unified.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | PASS | matches recorded run |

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
| [model_vae_hard](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | diagnostic | PASS | matches recorded run |
| [model_vae_categorical](unified.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | diagnostic | PASS | matches recorded run |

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

**ae_ddgan_bimodal_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.917422 | <= 2.6 | PASS |
| final_covariance_eigen_min | 0.874626 | >= 0.3 | PASS |
| final_hq | 0.946777 | >= 0.9 | PASS |
| final_local_covariance_max | 1.44678 | <= 2.05 | PASS |
| final_local_covariance_min | 0.835213 | >= 0.3 | PASS |
| final_local_mean_sigma | 0.27561 | <= 1.5 | PASS |
| final_mode_mass_tv | 0.027832 | <= 0.1 | PASS |
| final_normalized_mean | 0.0951301 | <= 0.25 | PASS |
| final_projection_cdf | 0.0586493 | <= 0.32 | PASS |
| paired_nmse | 0.0458047 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 43.1414 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.246808 | <= 0.25 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.94596 | <= 4.5 | PASS |
| t1_q0_covariance_eigen_min | 0.934063 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.281686 | <= 1.5 | PASS |
| t1_q0_projection_cdf | 0.119999 | <= 0.75 | PASS |
| t1_q1_covariance_eigen_max | 2.25847 | <= 4.5 | PASS |
| t1_q1_covariance_eigen_min | 0.878657 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.145436 | <= 1.5 | PASS |
| t1_q1_projection_cdf | 0.0849415 | <= 0.75 | PASS |
| t2_q0_covariance_eigen_max | 0.995683 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.826582 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0525512 | <= 0.7 | PASS |
| t2_q0_projection_cdf | 0.077751 | <= 0.28 | PASS |
| t2_q1_covariance_eigen_max | 0.987404 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.843197 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.0809402 | <= 0.7 | PASS |
| t2_q1_projection_cdf | 0.0628913 | <= 0.28 | PASS |
| t3_q0_covariance_eigen_max | 0.97829 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.90906 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0764113 | <= 0.5 | PASS |
| t3_q0_projection_cdf | 0.0422005 | <= 0.22 | PASS |
| t3_q1_covariance_eigen_max | 0.99936 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.862963 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.121605 | <= 0.5 | PASS |
| t3_q1_projection_cdf | 0.0653356 | <= 0.22 | PASS |
| t4_q0_covariance_eigen_max | 1.03323 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.987299 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.011253 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0173656 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01467 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.950177 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0397715 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0347674 | <= 0.12 | PASS |

Recorded terminal passing observations: **1**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/1c34106a0fce4972a9e95121240b4ef2.json)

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

**ae_ddgan_gaussian_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.95163 | <= 1.4 | PASS |
| final_covariance_eigen_min | 0.880314 | >= 0.65 | PASS |
| final_normalized_mean | 0.120973 | <= 0.45 | PASS |
| final_projection_cdf | 0.0626458 | <= 0.2 | PASS |
| paired_nmse | 0.0508797 | <= 0.1 | PASS |
| paired_reverse_steps | 4 | == 4 | PASS |
| paired_shuffled_gain | 38.5342 | >= 3 | PASS |
| paired_worst_axis_nrmse | 0.226897 | <= 0.25 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.58821 | <= 1.8 | PASS |
| t1_q0_covariance_eigen_min | 0.85699 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.518069 | <= 0.65 | PASS |
| t1_q0_projection_cdf | 0.224704 | <= 0.26 | PASS |
| t1_q1_covariance_eigen_max | 0.910538 | <= 1.8 | PASS |
| t1_q1_covariance_eigen_min | 0.847554 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.235258 | <= 0.65 | PASS |
| t1_q1_projection_cdf | 0.121515 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.932478 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.754793 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.0955278 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.0539042 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.868507 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.772762 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.0671413 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.0542545 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 0.975354 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.913225 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0424175 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0325054 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 0.988959 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.945017 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0353144 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0265988 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.03534 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.990942 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0248769 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0206959 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.01726 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.952038 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0256427 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0250229 | <= 0.12 | PASS |

Recorded terminal passing observations: **2**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/7115fe8e1a2e42149935b1d5a28fbf8f.json)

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed bn_dcgan_rgb32_b256_diagnostic quality (3/3 terminal checks); B=256 latency telemetry 66.70ms (ref <= 38ms, status=telemetry_above_reference)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_coverage | 1 |
| class_entropy_norm | 0.948647 |
| class_mass_tv | 0.204102 |
| completed_updates | 1200 |
| critic_accuracy | 0.482422 |
| critic_fake_mean | 0.312184 |
| critic_logit_std | 0.131752 |
| critic_margin | -0.0805634 |
| critic_pair_acc | 0.332031 |
| critic_real_mean | 0.23162 |
| cuda_latency_enforced | False |
| cuda_latency_gate_status | telemetry_above_reference |
| data_pooled8_med_nn_ratio | 0.591383 |
| feature_fid | 46.04 |
| finite_fraction | 1 |
| images_per_second | 3827.22 |
| measured_updates | 1192 |
| min_class_mass | 0.0302734 |
| pixel_diversity_ratio | 0.983217 |
| runtime_device_type | cuda |
| sample_count | 1024 |
| spectral_l1 | 0.038288 |
| step | 1200 |
| update_ms_median | 66.7035 |
| update_ms_p95 | 69.3038 |

[Compact metrics and receipt provenance](../technique-receipts/d37fb05e150541339d5c366166a9e5d0.json)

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed bytegan_bigan_dictionary thresholds: recon_valid_exact_bytes == 256

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| encoder_cycle_match_bytes | 256 |
| encoder_nearest_dist_mean | 0.146767 |
| encoder_particle_bijection_bytes | 256 |
| final_min_margin | 0.567555 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1.01172 |
| mass_tv | 0 |
| max_bit_error | 0.157601 |
| mean_abs_bit | 0.997433 |
| min_bit_margin | 0.842399 |
| min_margin | -0.00390625 |
| orphan_count | 0 |
| recon_max_bit_error | 0.226449 |
| recon_rms_bit_error | 0.0518934 |
| recon_sign_exact_bytes | 256 |
| recon_valid_exact_bytes | 256 |
| rms_bit_error | 0.0315211 |
| step | 6000 |
| suffix_min_margin | -0.00390625 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/43d971e21f32478bab9c002fce1d1642.json)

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

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| final_min_margin | 0.644141 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1.07031 |
| mass_tv | 0 |
| max_bit_error | 0.171216 |
| mean_abs_bit | 0.998045 |
| min_bit_margin | 0.828784 |
| min_margin | 0.595602 |
| orphan_count | 0 |
| rms_bit_error | 0.0427031 |
| step | 4000 |
| suffix_min_margin | 0.595602 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/149715ed7ece413baf10da2afc1a432e.json)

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

**cap_curved_normal_dissipation: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_curved_normal_dissipation gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.00692619 |
| critic_normal_grad_med | 0.147612 |
| critic_whitened_slope_med | 0.15547 |
| critic_whitened_slope_p99 | 0.201774 |
| eq_normal_grad_decay | 0.0474805 |
| final_min_margin | 0.0666667 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| min_margin | 0.0666667 |
| normal_harmonic_ptp | 0.0161258 |
| normal_rms_tail | 0.0212994 |
| step | 1000 |
| suffix_min_margin | 0.0666667 |

[Compact metrics and receipt provenance](../technique-receipts/a5c4259e6a14480f8afcf3651079a4f2.json)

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

Used by: [encoder_posterior_odds / Tier 1](unified.md#cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1).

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

**cap_finite_sample_critic_memorization: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_finite_sample_critic_memorization gates (3/3 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| arm_a_acc_gap | -0.0273438 |
| arm_a_acc_train_gt_fake | 0.523438 |
| arm_a_class_coverage | 1 |
| arm_a_class_mass_tv | 0.173047 |
| arm_a_critic_slope_med | 0.0167523 |
| arm_a_feature_fid | 33.1675 |
| arm_a_nn_gen_ratio | 0.997527 |
| arm_a_pixel_diversity_ratio | 0.9768 |
| arm_a_r_v | -0.155781 |
| arm_a_spectral_l1 | 0.0359781 |
| arm_a_test_recall_dist | 10.6497 |
| arm_a_train_fake_margin | 0.00343932 |
| arm_a_train_test_gap | -0.00254493 |
| arm_b_acc_gap | 0.03125 |
| arm_b_acc_train_gt_fake | 0.832031 |
| arm_b_class_coverage | 1 |
| arm_b_class_mass_tv | 0.250977 |
| arm_b_critic_slope_med | 0.99908 |
| arm_b_feature_fid | 44.033 |
| arm_b_nn_gen_ratio | 0.959489 |
| arm_b_pixel_diversity_ratio | 0.976038 |
| arm_b_r_v | 0.181017 |
| arm_b_spectral_l1 | 0.0302588 |
| arm_b_test_recall_dist | 11.1254 |
| arm_b_train_fake_margin | 0.308602 |
| arm_b_train_test_gap | 0.0558621 |
| arm_c_acc_gap | 0.0117188 |
| arm_c_acc_train_gt_fake | 0.589844 |
| arm_c_class_coverage | 1 |
| arm_c_class_mass_tv | 0.158594 |
| arm_c_critic_slope_med | 0.0177635 |
| arm_c_feature_fid | 34.9831 |
| arm_c_nn_gen_ratio | 0.969953 |
| arm_c_pixel_diversity_ratio | 0.968424 |
| arm_c_r_v | 0.305363 |
| arm_c_spectral_l1 | 0.0379976 |
| arm_c_test_recall_dist | 10.6002 |
| arm_c_train_fake_margin | 0.00957695 |
| arm_c_train_test_gap | 0.00489566 |
| data_pooled8_med_nn_ratio | 0.591383 |
| data_spatial_contrast_confidence | 0 |
| final_min_margin | 0.111111 |
| finite_fraction | 1 |
| min_margin | 0 |
| step | 1600 |
| suffix_min_margin | 0 |

[Compact metrics and receipt provenance](../technique-receipts/44e4c4a6af9942749c3bb50d3a8bf178.json)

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

<a name="cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1).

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

Used by: [pareto_conflict / Tier 1](unified.md#cohort-cuda-09ccd56831f0-pareto_conflict-tier-1).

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

**cap_pure_adversarial_rotation: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_pure_adversarial_rotation gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.00449717 |
| final_min_margin | 0.624629 |
| finite_fraction | 1 |
| live_mean_err | 0.00909233 |
| live_std_ratio_err | 0.0485529 |
| min_margin | 0.187601 |
| rot_final_theta_err | 0.10682 |
| rot_radius_ratio | 0.0518243 |
| rot_tail_ptp | 0.0563057 |
| step | 800 |
| suffix_min_margin | 0.187601 |

[Compact metrics and receipt provenance](../technique-receipts/07b04562168842a492de2de25c4d17d5.json)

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

**cap_temporal_shock_and_cold_wakeup: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cap_temporal_shock_and_cold_wakeup gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.0868566 |
| finite_fraction | 1 |
| min_margin | 0.027114 |
| shock_hq | 0.996094 |
| shock_modes | 4 |
| shock_var_ratio_err | 0.0138109 |
| step | 1000 |
| suffix_min_margin | 0.027114 |
| wakeup_excursion_ratio | 1.00288 |
| wakeup_hq | 0.923828 |
| wakeup_modes | 4 |

[Compact metrics and receipt provenance](../technique-receipts/5def169704ec4723bff1738c58de7ec2.json)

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

**cgan_overlapping_classes: PASS**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed cgan_overlapping_classes gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| class_mass_tv | 0.015625 |
| classes_covered | 4 |
| final_min_margin | 0.257922 |
| max_cov_eig_ratio | 1.11312 |
| mean_center_err | 0.0260366 |
| min_cov_eig_ratio | 0.831527 |
| min_margin | 0.155928 |
| overlap_density_ratio | 0.840307 |
| step | 3000 |
| suffix_min_margin | 0.155928 |

[Compact metrics and receipt provenance](../technique-receipts/8f378f31528a4208a7fefaa43e20690f.json)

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

Used by: [clockfree_continuous / Tier 1](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/f93f1e364d6141a8828bd0731016075c.json)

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

Used by: [cpu_step_resources / Tier 1](unified.md#cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1).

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

**dcgan_performance_b64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](unified.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](unified.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 0.992795 | <= 2.6 | PASS |
| final_covariance_eigen_min | 0.910899 | >= 0.3 | PASS |
| final_hq | 0.951172 | >= 0.9 | PASS |
| final_local_covariance_max | 1.43545 | <= 2.05 | PASS |
| final_local_covariance_min | 0.932034 | >= 0.3 | PASS |
| final_local_mean_sigma | 0.42742 | <= 1.5 | PASS |
| final_mode_mass_tv | 0.00341797 | <= 0.1 | PASS |
| final_normalized_mean | 0.0865082 | <= 0.25 | PASS |
| final_projection_cdf | 0.0745471 | <= 0.32 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 3.49302 | <= 4.5 | PASS |
| t1_q0_covariance_eigen_min | 0.926721 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.453348 | <= 1.5 | PASS |
| t1_q0_projection_cdf | 0.116874 | <= 0.75 | PASS |
| t1_q1_covariance_eigen_max | 2.78684 | <= 4.5 | PASS |
| t1_q1_covariance_eigen_min | 0.973936 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.936454 | <= 1.5 | PASS |
| t1_q1_projection_cdf | 0.353728 | <= 0.75 | PASS |
| t2_q0_covariance_eigen_max | 0.954586 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.785302 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.194073 | <= 0.7 | PASS |
| t2_q0_projection_cdf | 0.0936465 | <= 0.28 | PASS |
| t2_q1_covariance_eigen_max | 0.877246 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.73913 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.146271 | <= 0.7 | PASS |
| t2_q1_projection_cdf | 0.0962595 | <= 0.28 | PASS |
| t3_q0_covariance_eigen_max | 1.06417 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.953895 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0355749 | <= 0.5 | PASS |
| t3_q0_projection_cdf | 0.0294568 | <= 0.22 | PASS |
| t3_q1_covariance_eigen_max | 1.00427 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.930042 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0658398 | <= 0.5 | PASS |
| t3_q1_projection_cdf | 0.0403055 | <= 0.22 | PASS |
| t4_q0_covariance_eigen_max | 1.03903 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.996912 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0457624 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0302331 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.02295 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.951613 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0214512 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0282574 | <= 0.12 | PASS |

Recorded terminal passing observations: **12**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/0b3b224cb6044da780f61bafb02c02ea.json)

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

**ddgan_gaussian_chain_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| final_covariance_eigen_max | 1.14158 | <= 1.4 | PASS |
| final_covariance_eigen_min | 1.00405 | >= 0.65 | PASS |
| final_normalized_mean | 0.0870685 | <= 0.25 | PASS |
| final_projection_cdf | 0.0585801 | <= 0.12 | PASS |
| panel_count | 8 | == 8 | PASS |
| samples_per_panel | 2048 | >= 2048 | PASS |
| t1_q0_covariance_eigen_max | 1.24903 | <= 1.4 | PASS |
| t1_q0_covariance_eigen_min | 1.08294 | >= 0.4 | PASS |
| t1_q0_normalized_mean | 0.264494 | <= 0.45 | PASS |
| t1_q0_projection_cdf | 0.109133 | <= 0.26 | PASS |
| t1_q1_covariance_eigen_max | 1.09896 | <= 1.4 | PASS |
| t1_q1_covariance_eigen_min | 0.848196 | >= 0.4 | PASS |
| t1_q1_normalized_mean | 0.128945 | <= 0.45 | PASS |
| t1_q1_projection_cdf | 0.053539 | <= 0.26 | PASS |
| t2_q0_covariance_eigen_max | 0.939973 | <= 1.4 | PASS |
| t2_q0_covariance_eigen_min | 0.830458 | >= 0.6 | PASS |
| t2_q0_normalized_mean | 0.13948 | <= 0.35 | PASS |
| t2_q0_projection_cdf | 0.080815 | <= 0.2 | PASS |
| t2_q1_covariance_eigen_max | 0.977587 | <= 1.4 | PASS |
| t2_q1_covariance_eigen_min | 0.842376 | >= 0.6 | PASS |
| t2_q1_normalized_mean | 0.0602447 | <= 0.35 | PASS |
| t2_q1_projection_cdf | 0.046165 | <= 0.2 | PASS |
| t3_q0_covariance_eigen_max | 1.03437 | <= 1.4 | PASS |
| t3_q0_covariance_eigen_min | 0.936081 | >= 0.65 | PASS |
| t3_q0_normalized_mean | 0.0643473 | <= 0.25 | PASS |
| t3_q0_projection_cdf | 0.0392556 | <= 0.12 | PASS |
| t3_q1_covariance_eigen_max | 1.0978 | <= 1.4 | PASS |
| t3_q1_covariance_eigen_min | 0.942 | >= 0.65 | PASS |
| t3_q1_normalized_mean | 0.0233829 | <= 0.25 | PASS |
| t3_q1_projection_cdf | 0.0237673 | <= 0.12 | PASS |
| t4_q0_covariance_eigen_max | 1.0394 | <= 1.4 | PASS |
| t4_q0_covariance_eigen_min | 0.997254 | >= 0.65 | PASS |
| t4_q0_normalized_mean | 0.0112827 | <= 0.25 | PASS |
| t4_q0_projection_cdf | 0.0202259 | <= 0.12 | PASS |
| t4_q1_covariance_eigen_max | 1.02138 | <= 1.4 | PASS |
| t4_q1_covariance_eigen_min | 0.956999 | >= 0.65 | PASS |
| t4_q1_normalized_mean | 0.0173661 | <= 0.25 | PASS |
| t4_q1_projection_cdf | 0.0218259 | <= 0.12 | PASS |

Recorded terminal passing observations: **3**; required: 1.

[Compact metrics and receipt provenance](../technique-receipts/5ad2fe918a1c45549b6329eb2b719708.json)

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

Used by: [discriminator_stability / Tier 3](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 4834 |
| mass_apple | 0.194336 |
| mass_berry | 0.21582 |
| mass_grape | 0.193359 |
| mass_lemon | 0.205078 |
| mass_melon | 0.191406 |
| mass_tv | 0.0208984 |
| minimum_reconstruction_token_probability | 0.999837 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 2.08784e-05 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 4834 |

[Compact metrics and receipt provenance](../technique-receipts/12923460f7344b469417aabf2900371b.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| completed_steps | 20001 |
| mass_apple | 0.198242 |
| mass_berry | 0.1875 |
| mass_grape | 0.208008 |
| mass_lemon | 0.195312 |
| mass_melon | 0.210938 |
| mass_tv | 0.0189453 |
| minimum_reconstruction_token_probability | 0.999984 |
| modes | 5 |
| output_noise_added | 0 |
| policy_latent_perturbation | 0 |
| quality_fraction | 1 |
| reconstruction_exact | 1 |
| reconstruction_nll | 6.90623e-06 |
| sample_count | 1024 |
| served_averaged | 0 |
| step | 20001 |

[Compact metrics and receipt provenance](../technique-receipts/5be13153619b49058b702d75a1315748.json)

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

**fl_law1_aniso_unequal_modes: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law1_aniso_unequal_modes gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.157801 |
| finite_fraction | 1 |
| mass_tv | 0.0209961 |
| max_cov_eig_ratio | 1.28392 |
| mean_aspect_ratio | 9.70786 |
| min_cov_eig_ratio | 0.580134 |
| min_margin | 0.157801 |
| mode_recall | 1 |
| modes | 8 |
| precision | 0.984131 |
| step | 1500 |
| suffix_min_margin | 0.157801 |

[Compact metrics and receipt provenance](../technique-receipts/d6e5e31244344bedb4237187a9214000.json)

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

**fl_law1_chart_smooth_and_atomic: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law1_highd_rank_d32_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law1_highd_rank_d32_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.772645 |
| core_eig_max | 2.01305 |
| core_eig_min | 0.528538 |
| final_min_margin | 0.151003 |
| finite_fraction | 1 |
| mass_tv | 0.0133789 |
| min_margin | 0.148323 |
| modes | 5 |
| orphan_recall | 1.08439 |
| precision | 0.978353 |
| step | 1400 |
| suffix_min_margin | 0.148323 |

[Compact metrics and receipt provenance](../technique-receipts/5021257bc4a949bd92a4eebfe4cc1884.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| atom_recall | 1 |
| captured_atoms | 64 |
| final_min_margin | 0.0416667 |
| finite_fraction | 1 |
| mass_tv | 0.075092 |
| min_margin | 0.0319935 |
| outlier_rate | 0 |
| rms_nearest_dist | 0.0491639 |
| step | 1600 |
| suffix_min_margin | 0.0319935 |

[Compact metrics and receipt provenance](../technique-receipts/9936ceaa8943446a8913b9bd5dc1968c.json)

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

**fl_law2_deriv_gn_vit_sprites_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law2_deriv_smooth_vit: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_deriv_smooth_vit gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_logit_gauge_abs | 0.325711 |
| critic_whitened_slope_med | 0.155268 |
| critic_whitened_slope_p99 | 0.287789 |
| final_min_margin | 0.105492 |
| finite_fraction | 1 |
| mass_tv | 0.0761719 |
| min_margin | 0.102335 |
| mode_coverage | 0.75 |
| penalty_grad_cos_ror | 0.994943 |
| sprite_hq | 0.773438 |
| step | 600 |
| suffix_min_margin | 0.102335 |
| template_rmse | 0.104725 |

[Compact metrics and receipt provenance](../technique-receipts/0606c370c209495bbcb1724f3b36d0c8.json)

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

**fl_law2_dissip_codim1_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law2_groupnorm_and_vit_sprites_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law2_groupnorm_and_vit_sprites_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_grad_finite | 1 |
| critic_grad_max | 0.686339 |
| critic_grad_med | 0.524606 |
| final_min_margin | 0.176471 |
| finite_fraction | 1 |
| mass_tv | 0.0273438 |
| mean_step_ms | 126.881 |
| min_margin | 0.176471 |
| mode_coverage | 1 |
| modes | 4 |
| sprite_hq | 1 |
| step | 1600 |
| suffix_min_margin | 0.176471 |
| template_rmse | 0.0927642 |

[Compact metrics and receipt provenance](../technique-receipts/6723d19f947842aca4e7d228c5dc1f1d.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| angular_tv | 0.0507812 |
| final_min_margin | 0.0666667 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| manifold_mae | 0.0160616 |
| min_margin | 0.0666667 |
| normal_grad_max | 0.0819711 |
| normal_grad_norm | 0.0322641 |
| normal_orbit_ptp | 0.0106308 |
| normal_orbit_r_tail | 0.00229539 |
| step | 1200 |
| suffix_min_margin | 0.0666667 |

[Compact metrics and receipt provenance](../technique-receipts/66fad0f8c96f42ca9db57c9b2b163fde.json)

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

**fl_law3_bigan_continuous_inv: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law3_cond_fiber_tail: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

**fl_law3_highd_orphan_d32_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law3_highd_orphan_d32_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| canon_plane_eig_min | 0.736472 |
| core_eig_max | 1.86157 |
| core_eig_min | 0.5484 |
| final_min_margin | 0.15828 |
| finite_fraction | 1 |
| mass_tv | 0.0158919 |
| min_margin | 0.15828 |
| modes | 5 |
| orphan_recall | 1.07015 |
| precision | 0.984538 |
| step | 1200 |
| suffix_min_margin | 0.15828 |

[Compact metrics and receipt provenance](../technique-receipts/6d56329bfc30406893632afb9a162a0a.json)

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

**fl_law3_metric_intrinsic_d64_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law3_metric_orphan_d32_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law3_obs_indep_mask_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law41_trust_rare1pct_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law41_trust_rare1pct_tanh gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_ood_disp_ratio | 1.71865 |
| diag_realized_step_max | 0.0168119 |
| final_min_margin | 0.175322 |
| finite_fraction | 1 |
| mass_tv | 0.00983399 |
| min_margin | 0.174316 |
| modes | 5 |
| precision | 0.999023 |
| rare_mode_recall | 1.14746 |
| step | 800 |
| suffix_min_margin | 0.174316 |

[Compact metrics and receipt provenance](../technique-receipts/de5c8b9e438749c1bf016361bb5731f0.json)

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

**fl_law42_deep_resbn_and_conv1x1_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law42_deep_resbn_and_conv1x1_v2 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv1x1_sw1 | 0.0335836 |
| conv1x1_sw1_abs_diff | 0.00168507 |
| conv1x1_sw1_ratio | 1.05283 |
| diag_d_max_s1 | 1.22366 |
| diag_s_therm | 1 |
| diag_stiff_gate_mean | 0 |
| final_min_margin | 0.480556 |
| finite_fraction | 1 |
| min_margin | 0.194466 |
| step | 500 |
| suffix_min_margin | 0.194466 |
| sw1 | 0.0318985 |
| var_ratio | 0.870139 |
| var_ratio_err | 0.129861 |

[Compact metrics and receipt provenance](../technique-receipts/761b60a6cfa74eddb41d7c19f62bdd20.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_critic_r_stable | 1.01275 |
| diag_valley_sep | 0.388672 |
| final_min_margin | 0.175896 |
| finite_fraction | 1 |
| hq | 0.999512 |
| mass_tv | 0.0129395 |
| min_margin | 0.175034 |
| modes | 8 |
| step | 800 |
| suffix_min_margin | 0.175034 |
| valley_fraction | 0 |

[Compact metrics and receipt provenance](../technique-receipts/64a6b2d3cc0d49059667a13c9a8e2dcc.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| diag_scale_sw1_abs_diff | 0.0127524 |
| final_min_margin | 0.148323 |
| finite_fraction | 1 |
| high_hq | 0.976074 |
| high_mass_tv | 0.0219727 |
| high_modes | 4 |
| high_sw1 | 0.0530541 |
| low_hq | 0.990723 |
| low_mass_tv | 0.0112305 |
| low_modes | 4 |
| low_sw1 | 0.0403017 |
| min_margin | 0.137408 |
| step | 800 |
| suffix_min_margin | 0.137408 |

[Compact metrics and receipt provenance](../technique-receipts/e0525353a6dc4c63a6f4b8b594691492.json)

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law4_cond_scale_shock_and_nvfp4: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law4_cond_swap_deep_critic_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed fl_law4_cond_swap_deep_critic_v2 thresholds: peak_critic_valley_auc >= 0.85

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_valley_auc | 0.364471 |
| final_min_margin | -0.145616 |
| finite_fraction | 1 |
| hq | 0.998535 |
| mass_tv | 0.0217285 |
| min_margin | -0.145616 |
| modes | 8 |
| peak_critic_valley_auc | 0.726227 |
| step | 800 |
| suffix_min_margin | -0.145616 |
| valley_fraction | 0 |

[Compact metrics and receipt provenance](../technique-receipts/968473a14e134ce3b2d9c9f42aa802ab.json)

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

**fl_law4_cond_swap_deep_critic_v3: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

**fl_law4_narrow_trust_kreiss: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `exact`, [readout-c79f36d7746376f5c6859dca](../records/readout-c79f36d7746376f5c6859dca.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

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

**fl_law5_energy_action_frontier: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5_energy_action_frontier gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| conv_opt_state_bytes_per_param | 0 |
| final_min_margin | 0.104872 |
| finite_fraction | 1 |
| first_pass_step_fraction | 0.125 |
| hq | 0.994385 |
| mass_tv | 0.0313965 |
| min_margin | 0.100532 |
| modes | 25 |
| step | 1000 |
| suffix_min_margin | 0.100532 |

[Compact metrics and receipt provenance](../technique-receipts/6dc509044c4543048d504d0f7b9c7423.json)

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

**fl_law5a_masked_obs_recovery: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5a_masked_obs_recovery gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.168428 |
| finite_fraction | 1 |
| hq | 0.993164 |
| mass_tv | 0.0375977 |
| min_margin | 0.0409007 |
| modes | 4 |
| off_plane_rms | 0.0170417 |
| step | 1200 |
| suffix_min_margin | 0.0409007 |
| var_ratio_err | 0.00443321 |

[Compact metrics and receipt provenance](../technique-receipts/64e1518c2122490e9c5d507aa2fe00c9.json)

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

**fl_law5b_intrinsic_subspace_d64: PASS**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed fl_law5b_intrinsic_subspace_d64 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | 0.142004 |
| finite_fraction | 1 |
| intrinsic_hq | 0.970703 |
| intrinsic_sw1 | 0.100141 |
| mass_tv | 0.0390625 |
| min_margin | 0.139706 |
| modes | 4 |
| nuisance_rms_ratio | 0.958678 |
| step | 1000 |
| suffix_min_margin | 0.139706 |

[Compact metrics and receipt provenance](../technique-receipts/14b220346d174d3fa23ef0d0bac352cb.json)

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

Used by: [functional_trust_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1).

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

**gaussian1d_smoke_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0222154 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0192646 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.02023 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/8ca4fe0a97164e58af2581fb60ccb04c.json)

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

**global_minima_algebraic_net: PASS**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed global_minima_algebraic_net gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| add_rms_err | 0.0011351 |
| algebraic_p99_err | 0.134409 |
| algebraic_rms_err | 0.020169 |
| final_min_margin | 0.253284 |
| finite_fraction | 1 |
| input_cov_err | 0.150836 |
| input_mean_err | 0.0313665 |
| input_sw1 | 0.0644087 |
| inter_rms_err | 0.0162138 |
| min_margin | 0.103734 |
| quadrant_mass_tv | 0.0310059 |
| step | 3000 |
| suffix_min_margin | 0.103734 |
| symdiff_rms_err | 0.0329453 |
| union_rms_err | 0.0166608 |

[Compact metrics and receipt provenance](../technique-receipts/5af8dcbcbcc14b94883ed7dc5ed3a16c.json)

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

**global_minima_lp_polytope: PASS**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed global_minima_lp_polytope gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| cost_angle_ks | 0.0390685 |
| cost_norm_rms_err | 0.015954 |
| final_min_margin | 0.242746 |
| finite_fraction | 1 |
| lp_abs_opt_gap_mean | 0.0138338 |
| lp_feas_violation_mean | 0.0093259 |
| lp_feas_violation_p95 | 0.0378706 |
| lp_vertex_rms_err | 0.113588 |
| min_margin | 0.16596 |
| step | 3000 |
| suffix_min_margin | 0.16596 |
| vertex_mass_tv | 0.0672261 |
| vertices_covered | 6 |

[Compact metrics and receipt provenance](../technique-receipts/40eceef4c86344bb9e08e04eef400e6d.json)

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

**grid100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0117346 |
| accuracy_pass | True |
| accuracy_score | 0.344995 |
| all_finite | True |
| center_max_sigma | 0.198335 |
| center_rms_sigma | 0.110642 |
| cov_frob_rms | 0.062386 |
| cov_trace_bias | -0.0117346 |
| frozen_pass | True |
| mass_tv | 0.03738 |
| n | 100000 |
| passed | True |
| precision | 0.98085 |
| precision_gap | 0.008041 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00345702 |
| valid_n | 100000 |
| within_radius_n | 98085 |

[Compact metrics and receipt provenance](../technique-receipts/cc8e13cee22149048da1866809a2a7cf.json)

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

Used by: [clockfree_continuous / Tier 3](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.00998534 |
| accuracy_pass | True |
| accuracy_score | 0.353002 |
| all_finite | True |
| center_max_sigma | 0.241253 |
| center_rms_sigma | 0.118612 |
| cov_frob_rms | 0.057783 |
| cov_trace_bias | -0.00998534 |
| frozen_pass | True |
| mass_tv | 0.03664 |
| n | 100000 |
| passed | True |
| precision | 0.9877 |
| precision_gap | 0.001191 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00433701 |
| valid_n | 100000 |
| within_radius_n | 98770 |

[Compact metrics and receipt provenance](../technique-receipts/7b4f573c7320421eac3e468944d44f9b.json)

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

**grid100_mlp16_10k: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.024229 |
| accuracy_pass | True |
| accuracy_score | 0.364838 |
| all_finite | True |
| center_max_sigma | 0.17631 |
| center_rms_sigma | 0.0590511 |
| cov_frob_rms | 0.108823 |
| cov_trace_bias | -0.024229 |
| frozen_pass | True |
| mass_tv | 0.04049 |
| n | 100000 |
| passed | True |
| precision | 0.97736 |
| precision_gap | 0.011531 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00987892 |
| valid_n | 100000 |
| within_radius_n | 97736 |

[Compact metrics and receipt provenance](../technique-receipts/dcea98e3b0094b8cb49256cfb9728d0f.json)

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

**grid100_res16_scaled_tanh_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0445352 |
| accuracy_pass | True |
| accuracy_score | 0.439145 |
| all_finite | True |
| center_max_sigma | 0.158243 |
| center_rms_sigma | 0.0749481 |
| cov_frob_rms | 0.111318 |
| cov_trace_bias | -0.0445352 |
| frozen_pass | True |
| mass_tv | 0.03181 |
| n | 100000 |
| passed | True |
| precision | 0.99341 |
| precision_gap | 0.004519 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0162529 |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 99341 |

[Compact metrics and receipt provenance](../technique-receipts/8361c245442243a499c5e7432333b36b.json)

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

**grid100_res16_tanh: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0451951 |
| accuracy_pass | True |
| accuracy_score | 0.469537 |
| all_finite | True |
| center_max_sigma | 0.188677 |
| center_rms_sigma | 0.0958567 |
| cov_frob_rms | 0.137852 |
| cov_trace_bias | -0.0451951 |
| frozen_pass | True |
| mass_tv | 0.03338 |
| n | 100000 |
| passed | True |
| precision | 0.99248 |
| precision_gap | 0.003589 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0156232 |
| saturated_fraction | 0 |
| terminal_max_saturated_fraction | 0 |
| valid_n | 100000 |
| within_radius_n | 99248 |

[Compact metrics and receipt provenance](../technique-receipts/ee4b6bb230ab4b64b703f37a2ab58f9e.json)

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

**grid25_convergence_efficiency: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. requires a direct NVML counter on NVIDIA RTX A6000

Execution: **recorded**.
Attempt: `9390dd23dfda402997fdaf9448459a1b`; raw outcome: completed.
Recorded execution seconds: 12.1029; charged wall seconds: 12.1029 (shared execution is charged once to grid25_convergence_efficiency).

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

[Compact metrics and receipt provenance](../technique-receipts/9390dd23dfda402997fdaf9448459a1b.json)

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

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1).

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

**img_bars4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/6688ffdc46124c2da96218e1c2976575.json)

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

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.9375 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **20**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/0cf970e3e954423eb947dfdfb65e7435.json)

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

**img_blobs4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.96875 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **15**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e2b5ad1af5574867bf190b46f880b228.json)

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

**img_intensity2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/ae619bbcfc934400b05aa9e18293cec0.json)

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

Used by: [bcap_convolution_images / Tier 1](unified.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/50127e55a9734ae7853c8f70c525358c.json)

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. failed interp_img_patch_shift thresholds: interp_peak >= 0.78

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_rmse | 0.0905113 |
| edge_count | 20 |
| endpoint_hq | 1 |
| endpoint_rmse | 0.0462815 |
| final_min_margin | 0.103183 |
| finite_fraction | 1 |
| interp_hq | 1 |
| interp_peak | 0.860483 |
| interp_rmse | 0.0429045 |
| midpoint_novelty | 0.382307 |
| min_margin | -0.235597 |
| output_knn_interp_peak | 0.859625 |
| output_knn_interp_rmse | 0.0427672 |
| quadrant_coverage | 4 |
| step | 800 |
| suffix_min_margin | -0.235597 |

[Compact metrics and receipt provenance](../technique-receipts/3f3dfadb3e694f2e8093fa0d8968db10.json)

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

Used by: [paired_arc_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1).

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

**interp_saddle_barycentric: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed interp_saddle_barycentric gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| barycenter_hq | 0.810127 |
| barycenter_novelty | 0.578257 |
| barycenter_surface_mae | 0.0679245 |
| edge_midpoint_surface_mae | 0.0500171 |
| endpoint_hq | 0.9375 |
| endpoint_surface_mae | 0.0389281 |
| final_min_margin | 0.125176 |
| finite_fraction | 1 |
| min_margin | 0.103989 |
| output_knn_barycenter_mae | 0.059561 |
| step | 1000 |
| suffix_min_margin | 0.103989 |
| triangle_count | 79 |
| xy_bins_covered | 16 |

[Compact metrics and receipt provenance](../technique-receipts/231fefab524542d8aece326924728c6d.json)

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

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.258333 |
| edge_count | 29 |
| endpoint_arc_bins | 16 |
| endpoint_hq | 1 |
| final_min_margin | 0.149425 |
| finite_fraction | 1 |
| interp_arc_bins | 31 |
| interp_hq | 0.91954 |
| interp_mean_dist | 0.0378037 |
| midpoint_novelty | 0.364144 |
| min_margin | 0.149425 |
| output_knn_interp_hq | 0.923077 |
| step | 900 |
| suffix_min_margin | 0.149425 |

[Compact metrics and receipt provenance](../technique-receipts/88e1285e868c4941b871f941170350d4.json)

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

Used by: [matched_codebook_noise_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1).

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

Used by: [mixed_derivative_fidelity / Tier 1](unified.md#cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1).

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

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.900064 | <= 1 | PASS |
| component_max_eigen_ratio | 2.27613 | <= 4 | PASS |
| component_min_eigen_ratio | 0.493534 | >= 0.1 | PASS |
| mass_tv | 0.0817871 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.947266 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00780841 | <= 0.025 | PASS |

Recorded terminal passing observations: **6**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c288515f98dd4817a471893de02eceac.json)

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

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00642172 | <= 0.025 | PASS |

Recorded terminal passing observations: **23**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/f93b1887626a441994cbe2e6829111b8.json)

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

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| ambiguous_hq | 0.910156 | >= 0.9 | PASS |
| ambiguous_mass_tv | 0.259521 | <= 0.12 | FAIL |
| ambiguous_query_coverage | 1 | >= 0.9 | PASS |
| ambiguous_std_ratio | 0.833228 | <= 1.3 | PASS |
| hq | 0.421631 | >= 0.9 | FAIL |
| imputer_accuracy | 0.972168 | >= 0.94 | PASS |
| imputer_observed_error | 0 | <= 1e-06 | PASS |
| mask_tv | 0.0138672 | <= 0.05 | PASS |
| mass_tv | 0.0256348 | <= 0.1 | PASS |
| modes | 4 | >= 4 | PASS |
| off_plane | 0.00424144 | <= 0.04 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1e88c6f0453e4afd9db95c06476f7d1f.json)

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

Used by: [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.999512 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.0065918 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 5.64515e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.999268 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.00683594 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.694021 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.00683114 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 319.001 | >= 5 | PASS |

Recorded terminal passing observations: **17**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/dc0d12701d7e482fb649932794d650b3.json)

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

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.999756 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.00366211 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 2.22045e-16 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.998535 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.00390625 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 1.0085 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00380044 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 575.988 | >= 5 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/3ee4e702cbbe40c288100891e5864843.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.161975 |
| component_core_min_eigen_ratio | 0.659302 |
| component_covariance_error | 0.159237 |
| component_min_eigen_ratio | 0.659302 |
| covariance_error | 0.0272247 |
| final_min_margin | 0.234741 |
| finite_fraction | 1 |
| hq | 0.987793 |
| mass_tv | 0.0249023 |
| max_component_spill | 0.0380228 |
| mean_error | 0.00547068 |
| min_hq_mass_ratio | 0.882812 |
| min_margin | 0.234741 |
| min_mass_ratio | 0.890625 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | 0.234741 |
| sw1_normalized | 0.011494 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/6cd5491cb46f4a9abef43137ccc071b0.json)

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

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.164366 |
| component_core_min_eigen_ratio | 0.923691 |
| component_covariance_error | 0.170605 |
| component_min_eigen_ratio | 0.927139 |
| covariance_error | 0.0292379 |
| final_min_margin | 0.363797 |
| finite_fraction | 1 |
| hq | 0.981934 |
| mass_tv | 0.0144043 |
| max_component_spill | 0.0286885 |
| mean_error | 0.00974068 |
| min_hq_mass_ratio | 0.925781 |
| min_margin | 0.35498 |
| min_mass_ratio | 0.953125 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| suffix_min_margin | 0.35498 |
| sw1_normalized | 0.0114928 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/81d34d2a854c4f248949261b3e84e79a.json)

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

**nash_unequal_width_hostile_imbalance: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_unequal_width_hostile_imbalance gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.43244 |
| component_core_min_eigen_ratio | 0.208859 |
| component_covariance_error | 0.504999 |
| component_min_eigen_ratio | 0.242541 |
| covariance_error | 0.0171553 |
| final_min_margin | 0.176639 |
| finite_fraction | 1 |
| hq | 0.964844 |
| mass_tv | 0.0229492 |
| max_component_spill | 0.102386 |
| mean_error | 0.0485017 |
| min_margin | 0.176639 |
| min_mass_ratio | 0.925781 |
| resolved_core_covariance_error | 0.43244 |
| resolved_core_min_eigen_ratio | 0.208859 |
| resolved_max_component_spill | 0.102386 |
| sample_count | 4096 |
| step | 1100 |
| suffix_min_margin | 0.176639 |
| sw1_normalized | 0.0390986 |
| target_scale | 2.1344 |

[Compact metrics and receipt provenance](../technique-receipts/c614f61eceea4e919ec7dbb1f20dccf0.json)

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

Used by: [operator_realization_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1).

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

**precision_gaussian_fp32: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0284636 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0401508 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.01835 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9de2e3e3c9b143879bd2383c88f19a20.json)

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

**precision_gaussian_mxfp8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0346817 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.038311 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.00124 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/07a0990b57ae411fb4bb400fa61d7436.json)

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

**precision_gaussian_nvfp4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0445282 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0347214 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.07319 | <= 1.2 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1eea2bf15d904778b64eb7e08580e886.json)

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

**ring16_acquisition_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.107804 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.734323 | >= 0.15 | PASS |
| hq | 0.986572 | >= 0.85 | PASS |
| mass_tv | 0.0336914 | <= 0.15 | PASS |
| max_component_spill | 0.03125 | <= 0.05 | PASS |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **10**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d2e146bbeeec445a8ea740157b008faa.json)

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

**ring16_bigan_continuous: PASS**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed ring16_bigan_continuous gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| consistency | 1 |
| final_min_margin | 0 |
| hq | 0.953613 |
| mass_tv | 0.0758128 |
| min_margin | 0 |
| mode_consistency | 1 |
| modes | 16 |
| recon_rmse | 0.0586248 |
| step | 4000 |
| suffix_min_margin | 0 |

[Compact metrics and receipt provenance](../technique-receipts/e0e8b4685e424278b6eb568e310d5633.json)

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

Used by: [clockfree_continuous / Tier 3](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3).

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

[Compact metrics and receipt provenance](../technique-receipts/121cf9cb9199462b94d296b2216d64f5.json)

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

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0135325 |
| accuracy_pass | True |
| accuracy_score | 0.339459 |
| all_finite | True |
| center_max_sigma | 0.245345 |
| center_rms_sigma | 0.107742 |
| cov_frob_rms | 0.0617079 |
| cov_trace_bias | -0.0135325 |
| frozen_pass | True |
| mass_tv | 0.03425 |
| n | 100000 |
| passed | True |
| precision | 0.97928 |
| precision_gap | 0.009611 |
| problem | rotated100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00451873 |
| valid_n | 100000 |
| within_radius_n | 97928 |

[Compact metrics and receipt provenance](../technique-receipts/7fd8f7278823437aab778124d03d19f1.json)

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

Used by: [rotated_critic_diagnostic / Tier 1](unified.md#cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1).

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

**staggered100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0097351 |
| accuracy_pass | True |
| accuracy_score | 0.33953 |
| all_finite | True |
| center_max_sigma | 0.242475 |
| center_rms_sigma | 0.109915 |
| cov_frob_rms | 0.0665805 |
| cov_trace_bias | -0.0097351 |
| frozen_pass | True |
| mass_tv | 0.03881 |
| n | 100000 |
| passed | True |
| precision | 0.97572 |
| precision_gap | 0.013171 |
| problem | staggered100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.00257441 |
| valid_n | 100000 |
| within_radius_n | 97572 |

[Compact metrics and receipt provenance](../technique-receipts/88d0ecca49474e45835c1a6fbb0e89d8.json)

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

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.540895 |
| core_min_eigen_ratio | 0.204325 |
| critic_grad_med | 4.42308e-07 |
| final_min_margin | 0.0529891 |
| finite_fraction | 1 |
| hq | 0.96875 |
| init_control_modes | 2 |
| mass_tv | 0.0546875 |
| min_margin | 0.0529891 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | 0.0529891 |

[Compact metrics and receipt provenance](../technique-receipts/2350443b27194e9ea0d5cb635c9e508a.json)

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

**t3_iso_scale_mass_8x: PASS**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed t3_iso_scale_mass_8x gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.308631 |
| core_min_eigen_ratio | 0.546669 |
| critic_grad_med | 6.44105e-07 |
| final_min_margin | 0.0201961 |
| finite_fraction | 1 |
| full_component_covariance_error | 1.24696 |
| hq | 0.958984 |
| mass_tv | 0.0139063 |
| min_margin | 0.0201961 |
| modes | 4 |
| step | 800 |
| suffix_min_margin | 0.0201961 |

[Compact metrics and receipt provenance](../technique-receipts/d259c03ea2714718ac248208e22a43b8.json)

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

Used by: [coupled_player_balance / Tier 1](unified.md#cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1).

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

**vector_anisotropic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.133472 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.725777 | >= 0.15 | PASS |
| hq | 0.978271 | >= 0.85 | PASS |
| mass_tv | 0.00358073 | <= 0.15 | PASS |
| sw1_normalized | 0.0226204 | <= 0.18 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/12ea296edd4a40b78b8dcb6c32605250.json)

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

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.0594245 | <= 0.45 | PASS |
| mean_error | 0.0497978 | <= 0.15 | PASS |
| sw1_normalized | 0.0400308 | <= 0.18 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/7340b68de57a40cd81d8d3cdc58ef7e3.json)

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

**vector_spiral: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.19293 | <= 0.45 | PASS |
| mean_error | 0.101551 | <= 0.15 | PASS |
| sw1_normalized | 0.0943385 | <= 0.18 | PASS |

Recorded terminal passing observations: **7**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/4b6ee5c7882d49dda4531cb810ad41b2.json)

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

**vector_unequal_mass_v2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 0.121272 | <= 0.5 | PASS |
| component_core_min_eigen_ratio | 0.631287 | >= 0.15 | PASS |
| hq | 0.988281 | >= 0.85 | PASS |
| mass_tv | 0.0125 | <= 0.15 | PASS |
| max_component_spill | 0.0148437 | <= 0.05 | PASS |
| min_mass_ratio | 0.964355 | >= 0.25 | PASS |
| sw1_normalized | 0.0169982 | <= 0.18 | PASS |

Recorded terminal passing observations: **21**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/532c5f5f6bd54b39bdc3f422b157db74.json)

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

**vector_unequal_width: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.132798 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.804411 | >= 0.15 | PASS |
| hq | 0.981934 | >= 0.85 | PASS |
| mass_tv | 0.0202637 | <= 0.15 | PASS |
| sw1_normalized | 0.0287021 | <= 0.18 | PASS |

Recorded terminal passing observations: **20**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/40140234c1b94c2ebac03f68383abd45.json)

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

Used by: [aligned-laws-v3 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](unified.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](unified.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](unified.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](unified.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](unified.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](unified.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 7.2546e-13 | <= 0.005 | PASS |
| p99_abs_error | 9.95552e-13 | <= 0.025 | PASS |
| rms_error | 7.4001e-13 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/96c91cfcf5784143b304491e696d678b.json)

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
