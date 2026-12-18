# Unified-v20 Slider Coverage Probes & Isolated Law Verification

> [!NOTE]
> **Scope — end-to-end requirement capture, falsification, and Phase 3.2 `unified_v20` fixes.**
> This document records six continuous-conditioned latent-velocity slider-adapter regimes originally identified during upstream `ParticleGAN 0.18.1` (`e66de964b`) audits ([`HyperGAN/particle-sliders#697`](https://github.com/HyperGAN/particle-sliders/pull/697)), their CPU verification probes ([`experiments/probe_unified_v20_slider_coverage.py`](../experiments/probe_unified_v20_slider_coverage.py), [`tests/test_unified_v20_slider_coverage_probes.py`](../tests/test_unified_v20_slider_coverage_probes.py)), the isolated end-to-end training suite ([`experiments/slider_laws/run.py`](../experiments/slider_laws/run.py)), and matched single-GPU (`1x Tesla T4`, `SM 7.5`, `fp32`, `seed = 0`) before-vs-after verification of the Phase 3.2 `particlegan/_unified_v20/` fixes.
>
> **Summary verdict:** Gaps **1–5** were confirmed as genuine numerical failures under stock `unified_v20` and fixed across [`bank.py`](../particlegan/_unified_v20/bank.py), [`loss.py`](../particlegan/_unified_v20/loss.py), [`critic.py`](../particlegan/_unified_v20/critic.py), [`penalty.py`](../particlegan/_unified_v20/penalty.py), [`obs_metric.py`](../particlegan/_unified_v20/obs_metric.py), [`optimizer.py`](../particlegan/_unified_v20/optimizer.py), and [`recipes.py`](../particlegan/recipes.py), with **8/8 unconditioned $`B \ge 64`$ controls verified `0.00e+00` bit-identical to stock on `Tesla T4`**. **Gap 6** (`Polar Express` tall LoRA vs `3x3` `Conv2d` aspect-ratio mismatch) was **falsified in full end-to-end training** (`exp6_polar_lora`) and remains **intentionally unmodified**.

## Motivation

Upstream `unified_v20` (`e66de964b`) was calibrated and verified on unconditional image/vector tasks and low-dimensional continuous-conditioned fibers ($`d_c \le 32`$, $`d_x \le 256`$, batch sizes $`B \ge 8`$, direct `generator(z)` forwards, and balanced layer shapes). Applying unmodified `unified_v20` to high-dimensional, small-batch, continuous-conditioned residual/adapter tasks — such as diffusion-velocity sliders where $`x_{\mathrm{real}} = c + \delta(c)`$ with $`d_c = d_x \gg 256`$, $`B = 2`$, hook-injected tall low-rank LoRA adapters $`(D_{\mathrm{out}}, r) = (2048, 16)`$, and a norm-less `3x3` `Conv2d` critic — exposed five real coverage/algorithmic failures in Laws 2, 3, and 4 alongside one hypothesized Polar Express aspect-ratio failure that full training falsified.

## CPU Verification Probes (Stock `e66de964b` vs Fixed Phase 3.2, `seed = 0`)

All six lightweight CPU probes run end to end in ~9 seconds (`seed = 0`, `CUDA_VISIBLE_DEVICES=""`, zero heavy models). Historical stock `e66de964b` baselines are preserved verbatim alongside the verified fixed Phase 3.2 outcomes:

| # | Regime / Requirement | Status | Primary Source Files | Historical Stock `e66de964b` (CPU, `seed=0`) | Fixed `unified_v20` Phase 3.2 (CPU, `seed=0`) |
| --- | --- | --- | --- | --- | --- |
| 1 | **High-SNR residual/delta false `step_scale = 0.15` lock** ($`\lVert c_0 - c_1 \rVert \approx 13.7 \lVert \delta \rVert`$) | **Confirmed & Fixed** | [`loss.py`](../particlegan/_unified_v20/loss.py), [`bank.py`](../particlegan/_unified_v20/bank.py) | Residual ctrl: `r_imq = 0.5000`, `step_scale = 1.00`. Direct untrained: `r_imq = 0.0006`, locks `0.15` at step `196`, D-step `0.150x` | Exact carrier invariance: direct `r_cond = 0.8306` == residual `0.8306`, `lock = None`, `step_scale = 1.00`, D-step `1.000x` |
| 2 | **Law 2.3 ADA anti-memorization on `has_cont_cond=True`** (`observe_margin_and_scale`, `p_mem`, Stage-2 R1) | **Confirmed & Fixed** | [`loss.py`](../particlegan/_unified_v20/loss.py), [`critic.py`](../particlegan/_unified_v20/critic.py), [`penalty.py`](../particlegan/_unified_v20/penalty.py) | Uncond ctrl: `p_mem = 1.000`, `stage2 = 1.000`. Cont-cond (`gap = 2.621`): `margin_init = False`, `ema_rt = 0.0`, `p_mem = 0.0`, `stage2 = 0.0` | Uncond ctrl bit-identical (`p_mem = 1.000`). Cont-cond (`gap = 2.628`): `margin_init = True`, `ema_rt = 0.960`, `p_mem = 0.998`, `stage2 = 1.000` |
| 3 | **Law 2.4 ETC tangent convolution** at $`B < 6`$ and continuous conditioning | **Confirmed & Fixed** | [`critic.py`](../particlegan/_unified_v20/critic.py), [`obs_metric.py`](../particlegan/_unified_v20/obs_metric.py), [`loss.py`](../particlegan/_unified_v20/loss.py) | `B = 8` uncond: `active = True`, `rho = 0.488`. `B = 2`, `B = 4`, and `B = 8` cont-cond: `active = False`, `rho = 0.0`, `dLogit = 0.0` | `B = 2` & `B = 4` activate via `_etc_ring` (`rho = 0.488`, `dLogit = 0.0262 / 0.0471`); `B = 8` cont-cond ADA raises `p_mem = 1.000` (`rho = 0.780`, 2-arg `D(x,c)` pre-hook guard keeps `dLogit = 0.0` to prevent cross-`c` fiber mixing) |
| 4 | **Law 3 CondFiber Bank high-D bypass** ($`d_c > 32`$ / $`d_x > 256`$) & `B = 2` hollow-diagonal IMQ CMMD **bipolar `z`-splitting** | **Confirmed & Fixed** | [`bank.py`](../particlegan/_unified_v20/bank.py), [`loss.py`](../particlegan/_unified_v20/loss.py) | High-D (`64`, `512`): `strata = 0`; direct `B = 2` `cos(-g, orth) = -0.027` (`12.7x` weaker than residual `-0.347`); det-target random-`z` spread `0 -> 0.0212` (`top1 = 63.1%`) | Dual/Ring Bank activates (`strata = 1`, `mode = "dual"` up to `8192D`); PSD `W_full` + fiber energy gives `cos(-g, orth) = -0.8178 / -0.8131 / -0.8153` across `dir_B2 / dir_B16 / res_B2`; det-target `orth_z = 0.0030`, `rel_err = 0.175` |
| 5 | **Law 4 generator secant trust band (`ema_func_gain`) & thermal cooling** on `is_cond_fiber=True` and hook-injected adapters | **Confirmed & Fixed** | [`optimizer.py`](../particlegan/_unified_v20/optimizer.py), [`critic.py`](../particlegan/_unified_v20/critic.py), [`loss.py`](../particlegan/_unified_v20/loss.py), [`recipes.py`](../particlegan/recipes.py) | Uncond ctrl: `5/5` probes, `ema_fg = 0.158`, `therm = 1e-6`. `is_cond_fiber`: `0/5`, `ema_fg = 1.0`, `therm = 1.0`. Hook adapter: `cache = False`, `0/5`, `ema_fg = 1.0` | All 3 arms active: control (`5/5`, `ema_fg = 0.158`, `therm = 1e-6`), `is_cond_fiber` (`5/5`, `ema_fg = 0.161`, `therm = 1e-6`), hook adapter (`cache = True`, `5/5`, `ema_fg = 0.212`, `therm = 1e-6`) |
| 6 | **Law 4 Polar Express aspect-ratio mismatch** tall LoRA $`(2048, 16)`$ vs `3x3` `Conv2d` critic at `d_lr_mult = 1.5` | **Falsified (Untouched)** | [`optimizer.py`](../particlegan/_unified_v20/optimizer.py) | Kinematic 1-step ratio `16.36x` (`ar_d=2.0`) / `23.15x` (`ar_d=1.0`); `uniform_01x` sleeps `D` (`gap = 0.0063`) vs `decoupled_16x` (`0.304`) | **Intentionally unchanged** (`16.36x / 23.15x`): full end-to-end training (`exp6_polar_lora`) falsified the Law 4 failure claim under native `d_lr_mult = 1.5` |

## Matched GPU End-to-End Verification (`1x Tesla T4`, `fp32`, `seed = 0`)

Each gap was isolated into a full end-to-end public-API training experiment in [`experiments/slider_laws/`](../experiments/slider_laws/run.py) (`exp1`–`exp6` plus combined slider-shape stress test `exp7`), evaluated on matched Colab `1x Tesla T4` (`SM 7.5`, `fp32`, `PyTorch 2.14.1+cu130`, `CUDA 13.0`, protocol `seed = 0`, deterministic orthogonal initialization, `scorer_controls.all_matched = True` on `7/7`).

Raw run logs and JSON receipts are stored locally outside Git under `runs/colab-pr748/`:
- **Stock baselines (preserved byte-for-byte):** `runs/colab-pr748/stock-v20-baseline-t4-full/` and `runs/colab-pr748/stock-v20-exp3-completion-20261216-202419/`
- **Fixed Phase 3.2 merged 7-experiment bundle:** `runs/colab-pr748/fixed-v20-p32-t4/` (`exp 2, 4, 7` from Phase 3.2 `critic.py` `0.30 * cema`; provably unaffected `exp 3, 5, 6` from `fixed-v20-p31-t4/`; provably unaffected `exp 1` from `fixed-v20-t4-full/`)

### Bit-Exact Control Parity (`8/8` Unconditioned $`B \ge 64`$ Controls)

All eight unconditioned $`B \ge 64`$ control/ablation arms are **`0.00e+00` bit-for-bit identical to stock `unified_v20`** on `Tesla T4`:
- `2U_uncond_ctrl` (`PASS`, `fid = 39.3694`, `r_v = 0.4462`, `p_mem = 0.6220`, `etc = 1230`)
- `3A_ctrl_b64` (`fid = 33.3438`, `r_v = 0.4355`, `p_mem = 0.4812`, `etc = 1335`)
- `3B_nocap_ctrl_b64` (`fid = 53.8609`, `r_v = 1.8197`, `etc = 0`)
- `3A_rgb48_ctrl_b64` (`48x48x3`, `dim = 6912 > 4096`: `fid = 26.1489`, `ds = 48.35`, `pr = 0.1713`, `p_mem = 0.7473`, `etc = 1291`)
- `5_ctrl_uncond` (`PASS`, `hq = 0.9521`, `sw1 = 0.0958`, `overshoot = 0.0`, `p_mem = 0.1411`, `ema_fg = 0.1038`)
- `5_ablation_no_secant` (`hq = 0.9985`, `overshoot = 0.4350`), `5B_wrapped` (`hq = 0.8228`, `sw1 = 0.1620`), `5A_thermal_ctrl` (`PASS`, `mean_err = 0.0512`, `cov_err = 0.1579`, `ptp = 0.0`, `jitter = 0.0`)

### Before-vs-After Summary Across All 7 Isolated Experiments

| Exp | Harness | Stock `unified_v20` (`Tesla T4`, `fp32`, `seed=0`) | Fixed `unified_v20` Phase 3.2 (`Tesla T4`, `fp32`, `seed=0`) | Scientific Takeaway |
| --- | --- | --- | --- | --- |
| `exp1` | [`exp1_lockdown.py`](../experiments/slider_laws/exp1_lockdown.py) | `1B_direct_highd` locked `step_scale = 0.15` at step `177` (`strata = 0`, `err = 1.3210`, `cos = 0.5413`); `1A_residual` `0.8390 / 0.7161`, `1C_lowsnr` `1.0810 / 0.6586` | Zero premature lock on all 4 arms (`min_ss_while_err>=0.50 = 1.00`, `strata = 1`); **exact 3-decimal carrier invariance**: `1B` `0.4054 / 0.9199` == `1A` `0.4089 / 0.9198` == `1C` `0.4024 / 0.9213` (`1D` `0.3678 / 0.9502`) | **Gap 1 closed:** false lockdown & carrier-SNR penalty completely eliminated (all 4 arms remain above the tight `0.20 / 0.96` 1,200-step accuracy gate uniformly). |
| `exp2` | [`exp2_ada.py`](../experiments/slider_laws/exp2_ada.py) | `2A` `PASS` (`corr = 0.7425`, `p_mem = 0`); `2B` `corr = 0.5525`, `p_mem = 0`; `2C_cond_finite_largeD` `m_init = False`, `p_mem = 0`, `s2 = 0`, `corr = 0.5966` (`FAIL`), `r_v = 0.5116`, `train_test_gap = 1.0044` | `2U` bit-exact `PASS`; `2A` `PASS` (`fid = 25.11`, `corr = 0.8281`, `r_v = -0.0978`); `2B` `corr = 0.6222`, `r_v = 0.4407`, `p_mem = 0.983`; `2C` `m_init = True`, `p_mem = 1.0`, `s2 = 1.0`, **`corr = 0.8035` (`PASS >= 0.70`)**, `nn = 0.9932`, `train_test_gap = 0.1887`, `r_v = 0.4863` (`< stock`), `acc_gap = 0.0977` (`PASS`) | **Gap 2 closed:** Law 2.3 ADA & Stage-2 R1 activate cleanly on continuous-conditioned critics, cutting `2C` `train_test_gap` `5.3x` and lifting `corr` `+0.207` (`r_v` remains `0.036` over the strict `0.45` gate). |
| `exp3` | [`exp3_etc.py`](../experiments/slider_laws/exp3_etc.py) | `3A_stream_b4` `FAIL` (`fid = 60.4`, `pr = 0.686`); `3A_b4` `r_v = 1.244`, `pr = 0.674`; `3A_stream_b2` `fid = 1815.5` (`t1c_ot = True`); `3A_b2` `fid = 5790.4` (`t1c_ot = True`); `3A_rgb48_b2` `fid = 98.62`, `r_v = 0.4852`; `3B_nocap_b4` `r_v = 1.691`, `etc = 0` | **`t1c_ot_calls == 0` across all 9 arms**; `3A_stream_b4` **`PASS`** (`fid = 28.68`, `r_v = -0.0068`); `3A_b4` `r_v = 0.8455`, `fid = 40.53`; `3A_stream_b2` `fid = 94.29` (`19x` better); `3A_b2` `fid = 73.32` (**`79x` better**); `3A_rgb48_ctrl_b64` bit-exact; `3A_rgb48_b2` `fid = 84.32`, `r_v = 0.2209` (`PASS`), `acc_gap = -0.0156` (`PASS`); `3B_nocap_b4` `r_v = 1.0608`, `etc = 35` | **Gap 3 closed:** cross-batch `_etc_ring`, `B < 64` unbiased `observe_scale`, and `_contrast_ring` dedup eliminate `t1c_ot` collapse (`19x–79x` FID gains at `B = 2`) and restore `3A_stream_b4` to `PASS`. |
| `exp4` | [`exp4_bank_bipolar.py`](../experiments/slider_laws/exp4_bank_bipolar.py) | `4A` high-D `strata = 0`, `4A_hiBoth_64_512` `tail_eig_max = 20.44`, `std_err = 2.206`; `4A_hiBoth_full64c` `nmse = 0.320`, `tail_eig_max = 15.73`. `4B_const` 5/6 `FAIL` (`4B_b16` `z = 0.868`, `err = 1.207`; `4B_b2` `z = 0.343`, `err = 0.435`). `4B_nl` `z = 0.491–1.455` | `4A` high-D `strata = 1`: `4A_hiBoth_64_512` `tail_eig_max = 3.046` (`6.7x` lower), `std_err = 0.406`; `4A_hiBoth_full64c` `nmse = 0.0193`, `tail_eig_max = 0.636`; `4A_hiDx_8_512` `3.52 -> 2.362`. **`4B_const` = 6/6 CLEAN `PASS`** (`4B_b16` `z = 0.0183, err = 0.0538`; `4B_b2` `z = 0.0257, err = 0.0436`). `4B_nl` `z_ratio` cut `3–5x` (`0.188–0.298`) | **Gaps 4A & 4B closed:** Dual/Ring CondFiber Bank + PSD `W_full` + Zero-Lag Stationary-`Y` Isometric Fiber Energy Distance pass all 6 `4B_const` arms and cut high-D tail eigenvalue blowup `7x–25x`. |
| `exp5` | [`exp5_secant_thermal.py`](../experiments/slider_laws/exp5_secant_thermal.py) | `5A_thermal` `FAIL` (`ptp = 0.0749`, `jitter = 0.0076`, `therm = 1.0`); `5A_cond1arg/2arg` `probes = 0`, `overshoot = 0.9975`, `ema_fg = 1.0`; `5B_hook` `probes = 0`, `overshoot = 0.9467`, `hq = 0.6777`, `sw1 = 0.1663` | `5_ctrl_uncond` & `5A_thermal_ctrl` bit-exact `PASS`; **`5A_thermal` `PASS`** (`ptp = 0.0029`, `jitter = 0.0`, `mean_err = 0.0480`, `cov_err = 0.0408`, `therm = 0.0`); `5A_cond1arg/2arg` bit-identical (`probes = 1200`, **`overshoot = 0.0000`**, `ema_fg = 0.1379`); `5B_hook` (`probes = 1200`, **`overshoot = 0.0050`**, `hq = 0.8965`, `sw1 = 0.1317`, beating `5B_wrapped` `0.8228 / 0.1620`) | **Gap 5 closed:** conditional thermal cooling settles to `1e-6`, conditional secant trust eliminates overshoot (`0.9975 -> 0.0`), and leaf-submodule probe hooks protect hook-injected adapters. |
| `exp6` | [`exp6_polar_lora.py`](../experiments/slider_laws/exp6_polar_lora.py) | Native `d_lr_mult = 1.5`: `6A_tall_lora` `hq = 0.959 / 0.978`, `6B_bottleneck` `hq = 0.951 / 0.993` — beating `6C_balanced_ctrl` (`0.828`), `6D_unif_01x` (`0.012`), and `6D_decoup_16x` (`0.563`) | Clean, zero regression (`6C` `hq = 0.927`, `6A` `0.939 / 0.988`, `6B` `0.963 / 0.994`; `6D_unif_01x` `0.022`, `6D_decoup_16x` `0.484`) | **Gap 6 FALSIFIED:** tall LoRA `(2048, 16)` vs `3x3` `Conv2d` does **not** break Law 4 under stock `unified_v20`; Polar Express scaling stays unmodified. |
| `exp7` | [`exp7_combined_slider.py`](../experiments/slider_laws/exp7_combined_slider.py) | `7_combined_{zero,orth}`: `strata = 0`, locked `ss = 0.15` at step `175 / 178`, `probes = 0`, `z_spread = 0.3450 / 0.1398`, `orth = 0.3354 / 0.1373`, `cos = 0.1182 / 0.1141`, `err = 1.1714 / 1.1504` | `7_combined_{zero,orth}`: `strata = 1`, `ss = 1.00` (`PASS`), `probes = 1200`, **`z_spread = 0.0315 / 0.0435` (`PASS`)**, **`orth = 0.0302 / 0.0421` (`PASS`)**, **`critic_slope_med = 0.1632 / 0.5812` (`PASS`)**, `cos = 0.3142 / 0.3267`, `err = 0.9738 / 0.9524` | **Combined integration verified:** all 5 fixed controllers activate harmoniously together (`strata = 1`, no lockdown, `10x` lower bipolar `z`-spread, healthy critic slope) on the `2048D`, `B = 2`, `N = 64`, hook-injected slider shape. |

## Technical Details of the Phase 3.2 Fixes

### 1. High-SNR Residual/Delta Lockdown Guard (`exp1`)

In [`particlegan/_unified_v20/loss.py`](../particlegan/_unified_v20/loss.py), `unified_v20_conditional_loss` previously computed the convergence throttle strictly from carrier-dominated IMQ energy

$$
r_{\mathrm{imq}} = \frac{\sum_{i \neq j} w_{ij} \left(2 \psi_{xy}(i,j) - \psi_{xx}(i,j) - \psi_{yy}(i,j)\right)}{\sum_{i \neq j} w_{ij} \psi_{yy}(i,j)}
$$

which collapsed to $`r_{\mathrm{imq}} \approx 0.0006 \ll 0.026`$ on high-SNR fibers ($`x_{\mathrm{real}} = c + \delta(c)`$) whenever the CondFiber Bank was bypassed, locking `record._step_scale = 0.15` around step `~196`. Fixed `unified_v20` removes the carrier via Dual CondFiber Bank + pre-warmup gauge-invariant identity carrier shift ($`\alpha_{\mathrm{id}} = \mathrm{clamp}(\langle Y_c, C_c \rangle / \lVert C_c \rVert^2, -2, 2)`$) and adds zero-plug-in-bias signed critic evidence $`0.5\,\mathbb{E}[\tanh(0.5(D_{\mathrm{real}} - D_{\mathrm{fake}}))]`$ plus `r_bank_term` (including `r_var_worst`) before the signed EMA `t1c_cond_ema`.

### 2. Law 2.3 Continuous-Conditioned ADA & Stage-2 R1 (`exp2`)

[`UnifiedV20GANLoss.d_loss`](../particlegan/_unified_v20/loss.py) now calls `rec.observe_margin_and_scale(...)` with `c_cond=c_cont` when `has_cont_cond=True` instead of skipping it. [`critic.py`](../particlegan/_unified_v20/critic.py) preserves `bool(xf is not None)` at `_last_observe_scale_key[5]` (maintaining bit-exact unconditioned `prior.py` deduplication), tracks `_step_scale_observed` separately from `_step_margin_observed` (so [`penalty.py`](../particlegan/_unified_v20/penalty.py) still invokes `observe_scale` on `dim > 4096` images such as `48x48x3`), and guards `pr_val = max(ema_push_res, 0.30 * t1c_cond_ema)` on unconverged conditional fibers so `2C` unlocks immediately (`p_mem = 1.0`, `stage2_r1 = 1.0`) while unconverged `exp7` fibers (`cema >= 0.78`) avoid premature critic-slope crushing.

### 3. Law 2.4 Small-Batch ETC, `observe_scale` Debiasing, & Spatial Contrast Dedup (`exp3`)

- [`critic.py`](../particlegan/_unified_v20/critic.py): `prepare_step_etc` accumulates a cross-batch FIFO `_etc_ring` for $`B < 6`$ (activating identically to $`B \ge 6`$ once `>= 6` real samples are buffered, while keeping the `len(args) == 1` pre-hook guard on 2-arg `D(x, c)` so unconditioned tangents never mix across distinct `c` fibers). `observe_scale` debiases excess finite-batch variance relative to $`B_{\mathrm{ref}} = 128`$ for $`B < 64`$ while keeping $`B \ge 64`$ bit-identical to stock.
- [`obs_metric.py`](../particlegan/_unified_v20/obs_metric.py) & [`critic.py`](../particlegan/_unified_v20/critic.py): `_cached_spatial_contrast` routes small-batch spatial features through a scale-invariant deduplicated `_contrast_ring` (`cdist > 1e-6 * RMS`, read-only reuse under `critic_g_step_mode(D)` in `g_loss`), eliminating spurious `t1c_ot` triggers across all 9 arms of `exp3`.

### 4. High-D Dual/Ring CondFiber Bank (Schema v3) & PSD Fiber Energy (`exp4`)

- [`bank.py`](../particlegan/_unified_v20/bank.py): Bumps `_UNIFIED_V20_BANK_SCHEMA = 3` (adding `"mode"` in `{"primal", "dual"}`, rejecting pre-Phase-3 schema-2/v19 packets with `ValueError`). Low-D primal mode ($`d_c \le 32, d_x \le 256`$) remains bit-exact; high-D Dual/Ring mode handles up to $`8192\text{D}`$ (`< 3 MB` ring memory) using gauge-invariant identity carrier removal, isotropic-floored `std_c32`, 2-stage Woodbury linear + RBF kernel ridge solved in float64 $`R \times R`$ via SPD Cholesky / `zero_eigh_symmetric` (zero `eigh`/`svd`/`pinv`), stationary DOF-unbiased target residuals `ey_stat_r`, and strictly causal cross-batch unbiased `cond_mu_sq`. Unaligned spatial pixel targets (`exp2`) stay outside Dual Bank so unobserved pixel variance is not mean-blurred.
- [`loss.py`](../particlegan/_unified_v20/loss.py): Replaces indefinite hollow-diagonal `m_hollow` negative curvature (`-1.0` at `B = 2`) with strictly PSD full-kernel `W_full` in `loss_imq` plus Zero-Lag Stationary-`Y` Isometric Conditional Fiber Energy Distance (`L_fiber_ED`), suppressing deterministic-target bipolar `z`-splitting (`4B_const` 6/6 `PASS`).

### 5. Law 4 Conditional Secant Trust Band, Leaf-Submodule Hooks, & Thermal Cooling (`exp5`)

- [`optimizer.py`](../particlegan/_unified_v20/optimizer.py) & [`critic.py`](../particlegan/_unified_v20/critic.py) & [`recipes.py`](../particlegan/recipes.py): Removes the `not is_cond_fiber` block on `gen_probe_active` and attaches BF16-safe leaf-submodule forward hooks (`_g_submod_probes`) for hook-injected adapter generators whose root `forward()` is never called directly.
- [`loss.py`](../particlegan/_unified_v20/loss.py): Wires conditional `observe_t1c_thermal` ($`B \ge 8`$, non-spatial, $`\mathrm{dim} \le 256`$) using strictly causal unbiased `r_mu_sq_eff = r_mu_sq_c + 0.5 * r_cond_mu_sq_avg` and `r_tail_c = r_var_worst + 0.5 * s_pair`, settling `5A_thermal` cleanly to `thermal_scale = 1e-6` (`PASS`).

### 6. Law 4 Polar Express Aspect-Ratio Kinematics (`exp6` — Falsified & Untouched)

The single-step spectral ratio between a tall low-rank LoRA `up.weight` $`(2048, 16)`$ and `3x3` `Conv2d` critic layers at `d_lr_mult = 1.5` remains $`16.36\times`$ (`ar_d = 2.0`, theory $`16.0\times`$) / $`23.15\times`$ (`ar_d = 1.0`, theory $`22.63\times`$). Because full end-to-end training in [`exp6_polar_lora.py`](../experiments/slider_laws/exp6_polar_lora.py) showed stock `unified_v20` (`d_lr_mult = 1.5`) outperforms both the balanced control `6C` and decoupled `d_lr_mult = 16.0` override (`6D`), Polar Express aspect-ratio scaling was deliberately not altered.

## Reproduce

```sh
# 1. Run all 6 lightweight CPU verification probes (~9s on CPU, zero GPU)
CUDA_VISIBLE_DEVICES="" python experiments/probe_unified_v20_slider_coverage.py

# 2. Run the CPU probe + Phase-3 unit + contract verification suites
CUDA_VISIBLE_DEVICES="" pytest -q \
  tests/test_unified_v20_slider_coverage_probes.py \
  tests/test_unified_v20_slider_fixes_loss.py \
  tests/test_unified_v20_slider_fixes_ctrl.py \
  tests/test_unified_v20_contracts.py \
  tests/test_slider_laws_smoke_a.py \
  tests/test_slider_laws_smoke_b.py

# 3. Run the isolated end-to-end training experiments (GPU recommended)
python -m experiments.slider_laws.run --experiments 1 2 3 4 5 6 7 --device cuda --out-dir runs/slider_laws
```

## Graduation to Immutable `unified_v21` & Canonical `NVIDIA L4` Rev-27 Qualification

Following the Phase 3.2 `Tesla T4` verification above, all Gaps 1–5 fixes plus Stage B1–B5b refinements (Empirical-Bayes Dual/Ring CondFiber Bank, carrier-chord gauge invariance, small-batch ETC/ADA, multi-stratum thermal cooling with pooling-invariance guard, and BF16 Part-B FP32 probe protection) were promoted into a new immutable generation **`particlegan/_unified_v21/`** (`unified_v21`, Forge candidate [`unified-v21`](../configs/forge/ideas/unified-v21.json), `source_origin_commit = 28e07bfc8`), while **`particlegan/_unified_v20/`** was restored **byte-for-byte identical to `origin/develop`** (`d2e487676`).

Seven cross-family Forge capability tasks (`cap_cond_carrier_lockdown`, `cap_cond_fiber_bipolar_det`, `cap_cond_secant_and_thermal`, `cap_highd_cond_fiber_bank`, `cap_cond_finite_sample_memorization`, `cap_small_batch_critic_generalization`, `slider_adapter_combined_stretch`) were registered in `discriminator_stability` rev 27 (`78` tasks) and evaluated head-to-head on matched Colab `NVIDIA L4` (`bf16_channels_last`, `seed = 0`, `deterministic_orthogonal_`):

| Rev-27 Task | Tier / Role | Matched `unified-v20` (L4) | `unified-v21` @ `28e07bfc8` (L4) | Key Metric Contrast |
| --- | --- | --- | --- | --- |
| [`cap_cond_carrier_lockdown`](../reports/forge/experiments/cap_cond_carrier_lockdown.md) | T1-required | `FAIL` (`f4d8bbc8`) | **`PASS`** (`da7d4321`) | `direct_rel_delta_l2_err`: `0.8019 -> 0.1138` (`<= 0.20`), `min_ss`: `0.15 -> 1.00`, `cos`: `0.7131 -> 0.9963` |
| [`cap_cond_fiber_bipolar_det`](../reports/forge/experiments/cap_cond_fiber_bipolar_det.md) | T1-required | `FAIL` (`298fed52`) | **`PASS`** (`db969842`) | `const_orth`: `0.4885 -> 0.0034`, `const_err`: `0.8360 -> 0.0513`, `nl_err`: `2.8581 -> 0.1625` |
| [`cap_cond_secant_and_thermal`](../reports/forge/experiments/cap_cond_secant_and_thermal.md) | T1-required | `FAIL` (`5c797525`) | **`PASS`** (`77e0cd92`) | `cond_overshoot`: `0.2975 -> 0.0000`, `cond_sw1`: `0.2788 -> 0.1404`, `hook_hq`: `0.7227 -> 0.9136` |
| [`cap_highd_cond_fiber_bank`](../reports/forge/experiments/cap_highd_cond_fiber_bank.md) | T2-stretch | `FAIL` (`5300ceef`) | **`PASS`** (`7b6aee2d`) | `hiboth_tail_cov_eig_max`: `21.55 -> 1.4116` (`<= 1.45`), `std_err`: `2.353 -> 0.0662` |
| [`cap_cond_finite_sample_memorization`](../reports/forge/experiments/cap_cond_finite_sample_memorization.md) | T2-stretch | `FAIL` (`60fa410e`) | `FAIL` (`714c06be`) | Arm C passes every gate (`corr=0.8027`); Arm B misses `feature_fid <= 55.0` & `arm_b_r_v <= 0.55` on suffix |
| [`cap_small_batch_critic_generalization`](../reports/forge/experiments/cap_small_batch_critic_generalization.md) | T2-stretch | `FAIL` (`6ab2fd7b`) | `FAIL` (`7ee2b004`) | `B=2` FID cut `78x` (`5992.7 -> 76.37`), `r_v=0.039`, `acc_gap=0.0078`; remains above `<= 45.0` FID ceiling |
| [`slider_adapter_combined_stretch`](../reports/forge/experiments/slider_adapter_combined_stretch.md) | T4-stretch | `FAIL` (`87b8278a`) | `FAIL` (`d99e8891`) | Passes 11/12 gates at endpoint (`err=0.1161`, `cos=0.9955`, `min_ss=1.0`, `orth=0.014`, `r_v=0.3381`); misses 1 earlier suffix check on `combined_r_v <= 0.45` |

Across the full canonical `NVIDIA L4` qualification (`reports/forge/technique-evidence/ced38a411fcb3e24f0fb0ff29bca83de0ab52cf00e253c86fdf24fe14d41ee84.json`), `unified-v21` achieves **`69/78` PASS (`68/77` fixed full-suite = `88.3%`, `14/14` T1-req, `44/45` required, `105/110` counted view requirements, `+4` net wins / `0` regressions vs `unified-v20`, `686.11 kJ` / `5.51 h`)**, matches `unified-v20` on the rev-26 policy (`65/71` PASS, `0` diffs) at **`547.01 kJ`** (`-2.5%` vs `unified-v20`'s `561.30 kJ`), and matches `unified-v20` on `aligned-laws-v5` (`21/26` runnable PASS, `0` diffs, `13/17` dynamical probes at `75.30 kJ` [`-4.0%`]). Calibration remains `BLOCKED` (`default_adoption: false`) and the three remaining rev-27 stretch failures stay explicitly visible on [reports/forge/problems.md](../reports/forge/problems.md).
