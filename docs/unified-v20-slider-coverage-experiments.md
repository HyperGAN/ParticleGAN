# Unified-v20 Slider Coverage Probes (Requirements Capture)

> [!NOTE]
> **Scope — coverage capture only (no solver changes, no Forge runs).**
> This document and its companion script ([`experiments/probe_unified_v20_slider_coverage.py`](../experiments/probe_unified_v20_slider_coverage.py)) and CPU test suite ([`tests/test_unified_v20_slider_coverage_probes.py`](../tests/test_unified_v20_slider_coverage_probes.py)) **reproduce and quantitatively record six missing `unified_v20` coverage regimes** discovered during upstream `ParticleGAN 0.18.1` fidelity audits on continuous-conditioned latent-velocity LoRA adapters (see [`HyperGAN/particle-sliders#697`](https://github.com/HyperGAN/particle-sliders/pull/697)). Core `particlegan/_unified_v20/` algorithms and Forge registries are intentionally untouched.

## Motivation

Upstream `unified_v20` (`e66de964b`) was calibrated and verified on unconditional image/vector tasks and low-dimensional continuous-conditioned fibers ($`d_c \le 32`$, $`d_x \le 256`$, batch sizes $`B \ge 8`$, direct `generator(z)` forwards, and balanced layer shapes). Applying unmodified `unified_v20` to high-dimensional, small-batch, continuous-conditioned residual/adapter tasks — such as diffusion-velocity sliders where $`x_{\mathrm{real}} = c + \delta(c)`$ with $`d_c = d_x \gg 256`$, $`B = 2`$, hook-injected tall low-rank LoRA adapters $`(D_{\mathrm{out}}, r) = (2048, 16)`$, and a norm-less `3x3` `Conv2d` critic — exposes six distinct coverage gaps where Laws 2, 3, and 4 either falsely throttle, bypass, or mismatch step scales.

Each experiment below pairs an **active positive control** (confirming the upstream `unified_v20` mechanism works as designed inside its covered regime) with a **lightweight CPU toy arm** isolating the exact missing behavior. All six experiments run end to end on CPU in ~9 seconds (`seed = 0`, `CUDA_VISIBLE_DEVICES=""`, zero heavy models).

## Summary of Captured Gaps

| # | Gap / Requirement | Upstream `unified_v20` Source | Positive Control (CPU, `seed=0`) | Missing-Coverage Arm (CPU, `seed=0`) |
| --- | --- | --- | --- | --- |
| 1 | **False-convergence `step_scale = 0.15` lockdown** on high-SNR residual/delta continuous fibers ($`\lVert c_0 - c_1 \rVert \gg \lVert \delta \rVert`$) | [`loss.py#L3889-L3908`](../particlegan/_unified_v20/loss.py#L3889-L3908), [`optimizer.py#L3994-L4002`](../particlegan/_unified_v20/optimizer.py#L3994-L4002) | Residual mode ($`x_{\mathrm{real}} = \delta`$, 100% untrained): `r_imq = 0.5000`, `step_scale = 1.00`, D-step ratio `1.000x` | Direct mode ($`x_{\mathrm{real}} = c + \delta`$, SNR `13.7x`, 100% untrained): `r_imq = 0.0006`, locks `step_scale = 0.15` at step `196`, throttles D-step to `0.150x` |
| 2 | **Law 2.3 ADA anti-memorization bypassed** (`observe_margin_and_scale`, `ema_rt`, `p_mem`, Stage-2 R1) when `has_cont_cond=True` | [`loss.py#L4122-L4131`](../particlegan/_unified_v20/loss.py#L4122-L4131), [`critic.py#L871-L1042`](../particlegan/_unified_v20/critic.py#L871-L1042), [`penalty.py#L3146-L3180`](../particlegan/_unified_v20/penalty.py#L3146-L3180) | Unconditioned (`N = 8`): `margin_initialized = True`, `ema_rt = 0.857`, `p_mem = 1.000`, `stage2_r1_gate = 1.000`, logit gap `1.903` | Continuous-conditioned (`N = 8`): stronger memorization (`gap = 2.621`, `r_t = 1.00`) yet `margin_initialized = False`, `ema_rt = 0.000`, `p_mem = 0.000`, `stage2_r1_gate = 0.000` |
| 3 | **Law 2.4 ETC tangent convolution bypassed** (`prepare_step_etc`) at small batch sizes ($`B < 6`$) and under continuous conditioning | [`critic.py#L1194-L1255`](../particlegan/_unified_v20/critic.py#L1194-L1255), [`loss.py#L4123`](../particlegan/_unified_v20/loss.py#L4123) | `B = 8` unconditioned (`p_mem = 0.5`): `etc_active = True`, `eff_rho = 0.488`, `max_logit_perturbation = 0.0247` | `B = 2`, `B = 4` (`p_mem = 0.5`), and `B = 8` continuous-conditioned (`p_mem = 0.0`): `etc_active = False`, `eff_rho = 0.0`, `max_logit_perturbation = 0.0` (100% no-op) |
| 4 | **Law 3 CondFiber Bank dimension-cap bypass** ($`d_c > 32`$ / $`d_x > 256`$) + `B = 2` hollow-diagonal IMQ CMMD weak orthogonal pull and **1D bipolar `z`-splitting** on deterministic targets | [`bank.py#L21-L22`](../particlegan/_unified_v20/bank.py#L21-L22), [`loss.py#L3632`](../particlegan/_unified_v20/loss.py#L3632), [`loss.py#L3845`](../particlegan/_unified_v20/loss.py#L3845) | Low-D (`d_c=8, d_x=16`): `strata = 1`; residual `B = 2` `cos(-g, orth) = -0.347` (`12.7x` stronger); `B = 16` direct `cos(-g, orth) = -0.070` (`2.6x`); `z = 0` deterministic target spread `< 1e-7` | High-D (`d_c=64` or `d_x=512`): `strata = 0`; direct `B = 2` `cos(-g, orth) = -0.027`; deterministic target (`Var(y \| c) = 0`) with random `z` grows spread `0.0000 -> 0.0212` with `63.1%` top-1 variance (`s1/s2 = 1.66`) |
| 5 | **Law 4 generator secant trust band (`ema_func_gain`) & thermal cooling bypassed** when `is_cond_fiber=True` or on hook-injected adapter generators | [`optimizer.py#L3790-L3798`](../particlegan/_unified_v20/optimizer.py#L3790-L3798), [`loss.py#L4342-L4384`](../particlegan/_unified_v20/loss.py#L4342-L4384), [`critic.py#L1975-L1993`](../particlegan/_unified_v20/critic.py#L1975-L1993) | Unconditioned direct `G(z)`: `5/5` probes consumed, `min_step_gain = 0.072`, `ema_func_gain = 0.158`, near-eq `thermal_scale = 1e-6` | `is_cond_fiber = True`: `0/5` probes, `ema_func_gain = 1.0`, `thermal_scale = 1.0`; hook-injected adapter (even unconditioned): `probe_cache = False`, `0/5` probes, `ema_func_gain = 1.0` |
| 6 | **Law 4 Polar Express aspect-ratio mismatch** between tall low-rank LoRA adapters $`(2048, 16)`$ and `3x3` `Conv2d` critics at native `d_lr_mult = 1.5` | [`optimizer.py#L25-L26`](../particlegan/_unified_v20/optimizer.py#L25-L26), [`optimizer.py#L2562-L2614`](../particlegan/_unified_v20/optimizer.py#L2562-L2614) | Diagnostic `decoupled_d_mult_16x` (`lr = 0.0014, d_lr_mult = 16.0`): tame `up_frob = 0.17`, active critic (`conv_move = 0.149`, `gap = 0.304`) | Single-step spectral gap `16.36x` (`ar_d = 2.0`, theory `16.0x`) / `23.15x` (`ar_d = 1.0`, theory `22.63x`); `stock_1x` overdrives `up_frob = 1.67`; `uniform_01x` tames `up_frob = 0.17` but puts `D` to sleep (`conv_move = 0.014`, `gap = 0.0063`) |

## Experiment Details

### 1. False-convergence `step_scale = 0.15` lockdown (`exp1`)

In `unified_v20_conditional_loss`, when the CondFiber bank is inactive, the convergence throttle computes

$$
r_{\mathrm{imq}} = \frac{\sum_{i \neq j} w_{ij} \left(2 \psi_{xy}(i,j) - \psi_{xx}(i,j) - \psi_{yy}(i,j)\right)}{\sum_{i \neq j} w_{ij} \psi_{yy}(i,j)}
$$

and smoothsteps `record._step_scale` down to `0.15` once `t1c_cond_ema` falls below `s_lo = 0.026`. On high-SNR carrier-plus-delta fibers $`x_{\mathrm{real}} = c + \delta(c)`$ where $`\lVert c_0 - c_1 \rVert / \lVert \delta \rVert \approx 13.7\times`$, even a zero-initialized untrained generator ($`x_{\mathrm{fake}} = c`$, 100% relative error on $`\delta`$) yields $`\psi_{xy} \approx \psi_{xx} \approx \psi_{yy}`$ and $`r_{\mathrm{imq}} \approx 0.0006 \ll 0.026`$. After ~196 steps, `record._step_scale` locks at `0.15` and throttles all player learning rates (`generator`, `critic`, `prior`) by `0.15x`. On the identical edit stream in residual form ($`x_{\mathrm{real}} = \delta`$), `r_imq = 0.5000` and `step_scale` remains `1.0`.

### 2. Law 2.3 ADA anti-memorization bypass (`exp2`)

`UnifiedV20GANLoss.d_loss` gates `rec.observe_margin_and_scale(...)` on `not eff_cont_cond` (`loss.py:4123`). Overtraining identical norm-less critics (with real `UnifiedV20CriticPenalty`) on a moment-matched finite `N = 8` dataset drives `p_mem -> 1.0` and activates Stage-2 R1 (`stage2_r1_gate = 1.0`) when unconditioned, while leaving `margin_initialized = False`, `ema_margin = 0`, `ema_rt = 0`, `p_mem = 0`, and `stage2_r1_gate = 0` on every step when continuous conditioning `c` is passed to `D(x, c)`.

### 3. Law 2.4 ETC tangent convolution bypass (`exp3`)

`UnifiedV20StepRecord.prepare_step_etc` hard-gates empirical-tangent Gaussian convolution on `batch_size >= 6` (`half >= 3`, `critic.py:1202`) and `p_mem > 0` (`critic.py:1221`). At `B = 8` unconditioned with on-manifold `p_mem = 0.5`, ETC activates (`eff_rho = 0.488`) and measurably perturbs critic logits (`0.0247`). At `B = 2` or `B = 4` (even with `p_mem = 0.5`), and at `B = 8` after continuous-conditioned overtraining (where `p_mem = 0.0`), ETC is a strict 100% no-op (`etc_active = False`, zero logit perturbation).

### 4. CondFiber Bank bypass & `B = 2` deterministic-target bipolar splitting (`exp4`)

`bank.py:21-22` caps the cross-batch CondFiber operator bank at `_MAX_BANK_DC = 32` and `_MAX_BANK_DX = 256`. Any high-dimensional fiber (`d_c > 32` or `d_x > 256`) stays at `0` strata and falls back to bare hollow-diagonal IMQ CMMD (`loss_imq = sum(w * psi_xy) - 0.5 * sum(w * psi_xx)`). At `B = 2` in high-SNR direct mode, orthogonal restoring alignment drops to `cos(-g, orth) = -0.027` (`12.7x` weaker than matched residual mode `-0.347`, and `2.6x` weaker than `B = 16` direct `-0.070`). When paired with an unconditioned random latent `z` on a strictly deterministic target ($`\mathrm{Var}(y \mid c) = 0`$), the `-0.5 * w * psi_xx` fake-fake repulsion pushes outputs apart from zero initialization (`0.0000 -> 0.0212` RMS spread) along a dominant 1D off-manifold bipolar axis (`63.1%` top-1 variance share, `s1 / s2 = 1.66`), while the `z = 0` control exhibits zero splitting.

### 5. Law 4 generator secant trust band & thermal cooling bypass (`exp5`)

Two separate guards suppress Law 4 generator functional controls:

1. `optimizer.py:3795` sets `gen_probe_active = False` whenever `is_cond_fiber = True` (`t1c_cond_initialized`), and the continuous-conditioned `slack` path in `loss.py:4342-4384` never calls `observe_t1c_thermal`, leaving `ema_func_gain = 1.0` and `thermal_scale = 1.0` even under stiff cubic overshoots and exact near-equilibrium convergence.
2. `_attach_unified_v20_generator_hook` (`critic.py:1975-1993`, `recipes.py:3182`) hooks `generator.forward()`. When a trainable adapter is injected via forward hooks into a frozen backbone so `adapter.forward()` is never called directly, `rec._g_probe_cache` stays `None` and secant trust-band probes never run even on unconditional problems (`is_cond_fiber = False`).

### 6. Law 4 Polar Express aspect-ratio mismatch (`exp6`)

In `UnifiedV20Optimizer`, dense matrices scale by $`\sqrt{\max(1, D_{\mathrm{out}} / r)}`$ (`_dense_metrics`) while spatial `Conv2d` critic layers scale by $`\sqrt{\mathrm{ar}_d / k_{\mathrm{eff}}}`$ (`_spatial_conv_polar_metrics`, with $`k_{\mathrm{eff}} = 9`$ for `3x3` kernels and $`\mathrm{ar}_d \in [0.5, 2.0]`$). For a tall low-rank LoRA `up.weight` of shape `(2048, 16)` ($`\sqrt{128} = 11.31`$) paired with a `3x3` `Conv2d` critic at native `d_lr_mult = 1.5` ($`1.5 \sqrt{2/9} = 0.707`$), the generator takes `16.0x` larger spectral steps (`22.6x` at `ar_d = 1.0`). Uniformly scaling down `lr` by `0.1x` tames `up.weight` (`up_frob: 1.67 -> 0.17`) but puts the `3x3` critic to sleep (`mean_conv_rel_weight_move = 0.014`, `probe_logit_gap = 0.0063`), whereas decoupling `d_lr_mult = 16.0` keeps `up.weight` tame (`0.17`) while restoring full critic wakefulness (`conv_move = 0.149`, `gap = 0.304`).

## Reproduce on CPU

```sh
# Run all 6 coverage probes (~9s on CPU, zero GPU)
CUDA_VISIBLE_DEVICES="" python experiments/probe_unified_v20_slider_coverage.py

# Run individual probes or emit structured JSON
CUDA_VISIBLE_DEVICES="" python experiments/probe_unified_v20_slider_coverage.py --only exp1 exp6 --json

# Run the CPU pytest coverage-capture suite
CUDA_VISIBLE_DEVICES="" pytest -q tests/test_unified_v20_slider_coverage_probes.py
```
