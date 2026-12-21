# `unified_v22` Research Direction: Closing the Rev-27 Slider/Small-Batch Stretch Frontier and Tier-2 Anisotropy

**Date:** 2026-12-18  
**Baseline:** `unified-v21` (`v0.19.0`, default recipe, qualified at clean commit `28e07bfc8`, `source_digest` `621e4b829026`)  
**Hardware cohort:** Matched Colab `NVIDIA L4` (`bf16_channels_last`, `driver 580.82.07`, `compute_cap 8.9`, `PyTorch 2.14.1+cu130`)  
**Authoritative evidence:** [Current leaderboard](forge/technique-inventory.md) · [Unified family scorecard](forge/families/unified.md) · [Unresolved problems](forge/problems.md) · [Promotion snapshot](forge/technique-evidence/ced38a411fcb3e24f0fb0ff29bca83de0ab52cf00e253c86fdf24fe14d41ee84.json)

---

## 1. Audited `unified_v21` Baseline and Scope

`unified_v21` (`v0.19.0`) resolved all five empirically confirmed slider-adapter Law gaps from PR #748 (leaving Gap 6 untouched after real-training falsification) plus two upstream regressions surfaced during the full sweep (multi-stratum DDGAN pooling in `loss.py` and PR #745 wide-Linear BF16 Part-B finite-difference ULP underflow in `prior.py`), while leaving `particlegan/_unified_v20/` byte-for-byte identical to pre-campaign `origin/develop`.

On canonical matched `NVIDIA L4` (`28e07bfc8`, 100% `certificate_validated=True`, `0` `INCOMPLETE`, `0` `INVALID`):

| Suite / Slice | `unified-v20` (L4) | `unified-v21` (`28e07bfc8`, L4) | Delta |
| --- | --- | --- | --- |
| **`discriminator_stability` rev 27 (78 tasks)** | 65 PASS · 12 FAIL · 1 BLOCKED | **69 PASS · 8 FAIL · 1 BLOCKED** | **+4 net wins, 0 regressions** |
| ├─ Tier 1 required (14) | 11/14 PASS | **14/14 PASS** | **+3** (`carrier_lockdown`, `fiber_bipolar_det`, `secant_and_thermal`) |
| ├─ Tier 1 stretch (4) | 4/4 PASS | **4/4 PASS** | `0` |
| ├─ Tier 2 diagnostic (1) | 1/1 PASS | **1/1 PASS** | `0` |
| ├─ Tier 2 required (28) | 27/28 PASS | **27/28 PASS** | `0` (`vector_anisotropic` only remaining required FAIL) |
| ├─ Tier 2 stretch (15) | 9/15 PASS · 1 BLOCKED | **10/15 PASS · 1 BLOCKED** | **+1** (`highd_cond_fiber_bank`; `grid25_convergence_efficiency` A6000-only) |
| ├─ Tier 3 required (3) | 3/3 PASS | **3/3 PASS** | `0` |
| └─ Tier 4 stretch (13) | 10/13 PASS | **10/13 PASS** | `0` |
| **Fixed 77-test full-suite inventory** | 64 PASS · 12 FAIL · 1 BLOCKED | **68 PASS · 8 FAIL · 1 BLOCKED** | **+4 net wins** (`105/110` view requirements) |
| **`aligned-laws-v5` diagnostic (27 tasks)** | 21 PASS · 5 FAIL · 1 BLOCKED | **21 PASS · 5 FAIL · 1 BLOCKED** | **0 diffs** (`dcgan_performance_r256` L4 VRAM-BLOCKED) |
| **Rev-26 comparison NVML energy (71 tasks)** | `561.30 kJ` (`65/71` PASS) | **`547.01 kJ`** (`65/71` PASS) | **`-14.29 kJ` (`-2.5%`)** |

**Calibration & adoption disclosure:** Forge calibration remains `BLOCKED` (`default_adoption: false` in [family-current-v1.json](../configs/forge/selections/family-current-v1.json)). The three open rev-27 stretch failures below were intentionally preserved as honest numerical FAILs rather than overfitted with late-stage crutches.

---

## 2. Primary `unified_v22` Target: The 3 Open Rev-27 Slider & Small-Batch Stretch Benchmarks

On the 7 new cross-family `slider_coverage_rev27` tasks, `unified-v20` scored `0/7` PASS while `unified-v21` scored `4/7` PASS (all 3/3 Tier-1 required + Tier-2 `cap_highd_cond_fiber_bank`). All three remaining failures sit in critic/penalty/optimizer mechanics (`particlegan/_unified_v21/{critic,penalty,optimizer}.py`), while `bank.py` and `loss.py` already clear every bank/fiber task cleanly.

### 2.1 `slider_adapter_combined_stretch` (Tier 4 Stretch — Closest Win)

- **Receipt:** `d99e8891c1564375a25f2f35d4e98f95` ([task card](../configs/forge/tasks/slider_adapter_combined_stretch.json))
- **Observed L4 outcome:** **9/24 observations PASS**, including **4/5 late checks** (`s=1267, 1334, 1400, 1467, 1600` PASS; `final_min_margin = +0.059`, `suffix_min_margin = -0.0575`).
  - Passing metrics at `s=1600`: `combined_rel_delta_l2_err = 0.1161` (`<= 0.25`), `combined_delta_cos = 0.9955` (`>= 0.94`), `combined_critic_slope_med = 0.0170` (`>= 0.01`), `combined_orth_z_spread_ratio = 0.0140` (`<= 0.08`), `combined_spurious_z_spread_ratio = 0.0157` (`<= 0.10`), `combined_overshoot_frac = 0.0181` (`<= 0.05`), `combined_acc_gap = 0.125` (`<= 0.30`), `combined_r_v = 0.3381` (`<= 0.45`), `combined_min_step_scale = 1.00`.
  - **Single failing bound:** `combined_r_v = 0.4759` vs `<= 0.45` at step `s=1534` (`+0.0259` overshoot on one checkpoint).
- **Root cause:** At `N=64, B=2`, the finite held-out vs train carrier mean shift ($`\|\bar{c}_{\text{tr}} - \bar{c}_{\text{te}}\| \approx 0.874`$) interacts with the normless conditional critic's carrier baseline $`g(c)`$. Stage B4-1's Charbonnier carrier-chord gauge (`0.30` same-sign midpoint + `0.70` `(1/3, 2/3)` `live_mix` chord in `penalty.py`) cut the suffix miss **16×** (`-0.349 -> -0.0575`), but a single high-variance `B=2` step still pushes `D(x_tr, c_tr) - D(x_te, c_te)` transiently above `0.45 * (D(x_tr) - D(x_fake))` because equilibrium `m_fk - m_te ~ 0.0015` is small relative to residual `std(g(c))`.
- **`unified_v22` design direction:**
  1. **Pair-contrastive / carrier-baseline invariance on `D(x, c)`:** Instead of relying purely on scalar `(1/3, 2/3)` chord magnitudes at `B=2`, add a zero-mean carrier-shift invariance penalty on the shared midpoint $`x_{\text{mid}} = \tfrac{1}{2}(x_r + x_f)`$ across rolled conditions $`D(x_{\text{mid}}, c) - D(x_{\text{mid}}, \text{roll}(c, 1))`$ (or pair-centered difference between real/fake at fixed `c`), directly damping $`\|\nabla_c D(x_{\text{mid}}, c)\|`$ without flattening $`\|\nabla_x D\|`$.
  2. **Verify joint invariant:** Must preserve `combined_critic_slope_med >= 0.01`, `combined_acc_gap <= 0.30`, and `0.00e+00` bit-exact parity for `B >= 8`, unconditioned tasks, and non-spatial MLPs.

### 2.2 `cap_cond_finite_sample_memorization` (Tier 2 Stretch — Narrow-Critic Cliff)

- **Receipt:** `714c06be0ae94f68a24fa9e4ebf3e928` ([task card](../configs/forge/tasks/cap_cond_finite_sample_memorization.json))
- **Observed L4 outcome:** `arm_a` PASS (`corr=0.8027, fid=27.89, r_v=0.0123`), `arm_c` PASS (`corr=0.838, fid=29.8, r_v=0.397, acc_gap=0.1055`), `arm_b_cond_color_corr = 0.7577` PASS (`>= 0.65`).
  - **Failing bounds (Arm B only, narrow `ch=24` `N=256`):** `arm_b_feature_fid = 57.76` (`<= 55.0`) and `arm_b_r_v = 0.6099` (`<= 0.55`).
- **Root cause:** `arm_b` (`base_ch=24`, `max_spatial_m=48`) hits the exact hard `spatial_cap == 0` cutoff AND runs 2-arg conditioned `D(x, c)` where Stage-1 ETC is currently disabled (`len(args) == 1` guard in `critic.py`, because perturbing `x` along chords from unrelated `c_j` destroys `(x, c)` pairing). Stage B4-2 added a gentle narrow-critic Stage-2 `Cov-R1` (`lip_lo=0.08, 0.20x/0.25x`), which improved `arm_b_corr` (`0.737 -> 0.758`) and earlier FID (`60.5 @ 1400`) on L4 BF16, but traded `arm_b_r_v` (`0.494` in B3 → `0.610` in B4) against FID (`57.41 -> 57.76`) because `arm_b` lacks a condition-preserving Stage-1 regularizer and still relies on a sharp `spatial_cap` regime jump.
- **`unified_v22` design direction:**
  1. **Condition-matched Stage-1 ETC for `D(x, c)`:** Extend `_unified_v21_critic_pre_hook` ETC to 2-arg continuous-conditioned critics by forming nearest-condition pairs `(i, j*)` inside the `(x, c)` batch/ring (weighted by condition kernel $`k_c(c_i, c_{j^*})`$ or perturbing along the condition-residualized fiber tangent $`(x_i - m_y(c_i)) - (x_j - m_y(c_j))`$ while holding `c_i` fixed!). That restores true Stage-1 anti-memorization on `D(x, c)` without breaking `(x, c)` pairing.
  2. **Replace the hard `spatial_cap == 0` cliff with a smooth capacity ramp:** Audit the transition between narrow (`ch=24`) and wide (`ch=64`) spatial critics so `arm_b` gets proportionate Stage-2 R1 without over-smoothing FID (`<= 55.0`) or leaking memorization (`r_v <= 0.55`).

### 2.3 `cap_small_batch_critic_generalization` (Tier 2 Stretch — Small-`B` FID vs `r_v` Tradeoff)

- **Receipt:** `7ee2b0045b0b40729c20be71a55fc730` ([task card](../configs/forge/tasks/cap_small_batch_critic_generalization.json))
- **Observed L4 outcome:** Completely cured stock `unified-v20` `B=2` mode collapse (`cov: 0.1 -> 0.9`, `div: 0.369 -> 0.926`, `FID: 5993 -> 76.37`, `finite_b2_r_v = 0.039`, `finite_b2_acc_gap = 0.0078`) and cured `finite_b4_r_v` (`0.862 -> 0.305`, PASS 4/4 `s=2600..3200`).
  - **Failing bounds:** `finite_b4_feature_fid = 66.59` (`<= 45.0`; was `36.5` in B3 before B4-3's stronger `brake_sb`/`Cov-R1` tradeoff), `finite_b2_feature_fid = 76.37` (`<= 45.0`, dipped to `46.7 @ 2600` then spiked `152.4 @ 3000` with transient `cov=0.7`), and `stream_b4` suffix (`42.7 @ 3200`).
- **Root cause:** Comparing Stage B3 (`7cab7f18`: `finite_b4_fid = 36.5` PASS, `finite_b4_r_v = 0.862` FAIL) against Stage B4 (`b1f76c9d`/`7ee2b004`: `finite_b4_r_v = 0.305` PASS, `finite_b4_fid = 66.59` FAIL) exposes a clean coupled tradeoff at `B in {2, 4}`:
  - Stronger on-manifold critic braking (`knee=0.75, temp=0.30`) and slower `B < 8` `ema_margin` (`om_m_eff = 0.10 * s_rt`) suppress the `B=4` memorization sawtooth, **but** also throttle the generator's adversarial feature gradient signal (`finite_b4_critic_slope_med = 0.0625`), slowing FID convergence from `36.5` to `66.6`.
  - At `B=2`, `sb_m` (`b1_sb = 0.65`) plus `1:1` SDE step scaling (`sqrt(0.5)`) keeps `r_v = 0.039` rock-solid, but `_etc_ring` (`64` samples) still suffers intermittent `B=2` bad-pair shocks (causing the `s=3000` `FID=152.4, cov=0.7` excursion).
- **`unified_v22` design direction:**
  1. **Decouple `D` anti-memorization from `D` feature-gradient starvation at `B=4`:** Preserve B3's `finite_b4_fid <= 45` trajectory while eliminating the `r_v` sawtooth via **feature-space / ring-averaged `q_mean` & `ema_rt` estimation** (evaluating memorization sensors over a sliding micro-buffer of recent real/fake logits instead of only `B=4` single-step logits, cutting sensor variance by `~8x` without adding EMA lag or extra critic braking!).
  2. **Stabilize `B=2` ETC & generator step variance:** Add outlier-trimmed/median chord-length gating inside `_etc_ring` so a single noisy `B=2` pair never triggers a `cov=0.7` shock, and test variance-reduced small-`B` generator updates (e.g., adaptive `b1_sb` coupled to measured step-to-step gradient cosine rather than fixed `0.65`) to push `finite_b2_feature_fid` smoothly below `45` (it already reached `46.7` at `s=2600`!).

---

## 3. Complete Map of Remaining Legacy Failures (Portfolio Prioritization)

Closing all 3 rev-27 stretch tasks above lifts `unified-v22` to **72/78 (`71/77` full-suite)**, leaving **5 legacy rev-26 FAILs** (only **1 required**) plus **5 `aligned-laws-v5` diagnostic FAILs** and **2 hardware-blocked tasks**:

| Task | View / Tier | Receipt (`28e07bfc8`) | Failing Metric(s) vs Gate | Recommended `v22` Priority & Hypothesis |
| --- | --- | --- | --- | --- |
| **`vector_anisotropic`** | rev-27 **T2-required** | `b5a578d3` | `component_core_min_eigen_ratio=0.1325`, `max_component_spill=0.2267`, `core_cov_err=0.6631` | **Priority 2 (High — unlocks 28/28 = 100% Tier 1–3 required!)** Shared Law-1 anisotropic ellipse root cause with `fl_law1_aniso_unequal_modes`. Note `Axiom` and `WFR-Core` pass it; inspect why `unified`'s isotropic `Part B` / local repulsion compresses minor axes of tilted ellipses (`aspect_ratio ~ 8–10x`). |
| **`fl_law1_aniso_unequal_modes`** | rev-27 T4-stretch & `aligned-laws-v5` | `66f354c3` | `modes=7/8`, `precision=0.780 (>=0.85)`, `max_cov_eig_ratio=2.393 (<=2.2)` (`B=16 << P=256`) | **Priority 2 (Paired with `vector_anisotropic`):** Attack jointly via local anisotropic metric/Hessian conditioning in prior transport without hurting `vector_unequal_mass_v2` or `grid100`. |
| **`fl_law3_metric_intrinsic_d64_v2`** | `aligned-laws-v5` diag | `b57c63de` | `final_min_margin=+0.073` (PASS @ 1200), `suffix=-0.070` (`intrinsic_hq=0.912`) | **Priority 3 (Near-pass):** Already passes final step (`+0.073`); minor late-window stability polish on intrinsic 64D orphan transport. |
| **`fl_law3_cond_fiber_tail`** | `aligned-laws-v5` diag | `6d0abd1f` | `final_min_margin=+0.140` (PASS @ 1000), `suffix=-0.085` (`cond_tail_eig_max=1.333`) | **Priority 3 (Near-pass):** Already passes final step (`+0.140`); minor Primal Bank outer-tail covariance stability polish (preserve `cap_cond_secant_and_thermal`). |
| **`fl_law4_cond_swap_deep_critic_v2`** | rev-27 T2-stretch | `83c674c1` | `peak_critic_valley_auc=0.7285 (>=0.85)` (`hq=0.9988, modes=8`) | **Priority 4:** 16-layer skip-free critic spectral conditioning (`WFR-Core` passes); check why deep LeakyReLU critic lags peak valley separation before generator converges. |
| **`global_minima_algebraic_net`** | rev-27 T2-stretch | `70aca7e9` | `algebraic_p99_err=0.221 (<=0.18)` (`rms=0.0266`) | **Priority 4:** 42-param minimal 4-ReLU tail kink accuracy (`symdiff_rms_err=0.0435`); very sensitive to late thermal cooling & ReLU boundary sharpening. |
| **`model_misgan_four_mode` / `v2`** | rev-27 T4-stretch & `aligned-laws-v5` | `b89a0bad` / `2ba8e765` | `v1: hq=0.432, ambig_mass_tv=0.308`; `v2: hq=1.0, ambig_hq=0.904, ambig_mass_tv=0.197` | **Priority 4:** 3-pair MisGAN coupled mask+data+imputer balance (`v2` is already close on `ambig_mass_tv`). |
| **`fl_law1_chart_smooth_and_atomic`** | `aligned-laws-v5` diag | `2d039843` | `saddle_bary_hq=0.6237 (>=0.72)` (`interp_hq=0.985, endpoint_hq=1.0`) | **Priority 4:** Barycentric curvature chart tension vs noisy-atom preservation. |
| **`grid25_convergence_efficiency`** | rev-27 T2-stretch | `1bf0c2b0` | **BLOCKED on L4** (requires dedicated `RTX A6000` NVML) | **Infra / Hardware:** Measure on idle dedicated RTX A6000 alongside uncontended `ops/refresh_leaderboard.py energy`. |
| **`dcgan_performance_r256`** | `aligned-laws-v5` diag | VRAM-BLOCKED | **BLOCKED on L4** (`24576 > 23034 MiB`) | **Infra / Hardware:** Measure on `>= 24 GiB` GPU (A100 / dedicated RTX A6000) to populate `DCGAN r256 ms/step` & Pareto energy rows. |

---

## 4. Recommended `unified_v22` Execution Plan and Invariants

### Phased Execution Sequence
1. **Phase 1 — 7/7 Rev-27 Slider & Small-Batch Closure (Colab L4, fast loop):**
   - Fork immutable `particlegan/_unified_v22/` from `particlegan/_unified_v21/` (keeping `_unified_v21/` and `_unified_v20/` untouched byte-for-byte).
   - Target `slider_adapter_combined_stretch` (carrier-shift midpoint invariance), `cap_cond_finite_sample_memorization` (condition-matched Stage-1 ETC + smooth `spatial_cap`), and `cap_small_batch_critic_generalization` (micro-buffered small-`B` memorization sensor + trimmed `_etc_ring` + adaptive `b1_sb`) in that order.
   - Gate on **7/7 certified canonical L4 PASS** on `slider_coverage_rev27` (preserving `0.00e+00` bit-exact `v21` parity on all `B >= 8` unconditioned tasks and all 4 DDGAN chains) before running the full sweep.
2. **Phase 2 — 100% Tier 1–3 Required Qualification:**
   - Isolate and fix the Law-1 anisotropic ellipse defect on `vector_anisotropic` (T2-required) + `fl_law1_aniso_unequal_modes` (T4-stretch).
   - Verify **zero regressions** on `vector_unequal_mass_v2`, `vector_unequal_width`, `ring16_acquisition_v2`, `grid100*`, and `aligned-laws-v5`.
   - Achieving Phases 1 + 2 yields **74/78 (`73/77` full-suite) PASS** and **45/45 (100%) required tasks across Tiers 1–3** (`14/14` T1, `28/28` T2, `3/3` T3).
3. **Phase 3 — Uncontended Energy Pareto, Calibration & Independent Confirmation:**
   - Run uncontended `ops/refresh_leaderboard.py energy --ideas unified-v21 unified-v22` + `dcgan_performance_r256` + `grid25_convergence_efficiency` on dedicated hardware to close Pareto coverage.
   - Advance Forge calibration criteria and untouched task-level holdouts before claiming scientific superiority or `default_adoption: true`.

### Non-Negotiable Engineering & Scientific Invariants (`AGENTS.md` / `EXPERIMENTATION.md`)
- **Immutability:** Never modify `particlegan/_unified_v20/` or `particlegan/_unified_v21/`; ship every new formulation under `particlegan/_unified_v22/` with explicit recipe delta and bumped checkpoint schema where state changes.
- **No shortcuts:** Zero `eigh`/`eigvalsh`/`svd`/`svdvals`/`pinv`, strictly clock-free (`clockfree.source_audit` clean), zero task-host repairs, zero gate softening, protocol seed `0` only (no seed searches), strict checkpoint validation & fresh-process continuation across every new activation boundary.
- **Matched cohorts & honest grades:** Never mix `T4` FP32, `L4` BF16, and `A6000` cohorts in one qualification claim; run `ops/refresh_leaderboard.py promote` natively on the execution GPU cohort (`local9` artifact trees live on disk) so every promoted snapshot passes independent regrading with `0` `INVALID` and `0` `INCOMPLETE`.
- **Separate CI hygiene follow-up:** Audit the 5 pre-existing unrelated CPU tests (`test_minimal.py`, `test_adversarial_tier_a_stress.py`, `test_solvability_bigan.py`, `test_p3_game_dynamics.py`) that exhibited numeric trajectory drift on `torch-2.16.0+cpu` so `.github/workflows/tests.yml` can unpin `<2.16`.

---

## 5. Reproduction & Planning Commands

```sh
# Inspect unified-v21's audited rev-27 & aligned-laws-v5 coverage
python -m experiments.forge plan unified-v21 --view discriminator_stability --through-tier 4 --device cuda --cuda-model "NVIDIA L4"
python -m experiments.forge plan unified-v21 --view slider_coverage_rev27 --through-tier 1 --device cuda --cuda-model "NVIDIA L4"

# Check leaderboard status, Pareto energy gaps, and live publication surfaces
python ops/refresh_leaderboard.py status --check-pr
python ops/refresh_leaderboard.py verify --no-pr
```
