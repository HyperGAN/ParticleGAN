"""Unified-v22 Energy-Optimal 4-Law Equilibrated Optimizer (`unified_v22_equil`).

Closes the Law-4 mathematical defects identified in the Four-Laws audit while preserving
zero-SVD, zero-`pinv`, zero-`autograd.grad`, zero-extra-sync GPU efficiency:
1. **D-02 Exact FP32 Quintic Polar (`m <= 256`) & Rank-1 Norm Cap:**
   - Runs both Tikhonov-smoothed and unsmoothed (`s=0`) 5-step Quintic Newton-Schulz polar
     kernels in exact FP32 for all ``m <= 256`` (BF16 strictly for ``m > 256`` on CUDA),
     eliminating the ``m = 64..256`` BF16 off-diagonal leakage when ``smoothing == 0`` or
     ``fg_damp`` fades Tikhonov smoothing to zero.
   - Caps ``(target_frob / out_frob).clamp_max(1.15)`` uniformly across all branches so
     rank-1 / rank-deficient updates keep ``sigma_1 <= 1.25`` (never ``sqrt(m)`` blowup).
2. **D-03 Exact Scale-Safe Norms & 1D Invariance (`1e-37` Safe):**
   - Uses ``amax``-factored norms across neural-G, slow, prior, and generator-free critic
     paths (no FP32 ``1e-25`` norm underflow).
   - Removes unscaled additive ``eps`` from all 1D normalization denominators so 1D vector
     parameters maintain exact degree-0 scale invariance down to ``1e-37``.
3. **Strict `_conv_layouts` Dispatch, `1x1 == 2D Linear` & 2D-Reshaped Spatial Conv Polar NS:**
   - Classifies spatial convolutions strictly via registered ``_conv_layouts`` (never raw
     ``p.ndim == 4``), routing ungrouped ``1x1 Conv2d`` through the exact ``2D Linear``
     geometry (G 5-step Quintic NS, D spectral-safe Frobenius + exact-deadband Schatten-6
     with zero-sync Frobenius short-circuit).
   - Universally routes ungrouped spatial ``Conv2d`` / ``ConvTranspose2d`` with
     ``min(c0, c1 * kh * kw) >= 2`` through single-matrix native-layout ``(c0, c1 * kh * kw)``
     5-step Quintic Polar NS (0 B/param critic tensor state; Tikhonov ``post_settle=False``):
     G uses ``sqrt(ar_eff)`` when contracting (``sqrt(max(1, out / (in * k_eff)))`` otherwise)
     and D uses ``sqrt(ar_d / k_eff)`` with symmetric channel-ratio bounds ``ar_d in [0.50, 2.0]``,
     ``critic_dom_gate`` modulation, and exact-deadband Schatten-6 spectral ceiling
     ``tau * sqrt(max(1, ar_d)) * k_eff^0.25`` (keeping grouped/depthwise convs and ``m_dim == 1``
     spatial heads on the 0-NS Frobenius ``_conv_metrics`` path).
   - Preserves Riemannian BatchNorm scale gauges on critic ``_BatchNorm.weight`` (lower-bound
     sphere floor ``rms >= 0.50`` with inward-radial gradient projection below ``rms = 0.55``,
     preserving R1's natural early damping valve while blocking late radial collapse) and pre-BN
     ``bias=None`` spatial ``Conv2d`` weights (exact Frobenius-norm preservation across Polar NS
     steps) with zero new state and zero extra GPU-CPU syncs.
4. **D-04 Smooth ``C^1`` Trust Band, Verified Iterative Backtracking & Mode-Matched Probes:**
   - Exact ``C^1``-smooth ``_band_scale`` with exact ``1.0`` deadband (``0`` extra forwards
     inside the deadband) and up to 4-step verified iterative backtracking whenever
     ``alpha != 1.0`` (``0`` post-rescale overshoots on saturating or superlinear maps).
   - Scale-homogeneous ``coord_scale`` (no fixed ``0.05`` floor) relative to tracked
     ``ema_data_scale``, plus mode-matched ``eval()`` ``y_pre`` capture before generator
     updates for custom training-masked generators.
5. **D-05 Ceiling-Free Degree-0, Non-Stationary Shock Recovery & Depth-Gated Critic Polar:**
   - Uses an exact degree-1 Huber-clamped fast scale envelope (`0.5x..2.0x` per step) with
     non-magnitude shock/off-manifold peak relaxation, preserving exact trajectory degree-0
     across 24+ decades, continuous stationary equilibrium settling, and rapid recovery from
     both multi-step ``1e9x`` spikes and ``1000x`` downward target-scale shocks.
   - Applies exact depth-covariant scale gauge transport (`W_l <- r^(1/L) W_l`, `b_l <- r^(l/L) b_l`,
     critic `b_D <- r b_D`) strictly on confirmed sustained downward target-scale shifts (`0` identically
     on all stationary tasks and isolated spikes), paired with a contracting-aware secant trust band
     and scale-equivariant `ds_drop` functional-gain floor.
   - Enables depth-gated batched FP32 Polar-Then-Settle (`n_deep >= 8` non-spatial `m >= 2` layers,
     `depth_sc = 1 / sqrt(n_deep / 4)`) with exact 2D-Linear vs ungrouped `1x1 Conv2d` parity and
     deadband Schatten-6 on deep critics, while keeping all shallow critics and spatial Conv2d DCGAN
     critics at ``0`` Critic NS and ``0.0 B/p`` GPU state.
6. **Law 4.1/4.3 Late-Step Equilibrium Settling & Contracting Conv Conditioning (`unified-v22`):**
   - Floors spatial convolution aspect ratio at the standard ``2:1`` decoder halving ratio
     (``max(0.50, out_ch / in_ch)``) in ``_conv_metrics``, leaving all encoder and interior
     ``C -> C/2`` stages untouched while preventing extreme ``>2:1`` contraction chokepoints on
     low-channel RGB output heads (zero GPU state, zero NS, zero extra compute).
   - Relaxes generator peak envelope cleanly on multi-objective non-simplicial/non-cond-fiber
     steps (``_protected.shape[0] >= 2``, where the single-objective secant trust band is inactive
     and initial auxiliary reconstruction peaks otherwise lock adversarial updates), while keeping
     exact ``1x..8x`` stationary/cold-wakeup settling memory on all single-objective, simplicial,
     and conditional-fiber tasks.
   - Applies clock-free, scale-homogeneous deep-Nash equilibrium settling strictly when
     ``|ema_margin| < 0.020`` and ``ema_push_res < 0.042`` (computed after the single batched
     ``_apply_flushed_ema_values`` sync for zero extra GPU-CPU syncs): harmonizes critic settling
     across hidden matrices, ``m=1`` readout hyperplanes, and 1D biases, and restores equilibrium
     settling on deep non-stiff low-``ema_fg`` generators via depth-gated Polar-Then-Settle
     (``n_deep >= 8`` non-spatial ``m >= 2`` layers, preventing compounded Tikhonov minor-axis
     singular-value pinching while keeping shallow networks and spatial Conv2d DCGAN nets untouched).
   - Relaxes spike-locked ``peak_rms`` envelopes smoothly back toward ``_SPIKE_LOCK_RATIO * fast_rms``
     (``8.0 * fast_rms``) across critics, generators, and priors whenever active non-Nash signals hold
     (``ema_push_res > 0.15`` or ``|ema_margin| > 0.025`` with ``s_therm >= 0.5``), curing permanent
     transient R1/logit spike-locks while keeping exact ``0.0`` deadband at deep/near-Nash equilibrium,
     exact ``1x..8x`` settling memory, zero extra syncs, and ``0 B/param`` fast-path tensor state.
"""
from __future__ import annotations

from copy import copy, deepcopy
import math
import random
import struct
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from .._unified_v4.optimizer import _QUINTIC_COEFFS, _smoothstep01


def _compute_d_couple_f(
    rec: Any,
    d_couple_g_pre: float,
    *,
    is_cond_fiber: bool,
    is_small_b: bool,
) -> float:
    """Compute two-player critic coupling factor ``d_couple_f`` (0 extra syncs; exact stock formula when uncond B>=16)."""
    if not getattr(rec, "margin_initialized", False):
        return 1.0
    ema_m = float(getattr(rec, "ema_margin", 0.0))
    m_lo = _smoothstep01((ema_m - 0.28) / 0.22)
    m_hi = _smoothstep01((1.40 - ema_m) / 0.30)
    if is_cond_fiber or is_small_b:
        cur_pr = float(getattr(rec, "ema_push_res", 1.0))
        if math.isfinite(cur_pr):
            onman_hi = _smoothstep01((0.35 - cur_pr) / 0.15)
            if onman_hi > m_hi:
                m_hi = onman_hi
    m_gate = m_lo * m_hi
    return (1.0 - m_gate) + m_gate * d_couple_g_pre
from .critic import _eval_v22_probe_forward as _eval_probe_forward
from .._unified_v11.optimizer import (
    UnifiedV11EquilibratedOptimizer,
    zero_pinv_project_nonascent,
)


def collect_conv1d_layouts(modules: Iterable[Optional[nn.Module]]) -> Dict[int, Tuple[bool, int]]:
    """Map ``id(weight) -> (is_conv_transpose, groups)`` for bound Conv1d / ConvTranspose1d modules."""
    layouts: Dict[int, Tuple[bool, int]] = {}
    for root in modules:
        if not isinstance(root, nn.Module):
            continue
        for child in root.modules():
            if isinstance(child, nn.ConvTranspose1d):
                layouts[id(child.weight)] = (True, int(child.groups))
            elif isinstance(child, nn.Conv1d):
                layouts[id(child.weight)] = (False, int(child.groups))
    return layouts


def collect_conv_layouts(modules: Iterable[Optional[nn.Module]]) -> Dict[int, Tuple[bool, int]]:
    """Map ``id(weight) -> (is_conv_transpose, groups)`` for bound Conv1d/2d & ConvTranspose1d/2d modules."""
    layouts: Dict[int, Tuple[bool, int]] = {}
    for root in modules:
        if not isinstance(root, nn.Module):
            continue
        for child in root.modules():
            if isinstance(child, (nn.ConvTranspose2d, nn.ConvTranspose1d)):
                layouts[id(child.weight)] = (True, int(child.groups))
            elif isinstance(child, (nn.Conv2d, nn.Conv1d)):
                layouts[id(child.weight)] = (False, int(child.groups))
    return layouts

_FLIP_SKETCH_DIM = 67  # Prime -> coprime to all power-of-2 layer widths/strides (268 B total, 0 B/param)
_PEAK_GROWTH_CAP = 4.0  # Legacy cap retained for reference; v21 uses exact 2x Huber-clamped fast scale
_FAST_RATIO_LO = 0.50  # Huber-clamped downward ratio per step (0.5^10 = 1/1024 -> tracks 1000x drop in 10 steps)
_FAST_RATIO_HI = 2.00  # Huber-clamped upward ratio per step (1-step spike <= 2x, 2-step 1e9 spike <= 4x vs v15 16x)
_NONSTAT_PEAK_DECAY = 0.85  # Smooth downward peak relaxation gated strictly by non-magnitude shift/residual signals
_SPIKE_LOCK_RATIO = 8.0  # Stationary off-manifold relaxation floor: cures 500x spike locks without erasing 1x..8x settling memory
_SPIKE_LOCK_GATE_SCALE = 0.40  # Non-equilibrium spike-lock gate scale (1 - 0.15*0.40 = 0.94/step -> 500x relaxes to 8x in ~67 steps)
_SPIKE_LOCK_PUSH_LO = 0.15  # Clears B=128 zero-mean Nash MC floor (~0.125) while catching natural-image ema_push_res (~0.20)
_SPIKE_LOCK_PUSH_WIDTH = 0.10  # Smooth ramp over ema_push_res in [0.15, 0.25]
_SPIKE_LOCK_MARGIN_LO = 0.025  # Clears deep-Nash |ema_margin| < 0.020 (_CRITIC_EQ_MARGIN_HI) with exact 0.0 deadband
_SPIKE_LOCK_MARGIN_WIDTH = 0.075  # Smooth ramp over |ema_margin| in [0.025, 0.100]
_CONV_CONTRACT_RATIO_FLOOR = 0.50  # Standard 2:1 decoder halving floor: avoids extreme >2:1 RGB-head contraction chokepoints
_CONV_EXPAND_RATIO_CEIL = 2.00  # Symmetric 2:1 encoder doubling ceiling: avoids extreme >2:1 RGB-stem expansion overspeed on D
_DEEP_CRITIC_MIN_LAYERS = 8  # Depth-gated Polar-Then-Settle threshold (0 Critic NS on shallow & spatial Conv2d critics)
_DEEP_CRITIC_POLAR_MAX_M = 128  # Exact-FP32 narrow deep-MLP ceiling for critic NS; wider critics use 0-NS spectral-safe Frobenius
_CRITIC_MARGIN_BRAKE_LO = 8.20  # Exact-deadband sigmoid-saturation brake knee (1.0 identically for ema_margin <= 8.2)
_CRITIC_MARGIN_BRAKE_TEMP = 1.00  # Exact logistic saturation temperature: 2 / (1 + exp((ema_margin - lo) / 1.0)) in (0, 1]
_CRITIC_RO_FLIP_LO = 0.15  # Closed-loop critic readout period-2 flip deadband when starved (1.0 for ema_flip_cos >= -0.15)
_CRITIC_RO_FLIP_WIDTH = 0.30  # Smooth ramp over ema_flip_cos in [-0.45, -0.15]
_CRITIC_RO_FLIP_DECAY = 1.20  # Rapid geometric contraction under backbone-starving period-2 readout flip
_CRITIC_RO_STARVE_RATIO = 250.0  # Readout/backbone per-entry grad-RMS starvation threshold (healthy DCGAN <= 16x, ViT <= 69x)
_CRITIC_RO_REC_LO = -0.50  # Fast-recovery ramp start over ema_flip_cos in [-0.50, -0.10]
_CRITIC_RO_REC_WIDTH = 0.40  # Smooth recovery ramp over ema_flip_cos in [-0.50, -0.10]
_CRITIC_RO_REC_RATE = 0.10  # Fast recovery rate back toward 1.0 once backbone is active and non-flipping
_CRITIC_RO_REC_MIN_RATE = 0.02  # Unconditional readout recovery floor when unstarved (never latches d_score relative to backbone)
_CRITIC_RO_BIAS_GAIN_FLOOR = 0.25  # Floor on scalar readout bias gain so bias keeps logit-mean tracking authority when weight damps
_SCALAR_BIAS_COH_FLOOR = 0.35  # Scalar logit-bias coherence floor paired with cross-layer ref_t smoothing (capped at 0.50*peak_new, matching v17 & gen-free path)
_CRITIC_RO_GAIN_FLOOR = 1e-4  # Absolute safety lower bound on readout trust gain (per-param floor is sqrt(1/fan_in))
_CRITIC_WHOLE_FLIP_LO = 0.60  # Unstarved whole-critic period-2 bounce deadband (1.0 for ema_flip_cos >= -0.60; clears Zero-Norm -0.44)
_CRITIC_WHOLE_FLIP_WIDTH = 0.25  # Smooth ramp over ema_flip_cos in [-0.85, -0.60] (catches -0.74..-0.98 backbone+readout bounce)
_CRITIC_WHOLE_FLIP_DECAY = 0.08  # Gentle uniform whole-critic contraction (~15-20 steps; preserves 1:1 d_score:backbone ratio)
_CRITIC_WHOLE_FLIP_FLOOR = 0.50  # Zero-state scalar whole-critic LR floor for moderate bounce (cos >= -0.92; preserves fast wakeup)
_CRITIC_WHOLE_SEVERE_LO = 0.92  # Severe antipodal period-2 bang-bang onset (0.50 identically for ema_flip_cos >= -0.92)
_CRITIC_WHOLE_SEVERE_WIDTH = 0.06  # Smooth log-floor ramp over ema_flip_cos in [-0.98, -0.92] (cures high-scale & smooth_vit bounce)
_CRITIC_WHOLE_SEVERE_FLOOR = 0.10  # Zero-state scalar floor under sustained pure antipodal bounce (0 B/param, 100% fast path)
_CRITIC_WHOLE_REC_LO = -0.45  # Whole-critic recovery ramp start over [-0.45, -0.10] ([-0.60, -0.45] quiet settling band)
_CRITIC_WHOLE_REC_WIDTH = 0.35  # Smooth whole-critic recovery ramp width
_CRITIC_WHOLE_REC_RATE = 0.06  # Smooth whole-critic recovery rate back toward 1.0 once bounce clears
_GEN_FG_FLOOR = 0.005  # Uncensored generator functional-gain floor (below 0.05 so smooth high-Jacobian nets avoid self-lock)
_GEN_STIFF_ABS_HI = 0.015  # Severe floor-overshoot stiffness ramp start (0.0 at ema_fg_rel >= 0.015, 1.0 at <= 0.010)
_GEN_STIFF_ABS_WIDTH = 0.005  # Smooth ramp width over ema_fg_rel in [0.010, 0.015] matching stiff pre_gain * raw_coh handoff
_GEN_STIFF_PRE_FLOOR = 0.035  # Stiff-mode pre-gain floor compensating coh ~ 0.28 so stiff steps stay near delta_g_max
_GEN_FG_REC_HEADROOM = 1.20  # Relative unmasked headroom (free_ratio / ema_fg) required to recover generator ema_func_gain
_GEN_FG_REC_MARGIN = 0.85  # Target 85% of unmasked free_ratio so recovery settles inside trust band without chatter
_GEN_FG_REC_BETA = 0.98  # Stationary recovery EMA (~50-step climb vs. 0.70 ~2-step contraction; 0.90 during shocks)
_REL_SMOOTH_MAX = 0.50
_REL_SMOOTH_GEN = 1.0  # Two-player mean-Frobenius settling multiplier for generators/encoders
_REL_SMOOTH_CRITIC = 2.5  # Two-player mean-Frobenius settling multiplier for neural-G critics
_CRITIC_EQ_REL_BOOST = 10.0  # Deep-Nash equilibrium critic settling boost (0 identically off-equilibrium)
_CRITIC_EQ_MARGIN_HI = 0.020  # Deep-Nash |ema_margin| upper threshold (smoothly ramps over 0.005..0.020)
_CRITIC_EQ_MARGIN_WIDTH = 0.015
_CRITIC_EQ_PUSH_HI = 0.042  # Deep-Nash ema_push_res upper threshold (smoothly ramps over 0.020..0.042)
_CRITIC_EQ_PUSH_WIDTH = 0.022
_CRITIC_DOM_SPATIAL_M_LO = 48.0  # Network-level overparameterized spatial critic ramp (48..128 -> 0..1)
_CRITIC_DOM_SPATIAL_M_WIDTH = 80.0
_CRITIC_DOM_PUSH_HI = 0.35  # On-manifold critic dominance ramp on ema_push_res (0.35 -> 0.20)
_CRITIC_DOM_PUSH_WIDTH = 0.15
_CRITIC_DOM_MARGIN_LO = -0.04  # On-manifold non-starvation critic dominance ramp on ema_margin (-0.04 -> 0.00)
_CRITIC_DOM_MARGIN_WIDTH = 0.04
_CRITIC_DOM_PMEM_LO = 0.25
_CRITIC_DOM_PMEM_WIDTH = 0.40
_CRITIC_DOM_MG_POW_DELTA = 0.25  # Uniformly shifts spatial Conv2d m_g exponent from 0.25 -> 0.00 (width-invariant)
_REL_SMOOTH_GF_CRITIC = 14.0  # Per-param relative settling multiplier for generator-free critics
_REL_SMOOTH_PRIOR_REF = 1.0  # Coupled prior scale reference multiplier on mean-Frobenius scale S_mean
_CRITIC_SCHATTEN6_LAM = 0.25
_CRITIC_SCHATTEN6_TAU = 2.0
_CRITIC_SCHATTEN6_BAND = 0.25
_S6_POWER_DEADBAND_MULT = 0.95  # Conservative 5% safety cushion below tau * s6_scale for 1-step power-iter deadband
_BAND_C1_WIDTH = 0.05

# Spec O (O1): H1 Asymmetric G-Only 4-Quadrant HBSM + H4 Wiener Noise-Floor-Subtracted SNR Settling
_H1_SKETCH_DIM = 256  # 1 KB global CountSketch on opt_g (0 B/param)
_H1_WIDE_ELEM_THRESH = 131_072  # 3E-D2 hard Law-4 DRAM cap (~256 KB BF16/layer): layers >131K elems stay zero-state (276 KB on dcgan_r256)
_H1_MAX_ELEM = _H1_WIDE_ELEM_THRESH
_H1_EMA_SKETCH_BETA = 0.65  # Matches _H1_BETA_M for causal 1 KB CountSketch EMA cosine gate
_H1_BETA_M = 0.65
_H1_BETA_V = 0.85
_H1_NOISE_FLOOR = (1.0 - _H1_BETA_M) / (1.0 + _H1_BETA_M)  # Exact i.i.d. white-noise E[||m||^2]/E[||g||^2] = 0.212121...
_H4_WIENER_SW = 0.45

# Spec O (O2): H3 Schatten-8 Pre-Scaled Polar Express (2026) CPU-verified coefficient tables (safety=1.01)
_PE_2STEP_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (4.403080, -9.197913, 5.978162),
    (1.946435, -1.327271, 0.382807),
)
_PE_3STEP_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (6.685520, -17.811270, 12.619541),
    (2.512737, -1.819543, 0.419863),
    (1.926979, -1.306616, 0.380705),
)
_PE_4STEP_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (7.492823, -20.916399, 15.034212),
    (3.808538, -3.114728, 0.670389),
    (2.644766, -1.926886, 0.431507),
    (1.958879, -1.340342, 0.384143),
)
_PE_5STEP_AMSEL_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.205160, -22.901935, 16.460725),
    (4.066395, -2.861154, 0.518400),
    (3.909595, -2.823352, 0.525037),
    (3.285564, -2.415302, 0.485294),
    (2.300652, -1.668904, 0.418807),
)
_PE_COEFF_BY_STEPS: Dict[int, Tuple[Tuple[float, float, float], ...]] = {
    2: _PE_2STEP_COEFFS,
    3: _PE_3STEP_COEFFS,
    4: _PE_4STEP_COEFFS,
    5: _PE_5STEP_AMSEL_COEFFS,
}

_EYE_CACHE: Dict[Tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_EYE_3D_CACHE: Dict[Tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_F32_MAX = 3.4028234663852886e38


def _f32(val: float) -> float:
    """Round a finite Python float to exact IEEE-754 float32 for bit-exact host/checkpoint parity."""
    if not math.isfinite(val):
        return val
    if val > _F32_MAX:
        return _F32_MAX
    if val < -_F32_MAX:
        return -_F32_MAX
    return float(struct.unpack("f", struct.pack("f", val))[0])


def _pack_scalar_vec(vals: List[float], ref: torch.Tensor) -> float | torch.Tensor:
    """Return a Python float when all values match (0 ATen ops), else a zero-sync stacked device vector."""
    v0 = vals[0]
    if len(vals) == 1 or all(v == v0 for v in vals):
        return v0
    return torch.stack([ref.new_full((), v) for v in vals])


def _cached_eye(m_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, m_dim, dtype)
    eye = _EYE_CACHE.get(key)
    if eye is None:
        eye = torch.eye(m_dim, device=device, dtype=dtype)
        if len(_EYE_CACHE) < 128:
            _EYE_CACHE[key] = eye
    return eye


def _cached_eye_3d(m_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, m_dim, dtype)
    eye = _EYE_3D_CACHE.get(key)
    if eye is None:
        eye = _cached_eye(m_dim, device, dtype).unsqueeze(0)
        if len(_EYE_3D_CACHE) < 128:
            _EYE_3D_CACHE[key] = eye
    return eye


def _scale_safe_mean_tensors(vals: List[torch.Tensor]) -> torch.Tensor:
    """Exact ``1e-37``-safe, overflow-safe, zero-sync deterministic mean across 0D device tensors."""
    if len(vals) == 1:
        return vals[0]
    stacked = torch.stack(vals)
    v_max = stacked.amax()
    active = v_max > 1e-38
    v_safe = torch.where(active, v_max, torch.ones_like(v_max))
    return torch.where(active, (stacked / v_safe).mean() * v_safe, v_max)


def _huber_peak_f(peak_prev: float, cur_sv: float, p_dec: float) -> float:
    """Exact degree-1, spike-immune Huber-capped scale reference update (Python float)."""
    if peak_prev <= 0.0:
        return cur_sv
    return max(peak_prev * p_dec, min(cur_sv, peak_prev * _PEAK_GROWTH_CAP))


def _update_scale_envelope_f(
    peak_prev: float,
    fast_prev: float,
    cur_sv: float,
    p_dec: float,
    relax_gate: float = 0.0,
    off_gate: float = 0.0,
) -> Tuple[float, float]:
    """Exact degree-1, clock-free Huber-clamped fast scale + non-magnitude shock-relaxing peak envelope (0 B/p)."""
    if fast_prev <= 0.0:
        fast_new = cur_sv
    else:
        lo = fast_prev * _FAST_RATIO_LO
        hi = fast_prev * _FAST_RATIO_HI
        if cur_sv < lo:
            fast_new = lo
        elif cur_sv > hi:
            fast_new = hi
        else:
            fast_new = cur_sv
    if peak_prev <= 0.0:
        return fast_new, fast_new
    p_eff = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * relax_gate) if relax_gate > 0.0 else p_dec
    peak_cand = peak_prev * p_eff
    if off_gate > 0.0:
        floor_off = _SPIKE_LOCK_RATIO * fast_new
        if peak_prev > floor_off:
            p_off = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * off_gate)
            peak_off = max(peak_prev * p_off, floor_off)
            if peak_off < peak_cand:
                peak_cand = peak_off
    peak_new = max(peak_cand, fast_new)
    return peak_new, fast_new


def _huber_peak_t(
    peak_prev: torch.Tensor,
    cur_sv: torch.Tensor,
    valid: torch.Tensor,
    p_dec: float,
) -> torch.Tensor:
    """Exact degree-1, spike-immune Huber-capped scale reference update (zero-sync device tensor)."""
    cur_safe = torch.where(valid, cur_sv, peak_prev.new_zeros(()))
    cur_eff = torch.where(peak_prev > 0.0, torch.minimum(cur_safe, peak_prev * _PEAK_GROWTH_CAP), cur_safe)
    cand = torch.maximum(peak_prev * p_dec, cur_eff)
    return torch.where(valid & torch.isfinite(cand), cand, peak_prev)


def _update_scale_envelope_t(
    peak_prev: torch.Tensor,
    fast_prev: torch.Tensor,
    cur_sv: torch.Tensor,
    valid: torch.Tensor,
    p_dec: float,
    relax_gate: float = 0.0,
    off_gate: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact degree-1, 1e-37-safe zero-sync device-tensor Huber-clamped fast scale + shock-relaxing peak envelope."""
    cur_safe = torch.where(valid, cur_sv, peak_prev.new_zeros(()))
    has_fast = fast_prev > 1e-38
    fast_clamped = cur_safe.clamp(min=fast_prev * _FAST_RATIO_LO, max=fast_prev * _FAST_RATIO_HI)
    fast_cand = torch.where(has_fast, fast_clamped, cur_safe)
    fast_ok = valid & torch.isfinite(fast_cand)
    fast_new = torch.where(fast_ok, fast_cand, fast_prev)

    p_eff = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * relax_gate) if relax_gate > 0.0 else p_dec
    peak_dec = peak_prev * p_eff
    if off_gate > 0.0:
        floor_off = _SPIKE_LOCK_RATIO * fast_new
        p_off = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * off_gate)
        peak_off = torch.where(peak_prev > floor_off, torch.maximum(peak_prev * p_off, floor_off), peak_prev)
        peak_dec = torch.minimum(peak_dec, peak_off)
    peak_cand = torch.where(peak_prev > 1e-38, torch.maximum(peak_dec, fast_new), fast_new)
    peak_ok = valid & torch.isfinite(peak_cand)
    peak_new = torch.where(peak_ok, peak_cand, peak_prev)
    return peak_new, fast_new


def _band_scale(
    delta: float,
    delta_min: float,
    delta_max: float,
    *,
    alpha_max: float = 48.0,
    alpha_min: float = 1e-4,
) -> float:
    """Strictly ``C^2``-smooth trust-band gain with exact ``1.0`` deadband on ``[delta_min, delta_max]``."""
    if not math.isfinite(delta) or delta <= 1e-12:
        return 1.0
    w2 = _BAND_C1_WIDTH * _BAND_C1_WIDTH
    if delta_max > 0.0 and delta > delta_max:
        u = (delta / delta_max) - 1.0
        r_tilde = 1.0 + (u * u * u) / (u * u + w2)
        return float(max(alpha_min, 1.0 / r_tilde))
    if delta_min > 0.0 and delta < delta_min:
        denom_lo = delta + delta_min / max(1.0, alpha_max - 1.0)
        u_lo = (delta_min - delta) / denom_lo
        gain = 1.0 + (u_lo * u_lo * u_lo) / (u_lo * u_lo + w2)
        return float(min(alpha_max, max(1.0, gain)))
    return 1.0


def _select_pe_coeffs(
    pr_min: float, pe_mode: str, fixed_steps: int = 5, m_dim: int = 0, n_dim: int = 0
) -> Tuple[int, Tuple[Tuple[float, float, float], ...]]:
    """Select exact Polar Express (2026) polynomial table from bucket ``PR/m``, aspect ratio, and dispatch mode."""
    if pe_mode == "deep":
        return 5, _PE_5STEP_AMSEL_COEFFS
    if pe_mode == "fixed":
        k = max(2, min(5, int(fixed_steps)))
        return k, _PE_COEFF_BY_STEPS[k]
    if pe_mode == "spatial":
        # C1: Wide spatial convs (n >= 3*m) execute in exact m x m FP32 Gram-space, upgrading to 3-step PE (0.99959 acc) at <1 ms!
        if m_dim > 0 and n_dim >= 3 * m_dim:
            return 3, _PE_3STEP_COEFFS
        return 2, _PE_2STEP_COEFFS
    # C6.3: Narrow non-spatial adaptive matrices (0 < m <= 128) run fixed PE_4step with 0 PR/m D2H syncs.
    if pe_mode == "adaptive" and 0 < m_dim <= 128:
        return 4, _PE_4STEP_COEFFS
    # "adaptive": wide non-deep, non-spatial 2D Linear & ungrouped 1x1 Conv2d (or explicit default m_dim == 0)
    if math.isfinite(pr_min):
        if pr_min >= 0.45:
            return 2, _PE_2STEP_COEFFS
        if pr_min >= 0.18:
            return 3, _PE_3STEP_COEFFS
        if pr_min >= 0.06:
            return 4, _PE_4STEP_COEFFS
    return 5, _PE_5STEP_AMSEL_COEFFS


@torch.no_grad()
def _polar_express_prepare(
    mats: torch.Tensor,
    *,
    smoothing: float | torch.Tensor = 0.0,
    post_settle: bool = False,
    need_pr: bool = True,
    precomputed_frob: Optional[torch.Tensor] = None,
    frob_verified: bool = False,
    s_nonneg: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]]:
    """Scale-safe Schatten-8 pre-scaling + optional 1-kernel prep, Gram-space routing, and free ``PR/m`` extraction."""
    b_sz, r_dim, c_dim = int(mats.shape[0]), int(mats.shape[1]), int(mats.shape[2])
    orig_dtype = mats.dtype
    x_f32 = mats if orig_dtype == torch.float32 else mats.float()
    if isinstance(smoothing, torch.Tensor):
        if smoothing.device == mats.device and smoothing.dtype == torch.float32:
            s_ten = smoothing.view(b_sz, 1, 1) if s_nonneg else smoothing.reshape(b_sz, 1, 1).clamp_min(0.0)
        else:
            s_ten = smoothing.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
            if not s_nonneg:
                s_ten = s_ten.clamp_min(0.0)
        has_smooth = True
    else:
        s_val = float(smoothing)
        has_smooth = s_val > 0.0
        s_ten = x_f32.new_full((1, 1, 1), s_val) if has_smooth else None
    m_small = min(r_dim, c_dim)
    use_aug = bool(has_smooth and s_ten is not None and m_small <= 512 and (not post_settle))
    if use_aug:
        assert s_ten is not None
        if precomputed_frob is not None and frob_verified and r_dim > 1 and c_dim > 1:
            # 3E-P2 1-pass augmented prep: safe_max cancels algebraically out of (x_in, s_ten) / hypot(||X||_F, sqrt(m)*s_ten).
            frob = (
                precomputed_frob.view(b_sz, 1, 1)
                if (precomputed_frob.device == mats.device and precomputed_frob.dtype == torch.float32)
                else precomputed_frob.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
            )
            safe_max = None  # type: ignore[assignment]
            active = None  # type: ignore[assignment]
            transposed = r_dim > c_dim
            x_in = x_f32.transpose(1, 2) if transposed else x_f32
            m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
            aug_frob = torch.hypot(frob, math.sqrt(float(m_dim)) * s_ten).clamp_min(1e-30)
            inv_aug = 1.0 / aug_frob
            work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
            x_part = (x_in * inv_aug) if work_dtype == torch.float32 else (x_in * inv_aug).to(dtype=work_dtype)
            eye_1 = _cached_eye_3d(m_dim, mats.device, work_dtype)
            eye_b = eye_1 if b_sz == 1 else eye_1.expand(b_sz, m_dim, m_dim)
            y_scale = (s_ten * inv_aug) if work_dtype == torch.float32 else (s_ten * inv_aug).to(dtype=work_dtype)
            x0 = torch.cat((x_part, eye_b * y_scale), dim=2)
        else:
            max_abs = x_f32.abs().amax(dim=(1, 2), keepdim=True)
            # IEEE-754 amax propagates NaN & +Inf, so isfinite(max_abs) is exact for the entire [R, C] slice.
            finite_mat = torch.isfinite(max_abs)
            scale_ref = torch.maximum(torch.where(finite_mat, max_abs, max_abs.new_zeros(())), s_ten)
            safe_max = torch.where(scale_ref > 0.0, scale_ref, scale_ref.new_ones(()))
            x_scaled = torch.where(finite_mat, x_f32 / safe_max, x_f32.new_zeros(()))
            s_scaled = s_ten / safe_max
            frob = x_scaled.norm(dim=(1, 2), keepdim=True)
            active = finite_mat & (frob > 1e-30)
            if r_dim == 1 or c_dim == 1:
                unit = x_scaled / torch.hypot(frob, s_scaled).clamp_min(1e-30)
                out_1 = torch.where(active, unit, unit.new_zeros(()))
                return (out_1 if orig_dtype == torch.float32 else out_1.to(orig_dtype)), None
            transposed = r_dim > c_dim
            x_in = x_scaled.transpose(1, 2) if transposed else x_scaled
            m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
            aug_frob = torch.sqrt(frob * frob + float(m_dim) * (s_scaled * s_scaled)).clamp_min(1e-30)
            inv_aug = 1.0 / aug_frob
            work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
            x_part = (x_in * inv_aug) if work_dtype == torch.float32 else (x_in * inv_aug).to(dtype=work_dtype)
            eye_1 = _cached_eye_3d(m_dim, mats.device, work_dtype)
            eye_b = eye_1 if b_sz == 1 else eye_1.expand(b_sz, m_dim, m_dim)
            y_scale = (s_scaled * inv_aug) if work_dtype == torch.float32 else (s_scaled * inv_aug).to(dtype=work_dtype)
            x0 = torch.cat((x_part, eye_b * y_scale), dim=2)
    elif precomputed_frob is not None and r_dim > 1 and c_dim > 1:
        # C1 + D2a 1-kernel prep: precomputed_frob is verified finite in [1e-18, 1e18], skipping amax/isfinite/where/norm (~400 MB DRAM saved!)
        frob = (
            precomputed_frob.view(b_sz, 1, 1)
            if (precomputed_frob.device == mats.device and precomputed_frob.dtype == torch.float32)
            else precomputed_frob.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
        )
        safe_max = None  # type: ignore[assignment]
        transposed = r_dim > c_dim
        x_in = x_f32.transpose(1, 2) if transposed else x_f32
        m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
        work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim >= 128) else torch.float32
        if frob_verified:
            active = None  # type: ignore[assignment]
            inv_frob = 1.0 / frob
        else:
            active = torch.isfinite(frob) & (frob > 1e-30)
            inv_frob = torch.where(active, 1.0 / frob.clamp_min(1e-30), frob.new_zeros(()))
        if work_dtype == torch.float32:
            x0 = x_in * inv_frob
        else:
            # BF16 shares FP32's 8-bit exponent range, so direct cast + in-place scale avoids the 44.6 MB FP32 intermediate!
            x0 = x_in.to(dtype=work_dtype)
            x0.mul_(inv_frob.to(dtype=work_dtype))
    else:
        max_abs = x_f32.abs().amax(dim=(1, 2), keepdim=True)
        # IEEE-754 amax propagates NaN & +Inf, so isfinite(max_abs) is exact for the entire [R, C] slice.
        finite_mat = torch.isfinite(max_abs)
        safe_max = torch.where(finite_mat & (max_abs > 0.0), max_abs, max_abs.new_ones(()))
        x_scaled = torch.where(finite_mat, x_f32 / safe_max, x_f32.new_zeros(()))
        frob = x_scaled.flatten(1).norm(dim=1).view(b_sz, 1, 1)
        active = finite_mat & (frob > 1e-30)
        if r_dim == 1 or c_dim == 1:
            unit = x_scaled / frob.clamp_min(1e-30)
            if has_smooth and s_ten is not None:
                g_rms = frob * safe_max
                unit = unit * (g_rms / torch.hypot(g_rms, s_ten).clamp_min(1e-38))
            out_1 = torch.where(active, unit, unit.new_zeros(()))
            return (out_1 if orig_dtype == torch.float32 else out_1.to(orig_dtype)), None
        transposed = r_dim > c_dim
        x_scaled.mul_(1.0 / frob.clamp_min(1e-30))
        x_in = x_scaled.transpose(1, 2) if transposed else x_scaled
        m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
        work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim >= 128) else torch.float32
        x0 = x_in if work_dtype == torch.float32 else x_in.to(dtype=work_dtype)
        if work_dtype != torch.float32:
            del x_scaled, x_in

    # Free Schatten-8 upper bound ||X0||_{S_8} >= sigma_1(X0) & optional Participation Ratio PR/m:
    # D2a: Guard GramPE3 strictly to m_dim >= 128 and n_dim >= 3*m_dim (smaller buckets use fewer eager ops via baddbmm!).
    use_gram_pe = (not use_aug) and (m_dim >= 128) and (n_dim >= 3 * m_dim)
    gram0_raw = torch.bmm(x0, x0.transpose(1, 2))
    if use_gram_pe:
        # C1 Gram-Space PE: promote tiny [B, m, m] Gram to exact FP32 so all K polynomial steps stay m x m FP32!
        gram0 = gram0_raw if gram0_raw.dtype == torch.float32 else gram0_raw.float()
        gram2_0 = torch.bmm(gram0, gram0)
    else:
        gram0 = gram0_raw
        gram2_0 = torch.bmm(gram0, gram0)
    if need_pr:
        g1_frob_sq = gram0.norm(dim=(1, 2), dtype=torch.float32).square().clamp_min(1e-30)
        pr_ratio = (1.0 / (float(m_dim) * g1_frob_sq)).clamp(1.0 / float(m_dim), 1.0)
        pr_min_t: Optional[torch.Tensor] = (
            pr_ratio.amin()
            if active is None
            else torch.where(active.view(b_sz), pr_ratio, pr_ratio.new_ones(())).amin()
        )
    else:
        pr_min_t = None
    s8_floor = max(1e-6, (float(m_dim) ** -0.375) * 0.99)
    s8 = (gram2_0.norm(dim=(1, 2), keepdim=True, dtype=torch.float32).pow(0.25) * 1.01).clamp_min(s8_floor)
    inv_s8_f = 1.0 / s8
    return None, {
        "x0": x0,
        "gram0": gram0,
        "gram2_0": gram2_0,
        "inv_s8_f": inv_s8_f,
        "pr_min_t": pr_min_t,
        "use_aug": use_aug,
        "use_gram_pe": use_gram_pe,
        "has_smooth": has_smooth,
        "s_ten": s_ten,
        "safe_max": safe_max,
        "frob": frob,
        "active": active,
        "transposed": transposed,
        "m_dim": m_dim,
        "n_dim": n_dim,
        "b_sz": b_sz,
        "orig_dtype": orig_dtype,
    }


@torch.no_grad()
def _polar_express_finish(
    prep: Dict[str, Any],
    coeffs: Tuple[Tuple[float, float, float], ...],
    *,
    mult_batch: Optional[float | torch.Tensor] = None,
    direct_apply_param: Optional[torch.Tensor] = None,
    direct_needs_t: bool = False,
    allow_work_dtype: bool = False,
) -> Optional[torch.Tensor]:
    """Run Polar Express iterations: exact FP32 Gram-space PE + trace-norm (for ``m >= 128, n >= 3m``) or fused ``baddbmm``."""
    x0 = prep.pop("x0")
    gram0 = prep.pop("gram0")
    gram2_0 = prep.pop("gram2_0")
    inv_s8_f = prep["inv_s8_f"]
    b_sz = prep["b_sz"]
    m_dim = prep["m_dim"]
    n_dim = prep["n_dim"]
    transposed = prep["transposed"]
    active = prep["active"]
    orig_dtype = prep["orig_dtype"]
    target_frob = math.sqrt(float(m_dim))
    w_dtype = x0.dtype

    if prep.get("use_gram_pe", False):
        # C1 + D2a Exact Gram-Space Polar Express: in-place diagonal add eliminates eye_m*a allocs & ops!
        a0, b0, c0 = coeffs[0]
        inv2_f = inv_s8_f * inv_s8_f
        inv4_f = inv2_f * inv2_f
        g_s = gram0 * inv2_f
        b_mat = gram2_0.mul_(c0 * inv4_f).add_(g_s, alpha=b0)
        del gram2_0
        b_mat.diagonal(dim1=-2, dim2=-1).add_(a0)
        q_mat = b_mat * inv_s8_f
        n_rem = len(coeffs) - 1
        if n_rem > 0:
            g_cur = torch.bmm(torch.bmm(b_mat, g_s), b_mat)
            del g_s, b_mat
            for idx_k, (a, b, c) in enumerate(coeffs[1:]):
                b_mat = torch.bmm(g_cur, g_cur)
                b_mat.mul_(c).add_(g_cur, alpha=b)
                b_mat.diagonal(dim1=-2, dim2=-1).add_(a)
                q_mat = torch.bmm(b_mat, q_mat)
                if idx_k < n_rem - 1:
                    g_cur = torch.bmm(torch.bmm(b_mat, g_cur), b_mat)
                del b_mat
            del g_cur
        else:
            del g_s, b_mat
        # Exact trace-norm ||Q_K X_0||_F = sqrt(tr(Q_K G_0 Q_K^T)) = sqrt(<Q_K G_0, Q_K>_F) — ZERO [B, m, n] norm pass!
        out_frob_raw = (torch.bmm(q_mat, gram0) * q_mat).sum(dim=(1, 2)).clamp_min(0.0).sqrt().view(b_sz, 1, 1)
        del gram0
        frob_gain = (target_frob / out_frob_raw.clamp_min(1e-8)).clamp_max(1.15)
        if prep["has_smooth"] and prep["s_ten"] is not None:
            sm_g = prep["safe_max"]
            g_rms = (prep["frob"] if sm_g is None else (prep["frob"] * sm_g)) / max(target_frob, 1.0)
            s_scale = g_rms / torch.hypot(g_rms, prep["s_ten"]).clamp_min(1e-38)
            total_gain = frob_gain * s_scale
        else:
            total_gain = frob_gain
        if mult_batch is not None:
            total_gain = total_gain * mult_batch
        out_ok = torch.isfinite(out_frob_raw) if active is None else (active & torch.isfinite(out_frob_raw))
        q_tilde = torch.where(out_ok, q_mat * total_gain, q_mat.new_zeros(()))
        del q_mat
        q_work = q_tilde if w_dtype == torch.float32 else q_tilde.to(dtype=w_dtype)
        del q_tilde
        if (
            direct_apply_param is not None
            and b_sz == 1
            and direct_apply_param.is_contiguous()
            and direct_apply_param.dtype == w_dtype
        ):
            if direct_needs_t:
                direct_apply_param.view(n_dim, m_dim).addmm_(x0[0].T, q_work[0].T)
            else:
                direct_apply_param.view(m_dim, n_dim).addmm_(q_work[0], x0[0])
            del x0, q_work
            return None
        out = torch.bmm(q_work, x0)
        del x0, q_work
        if (not allow_work_dtype) and out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        if transposed:
            out = out.transpose(1, 2)
        return out

    a0, b0, c0 = coeffs[0]
    inv2_f = inv_s8_f * inv_s8_f
    inv3_f = inv2_f * inv_s8_f
    inv5_f = inv3_f * inv2_f
    if w_dtype == torch.float32:
        a0_s, b0_s, c0_s = a0 * inv_s8_f, b0 * inv3_f, c0 * inv5_f
    else:
        a0_s, b0_s, c0_s = torch.stack((a0 * inv_s8_f, b0 * inv3_f, c0 * inv5_f)).to(dtype=w_dtype).unbind(0)
    gram0.mul_(b0_s).addcmul_(gram2_0, c0_s)
    del gram2_0
    x = x0 * a0_s
    x.baddbmm_(gram0, x0)
    del x0, gram0
    for a, b, c in coeffs[1:]:
        gram = torch.bmm(x, x.transpose(1, 2))
        gram2 = torch.bmm(gram, gram)
        gram.mul_(b).add_(gram2, alpha=c)
        del gram2
        x = torch.baddbmm(x, gram, x, beta=a, alpha=1.0)
        del gram

    if prep["use_aug"]:
        z_f32 = x if x.dtype == torch.float32 else x.float()
        joint_frob_raw = z_f32.norm(dim=(1, 2), keepdim=True)
        gain_aug = (target_frob / joint_frob_raw.clamp_min(1e-8)).clamp_max(1.15)
        if mult_batch is not None:
            gain_aug = gain_aug * mult_batch
        out_ok = torch.isfinite(joint_frob_raw) if active is None else (active & torch.isfinite(joint_frob_raw))
        gain_aug = torch.where(out_ok, gain_aug, gain_aug.new_zeros(()))
        x_out = z_f32[:, :, :n_dim]
        if transposed:
            x_out = x_out.transpose(1, 2)
        out = x_out * gain_aug
        return out if orig_dtype == torch.float32 else out.to(orig_dtype)

    # Fused post-scale directly on BF16/FP32 contiguous x (eliminates x.float() + frob + where + mult_b copies!):
    out_frob_raw = x.norm(dim=(1, 2), keepdim=True, dtype=torch.float32)
    frob_gain = (target_frob / out_frob_raw.clamp_min(1e-8)).clamp_max(1.15)
    if prep["has_smooth"] and prep["s_ten"] is not None:
        sm_b = prep["safe_max"]
        g_rms = (prep["frob"] if sm_b is None else (prep["frob"] * sm_b)) / max(target_frob, 1.0)
        s_scale = g_rms / torch.hypot(g_rms, prep["s_ten"]).clamp_min(1e-38)
        total_gain = frob_gain * s_scale
    else:
        total_gain = frob_gain
    if mult_batch is not None:
        total_gain = total_gain * mult_batch
    out_ok = torch.isfinite(out_frob_raw) if active is None else (active & torch.isfinite(out_frob_raw))
    total_gain = torch.where(out_ok, total_gain, total_gain.new_zeros(()))
    if x.dtype == torch.float32:
        x.mul_(total_gain)
        out = x if orig_dtype == torch.float32 else x.to(orig_dtype)
    elif orig_dtype == torch.float32:
        # Single fused BF16 x FP32-scalar -> FP32 kernel (zero intermediate x.float() allocation!)
        out = x * total_gain
    elif orig_dtype == x.dtype:
        x.mul_(total_gain.to(dtype=x.dtype))
        out = x
    else:
        out = (x * total_gain).to(orig_dtype)
    if transposed:
        out = out.transpose(1, 2)
    return out


@torch.no_grad()
def _quintic_ns5_fused(
    mats: torch.Tensor,
    *,
    smoothing: float | torch.Tensor = 0.0,
    post_settle: bool = False,
    precomputed_frob: Optional[torch.Tensor] = None,
    frob_verified: bool = False,
    s_nonneg: bool = False,
    mult_batch: Optional[float | torch.Tensor] = None,
) -> torch.Tensor:
    """3H-1 fused zero-SVD 5-step Quintic NS (``_QUINTIC_COEFFS``, ``frob*1.02``) with 1-pass prep & ``baddbmm``."""
    b_sz, r_dim, c_dim = int(mats.shape[0]), int(mats.shape[1]), int(mats.shape[2])
    if b_sz == 0 or r_dim == 0 or c_dim == 0:
        return torch.zeros_like(mats)
    orig_dtype = mats.dtype
    x_f32 = mats if orig_dtype == torch.float32 else mats.float()
    if isinstance(smoothing, torch.Tensor):
        if smoothing.device == mats.device and smoothing.dtype == torch.float32:
            s_ten: Optional[torch.Tensor] = (
                smoothing.view(b_sz, 1, 1) if s_nonneg else smoothing.reshape(b_sz, 1, 1).clamp_min(0.0)
            )
        else:
            s_ten = smoothing.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
            if not s_nonneg:
                s_ten = s_ten.clamp_min(0.0)
        has_smooth = True
    else:
        s_val = float(smoothing)
        has_smooth = s_val > 0.0
        s_ten = x_f32.new_full((1, 1, 1), s_val) if has_smooth else None

    m_small = min(r_dim, c_dim)
    use_aug = bool(has_smooth and s_ten is not None and m_small <= 512 and (not post_settle))
    if use_aug:
        assert s_ten is not None
        if precomputed_frob is not None and frob_verified and r_dim > 1 and c_dim > 1:
            # 3E-P2 + 3H-1 1-pass augmented prep: safe_max cancels algebraically out of (x_in, s_ten) / (1.02 * hypot).
            frob = (
                precomputed_frob.view(b_sz, 1, 1)
                if (precomputed_frob.device == mats.device and precomputed_frob.dtype == torch.float32)
                else precomputed_frob.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
            )
            active: Optional[torch.Tensor] = None
            transposed = r_dim > c_dim
            x_in = x_f32.transpose(1, 2) if transposed else x_f32
            m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
            aug_frob = torch.hypot(frob, math.sqrt(float(m_dim)) * s_ten).clamp_min(1e-30)
            inv_aug = 1.0 / (aug_frob * 1.02)
            work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
            x_part = (x_in * inv_aug) if work_dtype == torch.float32 else (x_in * inv_aug).to(dtype=work_dtype)
            eye_1 = _cached_eye_3d(m_dim, mats.device, work_dtype)
            eye_b = eye_1 if b_sz == 1 else eye_1.expand(b_sz, m_dim, m_dim)
            y_scale = (s_ten * inv_aug) if work_dtype == torch.float32 else (s_ten * inv_aug).to(dtype=work_dtype)
            z = torch.cat((x_part, eye_b * y_scale), dim=2)
        else:
            max_abs = x_f32.abs().amax(dim=(1, 2), keepdim=True)
            finite_mat = torch.isfinite(max_abs)
            scale_ref = torch.maximum(torch.where(finite_mat, max_abs, max_abs.new_zeros(())), s_ten)
            safe_max = torch.where(scale_ref > 0.0, scale_ref, scale_ref.new_ones(()))
            x_scaled = torch.where(finite_mat, x_f32 / safe_max, x_f32.new_zeros(()))
            s_scaled = s_ten / safe_max
            frob = x_scaled.norm(dim=(1, 2), keepdim=True)
            active = finite_mat & (frob > 1e-30)
            if r_dim == 1 or c_dim == 1:
                unit = x_scaled / torch.hypot(frob, s_scaled).clamp_min(1e-30)
                if mult_batch is not None:
                    unit = unit * mult_batch
                out_1 = torch.where(active, unit, unit.new_zeros(()))
                return out_1 if orig_dtype == torch.float32 else out_1.to(orig_dtype)
            transposed = r_dim > c_dim
            x_in = x_scaled.transpose(1, 2) if transposed else x_scaled
            m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
            aug_frob = torch.sqrt(frob * frob + float(m_dim) * (s_scaled * s_scaled)).clamp_min(1e-30)
            inv_aug = 1.0 / (aug_frob * 1.02)
            work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
            x_part = (x_in * inv_aug) if work_dtype == torch.float32 else (x_in * inv_aug).to(dtype=work_dtype)
            eye_1 = _cached_eye_3d(m_dim, mats.device, work_dtype)
            eye_b = eye_1 if b_sz == 1 else eye_1.expand(b_sz, m_dim, m_dim)
            y_scale = (s_scaled * inv_aug) if work_dtype == torch.float32 else (s_scaled * inv_aug).to(dtype=work_dtype)
            z = torch.cat((x_part, eye_b * y_scale), dim=2)
        for a, b, c in _QUINTIC_COEFFS[:5]:
            gram = torch.bmm(z, z.transpose(1, 2))
            gram2 = torch.bmm(gram, gram)
            gram.mul_(b).add_(gram2, alpha=c)
            del gram2
            z = torch.baddbmm(z, gram, z, beta=a, alpha=1.0)
            del gram
        z_f32 = z if z.dtype == torch.float32 else z.float()
        joint_frob_raw = z_f32.norm(dim=(1, 2), keepdim=True)
        gain_aug = (math.sqrt(float(m_dim)) / joint_frob_raw.clamp_min(1e-8)).clamp_max(1.15)
        if mult_batch is not None:
            gain_aug = gain_aug * mult_batch
        out_ok = torch.isfinite(joint_frob_raw) if active is None else (active & torch.isfinite(joint_frob_raw))
        gain_aug = torch.where(out_ok, gain_aug, gain_aug.new_zeros(()))
        x_out = z_f32[:, :, :n_dim]
        if transposed:
            x_out = x_out.transpose(1, 2)
        out = x_out * gain_aug
        return out if orig_dtype == torch.float32 else out.to(orig_dtype)

    if precomputed_frob is not None and r_dim > 1 and c_dim > 1:
        frob = (
            precomputed_frob.view(b_sz, 1, 1)
            if (precomputed_frob.device == mats.device and precomputed_frob.dtype == torch.float32)
            else precomputed_frob.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1)
        )
        safe_max: Optional[torch.Tensor] = None
        transposed = r_dim > c_dim
        x_in = x_f32.transpose(1, 2) if transposed else x_f32
        m_dim = int(x_in.shape[1])
        work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
        if frob_verified:
            active = None
            inv_frob = 1.0 / (frob * 1.02)
        else:
            active = torch.isfinite(frob) & (frob > 1e-30)
            inv_frob = torch.where(active, 1.0 / (frob * 1.02 + 1e-30), frob.new_zeros(()))
        if work_dtype == torch.float32:
            x = x_in * inv_frob
        else:
            x = x_in.to(dtype=work_dtype)
            x.mul_(inv_frob.to(dtype=work_dtype))
    else:
        max_abs = x_f32.abs().amax(dim=(1, 2), keepdim=True)
        finite_mat = torch.isfinite(max_abs)
        safe_max = torch.where(finite_mat & (max_abs > 0.0), max_abs, max_abs.new_ones(()))
        x_scaled = torch.where(finite_mat, x_f32 / safe_max, x_f32.new_zeros(()))
        frob = x_scaled.norm(dim=(1, 2), keepdim=True)
        active = finite_mat & (frob > 1e-30)
        if r_dim == 1 or c_dim == 1:
            unit = x_scaled / frob.clamp_min(1e-30)
            if has_smooth and s_ten is not None:
                g_rms = frob * safe_max
                unit = unit * (g_rms / torch.hypot(g_rms, s_ten).clamp_min(1e-38))
            if mult_batch is not None:
                unit = unit * mult_batch
            out_1 = torch.where(active, unit, unit.new_zeros(()))
            return out_1 if orig_dtype == torch.float32 else out_1.to(orig_dtype)
        transposed = r_dim > c_dim
        x_scaled.mul_(1.0 / (frob * 1.02 + 1e-30))
        x_in = x_scaled.transpose(1, 2) if transposed else x_scaled
        m_dim = int(x_in.shape[1])
        work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
        x = x_in if work_dtype == torch.float32 else x_in.to(dtype=work_dtype)

    for a, b, c in _QUINTIC_COEFFS[:5]:
        gram = torch.bmm(x, x.transpose(1, 2))
        gram2 = torch.bmm(gram, gram)
        gram.mul_(b).add_(gram2, alpha=c)
        del gram2
        x = torch.baddbmm(x, gram, x, beta=a, alpha=1.0)
        del gram

    target_frob = math.sqrt(float(m_dim))
    out_frob_raw = x.norm(dim=(1, 2), keepdim=True, dtype=torch.float32)
    frob_gain = (target_frob / out_frob_raw.clamp_min(1e-8)).clamp_max(1.15)
    if has_smooth and s_ten is not None:
        g_rms = (frob if safe_max is None else (frob * safe_max)) / max(target_frob, 1.0)
        s_scale = g_rms / torch.hypot(g_rms, s_ten).clamp_min(1e-38)
        total_gain = frob_gain * s_scale
    else:
        total_gain = frob_gain
    if mult_batch is not None:
        total_gain = total_gain * mult_batch
    out_ok = torch.isfinite(out_frob_raw) if active is None else (active & torch.isfinite(out_frob_raw))
    total_gain = torch.where(out_ok, total_gain, total_gain.new_zeros(()))
    if x.dtype == torch.float32:
        x.mul_(total_gain)
        out = x if orig_dtype == torch.float32 else x.to(orig_dtype)
    elif orig_dtype == torch.float32:
        out = x * total_gain
    elif orig_dtype == x.dtype:
        x.mul_(total_gain.to(dtype=x.dtype))
        out = x
    else:
        out = (x * total_gain).to(orig_dtype)
    if transposed:
        out = out.transpose(1, 2)
    return out


@torch.no_grad()
def quintic_orthogonalize_2d(
    mat: torch.Tensor,
    steps: int = 5,
    *,
    smoothing: float | torch.Tensor = 0.0,
    post_settle: bool = False,
    polar_express: bool = False,
    pe_mode: str = "adaptive",
) -> torch.Tensor:
    """Zero-SVD scale-normalized Quintic / Polar Express (2026) polar (FP32 for ``m <= 256``, BF16 for ``m > 256``)."""
    if mat.ndim != 2:
        raise ValueError(f"quintic_orthogonalize_2d expects a 2D matrix, got shape {tuple(mat.shape)}")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return torch.zeros_like(mat)
    s_in: float | torch.Tensor = smoothing.reshape(1) if isinstance(smoothing, torch.Tensor) else smoothing
    return quintic_orthogonalize_batched(
        mat.unsqueeze(0),
        steps=steps,
        smoothing=s_in,
        post_settle=post_settle,
        polar_express=polar_express,
        pe_mode=pe_mode,
    ).squeeze(0)


@torch.no_grad()
def quintic_orthogonalize_batched(
    mats: torch.Tensor,
    steps: int = 5,
    *,
    smoothing: float | torch.Tensor = 0.0,
    post_settle: bool = False,
    polar_express: bool = False,
    pe_mode: str = "adaptive",
) -> torch.Tensor:
    """Batched zero-SVD Quintic / Schatten-8 Polar Express (2026) polar (FP32 ``m <= 256``, BF16 ``m > 256``)."""
    if mats.ndim != 3:
        raise ValueError(f"quintic_orthogonalize_batched expects a 3D batch, got shape {tuple(mats.shape)}")
    b_sz, r_dim, c_dim = int(mats.shape[0]), int(mats.shape[1]), int(mats.shape[2])
    if b_sz == 0 or r_dim == 0 or c_dim == 0:
        return torch.zeros_like(mats)
    if polar_express:
        m_small_q = min(r_dim, c_dim)
        need_pr = (pe_mode == "adaptive") and (m_small_q > 128)
        direct_out, prep = _polar_express_prepare(mats, smoothing=smoothing, post_settle=post_settle, need_pr=need_pr)
        if direct_out is not None:
            return direct_out
        assert prep is not None
        pr_min = float(prep["pr_min_t"].item()) if (need_pr and prep["pr_min_t"] is not None) else 0.0
        _, coeffs = _select_pe_coeffs(
            pr_min, pe_mode, fixed_steps=steps, m_dim=int(prep["m_dim"]), n_dim=int(prep["n_dim"])
        )
        out_pe = _polar_express_finish(prep, coeffs)
        assert out_pe is not None
        return out_pe
    orig_dtype = mats.dtype
    x_f32 = mats.float()
    if isinstance(smoothing, torch.Tensor):
        s_ten = smoothing.to(device=mats.device, dtype=torch.float32).reshape(b_sz, 1, 1).clamp_min(0.0)
        has_smooth = True
    else:
        s_val = float(smoothing)
        has_smooth = s_val > 0.0
        s_ten = x_f32.new_full((b_sz, 1, 1), s_val) if has_smooth else None
    max_abs = x_f32.abs().amax(dim=(1, 2), keepdim=True)
    finite_mat = torch.isfinite(x_f32).all(dim=(1, 2), keepdim=True)
    m_small = min(r_dim, c_dim)
    if has_smooth and s_ten is not None and m_small <= 512 and (not post_settle):
        scale_ref = torch.maximum(torch.where(finite_mat, max_abs, torch.zeros_like(max_abs)), s_ten)
        safe_max = torch.where(scale_ref > 0.0, scale_ref, torch.ones_like(scale_ref))
        x_scaled = torch.where(finite_mat, x_f32 / safe_max, torch.zeros_like(x_f32))
        s_scaled = s_ten / safe_max
        frob = x_scaled.flatten(1).norm(dim=1).view(b_sz, 1, 1)
        active = finite_mat & (frob > 1e-30)
        if r_dim == 1 or c_dim == 1:
            unit = x_scaled / torch.hypot(frob, s_scaled).clamp_min(1e-30)
            return torch.where(active, unit, torch.zeros_like(unit)).to(orig_dtype)
        transposed = r_dim > c_dim
        x_in = x_scaled.transpose(1, 2) if transposed else x_scaled
        m_dim, n_dim = int(x_in.shape[1]), int(x_in.shape[2])
        aug_frob = torch.sqrt(frob.square() + float(m_dim) * s_scaled.square()).clamp_min(1e-30)
        inv_aug = 1.0 / (aug_frob * 1.02)
        work_dtype = torch.bfloat16 if (mats.is_cuda and m_dim > 256) else torch.float32
        x_part = (x_in * inv_aug).to(dtype=work_dtype)
        eye_b = _cached_eye(m_dim, mats.device, work_dtype).unsqueeze(0).expand(b_sz, m_dim, m_dim)
        y_part = eye_b * (s_scaled * inv_aug).to(dtype=work_dtype)
        z = torch.cat((x_part, y_part), dim=2)
        for a, b, c in _QUINTIC_COEFFS[:steps]:
            gram = torch.bmm(z, z.transpose(1, 2))
            gram2 = torch.bmm(gram, gram)
            z = a * z + torch.bmm(b * gram + c * gram2, z)
        z_f32 = z.float()
        joint_frob = z_f32.flatten(1).norm(dim=1).view(b_sz, 1, 1).clamp_min(1e-8)
        x_out = z_f32[:, :, :n_dim]
        if transposed:
            x_out = x_out.transpose(1, 2)
        out = x_out * (math.sqrt(float(m_dim)) / joint_frob).clamp_max(1.15)
        out_ok = active & torch.isfinite(out).all(dim=(1, 2), keepdim=True)
        out = torch.where(out_ok, out, torch.zeros_like(out))
        return out.to(orig_dtype)

    safe_max = torch.where(finite_mat & (max_abs > 0.0), max_abs, torch.ones_like(max_abs))
    x_scaled = torch.where(finite_mat, x_f32 / safe_max, torch.zeros_like(x_f32))
    frob = x_scaled.flatten(1).norm(dim=1).view(b_sz, 1, 1)
    active = finite_mat & (frob > 1e-30)
    if r_dim == 1 or c_dim == 1:
        unit = x_scaled / frob.clamp_min(1e-30)
        return torch.where(active, unit, torch.zeros_like(unit)).to(orig_dtype)

    x_norm = x_scaled / (frob * 1.02 + 1e-30)
    transposed = r_dim > c_dim
    if transposed:
        x_norm = x_norm.transpose(1, 2)

    work_dtype = torch.bfloat16 if (mats.is_cuda and m_small > 256) else torch.float32
    x = x_norm.to(dtype=work_dtype)
    for a, b, c in _QUINTIC_COEFFS[:steps]:
        gram = torch.bmm(x, x.transpose(1, 2))
        gram2 = torch.bmm(gram, gram)
        x = a * x + torch.bmm(b * gram + c * gram2, x)

    if transposed:
        x = x.transpose(1, 2)
    out = x.float()
    target_frob = math.sqrt(float(m_small))
    out_frob = out.flatten(1).norm(dim=1).view(b_sz, 1, 1).clamp_min(1e-8)
    frob_gain = (target_frob / out_frob).clamp_max(1.15)
    if has_smooth and s_ten is not None:
        g_rms = (frob * safe_max) / max(target_frob, 1.0)
        s_scale = g_rms / torch.hypot(g_rms, s_ten).clamp_min(1e-38)
        out = out * (frob_gain * s_scale)
    else:
        out = out * frob_gain
    out_ok = active & torch.isfinite(out).all(dim=(1, 2), keepdim=True)
    out = torch.where(out_ok, out, torch.zeros_like(out))
    return out.to(orig_dtype)


@torch.no_grad()
def _schatten6_spectral_decay_2d(
    w_canon: torch.Tensor,
    rate_scale: torch.Tensor,
    *,
    lam: float = _CRITIC_SCHATTEN6_LAM,
    tau: float = _CRITIC_SCHATTEN6_TAU,
) -> torch.Tensor:
    """Zero-SVD, exact-deadband Schatten-6 spectral decay for canonical 2D matrix (``m <= n``)."""
    return _schatten6_spectral_decay_batched(w_canon.unsqueeze(0), rate_scale.reshape(1), lam=lam, tau=tau).squeeze(0)


@torch.no_grad()
def _schatten6_spectral_decay_batched(
    w_canons: torch.Tensor,
    rate_scales: torch.Tensor,
    *,
    lam: float = _CRITIC_SCHATTEN6_LAM,
    tau: float = _CRITIC_SCHATTEN6_TAU,
) -> torch.Tensor:
    """Batched zero-SVD, exact-deadband Schatten-6 spectral decay for ``[B, m, n]`` (``m <= n``)."""
    b_sz, m_dim = int(w_canons.shape[0]), int(w_canons.shape[1])
    w_hat = w_canons.float() / tau
    w_norms = w_hat.flatten(1).norm(dim=1).view(b_sz, 1, 1)
    if (not w_canons.is_cuda) and float(w_norms.amax().item()) <= 1.0:
        return torch.zeros_like(w_hat)
    work_dtype = torch.bfloat16 if (w_canons.is_cuda and m_dim > 256) else torch.float32
    wb = w_hat.to(dtype=work_dtype)
    gram = torch.bmm(wb, wb.transpose(1, 2))
    gram2 = torch.bmm(gram, gram)
    g2_f = gram2.float()
    s_g2 = g2_f.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
    g2_scaled = g2_f / s_g2
    g2_u = g2_scaled.to(dtype=work_dtype)
    g4_u = torch.bmm(g2_u, g2_u).float()
    g2_n = g2_scaled.flatten(1).norm(dim=1).view(b_sz, 1, 1).clamp_min(1e-12)
    g4_n = g4_u.flatten(1).norm(dim=1).view(b_sz, 1, 1)
    rho_est = ((g4_n / g2_n) * s_g2).clamp_min(0.0).pow(0.25)
    t_gate = ((rho_est - 1.0) / _CRITIC_SCHATTEN6_BAND).clamp(0.0, 1.0)
    gate = t_gate * t_gate * (3.0 - 2.0 * t_gate)

    w5 = torch.bmm(gram2, wb).float()
    w_norm = w_norms.clamp_min(1e-12)
    c_norm = w5.flatten(1).norm(dim=1).view(b_sz, 1, 1)
    ratio = (c_norm / w_norm).clamp_min(1e-6)
    raw_step = (lam / tau) * rate_scales.view(b_sz, 1, 1) * gate
    eff_step = torch.minimum(raw_step, 0.25 / ratio)
    out = -w5 * (eff_step * tau)
    finite_ok = torch.isfinite(out).all(dim=(1, 2), keepdim=True) & torch.isfinite(eff_step) & (gate > 0.0)
    return torch.where(finite_ok, out, torch.zeros_like(out))


@torch.no_grad()
def _schatten6_spectral_decay_scalar(
    w_scalar: torch.Tensor,
    rate_scale: torch.Tensor,
    *,
    lam: float = _CRITIC_SCHATTEN6_LAM,
    tau: float = _CRITIC_SCHATTEN6_TAU,
) -> torch.Tensor:
    """Exact-deadband ``1x1`` Schatten-6 spectral ceiling for scalar multiplicative critic gains.

    For a tied scalar gain ``gamma`` acting across ``C`` channels (``gamma * I_C``), the operator
    spectral norm is ``|gamma|``. This applies the exact ``1x1`` specialization of
    ``_schatten6_spectral_decay_batched``: identically ``0`` inside ``|gamma| <= tau``, smooth
    ``C^1`` activation over ``(tau, tau * (1 + band))``, overflow-safe ``0.25 * |gamma|`` per-step
    contraction cap, zero extra state, zero syncs, and exact degree-0 gradient scale invariance.
    """
    wf = w_scalar.float()
    abs_w = wf.abs()
    rho = abs_w / tau
    t_gate = ((rho - 1.0) / _CRITIC_SCHATTEN6_BAND).clamp(0.0, 1.0)
    gate = t_gate * t_gate * (3.0 - 2.0 * t_gate)
    rho_cap = rho.clamp_max(1e6)
    raw_frac = (lam / tau) * rate_scale.to(device=wf.device, dtype=wf.dtype) * gate * rho_cap.pow(4.0)
    eff_frac = torch.minimum(raw_frac, wf.new_full((), 0.25))
    out = -wf * eff_frac
    finite_ok = torch.isfinite(out) & torch.isfinite(eff_frac) & (gate > 0.0)
    return torch.where(finite_ok, out, torch.zeros_like(out))


_CRITIC_FROB_RANK1_LO = 0.002  # Off-rank-1 energy ||G_perp||_F/||G||_32 deadband (0.0 on rank-1 ViT [CLS] -> exact 1.0x)
_CRITIC_FROB_RANK1_WIDTH = 0.018  # Smooth rank-1 guard ramp over ||G_perp||_F/||G||_32 in [0.002, 0.020] (jitter-free on MLPs)
_CRITIC_FROB_WIDTH_LO = 128.0  # Full per-neuron RMS-to-RMS sqrt(m) up to _DEEP_CRITIC_POLAR_MAX_M=128
_CRITIC_FROB_WIDTH_SPAN = 128.0  # Smooth taper over m in [128, 256] back to spectral-safe ||G||_F/||G||_32 for wide ViTs


def _schatten4_inv_ratio_t(mat_u: torch.Tensor) -> torch.Tensor:
    """1-Gram zero-sync ``||G||_F / ||G||_4`` in ``[1.0, sqrt(m)]`` for unit-Frobenius 2D ``mat_u``.

    Since ``||G||_32 <= ||G||_4``, on steady ``m <= 128`` critics (where ``g_w == g_bounce == 1``)
    ``||G||_F / ||G||_4`` gives exact ``1.0`` on rank-1 gradients and exact ``g_rank == 1 -> sqrt(m)``
    on all multi-rank gradients while eliminating 3 of 4 Gram squarings (0 syncs, 0 state, O(r)xO(c)-invariant).
    """
    r_d, c_d = int(mat_u.shape[0]), int(mat_u.shape[1])
    gram = (mat_u @ mat_u.T) if r_d <= c_d else (mat_u.T @ mat_u)
    n1 = gram.norm()
    ok = torch.isfinite(n1) & (n1 > 1e-30)
    m_ceil = math.sqrt(float(min(r_d, c_d)))
    ratio = (1.0 / n1.clamp_min(1e-30).sqrt()).clamp(1.0, m_ceil)
    return torch.where(ok, ratio, mat_u.new_ones(()))


@torch.no_grad()
def _s6_power_init(w_canon: torch.Tensor) -> torch.Tensor:
    """Deterministic 3-step power-iteration init for left singular vector ``s6_v`` (length ``m <= n``)."""
    m_d = int(w_canon.shape[0])
    idx = torch.arange(1, m_d + 1, device=w_canon.device, dtype=torch.float32)
    u = torch.cos(idx * 1.618033988749895)
    u = u / u.norm().clamp_min(1e-30)
    wf = w_canon.detach().float()
    w_max = wf.abs().amax()
    ok_w = torch.isfinite(w_max) & (w_max > 1e-38)
    wf_u = torch.where(ok_w, wf / torch.where(ok_w, w_max, w_max.new_ones(())), torch.zeros_like(wf))
    for _ in range(3):
        v = wf_u.T @ u
        vn = v.norm()
        v = torch.where(torch.isfinite(vn) & (vn > 1e-30), v / vn.clamp_min(1e-30), v.new_zeros(v.shape))
        u_next = wf_u @ v
        un = u_next.norm()
        u = torch.where(torch.isfinite(un) & (un > 1e-30), u_next / un.clamp_min(1e-30), u)
    return u


@torch.no_grad()
def _s6_power_step_batch(
    w_canons: List[torch.Tensor],
    u_prevs: List[torch.Tensor],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Batched multi-tensor power step across K critic weights (0 syncs; F4 op fusion)."""
    w_f_list = [w.detach() if w.dtype == torch.float32 else w.detach().float() for w in w_canons]
    w_max_v = torch.stack(torch._foreach_norm(w_f_list, ord=float("inf")))
    ok_w_v = torch.isfinite(w_max_v) & (w_max_v > 1e-38)
    safe_sc_v = torch.where(ok_w_v, w_max_v, w_max_v.new_ones(()))
    inv_sc_v = torch.where(ok_w_v, 1.0 / safe_sc_v, w_max_v.new_zeros(()))
    w_u_list = torch._foreach_mul(w_f_list, inv_sc_v.unbind(0))
    v_list = [w_u.T @ u_p for w_u, u_p in zip(w_u_list, u_prevs)]
    vn_v = torch.stack(torch._foreach_norm(v_list))
    ok_v_v = ok_w_v & torch.isfinite(vn_v) & (vn_v > 1e-30)
    inv_vn_v = torch.where(ok_v_v, 1.0 / vn_v.clamp_min(1e-30), vn_v.new_zeros(()))
    v_unit_list = torch._foreach_mul(v_list, inv_vn_v.unbind(0))
    u_raw_list = [w_u @ v_u for w_u, v_u in zip(w_u_list, v_unit_list)]
    un_v = torch.stack(torch._foreach_norm(u_raw_list))
    ok_u_v = ok_v_v & torch.isfinite(un_v) & (un_v > 1e-30)
    inv_un_v = torch.where(ok_u_v, 1.0 / un_v.clamp_min(1e-30), un_v.new_zeros(()))
    u_unit_list = torch._foreach_mul(u_raw_list, inv_un_v.unbind(0))
    ok_u_u = ok_u_v.unbind(0)
    u_next_list = [torch.where(ok_i, u_i, up_i) for ok_i, u_i, up_i in zip(ok_u_u, u_unit_list, u_prevs)]
    sigma_est_v = torch.where(ok_u_v, un_v * safe_sc_v, safe_sc_v.new_zeros(()))
    return u_next_list, sigma_est_v


@torch.no_grad()
def _s6_power_step(w_canon: torch.Tensor, u_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single scale-safe mat-vec power step returning ``(u_next, sigma_est)`` (0 syncs)."""
    wf = w_canon.detach().float()
    w_max = wf.abs().amax()
    ok_w = torch.isfinite(w_max) & (w_max > 1e-38)
    safe_sc = torch.where(ok_w, w_max, w_max.new_ones(()))
    wf_u = torch.where(ok_w, wf / safe_sc, torch.zeros_like(wf))
    v = wf_u.T @ u_prev
    vn = v.norm()
    ok_v = ok_w & torch.isfinite(vn) & (vn > 1e-30)
    v_unit = torch.where(ok_v, v / vn.clamp_min(1e-30), torch.zeros_like(v))
    u_raw = wf_u @ v_unit
    un = u_raw.norm()
    ok_u = ok_v & torch.isfinite(un) & (un > 1e-30)
    u_next = torch.where(ok_u, u_raw / un.clamp_min(1e-30), u_prev)
    sigma_est = torch.where(ok_u, un * safe_sc, safe_sc.new_zeros(()))
    return u_next, sigma_est


def _schatten32_inv_ratio_t(mat_u: torch.Tensor) -> torch.Tensor:
    """On-device zero-sync ``||G||_F / ||G||_32`` in ``[1.0, sqrt(m)]`` for unit-Frobenius 2D ``mat_u``.

    Uses 4 renormalized Gram squarings so intermediate norms stay ``1.0`` (zero FP32 underflow for any
    width ``m``). Since ``||G||_32 >= ||G||_2`` identically, ``||G||_F / ||G||_32`` is ``1.0`` on exact
    rank-1 matrices (e.g. ViT ``[CLS]``) and measures multi-rank spectral spread with 0 SVD/eigh/state/syncs.
    """
    r_d, c_d = int(mat_u.shape[0]), int(mat_u.shape[1])
    gram = (mat_u @ mat_u.T) if r_d <= c_d else (mat_u.T @ mat_u)
    n1 = gram.norm()
    ok = torch.isfinite(n1) & (n1 > 1e-30)
    a1 = gram / n1.clamp_min(1e-30)
    a2 = a1 @ a1
    n2 = a2.norm()
    a2 = a2 / n2.clamp_min(1e-30)
    a4 = a2 @ a2
    n3 = a4.norm()
    a4 = a4 / n3.clamp_min(1e-30)
    n4 = (a4 @ a4).norm()
    n_all = torch.stack((n1, n2, n3, n4)).clamp_min(1e-30)
    n32 = (((n_all[3].sqrt() * n_all[2]).sqrt() * n_all[1]).sqrt() * n_all[0]).sqrt()
    ok = ok & torch.isfinite(n32) & (n32 > 1e-12)
    m_ceil = math.sqrt(float(min(r_d, c_d)))
    ratio = (1.0 / n32.clamp_min(1e-12)).clamp(1.0, m_ceil)
    return torch.where(ok, ratio, mat_u.new_ones(()))


def _critic_frob_equil_mult(
    r_eff: float, m_dim: int, critic_flip_gain: float, ema_flip_cos: float
) -> float:
    """Rank-1-guarded, width-tapered, severe-bounce-safe RMS-to-RMS multiplier for non-deep 2D critic weights.

    - Exact rank-1 gradients (``||G_perp||_F/||G||_32 <= 0.002``, e.g. ViT ``[CLS]``): exact ``1.0``
      (strict ``||Delta W||_2 <= lr * aspect``).
    - Wide matrices (``m >= 256``, e.g. ViT ``d=256/384/512``) or severe antipodal bounce
      (``ema_flip_cos <= -0.98`` or ``critic_flip_gain <= 0.10``): spectral-safe ``||G||_F / ||G||_32``
      (strict ``||Delta W||_2 <= lr * aspect``).
    - Healthy multi-rank narrow MLPs (``m <= 128``, ``ema_flip_cos >= -0.92``, ``critic_flip_gain >= 0.50``):
      full per-neuron RMS-to-RMS equilibration ``sqrt(m)`` matching the Polar-NS generator.
    """
    if not math.isfinite(r_eff) or r_eff <= 1.0 or m_dim < 2:
        return 1.0
    m_ceil = math.sqrt(float(m_dim))
    r_c = min(r_eff, m_ceil)
    r_perp = math.sqrt(max(0.0, r_c * r_c - 1.0))
    g_rank = _smoothstep01((r_perp - _CRITIC_FROB_RANK1_LO) / _CRITIC_FROB_RANK1_WIDTH)
    g_w = _smoothstep01(((_CRITIC_FROB_WIDTH_LO + _CRITIC_FROB_WIDTH_SPAN) - float(m_dim)) / _CRITIC_FROB_WIDTH_SPAN)
    severe_ex = _smoothstep01((-float(ema_flip_cos) - _CRITIC_WHOLE_SEVERE_LO) / _CRITIC_WHOLE_SEVERE_WIDTH)
    g_bounce = (1.0 - severe_ex) * _smoothstep01(
        (float(critic_flip_gain) - _CRITIC_WHOLE_SEVERE_FLOOR)
        / (_CRITIC_WHOLE_FLIP_FLOOR - _CRITIC_WHOLE_SEVERE_FLOOR)
    )
    return float(r_c + (g_rank * g_w * g_bounce) * (m_ceil - r_c))


def _critic_frob_equil_mult_t(
    r_eff_t: torch.Tensor, m_dim: int, critic_flip_gain: float, ema_flip_cos: float
) -> torch.Tensor:
    """Tensor mirror of ``_critic_frob_equil_mult`` for exact 1e-25..1e+25 slow-path parity (0 syncs)."""
    if m_dim < 2:
        return r_eff_t.new_ones(())
    m_ceil = math.sqrt(float(m_dim))
    r_c = r_eff_t.clamp(1.0, m_ceil)
    r_perp = (r_c * r_c - 1.0).clamp_min(0.0).sqrt()
    t_rank = ((r_perp - _CRITIC_FROB_RANK1_LO) / _CRITIC_FROB_RANK1_WIDTH).clamp(0.0, 1.0)
    g_rank = t_rank * t_rank * (3.0 - 2.0 * t_rank)
    g_w = _smoothstep01(((_CRITIC_FROB_WIDTH_LO + _CRITIC_FROB_WIDTH_SPAN) - float(m_dim)) / _CRITIC_FROB_WIDTH_SPAN)
    severe_ex = _smoothstep01((-float(ema_flip_cos) - _CRITIC_WHOLE_SEVERE_LO) / _CRITIC_WHOLE_SEVERE_WIDTH)
    g_bounce = (1.0 - severe_ex) * _smoothstep01(
        (float(critic_flip_gain) - _CRITIC_WHOLE_SEVERE_FLOOR)
        / (_CRITIC_WHOLE_FLIP_FLOOR - _CRITIC_WHOLE_SEVERE_FLOOR)
    )
    return r_c + (g_rank * (g_w * g_bounce)) * (m_ceil - r_c)


_STANDARD_SCALAR_OWNERS = (
    nn.Linear,
    nn.modules.conv._ConvNd,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.modules.batchnorm._BatchNorm,
    nn.modules.instancenorm._InstanceNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


def _module_ambient_width(mod: nn.Module) -> int:
    """Return the local channel/feature width ``>= 2`` that a residual/gate scalar in ``mod`` acts on."""
    proj_width = 0
    norm_width = 0
    param_width = 0
    for child in mod.modules():
        if isinstance(child, nn.Linear):
            if int(child.out_features) >= 2:
                proj_width = int(child.out_features)
            elif proj_width == 0 and int(child.in_features) >= 2:
                proj_width = int(child.in_features)
        elif isinstance(child, nn.modules.conv._ConvNd):
            if int(child.out_channels) >= 2:
                proj_width = int(child.out_channels)
            elif proj_width == 0 and int(child.in_channels) >= 2:
                proj_width = int(child.in_channels)
        elif isinstance(child, nn.MultiheadAttention):
            if int(child.embed_dim) >= 2:
                proj_width = int(child.embed_dim)
        elif isinstance(child, nn.GroupNorm):
            if int(child.num_channels) >= 2:
                norm_width = int(child.num_channels)
        elif isinstance(child, (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm)):
            nf = getattr(child, "num_features", None)
            if nf is not None and int(nf) >= 2:
                norm_width = int(nf)
        elif isinstance(child, nn.LayerNorm) or (hasattr(nn, "RMSNorm") and isinstance(child, nn.RMSNorm)):
            ns = getattr(child, "normalized_shape", ())
            if ns and int(ns[-1]) >= 2:
                norm_width = int(ns[-1])
        else:
            for p_c in child.parameters(recurse=False):
                if p_c.numel() > 1:
                    w_c = int(p_c.shape[0]) if int(p_c.shape[0]) >= 2 else max(int(s) for s in p_c.shape)
                    if w_c >= 2:
                        param_width = w_c
    if proj_width >= 2:
        return proj_width
    if norm_width >= 2:
        return norm_width
    return param_width


def collect_scalar_geometries(modules: Iterable[Optional[nn.Module]]) -> Dict[int, Tuple[bool, int]]:
    """Map ``id(param) -> (is_bias, ambient_width)`` for every ``numel == 1`` parameter.

    - Standard additive scalar biases (e.g. ``Linear(C, 1).bias``, ``Conv2d(C, 1, k).bias``)
      receive ``(True, 1)``, preserving exact bias-tracking step geometry.
    - Non-bias scalar multiplicative gains (e.g. ``[1]`` LayerScale ``gamma``, SAGAN attention
      ``gamma``, ``()`` or ``(1, 1, 1, 1)`` residual gates) receive ``(False, C_local)``, where
      ``C_local`` is the local block channel width that the tied scalar broadcasts across, yielding
      the exact pullback Euclidean metric ``factor = 1 / sqrt(C_local)`` matching a ``[C_local]``
      vector gain.
    """
    geometries: Dict[int, Tuple[bool, int]] = {}
    for root in modules:
        if not isinstance(root, nn.Module):
            continue
        parent_map: Dict[int, nn.Module] = {}
        for mod in root.modules():
            for child in mod.children():
                parent_map[id(child)] = mod
        for mod in root.modules():
            for pname, p in mod.named_parameters(recurse=False):
                if p.numel() != 1:
                    continue
                if isinstance(mod, _STANDARD_SCALAR_OWNERS):
                    geometries[id(p)] = (pname == "bias", 1)
                    continue
                if pname == "bias" and hasattr(mod, "weight"):
                    geometries[id(p)] = (True, 1)
                    continue
                width = 0
                cur: Optional[nn.Module] = mod
                while cur is not None:
                    width = _module_ambient_width(cur)
                    if width >= 2:
                        break
                    cur = parent_map.get(id(cur))
                geometries[id(p)] = (False, max(1, width))
    return geometries


def _update_scale_safe_moments(
    st: Dict[str, Any],
    p: torch.Tensor,
    gf_safe: torch.Tensor,
    g_max: torch.Tensor,
    finite: torch.Tensor,
    g_active: torch.Tensor,
    step_t: int,
    b1_use: float,
    b2_eff: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-safe ``1e-37``-invariant first/second moment update returning ``(m_hat, m_norm, raw_coh, sc)``."""
    if "m_unit" not in st:
        st["m_unit"] = torch.full_like(p, float(st.pop("m_unit_val", 0.0)), dtype=torch.float32)
        st["m_scale"] = torch.full((), float(st.pop("m_scale_val", 0.0)), device=p.device, dtype=torch.float32)
        st["v_rms"] = torch.full_like(p, float(st.pop("v_rms_val", 0.0)), dtype=torch.float32)
        st["v_scale"] = torch.full((), float(st.pop("v_scale_val", 0.0)), device=p.device, dtype=torch.float32)
    else:
        st.pop("m_unit_val", None)
        st.pop("m_scale_val", None)
        st.pop("v_rms_val", None)
        st.pop("v_scale_val", None)
    m_prev_sc = st["m_scale"]
    v_prev_sc = st["v_scale"]
    sc = torch.maximum(torch.maximum(m_prev_sc, v_prev_sc), g_max).clamp_min(1e-38)
    m_rescaled = st["m_unit"] * (m_prev_sc / sc)
    v_rescaled = st["v_rms"] * (v_prev_sc / sc)
    g_scaled = gf_safe / sc
    m_next = torch.where(finite, m_rescaled.mul(b1_use).add(g_scaled, alpha=1.0 - b1_use), m_rescaled)
    v_next = torch.where(
        finite,
        (b2_eff * v_rescaled.square() + (1.0 - b2_eff) * g_scaled.square()).sqrt(),
        v_rescaled,
    )
    new_m_sc = m_next.abs().amax()
    safe_m_sc = torch.where(new_m_sc > 1e-38, new_m_sc, torch.ones_like(new_m_sc))
    st["m_unit"].copy_(torch.where(new_m_sc > 1e-38, m_next / safe_m_sc, torch.zeros_like(m_next)))
    st["m_scale"].copy_(torch.where(new_m_sc > 1e-38, new_m_sc, torch.zeros_like(new_m_sc)) * sc)

    new_v_sc = v_next.abs().amax()
    safe_v_sc = torch.where(new_v_sc > 1e-38, new_v_sc, torch.ones_like(new_v_sc))
    st["v_rms"].copy_(torch.where(new_v_sc > 1e-38, v_next / safe_v_sc, torch.zeros_like(v_next)))
    st["v_scale"].copy_(torch.where(new_v_sc > 1e-38, new_v_sc, torch.zeros_like(new_v_sc)) * sc)

    m_hat = m_next / max(1.0 - (b1_use ** step_t), 1e-8)
    v_hat = v_next / max(math.sqrt(1.0 - (b2_eff ** step_t)), 1e-8)
    m_norm = m_hat.norm()
    v_norm = v_hat.norm()
    raw_coh = torch.where(
        g_active & (v_norm > 1e-30) & (m_norm > 1e-30),
        (m_norm / v_norm.clamp_min(1e-30)).clamp(0.0, 1.0),
        torch.zeros_like(m_norm),
    )
    return m_hat, m_norm, raw_coh, sc


def _enqueue_s6(
    pending_s6: Dict[Tuple[int, int], List[Tuple[torch.Tensor, int, int, float, bool, torch.Tensor]]],
    p: torch.Tensor,
    r_d: int,
    c_d: int,
    aspect_factor: float,
    rate_t: torch.Tensor,
) -> None:
    needs_t_s6 = r_d > c_d
    key_s6 = (c_d, r_d) if needs_t_s6 else (r_d, c_d)
    pending_s6.setdefault(key_s6, []).append((p, r_d, c_d, aspect_factor, needs_t_s6, rate_t))


_BN_WEIGHT_RMS_FLOOR = 0.50
_BN_WEIGHT_RMS_PROJ = 0.55
_BN_VEC_CONST_CACHE: Dict[Tuple[Tuple[int, ...], str, int], torch.Tensor] = {}


def _get_bn_vec_const(numels: Tuple[int, ...], dev: torch.device, mode: int) -> torch.Tensor:
    key = (numels, str(dev), mode)
    cached = _BN_VEC_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    if mode == 0:
        c2 = _BN_WEIGHT_RMS_PROJ * _BN_WEIGHT_RMS_PROJ
        vec = torch.stack([torch.full((), c2 * float(n), device=dev, dtype=torch.float32) for n in numels])
    else:
        vec = torch.stack([torch.full((), _BN_WEIGHT_RMS_FLOOR * math.sqrt(float(n)), device=dev, dtype=torch.float32) for n in numels])
    if len(_BN_VEC_CONST_CACHE) < 64:
        _BN_VEC_CONST_CACHE[key] = vec
    return vec


def _project_bn_weight_tangent_grad(p: torch.Tensor, g_work: torch.Tensor) -> torch.Tensor:
    """Remove inward radial shrinkage from a 1D critic BatchNorm weight gradient when ``rms <= 0.55`` (0 syncs)."""
    w_f = p.detach().float()
    w_sq = (w_f * w_f).sum()
    proj_sq = (_BN_WEIGHT_RMS_PROJ * _BN_WEIGHT_RMS_PROJ) * float(p.numel())
    g_f = g_work.float()
    proj = (g_f * w_f).sum() / w_sq.clamp_min(1e-24)
    g_out = torch.where(
        (w_sq > 1e-24) & (w_sq <= proj_sq),
        g_f - proj.clamp_min(0.0) * w_f,
        g_f,
    )
    return g_out.to(dtype=g_work.dtype)


@torch.no_grad()
def _project_bn_weight_tangent_grads_batch(
    bn_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[int, torch.Tensor]:
    """D2b: Foreach-batched inward-radial tangent projection across all 1D critic BN weights (0 syncs)."""
    if len(bn_pairs) <= 1:
        return {id(p): _project_bn_weight_tangent_grad(p, g) for p, g in bn_pairs}
    dev0 = bn_pairs[0][0].device
    if not all(p.device == dev0 and g.device == dev0 for p, g in bn_pairs):
        return {id(p): _project_bn_weight_tangent_grad(p, g) for p, g in bn_pairs}
    w_list = [p.detach() if p.dtype == torch.float32 else p.detach().float() for p, _ in bn_pairs]
    g_list = [g if g.dtype == torch.float32 else g.float() for _, g in bn_pairs]
    w_sq_v = torch.stack(list(torch._foreach_norm(w_list))).square()
    proj_sq_v = _get_bn_vec_const(tuple(int(p.numel()) for p, _ in bn_pairs), dev0, 0)
    dot_v = torch.stack([torch.dot(gf, wf) for gf, wf in zip(g_list, w_list)])
    coeff_v = torch.where(
        (w_sq_v > 1e-24) & (w_sq_v <= proj_sq_v),
        -(dot_v / w_sq_v.clamp_min(1e-24)).clamp_min(0.0),
        w_sq_v.new_zeros(()),
    )
    g_out_list = list(torch._foreach_addcmul(g_list, w_list, coeff_v.unbind(0)))
    return {
        id(p): (g_o if g_orig.dtype == torch.float32 else g_o.to(dtype=g_orig.dtype))
        for (p, g_orig), g_o in zip(bn_pairs, g_out_list)
    }


def _retract_bn_weight_unit_rms(p: torch.Tensor) -> None:
    """Enforce the lower-bound sphere floor ``rms(p) >= 0.50`` on a 1D critic BatchNorm weight (0 syncs)."""
    floor_norm = _BN_WEIGHT_RMS_FLOOR * math.sqrt(float(p.numel()))
    w_new_norm = p.detach().float().norm()
    scale_bn = torch.where(
        (w_new_norm > 1e-12) & (w_new_norm < floor_norm),
        floor_norm / w_new_norm.clamp_min(1e-12),
        w_new_norm.new_ones(()),
    )
    p.mul_(scale_bn.to(dtype=p.dtype))


@torch.no_grad()
def _retract_bn_weights_unit_rms_batch(bn_params: List[torch.Tensor]) -> None:
    """D2b: Foreach-batched lower-bound sphere floor ``rms(p) >= 0.50`` across 1D critic BN weights (0 syncs)."""
    if len(bn_params) <= 1:
        for p in bn_params:
            _retract_bn_weight_unit_rms(p)
        return
    dev0 = bn_params[0].device
    if not all(p.device == dev0 and p.dtype == torch.float32 for p in bn_params):
        for p in bn_params:
            _retract_bn_weight_unit_rms(p)
        return
    w_norms = torch.stack(list(torch._foreach_norm(bn_params)))
    floor_v = _get_bn_vec_const(tuple(int(p.numel()) for p in bn_params), dev0, 1)
    scales = torch.where(
        (w_norms > 1e-12) & (w_norms < floor_v),
        floor_v / w_norms.clamp_min(1e-12),
        w_norms.new_ones(()),
    )
    torch._foreach_mul_(bn_params, scales.unbind(0))


def _sketch_grad_67(grad: torch.Tensor, roll: int) -> torch.Tensor:
    """Deterministic, degree-0 scale-invariant prime-67 signed CountSketch of a gradient tensor."""
    gf = grad.detach().float().reshape(-1)
    g_max = gf.abs().amax()
    active = torch.isfinite(g_max) & (g_max > 1e-38)
    safe_sc = torch.where(active, g_max, g_max.new_ones(()))
    gf_u = torch.where(active, gf / safe_sc, gf.new_zeros(()))
    n = int(gf_u.numel())
    rem = n % _FLIP_SKETCH_DIM
    if rem:
        gf_u = torch.cat((gf_u, gf_u.new_zeros(_FLIP_SKETCH_DIM - rem)), dim=0)
    rows = gf_u.view(-1, _FLIP_SKETCH_DIM)
    sk = (rows[0::2].sum(dim=0) - rows[1::2].sum(dim=0)) if int(rows.shape[0]) > 1 else rows[0]
    sk = sk / sk.norm().clamp_min(1e-30)
    if roll:
        sk = torch.roll(sk, shifts=roll, dims=0)
    return sk


def _sketch_grad_256(grad: torch.Tensor, roll: int) -> torch.Tensor:
    """Deterministic, degree-0 scale-invariant 256-dim signed CountSketch (stride-sampled for >65,536 elements)."""
    gf = grad.detach().float().reshape(-1)
    g_max = gf.abs().amax()
    active = torch.isfinite(g_max) & (g_max > 1e-38)
    safe_sc = torch.where(active, g_max, g_max.new_ones(()))
    inv_sc = torch.where(active, 1.0 / safe_sc, g_max.new_zeros(()))
    n = int(gf.numel())
    n_full_rows = n // _H1_SKETCH_DIM
    if n_full_rows > 256:
        stride = (n_full_rows + 255) // 256
        rows = gf[: n_full_rows * _H1_SKETCH_DIM].view(n_full_rows, _H1_SKETCH_DIM)[::stride] * inv_sc
    else:
        rem = n % _H1_SKETCH_DIM
        if rem:
            gf = torch.cat((gf, gf.new_zeros(_H1_SKETCH_DIM - rem)), dim=0)
        rows = gf.view(-1, _H1_SKETCH_DIM) * inv_sc
    sk = (rows[0::2].sum(dim=0) - rows[1::2].sum(dim=0)) if int(rows.shape[0]) > 1 else rows[0]
    sk_n = sk.norm()
    sk = torch.where(active & torch.isfinite(sk_n), sk / sk_n.clamp_min(1e-30), sk.new_zeros(()))
    if roll:
        sk = torch.roll(sk, shifts=roll, dims=0)
    return sk


@torch.no_grad()
def _h1_cos_g_m_prev(grad: torch.Tensor, m_buf: torch.Tensor, m_sc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-safe on-device ``<g_hat, m_hat_prev>`` cosine + active flag (0 extra syncs)."""
    gf = grad.detach().float()
    g_max = gf.abs().amax()
    g_ok = torch.isfinite(g_max) & (g_max > 1e-38)
    g_safe = torch.where(g_ok, gf / torch.where(g_ok, g_max, g_max.new_ones(())), torch.zeros_like(gf))
    g_n = g_safe.norm()
    m_f = m_buf.float()
    m_n = m_f.norm()
    pair_ok = g_ok & (g_n > 1e-30) & torch.isfinite(m_sc) & (m_sc > 1e-38) & (m_n > 1e-30)
    denom = (g_n * m_n).clamp_min(1e-30)
    cos_v = ((g_safe * m_f).sum() / denom).clamp(-1.0, 1.0)
    return torch.where(pair_ok, cos_v, cos_v.new_zeros(())), pair_ok.to(dtype=torch.float32)


_H1_ROLL_IDX_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_H1_BLOCK_SIGN_CACHE: Dict[Tuple[Tuple[int, ...], str], torch.Tensor] = {}
_H1_ZERO_PAD_CACHE: Dict[str, torch.Tensor] = {}


def _get_h1_roll_idx(n_items: int, device: torch.device) -> torch.Tensor:
    key = (n_items, str(device))
    cached = _H1_ROLL_IDX_CACHE.get(key)
    if cached is not None:
        return cached
    j = torch.arange(_H1_SKETCH_DIM, device=device, dtype=torch.long).unsqueeze(0)
    shifts = ((torch.arange(n_items, device=device, dtype=torch.long) * 37) % _H1_SKETCH_DIM).unsqueeze(1)
    idx = (j - shifts) % _H1_SKETCH_DIM
    _H1_ROLL_IDX_CACHE[key] = idx
    return idx


def _get_h1_zero_pad(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _H1_ZERO_PAD_CACHE.get(key)
    if cached is None:
        cached = torch.zeros((_H1_SKETCH_DIM,), device=device, dtype=torch.float32)
        if len(_H1_ZERO_PAD_CACHE) < 16:
            _H1_ZERO_PAD_CACHE[key] = cached
    return cached


def _get_h1_block_sign(r_counts: Tuple[int, ...], device: torch.device) -> torch.Tensor:
    key = (r_counts, str(device))
    cached = _H1_BLOCK_SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    n_items = len(r_counts)
    total_r = sum(r_counts)
    b_sign = torch.zeros((n_items, total_r), device=device, dtype=torch.float32)
    off = 0
    for i, rc in enumerate(r_counts):
        if rc > 0:
            b_sign[i, off : off + rc : 2] = 1.0
            if rc > 1:
                b_sign[i, off + 1 : off + rc : 2] = -1.0
            off += rc
    if len(_H1_BLOCK_SIGN_CACHE) < 64:
        _H1_BLOCK_SIGN_CACHE[key] = b_sign
    return b_sign


@torch.no_grad()
def _h1_pre_step_batch(
    h1_items: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]],
    *,
    gpu_norm_map: Optional[Dict[int, torch.Tensor]] = None,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Dict[int, torch.Tensor],
    Dict[int, torch.Tensor],
    Dict[int, torch.Tensor],
]:
    """R2 + D2c DRAM-fused batched GEMM H1 CountSketch + zero-alloc ``torch.dot`` cosine (0 extra syncs)."""
    n_items = len(h1_items)
    dev = h1_items[0][1].device
    g_f_list = [g.detach() if g.dtype == torch.float32 else g.detach().float() for _, g, _ in h1_items]
    g_max_list = list(torch._foreach_norm(g_f_list, ord=float("inf")))
    g_max_map: Dict[int, torch.Tensor] = {id(item[0]): g_max_list[i] for i, item in enumerate(h1_items)}
    g_max_v = torch.stack(g_max_list)
    z0 = g_max_v.new_zeros(())
    g_ok_v = torch.isfinite(g_max_v) & (g_max_v > 1e-38)
    inv_sc_v = torch.where(g_ok_v, 1.0 / g_max_v.clamp_min(1e-38), z0)

    # 1. D2c single-GEMM stride-sampled 256-dim CountSketch across ALL params (replaces per-param mul+slice+sum loop!):
    z_pad = _get_h1_zero_pad(dev)
    row_chunks: List[torch.Tensor] = []
    r_counts_list: List[int] = []
    for gf in g_f_list:
        flat = gf.reshape(-1)
        n_el = int(flat.numel())
        n_full_rows = n_el // _H1_SKETCH_DIM
        if n_full_rows > 256:
            stride = (n_full_rows + 255) // 256
            rows = flat[: n_full_rows * _H1_SKETCH_DIM].view(n_full_rows, _H1_SKETCH_DIM)[::stride]
        else:
            rem = n_el % _H1_SKETCH_DIM
            if rem:
                flat = torch.cat((flat, z_pad[: _H1_SKETCH_DIM - rem]), dim=0)
            rows = flat.view(-1, _H1_SKETCH_DIM)
        row_chunks.append(rows)
        r_counts_list.append(int(rows.shape[0]))
    rows_all = torch.cat(row_chunks, dim=0)
    torch.nan_to_num_(rows_all, nan=0.0, posinf=0.0, neginf=0.0)
    b_sign = _get_h1_block_sign(tuple(r_counts_list), dev)
    sk_mat = torch.mm(b_sign * inv_sc_v.unsqueeze(1), rows_all)
    del rows_all
    sk_n = sk_mat.norm(dim=1, keepdim=True)
    sk_ok = g_ok_v.unsqueeze(1) & torch.isfinite(sk_n)
    sk_mat = torch.where(sk_ok, sk_mat / sk_n.clamp_min(1e-30), z0)
    roll_idx = _get_h1_roll_idx(n_items, dev)
    h1_sk_sum = sk_mat.gather(1, roll_idx).sum(dim=0)

    # 2. Zero-alloc <g_hat, m_hat_prev> cosine via torch.dot + reused norms; caches m_buf.float() & m_n_v for update!
    cos_indices: List[int] = []
    m_f_list: List[torch.Tensor] = []
    m_sc_list: List[torch.Tensor] = []
    m_f_map: Dict[int, torch.Tensor] = {}
    m_n_map: Dict[int, torch.Tensor] = {}
    for i, (p_i, _, st_i) in enumerate(h1_items):
        if "h1_m_buf" in st_i and "h1_m_sc" in st_i:
            mf = st_i["h1_m_buf"].float()
            cos_indices.append(i)
            m_f_list.append(mf)
            m_sc_list.append(st_i["h1_m_sc"])
            m_f_map[id(p_i)] = mf

    if not cos_indices:
        return h1_sk_sum, None, None, None, g_max_map, m_f_map, m_n_map

    if len(cos_indices) == n_items:
        g_cos_list = g_f_list
        inv_sc_cos = inv_sc_v
        g_ok_cos = g_ok_v
    else:
        # 3E-D2: unbind+stack instead of inv_sc_v[list] (zero CUDA Python-list indexing H2D/D2H syncs!).
        g_cos_list = [g_f_list[i] for i in cos_indices]
        inv_sc_u = inv_sc_v.unbind(0)
        inv_sc_cos = torch.stack([inv_sc_u[i] for i in cos_indices])
        g_ok_u = g_ok_v.unbind(0)
        g_ok_cos = torch.stack([g_ok_u[i] for i in cos_indices])
    g_raw_n_list: List[Optional[torch.Tensor]] = []
    miss_pos: List[int] = []
    miss_tensors: List[torch.Tensor] = []
    for k_c, idx_i in enumerate(cos_indices):
        gn_cached = gpu_norm_map.get(id(h1_items[idx_i][0])) if gpu_norm_map is not None else None
        if gn_cached is not None and gn_cached.device == dev:
            g_raw_n_list.append(gn_cached if gn_cached.dtype == torch.float32 else gn_cached.to(dtype=torch.float32))
        else:
            g_raw_n_list.append(None)
            miss_pos.append(k_c)
            miss_tensors.append(g_cos_list[k_c])
    if miss_tensors:
        for k_c, gn_m in zip(miss_pos, torch._foreach_norm(miss_tensors)):
            g_raw_n_list[k_c] = gn_m
    g_raw_n_v = torch.stack([t for t in g_raw_n_list if t is not None])
    g_n_v = g_raw_n_v * inv_sc_cos
    m_n_list = list(torch._foreach_norm(m_f_list))
    for k_c, idx_i in enumerate(cos_indices):
        m_n_map[id(h1_items[idx_i][0])] = m_n_list[k_c]
    m_n_v = torch.stack(m_n_list)
    # 3E-P2: all H1 params are capped <=131K elems (<550 KB total), so _foreach_mul + sum & packed 5-way isfinite save disps cleanly.
    dot_v = torch.stack([t.sum() for t in torch._foreach_mul(g_cos_list, m_f_list)]) * inv_sc_cos
    m_sc_v = torch.stack(m_sc_list)
    m_sc_ok = m_sc_v > 1e-38
    fin5 = torch.isfinite(torch.stack((g_raw_n_v, g_n_v, m_sc_v, m_n_v, dot_v)))
    raw_n_safe = fin5[0] & (g_raw_n_v > 1e-18) & (g_raw_n_v < 1e18)
    h1_cema_ovf_t = (g_ok_cos & m_sc_ok & (~raw_n_safe)).any().to(dtype=torch.float32)
    pair_ok_v = (
        g_ok_cos
        & raw_n_safe
        & fin5.all(dim=0)
        & (g_n_v > 1e-30)
        & m_sc_ok
        & (m_n_v > 1e-30)
    )
    cos_v = (dot_v / (g_n_v * m_n_v).clamp_min(1e-30)).clamp(-1.0, 1.0)
    h1_cema_sum_t = torch.where(pair_ok_v, cos_v, z0).sum()
    h1_cema_cnt_t = pair_ok_v.to(dtype=torch.float32).sum()
    return h1_sk_sum, h1_cema_sum_t, h1_cema_cnt_t, h1_cema_ovf_t, g_max_map, m_f_map, m_n_map


@torch.no_grad()
def _h1_step_update_batch(
    entries: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]],
    g_max_map: Dict[int, torch.Tensor],
    m_f_map: Dict[int, torch.Tensor],
    m_n_map: Dict[int, torch.Tensor],
    *,
    shock_reset: bool,
    alpha_t: float,
) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor, bool]], bool]:
    """R2 8.5x-lean unified 1-formula BF16 HBSM + Wiener SNR batch update (in-place m_f reuse, 0 extra syncs)."""
    n_ent = len(entries)
    p_list: List[torch.Tensor] = []
    g_list: List[torch.Tensor] = []
    g_norm_t_list: List[torch.Tensor] = []
    m_buf_list: List[torch.Tensor] = []
    m_sc_list: List[torch.Tensor] = []
    v_rms_list: List[torch.Tensor] = []
    m_f_list: List[torch.Tensor] = []
    m_n_list: List[torch.Tensor] = []
    g_max_list: List[torch.Tensor] = []
    need_u_blend = (not shock_reset) and abs(alpha_t) > 1e-9

    for p, g, g_norm_t, st in entries:
        is_new = "h1_m_buf" not in st
        if is_new:
            st["h1_m_buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
            if "h1_m_sc" not in st:
                st["h1_m_sc"] = torch.zeros((), device=p.device, dtype=torch.float32)
            else:
                st["h1_m_sc"].zero_()
            if "h1_v_rms" not in st:
                st["h1_v_rms"] = torch.zeros((), device=p.device, dtype=torch.float32)
        p_list.append(p)
        g_list.append(g)
        g_norm_t_list.append(g_norm_t)
        m_buf_list.append(st["h1_m_buf"])
        m_sc_list.append(st["h1_m_sc"])
        v_rms_list.append(st["h1_v_rms"])
        mf = m_f_map.pop(id(p), None)
        if mf is None:
            mf = st["h1_m_buf"].float()
        m_f_list.append(mf)
        if need_u_blend:
            mn = m_n_map.get(id(p))
            m_n_list.append(mn if mn is not None else (g_norm_t.new_zeros(()) if is_new else mf.norm()))
        gm = g_max_map.get(id(p))
        g_max_list.append(gm if gm is not None else g.abs().amax())

    g_norm_v = torch.stack(g_norm_t_list)
    if shock_reset:
        torch._foreach_zero_(m_buf_list)
        torch._foreach_zero_(m_sc_list)
        torch._foreach_copy_(v_rms_list, g_norm_v.unbind(0))
        ones_u = g_norm_v.new_ones(n_ent).unbind(0)
        return {id(p): (g, o_i, False) for p, g, o_i in zip(p_list, g_list, ones_u)}, False

    g_max_v = torch.stack(g_max_list)
    m_sc_prev_v = torch.stack(m_sc_list)
    v_rms_prev_v = torch.stack(v_rms_list)
    z0 = g_norm_v.new_zeros(())
    o0 = g_norm_v.new_ones(())
    has_prev_v = m_sc_prev_v > 1e-38
    sc_v = torch.maximum(m_sc_prev_v, g_max_v).clamp_min(1e-38)
    g_inv_sc_v = 1.0 / sc_v
    g_s_norm_v = g_norm_v * g_inv_sc_v

    # 1. Compute unified 1-formula u_dir FIRST (m_prev_u == m_f / ||m_f||), skipping ALL alloc when neutral!
    if need_u_blend:
        m_f_norm_v = torch.stack(m_n_list)
        use_blend_v = has_prev_v & (g_s_norm_v > 1e-30) & (m_f_norm_v > 1e-30)
        cg_v = torch.where(use_blend_v, g_norm_v.new_full((), 1.0 + alpha_t), o0)
        cm_v = torch.where(
            use_blend_v,
            (-alpha_t) * (g_norm_v / m_f_norm_v.clamp_min(1e-30)),
            z0,
        )
        u_dir_list = list(torch._foreach_mul(g_list, cg_v.unbind(0)))
        torch._foreach_addcmul_(u_dir_list, m_f_list, cm_v.unbind(0))
        u_mod = True
    else:
        u_dir_list = g_list
        u_mod = False

    # 2. Mutate m_f_list strictly IN-PLACE: m_f -> m_next -> m_unit -> BF16 m_buf (0 full-model temps!)
    m_coeff_v = torch.where(has_prev_v, _H1_BETA_M * (m_sc_prev_v * g_inv_sc_v), z0)
    g_s_w_v = torch.where(has_prev_v, (1.0 - _H1_BETA_M) * g_inv_sc_v, g_inv_sc_v)
    torch._foreach_mul_(m_f_list, m_coeff_v.unbind(0))
    torch._foreach_addcmul_(m_f_list, g_list, g_s_w_v.unbind(0))

    m_next_max_v = torch.stack(torch._foreach_norm(m_f_list, ord=float("inf")))
    m_next_norm_v = torch.stack(torch._foreach_norm(m_f_list))
    m_next_act_v = torch.isfinite(m_next_max_v) & (m_next_max_v > 1e-38)
    m_next_inv_v = torch.where(m_next_act_v, 1.0 / m_next_max_v.clamp_min(1e-38), z0)
    torch._foreach_mul_(m_f_list, m_next_inv_v.unbind(0))
    torch._foreach_copy_(m_buf_list, m_f_list)
    m_f_list.clear()
    m_sc_new_v = torch.where(m_next_act_v, m_next_max_v, z0) * sc_v
    torch._foreach_copy_(m_sc_list, m_sc_new_v.unbind(0))

    v_has_prev_v = v_rms_prev_v > 1e-38
    v_sc_v = torch.maximum(v_rms_prev_v, g_norm_v).clamp_min(1e-38)
    v_inv_sc_v = 1.0 / v_sc_v
    v_upd_v = torch.hypot(
        (math.sqrt(_H1_BETA_V) * v_inv_sc_v) * v_rms_prev_v,
        (math.sqrt(1.0 - _H1_BETA_V) * v_inv_sc_v) * g_norm_v,
    ) * v_sc_v
    v_next_v = torch.where(v_has_prev_v, v_upd_v, g_norm_v)
    torch._foreach_copy_(v_rms_list, v_next_v.unbind(0))

    v_scaled_v = (v_next_v * g_inv_sc_v).clamp_min(1e-38)
    snr_ratio_sq_v = (m_next_norm_v / v_scaled_v).square()
    chi_raw_v = ((snr_ratio_sq_v - _H1_NOISE_FLOOR) * (1.0 / (1.0 - _H1_NOISE_FLOOR))).clamp(0.0, 1.0)
    chi_v = torch.where(has_prev_v & (v_next_v > 1e-38), chi_raw_v, o0)

    chi_u = chi_v.unbind(0)
    return {id(p): (u_i, c_i, u_mod) for p, u_i, c_i in zip(p_list, u_dir_list, chi_u)}, u_mod


@torch.no_grad()
def _h1_step_update(
    st: Dict[str, Any],
    p: torch.Tensor,
    gf_safe: torch.Tensor,
    g_max_t: torch.Tensor,
    g_norm_t: torch.Tensor,
    finite_t: torch.Tensor,
    g_active_t: torch.Tensor,
    *,
    shock_reset: bool,
    alpha_t: float,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Scale-safe (1e-37..1e+37) BF16 H1 unified 1-formula HBSM update + H4 Wiener SNR ``chi_t`` (0 extra syncs)."""
    if "h1_m_buf" not in st:
        st["h1_m_buf"] = torch.zeros_like(p, dtype=torch.bfloat16)
        if "h1_m_sc" not in st:
            st["h1_m_sc"] = torch.zeros((), device=p.device, dtype=torch.float32)
        else:
            st["h1_m_sc"].zero_()
        if "h1_v_rms" not in st:
            st["h1_v_rms"] = torch.zeros((), device=p.device, dtype=torch.float32)

    if shock_reset:
        st["h1_m_buf"].zero_()
        st["h1_m_sc"].zero_()
        st["h1_v_rms"].copy_(torch.where(g_active_t, g_norm_t, st["h1_v_rms"].new_zeros(())))
        return gf_safe, g_norm_t.new_ones(()), False

    m_sc_prev = st["h1_m_sc"]
    v_rms_prev = st["h1_v_rms"]
    has_prev = m_sc_prev > 1e-38
    sc = torch.maximum(m_sc_prev, g_max_t).clamp_min(1e-38)
    m_prev = st["h1_m_buf"].float() * (m_sc_prev / sc)
    g_s = gf_safe / sc
    m_cand = torch.where(has_prev, _H1_BETA_M * m_prev + (1.0 - _H1_BETA_M) * g_s, g_s)
    m_next = torch.where(finite_t, m_cand, m_prev)

    m_next_max = m_next.abs().amax()
    m_next_act = torch.isfinite(m_next_max) & (m_next_max > 1e-38)
    m_next_safe = torch.where(m_next_act, m_next_max, m_next_max.new_ones(()))
    st["h1_m_buf"].copy_(torch.where(m_next_act, m_next / m_next_safe, torch.zeros_like(m_next)).to(torch.bfloat16))
    st["h1_m_sc"].copy_(torch.where(m_next_act, m_next_max, m_next_max.new_zeros(())) * sc)

    v_has_prev = v_rms_prev > 1e-38
    v_sc = torch.maximum(v_rms_prev, g_norm_t).clamp_min(1e-38)
    v_upd = torch.hypot(
        math.sqrt(_H1_BETA_V) * (v_rms_prev / v_sc),
        math.sqrt(1.0 - _H1_BETA_V) * (g_norm_t / v_sc),
    ) * v_sc
    v_next = torch.where(g_active_t, torch.where(v_has_prev, v_upd, g_norm_t), v_rms_prev)
    st["h1_v_rms"].copy_(v_next)

    m_next_norm_s = m_next.norm()
    v_scaled = (v_next / sc).clamp_min(1e-38)
    snr_ratio_sq = (m_next_norm_s / v_scaled).square()
    chi_raw = ((snr_ratio_sq - _H1_NOISE_FLOOR) / (1.0 - _H1_NOISE_FLOOR)).clamp(0.0, 1.0)
    chi_t = torch.where(has_prev & g_active_t & (v_next > 1e-38), chi_raw, chi_raw.new_ones(()))

    g_s_norm = g_s.norm()
    if abs(alpha_t) > 1e-9:
        m_prev_norm_s = m_prev.norm()
        g_u = g_s / g_s_norm.clamp_min(1e-30)
        m_prev_u = m_prev / m_prev_norm_s.clamp_min(1e-30)
        u_s = torch.where(
            has_prev & g_active_t & (g_s_norm > 1e-30) & (m_prev_norm_s > 1e-30),
            ((1.0 + alpha_t) * g_u - alpha_t * m_prev_u) * g_s_norm,
            g_s,
        )
        return u_s * sc, chi_t, True
    return gf_safe, chi_t, False


def _module_has_dropout(module: nn.Module) -> bool:
    for m in module.modules():
        if isinstance(m, (nn.modules.dropout._DropoutNd, nn.AlphaDropout, nn.FeatureAlphaDropout)):
            return True
    return False


@torch.no_grad()
def _eval_probe_forward_fast(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    record: Any,
    det_cache: Dict[int, bool],
) -> Optional[torch.Tensor]:
    """Deterministic RNG fast-path for probe forward: verifies zero RNG touch once, then skips 4 RNG save/restores."""
    mid = id(module)
    is_det = det_cache.get(mid)
    if is_det is True:
        modes = [(m, m.training) for m in module.modules()]
        prev_probe = bool(getattr(record, "_in_probe", False)) if record is not None else False
        if record is not None:
            record._in_probe = True
        try:
            module.eval()
            first_p = next(module.parameters(), None)
            use_bf16 = (
                first_p is not None
                and first_p.device.type == "cuda"
                and bool(getattr(module, "_particlegan_bf16_autocast", getattr(module, "_unified_v4_bf16_autocast", False)))
            )
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = module(*args, **kwargs)
            else:
                out = module(*args, **kwargs)
            target = out[0] if isinstance(out, (tuple, list)) and out else out
            if not isinstance(target, torch.Tensor):
                return None
            return target.detach().to(dtype=torch.float32)
        finally:
            if record is not None:
                record._in_probe = prev_probe
            for m, flag in modes:
                m.training = flag

    if is_det is False:
        return _eval_probe_forward(module, args, kwargs, record)

    # First probe on this module: check statically for Dropout and dynamically for any RNG mutation.
    if _module_has_dropout(module):
        det_cache[mid] = False
        return _eval_probe_forward(module, args, kwargs, record)

    modes = [(m, m.training) for m in module.modules()]
    prev_probe = bool(getattr(record, "_in_probe", False)) if record is not None else False
    cpu_rng = torch.get_rng_state()
    py_rng = random.getstate()
    np_mod = sys.modules.get("numpy")
    np_rng = np_mod.random.get_state() if np_mod is not None and hasattr(np_mod, "random") else None
    cuda_rng = None
    cuda_dev = None
    if torch.cuda.is_initialized():
        cuda_dev = torch.cuda.current_device()
        cuda_rng = torch.cuda.get_rng_state(cuda_dev)
    if record is not None:
        record._in_probe = True
    try:
        module.eval()
        first_p = next(module.parameters(), None)
        use_bf16 = (
            first_p is not None
            and first_p.device.type == "cuda"
            and bool(getattr(module, "_particlegan_bf16_autocast", getattr(module, "_unified_v4_bf16_autocast", False)))
        )
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = module(*args, **kwargs)
        else:
            out = module(*args, **kwargs)
        rng_clean = torch.equal(torch.get_rng_state(), cpu_rng) and (random.getstate() == py_rng)
        if rng_clean and cuda_rng is not None and cuda_dev is not None:
            rng_clean = torch.equal(torch.cuda.get_rng_state(cuda_dev), cuda_rng)
        if rng_clean and np_rng is not None and np_mod is not None:
            np_after = np_mod.random.get_state()
            rng_clean = (
                np_after[0] == np_rng[0]
                and int(np_after[2]) == int(np_rng[2])
                and int(np_after[3]) == int(np_rng[3])
                and float(np_after[4]) == float(np_rng[4])
                and bool((np_after[1] == np_rng[1]).all())
            )
        det_cache[mid] = bool(rng_clean)
        target = out[0] if isinstance(out, (tuple, list)) and out else out
        if not isinstance(target, torch.Tensor):
            return None
        return target.detach().to(dtype=torch.float32)
    finally:
        if record is not None:
            record._in_probe = prev_probe
        for m, flag in modes:
            m.training = flag
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None and cuda_dev is not None:
            torch.cuda.set_rng_state(cuda_rng, cuda_dev)
        random.setstate(py_rng)
        if np_rng is not None and np_mod is not None:
            np_mod.random.set_state(np_rng)


def _reachable_param_ids(loss: torch.Tensor, param_ids: set[int]) -> set[int]:
    """Return the subset of ``param_ids`` reachable from scalar ``loss`` via autograd edges (0 autograd.grad)."""
    touched: set[int] = set()
    seen: set[int] = set()
    stack: List[Any] = [getattr(loss, "grad_fn", None)]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        var = getattr(node, "variable", None)
        if isinstance(var, torch.Tensor) and id(var) in param_ids:
            touched.add(id(var))
        for nxt, _ in getattr(node, "next_functions", ()):
            if nxt is not None:
                stack.append(nxt)
    return touched


class UnifiedV22Optimizer(UnifiedV11EquilibratedOptimizer):
    """Energy-optimal, zero-sync, Law-4-hardened equilibrated optimizer (`unified_v22_equil`)."""

    family = "unified_v22_equil"
    recipe_optimizer_family = "unified_v22_equil"
    _SUPPORTS_ZEROSYNC_V4_TENSORS: bool = True

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 0.014,
        betas: Tuple[float, float] = (0.0, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = False,
        smoothing: float = 0.0,
        direction_blend: bool = False,
        generator_free: bool = False,
        h1_h4: bool = True,
        h3_pe: bool = True,
        h6_event: bool = True,
        v22_h1_max_elem: int = 0,
        **options: Any,
    ) -> None:
        if type(h1_h4) is not bool:
            raise ValueError("h1_h4 must be a boolean")
        if type(h3_pe) is not bool:
            raise ValueError("h3_pe must be a boolean")
        if type(h6_event) is not bool:
            raise ValueError("h6_event must be a boolean")
        if type(v22_h1_max_elem) is not int or v22_h1_max_elem < 0:
            raise ValueError("v22_h1_max_elem must be a non-negative integer")
        self._pending_k1_cg: Optional[Dict[str, Any]] = None
        self._cg_stats_raw: Dict[str, Any] = {}
        self._db_stats_raw: Dict[str, Any] = {}
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            amsgrad=amsgrad,
            smoothing=smoothing,
            direction_blend=direction_blend,
            **options,
        )
        self.family = "unified_v22_equil"
        self.recipe_optimizer_family = "unified_v22_equil"
        self._h1_h4: bool = h1_h4
        self._h3_pe: bool = h3_pe
        self._h6_event: bool = h6_event
        self._v22_h1_max_elem: int = v22_h1_max_elem
        self.ns_2d_activations: int = 0
        self.ns_5step_calls: int = 0
        self.fast_path_updates: int = 0
        self.critic_ns_calls: int = 0
        self.s6_skipped_deadband: int = 0
        self.s6_skipped_power_iter: int = 0
        self.h6_probes_skipped: int = 0
        self.pe_step_counts: Dict[int, int] = {2: 0, 3: 0, 4: 0, 5: 0}
        self._generator_free: bool = bool(generator_free)
        self._ema_flip_cos: float = 0.0
        self._critic_flip_gain: float = 1.0
        self._prev_flip_sketch: Optional[torch.Tensor] = None
        self._h1_prev_sketch: Optional[torch.Tensor] = None
        self._h1_ema_sketch: Optional[torch.Tensor] = None
        self._h1_ema_c1: float = 0.0
        self._h1_ema_cema: float = 0.0
        self._ema_pullback_L: float = 0.0
        self._g_probe_arc: float = 1.0
        self._h6_adabb_boost: float = 1.0
        self._gen_is_deterministic_cache: Dict[int, bool] = {}
        self._g_peak_ref: float = 0.0
        self._g_peak_ref_t: Optional[torch.Tensor] = None
        self._ema_ref_data_scale: float = 0.0
        self._prev_data_scale: float = 0.0
        self._peak_data_scale: float = 0.0
        self._ds_drop: float = 1.0
        self._dense_metrics_cache: Dict[int, Tuple[int, int, int, float, float]] = {}
        self._conv_metrics_cache: Dict[Tuple[int, Tuple[bool, int]], Tuple[float, float]] = {}
        self._conv_polar_metrics_cache: Dict[
            Tuple[int, Tuple[bool, int], bool], Optional[Tuple[int, int, int, float, float, int, float]]
        ] = {}
        self._scalar_geometries: Dict[int, Tuple[bool, int]] = {}
        self._fallback_ambient_width: Optional[int] = None
        self._protected_indices: Optional[List[int]] = None
        self._protected_single_exact: bool = False
        for grp in self.param_groups:
            if grp["algorithm"] == "unified_v11_equil":
                grp["algorithm"] = self.family

    def _flush_pending_k1_cg(self) -> None:
        """Flush lazy 0-d GPU accumulators from branchless K=1 direction_blend into host stat dicts."""
        pend = self._pending_k1_cg
        if pend is None:
            return
        self._pending_k1_cg = None
        vals = torch.stack(
            (
                pend["projected_steps"],
                pend["conflict_steps"],
                pend["blended_steps"],
                pend["max_before"],
                pend["max_after"],
                pend["ratio_sum"],
                pend["max_ratio"],
            )
        ).tolist()
        cg = self._cg_stats_raw
        db = self._db_stats_raw
        cg["steps"] = int(cg["steps"]) + int(pend["steps"])
        cg["projected_steps"] = int(cg["projected_steps"]) + int(round(vals[0]))
        db["conflict_steps"] = int(db["conflict_steps"]) + int(round(vals[1]))
        db["blended_steps"] = int(db["blended_steps"]) + int(round(vals[2]))
        cg["max_derivative_before"] = max(float(cg["max_derivative_before"]), float(vals[3]))
        cg["max_derivative_after"] = max(float(cg["max_derivative_after"]), float(vals[4]))
        db["retained_norm_ratio_sum"] = float(vals[5])
        db["max_retained_norm_ratio"] = max(float(db["max_retained_norm_ratio"]), float(vals[6]))

    @property
    def constraint_geometry_stats(self) -> Dict[str, Any]:
        self._flush_pending_k1_cg()
        return self._cg_stats_raw

    @constraint_geometry_stats.setter
    def constraint_geometry_stats(self, value: Dict[str, Any]) -> None:
        self._pending_k1_cg = None
        self._cg_stats_raw = value

    @property
    def direction_blend_stats(self) -> Dict[str, Any]:
        self._flush_pending_k1_cg()
        return self._db_stats_raw

    @direction_blend_stats.setter
    def direction_blend_stats(self, value: Dict[str, Any]) -> None:
        self._pending_k1_cg = None
        self._db_stats_raw = value

    def abort_pending(self) -> None:
        super().abort_pending()
        self._protected_indices = None
        self._protected_single_exact = False

    def _has_nonzero_momentum(self) -> bool:
        return any(float(grp["betas"][0]) > 0.0 for grp in self.param_groups)

    def _bind_protected_subset(
        self,
        only_ids: Optional[set[int]],
        *,
        check_finite: bool = True,
    ) -> None:
        pieces: List[torch.Tensor] = []
        active_indices: List[int] = []
        p_idx = 0
        for grp in self.param_groups:
            is_prior_sampled = grp["algorithm"] == "unified_prior" and grp.get("sampled_rows_required", True)
            for p in grp["params"]:
                cur_idx = p_idx
                p_idx += 1
                if only_ids is not None and id(p) not in only_ids:
                    continue
                active_indices.append(cur_idx)
                g = p.grad
                if g is None:
                    pieces.append(p.new_zeros(p.numel()))
                elif is_prior_sampled:
                    raw_rows = self._sampled_rows.get(p)
                    if raw_rows is None:
                        raise ValueError("direction_blend requires explicit sampled rows")
                    row_mask = torch.zeros(int(g.shape[0]), device=g.device, dtype=torch.bool)
                    if raw_rows.numel() > 0:
                        row_mask.index_fill_(0, raw_rows, True)
                    masked = torch.where(row_mask.unsqueeze(1), g.detach(), g.new_zeros(()))
                    pieces.append(masked.reshape(-1))
                else:
                    pieces.append(g.detach().reshape(-1))
        normal = torch.cat(pieces) if pieces else torch.empty(0)
        stacked = normal.unsqueeze(0)
        if check_finite and stacked.numel() > 0 and not bool(torch.isfinite(stacked).all()):
            self._protected = None
            self._protected_indices = None
            self._protected_single_exact = False
            raise ValueError("nonfinite direction_blend protected gradient")
        self._protected = stacked
        self._protected_indices = None if only_ids is None else active_indices
        self._protected_single_exact = False

    def bind_protected_single_exact(self) -> None:
        """Algebraic K=1 non-ascent fast path: 0 param clones, 0 grad clones, 0 FP64, 0 syncs."""
        if not self.direction_blend:
            return
        if self._protected is not None or self._protected_single_exact:
            raise ValueError("unified_v22 direction_blend losses already pending")
        for grp in self.param_groups:
            if grp["algorithm"] == "unified_prior" and grp.get("sampled_rows_required", True):
                for p in grp["params"]:
                    if p.grad is not None and p not in self._sampled_rows:
                        raise ValueError("direction_blend requires explicit sampled rows")
        if self._has_nonzero_momentum():
            mom_ids = {id(p) for grp in self.param_groups if float(grp["betas"][0]) > 0.0 for p in grp["params"]}
            self._bind_protected_subset(mom_ids, check_finite=True)
            return
        self._protected = None
        self._protected_indices = None
        self._protected_single_exact = True

    def bind_origin_sample(self, sample: Optional[torch.Tensor]) -> None:
        """No-op hook preserving caller API compatibility without step-clock origin damping."""
        del sample
        self._origin_norm = None
        self._origin_norm_t = None

    def bind_protected_from_grads(self, *, exact_single: bool = False) -> None:
        """Capture current parameter gradients into ``_protected`` for single-loss non-ascent enforcement."""
        if not self.direction_blend:
            return
        if exact_single:
            self.bind_protected_single_exact()
            return
        if self._protected is not None or self._protected_single_exact:
            raise ValueError("unified_v22 direction_blend losses already pending")
        self._bind_protected_subset(None, check_finite=True)

    def backward_with_protected(
        self,
        loss_gan: torch.Tensor,
        aux_loss: Optional[torch.Tensor] = None,
    ) -> None:
        """Single-backward ``loss_gan`` + optional ``aux_loss`` with algebraic K=1 / sparse-aux protection."""
        if not isinstance(loss_gan, torch.Tensor) or loss_gan.ndim != 0 or not loss_gan.requires_grad:
            raise ValueError("one active scalar protected loss required")
        if self.direction_blend and (self._protected is not None or self._protected_single_exact):
            raise ValueError("unified_v22 direction_blend losses already pending")
        has_aux = isinstance(aux_loss, torch.Tensor) and aux_loss.ndim == 0 and aux_loss.requires_grad
        loss_gan.backward()
        if self.direction_blend:
            touched: set[int] = set()
            if has_aux:
                assert aux_loss is not None
                touched |= _reachable_param_ids(aux_loss, {id(p) for p in self._parameters()})
            if self._has_nonzero_momentum():
                touched |= {id(p) for grp in self.param_groups if float(grp["betas"][0]) > 0.0 for p in grp["params"]}
            if not touched:
                self.bind_protected_single_exact()
            else:
                # Sparse aux protection: clone ONLY aux/momentum-touched params (e.g. prior.z 16 KB,
                # 0 clones/0 FP64 on untouched 12.2M-param G); finiteness verified in step()'s sync.
                self._bind_protected_subset(touched, check_finite=False)
        if has_aux:
            assert aux_loss is not None
            aux_loss.backward()

    def bind_protected_losses(self, losses: Iterable[torch.Tensor], *, protected_evaluator: Any = None) -> None:
        """Compute protected-loss normals for 1 or 2 losses using ``.backward(..., inputs=...)`` (`0` `autograd.grad`)."""
        del protected_evaluator
        if not self.direction_blend:
            return
        if self._protected is not None or self._protected_single_exact:
            raise ValueError("unified_v22 direction_blend losses already pending")
        loss_tuple = tuple(losses)
        if not 1 <= len(loss_tuple) <= 2 or any(
            not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.requires_grad for loss in loss_tuple
        ):
            raise ValueError("one or two active scalar protected losses required")
        parameters = self._parameters()
        trainable_p = [p for p in parameters if p.requires_grad]
        saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        normals: List[torch.Tensor] = []
        try:
            for loss_k in loss_tuple:
                for p in parameters:
                    p.grad = None
                if trainable_p:
                    loss_k.backward(retain_graph=True, inputs=trainable_p)
                pieces: List[torch.Tensor] = []
                for grp in self.param_groups:
                    is_prior_sampled = grp["algorithm"] == "unified_prior" and grp.get("sampled_rows_required", True)
                    for p in grp["params"]:
                        g = p.grad
                        if g is None:
                            pieces.append(p.new_zeros(p.numel()))
                        elif is_prior_sampled:
                            rows = self.sampled_rows_for(p)
                            if rows is None:
                                raise ValueError("direction_blend requires explicit sampled rows")
                            masked = torch.zeros_like(g)
                            masked[rows] = g.detach()[rows]
                            pieces.append(masked.reshape(-1))
                        else:
                            pieces.append(g.detach().reshape(-1))
                normals.append(torch.cat(pieces))
        finally:
            for p, sg in zip(parameters, saved_grads):
                p.grad = sg
        stacked = torch.stack(normals)
        if not bool(torch.isfinite(stacked).all()):
            self._protected = None
            self._protected_indices = None
            self._protected_single_exact = False
            raise ValueError("nonfinite direction_blend protected gradient")
        self._protected = stacked
        self._protected_indices = None
        self._protected_single_exact = False

    def _is_spatial_conv(self, p: torch.Tensor) -> bool:
        """True strictly for registered Conv1d/2d & ConvTranspose1d/2d excluding ungrouped k=1 Conv1d / 1x1 Conv2d."""
        if p.ndim not in (3, 4):
            return False
        layout = self._conv_layouts.get(id(p))
        if layout is None:
            return False
        is_trans, groups_c = layout
        if p.ndim == 4:
            if (not is_trans) and groups_c == 1 and int(p.shape[2]) == 1 and int(p.shape[3]) == 1:
                return False
            return True
        if (not is_trans) and groups_c == 1 and int(p.shape[2]) == 1:
            return False
        return True

    def _is_batched_matrix_3d(self, p: torch.Tensor) -> bool:
        """True for non-conv 3D batched 2D matrix stacks ``[E, R, C]`` (e.g. MoE expert weights)."""
        return (
            p.ndim == 3
            and id(p) not in self._conv_layouts
            and int(p.shape[0]) >= 2
            and int(p.shape[1]) >= 2
            and int(p.shape[2]) >= 2
        )

    def _is_singleton_matrix_3d(self, p: torch.Tensor) -> bool:
        """True for non-conv 3D singleton-leading matrices ``(1, L, D)`` (e.g. ``pos_emb``, ``ctx_pos``)."""
        return (
            p.ndim == 3
            and id(p) not in self._conv_layouts
            and int(p.shape[0]) == 1
            and int(p.shape[1]) >= 2
            and int(p.shape[2]) >= 2
        )

    def _dense_2d_shape(self, p: torch.Tensor) -> Tuple[int, int]:
        """Canonical 2D ``(rows, cols)`` shape for dense matrices, squeezing leading batch singleton ``(1, L, D) -> (L, D)``."""
        if self._is_singleton_matrix_3d(p):
            return int(p.shape[1]), int(p.shape[2])
        r_d = int(p.shape[0])
        c_d = int(p.numel() // max(1, r_d))
        return r_d, c_d

    def _batched_matrix_3d_metrics(self, p: torch.Tensor) -> Tuple[int, int, int, float, float]:
        """Per-slice ``(r_d, c_d, m_dim, factor, sv_denom_sqrt)`` for batched 3D matrices ``[E, R, C]``."""
        r_d = int(p.shape[1])
        c_d = int(p.shape[2])
        m_dim = min(r_d, c_d)
        factor = math.sqrt(max(1.0, float(r_d) / float(max(1, c_d))))
        sv_denom_sqrt = math.sqrt(float(max(1, m_dim)))
        return r_d, c_d, m_dim, factor, sv_denom_sqrt

    def _is_broadcast_vector(self, p: torch.Tensor) -> bool:
        """True for 3D+ broadcast channel vectors such as ``(1, C, 1, 1)``, ``(1, 1, 1, C)``, ``(C, 1, 1)``.

        Excludes 2D matrices (e.g. ``Linear(1, C)`` of shape ``(C, 1)``) and registered Conv weights
        (e.g. ``Conv2d(1, C, 1)`` of shape ``(C, 1, 1, 1)``) so ungrouped ``1x1 Conv2d == 2D Linear``
        parity stays exact while GRN and LayerScale broadcast vectors match 1D ``(C,)`` geometry.
        """
        return (
            p.ndim >= 3
            and p.numel() > 1
            and max(int(s) for s in p.shape) == int(p.numel())
            and id(p) not in self._conv_layouts
        )

    def _resolve_scalar_geometry(self, p: torch.Tensor) -> Tuple[bool, int]:
        """Return ``(is_bias, ambient_width)`` for a ``numel == 1`` parameter."""
        geom = self._scalar_geometries.get(id(p))
        if geom is not None:
            return geom
        # Unbound fallback when constructed from raw parameter iterables without module binding:
        # detect standard ``(weight[1, C], bias[1])`` readout pairs and otherwise infer ambient width.
        prev_p: Optional[torch.Tensor] = None
        for grp in self.param_groups:
            for q in grp["params"]:
                if q is p:
                    if (
                        p.ndim == 1
                        and prev_p is not None
                        and prev_p.ndim >= 2
                        and int(prev_p.shape[0]) == 1
                        and prev_p.numel() > 1
                    ):
                        return (True, 1)
                    break
                prev_p = q
        if self._fallback_ambient_width is None:
            widths: List[int] = []
            for grp in self.param_groups:
                for q in grp["params"]:
                    if q.numel() <= 1:
                        continue
                    if q.ndim >= 2:
                        w_q = int(q.shape[0]) if int(q.shape[0]) >= 2 else max(int(s) for s in q.shape)
                    else:
                        w_q = int(q.shape[0])
                    if w_q >= 2:
                        widths.append(w_q)
            self._fallback_ambient_width = min(widths) if widths else 1
        return (False, self._fallback_ambient_width)

    def current_stiff_gate(self) -> float:
        """Floor-overshoot or sustained period-2 flip stiffness gate (scale-equivariant under downward shocks)."""
        ds_drop = max(1e-4, min(1.0, float(self._ds_drop)))
        ema_fg = min(1.0, float(self._ema_func_gain) / ds_drop)
        g_abs = _smoothstep01((_GEN_STIFF_ABS_HI - ema_fg) / _GEN_STIFF_ABS_WIDTH)
        g_flip = _smoothstep01((0.60 - ema_fg) / 0.30) * _smoothstep01((-float(self._ema_flip_cos) - 0.50) / 0.15)
        return max(g_abs, g_flip)

    def _update_period2_flip_feedback(self, *, s_therm: float) -> None:
        """Zero-B/param (268 B total) prime-67 CountSketch closed-loop Period-2 Flip-Bifurcation controller."""
        ds_drop = max(1e-4, min(1.0, float(self._ds_drop)))
        ema_fg = min(1.0, float(self._ema_func_gain) / ds_drop)
        fg_floor = max(1e-4, _GEN_FG_FLOOR * ds_drop)
        if ema_fg < 0.60 and s_therm >= 0.5:
            sk_sum: Optional[torch.Tensor] = None
            idx_l = 0
            for grp in self.param_groups:
                if self._player(grp["role"]) != "generator":
                    continue
                for p in grp["params"]:
                    if (
                        p.ndim >= 2
                        and min(*self._dense_2d_shape(p)) >= 2
                        and p.grad is not None
                    ):
                        sk_l = _sketch_grad_67(p.grad, (idx_l * 13) % _FLIP_SKETCH_DIM)
                        sk_sum = sk_l if sk_sum is None else (sk_sum + sk_l)
                        idx_l += 1
            if sk_sum is not None:
                sk_nrm = sk_sum.norm()
                sk_u = sk_sum / sk_nrm.clamp_min(1e-30)
                prev = self._prev_flip_sketch
                if prev is not None:
                    if prev.device != sk_u.device:
                        prev = prev.to(device=sk_u.device, dtype=sk_u.dtype)
                    rho_val, nrm_val = torch.stack(((sk_u * prev).sum(), sk_nrm)).tolist()
                    if math.isfinite(nrm_val) and nrm_val > 1e-30 and math.isfinite(rho_val):
                        rho = max(-1.0, min(1.0, float(rho_val)))
                        self._ema_flip_cos = float(0.90 * self._ema_flip_cos + 0.10 * rho)
                        self._prev_flip_sketch = sk_u
                else:
                    nrm_val = float(sk_nrm.item())
                    if math.isfinite(nrm_val) and nrm_val > 1e-30:
                        self._prev_flip_sketch = sk_u
            flip_excess = _smoothstep01((-self._ema_flip_cos - 0.45) / 0.20)
            if flip_excess > 0.0 and ema_fg < 0.55:
                self._ema_func_gain = max(fg_floor, float(self._ema_func_gain) * (1.0 - 0.04 * flip_excess))
        else:
            self._prev_flip_sketch = None
            self._ema_flip_cos = float(self._ema_flip_cos * 0.95)

    def _is_contracting_critic_readout(self, p: torch.Tensor) -> bool:
        """True for wide contracting scalar critic readouts: Linear(d, 1) and Conv1d/2d(d, 1, k) with d >= 2."""
        if p.ndim < 2 or p.numel() <= 1:
            return False
        if self._is_spatial_conv(p):
            c0, c1 = int(p.shape[0]), int(p.shape[1])
            is_trans, groups_c = self._conv_layouts.get(id(p), (False, 1))
            out_ch = c1 * groups_c if is_trans else c0
            in_ch = c0 if is_trans else c1 * groups_c
            return out_ch == 1 and out_ch < in_ch
        if self._is_batched_matrix_3d(p) or self._is_broadcast_vector(p):
            return False
        r_d, c_d = self._dense_2d_shape(p)
        return r_d == 1 and c_d >= 2

    def _spatial_conv_capacity_ranks(self, p: torch.Tensor) -> Tuple[int, int]:
        """Return ``(m_g, m_min)`` for a spatial Conv1d/2d or ConvTranspose1d/2d weight tensor."""
        c0, c1 = int(p.shape[0]), int(p.shape[1])
        k_tot = int(p.shape[2]) if p.ndim == 3 else (int(p.shape[2]) * int(p.shape[3]))
        is_trans, groups_c = self._conv_layouts.get(id(p), (False, 1))
        out_ch = c1 * groups_c if is_trans else c0
        in_ch = c0 if is_trans else c1 * groups_c
        m_g = max(1, min(out_ch // max(1, groups_c), in_ch // max(1, groups_c))) if (k_tot > 1) else 1
        m_min = max(1, min(c0, c1 * k_tot))
        return m_g, m_min

    def _conv_metrics(self, p: torch.Tensor) -> Tuple[float, float]:
        """Polar-matched, stride-aware 3D/4D spatial Conv1d/2d Frobenius-MP scale (`0` NS)."""
        c0, c1 = int(p.shape[0]), int(p.shape[1])
        k_tot = int(p.shape[2]) if p.ndim == 3 else (int(p.shape[2]) * int(p.shape[3]))
        is_trans, groups_c = self._conv_layouts.get(id(p), (False, 1))
        out_ch = c1 * groups_c if is_trans else c0
        in_ch = c0 if is_trans else c1 * groups_c
        sv_denom_sqrt = math.sqrt(float(max(1, min(out_ch, in_ch) * k_tot)))
        if k_tot == 1:
            factor = math.sqrt(float(out_ch) / float(max(1, in_ch)))
            return factor, sv_denom_sqrt
        m_g = float(max(1, min(out_ch // max(1, groups_c), in_ch // max(1, groups_c))))
        trans_div = 2 if p.ndim == 3 else 4
        k_eff = float(max(1, k_tot // trans_div)) if is_trans else float(max(1, k_tot))
        ar_eff = max(_CONV_CONTRACT_RATIO_FLOOR, float(out_ch) / float(max(1, in_ch)))
        factor = math.sqrt(ar_eff) * math.sqrt(float(groups_c) / k_eff) * (m_g ** 0.25)
        return factor, sv_denom_sqrt

    def _dense_metrics(self, p: torch.Tensor) -> Tuple[float, float]:
        """RMS-to-RMS aspect factor and singular-value RMS denominator for a matrix (``ndim >= 2``)."""
        r_d, c_d = self._dense_2d_shape(p)
        factor = math.sqrt(max(1.0, float(r_d) / float(max(1, c_d))))
        sv_denom_sqrt = math.sqrt(float(max(1, min(r_d, c_d))))
        return factor, sv_denom_sqrt

    def _cached_conv_metrics(self, p: torch.Tensor) -> Tuple[float, float]:
        layout = self._conv_layouts.get(id(p), (False, 1))
        key = (id(p), layout)
        cached = self._conv_metrics_cache.get(key)
        if cached is None:
            cached = self._conv_metrics(p)
            self._conv_metrics_cache[key] = cached
        return cached

    def _spatial_conv_polar_metrics(
        self, p: torch.Tensor, *, is_critic: bool
    ) -> Optional[Tuple[int, int, int, float, float, int, float]]:
        """2D-reshaped Polar NS geometry for ungrouped spatial Conv1d/2d & ConvTranspose1d/2d (``m_dim >= 2``).

        Uses native contiguous ``(c0, c1 * k_tot)`` layout (zero-copy for both Conv and
        ConvTranspose). Grouped/depthwise convs (``groups > 1``, e.g. ConvNeXt ``7x7`` DW)
        and ``m_dim == 1`` heads (e.g. PatchGAN readouts) return ``None`` and stay on the 0-NS
        Frobenius ``_conv_metrics`` path.
        """
        c0, c1 = int(p.shape[0]), int(p.shape[1])
        k_tot = int(p.shape[2]) if p.ndim == 3 else (int(p.shape[2]) * int(p.shape[3]))
        is_trans, groups_c = self._conv_layouts.get(id(p), (False, 1))
        if groups_c != 1:
            return None
        r_d = c0
        c_d = c1 * k_tot
        m_dim = min(r_d, c_d)
        if m_dim < 2:
            return None
        out_ch = c1 if is_trans else c0
        in_ch = c0 if is_trans else c1
        ar_eff = max(_CONV_CONTRACT_RATIO_FLOOR, float(out_ch) / float(max(1, in_ch)))
        trans_div = 2 if p.ndim == 3 else 4
        k_eff = float(max(1, k_tot // trans_div)) if is_trans else float(max(1, k_tot))
        if is_critic:
            ar_d = min(_CONV_EXPAND_RATIO_CEIL, ar_eff)
            factor = math.sqrt(ar_d / k_eff)
            s6_scale = math.sqrt(max(1.0, ar_d)) * (k_eff ** 0.25)
        elif out_ch < in_ch:
            factor = math.sqrt(ar_eff)
            s6_scale = 1.0
        else:
            factor = math.sqrt(max(1.0, float(out_ch) / (float(max(1, in_ch)) * k_eff)))
            s6_scale = 1.0
        sv_denom_sqrt = math.sqrt(float(m_dim))
        conv_mg = max(1, min(out_ch, in_ch))
        return r_d, c_d, m_dim, factor, sv_denom_sqrt, conv_mg, s6_scale

    def _use_spatial_polar(self, rec: Any = None) -> bool:
        """Law 4.1 Per-Sample-Norm Spatial Parity (3D-M1): disable spatial Conv Polar NS on GN/LN/IN non-BN critics."""
        r = self._active_record() if rec is None else rec
        if r is None:
            return True
        return not (
            bool(getattr(r, "_critic_has_per_sample_norm", False))
            and (not bool(getattr(r, "_critic_has_batchnorm", False)))
        )

    def _cached_spatial_conv_polar_metrics(
        self, p: torch.Tensor, *, is_critic: bool
    ) -> Optional[Tuple[int, int, int, float, float, int, float]]:
        layout = self._conv_layouts.get(id(p), (False, 1))
        key = (id(p), layout, is_critic)
        if key not in self._conv_polar_metrics_cache:
            self._conv_polar_metrics_cache[key] = self._spatial_conv_polar_metrics(p, is_critic=is_critic)
        return self._conv_polar_metrics_cache[key]

    def _cached_dense_metrics(self, p: torch.Tensor) -> Tuple[int, int, int, float, float]:
        key = id(p)
        cached = self._dense_metrics_cache.get(key)
        if cached is None:
            r_d, c_d = self._dense_2d_shape(p)
            m_dim = min(r_d, c_d)
            factor, sv_denom_sqrt = self._dense_metrics(p)
            cached = (r_d, c_d, m_dim, factor, sv_denom_sqrt)
            self._dense_metrics_cache[key] = cached
        return cached

    def _compute_two_obj_pyth_scales(self, *, is_cond_fiber: bool) -> Dict[int, float]:
        """Role-level K=2 Triangle-Inequality ball-radius compensation on cooled conditional-fiber steps."""
        normals = self._protected
        if (not is_cond_fiber) or normals is None or int(normals.shape[0]) != 2:
            return {}

        n0_all = normals[0]
        n1_all = normals[1]
        stat_roles: List[str] = []
        stat_tensors: List[torch.Tensor] = []
        role_pids: Dict[str, List[int]] = {}

        offset = 0
        for grp in self.param_groups:
            role = grp["role"]
            pids_r = role_pids.setdefault(role, [])
            for p in grp["params"]:
                sz = p.numel()
                g0_flat = n0_all[offset : offset + sz]
                g1_flat = n1_all[offset : offset + sz]
                offset += sz
                pids_r.append(id(p))
                if p.grad is not None and sz > 0:
                    g0_d = g0_flat.double()
                    g1_d = g1_flat.double()
                    stat_roles.append(role)
                    stat_tensors.append((g0_d * g0_d).sum())
                    stat_tensors.append((g1_d * g1_d).sum())
                    stat_tensors.append((g0_d * g1_d).sum())

        role_acc: Dict[str, List[float]] = {r: [0.0, 0.0, 0.0] for r in role_pids}
        if stat_tensors:
            vals = torch.stack(stat_tensors).tolist()
            for idx_p, role in enumerate(stat_roles):
                a2 = float(vals[3 * idx_p])
                b2 = float(vals[3 * idx_p + 1])
                dot = float(vals[3 * idx_p + 2])
                if a2 > 1e-24 and b2 > 1e-24 and math.isfinite(a2) and math.isfinite(b2) and math.isfinite(dot):
                    acc = role_acc[role]
                    acc[0] += a2
                    acc[1] += b2
                    acc[2] += dot

        param_mults: Dict[int, float] = {}
        for role, pids_r in role_pids.items():
            a2, b2, dot = role_acc[role]
            if a2 > 1e-24 and b2 > 1e-24:
                a = math.sqrt(a2)
                b = math.sqrt(b2)
                sum_sq = max(a2 + b2 + 2.0 * dot, 1e-36)
                mult = min(2.0, max(1.0, (a + b) / math.sqrt(sum_sq)))
            else:
                mult = 1.0
            for pid in pids_r:
                param_mults[pid] = mult
        return param_mults

    def _apply_prior_param(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        *,
        st: Dict[str, Any],
        base_lr_prior: float,
        b1_eff: float,
        s_base_prior: float,
        g_ref_f: float,
        g_ref_t: Optional[torch.Tensor],
        p_dec: float,
        relax_gate: float = 0.0,
        off_gate: float = 0.0,
        sampled_req: bool,
    ) -> None:
        """Zero-sync scale-homogeneous, spike-immune row-normalized update for particle prior tables."""
        r_scales = self._row_scales.get(p)
        use_zerosync_sort = sampled_req and r_scales is None
        if use_zerosync_sort:
            raw_rows = self._sampled_rows[p]
            if raw_rows.numel() == 0:
                return
            rows_idx, _ = torch.sort(raw_rows)
            n_raw = int(rows_idx.shape[0])
            is_first = torch.ones(n_raw, device=p.device, dtype=torch.bool)
            if n_raw > 1:
                is_first[1:] = rows_idx[1:] != rows_idx[:-1]
            n_unique_t = is_first.sum().clamp_min(1).float()
            w_u_col = is_first.float().unsqueeze(1)
        else:
            rows_opt = (
                self._resolve_unique_sampled_rows(p)
                if sampled_req
                else torch.arange(len(p), device=p.device, dtype=torch.long)
            )
            if rows_opt is None or rows_opt.numel() == 0:
                return
            rows_idx = rows_opt
            is_first = None
            n_unique_t = None
            w_u_col = None

        gr_raw = grad[rows_idx]
        gr = gr_raw if gr_raw.dtype == torch.float32 else gr_raw.float()
        z0 = gr.new_zeros(())
        fin_row = torch.isfinite(gr).all(dim=-1, keepdim=True)
        gr_safe = torch.where(fin_row, gr, z0)
        if b1_eff > 0.0:
            if "m_prior" not in st:
                st["m_prior"] = torch.zeros_like(p, dtype=torch.float32)
            m_prev = st["m_prior"][rows_idx]
            m_new = torch.where(fin_row, m_prev.mul(b1_eff).add(gr_safe, alpha=1.0 - b1_eff), m_prev)
            if use_zerosync_sort and w_u_col is not None:
                st["m_prior"].index_add_(0, rows_idx, (m_new - m_prev) * w_u_col)
            else:
                st["m_prior"][rows_idx] = m_new
            dir_r = m_new
        else:
            dir_r = gr_safe

        # P3F-6 + P3G-5: Single scale-normalized norm per row & RMS reusing z0 (50-decade safe, -15 ops!).
        g_max_r = gr_safe.abs().amax(dim=-1, keepdim=True)
        g_sc_r = g_max_r.clamp_min(1e-38)
        g_norm = torch.where(
            g_max_r > 1e-38,
            (gr_safe / g_sc_r).norm(dim=-1, keepdim=True) * g_sc_r,
            z0,
        )
        if b1_eff > 0.0:
            d_max_r = dir_r.abs().amax(dim=-1, keepdim=True)
            d_sc_r = d_max_r.clamp_min(1e-38)
            d_norm = torch.where(
                d_max_r > 1e-38,
                (dir_r / d_sc_r).norm(dim=-1, keepdim=True) * d_sc_r,
                z0,
            )
        else:
            d_norm = g_norm

        if use_zerosync_sort and is_first is not None and w_u_col is not None and n_unique_t is not None:
            is_first_col = is_first.unsqueeze(1)
            active_r = is_first_col & fin_row & (g_norm > 1e-36) & (d_norm > 1e-36)
            d_u = torch.where(is_first_col, d_norm, z0)
            d_u_max = d_u.amax()
            d_u_ok = torch.isfinite(d_u_max) & (d_u_max > 1e-38)
            safe_d_u = d_u_max.clamp_min(1e-38)
            cur_row_rms = torch.where(
                d_u_ok,
                ((d_u / safe_d_u).square().sum() / n_unique_t).sqrt() * safe_d_u,
                z0,
            )
        else:
            active_r = fin_row & (g_norm > 1e-36) & (d_norm > 1e-36)
            d_u_max = d_norm.amax()
            d_u_ok = torch.isfinite(d_u_max) & (d_u_max > 1e-38)
            safe_d_u = d_u_max.clamp_min(1e-38)
            cur_row_rms = torch.where(
                d_u_ok,
                (d_norm / safe_d_u).square().mean().sqrt() * safe_d_u,
                z0,
            )

        if "peak_rms" not in st:
            st["peak_rms"] = torch.zeros((), device=p.device, dtype=torch.float32)
        if "fast_rms" not in st:
            st["fast_rms"] = st["peak_rms"].clone()
        peak_r, fast_r = _update_scale_envelope_t(
            st["peak_rms"], st["fast_rms"], cur_row_rms, torch.isfinite(cur_row_rms), p_dec, relax_gate, off_gate
        )
        st["peak_rms"].copy_(peak_r)
        st["fast_rms"].copy_(fast_r)

        if s_base_prior > 0.0:
            if g_ref_f > 0.0 or g_ref_t is not None:
                if use_zerosync_sort and n_unique_t is not None:
                    s_prior_eff = torch.where(
                        n_unique_t > 128.0,
                        (s_base_prior * 128.0) / n_unique_t.clamp_min(1.0),
                        peak_r.new_full((), s_base_prior),
                    )
                else:
                    n_u_f = float(len(rows_idx))
                    s_prior_eff = peak_r.new_full((), s_base_prior * (128.0 / n_u_f) if n_u_f > 128.0 else s_base_prior)
                if g_ref_f > 0.0:
                    s_abs_p = s_prior_eff * g_ref_f
                else:
                    assert g_ref_t is not None
                    s_abs_p = s_prior_eff * g_ref_t.to(device=peak_r.device, dtype=peak_r.dtype)
            else:
                # Generator-free prior-only optimizer: peak_r already scales as 1/n_unique -> no double 128/n_unique!
                s_abs_p = peak_r * (s_base_prior * math.sqrt(float(max(1, int(p.shape[0])))))
            s_p_row = torch.minimum(s_abs_p, 2.0 * peak_r)
            denom_r = torch.hypot(d_norm, s_p_row).clamp_min(1e-36)
        else:
            denom_r = d_norm.clamp_min(1e-36)
        unit_r = torch.where(active_r, dir_r / denom_r, torch.zeros_like(dir_r))
        if (not use_zerosync_sort) and r_scales is not None and len(r_scales) == len(rows_idx):
            unit_r = unit_r * r_scales.unsqueeze(1)
        p.index_add_(0, rows_idx, unit_r.to(p.dtype), alpha=-base_lr_prior)

    def _apply_batched_matrix_3d_param(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        *,
        step_t: int,
        rate_p: float | torch.Tensor,
        rate_positive: bool,
        b1_eff: float,
        b2_eff: float,
        s_base: float,
        s_therm: float,
        p_dec: float,
        relax_gate: float,
        off_gate: float,
        stiff_gate: float,
        is_critic_role: bool,
        deep_critic_polar: bool,
        deep_gen_polar: bool,
        critic_rel_mult: float,
        critic_sv_floor: float,
        critic_dom_head_mult: float,
        track_secant: bool,
        coh_vals: List[torch.Tensor],
        applied_deltas: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Strictly slice-independent per-expert Polar NS / Frobenius-MP update for 3D ``[E, R, C]`` matrices (e.g. MoE).

        Every normalization, scale envelope, moment, Polar NS orthogonalization, and Schatten-6 spectral
        ceiling operates strictly along ``dim=(1, 2)`` per slice ``e in 0..E-1``, guaranteeing exact
        ``0.00e+00`` cross-expert coupling even under sparse routing or heterogeneous expert gradients.
        """
        st = self.state[p]
        e_cnt, r_d, c_d = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
        _, _, m_dim, aspect_factor, sv_denom_sqrt = self._batched_matrix_3d_metrics(p)
        factor = aspect_factor
        if is_critic_role and critic_dom_head_mult < 1.0:
            factor = factor * critic_dom_head_mult

        gf = grad.float()
        fin_e = torch.isfinite(gf).all(dim=(1, 2), keepdim=True)
        gf_safe = torch.where(fin_e, gf, torch.zeros_like(gf))
        g_max_e = gf_safe.abs().amax(dim=(1, 2), keepdim=True)
        g_active_e = fin_e & (g_max_e > 1e-38)
        safe_sc_e = torch.where(g_active_e, g_max_e, torch.ones_like(g_max_e))
        g_unit_e = torch.where(g_active_e, gf_safe / safe_sc_e, torch.zeros_like(gf_safe))
        gn_unit_e = g_unit_e.flatten(1).norm(dim=1).view(e_cnt, 1, 1)
        cur_sv_e = (gn_unit_e * safe_sc_e) / sv_denom_sqrt

        if "peak_rms_e" not in st or st["peak_rms_e"].shape != (e_cnt, 1, 1):
            st["peak_rms_e"] = torch.zeros((e_cnt, 1, 1), device=p.device, dtype=torch.float32)
        if "fast_rms_e" not in st or st["fast_rms_e"].shape != (e_cnt, 1, 1):
            st["fast_rms_e"] = st["peak_rms_e"].clone()
        peak_new_e, fast_new_e = _update_scale_envelope_t(
            st["peak_rms_e"],
            st["fast_rms_e"],
            cur_sv_e,
            fin_e & torch.isfinite(cur_sv_e),
            p_dec,
            relax_gate,
            off_gate,
        )
        st["peak_rms_e"].copy_(peak_new_e)
        st["fast_rms_e"].copy_(fast_new_e)

        has_smooth = s_base > 0.0
        if has_smooth:
            rel_mult = critic_rel_mult if is_critic_role else _REL_SMOOTH_GEN
            s_eff_e = torch.minimum((rel_mult * s_base) * peak_new_e, _REL_SMOOTH_MAX * peak_new_e)
        else:
            s_eff_e = gf_safe.new_zeros((e_cnt, 1, 1))
        sv_smooth = max(sv_denom_sqrt, critic_sv_floor) if is_critic_role else sv_denom_sqrt

        use_moments = (b1_eff > 0.0) or (stiff_gate > 0.0)
        use_polar_2d = (m_dim >= 2) and ((not is_critic_role) or deep_critic_polar)

        if use_moments:
            if "m_unit" not in st or st["m_unit"].shape != p.shape:
                st["m_unit"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                st["m_scale"] = torch.zeros((e_cnt, 1, 1), device=p.device, dtype=torch.float32)
                st["v_rms"] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                st["v_scale"] = torch.zeros((e_cnt, 1, 1), device=p.device, dtype=torch.float32)
            m_u_prev = st["m_unit"]
            m_s_prev = st["m_scale"]
            v_r_prev = st["v_rms"]
            v_s_prev = st["v_scale"]
            m_scale_new = torch.maximum(m_s_prev, g_max_e)
            safe_ms = torch.where(m_scale_new > 1e-38, m_scale_new, torch.ones_like(m_scale_new))
            m_prev_rescaled = m_u_prev * (m_s_prev / safe_ms)
            g_rescaled = gf_safe / safe_ms
            m_u_cand = b1_eff * m_prev_rescaled + (1.0 - b1_eff) * g_rescaled
            m_u_new = torch.where(fin_e, m_u_cand, m_u_prev)
            m_s_new = torch.where(fin_e, m_scale_new, m_s_prev)
            st["m_unit"].copy_(m_u_new)
            st["m_scale"].copy_(m_s_new)

            v_scale_new = torch.maximum(v_s_prev, g_max_e)
            safe_vs = torch.where(v_scale_new > 1e-38, v_scale_new, torch.ones_like(v_scale_new))
            v_prev_sq = (v_r_prev * (v_s_prev / safe_vs)).square()
            g_v_sq = (gf_safe / safe_vs).square()
            v_r_cand = (b2_eff * v_prev_sq + (1.0 - b2_eff) * g_v_sq).clamp_min(0.0).sqrt()
            v_r_new = torch.where(fin_e, v_r_cand, v_r_prev)
            v_s_new = torch.where(fin_e, v_scale_new, v_s_prev)
            st["v_rms"].copy_(v_r_new)
            st["v_scale"].copy_(v_s_new)

            bc1 = 1.0 - (b1_eff ** step_t)
            bc2 = math.sqrt(max(1e-30, 1.0 - (b2_eff ** step_t)))
            m_hat_e = m_u_new / max(bc1, 1e-12)
            v_hat_e = (v_r_new / bc2) * (v_s_new / safe_ms)
            m_norm_e = m_hat_e.flatten(1).norm(dim=1).view(e_cnt, 1, 1)
            v_norm_e = v_hat_e.flatten(1).norm(dim=1).view(e_cnt, 1, 1)
            raw_coh_e = (m_norm_e / v_norm_e.clamp_min(1e-30)).clamp(0.0, 1.0)
            coh_e = ((1.0 - stiff_gate) + stiff_gate * raw_coh_e) if stiff_gate > 0.0 else torch.ones_like(m_norm_e)
            sc_e = safe_ms
            direc_e = torch.where(g_active_e, (m_hat_e * sc_e) if has_smooth else m_hat_e, torch.zeros_like(m_hat_e))
        else:
            m_hat_e = g_unit_e
            m_norm_e = gn_unit_e
            sc_e = safe_sc_e
            coh_e = torch.ones_like(gn_unit_e)
            direc_e = torch.where(g_active_e, gf_safe if has_smooth else g_unit_e, torch.zeros_like(gf_safe))

        if not rate_positive:
            return
        if track_secant:
            coh_vals.append(coh_e.mean())

        if use_polar_2d:
            post_settle_e = bool(
                (is_critic_role and deep_critic_polar) or ((not is_critic_role) and deep_gen_polar)
            )
            mult_e = (-rate_p * factor) * coh_e
            ortho_e = _quintic_ns5_fused(
                direc_e,
                smoothing=(s_eff_e.view(e_cnt) if has_smooth else 0.0),
                post_settle=post_settle_e,
                s_nonneg=True,
                mult_batch=mult_e,
            )
            delta_e = torch.where(g_active_e, ortho_e, torch.zeros_like(ortho_e)).to(p.dtype)
            if is_critic_role:
                self.critic_ns_calls += e_cnt
            self.fast_path_updates += e_cnt
        else:
            s_scaled_e = (s_eff_e * sv_smooth) / sc_e.clamp_min(1e-38)
            denom_e = torch.hypot(m_norm_e, s_scaled_e).clamp_min(1e-30) if has_smooth else m_norm_e.clamp_min(1e-30)
            unit_e = torch.where(g_active_e & (m_norm_e > 1e-30), m_hat_e / denom_e, torch.zeros_like(m_hat_e))
            delta_e = (unit_e * ((-rate_p * factor) * coh_e)).to(p.dtype)
            self.fast_path_updates += e_cnt
        p.add_(delta_e)
        if track_secant:
            applied_deltas.append((p, delta_e))

        if is_critic_role and s_therm > 0.0:
            s6_rate_val = rate_p * s_therm
            s6_rate_base = (
                s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype).reshape(())
                if isinstance(s6_rate_val, torch.Tensor)
                else gf_safe.new_full((), float(s6_rate_val))
            )
            s6_rates_e = torch.where(
                g_active_e.view(e_cnt), s6_rate_base.expand(e_cnt), gf_safe.new_zeros((e_cnt,))
            )
            w_norm_e = p.float() / aspect_factor
            needs_t_e = r_d > c_d
            w_canon_e = w_norm_e.transpose(1, 2) if needs_t_e else w_norm_e
            disp_s6_e = _schatten6_spectral_decay_batched(w_canon_e, s6_rates_e) * aspect_factor
            if needs_t_e:
                disp_s6_e = disp_s6_e.transpose(1, 2)
            p.add_(disp_s6_e.to(p.dtype))

    def _apply_slow_param_zerosync(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        *,
        step_t: int,
        rate_p: float | torch.Tensor,
        rate_positive: bool,
        b1_eff: float,
        b2_eff: float,
        s_base: float,
        peak_precomputed: Optional[torch.Tensor],
        fast_precomputed: Optional[torch.Tensor] = None,
        scale_ref_f: float = 0.0,
        scale_ref_t: Optional[torch.Tensor] = None,
        s_therm: float,
        p_dec: float,
        relax_gate: float = 0.0,
        off_gate: float = 0.0,
        stiff_gate: float,
        is_critic_role: bool,
        deep_critic_polar: bool = False,
        deep_gen_polar: bool = False,
        has_spatial_critic_conv: bool = False,
        critic_rel_mult: float = _REL_SMOOTH_CRITIC,
        critic_sv_floor: float = 1.0,
        critic_dom_gate: float = 0.0,
        critic_dom_head_mult: float = 1.0,
        is_critic_bn_weight: bool = False,
        critic_ro_flip_gain: float = 1.0,
        lr_base_p: float = 0.0,
        track_secant: bool,
        coh_vals: List[torch.Tensor],
        applied_deltas: List[Tuple[torch.Tensor, torch.Tensor]],
        pending_dense: Dict[
            Tuple[int, int, bool, bool, str],
            List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, bool, bool, Optional[torch.Tensor]]],
        ],
        pending_s6: Optional[
            Dict[Tuple[int, int], List[Tuple[torch.Tensor, int, int, float, bool, torch.Tensor]]]
        ] = None,
        h1_eligible: bool = False,
        h1_shock_reset: bool = False,
        h1_alpha_t: float = 0.0,
        h4_wiener_scale: float = 0.0,
        h1_nonascent_guard: bool = False,
        use_spatial_polar: bool = True,
        sb_b1: float = 0.0,
    ) -> None:
        """Zero-sync device-tensor 1e-37-safe / stiff / spatial-conv & deep-critic 2D NS path."""
        if self._is_batched_matrix_3d(p):
            self._apply_batched_matrix_3d_param(
                p,
                grad,
                step_t=step_t,
                rate_p=rate_p,
                rate_positive=rate_positive,
                b1_eff=b1_eff,
                b2_eff=b2_eff,
                s_base=s_base,
                s_therm=s_therm,
                p_dec=p_dec,
                relax_gate=relax_gate,
                off_gate=off_gate,
                stiff_gate=stiff_gate,
                is_critic_role=is_critic_role,
                deep_critic_polar=deep_critic_polar,
                deep_gen_polar=deep_gen_polar,
                critic_rel_mult=critic_rel_mult,
                critic_sv_floor=critic_sv_floor,
                critic_dom_head_mult=critic_dom_head_mult,
                track_secant=track_secant,
                coh_vals=coh_vals,
                applied_deltas=applied_deltas,
            )
            return
        st = self.state[p]
        if is_critic_role and st.get("s6_sig_ub", 0.0) > 0.0:
            st["s6_sig_ub"] = 0.0
        gf = grad.float()
        finite = torch.isfinite(gf).all()
        gf_safe = torch.where(finite, gf, torch.zeros_like(gf))
        g_max = gf_safe.abs().amax()
        g_active = finite & (g_max > 1e-38)

        is_scalar = p.numel() == 1
        is_scalar_bias = False
        scalar_width = 1
        is_conv = self._is_spatial_conv(p)
        is_bcast_vec = (not is_conv) and self._is_broadcast_vector(p)
        aspect_factor = 1.0
        r_d = c_d = m_dim = 1
        conv_m_min = 0
        use_polar_2d = False
        if is_scalar:
            is_scalar_bias, scalar_width = self._resolve_scalar_geometry(p)
            factor = 1.0 / math.sqrt(float(scalar_width))
            if is_critic_role and is_scalar_bias and critic_ro_flip_gain < 1.0:
                factor = factor * max(_CRITIC_RO_BIAS_GAIN_FLOOR, critic_ro_flip_gain)
            sv_denom_sqrt = 1.0
        elif is_conv:
            polar_meta = self._cached_spatial_conv_polar_metrics(p, is_critic=is_critic_role) if use_spatial_polar else None
            if polar_meta is not None:
                r_d, c_d, m_dim, factor, sv_denom_sqrt, conv_mg_s, aspect_factor = polar_meta
                use_polar_2d = True
                if is_critic_role and critic_dom_gate > 0.0 and conv_mg_s > 1:
                    factor = factor * (float(conv_mg_s) ** (-_CRITIC_DOM_MG_POW_DELTA * critic_dom_gate))
            else:
                factor, sv_denom_sqrt = self._cached_conv_metrics(p)
                conv_mg_s, conv_m_min = self._spatial_conv_capacity_ranks(p)
                if is_critic_role and critic_dom_gate > 0.0 and conv_mg_s > 1:
                    factor = factor * (float(conv_mg_s) ** (-_CRITIC_DOM_MG_POW_DELTA * critic_dom_gate))
                if is_critic_role and critic_ro_flip_gain < 1.0 and self._is_contracting_critic_readout(p):
                    factor = factor * critic_ro_flip_gain
        elif is_bcast_vec:
            factor, sv_denom_sqrt = 1.0, 1.0
        elif p.ndim >= 2:
            r_d, c_d, m_dim, aspect_factor, sv_denom_sqrt = self._cached_dense_metrics(p)
            use_polar_2d = (m_dim >= 2) and ((not is_critic_role) or deep_critic_polar)
            factor = aspect_factor
            if is_critic_role and critic_dom_head_mult < 1.0:
                factor = factor * critic_dom_head_mult
            if is_critic_role and critic_ro_flip_gain < 1.0 and m_dim == 1 and r_d == 1 and c_d >= 2:
                factor = factor * critic_ro_flip_gain
        else:
            factor, sv_denom_sqrt = 1.0, 1.0

        safe_scale = torch.where(g_active, g_max, torch.ones_like(g_max))
        g_unit_scaled = torch.where(g_active, gf_safe / safe_scale, torch.zeros_like(gf_safe))
        scaled_norm = g_unit_scaled.norm()
        g_norm_abs_t = scaled_norm * safe_scale
        if peak_precomputed is not None:
            peak_new_t = peak_precomputed
            fast_new_t = fast_precomputed if fast_precomputed is not None else peak_new_t
        else:
            cur_sv_rms_t = g_norm_abs_t / sv_denom_sqrt
            if "peak_rms" not in st:
                init_peak = float(st.pop("peak_rms_val", 0.0))
                st["peak_rms"] = gf_safe.new_full((), init_peak)
                if "fast_rms" not in st:
                    init_fast = float(st.pop("fast_rms_val", init_peak))
                    st["fast_rms"] = gf_safe.new_full((), init_fast)
            else:
                st.pop("peak_rms_val", None)
                if "fast_rms" not in st:
                    if "fast_rms_val" in st:
                        st["fast_rms"] = gf_safe.new_full((), float(st.pop("fast_rms_val")))
                    else:
                        st["fast_rms"] = st["peak_rms"].clone()
                else:
                    st.pop("fast_rms_val", None)
            peak_new_t, fast_new_t = _update_scale_envelope_t(
                st["peak_rms"],
                st["fast_rms"],
                cur_sv_rms_t,
                finite & torch.isfinite(cur_sv_rms_t),
                p_dec,
                relax_gate,
                off_gate,
            )
            st["peak_rms"].copy_(peak_new_t)
            st["fast_rms"].copy_(fast_new_t)

        has_smooth = s_base > 0.0
        if has_smooth:
            rel_mult = critic_rel_mult if is_critic_role else _REL_SMOOTH_GEN
            if is_critic_role and (use_polar_2d or (is_scalar_bias and has_spatial_critic_conv)):
                s_eff_t = torch.minimum((rel_mult * s_base) * peak_new_t, _REL_SMOOTH_MAX * peak_new_t)
            else:
                if scale_ref_f > 0.0:
                    ref_t = peak_new_t.new_full((), scale_ref_f)
                elif scale_ref_t is not None:
                    ref_t = scale_ref_t.to(device=peak_new_t.device, dtype=peak_new_t.dtype)
                else:
                    ref_t = peak_new_t * sv_denom_sqrt
                s_eff_t = torch.minimum((rel_mult * s_base) * ref_t, _REL_SMOOTH_MAX * peak_new_t)
        else:
            s_eff_t = gf_safe.new_zeros(())
        sv_smooth = max(sv_denom_sqrt, critic_sv_floor) if is_critic_role else sv_denom_sqrt

        use_moments = (b1_eff > 0.0) or (stiff_gate > 0.0) or is_scalar

        use_critic_spec32 = (
            is_critic_role
            and (not is_conv)
            and (not is_bcast_vec)
            and (not is_scalar)
            and p.ndim >= 2
            and m_dim >= 2
            and (not use_polar_2d)
            and (not (has_spatial_critic_conv and (id(p) in self._conv_layouts)))
        )
        use_spec4_fast = (
            self._h3_pe
            and m_dim <= _DEEP_CRITIC_POLAR_MAX_M
            and float(self._ema_flip_cos) >= -0.50
            and float(self._critic_flip_gain) >= _CRITIC_WHOLE_FLIP_FLOOR
        )

        def _pe_mode_and_ps() -> Tuple[bool, str]:
            # 3H-1 (H3CLEAN): Restrict Polar Express strictly to spatial convs (PE_2step/GramPE3);
            # route all non-spatial 2D & 1x1-Conv layers to exact fused 5-step Quintic NS ("legacy").
            if self._h3_pe and is_conv:
                return True, "spatial"
            ps = bool(
                (is_critic_role and deep_critic_polar and (not is_conv))
                or ((not is_critic_role) and deep_gen_polar)
            )
            return ps, "legacy"

        if use_moments:
            b1_use = max(b1_eff, 0.80) if is_scalar else b1_eff
            m_hat, m_norm, raw_coh, sc = _update_scale_safe_moments(
                st, p, gf_safe, g_max, finite, g_active, step_t, b1_use, b2_eff
            )
            if is_scalar:
                coh = (
                    raw_coh.clamp(_SCALAR_BIAS_COH_FLOOR, 1.0)
                    if (is_scalar_bias and not (is_critic_role and has_spatial_critic_conv))
                    else raw_coh
                )
            elif stiff_gate > 0.0:
                coh = (1.0 - stiff_gate) + stiff_gate * raw_coh
            else:
                coh = torch.ones_like(m_norm)

            if not rate_positive:
                return
            if track_secant:
                coh_vals.append(coh)

            # 2D dense, ungrouped 1x1 & spatial Conv2d/ConvTranspose2d matrices (Generator, Spatial Critic, Deep Critic):
            if use_polar_2d:
                raw_dir = (m_hat * sc) if has_smooth else m_hat
                direc = torch.where(g_active, raw_dir, torch.zeros_like(m_hat))
                mat = direc.reshape(r_d, c_d)
                step_mult = (-rate_p * factor) * coh
                needs_t = r_d > c_d
                mat_canon = mat.T if needs_t else mat
                post_settle_b, pe_mode_b = _pe_mode_and_ps()
                m_key = (int(mat_canon.shape[0]), int(mat_canon.shape[1]), has_smooth, post_settle_b, pe_mode_b)
                pending_dense.setdefault(m_key, []).append(
                    (p, mat_canon, step_mult, s_eff_t, track_secant, needs_t, False, None)
                )
                if pending_s6 is not None and is_critic_role and s_therm > 0.0:
                    s6_rate_val = rate_p * s_therm
                    s6_rate_t = (
                        s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype)
                        if isinstance(s6_rate_val, torch.Tensor)
                        else gf_safe.new_full((), float(s6_rate_val))
                    )
                    _enqueue_s6(pending_s6, p, r_d, c_d, aspect_factor, torch.where(g_active, s6_rate_t, gf_safe.new_zeros(())))
                return

            s_scaled = (s_eff_t * sv_smooth) / sc.clamp_min(1e-38)
            denom_m = torch.hypot(m_norm, s_scaled).clamp_min(1e-30) if has_smooth else m_norm.clamp_min(1e-30)
            unit_m = torch.where(g_active & (m_norm > 1e-30), m_hat / denom_m, torch.zeros_like(m_hat))
            factor_m: float | torch.Tensor = factor
            if use_critic_spec32:
                mat_u_m = torch.where(
                    g_active & (m_norm > 1e-30),
                    m_hat / m_norm.clamp_min(1e-30),
                    torch.zeros_like(m_hat),
                ).reshape(r_d, c_d)
                r_inv_m = _schatten4_inv_ratio_t(mat_u_m) if use_spec4_fast else _schatten32_inv_ratio_t(mat_u_m)
                factor_m = factor * _critic_frob_equil_mult_t(
                    r_inv_m, m_dim, float(self._critic_flip_gain), float(self._ema_flip_cos)
                )
            delta_m = (unit_m * ((-rate_p * factor_m) * coh)).to(p.dtype)
            p.add_(delta_m)
            if is_critic_bn_weight:
                _retract_bn_weight_unit_rms(p)
            if track_secant:
                applied_deltas.append((p, delta_m))
            if is_critic_role and is_scalar and (not is_scalar_bias) and s_therm > 0.0:
                s6_rate_val = rate_p * s_therm
                s6_rate_t = (
                    s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype)
                    if isinstance(s6_rate_val, torch.Tensor)
                    else gf_safe.new_full((), float(s6_rate_val))
                )
                disp_s6_sc = _schatten6_spectral_decay_scalar(
                    p, torch.where(g_active, s6_rate_t, gf_safe.new_zeros(()))
                )
                p.add_(disp_s6_sc.to(p.dtype))
            elif (
                pending_s6 is not None
                and is_critic_role
                and (not is_conv)
                and (not is_bcast_vec)
                and (not is_scalar)
                and p.ndim >= 2
                and (m_dim >= 2 or (m_dim == 1 and r_d == 1 and c_d >= 2))
                and s_therm > 0.0
            ):
                s6_rate_val = rate_p * s_therm
                s6_rate_t = (
                    s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype)
                    if isinstance(s6_rate_val, torch.Tensor)
                    else gf_safe.new_full((), float(s6_rate_val))
                )
                _enqueue_s6(pending_s6, p, r_d, c_d, aspect_factor, torch.where(g_active, s6_rate_t, gf_safe.new_zeros(())))
            return

        # Extreme-scale / non-FP32 slow path (1e-37..1e+37 exact parity with fast path, incl. H1+H4 on G!):
        u_dir_s = gf_safe
        u_mod_s = False
        has_smooth_s = has_smooth
        if h1_eligible:
            u_dir_s, chi_s_t, u_mod_s = _h1_step_update(
                st,
                p,
                gf_safe,
                g_max,
                g_norm_abs_t,
                finite,
                g_active,
                shock_reset=h1_shock_reset,
                alpha_t=h1_alpha_t,
            )
            if h4_wiener_scale > 0.0:
                s_eff_t = torch.minimum(
                    s_eff_t + (h4_wiener_scale * (1.0 - chi_s_t)) * fast_new_t,
                    _REL_SMOOTH_MAX * peak_new_t,
                )
                has_smooth_s = True
        elif sb_b1 > 0.0 and (not is_critic_role) and (not is_scalar):
            sb_ok = g_active & (scaled_norm > 1e-38)
            u_cur_s = torch.where(sb_ok, g_unit_scaled / scaled_norm.clamp_min(1e-38), torch.zeros_like(g_unit_scaled))
            sb_buf = st.get("sb_m")
            if not isinstance(sb_buf, torch.Tensor) or sb_buf.shape != p.shape or sb_buf.dtype != torch.float32:
                sb_buf = u_cur_s.detach().to(dtype=torch.float32).clone()
                st["sb_m"] = sb_buf
            else:
                if sb_buf.device != gf_safe.device:
                    sb_buf = sb_buf.to(device=gf_safe.device, dtype=torch.float32)
                    st["sb_m"] = sb_buf
                sb_next = sb_buf * sb_b1 + u_cur_s * (1.0 - sb_b1)
                sb_buf.copy_(torch.where(sb_ok, sb_next, sb_buf))
            sb_nrm = sb_buf.norm().clamp_min(1e-12)
            u_dir_s = torch.where(sb_ok, sb_buf * (g_norm_abs_t / sb_nrm), gf_safe)
            u_mod_s = True
        if not rate_positive:
            return
        if track_secant:
            coh_vals.append(gf_safe.new_ones(()))
        if use_polar_2d:
            if u_mod_s:
                u_max_s = u_dir_s.abs().amax()
                u_sc_s = torch.where(g_active & (u_max_s > 1e-38), u_max_s, u_max_s.new_ones(()))
                raw_dir = u_dir_s if has_smooth_s else (u_dir_s / u_sc_s)
            else:
                raw_dir = gf_safe if has_smooth_s else g_unit_scaled
            direc = torch.where(g_active, raw_dir, torch.zeros_like(gf_safe))
            mat = direc.reshape(r_d, c_d)
            step_mult = (
                (-rate_p * factor).to(device=gf_safe.device, dtype=gf_safe.dtype)
                if isinstance(rate_p, torch.Tensor)
                else gf_safe.new_full((), -float(rate_p) * factor)
            )
            needs_t = r_d > c_d
            mat_canon = mat.T if needs_t else mat
            post_settle_b, pe_mode_b = _pe_mode_and_ps()
            m_key = (int(mat_canon.shape[0]), int(mat_canon.shape[1]), has_smooth_s, post_settle_b, pe_mode_b)
            pending_dense.setdefault(m_key, []).append(
                (p, mat_canon, step_mult, s_eff_t, track_secant, needs_t, bool(h1_nonascent_guard and u_mod_s), None)
            )
            if pending_s6 is not None and is_critic_role and s_therm > 0.0:
                s6_rate_val = rate_p * s_therm
                s6_rate_t = (
                    s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype)
                    if isinstance(s6_rate_val, torch.Tensor)
                    else gf_safe.new_full((), float(s6_rate_val))
                )
                _enqueue_s6(pending_s6, p, r_d, c_d, aspect_factor, torch.where(g_active, s6_rate_t, gf_safe.new_zeros(())))
            return
        if u_mod_s:
            if h1_nonascent_guard:
                dot_gu_s = (gf_safe * u_dir_s).sum()
                u_dir_s = torch.where(dot_gu_s > 0.0, u_dir_s, gf_safe)
            u_max_s = u_dir_s.abs().amax()
            u_act_s = g_active & torch.isfinite(u_max_s) & (u_max_s > 1e-38)
            safe_u_sc = torch.where(u_act_s, u_max_s, torch.ones_like(u_max_s))
            u_unit_s = torch.where(u_act_s, u_dir_s / safe_u_sc, torch.zeros_like(u_dir_s))
            u_scaled_norm = u_unit_s.norm()
            if has_smooth_s:
                s_scaled = (s_eff_t * sv_smooth) / safe_u_sc.clamp_min(1e-38)
                denom = torch.hypot(u_scaled_norm, s_scaled).clamp_min(1e-30)
            else:
                denom = u_scaled_norm.clamp_min(1e-30)
            unit_g = torch.where(u_act_s & (u_scaled_norm > 1e-30), u_unit_s / denom, torch.zeros_like(u_unit_s))
        else:
            if has_smooth_s:
                s_scaled = (s_eff_t * sv_smooth) / safe_scale.clamp_min(1e-38)
                denom = torch.hypot(scaled_norm, s_scaled).clamp_min(1e-30)
            else:
                denom = scaled_norm.clamp_min(1e-30)
            unit_g = torch.where(g_active & (scaled_norm > 1e-30), g_unit_scaled / denom, torch.zeros_like(g_unit_scaled))
        factor_g: float | torch.Tensor = factor
        if use_critic_spec32:
            mat_u_g = torch.where(
                g_active & (scaled_norm > 1e-30),
                g_unit_scaled / scaled_norm.clamp_min(1e-30),
                torch.zeros_like(g_unit_scaled),
            ).reshape(r_d, c_d)
            r_inv_g = _schatten4_inv_ratio_t(mat_u_g) if use_spec4_fast else _schatten32_inv_ratio_t(mat_u_g)
            factor_g = factor * _critic_frob_equil_mult_t(
                r_inv_g, m_dim, float(self._critic_flip_gain), float(self._ema_flip_cos)
            )
        delta_g = (unit_g * (-rate_p * factor_g)).to(p.dtype)
        p.add_(delta_g)
        if is_critic_bn_weight:
            _retract_bn_weight_unit_rms(p)
        if track_secant:
            applied_deltas.append((p, delta_g))
        if (
            pending_s6 is not None
            and is_critic_role
            and (not is_conv)
            and (not is_bcast_vec)
            and (not is_scalar)
            and p.ndim >= 2
            and (m_dim >= 2 or (m_dim == 1 and r_d == 1 and c_d >= 2))
            and s_therm > 0.0
        ):
            s6_rate_val = rate_p * s_therm
            s6_rate_t = (
                s6_rate_val.to(device=gf_safe.device, dtype=gf_safe.dtype)
                if isinstance(s6_rate_val, torch.Tensor)
                else gf_safe.new_full((), float(s6_rate_val))
            )
            _enqueue_s6(pending_s6, p, r_d, c_d, aspect_factor, torch.where(g_active, s6_rate_t, gf_safe.new_zeros(())))

    def _flush_pending_dense(
        self,
        pending_dense: Dict[
            Tuple[int, int, bool, bool, str],
            List[
                Tuple[
                    torch.Tensor,
                    torch.Tensor,
                    float | torch.Tensor,
                    float | torch.Tensor,
                    bool,
                    bool,
                    bool,
                    Optional[torch.Tensor],
                ]
            ],
        ],
        applied_deltas: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        *,
        count_critic_ns: bool = False,
        preserve_norm_ids: FrozenSet[int] = frozenset(),
        preserve_norm_map: Optional[Dict[int, torch.Tensor]] = None,
        gpu_norm_map: Optional[Dict[int, torch.Tensor]] = None,
        det_frob_blend: float = 0.0,
    ) -> None:
        """Apply batched Polar Express (2026) + S8 / GramPE3 with 0 syncs on spatial, deep, & m<=128 buckets."""
        if not pending_dense:
            return
        pe_prepared: Dict[
            Tuple[int, int, bool, bool, str],
            Tuple[Optional[torch.Tensor], Optional[Dict[str, Any]]],
        ] = {}
        pr_keys: List[Tuple[int, int, bool, bool, str]] = []
        pr_tensors: List[torch.Tensor] = []
        pr_vals: Dict[Tuple[int, int, bool, bool, str], float] = {}

        # Pass 1: prepare Polar Express buckets; ONLY wide "adaptive" (m_r > 128) packs PR/m!
        for key_b, bucket in pending_dense.items():
            m_r, _, has_s_b, post_settle_b, pe_mode_b = key_b
            if pe_mode_b == "legacy":
                continue
            b_len = len(bucket)
            mats = bucket[0][1].unsqueeze(0) if b_len == 1 else torch.stack([b_item[1] for b_item in bucket], dim=0)
            s_batch: float | torch.Tensor
            if not has_s_b:
                s_batch = 0.0
            elif b_len == 1:
                s_batch = bucket[0][3]
            elif all(isinstance(b_item[3], float) for b_item in bucket):
                s_batch = _pack_scalar_vec([float(b_item[3]) for b_item in bucket], mats)
            else:
                s_batch = torch.stack(
                    [
                        mats.new_full((), float(b_item[3])) if isinstance(b_item[3], float) else b_item[3]
                        for b_item in bucket
                    ],
                    dim=0,
                )
            pre_frob_b: Optional[torch.Tensor] = None
            if all(b_item[7] is not None for b_item in bucket):
                pre_frob_b = (
                    bucket[0][7]
                    if b_len == 1
                    else torch.stack([b_item[7] for b_item in bucket], dim=0)  # type: ignore[misc]
                )
            need_pr_b = (pe_mode_b == "adaptive") and (m_r > 128)
            direct_out, prep = _polar_express_prepare(
                mats,
                smoothing=s_batch,
                post_settle=post_settle_b,
                need_pr=need_pr_b,
                precomputed_frob=pre_frob_b,
                frob_verified=(pre_frob_b is not None),
                s_nonneg=True,
            )
            pe_prepared[key_b] = (direct_out, prep)
            if direct_out is None and prep is not None and need_pr_b and prep["pr_min_t"] is not None:
                pr_keys.append(key_b)
                pr_tensors.append(prep["pr_min_t"])

        if pr_tensors:
            ref_d = pr_tensors[0].device
            if all(t.device == ref_d for t in pr_tensors):
                synced_pr = torch.stack([t.to(dtype=torch.float32) for t in pr_tensors]).tolist()
                for k_pr, v_pr in zip(pr_keys, synced_pr):
                    pr_vals[k_pr] = float(v_pr)
            else:
                for k_pr, t_pr in zip(pr_keys, pr_tensors):
                    pr_vals[k_pr] = float(t_pr.item())

        # Pass 2: finish polar iterations (GramPE3 + direct addmm_ / BF16 add_ or fused baddbmm) and apply updates
        preserve_retract_p: List[torch.Tensor] = []
        preserve_retract_before: List[torch.Tensor] = []
        for key_b, bucket in pending_dense.items():
            m_r, m_c, has_s_b, post_settle_b, pe_mode_b = key_b
            b_len = len(bucket)
            mult_b: float | torch.Tensor
            if b_len == 1:
                m0 = bucket[0][2]
                mult_b = m0 if isinstance(m0, float) else m0.view(1, 1, 1)
            elif all(isinstance(b_item[2], float) for b_item in bucket):
                m_pk = _pack_scalar_vec([float(b_item[2]) for b_item in bucket], bucket[0][1])
                mult_b = m_pk if isinstance(m_pk, float) else m_pk.view(b_len, 1, 1)
            else:
                ref_m = bucket[0][1]
                mult_b = torch.stack(
                    [
                        ref_m.new_full((), float(b_item[2])) if isinstance(b_item[2], float) else b_item[2]
                        for b_item in bucket
                    ]
                ).view(b_len, 1, 1)
            guard_flags = [bool(b_item[6] and b_item[0].grad is not None) for b_item in bucket]
            any_guard = any(guard_flags)
            if pe_mode_b == "legacy":
                k_steps = 5
                mats = bucket[0][1].unsqueeze(0) if b_len == 1 else torch.stack([b_item[1] for b_item in bucket], dim=0)
                if not has_s_b:
                    s_batch_l: float | torch.Tensor = 0.0
                elif b_len == 1:
                    s_batch_l = bucket[0][3]
                elif all(isinstance(b_item[3], float) for b_item in bucket):
                    s_batch_l = _pack_scalar_vec([float(b_item[3]) for b_item in bucket], mats)
                else:
                    s_batch_l = torch.stack(
                        [
                            mats.new_full((), float(b_item[3])) if isinstance(b_item[3], float) else b_item[3]
                            for b_item in bucket
                        ],
                        dim=0,
                    )
                pre_frob_l: Optional[torch.Tensor] = None
                if all(b_item[7] is not None for b_item in bucket):
                    pre_frob_l = (
                        bucket[0][7]
                        if b_len == 1
                        else torch.stack([b_item[7] for b_item in bucket], dim=0)  # type: ignore[misc]
                    )
                if (not count_critic_ns) and det_frob_blend > 0.0:
                    x_f = mats if mats.dtype == torch.float32 else mats.float()
                    max_abs_f = x_f.abs().amax(dim=(1, 2), keepdim=True)
                    fin_f = torch.isfinite(max_abs_f)
                    safe_max_f = torch.where(fin_f & (max_abs_f > 0.0), max_abs_f, max_abs_f.new_ones(()))
                    x_sc = torch.where(fin_f, x_f / safe_max_f, x_f.new_zeros(()))
                    frob_sc = x_sc.norm(dim=(1, 2), keepdim=True)
                    sm_f = math.sqrt(float(m_r))
                    if has_s_b:
                        if isinstance(s_batch_l, torch.Tensor):
                            s_ten_f = (
                                s_batch_l.to(device=x_f.device, dtype=torch.float32)
                                .reshape(b_len, 1, 1)
                                .clamp_min(0.0)
                            )
                        else:
                            s_ten_f = x_f.new_full((1, 1, 1), max(0.0, float(s_batch_l)))
                        denom_sc = torch.hypot(frob_sc, (s_ten_f * sm_f) / safe_max_f).clamp_min(1e-30)
                    else:
                        denom_sc = frob_sc.clamp_min(1e-30)
                    active_f = fin_f & (frob_sc > 1e-30)
                    frob_deltas = torch.where(active_f, x_sc * ((sm_f / denom_sc) * mult_b), x_f.new_zeros(()))
                    if det_frob_blend >= 1.0 - 1e-7:
                        deltas_b = frob_deltas
                    else:
                        ns_deltas = _quintic_ns5_fused(
                            mats,
                            smoothing=s_batch_l,
                            post_settle=post_settle_b,
                            precomputed_frob=pre_frob_l,
                            frob_verified=(pre_frob_l is not None),
                            s_nonneg=True,
                            mult_batch=mult_b,
                        )
                        if ns_deltas.dtype != torch.float32:
                            ns_deltas = ns_deltas.float()
                        deltas_b = ns_deltas.mul_(1.0 - det_frob_blend).add_(frob_deltas, alpha=det_frob_blend)
                else:
                    deltas_b = _quintic_ns5_fused(
                        mats,
                        smoothing=s_batch_l,
                        post_settle=post_settle_b,
                        precomputed_frob=pre_frob_l,
                        frob_verified=(pre_frob_l is not None),
                        s_nonneg=True,
                        mult_batch=mult_b,
                    )
                    if deltas_b.dtype != torch.float32:
                        deltas_b = deltas_b.float()
            else:
                direct_out, prep = pe_prepared[key_b]
                if direct_out is not None:
                    k_steps = 2
                    deltas_b = direct_out.float() * mult_b
                else:
                    assert prep is not None
                    k_steps, coeffs = _select_pe_coeffs(pr_vals.get(key_b, 0.0), pe_mode_b, m_dim=m_r, n_dim=m_c)
                    can_direct_addmm = (
                        b_len == 1
                        and prep.get("use_gram_pe", False)
                        and (not any_guard)
                        and (not (preserve_norm_ids and id(bucket[0][0]) in preserve_norm_ids))
                        and (applied_deltas is None or (not bucket[0][4]))
                        and bucket[0][0].is_contiguous()
                        and bucket[0][0].dtype == prep["x0"].dtype
                    )
                    if can_direct_addmm:
                        _polar_express_finish(
                            prep,
                            coeffs,
                            mult_batch=mult_b,
                            direct_apply_param=bucket[0][0],
                            direct_needs_t=bucket[0][5],
                        )
                        if (not count_critic_ns) or min(m_r, m_c) >= 2:
                            self.ns_2d_activations += b_len
                            self.pe_step_counts[k_steps] = self.pe_step_counts.get(k_steps, 0) + b_len
                            if k_steps == 5:
                                self.ns_5step_calls += b_len
                            if count_critic_ns:
                                self.critic_ns_calls += b_len
                        else:
                            self.fast_path_updates += b_len
                        continue
                    deltas_opt = _polar_express_finish(
                        prep, coeffs, mult_batch=mult_b, allow_work_dtype=(not any_guard)
                    )
                    assert deltas_opt is not None
                    deltas_b = deltas_opt
                    if any_guard and deltas_b.dtype != torch.float32:
                        deltas_b = deltas_b.float()
            if (not count_critic_ns) or min(m_r, m_c) >= 2:
                self.ns_2d_activations += b_len
                self.pe_step_counts[k_steps] = self.pe_step_counts.get(k_steps, 0) + b_len
                if k_steps == 5:
                    self.ns_5step_calls += b_len
                if count_critic_ns:
                    self.critic_ns_calls += b_len
            else:
                self.fast_path_updates += b_len
            # F1 vectorized h1_guard across stacked [B_b, m_r, m_c] bucket tensor (0 CUDA syncs!):
            if any_guard:
                g_raw_list: List[torch.Tensor] = []
                for b_item, gf_flag in zip(bucket, guard_flags):
                    if gf_flag:
                        g_m = b_item[0].grad.detach()  # type: ignore[union-attr]
                        if g_m.dtype != torch.float32:
                            g_m = g_m.float()
                        g_m = g_m.reshape(m_c, m_r).T if b_item[5] else g_m.reshape(m_r, m_c)
                        g_raw_list.append(g_m)
                    else:
                        g_raw_list.append(deltas_b.new_zeros((m_r, m_c)))
                g_raw_b = g_raw_list[0].unsqueeze(0) if b_len == 1 else torch.stack(g_raw_list, dim=0)
                dot_gd = (g_raw_b * deltas_b).sum(dim=(1, 2), keepdim=True)
                all_guarded = all(guard_flags)
                if (
                    all_guarded
                    and gpu_norm_map is not None
                    and all(id(b_item[0]) in gpu_norm_map for b_item in bucket)
                ):
                    gn_g = (
                        gpu_norm_map[id(bucket[0][0])].view(1, 1, 1)
                        if b_len == 1
                        else torch.stack([gpu_norm_map[id(b_item[0])] for b_item in bucket]).view(b_len, 1, 1)
                    )
                    g_sq = gn_g * gn_g
                    fin_gd = torch.isfinite(dot_gd)
                else:
                    g_sq = (g_raw_b * g_raw_b).sum(dim=(1, 2), keepdim=True)
                    fin_gd = torch.isfinite(torch.cat((dot_gd, g_sq), dim=1)).all(dim=1, keepdim=True)
                ok_g = (dot_gd > 0.0) & (g_sq > 1e-38) & fin_gd
                if not all_guarded:
                    guard_m = torch.stack(
                        [deltas_b.new_full((), 1.0 if f else 0.0) for f in guard_flags]
                    ).bool().view(b_len, 1, 1)
                    ok_g = ok_g & guard_m
                proj_scale = torch.where(ok_g, dot_gd / g_sq.clamp_min(1e-38), dot_gd.new_zeros(()))
                deltas_b.addcmul_(proj_scale, g_raw_b, value=-1.0)
            for idx_b, (p_i, _, _, _, trk_i, needs_t, _, _) in enumerate(bucket):
                delta_mat = deltas_b[idx_b].T if needs_t else deltas_b[idx_b]
                delta_f = delta_mat.reshape_as(p_i)
                delta_i = (
                    delta_f
                    if (p_i.dtype == delta_f.dtype or (p_i.dtype == torch.float32 and delta_f.dtype == torch.bfloat16))
                    else delta_f.to(p_i.dtype)
                )
                if preserve_norm_ids and id(p_i) in preserve_norm_ids:
                    w_norm_before = preserve_norm_map.get(id(p_i)) if preserve_norm_map is not None else None
                    if w_norm_before is None:
                        w_norm_before = p_i.detach().float().norm()
                    p_i.add_(delta_i)
                    preserve_retract_p.append(p_i)
                    preserve_retract_before.append(w_norm_before)
                else:
                    p_i.add_(delta_i)
                if trk_i and applied_deltas is not None:
                    applied_deltas.append((p_i, delta_i))

        if preserve_retract_p:
            # D2b: Foreach-batched Frobenius norm preservation across all pre-BN convs in one pass:
            dev_pr = preserve_retract_p[0].device
            if (
                len(preserve_retract_p) >= 2
                and all(p_r.device == dev_pr and p_r.dtype == torch.float32 for p_r in preserve_retract_p)
                and all(wb.device == dev_pr for wb in preserve_retract_before)
            ):
                w_before_v = torch.stack(preserve_retract_before)
                w_after_v = torch.stack(list(torch._foreach_norm(preserve_retract_p)))
                scales_pr = torch.where(
                    (w_before_v > 1e-12) & (w_after_v > 1e-12),
                    w_before_v / w_after_v.clamp_min(1e-12),
                    w_after_v.new_ones(()),
                )
                torch._foreach_mul_(preserve_retract_p, scales_pr.unbind(0))
            else:
                for p_r, w_nb in zip(preserve_retract_p, preserve_retract_before):
                    w_na = p_r.detach().float().norm()
                    sc_c = torch.where(
                        (w_nb > 1e-12) & (w_na > 1e-12),
                        w_nb / w_na.clamp_min(1e-12),
                        w_na.new_ones(()),
                    )
                    p_r.mul_(sc_c.to(dtype=p_r.dtype))

    @torch.no_grad()
    def _step_generator_free_critic(self, closure: Any = None) -> Any:
        """Zero-sync, 1e-37-safe FP32 5-step 2D Critic NS strictly for generator-free tasks."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is not None and (p.grad.is_sparse or p.grad.is_complex()):
                    raise ValueError(f"{self.family} requires dense real gradients")

        try:
            rec = self._active_record()
            step_scale = float(getattr(rec, "_step_scale", 1.0)) if rec is not None else 1.0
            s_therm = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
            critic_bn_weight_ids = getattr(rec, "_critic_bn_weight_ids", frozenset()) if rec is not None else frozenset()
            critic_pre_bn_conv_ids = getattr(rec, "_critic_pre_bn_conv_ids", frozenset()) if rec is not None else frozenset()
            p_dec = 0.9995 if s_therm >= 0.5 else 1.0
            pending_dense: Dict[
                Tuple[int, int, bool, bool, str],
                List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, bool, bool, Optional[torch.Tensor]]],
            ] = {}

            for grp in self.param_groups:
                b1, b2 = grp["betas"]
                s_base_gf = float(self.smoothing) if self.smoothing > 0.0 else 0.0
                b1_eff = float(b1)
                b2_eff = min(max(float(b2), 0.95), 0.999)
                rate_p = float(grp["lr"]) * step_scale

                for p in grp["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    is_bn_w = bool(critic_bn_weight_ids) and p.ndim == 1 and p.numel() >= 2 and id(p) in critic_bn_weight_ids
                    if is_bn_w:
                        grad = _project_bn_weight_tangent_grad(p, grad)
                    st = self.state[p]
                    step_t = int(st.get("step", 0)) + 1
                    st["step"] = step_t

                    if self._is_batched_matrix_3d(p):
                        self._apply_batched_matrix_3d_param(
                            p,
                            grad,
                            step_t=step_t,
                            rate_p=rate_p,
                            rate_positive=(rate_p > 0.0),
                            b1_eff=b1_eff,
                            b2_eff=b2_eff,
                            s_base=s_base_gf,
                            s_therm=s_therm,
                            p_dec=p_dec,
                            relax_gate=0.0,
                            off_gate=0.0,
                            stiff_gate=0.0,
                            is_critic_role=True,
                            deep_critic_polar=True,
                            deep_gen_polar=False,
                            critic_rel_mult=_REL_SMOOTH_GF_CRITIC,
                            critic_sv_floor=1.0,
                            critic_dom_head_mult=1.0,
                            track_secant=False,
                            coh_vals=[],
                            applied_deltas=[],
                        )
                        continue

                    gf = grad.float()
                    finite = torch.isfinite(gf).all()
                    gf_safe = torch.where(finite, gf, torch.zeros_like(gf))
                    g_max = gf_safe.abs().amax()
                    g_active = finite & (g_max > 1e-38)

                    is_scalar = p.numel() == 1
                    is_scalar_bias = False
                    scalar_width = 1
                    is_conv = self._is_spatial_conv(p)
                    is_bcast_vec = (not is_conv) and self._is_broadcast_vector(p)
                    r_d = c_d = m_dim = 1
                    use_conv_polar = False
                    if is_scalar:
                        is_scalar_bias, scalar_width = self._resolve_scalar_geometry(p)
                        factor = 1.0 / math.sqrt(float(scalar_width))
                        sv_denom_sqrt = 1.0
                    elif is_conv:
                        polar_meta = self._cached_spatial_conv_polar_metrics(p, is_critic=True) if self._use_spatial_polar(rec) else None
                        if polar_meta is not None:
                            r_d, c_d, m_dim, factor, sv_denom_sqrt, _, _ = polar_meta
                            use_conv_polar = True
                        else:
                            factor, sv_denom_sqrt = self._cached_conv_metrics(p)
                    elif is_bcast_vec:
                        factor, sv_denom_sqrt = 1.0, 1.0
                    elif p.ndim >= 2:
                        r_d, c_d, m_dim, factor, sv_denom_sqrt = self._cached_dense_metrics(p)
                    else:
                        factor, sv_denom_sqrt = 1.0, 1.0

                    safe_scale = torch.where(g_active, g_max, torch.ones_like(g_max))
                    g_unit_scaled = torch.where(g_active, gf_safe / safe_scale, torch.zeros_like(gf_safe))
                    scaled_norm = g_unit_scaled.norm()
                    cur_sv_rms = (scaled_norm * safe_scale) / sv_denom_sqrt

                    if "peak_rms" not in st:
                        st["peak_rms"] = torch.zeros((), device=p.device, dtype=torch.float32)
                    if "fast_rms" not in st:
                        st["fast_rms"] = st["peak_rms"].clone()
                    peak_new, fast_new = _update_scale_envelope_t(
                        st["peak_rms"], st["fast_rms"], cur_sv_rms, finite & torch.isfinite(cur_sv_rms), p_dec, 0.0
                    )
                    st["peak_rms"].copy_(peak_new)
                    st["fast_rms"].copy_(fast_new)

                    has_smooth = s_base_gf > 0.0
                    if has_smooth:
                        s_eff_t = torch.minimum((_REL_SMOOTH_GF_CRITIC * s_base_gf) * peak_new, _REL_SMOOTH_MAX * peak_new)
                    else:
                        s_eff_t = gf_safe.new_zeros(())

                    if (b1_eff > 0.0) or is_scalar:
                        b1_use = max(b1_eff, 0.80) if is_scalar else b1_eff
                        m_hat, m_norm, raw_coh, sc = _update_scale_safe_moments(
                            st, p, gf_safe, g_max, finite, g_active, step_t, b1_use, b2_eff
                        )
                        coh = (
                            (raw_coh.clamp(0.35, 1.0) if is_scalar_bias else raw_coh)
                            if is_scalar
                            else torch.ones_like(m_norm)
                        )
                        direc_u = torch.where(g_active, m_hat, torch.zeros_like(m_hat))
                        d_norm_u = m_norm
                        d_scale = sc
                        direc_2d = torch.where(g_active, (m_hat * sc) if has_smooth else m_hat, torch.zeros_like(m_hat))
                    else:
                        direc_u = g_unit_scaled
                        d_norm_u = scaled_norm
                        d_scale = safe_scale
                        direc_2d = torch.where(g_active, gf_safe if has_smooth else g_unit_scaled, torch.zeros_like(gf_safe))
                        coh = gf_safe.new_ones(())

                    if rate_p <= 0.0:
                        continue

                    if (is_conv and (not use_conv_polar)) or is_bcast_vec or is_scalar or p.ndim < 2:
                        s_scaled = (s_eff_t * sv_denom_sqrt) / d_scale.clamp_min(1e-38)
                        denom_u = torch.hypot(d_norm_u, s_scaled).clamp_min(1e-30) if has_smooth else d_norm_u.clamp_min(1e-30)
                        unit_u = torch.where(g_active & (d_norm_u > 1e-30), direc_u / denom_u, torch.zeros_like(direc_u))
                        p.add_((unit_u * ((-rate_p * factor) * coh)).to(p.dtype))
                        if is_bn_w:
                            _retract_bn_weight_unit_rms(p)
                        if is_scalar and (not is_scalar_bias) and s_therm > 0.0:
                            disp_s6_sc = _schatten6_spectral_decay_scalar(
                                p, torch.where(g_active, gf_safe.new_full((), rate_p * s_therm), gf_safe.new_zeros(()))
                            )
                            p.add_(disp_s6_sc.to(p.dtype))
                        self.fast_path_updates += 1
                    else:
                        mat = direc_2d.reshape(r_d, c_d)
                        step_mult = (-rate_p * factor) * coh
                        needs_t = r_d > c_d
                        mat_canon = mat.T if needs_t else mat
                        pe_mode_gf = "spatial" if (self._h3_pe and use_conv_polar) else "legacy"
                        ps_gf = bool(self._h3_pe and use_conv_polar)
                        m_key = (int(mat_canon.shape[0]), int(mat_canon.shape[1]), has_smooth, ps_gf, pe_mode_gf)
                        pending_dense.setdefault(m_key, []).append((p, mat_canon, step_mult, s_eff_t, False, needs_t, False, None))

            self._flush_pending_dense(
                pending_dense,
                count_critic_ns=True,
                preserve_norm_ids=critic_pre_bn_conv_ids,
            )
            self.last_step_gain = 1.0
            self.last_probe_consumed = False
        finally:
            self.abort_pending()

        if hasattr(self, "record") and self.record is not None:
            self.record.record_step(self)
        return loss

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        if getattr(self, "critic", None) is not None and self._generator_free:
            return self._step_generator_free_critic(closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.direction_blend and (closure is not None or (self._protected is None and not self._protected_single_exact)):
            self.abort_pending()
            raise ValueError("direction_blend step requires explicit protected-loss backward")

        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse or p.grad.is_complex():
                    raise ValueError(f"{self.family} requires dense real gradients")
                if (
                    grp["algorithm"] == "unified_prior"
                    and grp.get("sampled_rows_required", True)
                    and p not in self._sampled_rows
                ):
                    raise ValueError("row-normalized prior updates require actual sampled rows")

        if self.direction_blend and self._protected is not None:
            all_p_full = self._parameters()
            all_params = (
                [all_p_full[i] for i in self._protected_indices]
                if self._protected_indices is not None
                else all_p_full
            )
            originals = [p.detach().clone() for p in all_params]
            protected_param_ids: set[int] = {id(p) for p in all_params}
        else:
            all_params = None
            originals = None
            protected_param_ids = set()

        rec = self._active_record()
        is_critic_opt = getattr(self, "critic", None) is not None
        try:
            step_scale = float(getattr(rec, "_step_scale", 1.0)) if rec is not None else 1.0
            s_therm = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
            is_simp = bool(getattr(rec, "_simplicial_step", False)) if rec is not None else False
            is_cond_fiber = bool(getattr(rec, "t1c_cond_initialized", False)) if rec is not None else False
            # Stiff conditional generator cooling floor: prevents late _step_scale=0.15 from double-throttling stiff
            # conditional MLPs (ema_fg << 0.60) before high-quality mode settling completes; identically 0.0 delta on
            # well-conditioned conditional tasks (e.g. thermal ema_fg ~ 0.97) and all unconditioned controls.
            if (not is_critic_opt) and is_cond_fiber:
                stiff_cond_u = _smoothstep01((0.60 - float(self._ema_func_gain)) / 0.30)
                if stiff_cond_u > 0.0:
                    step_scale = max(step_scale, 0.15 + 0.40 * stiff_cond_u)
            obs_b_ema = float(getattr(rec, "_ema_batch_size", 0.0)) if rec is not None else 0.0
            is_small_b = bool(0.0 < obs_b_ema < 16.0)
            u_b2 = _smoothstep01((4.0 - obs_b_ema) / 2.0) if (is_small_b and obs_b_ema < 4.0) else 0.0
            # Exact fixed-norm SDE noise-temperature scaling sqrt(B/4) for ultra-small B < 4 (0.7071 at B=2, exact 1.0 for B >= 4):
            # applied symmetrically 1:1 to unconditioned G and D (EXP3 B=2), while conditional B=2 G and D (4A/COMB)
            # retain matched 1:1 full bank/critic speed so D never lags behind G or forgets finite-N memorization slowly.
            sb_sde = (1.0 - (1.0 - math.sqrt(0.5)) * u_b2) if u_b2 > 0.0 else 1.0
            if (not is_critic_opt) and (not is_cond_fiber) and u_b2 > 0.0:
                step_scale *= sb_sde
            use_spatial_polar = self._use_spatial_polar(rec)
            # Proven nonlinear deterministic conditional edit gate (from bank LOO-R^2 seed_gate, 0 GPU syncs, 0 upper B cap):
            # smoothly blends rank-deficient noise-SV-whitening Polar NS5 toward matched-norm Frobenius + unit-direction EMA
            # (reusing existing sb_m & s_eff, 0 new opt state). Gated on use_spatial_polar so non-BN GN spatial critics
            # preserve exact 3E-M1 two-player spatial momentum parity; identically 0.0 on stochastic fibers (4B, Exp 5),
            # B<=4, and all unconditioned tasks (0.00e+00 bit-exact).
            cond_seed_gate = (
                float(getattr(rec, "_t1c_cond_seed_gate", 0.0))
                if ((not is_critic_opt) and is_cond_fiber and use_spatial_polar and rec is not None)
                else 0.0
            )
            if not math.isfinite(cond_seed_gate):
                cond_seed_gate = 0.0
            cond_seed_gate = min(1.0, max(0.0, cond_seed_gate))
            cond_det_g = (
                cond_seed_gate * _smoothstep01((obs_b_ema - 4.0) / 4.0)
                if (cond_seed_gate > 0.0 and obs_b_ema > 4.0)
                else 0.0
            )
            # Ultra-small-B (B < 4) uncond G unit-direction EMA (0.80 at B=2, 0.0 at B>=4) OR deterministic cond edit EMA (0.75 * cond_det_g).
            b1_sb = max(
                (0.80 * u_b2) if ((not is_cond_fiber) and u_b2 > 0.0) else 0.0,
                0.75 * cond_det_g,
            )
            # 3G-M1 Law 2.4 Wide Non-BN Per-Sample-Norm Parity: disable H6 predictive boost & probe skipping on wide GN/LN/IN
            # non-BN critics so G runs verified every-step trust-band secant probes while retaining zero-overhead fast eval forwards.
            wide_psn_non_bn = bool(
                (not use_spatial_polar)
                and rec is not None
                and float(getattr(rec, "_critic_spatial_cap", 0.0)) > 0.0
            )
            h6_active = bool(self._h6_event and (not wide_psn_non_bn))
            # 3E-M1 Two-Player Spatial Momentum Parity: when critic is pure Frobenius (use_spatial_polar=False, e.g. GN critic),
            # generator also disables H1/H4 heavy-ball momentum so both players maintain exact step-size/momentum parity.
            # When cond_det_g > 0, unit-direction EMA (sb_m) handles denoising without H4 noise-cosine shrinkage.
            h1_enabled = bool(self._h1_h4 and (not is_critic_opt) and use_spatial_polar and (cond_det_g <= 0.0))
            # 3E-D2 Hard Law-4 DRAM cap: never allocate BF16 h1_m_buf for wide >131K layers (24.4 MB -> 276 KB on dcgan_r256).
            h1_eff_max_elem = _H1_MAX_ELEM if self._v22_h1_max_elem == 0 else min(self._v22_h1_max_elem, _H1_MAX_ELEM)
            critic_bn_weight_ids = (
                getattr(rec, "_critic_bn_weight_ids", frozenset())
                if (is_critic_opt and rec is not None)
                else frozenset()
            )
            critic_pre_bn_conv_ids = (
                getattr(rec, "_critic_pre_bn_conv_ids", frozenset())
                if (is_critic_opt and rec is not None)
                else frozenset()
            )
            is_multi_obj = (
                self.direction_blend
                and self._protected is not None
                and int(self._protected.shape[0]) >= 2
            )
            is_two_obj_cond = (
                is_cond_fiber
                and is_multi_obj
                and int(self._protected.shape[0]) == 2  # type: ignore[union-attr]
            )
            p_dec = 0.9995 if (is_two_obj_cond and s_therm >= 0.5) else 1.0

            if not is_critic_opt:
                self._update_period2_flip_feedback(s_therm=s_therm)

            ds_drop_pre = max(1e-4, min(1.0, float(self._ds_drop)))
            ema_fg = 1.0 if is_critic_opt else float(self._ema_func_gain)
            ema_fg_rel = min(1.0, ema_fg / ds_drop_pre)
            stiff_gate_raw = 0.0 if is_critic_opt else self.current_stiff_gate()
            pre_gain_base = (
                1.0
                if (is_critic_opt or ema_fg >= 0.75)
                else max(ema_fg, _GEN_STIFF_PRE_FLOOR * ds_drop_pre * stiff_gate_raw)
            )

            # Pre-scan spatial Conv2d presence on critic (0 syncs/state) to scope conditional on-manifold coupling & small-B D pacing
            # to spatial Conv2d critics (2B/2C/Exp 3/Exp 7) and unconditioned small-B (Exp 3), leaving non-spatial cond MLPs (4A/4B) untouched.
            has_spatial_critic_conv = False
            if is_critic_opt:
                for grp_c_pre in self.param_groups:
                    if self._player(grp_c_pre["role"]) != "critic":
                        continue
                    if any(self._is_spatial_conv(p_c_pre) for p_c_pre in grp_c_pre["params"]):
                        has_spatial_critic_conv = True
                        break
            dc_cond_onm = bool(is_cond_fiber and has_spatial_critic_conv)
            dc_small_b_onm = bool(is_small_b and (has_spatial_critic_conv or (not is_cond_fiber)))

            # Bandpass on-manifold two-player critic coupling (zero extra syncs):
            d_couple_f: float = 1.0
            d_couple_g_pre: float = 1.0
            d_couple_pending: bool = False
            if is_critic_opt and rec is not None:
                g_fg = float(getattr(rec, "_g_func_gain", 1.0))
                if g_fg < 0.75:
                    d_couple_g_pre = max(0.12, g_fg)
                    if (
                        (
                            rec._has_dirty_ema6(0)
                            or rec._has_dirty_ema6(5)
                            or ((dc_cond_onm or dc_small_b_onm) and rec._has_dirty_ema6(4))
                        )
                        if hasattr(rec, "_has_dirty_ema6")
                        else (
                            getattr(rec, "_ema_margin_t", None) is not None
                            or getattr(rec, "_margin_init_t", None) is not None
                            or ((dc_cond_onm or dc_small_b_onm) and getattr(rec, "_ema_push_res_t", None) is not None)
                        )
                    ):
                        d_couple_pending = True
                    elif getattr(rec, "margin_initialized", False):
                        d_couple_f = _compute_d_couple_f(
                            rec, d_couple_g_pre, is_cond_fiber=dc_cond_onm, is_small_b=dc_small_b_onm
                        )

            # Strictly 0 critic secant probes; generator secant trust band active on non-simplicial/non-2-loss
            # (including conditional fibers with strictly upper trust-band contraction and hook-injected leaf adapters):
            gen_probe_eligible = (
                (not is_critic_opt)
                and rec is not None
                and getattr(rec, "_enable_secant_probe", True)
                and not is_simp
                and (self._protected is None or int(self._protected.shape[0]) < 2)
            )
            has_root_probe = bool(gen_probe_eligible and getattr(rec, "_g_probe_cache", None) is not None)
            has_submod_probe = bool(
                gen_probe_eligible
                and (not has_root_probe)
                and bool(getattr(rec, "_g_submod_probes", None))
                and getattr(rec, "_g_xfake_grad_box", None) is not None
                and getattr(rec, "_g_xfake_meta", None) is not None
            )
            gen_probe_active = has_root_probe or has_submod_probe

            # Mode-matched eval() y_pre baseline before updating generator weights (lazy 1-step check -> 0 steady-state overhead on standard MLPs & BN DCGAN):
            y_pre_eval_override: Optional[torch.Tensor] = None
            if has_root_probe:
                _pc = getattr(rec, "_g_probe_cache", None)
                if _pc is not None:
                    _g_mod_p, _p_args_p, _p_kwargs_p, _y_pre_p = _pc
                    if not getattr(_g_mod_p, "_unified_v22_gen_has_bn", False):
                        _needs_ev = getattr(_g_mod_p, "_unified_v22_needs_eval_pre", None)
                        if _needs_ev is None:
                            _y_ev = (
                                _eval_probe_forward_fast(_g_mod_p, _p_args_p, _p_kwargs_p, rec, self._gen_is_deterministic_cache)
                                if self._h6_event
                                else _eval_probe_forward(_g_mod_p, _p_args_p, _p_kwargs_p, rec)
                            )
                            if (
                                _y_ev is not None
                                and _y_ev.shape == _y_pre_p.shape
                                and bool(((_y_ev - _y_pre_p).abs().amax() > 1e-5).item())
                            ):
                                _g_mod_p._unified_v22_needs_eval_pre = True
                                y_pre_eval_override = _y_ev
                            else:
                                _g_mod_p._unified_v22_needs_eval_pre = False
                        elif _needs_ev:
                            y_pre_eval_override = (
                                _eval_probe_forward_fast(_g_mod_p, _p_args_p, _p_kwargs_p, rec, self._gen_is_deterministic_cache)
                                if self._h6_event
                                else _eval_probe_forward(_g_mod_p, _p_args_p, _p_kwargs_p, rec)
                            )

            pyth_param_mults: Dict[int, float] = (
                self._compute_two_obj_pyth_scales(is_cond_fiber=is_cond_fiber)
                if is_two_obj_cond
                else {}
            )

            applied_deltas: List[Tuple[torch.Tensor, torch.Tensor]] = []
            fast_secant_deltas: List[Tuple[torch.Tensor, float]] = []
            pending_dense: Dict[
                Tuple[int, int, bool, bool, str],
                List[
                    Tuple[
                        torch.Tensor,
                        torch.Tensor,
                        float | torch.Tensor,
                        float | torch.Tensor,
                        bool,
                        bool,
                        bool,
                        Optional[torch.Tensor],
                    ]
                ],
            ] = {}
            pending_s6: Dict[
                Tuple[int, int],
                List[Tuple[torch.Tensor, int, int, float, bool, torch.Tensor]],
            ] = {}

            fast_grads: List[torch.Tensor] = []
            fast_meta: List[Tuple[Any, ...]] = []
            spec32_fast_entries: List[Tuple[int, int, int]] = []
            dense2d_grads: List[torch.Tensor] = []
            dense2d_meta: List[Tuple[Any, ...]] = []
            s6_norm_params: List[torch.Tensor] = []
            s6_power_meta: List[Tuple[int, torch.Tensor, int, int, float]] = []
            scalar_fast_queue: List[Tuple[Any, ...]] = []
            slow_queue: List[Tuple[Any, ...]] = []
            prior_queue: List[Tuple[Any, ...]] = []

            pre_gain_applied: float | torch.Tensor = 1.0
            has_gen_v4_tensor = isinstance(self._v4_g_scale, torch.Tensor) or isinstance(
                self._v4_wakeup_boost, torch.Tensor
            )
            if isinstance(self._v4_wakeup_boost, torch.Tensor):
                pre_g_tensor: Optional[torch.Tensor] = (pre_gain_base * self._v4_wakeup_boost).clamp_max(1.0)
                pre_g_float = 1.0
            else:
                pre_g_tensor = None
                pre_g_float = min(1.0, pre_gain_base * float(self._v4_wakeup_boost))

            coh_vals: List[torch.Tensor] = []
            fast_coh_count = 0
            ro_sk_sum: Optional[torch.Tensor] = None
            ro_sk_idx = 0
            ro_min_aspect = 1.0
            h1_sk_sum: Optional[torch.Tensor] = None
            h1_sk_idx = 0
            h1_cema_sum_t: Optional[torch.Tensor] = None
            h1_cema_cnt_t: Optional[torch.Tensor] = None
            h1_pre_items: List[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
            h1_g_max_map: Dict[int, torch.Tensor] = {}
            h1_m_f_map: Dict[int, torch.Tensor] = {}
            h1_m_n_map: Dict[int, torch.Tensor] = {}

            # Depth-gated Polar-Then-Settle for deep (>= 8 non-spatial m>=2 layers) neural critics & generators:
            # leaves all shallow networks (2-4L) and all spatial Conv2d DCGAN nets untouched (0 Critic NS, 0 B/p),
            # while preventing 16-layer compounded Tikhonov minor-axis singular-value pinching on deep MLPs.
            use_deep_critic_polar = False
            use_deep_gen_polar = False
            n_deep_critic = 0
            d_depth_sc = 1.0
            critic_spatial_cap = 0.0
            max_spatial_cap_w = 0
            has_spatial_critic_conv = False
            if is_critic_opt:
                max_deep_critic_m = 0
                for grp_c in self.param_groups:
                    if self._player(grp_c["role"]) != "critic":
                        continue
                    for p_c in grp_c["params"]:
                        if self._is_spatial_conv(p_c):
                            has_spatial_critic_conv = True
                            c0_c, c1_c = int(p_c.shape[0]), int(p_c.shape[1])
                            is_tr_c, grp_cnt_c = self._conv_layouts.get(id(p_c), (False, 1))
                            out_ch_c = c1_c * grp_cnt_c if is_tr_c else c0_c
                            in_ch_c = c0_c if is_tr_c else c1_c * grp_cnt_c
                            cap_w_c = max(1, min(out_ch_c, in_ch_c))
                            if cap_w_c > max_spatial_cap_w:
                                max_spatial_cap_w = cap_w_c
                        elif self._is_batched_matrix_3d(p_c):
                            _, _, m_c_dim, _, _ = self._batched_matrix_3d_metrics(p_c)
                            if m_c_dim >= 2:
                                n_deep_critic += 1
                                if m_c_dim > max_deep_critic_m:
                                    max_deep_critic_m = m_c_dim
                        elif (not self._is_broadcast_vector(p_c)) and p_c.numel() > 1 and p_c.ndim >= 2:
                            _, _, m_c_dim, _, _ = self._cached_dense_metrics(p_c)
                            if m_c_dim >= 2:
                                n_deep_critic += 1
                                if m_c_dim > max_deep_critic_m:
                                    max_deep_critic_m = m_c_dim
                if has_spatial_critic_conv and max_spatial_cap_w > 0:
                    critic_spatial_cap = _smoothstep01(
                        (float(max_spatial_cap_w) - _CRITIC_DOM_SPATIAL_M_LO) / _CRITIC_DOM_SPATIAL_M_WIDTH
                    )
                if (
                    (not has_spatial_critic_conv)
                    and n_deep_critic >= _DEEP_CRITIC_MIN_LAYERS
                    and max_deep_critic_m <= _DEEP_CRITIC_POLAR_MAX_M
                ):
                    use_deep_critic_polar = True
                    d_depth_sc = 1.0 / math.sqrt(float(n_deep_critic) / 4.0)
            else:
                n_deep_gen = 0
                has_spatial_gen_conv = False
                for grp_g in self.param_groups:
                    if self._player(grp_g["role"]) != "generator":
                        continue
                    for p_g in grp_g["params"]:
                        if self._is_spatial_conv(p_g):
                            has_spatial_gen_conv = True
                        elif self._is_batched_matrix_3d(p_g):
                            _, _, m_g_dim, _, _ = self._batched_matrix_3d_metrics(p_g)
                            if m_g_dim >= 2:
                                n_deep_gen += 1
                        elif (not self._is_broadcast_vector(p_g)) and p_g.numel() > 1 and p_g.ndim >= 2:
                            _, _, m_g_dim, _, _ = self._cached_dense_metrics(p_g)
                            if m_g_dim >= 2:
                                n_deep_gen += 1
                if (not has_spatial_gen_conv) and n_deep_gen >= _DEEP_CRITIC_MIN_LAYERS:
                    use_deep_gen_polar = True
                    # 3H-2: Disable H1 momentum on deep (>=8L) non-spatial generator cascades to prevent
                    # compound depth phase-lag equilibrium center oscillations (0 impact on 2-4L MLPs & DCGANs).
                    h1_enabled = False

            fg_damp_raw = _smoothstep01((0.30 - ema_fg_rel) / 0.12)

            bn_proj_grad_map: Dict[int, torch.Tensor] = {}
            if critic_bn_weight_ids:
                bn_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for grp_bn in self.param_groups:
                    if str(grp_bn.get("role", "")) == "critic" or is_critic_opt:
                        for p_bn in grp_bn["params"]:
                            if (
                                p_bn.grad is not None
                                and p_bn.ndim == 1
                                and p_bn.numel() >= 2
                                and id(p_bn) in critic_bn_weight_ids
                            ):
                                bn_pairs.append((p_bn, p_bn.grad))
                if bn_pairs:
                    bn_proj_grad_map = _project_bn_weight_tangent_grads_batch(bn_pairs)

            for grp in self.param_groups:
                role = grp["role"]
                player = self._player(role)
                is_critic_role = player == "critic"
                stiff_gate = stiff_gate_raw if player == "generator" else 0.0
                b1, b2 = grp["betas"]
                fg_damp = fg_damp_raw if player == "generator" else 0.0
                s_base = self.smoothing * (1.0 - max(stiff_gate, fg_damp))
                c_rel = float(s_base) if s_base > 0.0 else 0.0
                s_base_prior = float(self.smoothing) if (self.smoothing > 0.0 and self._v4_prior_scale >= 1.0) else 0.0

                if player == "prior":
                    b1_eff = max(float(b1), 0.75) if self._v4_prior_scale < 1.0 else float(b1)
                elif stiff_gate > 0.0:
                    b1_eff = max(float(b1), 0.75 * stiff_gate)
                else:
                    b1_eff = float(b1)
                b2_eff = min(max(float(b2), 0.95), 0.999)

                if player == "generator":
                    pre_gain_applied = pre_g_tensor if pre_g_tensor is not None else pre_g_float
                    lr_no_v4 = float(grp["lr"]) * step_scale
                    is_gen_v4 = True
                elif is_critic_role:
                    pre_gain_applied = 1.0
                    # 3H-1: Unconditional 1/sqrt(n_deep/4) deep-critic depth scaling prevents equilibrium 2x LR limit cycles.
                    lr_no_v4 = float(grp["lr"]) * step_scale * (d_depth_sc if use_deep_critic_polar else 1.0)
                    is_gen_v4 = False
                else:
                    lr_no_v4 = float(grp["lr"]) * step_scale * self._v4_prior_scale
                    is_gen_v4 = False

                for p in grp["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    if bn_proj_grad_map and id(p) in bn_proj_grad_map:
                        grad = bn_proj_grad_map[id(p)]
                    st = self.state[p]
                    step_t = int(st.get("step", 0)) + 1
                    st["step"] = step_t

                    if player == "prior":
                        base_lr_prior = lr_no_v4 * pyth_param_mults.get(id(p), 1.0)
                        if base_lr_prior > 0.0:
                            prior_queue.append(
                                (p, grad, st, base_lr_prior, b1_eff, s_base_prior, bool(grp.get("sampled_rows_required", True)))
                            )
                        continue

                    pyth_m = pyth_param_mults.get(id(p), 1.0)
                    lr_p_no_v4 = lr_no_v4 * pyth_m
                    track_secant = gen_probe_active and (not self._gen_param_ids or id(p) in self._gen_param_ids)
                    is_scalar = p.numel() == 1
                    is_conv = self._is_spatial_conv(p)
                    is_batched_3d = (not is_conv) and self._is_batched_matrix_3d(p)
                    is_bcast_vec = (not is_conv) and (not is_batched_3d) and self._is_broadcast_vector(p)
                    h1_eligible_p = bool(
                        h1_enabled
                        and player == "generator"
                        and b1_eff == 0.0
                        and stiff_gate == 0.0
                        and (not is_batched_3d)
                        and 2 <= p.numel() <= h1_eff_max_elem
                    )
                    if h1_eligible_p:
                        h1_pre_items.append((p, grad, st))
                    if is_critic_role and self._is_contracting_critic_readout(p):
                        ro_min_aspect = min(ro_min_aspect, 1.0 / math.sqrt(float(max(1, p.numel()))))
                        sk_ro_l = _sketch_grad_67(grad, (ro_sk_idx * 13) % _FLIP_SKETCH_DIM)
                        ro_sk_sum = sk_ro_l if ro_sk_sum is None else (ro_sk_sum + sk_ro_l)
                        ro_sk_idx += 1

                    if (
                        b1_eff == 0.0
                        and stiff_gate == 0.0
                        and not is_scalar
                        and not is_batched_3d
                        and p.dtype == torch.float32
                        and grad.dtype == torch.float32
                    ):
                        if is_conv:
                            polar_meta = (
                                self._cached_spatial_conv_polar_metrics(p, is_critic=is_critic_role)
                                if use_spatial_polar
                                else None
                            )
                            if polar_meta is not None:
                                r_d, c_d, _m_dim_c, factor, sv_denom_sqrt, conv_mg, s6_scale = polar_meta
                                s6_norm_idx = -1
                                if is_critic_role and s_therm > 0.0:
                                    s6_norm_idx = len(s6_norm_params)
                                    s6_norm_params.append(p)
                                    s6_power_meta.append((s6_norm_idx, p, r_d, c_d, _CRITIC_SCHATTEN6_TAU * s6_scale))
                                dense2d_grads.append(grad)
                                dense2d_meta.append(
                                    (
                                        p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                        c_rel, factor, sv_denom_sqrt, track_secant, r_d, c_d,
                                        is_critic_role, s6_norm_idx, True, conv_mg, s6_scale,
                                        h1_eligible_p,
                                    )
                                )
                            else:
                                factor, sv_denom_sqrt = self._cached_conv_metrics(p)
                                conv_mg, conv_m_min = self._spatial_conv_capacity_ranks(p)
                                fast_grads.append(grad)
                                fast_meta.append(
                                    (
                                        p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                        c_rel, factor, sv_denom_sqrt, stiff_gate, track_secant,
                                        is_critic_role, factor, 1, 1, 1, -1, conv_mg, conv_m_min,
                                        h1_eligible_p,
                                    )
                                )
                        elif is_bcast_vec:
                            fast_grads.append(grad)
                            fast_meta.append(
                                (
                                    p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                    c_rel, 1.0, 1.0, stiff_gate, track_secant,
                                    is_critic_role, 1.0, 1, 1, 1, -1, 0, 0,
                                    h1_eligible_p,
                                )
                            )
                        elif p.ndim >= 2:
                            r_d, c_d, m_dim, aspect_factor, sv_denom_sqrt = self._cached_dense_metrics(p)
                            if m_dim == 1:
                                s6_norm_idx = -1
                                if is_critic_role and r_d == 1 and c_d >= 2 and s_therm > 0.0:
                                    s6_norm_idx = len(s6_norm_params)
                                    s6_norm_params.append(p)
                                    s6_power_meta.append((s6_norm_idx, p, r_d, c_d, _CRITIC_SCHATTEN6_TAU * aspect_factor))
                                fast_grads.append(grad)
                                fast_meta.append(
                                    (
                                        p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                        c_rel, aspect_factor, sv_denom_sqrt, stiff_gate, track_secant,
                                        is_critic_role, aspect_factor, r_d, c_d, m_dim, s6_norm_idx, 0, 0,
                                        h1_eligible_p,
                                    )
                                )
                            elif is_critic_role:
                                s6_norm_idx = -1
                                if s_therm > 0.0:
                                    s6_norm_idx = len(s6_norm_params)
                                    s6_norm_params.append(p)
                                    s6_power_meta.append((s6_norm_idx, p, r_d, c_d, _CRITIC_SCHATTEN6_TAU * aspect_factor))
                                if use_deep_critic_polar:
                                    dense2d_grads.append(grad)
                                    dense2d_meta.append(
                                        (
                                            p, grad, step_t, lr_p_no_v4, False, b2_eff,
                                            c_rel, aspect_factor, sv_denom_sqrt, False, r_d, c_d,
                                            True, s6_norm_idx, False, 0, aspect_factor,
                                            False,
                                        )
                                    )
                                else:
                                    factor_d = aspect_factor
                                    if not (has_spatial_critic_conv and (id(p) in self._conv_layouts)):
                                        spec32_fast_entries.append((len(fast_grads), r_d, c_d))
                                    fast_grads.append(grad)
                                    fast_meta.append(
                                        (
                                            p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                            c_rel, factor_d, sv_denom_sqrt, stiff_gate, track_secant,
                                            True, aspect_factor, r_d, c_d, m_dim, s6_norm_idx, 0, 0,
                                            False,
                                        )
                                    )
                            else:
                                dense2d_grads.append(grad)
                                dense2d_meta.append(
                                    (
                                        p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                        c_rel, aspect_factor, sv_denom_sqrt, track_secant, r_d, c_d,
                                        False, -1, False, 0, aspect_factor,
                                        h1_eligible_p,
                                    )
                                )
                        else:
                            fast_grads.append(grad)
                            fast_meta.append(
                                (
                                    p, grad, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                                    c_rel, 1.0, 1.0, stiff_gate, track_secant,
                                    is_critic_role, 1.0, 1, 1, 1, -1, 0, 0,
                                    h1_eligible_p,
                                )
                            )
                    elif (
                        is_scalar
                        and p.dtype == torch.float32
                        and grad.dtype == torch.float32
                    ):
                        is_sb_p, sb_w_p = self._resolve_scalar_geometry(p)
                        if is_sb_p or (not is_critic_role) or (s_therm <= 0.0):
                            scalar_fast_queue.append(
                                (
                                    p, grad, step_t, lr_p_no_v4, is_gen_v4, b1_eff, b2_eff,
                                    c_rel, stiff_gate, is_critic_role, track_secant, is_sb_p, sb_w_p,
                                )
                            )
                        else:
                            slow_queue.append(
                                (
                                    p, grad, step_t, lr_p_no_v4, is_gen_v4, b1_eff, b2_eff,
                                    c_rel, stiff_gate, is_critic_role, track_secant, h1_eligible_p,
                                )
                            )
                    else:
                        slow_queue.append(
                            (
                                p, grad, step_t, lr_p_no_v4, is_gen_v4, b1_eff, b2_eff,
                                c_rel, stiff_gate, is_critic_role, track_secant, h1_eligible_p,
                            )
                        )

            # 1. Single Batched Foreach-Norm + Zero-Extra-Sync Scalar, H1 Sketch/Cosine & S6-Power-Iter Packing:
            all_norm_tensors = fast_grads + dense2d_grads + s6_norm_params
            n_fast = len(fast_grads)
            n_dense2d = len(dense2d_grads)
            all_norm_vals: List[float] = []
            spec32_fast_ratios: Dict[int, float] = {}
            s6_power_sigmas: Dict[int, float] = {}
            v4_g_scale_f: Optional[float] = None if isinstance(self._v4_g_scale, torch.Tensor) else float(self._v4_g_scale)
            v4_pre_g_f: Optional[float] = None if pre_g_tensor is not None else pre_g_float
            g_pub_t_rec: Optional[torch.Tensor] = (
                getattr(rec, "_v22_g_peak_ref_t", None) if (is_critic_opt and rec is not None) else None
            )
            g_pub_f: float = (
                float(getattr(rec, "_v22_g_peak_ref", 0.0)) if (is_critic_opt and rec is not None) else 0.0
            )
            g_pub_t_packed = False
            gpu_norm_map: Dict[int, torch.Tensor] = {}
            norms: Tuple[torch.Tensor, ...] = ()
            if all_norm_tensors:
                norms = torch._foreach_norm(all_norm_tensors)
                for i_fn, it_fn in enumerate(fast_meta):
                    gpu_norm_map[id(it_fn[0])] = norms[i_fn]
                for i_dn, it_dn in enumerate(dense2d_meta):
                    gpu_norm_map[id(it_dn[0])] = norms[n_fast + i_dn]

            h1_cema_ovf_t: Optional[torch.Tensor] = None
            if h1_pre_items:
                dev_h1_0 = h1_pre_items[0][1].device
                if all(item[1].device == dev_h1_0 for item in h1_pre_items):
                    (
                        h1_sk_sum,
                        h1_cema_sum_t,
                        h1_cema_cnt_t,
                        h1_cema_ovf_t,
                        h1_g_max_map,
                        h1_m_f_map,
                        h1_m_n_map,
                    ) = _h1_pre_step_batch(h1_pre_items, gpu_norm_map=gpu_norm_map)
                else:
                    for _, g_h1, st_h1 in h1_pre_items:
                        sk_h1_l = _sketch_grad_256(g_h1, (h1_sk_idx * 37) % _H1_SKETCH_DIM)
                        h1_sk_sum = sk_h1_l if h1_sk_sum is None else (h1_sk_sum + sk_h1_l)
                        h1_sk_idx += 1
                        if "h1_m_buf" in st_h1 and "h1_m_sc" in st_h1:
                            cos_i, cnt_i = _h1_cos_g_m_prev(g_h1, st_h1["h1_m_buf"], st_h1["h1_m_sc"])
                            h1_cema_sum_t = cos_i if h1_cema_sum_t is None else (h1_cema_sum_t + cos_i)
                            h1_cema_cnt_t = cnt_i if h1_cema_cnt_t is None else (h1_cema_cnt_t + cnt_i)

            ro_sk_u: Optional[torch.Tensor] = None
            ro_nrm_t: Optional[torch.Tensor] = None
            ro_dot_t: Optional[torch.Tensor] = None
            ro_has_prev = False
            ro_nrm_val = 0.0
            ro_dot_val = 0.0
            if ro_sk_sum is not None:
                ro_nrm_t = ro_sk_sum.norm()
                ro_sk_u = ro_sk_sum / ro_nrm_t.clamp_min(1e-30)
                prev_ro_sk = self._prev_flip_sketch
                if prev_ro_sk is not None:
                    if prev_ro_sk.device != ro_sk_u.device:
                        prev_ro_sk = prev_ro_sk.to(device=ro_sk_u.device, dtype=ro_sk_u.dtype)
                    ro_dot_t = (ro_sk_u * prev_ro_sk).sum()
                    ro_has_prev = True

            h1_sk_u: Optional[torch.Tensor] = None
            h1_sk_nrm_t: Optional[torch.Tensor] = None
            h1_c1_t: Optional[torch.Tensor] = None
            h1_ce_sk_t: Optional[torch.Tensor] = None
            h1_has_prev_sk = False
            h1_has_ema_sk = False
            h1_sk_nrm_val = 0.0
            h1_c1_val = 0.0
            h1_ce_sk_val = 0.0
            h1_cema_sum_val = 0.0
            h1_cema_cnt_val = 0.0
            h1_cema_ovf_val = 0.0
            if h1_sk_sum is not None:
                h1_sk_nrm_t = h1_sk_sum.norm()
                h1_sk_u = h1_sk_sum / h1_sk_nrm_t.clamp_min(1e-30)
                prev_h1_sk = self._h1_prev_sketch
                if prev_h1_sk is not None:
                    if prev_h1_sk.device != h1_sk_u.device:
                        prev_h1_sk = prev_h1_sk.to(device=h1_sk_u.device, dtype=h1_sk_u.dtype)
                    h1_c1_t = (h1_sk_u * prev_h1_sk).sum()
                    h1_has_prev_sk = True
                prev_h1_ema_sk = self._h1_ema_sketch
                if prev_h1_ema_sk is not None:
                    if prev_h1_ema_sk.device != h1_sk_u.device:
                        prev_h1_ema_sk = prev_h1_ema_sk.to(device=h1_sk_u.device, dtype=h1_sk_u.dtype)
                    ema_sk_nrm = prev_h1_ema_sk.norm()
                    h1_ce_sk_t = torch.where(
                        ema_sk_nrm > 1e-30,
                        (h1_sk_u * prev_h1_ema_sk).sum() / ema_sk_nrm.clamp_min(1e-30),
                        ema_sk_nrm.new_zeros(()),
                    )
                    h1_has_ema_sk = True

            packed_peak_vals: Dict[int, float] = {}
            packed_fast_vals: Dict[int, float] = {}
            scalar_fast_packed: Dict[int, Tuple[float, Dict[str, float]]] = {}
            prot_k1_finite_checked = False
            prot_k1_finite_ok = True
            need_prot_k1_finite = bool(
                self.direction_blend
                and self._protected is not None
                and int(self._protected.shape[0]) == 1
                and self._protected.numel() > 0
            )
            if all_norm_tensors:
                ref_dev = all_norm_tensors[0].device
                extra_t: List[torch.Tensor] = []
                idx_gs = idx_pg = idx_gpub = idx_ro_nrm = idx_ro_dot = -1
                idx_h1_nrm = idx_h1_c1 = idx_h1_cesk = idx_h1_csum = idx_h1_ccnt = idx_h1_covf = -1
                idx_prot_fin = -1
                dc_ema_keys: List[str] = []
                idx_dc_ema = -1
                idx_spec32 = -1
                s6_pi_pack_ids: List[Tuple[int, torch.Tensor, int]] = []
                scalar_pack_specs: List[Tuple[int, int, List[Tuple[str, int]]]] = []
                scalar_fast_kept: List[Tuple[Any, ...]] = []
                for it_sf in scalar_fast_queue:
                    p_sf, g_sf = it_sf[0], it_sf[1]
                    if p_sf.device == ref_dev:
                        idx_g_sf = len(norms) + len(extra_t)
                        extra_t.append(g_sf.detach().reshape(()))
                        st_sf = self.state.get(p_sf)
                        st_idx_pairs: List[Tuple[str, int]] = []
                        if st_sf:
                            for sk_k in ("peak_rms", "fast_rms", "m_unit", "m_scale", "v_rms", "v_scale"):
                                sk_t = st_sf.get(sk_k)
                                if isinstance(sk_t, torch.Tensor) and sk_t.device == ref_dev:
                                    st_idx_pairs.append((sk_k, len(norms) + len(extra_t)))
                                    extra_t.append(sk_t.detach().to(dtype=torch.float32).reshape(()))
                        scalar_pack_specs.append((id(p_sf), idx_g_sf, st_idx_pairs))
                        scalar_fast_kept.append(it_sf)
                    else:
                        slow_queue.append((*it_sf[:11], False))
                scalar_fast_queue = scalar_fast_kept
                if need_prot_k1_finite and self._protected is not None and self._protected.device == ref_dev:
                    idx_prot_fin = len(norms) + len(extra_t)
                    extra_t.append(torch.isfinite(self._protected).all().to(device=ref_dev, dtype=torch.float32))
                    prot_k1_finite_checked = True
                if spec32_fast_entries:
                    idx_spec32 = len(norms) + len(extra_t)
                    steady_s4 = (
                        self._h3_pe
                        and float(self._ema_flip_cos) >= -0.50
                        and float(self._critic_flip_gain) >= _CRITIC_WHOLE_FLIP_FLOOR
                    )
                    for idx_f_s32, r_s32, c_s32 in spec32_fast_entries:
                        mat_u_f = fast_grads[idx_f_s32].reshape(r_s32, c_s32) / norms[idx_f_s32].clamp_min(1e-30)
                        if steady_s4 and min(r_s32, c_s32) <= _DEEP_CRITIC_POLAR_MAX_M:
                            r_inv_f = _schatten4_inv_ratio_t(mat_u_f)
                        else:
                            r_inv_f = _schatten32_inv_ratio_t(mat_u_f)
                        extra_t.append(r_inv_f.to(device=ref_dev, dtype=torch.float32))
                if self._h3_pe and s6_power_meta:
                    s6_active_ids: List[int] = []
                    s6_active_params: List[torch.Tensor] = []
                    s6_w_canons: List[torch.Tensor] = []
                    s6_u_prevs: List[torch.Tensor] = []
                    for s6_idx_m, p_s6, r_s6, c_s6, tau_eff_m in s6_power_meta:
                        st_s6 = self.state.get(p_s6)
                        if st_s6 and "s6_v" in st_s6 and p_s6.device == ref_dev:
                            sig_ub_cur = float(st_s6.get("s6_sig_ub", 0.0))
                            if 0.0 < sig_ub_cur <= _S6_POWER_DEADBAND_MULT * tau_eff_m:
                                # C3 Exact Weyl deadband certificate: ||W_t||_2 <= s6_sig_ub <= 0.95*tau_eff -> 0 MatVecs!
                                s6_power_sigmas[s6_idx_m] = sig_ub_cur
                                continue
                            w_s6 = p_s6.detach().reshape(r_s6, c_s6)
                            s6_active_ids.append(s6_idx_m)
                            s6_active_params.append(p_s6)
                            s6_w_canons.append(w_s6.T if r_s6 > c_s6 else w_s6)
                            s6_u_prevs.append(st_s6["s6_v"])
                    if s6_active_ids:
                        u_next_list, sig_est_v = _s6_power_step_batch(s6_w_canons, s6_u_prevs)
                        torch._foreach_copy_(s6_u_prevs, u_next_list)
                        for s6_idx_m, p_s6_a, sig_t in zip(
                            s6_active_ids, s6_active_params, sig_est_v.to(device=ref_dev, dtype=torch.float32).unbind(0)
                        ):
                            s6_pi_pack_ids.append((s6_idx_m, p_s6_a, len(norms) + len(extra_t)))
                            extra_t.append(sig_t)
                if isinstance(self._v4_g_scale, torch.Tensor):
                    idx_gs = len(norms) + len(extra_t)
                    extra_t.append(self._v4_g_scale.to(device=ref_dev, dtype=torch.float32))
                if pre_g_tensor is not None:
                    idx_pg = len(norms) + len(extra_t)
                    extra_t.append(pre_g_tensor.to(device=ref_dev, dtype=torch.float32))
                if g_pub_t_rec is not None and g_pub_t_rec.device == ref_dev:
                    idx_gpub = len(norms) + len(extra_t)
                    extra_t.append(g_pub_t_rec.to(device=ref_dev, dtype=torch.float32))
                    g_pub_t_packed = True
                if ro_nrm_t is not None and ro_nrm_t.device == ref_dev:
                    idx_ro_nrm = len(norms) + len(extra_t)
                    extra_t.append(ro_nrm_t.to(device=ref_dev, dtype=torch.float32))
                    if ro_dot_t is not None:
                        idx_ro_dot = len(norms) + len(extra_t)
                        extra_t.append(ro_dot_t.to(device=ref_dev, dtype=torch.float32))
                if h1_sk_nrm_t is not None and h1_sk_nrm_t.device == ref_dev:
                    idx_h1_nrm = len(norms) + len(extra_t)
                    extra_t.append(h1_sk_nrm_t.to(device=ref_dev, dtype=torch.float32))
                    if h1_c1_t is not None:
                        idx_h1_c1 = len(norms) + len(extra_t)
                        extra_t.append(h1_c1_t.to(device=ref_dev, dtype=torch.float32))
                    if h1_ce_sk_t is not None:
                        idx_h1_cesk = len(norms) + len(extra_t)
                        extra_t.append(h1_ce_sk_t.to(device=ref_dev, dtype=torch.float32))
                    if h1_cema_sum_t is not None and h1_cema_cnt_t is not None:
                        idx_h1_csum = len(norms) + len(extra_t)
                        extra_t.append(h1_cema_sum_t.to(device=ref_dev, dtype=torch.float32))
                        idx_h1_ccnt = len(norms) + len(extra_t)
                        extra_t.append(h1_cema_cnt_t.to(device=ref_dev, dtype=torch.float32))
                        if h1_cema_ovf_t is not None:
                            idx_h1_covf = len(norms) + len(extra_t)
                            extra_t.append(h1_cema_ovf_t.to(device=ref_dev, dtype=torch.float32))
                if rec is not None and hasattr(rec, "_take_pending_ema_tensors"):
                    dc_keys_cand, dc_tens_cand = rec._take_pending_ema_tensors()
                    if dc_tens_cand and all(t.device == ref_dev for t in dc_tens_cand):
                        idx_dc_ema = len(norms) + len(extra_t)
                        dc_ema_keys = dc_keys_cand
                        extra_t.extend(torch.stack(dc_tens_cand).to(device=ref_dev, dtype=torch.float32).unbind(0))
                peak_pack_ids: List[Tuple[int, int, bool]] = []
                for it_m in fast_meta:
                    p_m = it_m[0]
                    st_m = self.state.get(p_m)
                    if st_m:
                        pk_t = st_m.get("peak_rms")
                        if isinstance(pk_t, torch.Tensor) and pk_t.device == ref_dev:
                            peak_pack_ids.append((id(p_m), len(norms) + len(extra_t), True))
                            extra_t.append(pk_t.to(dtype=torch.float32))
                        fk_t = st_m.get("fast_rms")
                        if isinstance(fk_t, torch.Tensor) and fk_t.device == ref_dev:
                            peak_pack_ids.append((id(p_m), len(norms) + len(extra_t), False))
                            extra_t.append(fk_t.to(dtype=torch.float32))
                for it_m in dense2d_meta:
                    p_m = it_m[0]
                    st_m = self.state.get(p_m)
                    if st_m:
                        pk_t = st_m.get("peak_rms")
                        if isinstance(pk_t, torch.Tensor) and pk_t.device == ref_dev:
                            peak_pack_ids.append((id(p_m), len(norms) + len(extra_t), True))
                            extra_t.append(pk_t.to(dtype=torch.float32))
                        fk_t = st_m.get("fast_rms")
                        if isinstance(fk_t, torch.Tensor) and fk_t.device == ref_dev:
                            peak_pack_ids.append((id(p_m), len(norms) + len(extra_t), False))
                            extra_t.append(fk_t.to(dtype=torch.float32))
                packed = torch.stack((*norms, *extra_t)).tolist()
                all_norm_vals = packed[: len(norms)]
                if idx_prot_fin >= 0:
                    prot_k1_finite_ok = float(packed[idx_prot_fin]) > 0.5
                if idx_spec32 >= 0:
                    for k_s32, (idx_f_s32, _, _) in enumerate(spec32_fast_entries):
                        rv_s32 = float(packed[idx_spec32 + k_s32])
                        spec32_fast_ratios[idx_f_s32] = rv_s32 if (math.isfinite(rv_s32) and rv_s32 >= 1.0) else 1.0
                for s6_idx_m, p_s6_a, idx_pk_s6 in s6_pi_pack_ids:
                    sv_pi = float(packed[idx_pk_s6])
                    if math.isfinite(sv_pi) and sv_pi >= 0.0:
                        sig_cert = 1.05 * sv_pi
                        s6_power_sigmas[s6_idx_m] = sig_cert
                        self.state[p_s6_a]["s6_sig_ub"] = sig_cert
                for pid_m, idx_m, is_pk_m in peak_pack_ids:
                    if is_pk_m:
                        packed_peak_vals[pid_m] = float(packed[idx_m])
                    else:
                        packed_fast_vals[pid_m] = float(packed[idx_m])
                for pid_sf, idx_g_sf, st_idx_pairs in scalar_pack_specs:
                    scalar_fast_packed[pid_sf] = (
                        float(packed[idx_g_sf]),
                        {sk_k: float(packed[sk_idx]) for sk_k, sk_idx in st_idx_pairs},
                    )
                if idx_gs >= 0:
                    v4_g_scale_f = float(packed[idx_gs])
                if idx_pg >= 0:
                    v4_pre_g_f = float(packed[idx_pg])
                    pre_gain_applied = v4_pre_g_f
                if idx_gpub >= 0:
                    gp_val = float(packed[idx_gpub])
                    if math.isfinite(gp_val) and gp_val > 0.0:
                        g_pub_f = gp_val
                if idx_ro_nrm >= 0:
                    ro_nrm_val = float(packed[idx_ro_nrm])
                    if idx_ro_dot >= 0:
                        ro_dot_val = float(packed[idx_ro_dot])
                if idx_h1_nrm >= 0:
                    h1_sk_nrm_val = float(packed[idx_h1_nrm])
                    if idx_h1_c1 >= 0:
                        h1_c1_val = float(packed[idx_h1_c1])
                    if idx_h1_cesk >= 0:
                        h1_ce_sk_val = float(packed[idx_h1_cesk])
                    if idx_h1_csum >= 0 and idx_h1_ccnt >= 0:
                        h1_cema_sum_val = float(packed[idx_h1_csum])
                        h1_cema_cnt_val = float(packed[idx_h1_ccnt])
                    if idx_h1_covf >= 0:
                        h1_cema_ovf_val = float(packed[idx_h1_covf])
                if idx_dc_ema >= 0 and rec is not None:
                    rec._apply_flushed_ema_values(
                        dc_ema_keys,
                        [float(v) for v in packed[idx_dc_ema : idx_dc_ema + len(dc_ema_keys)]],
                    )
                    if d_couple_pending:
                        d_couple_f = _compute_d_couple_f(
                            rec, d_couple_g_pre, is_cond_fiber=dc_cond_onm, is_small_b=dc_small_b_onm
                        )
                        d_couple_pending = False
            elif ro_nrm_t is not None or h1_sk_nrm_t is not None:
                ref_dev_r = ro_nrm_t.device if ro_nrm_t is not None else h1_sk_nrm_t.device  # type: ignore[union-attr]
                aux_pack: List[torch.Tensor] = []
                idx_r_ro = idx_r_rd = idx_r_h1n = idx_r_h1c = idx_r_h1ce = idx_r_h1cs = idx_r_h1cc = idx_r_h1co = -1
                if ro_nrm_t is not None and ro_nrm_t.device == ref_dev_r:
                    idx_r_ro = len(aux_pack)
                    aux_pack.append(ro_nrm_t.to(dtype=torch.float32))
                    if ro_dot_t is not None:
                        idx_r_rd = len(aux_pack)
                        aux_pack.append(ro_dot_t.to(device=ref_dev_r, dtype=torch.float32))
                if h1_sk_nrm_t is not None and h1_sk_nrm_t.device == ref_dev_r:
                    idx_r_h1n = len(aux_pack)
                    aux_pack.append(h1_sk_nrm_t.to(dtype=torch.float32))
                    if h1_c1_t is not None:
                        idx_r_h1c = len(aux_pack)
                        aux_pack.append(h1_c1_t.to(device=ref_dev_r, dtype=torch.float32))
                    if h1_ce_sk_t is not None:
                        idx_r_h1ce = len(aux_pack)
                        aux_pack.append(h1_ce_sk_t.to(device=ref_dev_r, dtype=torch.float32))
                    if h1_cema_sum_t is not None and h1_cema_cnt_t is not None:
                        idx_r_h1cs = len(aux_pack)
                        aux_pack.append(h1_cema_sum_t.to(device=ref_dev_r, dtype=torch.float32))
                        idx_r_h1cc = len(aux_pack)
                        aux_pack.append(h1_cema_cnt_t.to(device=ref_dev_r, dtype=torch.float32))
                        if h1_cema_ovf_t is not None:
                            idx_r_h1co = len(aux_pack)
                            aux_pack.append(h1_cema_ovf_t.to(device=ref_dev_r, dtype=torch.float32))
                dc_keys_r: List[str] = []
                idx_dc_r = -1
                if rec is not None and hasattr(rec, "_take_pending_ema_tensors"):
                    dc_k_r, dc_t_r = rec._take_pending_ema_tensors()
                    if dc_t_r and all(t.device == ref_dev_r for t in dc_t_r):
                        idx_dc_r = len(aux_pack)
                        dc_keys_r = dc_k_r
                        for t_e in dc_t_r:
                            aux_pack.append(t_e.to(device=ref_dev_r, dtype=torch.float32))
                if aux_pack:
                    vals_r = torch.stack(aux_pack).tolist()
                    if idx_r_ro >= 0:
                        ro_nrm_val = float(vals_r[idx_r_ro])
                    if idx_r_rd >= 0:
                        ro_dot_val = float(vals_r[idx_r_rd])
                    if idx_r_h1n >= 0:
                        h1_sk_nrm_val = float(vals_r[idx_r_h1n])
                    if idx_r_h1c >= 0:
                        h1_c1_val = float(vals_r[idx_r_h1c])
                    if idx_r_h1ce >= 0:
                        h1_ce_sk_val = float(vals_r[idx_r_h1ce])
                    if idx_r_h1cs >= 0 and idx_r_h1cc >= 0:
                        h1_cema_sum_val = float(vals_r[idx_r_h1cs])
                        h1_cema_cnt_val = float(vals_r[idx_r_h1cc])
                    if idx_r_h1co >= 0:
                        h1_cema_ovf_val = float(vals_r[idx_r_h1co])
                    if idx_dc_r >= 0 and rec is not None:
                        rec._apply_flushed_ema_values(
                            dc_keys_r,
                            [float(v) for v in vals_r[idx_dc_r : idx_dc_r + len(dc_keys_r)]],
                        )
                        if d_couple_pending:
                            d_couple_f = _compute_d_couple_f(
                                rec, d_couple_g_pre, is_cond_fiber=dc_cond_onm, is_small_b=dc_small_b_onm
                            )
                            d_couple_pending = False
            if scalar_fast_queue and not all_norm_tensors:
                for it_sf in scalar_fast_queue:
                    slow_queue.append((*it_sf[:11], False))
                scalar_fast_queue = []

            if h1_cema_ovf_val > 0.5 and h1_pre_items:
                # Rare 50-decade extreme-scale (<1e-18 or >=1e18) exact fallback (0 overhead on normal scales)
                cs_fb = 0.0
                cc_fb = 0.0
                for _, g_h1_fb, st_h1_fb in h1_pre_items:
                    if "h1_m_buf" in st_h1_fb and "h1_m_sc" in st_h1_fb:
                        cos_fb, cnt_fb = _h1_cos_g_m_prev(g_h1_fb, st_h1_fb["h1_m_buf"], st_h1_fb["h1_m_sc"])
                        cs_fb += float(cos_fb.item())
                        cc_fb += float(cnt_fb.item())
                h1_cema_sum_val = cs_fb
                h1_cema_cnt_val = cc_fb

            ro_starved = False
            if ro_sk_u is not None:
                ro_rms_vals: List[float] = []
                bb_rms_vals: List[float] = []
                for idx_f_r, it_f_r in enumerate(fast_meta):
                    if not it_f_r[11]:
                        continue
                    p_r = it_f_r[0]
                    gn_r = float(all_norm_vals[idx_f_r]) if idx_f_r < len(all_norm_vals) else 0.0
                    if math.isfinite(gn_r):
                        if self._is_contracting_critic_readout(p_r):
                            ro_rms_vals.append(gn_r / math.sqrt(float(max(1, p_r.numel()))))
                        elif p_r.ndim >= 2 and p_r.numel() > 1:
                            bb_rms_vals.append(gn_r / math.sqrt(float(max(1, p_r.numel()))))
                for idx_d_r, it_d_r in enumerate(dense2d_meta):
                    if not it_d_r[12]:
                        continue
                    p_r = it_d_r[0]
                    gn_r = float(all_norm_vals[n_fast + idx_d_r]) if (n_fast + idx_d_r) < len(all_norm_vals) else 0.0
                    if math.isfinite(gn_r) and p_r.ndim >= 2 and p_r.numel() > 1:
                        bb_rms_vals.append(gn_r / math.sqrt(float(max(1, p_r.numel()))))
                if ro_rms_vals:
                    ro_rms_m = sum(ro_rms_vals) / float(len(ro_rms_vals))
                    if not bb_rms_vals:
                        ro_starved = True
                    else:
                        bb_rms_m = sum(bb_rms_vals) / float(len(bb_rms_vals))
                        ro_starved = (bb_rms_m <= 1e-38) or (ro_rms_m > _CRITIC_RO_STARVE_RATIO * bb_rms_m)
                elif not any(
                    it_s_r[9]
                    and (not self._is_contracting_critic_readout(it_s_r[0]))
                    and it_s_r[0].ndim >= 2
                    and it_s_r[0].numel() > 1
                    for it_s_r in slow_queue
                ):
                    ro_starved = True

            if ro_sk_u is not None and math.isfinite(ro_nrm_val) and ro_nrm_val > 1e-30:
                if ro_has_prev and math.isfinite(ro_dot_val):
                    rho_ro = max(-1.0, min(1.0, float(ro_dot_val)))
                    self._ema_flip_cos = max(-1.0, min(1.0, 0.70 * float(self._ema_flip_cos) + 0.30 * rho_ro))
                    ro_floor = max(_CRITIC_RO_GAIN_FLOOR, ro_min_aspect)
                    if ro_starved:
                        flip_ex_ro = _smoothstep01((-self._ema_flip_cos - _CRITIC_RO_FLIP_LO) / _CRITIC_RO_FLIP_WIDTH)
                        if flip_ex_ro > 0.0:
                            self._ema_func_gain = max(
                                ro_floor,
                                float(self._ema_func_gain) * math.exp(-_CRITIC_RO_FLIP_DECAY * flip_ex_ro),
                            )
                        if self._critic_flip_gain < 1.0:
                            self._critic_flip_gain = min(
                                1.0,
                                float(self._critic_flip_gain) * math.exp(_CRITIC_WHOLE_REC_RATE),
                            )
                    else:
                        if self._ema_func_gain < 1.0:
                            rec_ex_ro = _smoothstep01((self._ema_flip_cos - _CRITIC_RO_REC_LO) / _CRITIC_RO_REC_WIDTH)
                            rec_rate = _CRITIC_RO_REC_MIN_RATE + (_CRITIC_RO_REC_RATE - _CRITIC_RO_REC_MIN_RATE) * rec_ex_ro
                            self._ema_func_gain = min(
                                1.0,
                                float(self._ema_func_gain) * math.exp(rec_rate),
                            )
                        flip_ex_whole = _smoothstep01(
                            (-self._ema_flip_cos - _CRITIC_WHOLE_FLIP_LO) / _CRITIC_WHOLE_FLIP_WIDTH
                        )
                        if flip_ex_whole > 0.0:
                            sev_ex = _smoothstep01(
                                (-self._ema_flip_cos - _CRITIC_WHOLE_SEVERE_LO) / _CRITIC_WHOLE_SEVERE_WIDTH
                            )
                            whole_floor = _CRITIC_WHOLE_FLIP_FLOOR * (
                                (_CRITIC_WHOLE_SEVERE_FLOOR / _CRITIC_WHOLE_FLIP_FLOOR) ** sev_ex
                            )
                            if self._critic_flip_gain > whole_floor:
                                self._critic_flip_gain = max(
                                    whole_floor,
                                    float(self._critic_flip_gain) * math.exp(-_CRITIC_WHOLE_FLIP_DECAY * flip_ex_whole),
                                )
                            elif self._critic_flip_gain < whole_floor:
                                self._critic_flip_gain = min(
                                    whole_floor,
                                    float(self._critic_flip_gain) * math.exp(_CRITIC_WHOLE_REC_RATE),
                                )
                        elif self._critic_flip_gain < 1.0 and self._ema_flip_cos > _CRITIC_WHOLE_REC_LO:
                            rec_ex_whole = _smoothstep01(
                                (self._ema_flip_cos - _CRITIC_WHOLE_REC_LO) / _CRITIC_WHOLE_REC_WIDTH
                            )
                            self._critic_flip_gain = min(
                                1.0,
                                float(self._critic_flip_gain) * math.exp(_CRITIC_WHOLE_REC_RATE * rec_ex_whole),
                            )
                self._prev_flip_sketch = ro_sk_u
            ro_flip_gain = float(self._ema_func_gain) if is_critic_opt else 1.0

            if d_couple_pending and rec is not None:
                d_couple_f = _compute_d_couple_f(
                    rec, d_couple_g_pre, is_cond_fiber=dc_cond_onm, is_small_b=dc_small_b_onm
                )
                d_couple_pending = False

            # Uniform whole-critic period-2 bounce damping without double-braking on-manifold d_couple_f:
            if is_critic_opt and self._critic_flip_gain < 1.0:
                d_couple_f = min(d_couple_f, float(self._critic_flip_gain))

            # Law 4.3 zero-state, zero-sync, degree-0 exact logistic margin equilibrium brake:
            # restores the sigma(-m/2) adversarial self-braking cancelled by scale-normalized g/||g||,
            # preventing critic runaway saturation and rms_norm antipodal pole collapse while staying
            # identically 1.0 for ema_margin <= _CRITIC_MARGIN_BRAKE_LO.
            if is_critic_opt and rec is not None and s_therm > 0.0 and getattr(rec, "margin_initialized", False):
                sat_m = float(getattr(rec, "ema_margin", 0.0))
                if math.isfinite(sat_m) and sat_m > _CRITIC_MARGIN_BRAKE_LO:
                    ex_m = (sat_m - _CRITIC_MARGIN_BRAKE_LO) / _CRITIC_MARGIN_BRAKE_TEMP
                    d_couple_f *= 2.0 / (1.0 + math.exp(min(ex_m, 40.0)))
                # Small-B (B < 16) on-manifold logistic margin pacing prevents D from outrunning noisy small-B G
                # into the m > 1.79 ADA lockout band (strictly 1.0 for all B >= 16, non-spatial cond MLPs, and off-manifold pr >= 0.35).
                # Smoothly tightens from (knee=1.0, temp=0.70) at B >= 6 to (knee=0.75, temp=0.30) at ultra-small B <= 4
                # (where native ETC needs _etc_ring, while B >= 6 unconditioned critics avoid over-braking).
                if dc_small_b_onm and math.isfinite(sat_m):
                    u_us = _smoothstep01((6.0 - obs_b_ema) / 2.0)
                    knee_sb = 1.0 - 0.25 * u_us
                    if sat_m > knee_sb:
                        pr_sb = float(getattr(rec, "ema_push_res", 1.0))
                        if math.isfinite(pr_sb) and pr_sb < 0.35:
                            onm_sb = _smoothstep01((0.35 - pr_sb) / 0.15)
                            temp_sb = 0.70 - 0.40 * u_us
                            brake_sb = 2.0 / (1.0 + math.exp(min((sat_m - knee_sb) / temp_sb, 20.0)))
                            d_couple_f *= (1.0 - onm_sb) + onm_sb * brake_sb
            if is_critic_opt and (not is_cond_fiber) and u_b2 > 0.0:
                d_couple_f *= sb_sde
            # Small-B spatial conditioned critic pacing (0.50x at B=2, exact 1.0 for B >= 8, MLPs, and all uncond tasks):
            # suppresses per-step logit jitter on wide conditioned Conv critics trained on tiny B < 8 batches.
            if is_critic_opt and is_cond_fiber and rec is not None and 0.0 < obs_b_ema < 8.0:
                sp_cap_dc = float(getattr(rec, "_critic_spatial_cap", 0.0))
                if sp_cap_dc > 0.0:
                    g_sb_dc = sp_cap_dc * _smoothstep01((8.0 - obs_b_ema) / 6.0)
                    d_couple_f *= 1.0 - 0.50 * g_sb_dc

            # Law 4.2 degree-0 non-stationary shock, covariant scale gauge transport & off-manifold peak relaxation (0 extra syncs):
            shock_gate = 0.0
            off_gate = 0.0
            cov_down_gate = 0.0
            cov_r_step = 1.0
            if rec is not None:
                cur_ds = float(getattr(rec, "ema_data_scale", 0.0))
                if math.isfinite(cur_ds) and cur_ds > 1e-36:
                    prev_ds = float(self._prev_data_scale)
                    self._prev_data_scale = cur_ds
                    if s_therm >= 0.5:
                        ref_ds = float(self._ema_ref_data_scale)
                        if ref_ds <= 0.0:
                            self._ema_ref_data_scale = cur_ds
                            self._peak_data_scale = cur_ds
                            self._ds_drop = 1.0
                        else:
                            ds_ratio = cur_ds / ref_ds
                            ds_shift = ds_ratio if ds_ratio >= 1.0 else (1.0 / max(ds_ratio, 1e-30))
                            shock_gate = _smoothstep01((ds_shift - 1.5) / 1.5)
                            if prev_ds > 0.0 and cur_ds < prev_ds:
                                down_shift = ref_ds / max(cur_ds, 1e-30)
                                cov_down_gate = _smoothstep01((down_shift - 1.25) / 0.75)
                                cov_r_step = max(0.5, min(1.0, cur_ds / prev_ds))
                            r_ds = min(2.0, max(0.5, ds_ratio))
                            self._ema_ref_data_scale = ref_ds * (r_ds ** 0.05)
                            pk_ds = float(self._peak_data_scale)
                            if pk_ds <= 0.0:
                                pk_ds = max(ref_ds, cur_ds)
                            else:
                                pk_ds = max(pk_ds, min(cur_ds, 1.5 * pk_ds))
                            self._peak_data_scale = pk_ds
                            self._ds_drop = min(1.0, max(1e-4, cur_ds / pk_ds))
                if s_therm >= 0.5:
                    cur_pr = float(getattr(rec, "ema_push_res", 0.0))
                    pr_gate = _smoothstep01((cur_pr - 0.30) / 0.25) if math.isfinite(cur_pr) else 0.0
                    pr_spike = (
                        _smoothstep01((cur_pr - _SPIKE_LOCK_PUSH_LO) / _SPIKE_LOCK_PUSH_WIDTH)
                        if math.isfinite(cur_pr)
                        else 0.0
                    )
                    if getattr(rec, "margin_initialized", False):
                        cur_m = abs(float(getattr(rec, "ema_margin", 0.0)))
                        mg_gate = _smoothstep01((cur_m - 1.00) / 0.50) if math.isfinite(cur_m) else 0.0
                        mg_spike = (
                            _smoothstep01((cur_m - _SPIKE_LOCK_MARGIN_LO) / _SPIKE_LOCK_MARGIN_WIDTH)
                            if math.isfinite(cur_m)
                            else 0.0
                        )
                    else:
                        mg_gate = 0.0
                        mg_spike = 0.0
                    spike_off = _SPIKE_LOCK_GATE_SCALE * max(pr_spike, mg_spike) if use_spatial_polar else 0.0
                    if is_multi_obj and (not is_cond_fiber) and (not is_simp) and (not is_critic_opt):
                        # Multi-objective steps disable the single-objective secant trust band (gen_probe_active=False),
                        # so relax initial auxiliary-loss gradient peaks cleanly whenever off-manifold.
                        off_gate = spike_off
                        relax_gate = max(shock_gate, pr_gate, mg_gate)
                    else:
                        off_gate = max(pr_gate, mg_gate, spike_off)
                        relax_gate = shock_gate
                else:
                    relax_gate = shock_gate
            else:
                relax_gate = shock_gate
            off_gate_d = off_gate if ((not is_critic_opt) or use_spatial_polar) else 0.0

            cur_pr_live = float(getattr(rec, "ema_push_res", 0.0)) if rec is not None else 0.0
            cur_pr_ok = math.isfinite(cur_pr_live)

            # Spec O (O1) + R2 + 3E-M1/3E-D2: Unified 1-Formula H1 4-Quadrant HBSM + H4 Wiener (parity- & 131K-DRAM-capped):
            h1_shock_reset = bool(h1_enabled and shock_gate > 0.5)
            h1_g_pot = 0.0
            h1_g_rot = 0.0
            h1_g_bnc = 0.0
            h1_alpha_t = 0.0
            if h1_enabled:
                if h1_shock_reset:
                    self._h1_prev_sketch = None
                    self._h1_ema_sketch = None
                    self._h1_ema_c1 = 0.0
                    self._h1_ema_cema = 0.0
                else:
                    e_ce_sk = max(-1.0, min(1.0, h1_ce_sk_val)) if (h1_has_ema_sk and math.isfinite(h1_ce_sk_val)) else 0.0
                    if h1_sk_u is not None and math.isfinite(h1_sk_nrm_val) and h1_sk_nrm_val > 1e-30:
                        if h1_has_prev_sk and math.isfinite(h1_c1_val):
                            c1_cur = max(-1.0, min(1.0, h1_c1_val))
                            if h1_cema_cnt_val > 0.5 and math.isfinite(h1_cema_sum_val):
                                ce_cur = max(-1.0, min(1.0, h1_cema_sum_val / h1_cema_cnt_val))
                            elif h1_has_ema_sk and math.isfinite(h1_ce_sk_val):
                                ce_cur = e_ce_sk
                            else:
                                ce_cur = 0.0
                            self._h1_ema_c1 = max(-1.0, min(1.0, 0.70 * self._h1_ema_c1 + 0.30 * c1_cur))
                            self._h1_ema_cema = max(-1.0, min(1.0, 0.70 * self._h1_ema_cema + 0.30 * ce_cur))
                        self._h1_prev_sketch = h1_sk_u
                        prev_es = self._h1_ema_sketch
                        if prev_es is None:
                            self._h1_ema_sketch = h1_sk_u.clone()
                        else:
                            if prev_es.device != h1_sk_u.device:
                                prev_es = prev_es.to(device=h1_sk_u.device, dtype=h1_sk_u.dtype)
                            self._h1_ema_sketch = _H1_EMA_SKETCH_BETA * prev_es + (1.0 - _H1_EMA_SKETCH_BETA) * h1_sk_u
                    e_c1 = self._h1_ema_c1
                    e_ce = self._h1_ema_cema
                    d_helm = e_ce - e_c1
                    r_rot = (
                        max(0.0, 1.0 - e_ce) / max(1.0 - e_c1, 1e-5)
                        if (1.0 - e_c1 > 1e-5)
                        else 0.0
                    )
                    h1_g_pot = (
                        _smoothstep01((e_ce - 0.20) / 0.35)
                        * _smoothstep01((d_helm + 0.002) / 0.03)
                        * _smoothstep01((e_c1 - 0.02) / 0.15)
                    )
                    h1_g_rot = (
                        _smoothstep01((e_c1 - 0.10) / 0.30)
                        * _smoothstep01((r_rot - 1.35) / 0.65)
                        * _smoothstep01((-d_helm - 0.0001) / 0.005)
                    )
                    # 3J-1 (M1_ece_gate): On multi-objective direction_blend steps (K >= 2 protected
                    # constraints), require positive drift consistency e_ce > 0 before applying H1 bounce
                    # damping; single-objective tasks retain full universal bounce damping identically.
                    is_multi_obj_bnc = bool(
                        self.direction_blend
                        and self._protected is not None
                        and int(self._protected.shape[0]) >= 2
                    )
                    h1_g_bnc = _smoothstep01((-e_c1 - 0.05) / 0.30) * (
                        _smoothstep01(e_ce / 0.10) if is_multi_obj_bnc else 1.0
                    )
                    if (h1_g_bnc > max(h1_g_pot, h1_g_rot)) and (h1_g_bnc > 0.1):
                        # Opposite-sign m_prev_u annihilates period-2 bounce (-1)^t while preserving drift!
                        h1_alpha_t = -0.45 * h1_g_bnc
                    else:
                        h1_alpha_t = -0.50 * h1_g_pot * (1.0 - h1_g_rot) + 0.35 * h1_g_rot
                    # 3F-P1: Smoothly fade H1 heavy-ball momentum during thermal cooling (s_therm < 0.5) so stale
                    # higher-temperature momentum never bounces final settling; 100% bit-exact when s_therm >= 0.5!
                    if s_therm < 0.5:
                        h1_alpha_t *= _smoothstep01((s_therm - 0.15) / 0.35)

            g_off_eq = _smoothstep01((cur_pr_live - 0.12) / 0.15) if (rec is not None and cur_pr_ok) else 0.0
            h4_wiener_scale = (
                _H4_WIENER_SW * (1.0 - g_off_eq)
                if (h1_enabled and self.smoothing > 0.0 and (not h1_shock_reset))
                else 0.0
            )

            # R3.1: Symmetric Two-Sided H6 Predictive Gain (under-stepping <=16.0, headroom <=1.50, 0 schema-key changes):
            e_c1_h6 = self._h1_ema_c1 if h1_enabled else self._ema_flip_cos
            h6_adabb_base = bool(
                h6_active
                and (not is_critic_opt)
                and gen_probe_active
                and stiff_gate_raw == 0.0
                and shock_gate == 0.0
                and s_therm >= 0.5
                and cur_pr_ok
            )
            h6_adabb_under = bool(
                h6_adabb_base
                and ema_fg >= 0.90
                and cur_pr_live > 0.18
                and e_c1_h6 > -0.20
            )
            h6_adabb_headroom = bool(
                h6_adabb_base
                and ema_fg >= 0.75
                and cur_pr_live > 0.25
                and h1_g_pot > 0.5
            )
            adabb_mult = 1.0
            if (h6_adabb_under or h6_adabb_headroom) and self._h6_adabb_boost > 1.0 and v4_pre_g_f is not None:
                adabb_cap = 16.0 if h6_adabb_under else 1.50
                adabb_mult = min(adabb_cap, max(1.0, float(self._h6_adabb_boost)))
                v4_pre_g_f = min(adabb_cap, v4_pre_g_f * adabb_mult)
                pre_gain_applied = v4_pre_g_f
            elif not (h6_adabb_under or h6_adabb_headroom):
                self._h6_adabb_boost = 1.0

            gen_v4_mult_f = (
                (v4_g_scale_f * v4_pre_g_f)
                if (v4_g_scale_f is not None and v4_pre_g_f is not None)
                else None
            )
            gen_v4_mult_t: Optional[torch.Tensor] = None
            if gen_v4_mult_f is None and has_gen_v4_tensor:
                g_s_val: float | torch.Tensor = self._v4_g_scale
                p_g_val: float | torch.Tensor = pre_g_tensor if pre_g_tensor is not None else pre_g_float
                gen_v4_mult_t = g_s_val * p_g_val  # type: ignore[assignment]

            # 1a. Scale-homogeneous Huber peak update & two-player mean-Frobenius reference S_mean (0 extra syncs!):
            fast_ready: List[Tuple[Any, ...]] = []
            dense2d_ready: List[Tuple[Any, ...]] = []
            peak_frob_vals_f: List[float] = []

            for idx_f, item_f in enumerate(fast_meta):
                (
                    p, g, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                    s_base_p, factor, sv_denom_sqrt, stiff_gate, track_sec,
                    is_critic_role, aspect_factor, r_d, c_d, m_dim, s6_norm_idx,
                    _conv_mg_u, _conv_m_min_u, h1_elig_f,
                ) = item_f
                g_norm = all_norm_vals[idx_f]
                if not math.isfinite(g_norm) or g_norm < 1e-18 or g_norm > 1e18:
                    slow_queue.append(
                        (
                            p, g, step_t, lr_p_no_v4, is_gen_v4, 0.0, b2_eff,
                            s_base_p, stiff_gate, is_critic_role, track_sec, h1_elig_f,
                        )
                    )
                    continue
                st = self.state[p]
                cur_sv = g_norm / sv_denom_sqrt
                if "peak_rms" in st:
                    pk_v = packed_peak_vals.get(id(p))
                    peak_prev = pk_v if pk_v is not None else float(st["peak_rms"].item())
                    del st["peak_rms"]
                else:
                    peak_prev = float(st.get("peak_rms_val", 0.0))
                if "fast_rms" in st:
                    fk_v = packed_fast_vals.get(id(p))
                    fast_prev = fk_v if fk_v is not None else float(st["fast_rms"].item())
                    del st["fast_rms"]
                else:
                    fast_prev = float(st.get("fast_rms_val", peak_prev))
                peak_new, fast_new = _update_scale_envelope_f(
                    peak_prev, fast_prev, cur_sv, p_dec, relax_gate, off_gate_d
                )
                st["peak_rms_val"] = peak_new
                st["fast_rms_val"] = fast_new
                peak_frob_vals_f.append(peak_new * sv_denom_sqrt)
                fast_ready.append((item_f, g_norm, peak_new, fast_new, spec32_fast_ratios.get(idx_f, 1.0)))

            for idx_d, item_d in enumerate(dense2d_meta):
                (
                    p, g, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                    s_base_p, factor, sv_denom_sqrt, track_sec, r_d, c_d,
                    is_critic_polar, s6_norm_idx, _is_sc_polar_u, _conv_mg_d_u, _s6_scale_u,
                    h1_elig_d,
                ) = item_d
                g_norm = all_norm_vals[n_fast + idx_d]
                if not math.isfinite(g_norm) or g_norm < 1e-18 or g_norm > 1e18:
                    slow_queue.append(
                        (
                            p, g, step_t, lr_p_no_v4, is_gen_v4, 0.0, b2_eff,
                            s_base_p, 0.0, is_critic_polar, track_sec, h1_elig_d,
                        )
                    )
                    continue
                st = self.state[p]
                cur_sv = g_norm / sv_denom_sqrt
                if "peak_rms" in st:
                    pk_v = packed_peak_vals.get(id(p))
                    peak_prev = pk_v if pk_v is not None else float(st["peak_rms"].item())
                    del st["peak_rms"]
                else:
                    peak_prev = float(st.get("peak_rms_val", 0.0))
                if "fast_rms" in st:
                    fk_v = packed_fast_vals.get(id(p))
                    fast_prev = fk_v if fk_v is not None else float(st["fast_rms"].item())
                    del st["fast_rms"]
                else:
                    fast_prev = float(st.get("fast_rms_val", peak_prev))
                peak_new, fast_new = _update_scale_envelope_f(
                    peak_prev, fast_prev, cur_sv, p_dec, relax_gate, off_gate_d
                )
                st["peak_rms_val"] = peak_new
                st["fast_rms_val"] = fast_new
                peak_frob_vals_f.append(peak_new * sv_denom_sqrt)
                dense2d_ready.append((item_d, g_norm, peak_new, fast_new))

            opt_mean_f = (sum(peak_frob_vals_f) / len(peak_frob_vals_f)) if peak_frob_vals_f else 0.0
            if (not is_critic_opt) and opt_mean_f > 0.0:
                self._g_peak_ref = opt_mean_f
                self._g_peak_ref_t = None
                if rec is not None:
                    rec._v22_g_peak_ref = opt_mean_f
                    rec._v22_g_peak_ref_t = None
            if is_critic_opt:
                if opt_mean_f > 0.0 and (not g_pub_t_packed) and g_pub_t_rec is not None:
                    gp_val = float(g_pub_t_rec.item())
                    if math.isfinite(gp_val) and gp_val > 0.0:
                        g_pub_f = gp_val
                if g_pub_f > 0.0:
                    self._g_peak_ref = g_pub_f
                    self._g_peak_ref_t = None
                s_ref_f = max(opt_mean_f, g_pub_f) if opt_mean_f > 0.0 else 0.0
            else:
                s_ref_f = opt_mean_f
            g_ref_f = _REL_SMOOTH_PRIOR_REF * s_ref_f

            # Law 4.3 Deep-Nash equilibrium settling (scale-homogeneous, clock-free, 0 extra syncs, 0 extra state):
            # Computed strictly AFTER rec._apply_flushed_ema_values() so zero extra GPU-CPU syncs occur.
            # Identically 0.0 off-equilibrium; activates strictly when both |ema_margin| and ema_push_res are deep in
            # equilibrium: (a) on critics, harmonizes settling across hidden matrices, m=1 readout, and 1D biases;
            # (b) on low-ema_fg non-stiff generators (fg_damp_raw > 0), restores equilibrium Polar-Then-Settle settling.
            critic_eq_gate = 0.0
            gen_eq_gate = 0.0
            if (
                (is_critic_opt or fg_damp_raw > 0.0)
                and rec is not None
                and s_therm >= 0.5
                and (not is_simp)
                and (not is_cond_fiber)
                and getattr(rec, "margin_initialized", False)
            ):
                eq_m = abs(float(getattr(rec, "ema_margin", 1.0)))
                eq_pr = float(getattr(rec, "ema_push_res", 1.0))
                if math.isfinite(eq_m) and math.isfinite(eq_pr):
                    eq_gate_val = (
                        _smoothstep01((_CRITIC_EQ_MARGIN_HI - eq_m) / _CRITIC_EQ_MARGIN_WIDTH)
                        * _smoothstep01((_CRITIC_EQ_PUSH_HI - eq_pr) / _CRITIC_EQ_PUSH_WIDTH)
                    )
                    if is_critic_opt:
                        critic_eq_gate = eq_gate_val
                    else:
                        gen_eq_gate = eq_gate_val
            critic_rel_eff = _REL_SMOOTH_CRITIC + _CRITIC_EQ_REL_BOOST * critic_eq_gate
            # Law 4.1 On-Manifold Dominance-Gated Spatial Critic Capacity Control (0 extra syncs, 0 B state):
            # Identically 0.0 on all non-spatial MLPs, narrow critics (max_spatial_m <= 48), and off-manifold steps;
            # preserves exact layer-to-layer step ratios across deep Conv2d stacks while curbing finite-sample memorization.
            critic_dom_gate = 0.0
            if (
                is_critic_opt
                and critic_spatial_cap > 0.0
                and rec is not None
                and s_therm > 0.0
                and (not is_simp)
                and getattr(rec, "margin_initialized", False)
            ):
                dom_m = float(getattr(rec, "ema_margin", 0.0))
                dom_pr = float(getattr(rec, "ema_push_res", 1.0))
                dom_pm = float(getattr(rec, "p_mem", 0.0))
                if math.isfinite(dom_m) and math.isfinite(dom_pr) and math.isfinite(dom_pm):
                    critic_dom_gate = (
                        critic_spatial_cap
                        * _smoothstep01((_CRITIC_DOM_PUSH_HI - dom_pr) / _CRITIC_DOM_PUSH_WIDTH)
                        * _smoothstep01((dom_m - _CRITIC_DOM_MARGIN_LO) / _CRITIC_DOM_MARGIN_WIDTH)
                        * _smoothstep01((dom_pm - _CRITIC_DOM_PMEM_LO) / _CRITIC_DOM_PMEM_WIDTH)
                    )
            critic_dom_head_mult = (
                float(max_spatial_cap_w) ** (-_CRITIC_DOM_MG_POW_DELTA * critic_dom_gate)
                if (is_critic_opt and is_cond_fiber and critic_dom_gate > 0.0 and max_spatial_cap_w > 1)
                else 1.0
            )
            critic_sv_floor = 1.0
            if is_critic_opt and critic_eq_gate > 0.0:
                sv_list_c: List[float] = []
                for it_f in fast_ready:
                    if it_f[0][11] and it_f[0][8] > 1.0:
                        sv_list_c.append(float(it_f[0][8]))
                for it_d in dense2d_ready:
                    if it_d[0][12] and it_d[0][8] > 1.0:
                        sv_list_c.append(float(it_d[0][8]))
                for it_s in slow_queue:
                    if it_s[9]:
                        p_sc = it_s[0]
                        if self._is_spatial_conv(p_sc):
                            polar_sc = (
                                self._cached_spatial_conv_polar_metrics(p_sc, is_critic=True)
                                if use_spatial_polar
                                else None
                            )
                            sv_sc = polar_sc[4] if polar_sc is not None else self._cached_conv_metrics(p_sc)[1]
                        elif self._is_batched_matrix_3d(p_sc):
                            sv_sc = self._batched_matrix_3d_metrics(p_sc)[4]
                        elif (not self._is_broadcast_vector(p_sc)) and p_sc.numel() > 1 and p_sc.ndim >= 2:
                            _, _, _, _, sv_sc = self._cached_dense_metrics(p_sc)
                        else:
                            sv_sc = 1.0
                        if sv_sc > 1.0:
                            sv_list_c.append(float(sv_sc))
                if sv_list_c:
                    sv_mean_c = sum(sv_list_c) / float(len(sv_list_c))
                    critic_sv_floor = 1.0 + critic_eq_gate * max(0.0, sv_mean_c - 1.0)

            # F1 + 3E-M1/3E-D2 batched H1 HBSM + Wiener SNR update (strictly <=131K layers, parity-gated):
            h1_batch_results: Dict[int, Tuple[torch.Tensor, torch.Tensor, bool]] = {}
            if h1_enabled:
                h1_upd_entries: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
                for item_f, g_norm_f, _, _, _ in fast_ready:
                    if item_f[19]:
                        p_h1_f = item_f[0]
                        rate_chk = item_f[3] * (gen_v4_mult_f if item_f[4] else (d_couple_f if item_f[11] else 1.0))
                        if rate_chk > 0.0:
                            gn_t = gpu_norm_map.get(id(p_h1_f))
                            if gn_t is None:
                                gn_t = item_f[1].new_full((), g_norm_f)
                            h1_upd_entries.append((p_h1_f, item_f[1], gn_t, self.state[p_h1_f]))
                for item_d, g_norm_d, _, _ in dense2d_ready:
                    if item_d[17]:
                        p_h1_d = item_d[0]
                        rate_chk = item_d[3] * (gen_v4_mult_f if item_d[4] else (d_couple_f if item_d[12] else 1.0))
                        if rate_chk > 0.0:
                            gn_t = gpu_norm_map.get(id(p_h1_d))
                            if gn_t is None:
                                gn_t = item_d[1].new_full((), g_norm_d)
                            h1_upd_entries.append((p_h1_d, item_d[1], gn_t, self.state[p_h1_d]))
                if h1_upd_entries:
                    dev_h1_u = h1_upd_entries[0][1].device
                    if all(e[1].device == dev_h1_u for e in h1_upd_entries):
                        h1_batch_results, _ = _h1_step_update_batch(
                            h1_upd_entries,
                            h1_g_max_map,
                            h1_m_f_map,
                            h1_m_n_map,
                            shock_reset=h1_shock_reset,
                            alpha_t=h1_alpha_t,
                        )

            # Zero-State, Zero-Copy Foreach Frobenius-MP Fast Path (Spatial Conv2d, Neural-G Critic D, 1D, m=1):
            d_step_sq_sum = 0.0
            d_step_n = 0
            h6_step_rms_valid = True
            fast_h1_queue: List[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor, bool, float, float, float, float, float, bool]] = []
            bn_retract_params: List[torch.Tensor] = []
            for (
                (
                    p, g, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                    s_base_p, factor, sv_denom_sqrt, stiff_gate, track_sec,
                    is_critic_role, aspect_factor, r_d, c_d, m_dim, s6_norm_idx,
                    conv_mg, conv_m_min, h1_elig_f,
                ),
                g_norm,
                peak_new,
                fast_new,
                spec32_r,
            ) in fast_ready:
                rate_p = (
                    lr_p_no_v4
                    * (gen_v4_mult_f if is_gen_v4 else (d_couple_f if is_critic_role else 1.0))
                )
                if rate_p <= 0.0:
                    continue
                if gen_eq_gate > 0.0 and is_gen_v4:
                    s_base_eff_f = float(self.smoothing * (1.0 - max(stiff_gate, fg_damp_raw * (1.0 - gen_eq_gate))))
                else:
                    s_base_eff_f = s_base_p
                sv_s_eff = max(sv_denom_sqrt, critic_sv_floor) if is_critic_role else sv_denom_sqrt
                if s_base_eff_f > 0.0:
                    rel_mult = critic_rel_eff if is_critic_role else _REL_SMOOTH_GEN
                    ref_p = s_ref_f if s_ref_f > 0.0 else (peak_new * sv_denom_sqrt)
                    s_eff = min((rel_mult * s_base_eff_f) * ref_p, _REL_SMOOTH_MAX * peak_new)
                else:
                    s_eff = 0.0
                factor_eff = (
                    factor * (float(conv_mg) ** (-_CRITIC_DOM_MG_POW_DELTA * critic_dom_gate))
                    if (is_critic_role and conv_mg > 1 and critic_dom_gate > 0.0)
                    else (
                        factor * critic_dom_head_mult
                        if (is_critic_role and conv_mg == 0 and critic_dom_head_mult < 1.0 and p.ndim >= 2)
                        else factor
                    )
                )
                if spec32_r > 1.0:
                    factor_eff = factor_eff * _critic_frob_equil_mult(
                        spec32_r, m_dim, float(self._critic_flip_gain), float(self._ema_flip_cos)
                    )
                if is_critic_role and ro_flip_gain < 1.0 and self._is_contracting_critic_readout(p):
                    factor_eff = factor_eff * ro_flip_gain
                h1_run_f = bool(h1_elig_f)
                if h1_run_f:
                    h1_res = h1_batch_results.get(id(p))
                    if h1_res is not None:
                        u_dir_f, chi_f_t, u_mod_f = h1_res
                    else:
                        g_max_f = h1_g_max_map.get(id(p), g.abs().amax())
                        g_norm_t = g.new_full((), g_norm)
                        ok_t = g_norm_t > 1e-38
                        u_dir_f, chi_f_t, u_mod_f = _h1_step_update(
                            self.state[p],
                            p,
                            g,
                            g_max_f,
                            g_norm_t,
                            ok_t,
                            ok_t,
                            shock_reset=h1_shock_reset,
                            alpha_t=h1_alpha_t,
                        )
                    fast_h1_queue.append(
                        (p, g, g_norm, u_dir_f, chi_f_t, u_mod_f, s_eff, fast_new, peak_new, sv_s_eff, rate_p * factor_eff, track_sec)
                    )
                    self.fast_path_updates += 1
                    if track_sec:
                        fast_coh_count += 1
                        d_step_sq_sum += (rate_p * factor_eff) ** 2
                        d_step_n += 1
                    continue

                denom = math.hypot(g_norm, s_eff * sv_s_eff) if s_eff > 0.0 else g_norm
                if denom <= 1e-30:
                    continue
                if is_gen_v4 and b1_sb > 0.0 and p.numel() > 1:
                    st_sb = self.state[p]
                    u_cur_f = g * (1.0 / g_norm)
                    sb_buf_f = st_sb.get("sb_m")
                    if not isinstance(sb_buf_f, torch.Tensor) or sb_buf_f.shape != p.shape or sb_buf_f.dtype != torch.float32:
                        sb_buf_f = u_cur_f.detach().clone()
                        st_sb["sb_m"] = sb_buf_f
                    else:
                        if sb_buf_f.device != g.device:
                            sb_buf_f = sb_buf_f.to(device=g.device, dtype=torch.float32)
                            st_sb["sb_m"] = sb_buf_f
                        sb_buf_f.mul_(b1_sb).add_(u_cur_f, alpha=1.0 - b1_sb)
                    u_nrm_f = sb_buf_f.norm().clamp_min(1e-12)
                    step_mag_f = (rate_p * factor_eff) * (g_norm / denom)
                    delta_sb_f = sb_buf_f * (-step_mag_f / u_nrm_f)
                    p.add_(delta_sb_f)
                    self.fast_path_updates += 1
                    if track_sec:
                        applied_deltas.append((p, delta_sb_f))
                        fast_coh_count += 1
                        d_step_sq_sum += (rate_p * factor_eff) ** 2
                        d_step_n += 1
                    continue
                alpha_i = -(rate_p * factor_eff) / denom
                p.add_(g, alpha=alpha_i)
                if (
                    is_critic_role
                    and bool(critic_bn_weight_ids)
                    and p.ndim == 1
                    and p.numel() >= 2
                    and id(p) in critic_bn_weight_ids
                ):
                    bn_retract_params.append(p)
                self.fast_path_updates += 1
                if s6_norm_idx >= 0:
                    w_norm_before = all_norm_vals[n_fast + n_dense2d + s6_norm_idx]
                    step_bound = abs(alpha_i) * g_norm
                    tau_eff = _CRITIC_SCHATTEN6_TAU * aspect_factor
                    st_s6_f = self.state[p]
                    if math.isfinite(w_norm_before) and (w_norm_before + step_bound) <= tau_eff:
                        self.s6_skipped_deadband += 1
                        if st_s6_f.get("s6_sig_ub", 0.0) > 0.0:
                            st_s6_f["s6_sig_ub"] = min(w_norm_before + step_bound, float(st_s6_f["s6_sig_ub"]) + step_bound)
                    elif (
                        self._h3_pe
                        and (s6_norm_idx in s6_power_sigmas)
                        and (s6_power_sigmas[s6_norm_idx] + step_bound) <= _S6_POWER_DEADBAND_MULT * tau_eff
                    ):
                        self.s6_skipped_deadband += 1
                        self.s6_skipped_power_iter += 1
                        st_s6_f["s6_sig_ub"] = float(s6_power_sigmas[s6_norm_idx]) + step_bound
                    else:
                        if self._h3_pe and "s6_v" not in st_s6_f:
                            w_m_s6 = p.detach().reshape(r_d, c_d)
                            st_s6_f["s6_v"] = _s6_power_init(w_m_s6.T if r_d > c_d else w_m_s6)
                        if "s6_sig_ub" in st_s6_f:
                            st_s6_f["s6_sig_ub"] = 0.0
                        _enqueue_s6(pending_s6, p, r_d, c_d, aspect_factor, g.new_full((), rate_p * s_therm))
                if track_sec:
                    fast_secant_deltas.append((p, alpha_i))
                    fast_coh_count += 1
                    d_step_sq_sum += (rate_p * factor_eff) ** 2
                    d_step_n += 1

            # Flush batched fast_ready H1 updates via _foreach_* (0 CUDA H2D syncs — async full kernels only!):
            if bn_retract_params:
                _retract_bn_weights_unit_rms_batch(bn_retract_params)

            if fast_h1_queue:
                dev_fh = fast_h1_queue[0][0].device
                if all(item[0].device == dev_fh for item in fast_h1_queue):
                    p_fh = [it[0] for it in fast_h1_queue]
                    g_fh = [it[1] for it in fast_h1_queue]
                    u_fh = [it[3] for it in fast_h1_queue]
                    u_mod_any = any(it[5] for it in fast_h1_queue)
                    if u_mod_any and self.direction_blend:
                        grd_idx = [i for i, it in enumerate(fast_h1_queue) if it[5] and (id(it[0]) not in protected_param_ids)]
                        if grd_idx:
                            prods_fh = torch._foreach_mul([g_fh[i] for i in grd_idx], [u_fh[i] for i in grd_idx])
                            dots_fh = torch.stack([t.sum() for t in prods_fh])
                            ok_dots = (dots_fh > 0.0).unbind(0)
                            for k_i, ok_d in zip(grd_idx, ok_dots):
                                u_fh[k_i] = torch.where(ok_d, u_fh[k_i], g_fh[k_i])
                    if u_mod_any:
                        u_norm_fh = torch.stack(torch._foreach_norm(u_fh))
                    else:
                        u_norm_fh = torch.stack(
                            [gpu_norm_map.get(id(it[0]), it[1].new_full((), it[2])) for it in fast_h1_queue]
                        )
                    neg_rf_fh = _pack_scalar_vec([-float(it[10]) for it in fast_h1_queue], u_norm_fh)
                    if h4_wiener_scale > 0.0:
                        # P3F-6 + P3G-5: Pre-multiply sv_s_eff in Python & collapse identical float vectors (0 CUDA syncs!).
                        chi_fh = torch.stack([it[4] for it in fast_h1_queue])
                        s_sv_fh = _pack_scalar_vec([float(it[6] * it[9]) for it in fast_h1_queue], u_norm_fh)
                        wf_sv_fh = _pack_scalar_vec(
                            [float(h4_wiener_scale * it[7] * it[9]) for it in fast_h1_queue], u_norm_fh
                        )
                        cap_sv_fh = _pack_scalar_vec(
                            [float(_REL_SMOOTH_MAX * it[8] * it[9]) for it in fast_h1_queue], u_norm_fh
                        )
                        s_raw_fh = (1.0 - chi_fh).mul_(wf_sv_fh).add_(s_sv_fh)
                        s_eff_sv = (
                            s_raw_fh.clamp_max_(cap_sv_fh)
                            if isinstance(cap_sv_fh, float)
                            else torch.minimum(s_raw_fh, cap_sv_fh)
                        )
                        denom_fh = torch.hypot(u_norm_fh, s_eff_sv).clamp_min(1e-30)
                    elif any(it[6] > 0.0 for it in fast_h1_queue):
                        s_sv_fh = _pack_scalar_vec([float(it[6] * it[9]) for it in fast_h1_queue], u_norm_fh)
                        s_sv_t = u_norm_fh.new_full((len(fast_h1_queue),), s_sv_fh) if isinstance(s_sv_fh, float) else s_sv_fh
                        denom_fh = torch.hypot(u_norm_fh, s_sv_t).clamp_min(1e-30)
                    else:
                        denom_fh = u_norm_fh.clamp_min(1e-30)
                    scale_fh = neg_rf_fh / denom_fh
                    deltas_fh = list(torch._foreach_mul(u_fh, scale_fh.unbind(0)))
                    torch._foreach_add_(p_fh, deltas_fh)
                    for it, d_fh in zip(fast_h1_queue, deltas_fh):
                        if it[11]:
                            applied_deltas.append((it[0], d_fh))
                else:
                    for p, g, g_norm, u_dir_f, chi_f_t, u_mod_f, s_eff, fast_new, peak_new, sv_s_eff, rf_val, track_sec in fast_h1_queue:
                        if u_mod_f and self.direction_blend and (id(p) not in protected_param_ids):
                            dot_gu_f = (g * u_dir_f).sum()
                            u_dir_f = torch.where(dot_gu_f > 0.0, u_dir_f, g)
                        u_norm_t = u_dir_f.norm() if u_mod_f else g.new_full((), g_norm)
                        if h4_wiener_scale > 0.0:
                            s_eff_f_t = torch.minimum(
                                g.new_full((), s_eff) + (h4_wiener_scale * fast_new) * (1.0 - chi_f_t),
                                g.new_full((), _REL_SMOOTH_MAX * peak_new),
                            )
                            denom_t = torch.hypot(u_norm_t, s_eff_f_t * sv_s_eff).clamp_min(1e-30)
                        elif s_eff > 0.0:
                            denom_t = torch.hypot(u_norm_t, g.new_full((), s_eff * sv_s_eff)).clamp_min(1e-30)
                        else:
                            denom_t = u_norm_t.clamp_min(1e-30)
                        delta_f = (u_dir_f * (-rf_val / denom_t)).to(p.dtype)
                        p.add_(delta_f)
                        if track_sec:
                            applied_deltas.append((p, delta_f))

            # 1b. Non-stiff Generator, Spatial-Conv & Deep-Critic 2D Matrices (min(r, c) >= 2 -> batched Polar Express / NS):
            for (
                (
                    p, g, step_t, lr_p_no_v4, is_gen_v4, b2_eff,
                    s_base_p, factor, sv_denom_sqrt, track_sec, r_d, c_d,
                    is_critic_polar, s6_norm_idx, is_spatial_conv_polar, conv_mg_d, s6_scale_d,
                    h1_elig_d,
                ),
                g_norm,
                peak_new,
                fast_new,
            ) in dense2d_ready:
                rate_p = lr_p_no_v4 * (gen_v4_mult_f if is_gen_v4 else (d_couple_f if is_critic_polar else 1.0))
                if rate_p <= 0.0:
                    continue
                if gen_eq_gate > 0.0 and is_gen_v4:
                    s_base_eff_d = float(self.smoothing * (1.0 - fg_damp_raw * (1.0 - gen_eq_gate)))
                else:
                    s_base_eff_d = s_base_p
                has_s = s_base_eff_d > 0.0
                if has_s:
                    if is_critic_polar:
                        s_eff = min((critic_rel_eff * s_base_eff_d) * peak_new, _REL_SMOOTH_MAX * peak_new)
                    else:
                        ref_d = s_ref_f if s_ref_f > 0.0 else (peak_new * sv_denom_sqrt)
                        s_eff = min((_REL_SMOOTH_GEN * s_base_eff_d) * ref_d, _REL_SMOOTH_MAX * peak_new)
                else:
                    s_eff = 0.0
                factor_eff = (
                    factor * (float(conv_mg_d) ** (-_CRITIC_DOM_MG_POW_DELTA * critic_dom_gate))
                    if (is_critic_polar and is_spatial_conv_polar and conv_mg_d > 1 and critic_dom_gate > 0.0)
                    else (
                        factor * critic_dom_head_mult
                        if (is_critic_polar and (not is_spatial_conv_polar) and critic_dom_head_mult < 1.0 and p.ndim >= 2)
                        else factor
                    )
                )
                g_input = g
                s_eff_val: float | torch.Tensor = s_eff
                h1_guard_d = False
                u_mod_d = False
                h1_run_d = bool(h1_elig_d)
                if h1_run_d:
                    h1_res_d = h1_batch_results.get(id(p))
                    if h1_res_d is not None:
                        u_dir_d, chi_d_t, u_mod_d = h1_res_d
                    else:
                        g_max_d = h1_g_max_map.get(id(p), g.abs().amax())
                        g_norm_d_t = g.new_full((), g_norm)
                        ok_d_t = g_norm_d_t > 1e-38
                        u_dir_d, chi_d_t, u_mod_d = _h1_step_update(
                            self.state[p],
                            p,
                            g,
                            g_max_d,
                            g_norm_d_t,
                            ok_d_t,
                            ok_d_t,
                            shock_reset=h1_shock_reset,
                            alpha_t=h1_alpha_t,
                        )
                    g_input = u_dir_d
                    h1_guard_d = bool(self.direction_blend and u_mod_d and (id(p) not in protected_param_ids))
                    if h4_wiener_scale > 0.0:
                        s_eff_val = (1.0 - chi_d_t).mul_(h4_wiener_scale * fast_new).add_(s_eff).clamp_max_(
                            _REL_SMOOTH_MAX * peak_new
                        )
                        has_s = True
                elif is_gen_v4 and b1_sb > 0.0 and p.numel() > 1:
                    st_sb_d = self.state[p]
                    u_cur_d = g * (1.0 / g_norm)
                    sb_buf_d = st_sb_d.get("sb_m")
                    if not isinstance(sb_buf_d, torch.Tensor) or sb_buf_d.shape != p.shape or sb_buf_d.dtype != torch.float32:
                        sb_buf_d = u_cur_d.detach().clone()
                        st_sb_d["sb_m"] = sb_buf_d
                    else:
                        if sb_buf_d.device != g.device:
                            sb_buf_d = sb_buf_d.to(device=g.device, dtype=torch.float32)
                            st_sb_d["sb_m"] = sb_buf_d
                        sb_buf_d.mul_(b1_sb).add_(u_cur_d, alpha=1.0 - b1_sb)
                    u_nrm_d = sb_buf_d.norm().clamp_min(1e-12)
                    g_input = sb_buf_d * (g_norm / u_nrm_d)
                    u_mod_d = True
                mat = g_input.reshape(r_d, c_d)
                needs_t = r_d > c_d
                mat_canon = mat.T if needs_t else mat
                pre_frob_d = None if u_mod_d else gpu_norm_map.get(id(p))
                if track_sec:
                    fast_coh_count += 1
                    d_step_sq_sum += (rate_p * factor_eff) ** 2
                    d_step_n += 1
                if self._h3_pe and is_spatial_conv_polar:
                    post_settle_d = True
                    pe_mode_d = "spatial"
                else:
                    # 3H-1 (H3CLEAN): Non-spatial 2D & 1x1-Conv use exact fused 5-step Quintic NS ("legacy").
                    post_settle_d = bool((is_critic_polar and (not is_spatial_conv_polar)) or use_deep_gen_polar)
                    pe_mode_d = "legacy"
                m_key = (int(mat_canon.shape[0]), int(mat_canon.shape[1]), has_s, post_settle_d, pe_mode_d)
                pending_dense.setdefault(m_key, []).append(
                    (p, mat_canon, -rate_p * factor_eff, s_eff_val, track_sec, needs_t, h1_guard_d, pre_frob_d)
                )
                if s6_norm_idx >= 0:
                    w_norm_before = all_norm_vals[n_fast + n_dense2d + s6_norm_idx]
                    step_bound_frob = 1.15 * rate_p * factor_eff * sv_denom_sqrt
                    step_bound_op = 1.15 * rate_p * factor_eff
                    tau_eff_d = _CRITIC_SCHATTEN6_TAU * s6_scale_d
                    st_s6_d = self.state[p]
                    step_ub_d = step_bound_op
                    if critic_pre_bn_conv_ids and id(p) in critic_pre_bn_conv_ids:
                        # Rigorous Weyl bound across Frobenius-norm preservation: sigma_1(renorm(W+d)) <= renorm_fac * (sigma_1(W) + ||d||_2)
                        if math.isfinite(w_norm_before) and w_norm_before > 2.0 * step_bound_frob:
                            renorm_fac = w_norm_before / (w_norm_before - step_bound_frob)
                        else:
                            renorm_fac = 2.0
                        sig_cur_d = float(s6_power_sigmas.get(s6_norm_idx, st_s6_d.get("s6_sig_ub", 0.0)))
                        step_ub_d = sig_cur_d * (renorm_fac - 1.0) + renorm_fac * step_bound_op
                    if math.isfinite(w_norm_before) and (w_norm_before + step_bound_frob) <= tau_eff_d:
                        self.s6_skipped_deadband += 1
                        if st_s6_d.get("s6_sig_ub", 0.0) > 0.0:
                            st_s6_d["s6_sig_ub"] = min(w_norm_before + step_bound_frob, float(st_s6_d["s6_sig_ub"]) + step_ub_d)
                    elif (
                        self._h3_pe
                        and (s6_norm_idx in s6_power_sigmas)
                        and (s6_power_sigmas[s6_norm_idx] + step_ub_d) <= _S6_POWER_DEADBAND_MULT * tau_eff_d
                    ):
                        self.s6_skipped_deadband += 1
                        self.s6_skipped_power_iter += 1
                        st_s6_d["s6_sig_ub"] = float(s6_power_sigmas[s6_norm_idx]) + step_ub_d
                    else:
                        if self._h3_pe and "s6_v" not in st_s6_d:
                            w_m_s6 = p.detach().reshape(r_d, c_d)
                            st_s6_d["s6_v"] = _s6_power_init(w_m_s6.T if r_d > c_d else w_m_s6)
                        if "s6_sig_ub" in st_s6_d:
                            st_s6_d["s6_sig_ub"] = 0.0
                        _enqueue_s6(pending_s6, p, r_d, c_d, s6_scale_d, g.new_full((), rate_p * s_therm))

            # 1c. P3G-1 Host-Float Fast Path for 1-Element Scalar Bias (1 ATen op vs 135, 0 extra syncs, 50-decade exact!):
            for it_sf in scalar_fast_queue:
                (
                    p_sf, g_sf, step_t_sf, lr_p_sf, is_gen_v4_sf, b1_sf, b2_sf,
                    s_base_sf, stiff_sf, is_critic_sf, track_sec_sf, is_sb_sf, sb_w_sf,
                ) = it_sf
                sf_pack = scalar_fast_packed.get(id(p_sf))
                if opt_mean_f <= 0.0 or sf_pack is None or (is_gen_v4_sf and gen_v4_mult_f is None):
                    slow_queue.append((*it_sf[:11], False))
                    continue
                g_val_sf, st_tens_sf = sf_pack
                st_sf = self.state[p_sf]
                if "peak_rms" in st_sf:
                    peak_prev_sf = st_tens_sf["peak_rms"] if "peak_rms" in st_tens_sf else float(st_sf["peak_rms"].item())
                    del st_sf["peak_rms"]
                else:
                    peak_prev_sf = float(st_sf.get("peak_rms_val", 0.0))
                if "fast_rms" in st_sf:
                    fast_prev_sf = st_tens_sf["fast_rms"] if "fast_rms" in st_tens_sf else float(st_sf["fast_rms"].item())
                    del st_sf["fast_rms"]
                else:
                    fast_prev_sf = float(st_sf.get("fast_rms_val", peak_prev_sf))
                if "m_unit" in st_sf:
                    m_u_prev_sf = st_tens_sf["m_unit"] if "m_unit" in st_tens_sf else float(st_sf["m_unit"].reshape(()).item())
                    del st_sf["m_unit"]
                else:
                    m_u_prev_sf = float(st_sf.get("m_unit_val", 0.0))
                if "m_scale" in st_sf:
                    m_sc_prev_sf = st_tens_sf["m_scale"] if "m_scale" in st_tens_sf else float(st_sf["m_scale"].item())
                    del st_sf["m_scale"]
                else:
                    m_sc_prev_sf = float(st_sf.get("m_scale_val", 0.0))
                if "v_rms" in st_sf:
                    v_u_prev_sf = st_tens_sf["v_rms"] if "v_rms" in st_tens_sf else float(st_sf["v_rms"].reshape(()).item())
                    del st_sf["v_rms"]
                else:
                    v_u_prev_sf = float(st_sf.get("v_rms_val", 0.0))
                if "v_scale" in st_sf:
                    v_sc_prev_sf = st_tens_sf["v_scale"] if "v_scale" in st_tens_sf else float(st_sf["v_scale"].item())
                    del st_sf["v_scale"]
                else:
                    v_sc_prev_sf = float(st_sf.get("v_scale_val", 0.0))

                factor_sf = 1.0 / math.sqrt(float(sb_w_sf))
                if is_critic_sf and is_sb_sf and ro_flip_gain < 1.0:
                    factor_sf *= max(_CRITIC_RO_BIAS_GAIN_FLOOR, ro_flip_gain)
                finite_sf = math.isfinite(g_val_sf)
                gf_safe_sf = g_val_sf if finite_sf else 0.0
                g_max_sf = abs(gf_safe_sf)
                g_active_sf = finite_sf and (g_max_sf > 1e-38)
                cur_sv_sf = g_max_sf if g_active_sf else 0.0
                valid_env_sf = finite_sf and math.isfinite(cur_sv_sf)
                cur_safe_sf = cur_sv_sf if valid_env_sf else 0.0
                if fast_prev_sf > 1e-38:
                    lo_sf = fast_prev_sf * _FAST_RATIO_LO
                    hi_sf = fast_prev_sf * _FAST_RATIO_HI
                    fast_cand_sf = lo_sf if cur_safe_sf < lo_sf else (hi_sf if cur_safe_sf > hi_sf else cur_safe_sf)
                else:
                    fast_cand_sf = cur_safe_sf
                fast_new_sf = fast_cand_sf if (valid_env_sf and math.isfinite(fast_cand_sf)) else fast_prev_sf
                p_eff_sf = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * relax_gate) if relax_gate > 0.0 else p_dec
                peak_dec_sf = peak_prev_sf * p_eff_sf
                if off_gate_d > 0.0:
                    floor_off_sf = _SPIKE_LOCK_RATIO * fast_new_sf
                    if peak_prev_sf > floor_off_sf:
                        p_off_sf = min(p_dec, 1.0 - (1.0 - _NONSTAT_PEAK_DECAY) * off_gate_d)
                        peak_off_sf = max(peak_prev_sf * p_off_sf, floor_off_sf)
                        if peak_off_sf < peak_dec_sf:
                            peak_dec_sf = peak_off_sf
                peak_cand_sf = max(peak_dec_sf, fast_new_sf) if peak_prev_sf > 1e-38 else fast_new_sf
                peak_new_sf = peak_cand_sf if (valid_env_sf and math.isfinite(peak_cand_sf)) else peak_prev_sf
                st_sf["peak_rms_val"] = peak_new_sf
                st_sf["fast_rms_val"] = fast_new_sf

                s_base_eff_sf = (
                    float(self.smoothing * (1.0 - max(stiff_sf, fg_damp_raw * (1.0 - gen_eq_gate))))
                    if (gen_eq_gate > 0.0 and is_gen_v4_sf)
                    else s_base_sf
                )
                has_smooth_sf = s_base_eff_sf > 0.0
                if has_smooth_sf:
                    rel_mult_sf = critic_rel_eff if is_critic_sf else _REL_SMOOTH_GEN
                    if is_critic_sf and is_sb_sf and has_spatial_critic_conv:
                        s_eff_sf = min((rel_mult_sf * s_base_eff_sf) * peak_new_sf, _REL_SMOOTH_MAX * peak_new_sf)
                    else:
                        ref_sf = s_ref_f if s_ref_f > 0.0 else peak_new_sf
                        s_eff_sf = min((rel_mult_sf * s_base_eff_sf) * ref_sf, _REL_SMOOTH_MAX * peak_new_sf)
                else:
                    s_eff_sf = 0.0
                sv_smooth_sf = max(1.0, critic_sv_floor) if is_critic_sf else 1.0

                b1_use_sf = max(b1_sf, 0.80)
                sc_sf = max(m_sc_prev_sf, v_sc_prev_sf, g_max_sf, 1e-38)
                m_res_sf = m_u_prev_sf * (m_sc_prev_sf / sc_sf)
                v_res_sf = v_u_prev_sf * (v_sc_prev_sf / sc_sf)
                g_sc_sf = gf_safe_sf / sc_sf
                if finite_sf:
                    m_next_sf = b1_use_sf * m_res_sf + (1.0 - b1_use_sf) * g_sc_sf
                    v_next_sf = math.sqrt(b2_sf * v_res_sf * v_res_sf + (1.0 - b2_sf) * g_sc_sf * g_sc_sf)
                else:
                    m_next_sf = m_res_sf
                    v_next_sf = v_res_sf
                new_m_sc_sf = abs(m_next_sf)
                if new_m_sc_sf > 1e-38:
                    st_sf["m_unit_val"] = _f32(m_next_sf / new_m_sc_sf)
                    st_sf["m_scale_val"] = _f32(new_m_sc_sf * sc_sf)
                else:
                    st_sf["m_unit_val"] = 0.0
                    st_sf["m_scale_val"] = 0.0
                new_v_sc_sf = abs(v_next_sf)
                if new_v_sc_sf > 1e-38:
                    st_sf["v_rms_val"] = _f32(v_next_sf / new_v_sc_sf)
                    st_sf["v_scale_val"] = _f32(new_v_sc_sf * sc_sf)
                else:
                    st_sf["v_rms_val"] = 0.0
                    st_sf["v_scale_val"] = 0.0

                m_hat_sf = m_next_sf / max(1.0 - (b1_use_sf ** step_t_sf), 1e-8)
                v_hat_sf = v_next_sf / max(math.sqrt(1.0 - (b2_sf ** step_t_sf)), 1e-8)
                m_norm_sf = abs(m_hat_sf)
                v_norm_sf = abs(v_hat_sf)
                if g_active_sf and v_norm_sf > 1e-30 and m_norm_sf > 1e-30:
                    raw_coh_sf = min(1.0, max(0.0, m_norm_sf / max(v_norm_sf, 1e-30)))
                else:
                    raw_coh_sf = 0.0
                if is_sb_sf and not (is_critic_sf and has_spatial_critic_conv):
                    coh_sf = min(1.0, max(_SCALAR_BIAS_COH_FLOOR, raw_coh_sf))
                else:
                    coh_sf = raw_coh_sf

                rate_sf = lr_p_sf * (
                    float(gen_v4_mult_f) if is_gen_v4_sf else (d_couple_f if is_critic_sf else 1.0)
                )
                if rate_sf <= 0.0:
                    continue
                if track_sec_sf:
                    d_step_sq_sum += (rate_sf * factor_sf) ** 2
                    d_step_n += 1
                    coh_vals.append(p_sf.new_full((), coh_sf))
                s_sc_sf = (s_eff_sf * sv_smooth_sf) / max(sc_sf, 1e-38)
                denom_sf = max(math.hypot(m_norm_sf, s_sc_sf), 1e-30) if has_smooth_sf else max(m_norm_sf, 1e-30)
                unit_sf = (m_hat_sf / denom_sf) if (g_active_sf and m_norm_sf > 1e-30) else 0.0
                delta_sf = unit_sf * ((-rate_sf * factor_sf) * coh_sf)
                if delta_sf != 0.0:
                    p_sf.add_(delta_sf)
                if track_sec_sf:
                    applied_deltas.append((p_sf, p_sf.new_full(p_sf.shape, delta_sf)))

            # 2. Zero-Sync Slow Path (stiff 2D NS on G, scalar 1D, extreme scales <1e-18 / >1e18 / NaN / non-FP32):
            slow_s_ref_t: Optional[torch.Tensor] = None
            slow_g_ref_t: Optional[torch.Tensor] = None
            slow_peaks_pre: List[Optional[torch.Tensor]] = [None] * len(slow_queue)
            slow_fasts_pre: List[Optional[torch.Tensor]] = [None] * len(slow_queue)
            if slow_queue and opt_mean_f <= 0.0:
                pf_slow: List[torch.Tensor] = []
                pf_slow_nonscalar: List[torch.Tensor] = []
                for idx_s, s_item in enumerate(slow_queue):
                    p_s, g_s = s_item[0], s_item[1]
                    if self._is_batched_matrix_3d(p_s):
                        e_cnt_s = int(p_s.shape[0])
                        gf_s = g_s.float()
                        fin_se = torch.isfinite(gf_s).all(dim=(1, 2), keepdim=True)
                        gfs_safe = torch.where(fin_se, gf_s, torch.zeros_like(gf_s))
                        gm_se = gfs_safe.abs().amax(dim=(1, 2), keepdim=True)
                        ga_se = fin_se & (gm_se > 1e-38)
                        sc_se = torch.where(ga_se, gm_se, torch.ones_like(gm_se))
                        gu_se = torch.where(ga_se, gfs_safe / sc_se, torch.zeros_like(gfs_safe))
                        gn_se = gu_se.flatten(1).norm(dim=1).view(e_cnt_s, 1, 1) * sc_se
                        pf_val_s = gn_se.mean()
                        pf_slow.append(pf_val_s)
                        pf_slow_nonscalar.append(pf_val_s)
                        continue
                    st_s = self.state[p_s]
                    gf_s = g_s.float()
                    fin_s = torch.isfinite(gf_s).all()
                    gfs_safe = torch.where(fin_s, gf_s, torch.zeros_like(gf_s))
                    gm_s = gfs_safe.abs().amax()
                    ga_s = fin_s & (gm_s > 1e-38)
                    sc_s = torch.where(ga_s, gm_s, torch.ones_like(gm_s))
                    gu_s = torch.where(ga_s, gfs_safe / sc_s, torch.zeros_like(gfs_safe))
                    if self._is_spatial_conv(p_s):
                        polar_s = (
                            self._cached_spatial_conv_polar_metrics(p_s, is_critic=bool(s_item[9]))
                            if use_spatial_polar
                            else None
                        )
                        sv_s = polar_s[4] if polar_s is not None else self._cached_conv_metrics(p_s)[1]
                    elif (not self._is_broadcast_vector(p_s)) and p_s.numel() > 1 and p_s.ndim >= 2:
                        _, _, _, _, sv_s = self._cached_dense_metrics(p_s)
                    else:
                        sv_s = 1.0
                    csv_s = (gu_s.norm() * sc_s) / sv_s
                    if "peak_rms" not in st_s:
                        init_pk_s = float(st_s.pop("peak_rms_val", 0.0))
                        st_s["peak_rms"] = gfs_safe.new_full((), init_pk_s)
                        if "fast_rms" not in st_s:
                            init_fk_s = float(st_s.pop("fast_rms_val", init_pk_s))
                            st_s["fast_rms"] = gfs_safe.new_full((), init_fk_s)
                    else:
                        st_s.pop("peak_rms_val", None)
                        if "fast_rms" not in st_s:
                            if "fast_rms_val" in st_s:
                                st_s["fast_rms"] = gfs_safe.new_full((), float(st_s.pop("fast_rms_val")))
                            else:
                                st_s["fast_rms"] = st_s["peak_rms"].clone()
                        else:
                            st_s.pop("fast_rms_val", None)
                    pk_s, fk_s = _update_scale_envelope_t(
                        st_s["peak_rms"], st_s["fast_rms"], csv_s, fin_s & torch.isfinite(csv_s), p_dec,
                        relax_gate, off_gate_d,
                    )
                    st_s["peak_rms"].copy_(pk_s)
                    st_s["fast_rms"].copy_(fk_s)
                    slow_peaks_pre[idx_s] = pk_s
                    slow_fasts_pre[idx_s] = fk_s
                    pf_val_s = pk_s * sv_s
                    pf_slow.append(pf_val_s)
                    if p_s.numel() > 1:
                        pf_slow_nonscalar.append(pf_val_s)
                pf_slow_ref = pf_slow_nonscalar if pf_slow_nonscalar else pf_slow
                if pf_slow_ref:
                    slow_opt_mean_t = _scale_safe_mean_tensors(pf_slow_ref)
                    if not is_critic_opt:
                        self._g_peak_ref = 0.0
                        self._g_peak_ref_t = slow_opt_mean_t.detach().clone()
                        if rec is not None:
                            rec._v22_g_peak_ref = 0.0
                            rec._v22_g_peak_ref_t = self._g_peak_ref_t
                        slow_s_ref_t = slow_opt_mean_t
                    else:
                        if g_pub_t_rec is not None:
                            g_pub_d = g_pub_t_rec.to(device=slow_opt_mean_t.device, dtype=slow_opt_mean_t.dtype)
                            slow_s_ref_t = torch.maximum(slow_opt_mean_t, g_pub_d)
                            self._g_peak_ref = 0.0
                            self._g_peak_ref_t = g_pub_d.detach().clone()
                        elif g_pub_f > 0.0:
                            slow_s_ref_t = torch.maximum(slow_opt_mean_t, slow_opt_mean_t.new_full((), g_pub_f))
                        else:
                            slow_s_ref_t = slow_opt_mean_t
                    slow_g_ref_t = _REL_SMOOTH_PRIOR_REF * slow_s_ref_t

            for idx_s, (
                p, g, step_t, lr_p_no_v4, is_gen_v4, b1_eff, b2_eff,
                s_base_p, stiff_gate, is_critic_role, track_sec, h1_elig_s,
            ) in enumerate(slow_queue):
                if is_gen_v4 and gen_v4_mult_f is None and gen_v4_mult_t is not None:
                    rate_val: float | torch.Tensor = lr_p_no_v4 * gen_v4_mult_t
                    rate_pos = lr_p_no_v4 > 0.0
                    if track_sec:
                        h6_step_rms_valid = False
                else:
                    rate_val = lr_p_no_v4 * (gen_v4_mult_f if is_gen_v4 else (d_couple_f if is_critic_role else 1.0))
                    rate_pos = float(rate_val) > 0.0
                    if track_sec and rate_pos:
                        if p.numel() == 1:
                            _, sw_s = self._resolve_scalar_geometry(p)
                            fac_s = 1.0 / math.sqrt(float(sw_s))
                        elif self._is_spatial_conv(p):
                            pm_s = (
                                self._cached_spatial_conv_polar_metrics(p, is_critic=is_critic_role)
                                if use_spatial_polar
                                else None
                            )
                            fac_s = pm_s[3] if pm_s is not None else self._cached_conv_metrics(p)[0]
                        elif self._is_batched_matrix_3d(p):
                            fac_s = self._batched_matrix_3d_metrics(p)[3]
                        elif (not self._is_broadcast_vector(p)) and p.ndim >= 2:
                            fac_s = self._cached_dense_metrics(p)[3]
                        else:
                            fac_s = 1.0
                        d_step_sq_sum += (float(rate_val) * fac_s) ** 2
                        d_step_n += 1
                s_base_eff_s = (
                    float(self.smoothing * (1.0 - max(stiff_gate, fg_damp_raw * (1.0 - gen_eq_gate))))
                    if (gen_eq_gate > 0.0 and is_gen_v4)
                    else s_base_p
                )
                h1_run_s = bool(h1_elig_s)
                self._apply_slow_param_zerosync(
                    p,
                    g,
                    step_t=step_t,
                    rate_p=rate_val,
                    rate_positive=rate_pos,
                    b1_eff=b1_eff,
                    b2_eff=b2_eff,
                    s_base=s_base_eff_s,
                    peak_precomputed=slow_peaks_pre[idx_s],
                    fast_precomputed=slow_fasts_pre[idx_s],
                    scale_ref_f=s_ref_f,
                    scale_ref_t=slow_s_ref_t,
                    s_therm=s_therm,
                    p_dec=p_dec,
                    relax_gate=relax_gate,
                    off_gate=off_gate_d,
                    stiff_gate=stiff_gate,
                    is_critic_role=is_critic_role,
                    deep_critic_polar=(is_critic_role and use_deep_critic_polar),
                    deep_gen_polar=((not is_critic_role) and use_deep_gen_polar),
                    has_spatial_critic_conv=(is_critic_role and has_spatial_critic_conv),
                    critic_rel_mult=critic_rel_eff,
                    critic_sv_floor=critic_sv_floor,
                    critic_dom_gate=critic_dom_gate,
                    critic_dom_head_mult=critic_dom_head_mult,
                    is_critic_bn_weight=(
                        is_critic_role
                        and bool(critic_bn_weight_ids)
                        and p.ndim == 1
                        and p.numel() >= 2
                        and id(p) in critic_bn_weight_ids
                    ),
                    critic_ro_flip_gain=ro_flip_gain,
                    lr_base_p=lr_p_no_v4,
                    track_secant=track_sec,
                    coh_vals=coh_vals,
                    applied_deltas=applied_deltas,
                    pending_dense=pending_dense,
                    pending_s6=pending_s6,
                    h1_eligible=h1_run_s,
                    h1_shock_reset=h1_shock_reset,
                    h1_alpha_t=h1_alpha_t,
                    h4_wiener_scale=h4_wiener_scale if h1_run_s else 0.0,
                    h1_nonascent_guard=bool(self.direction_blend and h1_run_s and (id(p) not in protected_param_ids)),
                    use_spatial_polar=use_spatial_polar,
                    sb_b1=(b1_sb if (is_gen_v4 and b1_eff == 0.0 and stiff_gate == 0.0 and (not h1_run_s)) else 0.0),
                )

            # 2b. Zero-sync scale-homogeneous Prior updates sharing the optimizer G_ref (strictly shock-gated relaxation):
            for p_pr, g_pr, st_pr, base_lr_pr, b1_pr, s_base_pr, sampled_req_pr in prior_queue:
                self._apply_prior_param(
                    p_pr,
                    g_pr,
                    st=st_pr,
                    base_lr_prior=base_lr_pr,
                    b1_eff=b1_pr,
                    s_base_prior=s_base_pr,
                    g_ref_f=g_ref_f,
                    g_ref_t=slow_g_ref_t,
                    p_dec=p_dec,
                    relax_gate=shock_gate,
                    off_gate=off_gate_d,
                    sampled_req=sampled_req_pr,
                )

            # R3.2 + R3.3: Evaluate H6 skip & output-space arc BEFORE _flush_pending_dense (-48.8 MiB peak alloc when skipping!):
            has_secant_work = bool(
                fast_secant_deltas
                or applied_deltas
                or any(b_item[4] for bucket in pending_dense.values() for b_item in bucket)
            )
            probe_cache = None
            submod_probes_snap: Optional[List[List[Any]]] = None
            xfake_grad_box_snap: Optional[List[Optional[torch.Tensor]]] = None
            xfake_meta_snap: Optional[Tuple[int, int, torch.Tensor]] = None
            use_h6_secant = bool(h6_active and (not is_cond_fiber))
            h6_skip = False
            d_step_rms = 0.0
            if gen_probe_active and has_secant_work:
                probe_cache = getattr(rec, "_g_probe_cache", None)
                rec._g_probe_cache = None
                if probe_cache is None and has_submod_probe:
                    submod_probes_snap = list(getattr(rec, "_g_submod_probes", ()))
                    xfake_grad_box_snap = getattr(rec, "_g_xfake_grad_box", None)
                    xfake_meta_snap = getattr(rec, "_g_xfake_meta", None)
                    use_h6_secant = False
                if probe_cache is not None:
                    g_mod_p, _, _, y_pre_cached_p = probe_cache
                    d_step_rms = (
                        math.sqrt(d_step_sq_sum / float(d_step_n))
                        if (h6_step_rms_valid and d_step_n > 0)
                        else 0.0
                    )
                    if use_h6_secant:
                        out_dim_p = max(1, int(y_pre_cached_p[0].numel()))
                        data_scale_p = float(getattr(rec, "ema_data_scale", 1.0))
                        coord_scale_p = max(1e-12, data_scale_p / math.sqrt(float(out_dim_p)))
                        push_res_p = float(getattr(rec, "ema_push_res", 0.0))
                        delta_g_max_p = (0.045 + 0.16 * min(1.5, push_res_p)) * step_scale
                        if (not is_simp) and push_res_p > 0.18 and s_therm > 0.10:
                            delta_g_min_p = 0.012 * _smoothstep01((push_res_p - 0.18) / 0.25) * step_scale
                        else:
                            delta_g_min_p = 0.0
                        delta_pred = (
                            (float(self._ema_pullback_L) * d_step_rms) / coord_scale_p
                            if (self._ema_pullback_L > 0.0 and d_step_rms > 0.0)
                            else float("inf")
                        )
                        arc_step = (
                            min(delta_pred, delta_g_max_p)
                            if (math.isfinite(delta_pred) and delta_pred > 0.0)
                            else delta_g_max_p
                        )
                        self._g_probe_arc = float(self._g_probe_arc) + arc_step
                        arc_lim = min(0.04 if adabb_mult > 2.0 else 0.12, 0.70 * delta_g_max_p)
                        h6_skip = bool(
                            s_therm >= 0.5
                            and self._ema_pullback_L > 0.0
                            and d_step_rms > 0.0
                            and math.isfinite(delta_pred)
                            and delta_pred >= 1.35 * delta_g_min_p
                            and delta_pred <= 0.65 * delta_g_max_p
                            and self._g_probe_arc < arc_lim
                            and shock_gate == 0.0
                            and stiff_gate_raw == 0.0
                            and e_c1_h6 > -0.20
                            and (not getattr(g_mod_p, "_unified_v22_needs_eval_pre", False))
                        )
                    if h6_skip:
                        applied_deltas.clear()

            # 3. Batched Polar Express (2026) + S8 / GramPE3 (or legacy 5-step Quintic NS) with reused pre-BN norms:
            preserve_norm_map: Dict[int, torch.Tensor] = {}
            if critic_pre_bn_conv_ids and norms and s6_norm_params:
                for idx_s6_p, p_s6_n in enumerate(s6_norm_params):
                    if id(p_s6_n) in critic_pre_bn_conv_ids:
                        preserve_norm_map[id(p_s6_n)] = norms[n_fast + n_dense2d + idx_s6_p]
            self._flush_pending_dense(
                pending_dense,
                applied_deltas=None if h6_skip else applied_deltas,
                count_critic_ns=is_critic_opt,
                preserve_norm_ids=critic_pre_bn_conv_ids,
                preserve_norm_map=preserve_norm_map,
                gpu_norm_map=gpu_norm_map,
                det_frob_blend=(0.0 if is_critic_opt else cond_det_g),
            )

            # 4. Law 4 Generator-Only Event-Triggered C^1 Secant Trust Band with Verified Backtracking (0 critic probes!):
            alpha_gain = 1.0
            probe_ran = False
            free_ratio = 1.0
            step_active_probe = False
            pre_gain_f = 1.0
            if gen_probe_active and has_secant_work:
                if probe_cache is not None:
                    g_mod, p_args, p_kwargs, y_pre_cached = probe_cache
                    if h6_skip:
                        self.h6_probes_skipped += 1
                    else:
                        y_pre = (
                            y_pre_eval_override
                            if (y_pre_eval_override is not None and y_pre_eval_override.shape == y_pre_cached.shape)
                            else y_pre_cached
                        )
                        y_post = (
                            _eval_probe_forward_fast(g_mod, p_args, p_kwargs, rec, self._gen_is_deterministic_cache)
                            if self._h6_event
                            else _eval_probe_forward(g_mod, p_args, p_kwargs, rec)
                        )
                        if y_post is not None and y_post.shape == y_pre.shape:
                            probe_ran = True
                            out_dim = max(1, int(y_pre[0].numel()))
                            delta_rms_t = (y_post - y_pre).square().mean().sqrt().double()
                            y_pre_rms_t = y_pre.square().mean().sqrt().double()
                            y_post_rms_t = y_post.square().mean().sqrt().double()
                            total_coh_n = fast_coh_count + len(coh_vals)
                            if coh_vals:
                                slow_coh_sum_t = torch.stack(coh_vals).sum().double()
                                mean_coh_t = (float(fast_coh_count) + slow_coh_sum_t) / float(max(1, total_coh_n))
                            else:
                                mean_coh_t = delta_rms_t.new_full((), 1.0)
                            has_pg_t = isinstance(pre_gain_applied, torch.Tensor)
                            ema_keys, ema_tens = (
                                rec._take_pending_ema_tensors()
                                if hasattr(rec, "_take_pending_ema_tensors")
                                else ([], [])
                            )
                            batch_g: List[torch.Tensor] = [delta_rms_t, mean_coh_t, y_pre_rms_t, y_post_rms_t]
                            if has_pg_t:
                                batch_g.append(pre_gain_applied.to(device=delta_rms_t.device, dtype=torch.float64))
                            can_pack_ema = bool(ema_tens) and all(t.device == delta_rms_t.device for t in ema_tens)
                            if can_pack_ema:
                                batch_g.extend(ema_tens)
                            vals_g = torch.stack(batch_g).tolist()
                            delta_rms = float(vals_g[0])
                            mean_coh = float(vals_g[1])
                            y_pre_rms = float(vals_g[2])
                            y_post_rms = float(vals_g[3])
                            off_g = 4
                            if has_pg_t:
                                pre_gain_f = float(vals_g[off_g])
                                off_g += 1
                            else:
                                pre_gain_f = float(pre_gain_applied)
                            if can_pack_ema:
                                rec._apply_flushed_ema_values(ema_keys, vals_g[off_g:])
                            data_scale = float(getattr(rec, "ema_data_scale", 1.0))
                            coord_scale = max(1e-12, data_scale / math.sqrt(float(out_dim)))
                            # Contracting-aware scale reference (degree-0): allow oversized G to contract exponentially
                            # after a downward target-scale shock without relaxing bounds on expanding/oscillating moves.
                            if math.isfinite(y_pre_rms) and math.isfinite(y_post_rms) and y_pre_rms > coord_scale and y_post_rms < y_pre_rms:
                                contract_frac = min(1.0, (y_pre_rms - y_post_rms) / max(1e-12, delta_rms))
                                trust_scale = coord_scale + contract_frac * (y_pre_rms - coord_scale)
                            else:
                                trust_scale = coord_scale
                            delta_rel = delta_rms / trust_scale
                            push_res = float(getattr(rec, "ema_push_res", 0.0))
                            delta_g_max = (0.045 + 0.16 * min(1.5, push_res)) * step_scale
                            if is_cond_fiber:
                                # Condition-aware direct secant trust band: unconditional push_res can vanish while
                                # conditional fiber mismatch (t1c_cond_ema, pure host float, 0 GPU syncs) is still
                                # large; cap strictly at 1.35x unconditional base band on stochastic fibers (Exp 5,
                                # cond_det_g == 0) while smoothly tracking true dg_cond on proven deterministic edits.
                                cema_dg = float(getattr(rec, "t1c_cond_ema", 0.0))
                                if math.isfinite(cema_dg) and 0.85 * cema_dg > push_res:
                                    base_dg_u = 0.045 + 0.16 * min(1.5, push_res)
                                    dg_cond = (0.045 + 0.16 * min(1.5, 0.85 * cema_dg)) * step_scale
                                    dg_cond_eff = (1.0 - cond_det_g) * min(1.35 * base_dg_u, dg_cond) + cond_det_g * dg_cond
                                    delta_g_max = max(delta_g_max, dg_cond_eff)
                            if (not is_simp) and (not is_cond_fiber) and push_res > 0.18 and s_therm > 0.10:
                                off_gate_p = _smoothstep01((push_res - 0.18) / 0.25)
                                delta_g_min = 0.012 * off_gate_p * step_scale
                            else:
                                delta_g_min = 0.0
                            alpha_cap_max = 1.0 if is_cond_fiber else 48.0
                            alpha_target = _band_scale(delta_rel, delta_g_min, delta_g_max, alpha_max=alpha_cap_max)
                            coh_eff = max(0.05, mean_coh)
                            if math.isfinite(delta_rel) and delta_rel > 1e-12:
                                free_ratio = (delta_g_max / delta_rel) * pre_gain_f * coh_eff
                            step_active_probe = math.isfinite(delta_rel) and delta_rel >= max(
                                1e-5, 0.012 * pre_gain_f * coh_eff
                            )

                            if use_h6_secant:
                                if d_step_rms > 1e-12 and math.isfinite(delta_rms) and delta_rms > 0.0:
                                    l_inst = delta_rms / max(d_step_rms, 1e-12)
                                    if math.isfinite(l_inst):
                                        if self._ema_pullback_L <= 0.0:
                                            self._ema_pullback_L = float(l_inst)
                                        else:
                                            self._ema_pullback_L = float(0.75 * self._ema_pullback_L + 0.25 * l_inst)
                                self._g_probe_arc = 0.0

                            # Verified iterative backtracking when contracting strongly (<0.80) or amplifying (>1.0):
                            alpha_cur = 1.0
                            if alpha_target != 1.0:
                                adj = alpha_target - alpha_cur
                                for p_i, alpha_i in fast_secant_deltas:
                                    if p_i.grad is not None:
                                        p_i.add_(p_i.grad, alpha=adj * alpha_i)
                                if applied_deltas:
                                    if (
                                        len(applied_deltas) >= 2
                                        and all(
                                            p_i.device == applied_deltas[0][0].device
                                            and p_i.dtype == d_i.dtype
                                            for p_i, d_i in applied_deltas
                                        )
                                    ):
                                        torch._foreach_add_(
                                            [p_i for p_i, _ in applied_deltas],
                                            [d_i for _, d_i in applied_deltas],
                                            alpha=adj,
                                        )
                                    else:
                                        for p_i, d_i in applied_deltas:
                                            p_i.add_(d_i, alpha=adj)
                                alpha_cur = alpha_target
                                if alpha_target < 0.80 or alpha_target > 1.0:
                                    for _ in range(4):
                                        y_chk = (
                                            _eval_probe_forward_fast(g_mod, p_args, p_kwargs, rec, self._gen_is_deterministic_cache)
                                            if self._h6_event
                                            else _eval_probe_forward(g_mod, p_args, p_kwargs, rec)
                                        )
                                        if y_chk is None or y_chk.shape != y_pre.shape:
                                            break
                                        chk_d_rms, chk_y_rms = torch.stack(
                                            (
                                                (y_chk - y_pre).square().mean().sqrt().double(),
                                                y_chk.square().mean().sqrt().double(),
                                            )
                                        ).tolist()
                                        if math.isfinite(y_pre_rms) and math.isfinite(chk_y_rms) and y_pre_rms > coord_scale and chk_y_rms < y_pre_rms:
                                            c_fr = min(1.0, (y_pre_rms - chk_y_rms) / max(1e-12, float(chk_d_rms)))
                                            chk_sc = coord_scale + c_fr * (y_pre_rms - coord_scale)
                                        else:
                                            chk_sc = coord_scale
                                        delta_chk = float(chk_d_rms) / chk_sc
                                        if not math.isfinite(delta_chk):
                                            alpha_next = max(1e-4, alpha_cur * 0.25)
                                        elif delta_g_max > 0.0 and delta_chk > 1.05 * delta_g_max:
                                            shrink = min(0.85, (0.95 * delta_g_max) / delta_chk)
                                            alpha_next = max(1e-4, alpha_cur * shrink)
                                        else:
                                            break
                                        if abs(alpha_next - alpha_cur) <= 1e-9:
                                            break
                                        adj_bt = alpha_next - alpha_cur
                                        for p_i, alpha_i in fast_secant_deltas:
                                            if p_i.grad is not None:
                                                p_i.add_(p_i.grad, alpha=adj_bt * alpha_i)
                                        if applied_deltas:
                                            if (
                                                len(applied_deltas) >= 2
                                                and all(
                                                    p_i.device == applied_deltas[0][0].device
                                                    and p_i.dtype == d_i.dtype
                                                    for p_i, d_i in applied_deltas
                                                )
                                            ):
                                                torch._foreach_add_(
                                                    [p_i for p_i, _ in applied_deltas],
                                                    [d_i for _, d_i in applied_deltas],
                                                    alpha=adj_bt,
                                                )
                                            else:
                                                for p_i, d_i in applied_deltas:
                                                    p_i.add_(d_i, alpha=adj_bt)
                                        alpha_cur = alpha_next
                            alpha_gain = alpha_cur

                            # R3.1: Update symmetric two-sided H6 predictive gain strictly from verified probe headroom:
                            if use_h6_secant:
                                unit_delta = (
                                    max(delta_rel / max(pre_gain_f, 1e-6), 1e-6)
                                    if math.isfinite(delta_rel)
                                    else float("inf")
                                )
                                if (
                                    alpha_gain < 1.0
                                    or shock_gate > 0.0
                                    or stiff_gate_raw > 0.0
                                    or s_therm < 0.5
                                    or push_res <= 0.18
                                    or (not math.isfinite(delta_rel))
                                    or delta_rel <= 0.0
                                    or (delta_g_max > 0.0 and delta_rel > 0.55 * delta_g_max)
                                ):
                                    self._h6_adabb_boost = 1.0
                                elif alpha_gain > 1.05 and e_c1_h6 > -0.20:
                                    b_cap_max = min(16.0, (0.35 * delta_g_max) / unit_delta) if delta_g_max > 0.0 else 16.0
                                    b_band = (1.60 * delta_g_min) / unit_delta if delta_g_min > 0.0 else 1.0
                                    b_verified = pre_gain_f * alpha_gain
                                    b_safe = min(b_cap_max, max(b_verified, min(b_band, 2.0 * b_verified)))
                                    self._h6_adabb_boost = min(
                                        16.0,
                                        max(1.0, 0.5 * float(self._h6_adabb_boost) + 0.5 * b_safe),
                                    )
                                elif delta_g_min > 0.0 and delta_rel < 1.50 * delta_g_min and e_c1_h6 > -0.20:
                                    b_cap_max = min(16.0, (0.35 * delta_g_max) / unit_delta) if delta_g_max > 0.0 else 16.0
                                    b_band = min(b_cap_max, (1.60 * delta_g_min) / unit_delta)
                                    self._h6_adabb_boost = min(
                                        16.0,
                                        max(1.0, 0.5 * float(self._h6_adabb_boost) + 0.5 * b_band),
                                    )
                                elif (
                                    push_res > 0.25
                                    and h1_g_pot > 0.5
                                    and delta_rel >= delta_g_min
                                    and delta_rel < 0.45 * delta_g_max
                                    and float(self._h6_adabb_boost) <= 1.50 + 1e-6
                                ):
                                    b_ramp = _smoothstep01((push_res - 0.25) / 0.15) * _smoothstep01((h1_g_pot - 0.5) / 0.3)
                                    b_raw = min(1.50, (0.70 * delta_g_max) / unit_delta)
                                    b_target = 1.0 + b_ramp * max(0.0, b_raw - 1.0)
                                    self._h6_adabb_boost = min(
                                        1.50,
                                        max(1.0, 0.5 * float(self._h6_adabb_boost) + 0.5 * b_target),
                                    )
                                elif delta_g_min > 0.0 and unit_delta < 1.35 * delta_g_min and e_c1_h6 > -0.20:
                                    b_cap_max = min(16.0, (0.35 * delta_g_max) / unit_delta) if delta_g_max > 0.0 else 16.0
                                    self._h6_adabb_boost = max(1.0, min(float(self._h6_adabb_boost), b_cap_max))
                                else:
                                    self._h6_adabb_boost = max(1.0, 0.5 * (float(self._h6_adabb_boost) + 1.0))
                elif submod_probes_snap and xfake_grad_box_snap is not None and xfake_meta_snap is not None:
                    g_xf = xfake_grad_box_snap[0]
                    if isinstance(g_xf, torch.Tensor) and g_xf.numel() > 0:
                        b_xf, out_dim_s, y_pre_rms_s_t = xfake_meta_snap
                        xf_dev = g_xf.device
                        dir_sum_t = g_xf.new_zeros((), dtype=torch.float64)
                        perp_sum_t = g_xf.new_zeros((), dtype=torch.float64)
                        valid_sub_cnt_t = g_xf.new_zeros((), dtype=torch.float64)
                        n_replayed = 0
                        for sub_entry in submod_probes_snap:
                            sub_mod, x_in_k, y_pre_k, b_p_k, b_full_k, grad_box_k = sub_entry
                            g_h_k = grad_box_k[0]
                            if not isinstance(g_h_k, torch.Tensor) or g_h_k.shape != y_pre_k.shape:
                                continue
                            if b_full_k == b_xf and b_p_k <= b_xf:
                                g_xf_k = g_xf[:b_p_k]
                                denom_elems = max(1, int(b_p_k) * int(out_dim_s))
                            elif b_p_k == b_full_k:
                                g_xf_k = g_xf
                                denom_elems = max(1, int(b_xf) * int(out_dim_s))
                            else:
                                continue
                            first_sub_p = next(sub_mod.parameters(), None)
                            x_in_eval = (
                                x_in_k.to(dtype=first_sub_p.dtype)
                                if (
                                    first_sub_p is not None
                                    and first_sub_p.is_floating_point()
                                    and x_in_k.dtype != first_sub_p.dtype
                                )
                                else x_in_k
                            )
                            y_post_k = _eval_probe_forward(sub_mod, (x_in_eval,), {}, rec)
                            if y_post_k is None or y_post_k.shape != y_pre_k.shape:
                                continue
                            g_xf_nrm = g_xf_k.double().norm()
                            dh_k = (
                                y_post_k.to(device=xf_dev, dtype=torch.float64)
                                - y_pre_k.to(device=xf_dev, dtype=torch.float64)
                            )
                            g_h_d = g_h_k.to(device=xf_dev, dtype=torch.float64)
                            inv_root_elems = 1.0 / math.sqrt(float(denom_elems))
                            safe_g_xf = g_xf_nrm.clamp_min(1e-30)
                            valid_g = (
                                torch.isfinite(g_xf_nrm)
                                & (g_xf_nrm > 1e-30)
                                & torch.isfinite(dh_k).all()
                                & torch.isfinite(g_h_d).all()
                            )
                            d_dir_k = torch.where(
                                valid_g,
                                ((g_h_d * dh_k).sum() / safe_g_xf) * inv_root_elems,
                                dir_sum_t.new_zeros(()),
                            )
                            d_nrm_k = torch.where(
                                valid_g,
                                ((g_h_d.norm() / safe_g_xf) * dh_k.norm()) * inv_root_elems,
                                perp_sum_t.new_zeros(()),
                            )
                            dir_sum_t = dir_sum_t + d_dir_k
                            # Exact triangle bound for chained submodules (identical for K=1, avoids sqrt(K) under-estimation):
                            perp_sum_t = perp_sum_t + (d_nrm_k * d_nrm_k - d_dir_k * d_dir_k).clamp_min(0.0).sqrt()
                            valid_sub_cnt_t = valid_sub_cnt_t + valid_g.to(dtype=torch.float64)
                            n_replayed += 1
                        if n_replayed > 0:
                            delta_rms_t = (dir_sum_t * dir_sum_t + perp_sum_t * perp_sum_t).clamp_min(0.0).sqrt()
                            total_coh_n = fast_coh_count + len(coh_vals)
                            if coh_vals:
                                slow_coh_sum_t = torch.stack(coh_vals).sum().double()
                                mean_coh_t = (float(fast_coh_count) + slow_coh_sum_t) / float(max(1, total_coh_n))
                            else:
                                mean_coh_t = delta_rms_t.new_full((), 1.0)
                            has_pg_t = isinstance(pre_gain_applied, torch.Tensor)
                            ema_keys, ema_tens = (
                                rec._take_pending_ema_tensors()
                                if hasattr(rec, "_take_pending_ema_tensors")
                                else ([], [])
                            )
                            batch_s: List[torch.Tensor] = [
                                delta_rms_t,
                                mean_coh_t,
                                valid_sub_cnt_t,
                                y_pre_rms_s_t.to(device=xf_dev, dtype=torch.float64),
                            ]
                            if has_pg_t:
                                batch_s.append(pre_gain_applied.to(device=xf_dev, dtype=torch.float64))
                            can_pack_ema = bool(ema_tens) and all(t.device == xf_dev for t in ema_tens)
                            if can_pack_ema:
                                batch_s.extend(ema_tens)
                            vals_s = torch.stack(batch_s).tolist()
                            delta_rms = float(vals_s[0])
                            mean_coh = float(vals_s[1])
                            valid_sub_cnt = float(vals_s[2])
                            off_s = 4
                            if has_pg_t:
                                pre_gain_f = float(vals_s[off_s])
                                off_s += 1
                            else:
                                pre_gain_f = float(pre_gain_applied)
                            if can_pack_ema:
                                rec._apply_flushed_ema_values(ema_keys, vals_s[off_s:])
                            if valid_sub_cnt > 0.5 and math.isfinite(delta_rms):
                                probe_ran = True
                                data_scale = float(getattr(rec, "ema_data_scale", 1.0))
                                coord_scale = max(1e-12, data_scale / math.sqrt(float(max(1, out_dim_s))))
                                delta_rel = delta_rms / coord_scale
                                push_res = float(getattr(rec, "ema_push_res", 0.0))
                                delta_g_max = (0.045 + 0.16 * min(1.5, push_res)) * step_scale
                                alpha_target = _band_scale(delta_rel, 0.0, delta_g_max, alpha_max=1.0)
                                coh_eff = max(0.05, mean_coh)
                                if math.isfinite(delta_rel) and delta_rel > 1e-12:
                                    free_ratio = (delta_g_max / delta_rel) * pre_gain_f * coh_eff
                                step_active_probe = math.isfinite(delta_rel) and delta_rel >= max(
                                    1e-5, 0.012 * pre_gain_f * coh_eff
                                )
                                if alpha_target < 1.0:
                                    adj = alpha_target - 1.0
                                    for p_i, alpha_i in fast_secant_deltas:
                                        if p_i.grad is not None:
                                            p_i.add_(p_i.grad, alpha=adj * alpha_i)
                                    if applied_deltas:
                                        if (
                                            len(applied_deltas) >= 2
                                            and all(
                                                p_i.device == applied_deltas[0][0].device
                                                and p_i.dtype == d_i.dtype
                                                for p_i, d_i in applied_deltas
                                            )
                                        ):
                                            torch._foreach_add_(
                                                [p_i for p_i, _ in applied_deltas],
                                                [d_i for _, d_i in applied_deltas],
                                                alpha=adj,
                                            )
                                        else:
                                            for p_i, d_i in applied_deltas:
                                                p_i.add_(d_i, alpha=adj)
                                alpha_gain = alpha_target
                if probe_ran:
                    ds_drop_post = max(1e-4, min(1.0, float(self._ds_drop)))
                    fg_floor = max(1e-4, _GEN_FG_FLOOR * ds_drop_post)
                    if alpha_gain < 1.0 and (stiff_gate_raw == 0.0 or free_ratio <= self._ema_func_gain):
                        raw_fg = pre_gain_f * alpha_gain
                        if stiff_gate_raw > 0.0 and s_therm >= 0.5:
                            raw_fg = min(raw_fg, free_ratio)
                        if s_therm < 0.5:
                            raw_fg = min(raw_fg, float(self._ema_func_gain))
                        target_fg = max(fg_floor, min(1.0, raw_fg))
                        self._ema_func_gain = float(0.70 * self._ema_func_gain + 0.30 * target_fg)
                    elif stiff_gate_raw > 0.0 and s_therm >= 0.5 and free_ratio < self._ema_func_gain:
                        target_fg = max(fg_floor, min(1.0, free_ratio))
                        self._ema_func_gain = float(0.70 * self._ema_func_gain + 0.30 * target_fg)
                    elif (
                        s_therm >= 0.5
                        and gen_eq_gate == 0.0
                        and float(self._ema_flip_cos) > -0.45
                        and step_active_probe
                        and free_ratio > _GEN_FG_REC_HEADROOM * self._ema_func_gain
                    ):
                        target_fg = max(fg_floor, min(1.0, _GEN_FG_REC_MARGIN * free_ratio))
                        if target_fg > self._ema_func_gain:
                            rec_beta = 0.90 if shock_gate > 0.5 else _GEN_FG_REC_BETA
                            self._ema_func_gain = float(rec_beta * self._ema_func_gain + (1.0 - rec_beta) * target_fg)
                if rec is not None:
                    g_stiff_post = self.current_stiff_gate()
                    ds_drop_post = max(1e-4, min(1.0, float(self._ds_drop)))
                    ema_fg_rel_post = min(1.0, self._ema_func_gain / ds_drop_post)
                    rec._g_func_gain = float((1.0 - g_stiff_post) * ema_fg_rel_post + g_stiff_post)
            elif rec is not None and not is_critic_opt:
                rec._g_probe_cache = None

            # 4b. Zero-state, zero-SVD exact-deadband batched Schatten-6 spectral ceiling on 2D / 1x1 Conv2d critic weights:
            for bucket_s6 in pending_s6.values():
                w_list = []
                r_list = []
                for p_i, r_i, c_i, fac_i, needs_t, s6r_i in bucket_s6:
                    w_norm_m = p_i.float().reshape(r_i, c_i) / fac_i
                    w_list.append(w_norm_m.T if needs_t else w_norm_m)
                    r_list.append(s6r_i)
                s6_batch = _schatten6_spectral_decay_batched(
                    torch.stack(w_list, dim=0),
                    torch.stack(r_list, dim=0),
                )
                for idx_b, (p_i, _, _, fac_i, needs_t, _) in enumerate(bucket_s6):
                    disp_s6 = s6_batch[idx_b] * fac_i
                    if needs_t:
                        disp_s6 = disp_s6.T
                    p_i.add_(disp_s6.reshape_as(p_i).to(p_i.dtype))

            # 5. Strictly Zero-pinv Analytic Non-Ascent Projection (algebraic K=1 fast path + branchless GPU K=1 + full K>=2):
            if self.direction_blend and self._protected_single_exact and self._protected is None:
                # True single-objective K=1 descent step (betas[0]==0, no aux backward):
                # <g, -Polar/Frob(g)> <= 0 identically -> 0 clones, 0 FP64, 0 syncs!
                self._cg_stats_raw["steps"] = int(self._cg_stats_raw["steps"]) + 1
            elif self.direction_blend and originals is not None and self._protected is not None and all_params is not None:
                normals = self._protected.double()
                if int(normals.shape[0]) == 1:
                    if need_prot_k1_finite and not prot_k1_finite_checked:
                        prot_k1_finite_ok = bool(torch.isfinite(self._protected).all().item())
                    if not prot_k1_finite_ok:
                        for p, old in zip(all_params, originals):
                            p.copy_(old)
                        raise ValueError("nonfinite direction_blend protected gradient")
                    # Zero-sync branchless GPU K=1 analytic projection: d - (max(0, n0@d) / ||n0||^2) * n0
                    if all_params:
                        displacement = torch.cat([d.reshape(-1) for d in torch._foreach_sub(all_params, originals)])
                        disp64 = displacement.double()
                        n0 = normals[0]
                        dot_t = (n0 * disp64).sum()
                        n0_sq_t = (n0 * n0).sum()
                        has_conflict_t = (dot_t > 0.0) & (n0_sq_t > 0.0)
                        alpha_p_t = torch.where(
                            has_conflict_t,
                            dot_t / n0_sq_t.clamp_min(1e-300),
                            dot_t.new_zeros(()),
                        )
                        dir_cast = (disp64 - alpha_p_t * n0).to(dtype=displacement.dtype)
                        offset = 0
                        for p, old in zip(all_params, originals):
                            size = p.numel()
                            cand = old + dir_cast[offset : offset + size].view_as(p)
                            p.copy_(torch.where(has_conflict_t, cand, p))
                            offset += size
                        applied64 = torch.cat([d.reshape(-1) for d in torch._foreach_sub(all_params, originals)]).double()
                        after_t = torch.where(has_conflict_t, (n0 * applied64).sum(), dot_t)
                        projected_t = has_conflict_t & (applied64 != disp64).any()
                        disp_nrm_t = disp64.norm()
                        app_nrm_t = applied64.norm()
                        ratio_t = torch.where(
                            has_conflict_t & (disp_nrm_t > 0.0),
                            app_nrm_t / disp_nrm_t.clamp_min(1e-30),
                            dot_t.new_zeros(()),
                        )
                        c_f = has_conflict_t.to(dtype=torch.float64)
                        p_f = projected_t.to(dtype=torch.float64)
                        pend = self._pending_k1_cg
                        if pend is None:
                            self._pending_k1_cg = {
                                "steps": 1,
                                "projected_steps": p_f,
                                "conflict_steps": c_f,
                                "blended_steps": c_f,
                                "max_before": dot_t,
                                "max_after": after_t,
                                # Continue the FP64 sum in step order. Adding a
                                # subtotal at flush would make the last bits depend
                                # on when state_dict() or a stats property was read.
                                "ratio_sum": ratio_t + float(self._db_stats_raw["retained_norm_ratio_sum"]),
                                "max_ratio": ratio_t,
                            }
                        else:
                            pend["steps"] += 1
                            pend["projected_steps"] = pend["projected_steps"] + p_f
                            pend["conflict_steps"] = pend["conflict_steps"] + c_f
                            pend["blended_steps"] = pend["blended_steps"] + c_f
                            pend["max_before"] = torch.maximum(pend["max_before"], dot_t)
                            pend["max_after"] = torch.maximum(pend["max_after"], after_t)
                            pend["ratio_sum"] = pend["ratio_sum"] + ratio_t
                            pend["max_ratio"] = torch.maximum(pend["max_ratio"], ratio_t)
                    else:
                        self._cg_stats_raw["steps"] = int(self._cg_stats_raw["steps"]) + 1
                else:
                    self._flush_pending_k1_cg()
                    displacement = torch.cat([d.reshape(-1) for d in torch._foreach_sub(all_params, originals)]) if all_params else normals.new_empty(0)
                    disp64 = displacement.double()
                    before = normals @ disp64
                    stats = self._cg_stats_raw
                    blend = self._db_stats_raw
                    projected = False
                    before_max = float(before.max().item()) if before.numel() > 0 else float("-inf")
                    if before.numel() > 0 and not math.isfinite(before_max):
                        for p, old in zip(all_params, originals):
                            p.copy_(old)
                        raise ValueError("nonfinite direction_blend protected gradient")
                    has_conflict = before_max > 0.0
                    if has_conflict:
                        blend["conflict_steps"] += 1
                        a_nrm = normals.norm(dim=1)
                        a_unit = normals[a_nrm > 0] / a_nrm[a_nrm > 0, None]
                        possible = int(a_unit.shape[0]) == 0 or float(a_unit.mean(dim=0).norm().item()) > 1e-12
                        direction = (
                            zero_pinv_project_nonascent(displacement, normals)
                            if possible
                            else torch.zeros_like(displacement)
                        )
                        blend["blended_steps" if possible else "pareto_stalls"] += 1
                        offset = 0
                        for p, old in zip(all_params, originals):
                            size = p.numel()
                            p.copy_(old + direction[offset : offset + size].view_as(p) if possible else old)
                            offset += size
                        applied64 = (
                            torch.cat([(p - old).reshape(-1) for p, old in zip(all_params, originals)]).double()
                            if possible
                            else torch.zeros_like(disp64)
                        )
                        projected = not torch.equal(applied64, disp64)
                        disp_nrm_v, app_nrm_v, after_max_v = torch.stack(
                            (disp64.norm(), applied64.norm(), (normals @ applied64).max())
                        ).tolist()
                        disp_nrm = float(disp_nrm_v)
                        ratio = float(app_nrm_v) / disp_nrm if disp_nrm > 0.0 else 0.0
                        blend["retained_norm_ratio_sum"] += ratio
                        blend["max_retained_norm_ratio"] = max(blend["max_retained_norm_ratio"], ratio)
                        after_max = float(after_max_v)
                    else:
                        after_max = before_max
                    stats["steps"] += 1
                    stats["projected_steps"] += int(projected)
                    stats["max_derivative_before"] = max(stats["max_derivative_before"], before_max)
                    stats["max_derivative_after"] = max(stats["max_derivative_after"], after_max)

            # 5b. Law 4.1/4.2 Covariant Scale Gauge Transport strictly on confirmed downward target-scale shifts
            # (zero identically on all stationary tasks & 1-step spikes): transports G weights/biases homothetically
            # (W_l <- r^(1/L) W_l, b_l <- r^(l/L) b_l) and critic 1D hyperplanes (b_D <- r b_D) without cancellation.
            if cov_down_gate > 0.0 and cov_r_step < 1.0:
                if not is_critic_opt:
                    n_mat = max(
                        1,
                        sum(
                            1
                            for grp_g in self.param_groups
                            if self._player(grp_g["role"]) == "generator"
                            for p_g in grp_g["params"]
                            if p_g.ndim >= 2
                        ),
                    )
                    m_idx = 0
                    for grp_g in self.param_groups:
                        if self._player(grp_g["role"]) != "generator":
                            continue
                        for p_g in grp_g["params"]:
                            if p_g.ndim >= 2:
                                m_idx += 1
                                p_g.mul_(cov_r_step ** (cov_down_gate / float(n_mat)))
                            elif p_g.ndim == 1:
                                p_g.mul_(cov_r_step ** (cov_down_gate * float(max(1, m_idx)) / float(n_mat)))
                else:
                    b_scale = cov_r_step ** cov_down_gate
                    for grp_d in self.param_groups:
                        if self._player(grp_d["role"]) != "critic":
                            continue
                        for p_d in grp_d["params"]:
                            if p_d.ndim == 1 and id(p_d) not in critic_bn_weight_ids:
                                p_d.mul_(b_scale)

            self.last_step_gain = float(alpha_gain)
            self.last_probe_consumed = bool(probe_ran)
            if probe_ran:
                self.probe_consumptions += 1
        finally:
            if rec is not None and not is_critic_opt:
                rec._g_root_in_flight = False
                if hasattr(rec, "_g_submod_probes") and rec._g_submod_probes:
                    rec._g_submod_probes.clear()
                rec._g_xfake_grad_box = None
                rec._g_xfake_meta = None
                rec._g_xfake_tensor_ref = None
            self.abort_pending()

        if hasattr(self, "record") and self.record is not None:
            self.record.record_step(self)
        return loss

    def state_dict(self) -> Dict[str, Any]:
        result = Optimizer.state_dict(self)
        # P3G-1: Materialize host-float scalar bias moments back into standard schema-5 tensors for fail-closed checkpoints.
        res_state = result["state"]
        for cur_grp, sav_grp in zip(self.param_groups, result["param_groups"]):
            for p, sav_pid in zip(cur_grp["params"], sav_grp["params"]):
                st_out = res_state.get(sav_pid)
                if not isinstance(st_out, dict):
                    continue
                if "m_unit_val" in st_out:
                    st_out["m_unit"] = p.new_full(p.shape, float(st_out.pop("m_unit_val")), dtype=torch.float32)
                if "m_scale_val" in st_out:
                    st_out["m_scale"] = p.new_full((), float(st_out.pop("m_scale_val")), dtype=torch.float32)
                if "v_rms_val" in st_out:
                    st_out["v_rms"] = p.new_full(p.shape, float(st_out.pop("v_rms_val")), dtype=torch.float32)
                if "v_scale_val" in st_out:
                    st_out["v_scale"] = p.new_full((), float(st_out.pop("v_scale_val")), dtype=torch.float32)
        g_ref_out = float(self._g_peak_ref_t.item()) if self._g_peak_ref_t is not None else float(self._g_peak_ref)
        meta: Dict[str, Any] = {
            "schema": 6,
            "family": self.family,
            "generator_free": bool(self._generator_free),
            "h1_h4": bool(self._h1_h4),
            "h3_pe": bool(self._h3_pe),
            "h6_event": bool(self._h6_event),
            "v22_h1_max_elem": int(self._v22_h1_max_elem),
            "last_step_gain": float(self.last_step_gain),
            "ema_func_gain": float(self._ema_func_gain),
            "ema_flip_cos": float(self._ema_flip_cos),
            "critic_flip_gain": float(self._critic_flip_gain),
            "g_peak_ref": g_ref_out,
            "ema_ref_data_scale": float(self._ema_ref_data_scale),
            "prev_data_scale": float(self._prev_data_scale),
            "peak_data_scale": float(self._peak_data_scale),
            "ds_drop": float(self._ds_drop),
            "prev_flip_sketch": (
                None
                if self._prev_flip_sketch is None
                else [float(x) for x in self._prev_flip_sketch.detach().cpu().tolist()]
            ),
            "h1_prev_sketch": (
                None
                if self._h1_prev_sketch is None
                else [float(x) for x in self._h1_prev_sketch.detach().cpu().tolist()]
            ),
            "h1_ema_sketch": (
                None
                if self._h1_ema_sketch is None
                else [float(x) for x in self._h1_ema_sketch.detach().cpu().tolist()]
            ),
            "h1_ema_c1": float(self._h1_ema_c1),
            "h1_ema_cema": float(self._h1_ema_cema),
            "ema_pullback_L": float(self._ema_pullback_L),
            "g_probe_arc": float(self._g_probe_arc),
            "h6_adabb_boost": float(self._h6_adabb_boost),
            "direction_blend": bool(self.direction_blend),
            "sampled_rows": [
                self.sampled_rows_for(grp["params"][0]) if grp["algorithm"] == "unified_prior" else None
                for grp in self.param_groups
            ],
        }
        if self.direction_blend:
            meta["constraint_geometry"] = dict(
                stats=deepcopy(self.constraint_geometry_stats),
                blend_stats=deepcopy(self.direction_blend_stats),
                pending=None if self._protected is None else self._protected.detach().clone(),
                pending_indices=None if self._protected_indices is None else list(self._protected_indices),
                pending_single_exact=bool(self._protected_single_exact),
            )
        result["unified_v22_equil"] = meta
        if hasattr(self, "record") and self.record is not None:
            result["regularizer"] = {
                "optimizer_family": self.family,
                "record": self.record.state_dict(),
                "ema": None,
                "guard": None,
            }
        return result

    def validate_state_dict(self, saved: Any) -> None:
        expected_keys = {"state", "param_groups", "unified_v22_equil"}
        if hasattr(self, "record") and self.record is not None:
            expected_keys.add("regularizer")
        if not isinstance(saved, dict) or set(saved) != expected_keys:
            raise ValueError("invalid UnifiedV22Optimizer checkpoint schema")
        meta = saved["unified_v22_equil"]
        expected_meta_keys = {
            "schema",
            "family",
            "generator_free",
            "h1_h4",
            "h3_pe",
            "h6_event",
            "v22_h1_max_elem",
            "last_step_gain",
            "ema_func_gain",
            "ema_flip_cos",
            "critic_flip_gain",
            "g_peak_ref",
            "ema_ref_data_scale",
            "prev_data_scale",
            "peak_data_scale",
            "ds_drop",
            "prev_flip_sketch",
            "h1_prev_sketch",
            "h1_ema_sketch",
            "h1_ema_c1",
            "h1_ema_cema",
            "ema_pullback_L",
            "g_probe_arc",
            "h6_adabb_boost",
            "direction_blend",
            "sampled_rows",
        }
        if self.direction_blend:
            expected_meta_keys.add("constraint_geometry")
        if (
            not isinstance(meta, dict)
            or set(meta) != expected_meta_keys
            or type(meta["schema"]) is not int
            or meta["schema"] != 6
            or meta["family"] != self.family
            or type(meta["generator_free"]) is not bool
            or meta["generator_free"] != self._generator_free
            or type(meta["h1_h4"]) is not bool
            or meta["h1_h4"] != self._h1_h4
            or type(meta["h3_pe"]) is not bool
            or meta["h3_pe"] != self._h3_pe
            or type(meta["h6_event"]) is not bool
            or meta["h6_event"] != self._h6_event
            or type(meta["v22_h1_max_elem"]) is not int
            or meta["v22_h1_max_elem"] != self._v22_h1_max_elem
            or type(meta["direction_blend"]) is not bool
            or meta["direction_blend"] != self.direction_blend
            or not isinstance(meta["sampled_rows"], list)
            or len(meta["sampled_rows"]) != len(self.param_groups)
        ):
            raise ValueError("incompatible UnifiedV22Optimizer metadata")
        gain = meta["last_step_gain"]
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or float(gain) <= 0.0:
            raise ValueError("invalid UnifiedV22Optimizer last_step_gain")
        ema_fg = meta["ema_func_gain"]
        if (
            isinstance(ema_fg, bool)
            or not isinstance(ema_fg, (int, float))
            or not math.isfinite(ema_fg)
            or not (0.0 < float(ema_fg) <= 1.0)
        ):
            raise ValueError("invalid UnifiedV22Optimizer ema_func_gain")
        ema_flip = meta["ema_flip_cos"]
        if (
            isinstance(ema_flip, bool)
            or not isinstance(ema_flip, (int, float))
            or not math.isfinite(ema_flip)
            or not (-1.0 <= float(ema_flip) <= 1.0)
        ):
            raise ValueError("invalid UnifiedV22Optimizer ema_flip_cos")
        c_fg = meta["critic_flip_gain"]
        if (
            isinstance(c_fg, bool)
            or not isinstance(c_fg, (int, float))
            or not math.isfinite(c_fg)
            or not (0.0 < float(c_fg) <= 1.0)
        ):
            raise ValueError("invalid UnifiedV22Optimizer critic_flip_gain")
        g_ref_v = meta["g_peak_ref"]
        if (
            isinstance(g_ref_v, bool)
            or not isinstance(g_ref_v, (int, float))
            or not math.isfinite(g_ref_v)
            or float(g_ref_v) < 0.0
        ):
            raise ValueError("invalid UnifiedV22Optimizer g_peak_ref")
        ref_ds_v = meta["ema_ref_data_scale"]
        if (
            isinstance(ref_ds_v, bool)
            or not isinstance(ref_ds_v, (int, float))
            or not math.isfinite(ref_ds_v)
            or float(ref_ds_v) < 0.0
        ):
            raise ValueError("invalid UnifiedV22Optimizer ema_ref_data_scale")
        prev_ds_v = meta["prev_data_scale"]
        if (
            isinstance(prev_ds_v, bool)
            or not isinstance(prev_ds_v, (int, float))
            or not math.isfinite(prev_ds_v)
            or float(prev_ds_v) < 0.0
        ):
            raise ValueError("invalid UnifiedV22Optimizer prev_data_scale")
        pk_ds_v = meta["peak_data_scale"]
        if (
            isinstance(pk_ds_v, bool)
            or not isinstance(pk_ds_v, (int, float))
            or not math.isfinite(pk_ds_v)
            or float(pk_ds_v) < 0.0
        ):
            raise ValueError("invalid UnifiedV22Optimizer peak_data_scale")
        ds_drop_v = meta["ds_drop"]
        if (
            isinstance(ds_drop_v, bool)
            or not isinstance(ds_drop_v, (int, float))
            or not math.isfinite(ds_drop_v)
            or not (0.0 < float(ds_drop_v) <= 1.0)
        ):
            raise ValueError("invalid UnifiedV22Optimizer ds_drop")
        prev_sk = meta["prev_flip_sketch"]
        if prev_sk is not None:
            if (
                not isinstance(prev_sk, list)
                or len(prev_sk) != _FLIP_SKETCH_DIM
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in prev_sk
                )
            ):
                raise ValueError("invalid UnifiedV22Optimizer prev_flip_sketch")
        h1_sk = meta["h1_prev_sketch"]
        if h1_sk is not None:
            if (
                not isinstance(h1_sk, list)
                or len(h1_sk) != _H1_SKETCH_DIM
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in h1_sk
                )
            ):
                raise ValueError("invalid UnifiedV22Optimizer h1_prev_sketch")
        h1_ema_sk = meta["h1_ema_sketch"]
        if h1_ema_sk is not None:
            if (
                not isinstance(h1_ema_sk, list)
                or len(h1_ema_sk) != _H1_SKETCH_DIM
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in h1_ema_sk
                )
            ):
                raise ValueError("invalid UnifiedV22Optimizer h1_ema_sketch")
        for cos_k in ("h1_ema_c1", "h1_ema_cema"):
            cv = meta[cos_k]
            if (
                isinstance(cv, bool)
                or not isinstance(cv, (int, float))
                or not math.isfinite(cv)
                or not (-1.0 <= float(cv) <= 1.0)
            ):
                raise ValueError(f"invalid UnifiedV22Optimizer {cos_k}")
        for nn_k in ("ema_pullback_L", "g_probe_arc"):
            nv = meta[nn_k]
            if isinstance(nv, bool) or not isinstance(nv, (int, float)) or not math.isfinite(nv) or float(nv) < 0.0:
                raise ValueError(f"invalid UnifiedV22Optimizer {nn_k}")
        adabb_v = meta["h6_adabb_boost"]
        if (
            isinstance(adabb_v, bool)
            or not isinstance(adabb_v, (int, float))
            or not math.isfinite(adabb_v)
            or not (1.0 <= float(adabb_v) <= 16.0 + 1e-6)
        ):
            raise ValueError("invalid UnifiedV22Optimizer h6_adabb_boost")
        if self.direction_blend:
            cg = meta["constraint_geometry"]
            if (
                not isinstance(cg, dict)
                or set(cg) != {"stats", "blend_stats", "pending", "pending_indices", "pending_single_exact"}
                or not isinstance(cg["stats"], dict)
                or set(cg["stats"]) != set(self.constraint_geometry_stats)
                or not isinstance(cg["blend_stats"], dict)
                or set(cg["blend_stats"]) != set(self.direction_blend_stats)
                or type(cg["pending_single_exact"]) is not bool
            ):
                raise ValueError("invalid UnifiedV22Optimizer direction_blend checkpoint")
            all_p_chk = self._parameters()
            p_idx_sav = cg["pending_indices"]
            if cg["pending_single_exact"] and (cg["pending"] is not None or p_idx_sav is not None):
                raise ValueError("invalid UnifiedV22Optimizer direction_blend checkpoint")
            if p_idx_sav is not None:
                if (
                    cg["pending"] is None
                    or not isinstance(p_idx_sav, list)
                    or any(type(i) is not int or not (0 <= i < len(all_p_chk)) for i in p_idx_sav)
                    or any(a >= b for a, b in zip(p_idx_sav, p_idx_sav[1:]))
                ):
                    raise ValueError("invalid pending_indices in UnifiedV22Optimizer checkpoint")
            if cg["pending"] is not None:
                pend = cg["pending"]
                expected_numel = (
                    sum(all_p_chk[i].numel() for i in p_idx_sav)
                    if p_idx_sav is not None
                    else sum(p.numel() for p in all_p_chk)
                )
                if (
                    not isinstance(pend, torch.Tensor)
                    or pend.ndim != 2
                    or not (1 <= int(pend.shape[0]) <= 2)
                    or int(pend.shape[1]) != expected_numel
                    or not bool(torch.isfinite(pend).all())
                ):
                    raise ValueError("invalid pending direction_blend tensor")
        if not isinstance(saved["param_groups"], list) or len(saved["param_groups"]) != len(self.param_groups):
            raise ValueError("UnifiedV22Optimizer group count mismatch")
        for cur_grp, sav_grp in zip(self.param_groups, saved["param_groups"]):
            if not isinstance(sav_grp, dict) or len(sav_grp.get("params", ())) != len(cur_grp["params"]):
                raise ValueError("UnifiedV22Optimizer group parameter mismatch")
            if sav_grp.get("role") != cur_grp["role"] or sav_grp.get("algorithm") != cur_grp["algorithm"]:
                raise ValueError("UnifiedV22Optimizer group role/algorithm mismatch")
        if not isinstance(saved["state"], dict):
            raise ValueError("invalid UnifiedV22Optimizer state map")
        for st_val in saved["state"].values():
            if not isinstance(st_val, dict):
                raise ValueError("invalid UnifiedV22Optimizer parameter state")
            step_v = st_val.get("step", 0)
            if type(step_v) is not int or step_v < 0:
                raise ValueError("invalid UnifiedV22Optimizer step counter")
            for f_key in ("peak_rms_val", "fast_rms_val", "s6_sig_ub"):
                if f_key in st_val:
                    pv = st_val[f_key]
                    if isinstance(pv, bool) or not isinstance(pv, (int, float)) or not math.isfinite(pv) or float(pv) < 0.0:
                        raise ValueError(f"invalid {f_key} in UnifiedV22Optimizer state")
            for t_key in (
                "m_unit",
                "m_scale",
                "v_rms",
                "v_scale",
                "m_prior",
                "peak_rms",
                "fast_rms",
                "peak_rms_e",
                "fast_rms_e",
                "h1_m_buf",
                "h1_m_sc",
                "h1_v_rms",
                "s6_v",
                "sb_m",
            ):
                if t_key in st_val:
                    ten = st_val[t_key]
                    if not isinstance(ten, torch.Tensor) or not bool(torch.isfinite(ten).all()):
                        raise ValueError(f"non-finite or invalid tensor {t_key} in UnifiedV22Optimizer state")
                    if t_key in ("peak_rms", "fast_rms", "h1_m_sc", "h1_v_rms") and (
                        ten.ndim != 0 or float(ten.item()) < 0.0
                    ):
                        raise ValueError(f"invalid {t_key} tensor in UnifiedV22Optimizer state")
                    if t_key in ("peak_rms_e", "fast_rms_e") and (
                        ten.ndim != 3 or int(ten.shape[1]) != 1 or int(ten.shape[2]) != 1 or bool((ten < 0.0).any())
                    ):
                        raise ValueError(f"invalid {t_key} tensor in UnifiedV22Optimizer state")
                    if t_key == "s6_v" and (ten.ndim != 1 or ten.numel() == 0):
                        raise ValueError("invalid s6_v tensor in UnifiedV22Optimizer state")
        saved_st_map = saved["state"]
        for cur_grp, sav_grp in zip(self.param_groups, saved["param_groups"]):
            for p, sav_pid in zip(cur_grp["params"], sav_grp["params"]):
                st_p = saved_st_map.get(sav_pid)
                if not isinstance(st_p, dict):
                    continue
                is_b3d = self._is_batched_matrix_3d(p)
                for k_env in ("peak_rms_e", "fast_rms_e"):
                    if k_env in st_p:
                        ten_env = st_p[k_env]
                        if (not is_b3d) or ten_env.shape != (int(p.shape[0]), 1, 1):
                            raise ValueError(f"incompatible {k_env} shape in UnifiedV22Optimizer state")
                for k_sc in ("m_scale", "v_scale"):
                    if k_sc in st_p:
                        ten_sc = st_p[k_sc]
                        if is_b3d:
                            if ten_sc.shape not in ((int(p.shape[0]), 1, 1), ()) or bool((ten_sc < 0.0).any()):
                                raise ValueError(f"incompatible {k_sc} shape in UnifiedV22Optimizer state")
                        else:
                            if ten_sc.ndim != 0 or float(ten_sc.item()) < 0.0:
                                raise ValueError(f"incompatible {k_sc} tensor in UnifiedV22Optimizer state")
                for k_buf in ("m_unit", "v_rms"):
                    if k_buf in st_p and st_p[k_buf].shape != p.shape:
                        raise ValueError(f"incompatible {k_buf} shape in UnifiedV22Optimizer state")
                if "h1_m_buf" in st_p:
                    hb = st_p["h1_m_buf"]
                    if hb.shape != p.shape or hb.dtype != torch.bfloat16:
                        raise ValueError("incompatible h1_m_buf shape or dtype in UnifiedV22Optimizer state")
                if "sb_m" in st_p:
                    sbm = st_p["sb_m"]
                    if sbm.shape != p.shape or sbm.dtype != torch.float32:
                        raise ValueError("incompatible sb_m shape or dtype in UnifiedV22Optimizer state")
                if "s6_v" in st_p:
                    sv = st_p["s6_v"]
                    if p.ndim < 2:
                        raise ValueError("unexpected s6_v for <2D param in UnifiedV22Optimizer state")
                    r_exp, c_exp = self._dense_2d_shape(p)
                    if int(sv.numel()) != min(r_exp, c_exp):
                        raise ValueError("incompatible s6_v length in UnifiedV22Optimizer state")
        if hasattr(self, "record") and self.record is not None:
            reg = saved["regularizer"]
            if (
                not isinstance(reg, dict)
                or set(reg) != {"optimizer_family", "record", "ema", "guard"}
                or reg["optimizer_family"] != self.family
                or reg["ema"] is not None
                or reg["guard"] is not None
            ):
                raise ValueError("invalid UnifiedV22Optimizer critic regularizer checkpoint")
            copy(self.record).load_state_dict(reg["record"])

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.validate_state_dict(state_dict)
        meta = state_dict["unified_v22_equil"]
        clean = {k: v for k, v in state_dict.items() if k not in ("unified_v22_equil", "regularizer")}
        Optimizer.load_state_dict(self, clean)
        # Preserve exact storage dtypes: BF16 for h1_m_buf (2 B/param), FP32 for all other internal state tensors.
        saved_state_map = state_dict["state"]
        for cur_grp, sav_grp in zip(self.param_groups, state_dict["param_groups"]):
            for p, sav_pid in zip(cur_grp["params"], sav_grp["params"]):
                sav_st = saved_state_map.get(sav_pid)
                if not sav_st:
                    continue
                live_st = self.state[p]
                for t_key in (
                    "m_unit",
                    "m_scale",
                    "v_rms",
                    "v_scale",
                    "m_prior",
                    "peak_rms",
                    "fast_rms",
                    "peak_rms_e",
                    "fast_rms_e",
                    "h1_m_sc",
                    "h1_v_rms",
                    "s6_v",
                    "sb_m",
                ):
                    if t_key in sav_st and isinstance(sav_st[t_key], torch.Tensor):
                        live_st[t_key] = sav_st[t_key].detach().to(device=p.device, dtype=torch.float32).clone()
                if "h1_m_buf" in sav_st and isinstance(sav_st["h1_m_buf"], torch.Tensor):
                    live_st["h1_m_buf"] = sav_st["h1_m_buf"].detach().to(device=p.device, dtype=torch.bfloat16).clone()
        self.clear_sampled_rows()
        self.last_step_gain = float(meta["last_step_gain"])
        self._ema_func_gain = float(meta["ema_func_gain"])
        self._ema_flip_cos = float(meta["ema_flip_cos"])
        self._critic_flip_gain = float(meta["critic_flip_gain"])
        g_ref_saved = float(meta["g_peak_ref"])
        self._g_peak_ref = g_ref_saved
        self._g_peak_ref_t = None
        self._ema_ref_data_scale = float(meta["ema_ref_data_scale"])
        self._prev_data_scale = float(meta["prev_data_scale"])
        self._peak_data_scale = float(meta["peak_data_scale"])
        self._ds_drop = float(meta["ds_drop"])
        all_p = self._parameters()
        ref_dev = all_p[0].device if all_p else torch.device("cpu")
        prev_sk = meta["prev_flip_sketch"]
        if prev_sk is None:
            self._prev_flip_sketch = None
        else:
            self._prev_flip_sketch = torch.tensor(prev_sk, dtype=torch.float32, device=ref_dev)
        h1_sk = meta["h1_prev_sketch"]
        if h1_sk is None:
            self._h1_prev_sketch = None
        else:
            self._h1_prev_sketch = torch.tensor(h1_sk, dtype=torch.float32, device=ref_dev)
        h1_ema_sk = meta["h1_ema_sketch"]
        if h1_ema_sk is None:
            self._h1_ema_sketch = None
        else:
            self._h1_ema_sketch = torch.tensor(h1_ema_sk, dtype=torch.float32, device=ref_dev)
        self._h1_ema_c1 = float(meta["h1_ema_c1"])
        self._h1_ema_cema = float(meta["h1_ema_cema"])
        self._ema_pullback_L = float(meta["ema_pullback_L"])
        self._g_probe_arc = float(meta["g_probe_arc"])
        self._h6_adabb_boost = float(meta["h6_adabb_boost"])
        self._generator_free = bool(meta["generator_free"])
        self.last_probe_consumed = False
        self.probe_consumptions = 0
        self.ns_2d_activations = 0
        self.ns_5step_calls = 0
        self.fast_path_updates = 0
        self.critic_ns_calls = 0
        self.s6_skipped_deadband = 0
        self.s6_skipped_power_iter = 0
        self.h6_probes_skipped = 0
        self.pe_step_counts = {2: 0, 3: 0, 4: 0, 5: 0}
        self._gen_is_deterministic_cache.clear()
        self._dense_metrics_cache.clear()
        self._conv_metrics_cache.clear()
        self._conv_polar_metrics_cache.clear()
        self._fallback_ambient_width = None
        for grp, rows in zip(self.param_groups, meta["sampled_rows"]):
            if rows is not None and grp["algorithm"] == "unified_prior":
                self.set_sampled_rows(grp["params"][0], rows.to(grp["params"][0].device))
        if self.direction_blend:
            cg = meta["constraint_geometry"]
            self.constraint_geometry_stats = deepcopy(cg["stats"])
            self.direction_blend_stats = deepcopy(cg["blend_stats"])
            self._protected = (
                None
                if cg["pending"] is None
                else cg["pending"].detach().to(device=ref_dev).clone()
            )
            self._protected_indices = None if cg["pending_indices"] is None else list(cg["pending_indices"])
            self._protected_single_exact = bool(cg["pending_single_exact"])
        else:
            self._protected = None
            self._protected_indices = None
            self._protected_single_exact = False
        if hasattr(self, "record") and self.record is not None:
            self.record.load_state_dict(state_dict["regularizer"]["record"])
            if self.param_groups and self.param_groups[0]["params"]:
                self.record.restore_device_state(self.param_groups[0]["params"][0].device)
        rec_l = self._active_record()
        if rec_l is not None:
            is_critic_l = getattr(self, "critic", None) is not None or all(
                self._player(grp["role"]) == "critic" for grp in self.param_groups
            )
            if not is_critic_l:
                rec_l._v22_g_peak_ref = g_ref_saved
                rec_l._v22_g_peak_ref_t = None
            elif (
                getattr(rec_l, "_v22_g_peak_ref", 0.0) == 0.0
                and getattr(rec_l, "_v22_g_peak_ref_t", None) is None
            ):
                rec_l._v22_g_peak_ref = g_ref_saved
                rec_l._v22_g_peak_ref_t = None


__all__ = [
    "UnifiedV22Optimizer",
    "collect_conv1d_layouts",
    "collect_conv_layouts",
    "collect_scalar_geometries",
    "_band_scale",
    "quintic_orthogonalize_2d",
    "quintic_orthogonalize_batched",
    "_schatten6_spectral_decay_2d",
    "_schatten6_spectral_decay_batched",
    "_schatten6_spectral_decay_scalar",
]
