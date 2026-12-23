"""Unified-v22 4-Law + CondFiber critic/generator step records, live endpoint + secant-probe hooks, and Adam."""
from __future__ import annotations

from collections import OrderedDict
import math
import random
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import weakref

import torch
from torch import nn
import torch.autograd.forward_ad as fwAD

from .._bispf.thermal import _LEGACY_THERMAL_CHANNEL
from .._t1_coupling.critic import (
    _T1C_PACKET_KEYS,
    _T1CouplingRecordMixin,
    _extract_t1c_inputs_parts,
    _lookup_t1c_capture_parts,
    _record_t1c_capture,
    _validate_t1c_packet,
)
from .._t2_critic.critic import (
    _clear_live_capture_entries,
    _cond_signature,
    _tensor_identity_key,
    _trim_live_captures,
)
from ..grad_regularizers import CriticStepRecord
from ..k3p import K3PCriticAdam
from .bank import UnifiedV22CondFiberBank, validate_v22_bank_packet
from .charts import project_transport_features

_MAX_D_PROBES = 2
_PROBE_SLICE = 32
_ETC_RING_MAX_SAMPLES = 64
_ETC_RING_MAX_DIM = 16384
_CONTRAST_RING_MAX_SAMPLES = 16
_G_SUBMOD_PROBE_CAP = 64
_G_SUBMOD_LEAF_TYPES = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)

_ETC_GOLDEN_CONJ = 0.6180339887498949
_ETC_BASE_RHO = 0.78
_ETC_PUSH_HI = 0.35
_ETC_PUSH_LO = 0.20
_ETC_RNN_LO = 0.35
_ETC_RNN_WIDTH = 0.15
_ETC_DUP_MAX = 0.05
_ETC_FLAT_MAX_DIM = 8192

# Clock-free anti-windup equilibrium-bandpass ADA memorization controller (16 B persisted state: ema_rt + p_mem, 0 extra syncs):
# Tracks midpoint-centered, shift-invariant sign accuracy r_t = 0.5*(E[sign(D_real - mid)] + E[sign(-(D_fake - mid))])
# strictly when on-manifold with positive real>fake entry margin (m_val in [0.055, 0.100]), synchronizing Stage 2
# (Law 2.3 Per-Coord Scale-Covariant R1, p_mem in [0.18, 0.45]) ahead of full Stage 1 (Law 2.4 ETC, p_mem in [0, 0.80])
# so ETC never blurs ema_rt into starving Stage 2 on memorizing critics, while high-margin transients (|m|>0.75) and
# settled N=inf critics (e.g. BN-DCGAN) unwind cleanly without 12.5x integrator windup or one-way latching.
_MEM_RT_EMA_BETA = 0.95
_MEM_RT_TARGET = 0.27
_MEM_RT_HOLD_LO = 0.05
_MEM_MARGIN_KNEE = 0.75
_MEM_MARGIN_SLOPE = 0.70
_MEM_PUSH_HI = 0.22
_MEM_PUSH_LO = 0.17
_MEM_BN_EVAL_PUSH_HI = 0.26
_MEM_BN_EVAL_MAX_B = 64
# Canonical Karras ADA (r_t=0.60) target for shared-statistic D.eval() observability on batch-coupled (BN) critics:
# during active N=inf convergence, lagged BN running stats induce transient D.eval() separation (r_t ~ 0.35-0.45),
# whereas genuine finite-sample BN memorization drives D.eval() r_t -> 0.85-1.00; non-BN critics stay bit-exact on 0.27/0.05.
_MEM_BN_RT_TARGET = 0.60
_MEM_BN_RT_HOLD_LO = 0.25
_MEM_MARGIN_LO_FLOOR = 0.055
_MEM_MARGIN_LO_WIDTH = 0.045
_MEM_STARVED_MARGIN_LO = 0.02
_MEM_STARVED_MARGIN_WIDTH = 0.03
_MEM_MARGIN_HI = 4.00
_MEM_MARGIN_LO = 3.00
_MEM_ETA_UP = 0.20
_MEM_ETA_DOWN_HOLD = 0.0005
_MEM_ETA_DOWN_FAST = 0.030
_MEM_OFF_RELAX = 0.01
_MEM_ETC_GAIN = 1.25
_MEM_STAGE2_LO = 0.18
_MEM_STAGE2_WIDTH = 0.27

_UNIFIED_V22_PACKET_KEYS = frozenset({
    *_T1C_PACKET_KEYS,
    "step_scale",
    "ema_margin",
    "ema_data_scale",
    "ema_push_res",
    "ema_push_sq",
    "ema_var_gap",
    "margin_initialized",
    "ema_grad_sq",
    "grad_sq_initialized",
    "g_func_gain",
    "etc_phase",
    "etc_ring",
    "contrast_ring",
    "ema_rt",
    "p_mem",
    "d_action_acc",
    "d_amort_count",
    "ema_batch_size",
    "cond_seed_gate",
    "cond_fiber_bank",
})


def _etc_smoothstep01(u: float) -> float:
    t = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else float(u))
    return t * t * (3.0 - 2.0 * t)


def _etc_smoothstep01_t(u: torch.Tensor) -> torch.Tensor:
    t = u.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def _etc_splitmix_randn(
    shape: Tuple[int, ...],
    phi: float,
    salt: int,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic clock-free zero-RNG Box-Muller N(0, 1) keyed strictly by ``(phi, salt)``."""
    total = 1
    for s in shape:
        total *= int(s)
    if total <= 0:
        return torch.empty(shape, device=device, dtype=torch.float32)
    n_pairs = (total + 1) // 2
    phi_q = int(round((float(phi) % 1.0) * float(1 << 52))) & 0x001F_FFFF_FFFF_FFFF
    seed_base = (
        ((phi_q * 0x517C_C1B7_2722_0A95) & 0x7FFF_FFFF_FFFF_FFFF)
        ^ (((int(salt) + 1) * 0x3C6E_F372_FE94_F82B) & 0x7FFF_FFFF_FFFF_FFFF)
    ) & 0x7FFF_FFFF_FFFF_FFFF
    idx = torch.arange(2 * n_pairs, device=device, dtype=torch.int64)
    z = (idx + seed_base) * 0x517C_C1B7_2722_0A95
    z = (z ^ (z >> 30)) * 0x2545_F491_4F6C_DD1D
    z = z ^ (z >> 27)
    u = ((z & 0x00FF_FFFF).to(dtype=torch.float32) + 0.5) * (1.0 / float(1 << 24))
    u1 = u[:n_pairs].clamp(min=1e-7, max=1.0 - 1e-7)
    u2 = u[n_pairs:]
    radius = torch.sqrt(-2.0 * torch.log(u1))
    theta = (2.0 * math.pi) * u2
    z_all = torch.cat((radius * torch.cos(theta), radius * torch.sin(theta)), dim=0)[:total]
    return z_all.reshape(shape)


_ETC_TRIU_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _cached_etc_triu(b: int, device: torch.device) -> torch.Tensor:
    key = (int(b), str(device))
    cached = _ETC_TRIU_CACHE.get(key)
    if cached is None:
        if len(_ETC_TRIU_CACHE) >= 64:
            _ETC_TRIU_CACHE.clear()
        cached = torch.triu_indices(b, b, offset=1, device=device)
        _ETC_TRIU_CACHE[key] = cached
    return cached


@torch.no_grad()
def _etc_half_chords(
    x_half: torch.Tensor,
    feat_half: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute half-batch empirical tangent chords and sparsity/duplicate statistics purely on-device."""
    b = int(x_half.shape[0])
    flat = x_half.detach().float().reshape(b, -1)
    dmat = torch.cdist(feat_half, feat_half, p=2.0)
    triu = _cached_etc_triu(b, dmat.device)
    tri_vals = dmat[triu[0], triu[1]]
    med_all = tri_vals.median() if tri_vals.numel() > 0 else dmat.new_zeros(())
    dmat.fill_diagonal_(float("inf"))
    nn_d, nn_idx = dmat.min(dim=1)
    safe_med = torch.where(med_all > 1e-12, med_all, med_all.new_ones(()))
    r_nn = torch.where(med_all > 1e-12, nn_d.median() / safe_med, med_all.new_zeros(()))
    dup_frac = (nn_d <= (1e-5 * safe_med)).to(dtype=torch.float32).mean()
    chords = flat.index_select(0, nn_idx) - flat
    return chords, med_all, dup_frac, r_nn


@torch.no_grad()
def _etc_both_half_stats(
    feat: torch.Tensor,
    half: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """P3G-6 batched dual-half ETC statistics ONLY (defers chord gather until eff_rho > 0; CUDA-deterministic sort median)."""
    feat_2 = feat[: 2 * half].reshape(2, half, -1)
    dmat_2 = torch.cdist(feat_2, feat_2, p=2.0)
    triu = _cached_etc_triu(half, dmat_2.device)
    tri_vals_2 = dmat_2[:, triu[0], triu[1]]
    n_tri = int(tri_vals_2.shape[1])
    if n_tri > 0:
        tri_s = tri_vals_2.sort(dim=1).values
        med_raw = tri_s[:, (n_tri - 1) // 2]
        med_2 = torch.where(torch.isfinite(tri_s[:, -1]), med_raw, tri_s[:, -1])
    else:
        med_2 = dmat_2.new_zeros((2,))
    dmat_2.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
    nn_d_2, nn_idx_2 = dmat_2.min(dim=2)
    safe_med_2 = torch.where(med_2 > 1e-12, med_2, med_2.new_ones(()))
    nn_s = nn_d_2.sort(dim=1).values
    nn_med_raw = nn_s[:, (half - 1) // 2]
    nn_med_2 = torch.where(torch.isfinite(nn_s[:, -1]), nn_med_raw, nn_s[:, -1])
    r_nn_2 = torch.where(med_2 > 1e-12, nn_med_2 / safe_med_2, med_2.new_zeros(()))
    dup_2 = (nn_d_2 <= (1e-5 * safe_med_2.unsqueeze(1))).to(dtype=torch.float32).mean(dim=1)
    return nn_idx_2, med_2, dup_2, r_nn_2


@torch.no_grad()
def _etc_both_half_chords(
    x_det: torch.Tensor,
    feat: torch.Tensor,
    half: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """P3F-2 batched dual-half empirical tangent chords (1 batched cdist/min/sort-median + cached triu_indices)."""
    nn_idx_2, med_2, dup_2, r_nn_2 = _etc_both_half_stats(feat, half)
    flat_2 = x_det[: 2 * half].float().reshape(2, half, -1)
    v_a = flat_2[0].index_select(0, nn_idx_2[0]) - flat_2[0]
    v_b = flat_2[1].index_select(0, nn_idx_2[1]) - flat_2[1]
    return v_a, v_b, med_2, dup_2, r_nn_2


def _is_2d_image_spatial(x: torch.Tensor) -> bool:
    """Return True iff ``x`` is a 4D+ image/volume tensor with non-singleton spatial dims beyond ``(B, C)``."""
    return x.ndim >= 4 and any(int(s) > 1 for s in x.shape[2:])


_has_spatial_dims = _is_2d_image_spatial


def _probe_batch_count(b_full: int, elem_dim: int) -> int:
    """Element-budgeted probe count eliminating b_p=2 rare-mode blindness (D-04)."""
    if elem_dim <= 16:
        return min(b_full, 16)
    if elem_dim <= 16384:
        return min(b_full, max(8, min(_PROBE_SLICE, 65536 // max(1, elem_dim))))
    return min(b_full, max(4, min(16, 65536 // max(1, elem_dim))))


@torch.no_grad()
def _select_probe_indices(ref: torch.Tensor, b_full: int, b_probe: int) -> Optional[torch.Tensor]:
    """Zero-sync deterministic rare-tail probe indices (0 RNG, 0% rare-mode blindness, unbiased on balanced batches)."""
    if b_probe >= b_full:
        return None
    flat = ref.detach().reshape(b_full, -1).float()
    dev_sq = (flat - flat.mean(dim=0, keepdim=True)).square().sum(dim=1)
    vals, order = torch.sort(dev_sq, stable=True)
    idx = torch.arange(b_probe, device=ref.device, dtype=torch.long)
    i95 = min(b_full - 1, int(round(0.95 * float(b_full - 1))))
    i99 = max(0, b_full - max(1, b_full // 100))
    v95 = vals[i95]
    v99 = vals[i99]
    vmax = vals[-1]
    is_extreme = (v95 > 0.0) & (vmax > (4.0 * v95))
    is_rare_cluster = (v95 > 0.0) & (v99 > (1.60 * v95))
    tail_idx = torch.where(is_extreme, order[-1], order[i99])
    use_tail = (is_extreme | is_rare_cluster) & (tail_idx >= b_probe)
    idx[-1] = torch.where(use_tail, tail_idx, idx[-1])
    return idx


def _detach_probe_arg(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach()
    if isinstance(val, dict):
        return {k: _detach_probe_arg(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_detach_probe_arg(v) for v in val)
    if isinstance(val, list):
        return [_detach_probe_arg(v) for v in val]
    return val


def _materialize_v22_generator_probe(
    pending: Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor],
    record: Any,
) -> Optional[Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor]]:
    module, args, kwargs, raw_out = pending
    b_full = int(raw_out.shape[0])
    out_dim = max(1, int(raw_out[0].numel()))
    b_p = _probe_batch_count(b_full, out_dim)
    p_idx = _select_probe_indices(raw_out, b_full, b_p)
    p_args = tuple(_index_probe_arg(a, b_full, p_idx) for a in args)
    p_kwargs = {k: _index_probe_arg(v, b_full, p_idx) for k, v in kwargs.items()}
    raw_slice = (
        raw_out.index_select(0, p_idx.to(device=raw_out.device)).to(dtype=torch.float32)
        if p_idx is not None
        else raw_out.to(dtype=torch.float32)
    )
    if _module_needs_eval_probe_baseline(module, p_args, p_kwargs, raw_slice, record):
        y_pre = _eval_v22_probe_forward(module, p_args, p_kwargs, record)
        if y_pre is None:
            return None
    else:
        y_pre = raw_slice
    return (module, p_args, p_kwargs, y_pre)


def _index_probe_arg(val: Any, b_full: int, idx: Optional[torch.Tensor]) -> Any:
    if isinstance(val, torch.Tensor):
        if idx is not None and val.ndim >= 1 and val.shape[0] == b_full:
            return val.detach().index_select(0, idx.to(device=val.device))
        return val.detach()
    if isinstance(val, dict):
        return {k: _index_probe_arg(v, b_full, idx) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_index_probe_arg(v, b_full, idx) for v in val)
    if isinstance(val, list):
        return [_index_probe_arg(v, b_full, idx) for v in val]
    return val


def _slice_probe_arg(val: Any, b_full: int, b_probe: int) -> Any:
    if isinstance(val, torch.Tensor):
        if val.ndim >= 1 and val.shape[0] == b_full:
            return val.detach()[:b_probe]
        return val.detach()
    if isinstance(val, dict):
        return {k: _slice_probe_arg(v, b_full, b_probe) for k, v in val.items()}
    if isinstance(val, tuple):
        return tuple(_slice_probe_arg(v, b_full, b_probe) for v in val)
    if isinstance(val, list):
        return [_slice_probe_arg(v, b_full, b_probe) for v in val]
    return val


@torch.no_grad()
def _eval_v22_probe_forward(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    record: Any,
) -> Optional[torch.Tensor]:
    """Evaluate ``module(*args, **kwargs)`` in ``eval()`` mode without mutating RNGs, hooks, or BN buffers."""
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


def _validate_unified_v22_packet(packet: Any) -> Dict[str, Any]:
    if not isinstance(packet, dict):
        raise ValueError("invalid unified_v22 record packet fields")
    pkeys = set(packet)
    if pkeys != _UNIFIED_V22_PACKET_KEYS and pkeys != (_UNIFIED_V22_PACKET_KEYS | {"atomic_ledger"}):
        raise ValueError("invalid unified_v22 record packet fields")
    step_scale = packet["step_scale"]
    if (
        isinstance(step_scale, bool)
        or not isinstance(step_scale, (int, float))
        or not math.isfinite(step_scale)
        or float(step_scale) <= 0.0
        or float(step_scale) > 1.0
    ):
        raise ValueError("invalid unified_v22 step_scale outside (0, 1]")
    ema_margin = packet["ema_margin"]
    if isinstance(ema_margin, bool) or not isinstance(ema_margin, (int, float)) or not math.isfinite(ema_margin):
        raise ValueError("invalid unified_v22 ema_margin")
    ema_data_scale = packet["ema_data_scale"]
    if (
        isinstance(ema_data_scale, bool)
        or not isinstance(ema_data_scale, (int, float))
        or not math.isfinite(ema_data_scale)
        or float(ema_data_scale) <= 0.0
    ):
        raise ValueError("invalid unified_v22 ema_data_scale")
    ema_push_res = packet["ema_push_res"]
    if (
        isinstance(ema_push_res, bool)
        or not isinstance(ema_push_res, (int, float))
        or not math.isfinite(ema_push_res)
        or float(ema_push_res) < 0.0
    ):
        raise ValueError("invalid unified_v22 ema_push_res")
    ema_push_sq = packet["ema_push_sq"]
    if (
        isinstance(ema_push_sq, bool)
        or not isinstance(ema_push_sq, (int, float))
        or not math.isfinite(ema_push_sq)
        or float(ema_push_sq) < -4.0
        or float(ema_push_sq) > 100.0
    ):
        raise ValueError("invalid unified_v22 ema_push_sq outside [-4, 100]")
    ema_var_gap = packet["ema_var_gap"]
    if (
        isinstance(ema_var_gap, bool)
        or not isinstance(ema_var_gap, (int, float))
        or not math.isfinite(ema_var_gap)
        or float(ema_var_gap) < -4.0
        or float(ema_var_gap) > 100.0
    ):
        raise ValueError("invalid unified_v22 ema_var_gap outside [-4, 100]")
    if type(packet["margin_initialized"]) is not bool:
        raise ValueError("invalid unified_v22 margin_initialized")
    ema_grad_sq = packet["ema_grad_sq"]
    if (
        isinstance(ema_grad_sq, bool)
        or not isinstance(ema_grad_sq, (int, float))
        or not math.isfinite(ema_grad_sq)
        or float(ema_grad_sq) < 0.0
    ):
        raise ValueError("invalid unified_v22 ema_grad_sq")
    if type(packet["grad_sq_initialized"]) is not bool:
        raise ValueError("invalid unified_v22 grad_sq_initialized")
    g_func_gain = packet["g_func_gain"]
    if (
        isinstance(g_func_gain, bool)
        or not isinstance(g_func_gain, (int, float))
        or not math.isfinite(g_func_gain)
        or float(g_func_gain) <= 0.0
        or float(g_func_gain) > 1.0
    ):
        raise ValueError("invalid unified_v22 g_func_gain outside (0, 1]")
    etc_phase = packet["etc_phase"]
    if (
        isinstance(etc_phase, bool)
        or not isinstance(etc_phase, (int, float))
        or not math.isfinite(etc_phase)
        or float(etc_phase) < 0.0
        or float(etc_phase) >= 1.0
    ):
        raise ValueError("invalid unified_v22 etc_phase outside [0, 1)")
    etc_ring = packet["etc_ring"]
    if etc_ring is not None:
        if not isinstance(etc_ring, dict) or set(etc_ring) != {"shape", "data"}:
            raise ValueError("invalid unified_v22 etc_ring packet fields")
        r_shape = etc_ring["shape"]
        r_data = etc_ring["data"]
        if (
            not isinstance(r_shape, tuple)
            or len(r_shape) < 1
            or not all(type(s) is int and s > 0 for s in r_shape)
        ):
            raise ValueError("invalid unified_v22 etc_ring shape")
        if (
            not isinstance(r_data, torch.Tensor)
            or r_data.ndim != 1 + len(r_shape)
            or int(r_data.shape[0]) < 1
            or int(r_data.shape[0]) > _ETC_RING_MAX_SAMPLES
            or tuple(int(s) for s in r_data.shape[1:]) != r_shape
            or r_data.dtype not in (torch.float16, torch.float32)
            or not bool(torch.isfinite(r_data).all().item())
        ):
            raise ValueError("invalid unified_v22 etc_ring data")
    contrast_ring = packet["contrast_ring"]
    if contrast_ring is not None:
        if not isinstance(contrast_ring, dict) or set(contrast_ring) != {"dim", "data"}:
            raise ValueError("invalid unified_v22 contrast_ring packet fields")
        c_dim = contrast_ring["dim"]
        c_data = contrast_ring["data"]
        if type(c_dim) is not int or c_dim < 1:
            raise ValueError("invalid unified_v22 contrast_ring dim")
        if (
            not isinstance(c_data, torch.Tensor)
            or c_data.ndim != 2
            or int(c_data.shape[0]) < 1
            or int(c_data.shape[0]) > _CONTRAST_RING_MAX_SAMPLES
            or int(c_data.shape[1]) != c_dim
            or c_data.dtype != torch.float32
            or not bool(torch.isfinite(c_data).all().item())
        ):
            raise ValueError("invalid unified_v22 contrast_ring data")
    ema_rt = packet["ema_rt"]
    if (
        isinstance(ema_rt, bool)
        or not isinstance(ema_rt, (int, float))
        or not math.isfinite(ema_rt)
        or float(ema_rt) < -1.0
        or float(ema_rt) > 1.0
    ):
        raise ValueError("invalid unified_v22 ema_rt outside [-1, 1]")
    p_mem = packet["p_mem"]
    if (
        isinstance(p_mem, bool)
        or not isinstance(p_mem, (int, float))
        or not math.isfinite(p_mem)
        or float(p_mem) < 0.0
        or float(p_mem) > 1.0
    ):
        raise ValueError("invalid unified_v22 p_mem outside [0, 1]")
    d_action_acc = packet["d_action_acc"]
    if (
        isinstance(d_action_acc, bool)
        or not isinstance(d_action_acc, (int, float))
        or not math.isfinite(d_action_acc)
        or float(d_action_acc) < 0.0
    ):
        raise ValueError("invalid unified_v22 d_action_acc")
    d_amort_count = packet["d_amort_count"]
    if (
        isinstance(d_amort_count, bool)
        or not isinstance(d_amort_count, (int, float))
        or not math.isfinite(d_amort_count)
        or float(d_amort_count) < 0.0
        or float(d_amort_count) > 4.0
    ):
        raise ValueError("invalid unified_v22 d_amort_count outside [0, 4]")
    ema_batch_size = packet["ema_batch_size"]
    if (
        isinstance(ema_batch_size, bool)
        or not isinstance(ema_batch_size, (int, float))
        or not math.isfinite(ema_batch_size)
        or float(ema_batch_size) < 0.0
    ):
        raise ValueError("invalid unified_v22 ema_batch_size")
    cond_seed_gate = packet["cond_seed_gate"]
    if (
        isinstance(cond_seed_gate, bool)
        or not isinstance(cond_seed_gate, (int, float))
        or not math.isfinite(cond_seed_gate)
        or float(cond_seed_gate) < 0.0
        or float(cond_seed_gate) > 1.0
    ):
        raise ValueError("invalid unified_v22 cond_seed_gate outside [0, 1]")
    validate_v22_bank_packet(packet["cond_fiber_bank"])
    t1c_sub = {k: packet[k] for k in _T1C_PACKET_KEYS}
    if "atomic_ledger" in packet:
        t1c_sub["atomic_ledger"] = packet["atomic_ledger"]
    _validate_t1c_packet(t1c_sub)
    return packet


class _UnifiedV22RecordMixin(_T1CouplingRecordMixin):
    """Unified-v22 critic record mixin combining 4-Law persistent state and zero-`eigh` CondFiberBank."""

    def _init_unified_v22_fields(self) -> None:
        # C6.1: Persistent packed [6] FP64 GPU EMA tensor (0:margin, 1:rt, 2:p_mem, 3:data_scale, 4:push_res, 5:margin_init)
        # initialized BEFORE _init_t1c_fields() because _init_t1c_fields sets self.ema_data_scale via property setter.
        self._ema6_t: Optional[torch.Tensor] = None
        self._ema6_dirty: int = 0
        self._init_t1c_fields()
        self._step_scale: float = 1.0
        self._t1c_disc_gate: float = 0.0
        self._simplicial_step: bool = False
        self._ema_margin_val: float = 0.0
        self._ema_data_scale_val: float = 1.0
        self._ema_push_res_val: float = 1.0
        self._ema_push_sq_val: float = 1.0
        self._ema_var_gap_val: float = 0.0
        self._margin_initialized_val: bool = False
        self._ema_grad_sq_val: float = 0.0
        self._grad_sq_initialized_val: bool = False
        self._ema_rt_val: float = 0.0
        self._p_mem_val: float = 0.0
        self.d_action_acc: float = 4.0
        self.d_amort_count: float = 0.0
        self._ema_batch_size: float = 0.0
        self._t1c_cond_seed_gate: float = 0.0
        self._step_margin_jump_val: float = 0.0
        self._step_margin_cur_val: Optional[float] = None
        self._step_scale_shock_val: bool = False
        self._step_margin_observed: bool = False
        self._step_scale_observed: bool = False
        self._ema_grad_sq_t: Optional[torch.Tensor] = None
        self._grad_sq_init_t: Optional[torch.Tensor] = None
        self._step_margin_jump_t: Optional[torch.Tensor] = None
        self._step_margin_cur_t: Optional[torch.Tensor] = None
        self._step_scale_shock_t: Optional[torch.Tensor] = None
        self._last_observe_scale_key: Any = None
        self._g_func_gain: float = 1.0
        self.etc_phase: float = 0.0
        self._etc_ring: Optional[Dict[str, Any]] = None
        self._contrast_ring: Optional[Dict[str, Any]] = None
        self._etc_active: bool = False
        self._etc_v_a: Optional[torch.Tensor] = None
        self._etc_v_b: Optional[torch.Tensor] = None
        self._etc_eff_rho: Optional[torch.Tensor] = None
        self._etc_shape: Optional[Tuple[int, ...]] = None
        self._etc_call_salt: int = 0
        self._etc_critic_ref: Optional[weakref.ReferenceType[nn.Module]] = None
        self._critic_spatial_cap: float = 0.0
        self._critic_has_batchnorm: bool = False
        self._critic_has_per_sample_norm: bool = False
        self._critic_has_attention: bool = False
        self._critic_bn_weight_ids: FrozenSet[int] = frozenset()
        self._critic_pre_bn_conv_ids: FrozenSet[int] = frozenset()
        self._c64_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.cond_fiber_bank = UnifiedV22CondFiberBank()
        self._live_captures: List[List[Any]] = []
        self._last_probe_actual_input: Optional[torch.Tensor] = None
        self._d_probe_list: List[Tuple[Tuple[Any, ...], Dict[str, Any], torch.Tensor]] = []
        self._g_probe_cache_val: Optional[Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor]] = None
        self._g_probe_pending: Optional[Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor]] = None
        self._g_root_in_flight: bool = False
        self._g_submod_probes: List[List[Any]] = []
        self._g_xfake_grad_box: Optional[List[Optional[torch.Tensor]]] = None
        self._g_xfake_meta: Optional[Tuple[int, int, torch.Tensor]] = None
        self._g_xfake_tensor_ref: Optional[weakref.ReferenceType[torch.Tensor]] = None
        self._in_probe: bool = False
        self._enable_secant_probe: bool = True
        self._singular_manifold_cache: Any = None
        self._v22_y_manifold_cache: Any = None
        self._v22_y_atomic_b12_cache: Any = None
        self._v22_y_contrast_cache: Any = None
        self._v22_y_mask_bin_cache: Any = None

    def _get_c64_consts(
        self, dev: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = str(dev)
        cached = self._c64_cache.get(key)
        if cached is not None:
            return cached
        z64 = torch.zeros((), device=dev, dtype=torch.float64)
        o64 = torch.ones((), device=dev, dtype=torch.float64)
        w0 = _MEM_PUSH_HI - _MEM_PUSH_LO
        w1 = _MEM_MARGIN_HI - _MEM_MARGIN_LO
        ss_mul = torch.stack(
            [
                torch.full((), v, device=dev, dtype=torch.float64)
                for v in (-1.0 / w0, -1.0 / w1, 1.0 / _MEM_MARGIN_LO_WIDTH, -1.0 / _MEM_STARVED_MARGIN_WIDTH)
            ]
        )
        ss_add = torch.stack(
            [
                torch.full((), v, device=dev, dtype=torch.float64)
                for v in (
                    _MEM_PUSH_HI / w0,
                    _MEM_MARGIN_HI / w1,
                    -_MEM_MARGIN_LO_FLOOR / _MEM_MARGIN_LO_WIDTH,
                    -_MEM_STARVED_MARGIN_LO / _MEM_STARVED_MARGIN_WIDTH,
                )
            ]
        )
        beta2 = torch.stack(
            (torch.full((), 0.90, device=dev, dtype=torch.float64), torch.full((), _MEM_RT_EMA_BETA, device=dev, dtype=torch.float64))
        )
        om_beta2 = torch.stack(
            (torch.full((), 0.10, device=dev, dtype=torch.float64), torch.full((), 1.0 - _MEM_RT_EMA_BETA, device=dev, dtype=torch.float64))
        )
        cached = (z64, o64, ss_mul, ss_add, beta2, om_beta2)
        self._c64_cache[key] = cached
        return cached

    @property
    def _g_probe_cache(self) -> Optional[Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor]]:
        pending = getattr(self, "_g_probe_pending", None)
        if pending is not None:
            self._g_probe_pending = None
            self._g_probe_cache_val = _materialize_v22_generator_probe(pending, self)
        return getattr(self, "_g_probe_cache_val", None)

    @_g_probe_cache.setter
    def _g_probe_cache(self, val: Optional[Tuple[nn.Module, Tuple[Any, ...], Dict[str, Any], torch.Tensor]]) -> None:
        self._g_probe_pending = None
        self._g_probe_cache_val = val

    def _ensure_ema6(self, dev: torch.device) -> torch.Tensor:
        """Return persistent [8] FP32 EMA tensor on ``dev`` (slots 0..5 legacy + 6:push_sq, 7:var_gap; 0 steady-state allocs)."""
        ema6 = self._ema6_t
        if ema6 is not None and ema6.device == dev:
            return ema6
        if ema6 is not None and self._ema6_dirty:
            self._flush_ema_scalars()
        vals = (
            float(self._ema_margin_val),
            float(self._ema_rt_val),
            float(self._p_mem_val),
            float(self._ema_data_scale_val),
            float(self._ema_push_res_val),
            1.0 if self._margin_initialized_val else 0.0,
            float(self._ema_push_sq_val),
            float(self._ema_var_gap_val),
        )
        ema6 = torch.stack([torch.full((), v, device=dev, dtype=torch.float32) for v in vals])
        self._ema6_t = ema6
        return ema6

    def _sync_host_ema6_slot(self, idx: int, val: float) -> None:
        self._ema6_dirty &= ~(1 << idx)
        if self._ema6_t is not None:
            self._ema6_t[idx].fill_(float(val))

    def _has_dirty_ema6(self, idx: int) -> bool:
        return bool(self._ema6_t is not None and (self._ema6_dirty & (1 << idx)))

    def _get_ema6_slot_t(self, idx: int) -> Optional[torch.Tensor]:
        if self._ema6_t is not None and (self._ema6_dirty & (1 << idx)):
            return self._ema6_t[idx].double()
        return None

    def _set_ema6_slot_t(self, idx: int, val: Optional[torch.Tensor]) -> None:
        if val is None:
            self._ema6_dirty &= ~(1 << idx)
            return
        ema6 = self._ensure_ema6(val.device)
        ema6[idx].copy_(val.detach().to(device=ema6.device, dtype=torch.float32).reshape(()))
        self._ema6_dirty |= 1 << idx

    @property
    def _ema_margin_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(0)

    @_ema_margin_t.setter
    def _ema_margin_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(0, val)

    @property
    def _ema_rt_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(1)

    @_ema_rt_t.setter
    def _ema_rt_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(1, val)

    @property
    def _p_mem_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(2)

    @_p_mem_t.setter
    def _p_mem_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(2, val)

    @property
    def _ema_data_scale_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(3)

    @_ema_data_scale_t.setter
    def _ema_data_scale_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(3, val)

    @property
    def _ema_push_res_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(4)

    @_ema_push_res_t.setter
    def _ema_push_res_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(4, val)

    @property
    def _margin_init_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(5)

    @_margin_init_t.setter
    def _margin_init_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(5, val)

    @property
    def _ema_push_sq_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(6)

    @_ema_push_sq_t.setter
    def _ema_push_sq_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(6, val)

    @property
    def _ema_var_gap_t(self) -> Optional[torch.Tensor]:
        return self._get_ema6_slot_t(7)

    @_ema_var_gap_t.setter
    def _ema_var_gap_t(self, val: Optional[torch.Tensor]) -> None:
        self._set_ema6_slot_t(7, val)

    def _take_pending_ema_tensors(self) -> Tuple[List[str], List[torch.Tensor]]:
        keys: List[str] = []
        tens: List[torch.Tensor] = []
        ema6 = self._ema6_t
        dirty = self._ema6_dirty
        if ema6 is not None and dirty:
            ema6_d = ema6.double()
            for bit, k in (
                (0, "ema_margin"),
                (3, "ema_data_scale"),
                (4, "ema_push_res"),
                (5, "margin_initialized"),
                (1, "ema_rt"),
                (2, "p_mem"),
                (6, "ema_push_sq"),
                (7, "ema_var_gap"),
            ):
                if dirty & (1 << bit):
                    keys.append(k)
                    tens.append(ema6_d[bit])
        for k, attr in (
            ("ema_grad_sq", "_ema_grad_sq_t"),
            ("grad_sq_initialized", "_grad_sq_init_t"),
            ("_step_margin_jump", "_step_margin_jump_t"),
            ("_step_margin_cur", "_step_margin_cur_t"),
            ("_step_scale_shock", "_step_scale_shock_t"),
        ):
            t = getattr(self, attr, None)
            if t is not None:
                keys.append(k)
                tens.append(t)
        return keys, tens

    def _apply_flushed_ema_values(self, keys: List[str], vals: List[float]) -> None:
        for k, v in zip(keys, vals):
            if k == "ema_margin":
                self._ema_margin_val = float(v)
                self._ema6_dirty &= ~(1 << 0)
            elif k == "ema_data_scale":
                self._ema_data_scale_val = float(v)
                self._ema6_dirty &= ~(1 << 3)
            elif k == "ema_push_res":
                self._ema_push_res_val = float(v)
                self._ema6_dirty &= ~(1 << 4)
            elif k == "ema_push_sq":
                self._ema_push_sq_val = max(-4.0, min(100.0, float(v)))
                self._ema6_dirty &= ~(1 << 6)
            elif k == "ema_var_gap":
                self._ema_var_gap_val = max(-4.0, min(100.0, float(v)))
                self._ema6_dirty &= ~(1 << 7)
            elif k == "margin_initialized":
                self._margin_initialized_val = bool(v > 0.5)
                self._ema6_dirty &= ~(1 << 5)
            elif k == "ema_grad_sq":
                self._ema_grad_sq_val = float(v)
                self._ema_grad_sq_t = None
            elif k == "grad_sq_initialized":
                self._grad_sq_initialized_val = bool(v > 0.5)
                self._grad_sq_init_t = None
            elif k == "ema_rt":
                self._ema_rt_val = max(-1.0, min(1.0, float(v)))
                self._ema6_dirty &= ~(1 << 1)
            elif k == "p_mem":
                self._p_mem_val = max(0.0, min(1.0, float(v)))
                self._ema6_dirty &= ~(1 << 2)
            elif k == "_step_margin_jump":
                self._step_margin_jump_val = max(0.0, float(v)) if math.isfinite(v) else 0.0
                self._step_margin_jump_t = None
            elif k == "_step_margin_cur":
                self._step_margin_cur_val = float(v) if math.isfinite(v) else None
                self._step_margin_cur_t = None
            elif k == "_step_scale_shock":
                self._step_scale_shock_val = bool(v > 0.5)
                self._step_scale_shock_t = None

    def _flush_ema_scalars(self) -> None:
        keys, tens = self._take_pending_ema_tensors()
        if not tens:
            return
        vals = torch.stack(tens).tolist()
        self._apply_flushed_ema_values(keys, vals)

    @property
    def ema_margin(self) -> float:
        if self._ema6_dirty & (1 << 0):
            self._flush_ema_scalars()
        return self._ema_margin_val

    @ema_margin.setter
    def ema_margin(self, val: float) -> None:
        v = float(val)
        self._ema_margin_val = v
        self._sync_host_ema6_slot(0, v)

    @property
    def ema_data_scale(self) -> float:
        if self._ema6_dirty & (1 << 3):
            self._flush_ema_scalars()
        return self._ema_data_scale_val

    @ema_data_scale.setter
    def ema_data_scale(self, val: float) -> None:
        v = float(val)
        self._ema_data_scale_val = v
        self._sync_host_ema6_slot(3, v)

    @property
    def ema_push_res(self) -> float:
        if self._ema6_dirty & (1 << 4):
            self._flush_ema_scalars()
        return self._ema_push_res_val

    @ema_push_res.setter
    def ema_push_res(self, val: float) -> None:
        v = float(val)
        self._ema_push_res_val = v
        self._sync_host_ema6_slot(4, v)
        v_sq = min(100.0, v * v)
        self._ema_push_sq_val = v_sq
        self._sync_host_ema6_slot(6, v_sq)
        self._ema_var_gap_val = 0.0
        self._sync_host_ema6_slot(7, 0.0)

    @property
    def ema_push_sq(self) -> float:
        if self._ema6_dirty & (1 << 6):
            self._flush_ema_scalars()
        return self._ema_push_sq_val

    @ema_push_sq.setter
    def ema_push_sq(self, val: float) -> None:
        v = max(-4.0, min(100.0, float(val)))
        self._ema_push_sq_val = v
        self._sync_host_ema6_slot(6, v)

    @property
    def ema_var_gap(self) -> float:
        if self._ema6_dirty & (1 << 7):
            self._flush_ema_scalars()
        return self._ema_var_gap_val

    @property
    def ema_batch_size(self) -> float:
        return float(self._ema_batch_size)

    @ema_batch_size.setter
    def ema_batch_size(self, val: float) -> None:
        v = float(val)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("ema_batch_size must be finite and >= 0")
        self._ema_batch_size = v

    @ema_var_gap.setter
    def ema_var_gap(self, val: float) -> None:
        v = max(-4.0, min(100.0, float(val)))
        self._ema_var_gap_val = v
        self._sync_host_ema6_slot(7, v)

    @property
    def margin_initialized(self) -> bool:
        if self._ema6_dirty & (1 << 5):
            self._flush_ema_scalars()
        return self._margin_initialized_val

    @margin_initialized.setter
    def margin_initialized(self, val: bool) -> None:
        b_v = bool(val)
        self._margin_initialized_val = b_v
        self._sync_host_ema6_slot(5, 1.0 if b_v else 0.0)

    @property
    def ema_grad_sq(self) -> float:
        if self._ema_grad_sq_t is not None:
            self._flush_ema_scalars()
        return self._ema_grad_sq_val

    @ema_grad_sq.setter
    def ema_grad_sq(self, val: float) -> None:
        self._ema_grad_sq_val = float(val)
        self._ema_grad_sq_t = None

    @property
    def grad_sq_initialized(self) -> bool:
        if self._grad_sq_init_t is not None:
            self._flush_ema_scalars()
        return self._grad_sq_initialized_val

    @grad_sq_initialized.setter
    def grad_sq_initialized(self, val: bool) -> None:
        self._grad_sq_initialized_val = bool(val)
        self._grad_sq_init_t = None

    @property
    def ema_rt(self) -> float:
        if self._ema6_dirty & (1 << 1):
            self._flush_ema_scalars()
        return self._ema_rt_val

    @ema_rt.setter
    def ema_rt(self, val: float) -> None:
        v = max(-1.0, min(1.0, float(val)))
        self._ema_rt_val = v
        self._sync_host_ema6_slot(1, v)

    @property
    def p_mem(self) -> float:
        if self._ema6_dirty & (1 << 2):
            self._flush_ema_scalars()
        return self._p_mem_val

    @p_mem.setter
    def p_mem(self, val: float) -> None:
        v = max(0.0, min(1.0, float(val)))
        self._p_mem_val = v
        self._sync_host_ema6_slot(2, v)

    @property
    def ema_residual(self) -> float:
        base = super().ema_residual
        if self.margin_initialized:
            margin_res = max(0.0, abs(float(self.ema_margin)) - 0.80) * 0.25
            return max(base, margin_res)
        return base

    @property
    def rgdt_cond_initialized(self) -> bool:
        return self.t1c_cond_initialized

    @rgdt_cond_initialized.setter
    def rgdt_cond_initialized(self, val: bool) -> None:
        self.t1c_cond_initialized = bool(val)

    @property
    def rgdt_cond_ema(self) -> float:
        return self.t1c_cond_ema

    @rgdt_cond_ema.setter
    def rgdt_cond_ema(self, val: float) -> None:
        self.t1c_cond_ema = float(val)

    @torch.no_grad()
    def observe_margin_and_scale(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
        x_real: Optional[torch.Tensor] = None,
        x_fake: Optional[torch.Tensor] = None,
        *,
        c_cond: Optional[torch.Tensor] = None,
        pr_floor: float = 0.0,
    ) -> None:
        """Update checkpointed two-player critic margin, data scale, and pushforward residual EMAs (0 sync)."""
        if getattr(self, "_in_penalty", False) or getattr(self, "_in_probe", False) or getattr(self, "_in_protected_probe", False):
            return
        dev = real_logits.device
        z64, o64, ss_mul, ss_add, beta2, om_beta2 = self._get_c64_consts(dev)
        r_flat = real_logits.detach()
        if r_flat.dtype != torch.float32:
            r_flat = r_flat.float()
        f_flat = fake_logits.detach()
        if f_flat.dtype != torch.float32:
            f_flat = f_flat.float()
        r_is_vec = r_flat.ndim == 1 or (r_flat.ndim == 2 and int(r_flat.shape[1]) == 1)
        f_is_vec = f_flat.ndim == 1 or (f_flat.ndim == 2 and int(f_flat.shape[1]) == 1)
        rf_stacked: Optional[torch.Tensor] = None
        if r_is_vec and f_is_vec and r_flat.numel() == f_flat.numel():
            rf_stacked = torch.stack((r_flat.reshape(-1), f_flat.reshape(-1)), dim=0)
            rf_m = rf_stacked.mean(dim=1)
            r_mean_f, f_mean_f = rf_m[0], rf_m[1]
            margin = (r_mean_f.double() - f_mean_f.double()).clamp(-50.0, 50.0)
            r_vec = rf_stacked[0]
            f_vec = rf_stacked[1]
        else:
            if r_is_vec:
                r_vec = r_flat.reshape(-1)
                r_mean_f = r_vec.mean()
                r_m = r_mean_f.double()
            else:
                r_vec = r_flat.reshape(r_flat.shape[0], -1).mean(dim=-1) if r_flat.ndim >= 1 else r_flat.reshape(-1)
                r_mean_f = r_vec.mean()
                r_m = r_flat.mean().double()
            if f_is_vec:
                f_vec = f_flat.reshape(-1)
                f_mean_f = f_vec.mean()
                f_m = f_mean_f.double()
            else:
                f_vec = f_flat.reshape(f_flat.shape[0], -1).mean(dim=-1) if f_flat.ndim >= 1 else f_flat.reshape(-1)
                f_mean_f = f_vec.mean()
                f_m = f_flat.mean().double()
            margin = (r_m - f_m).clamp(-50.0, 50.0)

        # C6.1: Read persistent [6] EMA tensor (0 allocations on steady-state steps; FP64 compute, FP32 storage!).
        ema6 = self._ensure_ema6(dev)
        ema6_d = ema6.double()
        prev_m = ema6_d[0]
        prev_pm = ema6_d[2]
        prev2 = ema6_d[:2]

        was_init_host = bool(self._margin_initialized_val and (not (self._ema6_dirty & (1 << 5))))
        if was_init_host:
            was_init_t: Optional[torch.Tensor] = None
            prev_init = o64
        else:
            prev_init = ema6_d[5]
            was_init_t = prev_init > 0.5

        # For batch-coupled critics (BatchNorm/Dropout), separate real/fake train-mode passes confound D_real vs D_fake
        # with mini-batch statistics; once approaching the manifold (prev_pr < 0.26; 0 calls off-manifold / on dcgan_r256),
        # measure unconfounded shared-statistic D.eval() logits without mutating BN running buffers or RNG state.
        critic_ref = getattr(self, "_etc_critic_ref", None)
        critic_mod = critic_ref() if critic_ref is not None else None
        use_bn_eval = (
            critic_mod is not None
            and bool(getattr(critic_mod, "_unified_v22_has_bn", False))
            and critic_mod.training
            and isinstance(x_real, torch.Tensor)
            and isinstance(x_fake, torch.Tensor)
            and x_real.ndim >= 2
            and tuple(x_fake.shape) == tuple(x_real.shape)
            and int(x_real.shape[0]) >= 2
        )
        bn_eval_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if use_bn_eval:
            prev_pr_host = (
                float(self._ema_push_res_val)
                if (self._ema6_t is None or (self._ema6_dirty & (1 << 4)) == 0)
                else float(self.ema_push_res)
            )
            if math.isfinite(prev_pr_host) and prev_pr_host < _MEM_BN_EVAL_PUSH_HI:
                n_bn = min(_MEM_BN_EVAL_MAX_B, int(x_real.shape[0]))
                bn_x = torch.cat((x_real[:n_bn].detach(), x_fake[:n_bn].detach()), dim=0)
                if (
                    isinstance(c_cond, torch.Tensor)
                    and c_cond.ndim >= 1
                    and int(c_cond.shape[0]) >= n_bn
                ):
                    bn_c = torch.cat((c_cond[:n_bn].detach(), c_cond[:n_bn].detach()), dim=0)
                    bn_args: Tuple[Any, ...] = (bn_x, bn_c)
                else:
                    bn_args = (bn_x,)
                try:
                    out_ev = _eval_v22_probe_forward(
                        critic_mod,
                        bn_args,
                        {},
                        self,
                    )
                except Exception:
                    out_ev = None
                if (
                    isinstance(out_ev, torch.Tensor)
                    and out_ev.ndim >= 1
                    and int(out_ev.shape[0]) == 2 * n_bn
                ):
                    r_ev = out_ev[:n_bn].reshape(n_bn, -1).mean(dim=-1)
                    f_ev = out_ev[n_bn:].reshape(n_bn, -1).mean(dim=-1)
                    bn_eval_pair = (r_ev, f_ev)

        if x_real is not None and x_real.numel() > 0:
            self.observe_scale(x_real, x_fake, c_cond=c_cond)

        if bn_eval_pair is not None:
            r_rt, f_rt = bn_eval_pair
            rf_ev = torch.stack((r_rt, f_rt), dim=0)
            rf_ev_m = rf_ev.mean(dim=1)
            mid = rf_ev_m.mean()
            sgn_ev = torch.sign(rf_ev - mid).mean(dim=1)
            rt_d = (0.5 * (sgn_ev[0] - sgn_ev[1])).double()
            m_mem_raw: Optional[torch.Tensor] = (rf_ev_m[0] - rf_ev_m[1]).double().clamp(-50.0, 50.0)
        elif rf_stacked is not None:
            mid = 0.5 * (r_mean_f + f_mean_f)
            sgn_rf = torch.sign(rf_stacked - mid).mean(dim=1)
            rt_d = (0.5 * (sgn_rf[0] - sgn_rf[1])).double()
            m_mem_raw = None
        else:
            mid = 0.5 * (r_mean_f + f_mean_f)
            rt_d = (0.5 * (torch.sign(r_vec - mid).mean() + torch.sign(-(f_vec - mid)).mean())).double()
            m_mem_raw = None

        # Vectorized [2] update for (ema_margin, ema_rt) + C5 sigmoid-gauge tanh margin jump:
        # 4*|tanh(m/4) - tanh(m_bar/4)| matches |m - m_bar| near equilibrium while remaining bounded in deep saturation!
        # For ultra-small batches (B < 8), scale ema_rt decay and p_mem PI gains by s_rt = B / 8 directly from d_real's
        # batch size (zero lag, zero new state) for exact constant-160-sample variance across B=2, 4, 8 (0.00e+00 for B >= 8).
        # On unconditioned small-B runs (EXP3 B=2,4), also match ema_margin decay to s_rt and offset the O(1/B) positive
        # Jensen floor in pr=sqrt(max(0,new_q)) so finite-batch residual jitter never trips the _MEM_PUSH_HI=0.22 cliff
        # into a p_mem/Cov-R1 limit-cycle sawtooth (0.00e+00 on all B >= 8 and all conditioned tasks).
        b_obs = int(r_vec.shape[0])
        is_cond_obs = bool(getattr(self, "t1c_cond_initialized", False))
        if 0 < b_obs < 8:
            s_rt = float(b_obs) / 8.0
            om_rt_eff = (1.0 - _MEM_RT_EMA_BETA) * s_rt
            om_m_eff = 0.10 if is_cond_obs else (0.10 * s_rt)
            b2_eff = prev2.new_tensor((1.0 - om_m_eff, 1.0 - om_rt_eff))
            om2_eff = prev2.new_tensor((om_m_eff, om_rt_eff))
        else:
            s_rt = 1.0
            b2_eff = beta2
            om2_eff = om_beta2
        cur2 = torch.stack((margin, rt_d))
        fin2 = torch.isfinite(cur2)
        j_tanh = 4.0 * (torch.tanh(margin * 0.25) - torch.tanh(prev_m * 0.25)).abs()
        if was_init_host:
            upd2 = b2_eff * prev2 + om2_eff * cur2
            next2 = torch.where(fin2, upd2, prev2)
            m_ema, ema_rt_raw = next2.unbind(0)
            self._step_margin_jump_t = torch.where(fin2[0], j_tanh, z64)
        else:
            assert was_init_t is not None
            upd2 = torch.where(was_init_t, b2_eff * prev2 + om2_eff * cur2, cur2)
            next2 = torch.where(fin2, upd2, prev2)
            m_ema, ema_rt_raw = next2.unbind(0)
            self._step_margin_jump_t = torch.where(was_init_t & fin2[0], j_tanh, z64)
            ema6[5].copy_(torch.where(fin2[0], o64, prev_init))
            self._ema6_dirty |= 1 << 5
        self._step_margin_cur_t = margin
        self._step_margin_cur_val = None
        self._step_margin_jump_val = 0.0
        self._step_margin_observed = True
        ema_rt = ema_rt_raw.clamp(-1.0, 1.0)

        pr_val = ema6[4].double()
        if bool(getattr(self, "t1c_cond_initialized", False)):
            cema = float(getattr(self, "t1c_cond_ema", 0.0))
            if math.isfinite(cema) and cema > 0.0:
                pr_val = torch.maximum(pr_val, pr_val.new_full((), 0.30 * cema))
        if pr_floor > 0.0 and math.isfinite(pr_floor):
            pr_val = torch.maximum(pr_val, pr_val.new_full((), float(pr_floor)))
        m_val = m_mem_raw if m_mem_raw is not None else m_ema
        m_abs = m_val.abs()

        # F2 packed [4] smoothstep (8 ops total vs ~38 ops across 4 separate _etc_smoothstep01_t calls):
        pr_eff = (pr_val - 0.06 * (1.0 - s_rt)) if (s_rt < 1.0 and (not is_cond_obs)) else pr_val
        g_in = torch.stack((pr_eff, m_abs, m_val, m_val)) * ss_mul + ss_add
        g_t = g_in.clamp(0.0, 1.0)
        g_ss = torch.where(torch.isfinite(g_in), g_t * g_t * (3.0 - 2.0 * g_t), z64)
        g_pr, g_m_hi, g_m_lo, g_starved = g_ss.unbind(0)

        g_eq = g_pr * g_m_hi
        rt_target_base = _MEM_BN_RT_TARGET if bn_eval_pair is not None else _MEM_RT_TARGET
        rt_hold_lo = _MEM_BN_RT_HOLD_LO if bn_eval_pair is not None else _MEM_RT_HOLD_LO
        r_target_eff = rt_target_base + _MEM_MARGIN_SLOPE * torch.relu(m_abs - _MEM_MARGIN_KNEE)
        err_up = ema_rt - r_target_eff
        err_lo = ema_rt - rt_hold_lo
        eta_up_eff = _MEM_ETA_UP * s_rt
        eta_dn_hold_eff = _MEM_ETA_DOWN_HOLD * s_rt
        eta_dn_fast_eff = _MEM_ETA_DOWN_FAST * s_rt
        off_relax_eff = _MEM_OFF_RELAX * s_rt
        dp_up = (g_eq * g_m_lo) * (eta_up_eff * err_up)
        dp_dn = g_eq * (eta_dn_hold_eff * err_up + torch.where(err_lo < 0.0, eta_dn_fast_eff * err_lo, z64))
        dp_starved = g_starved * (-off_relax_eff * prev_pm)
        dp_in = torch.where(err_up >= 0.0, dp_up + dp_starved, torch.minimum(dp_dn, dp_starved))
        new_pm = (prev_pm + torch.where(g_eq > 0.0, dp_in, -off_relax_eff * prev_pm)).clamp(0.0, 1.0)
        new_pm_safe = torch.where(torch.isfinite(new_pm), new_pm, prev_pm)
        ema6[:3].copy_(torch.stack((m_ema, ema_rt, new_pm_safe)).float())
        self._ema6_dirty |= (1 << 0) | (1 << 1) | (1 << 2)

    @torch.no_grad()
    def observe_scale(
        self,
        x_real: torch.Tensor,
        x_fake: Optional[torch.Tensor] = None,
        *,
        c_cond: Optional[torch.Tensor] = None,
    ) -> None:
        """Update checkpointed data scale and unbiased pushforward residual EMAs (0 sync, weakref+version dedup)."""
        if getattr(self, "_in_penalty", False) or getattr(self, "_in_probe", False) or getattr(self, "_in_protected_probe", False):
            return
        if x_real is None or x_real.numel() == 0:
            return
        step_tag = int(getattr(self, "observed_steps", 0))
        xr_ver = int(getattr(x_real, "_version", 0))
        xf_ver = int(getattr(x_fake, "_version", 0)) if x_fake is not None else -1
        xc_ver = int(getattr(c_cond, "_version", 0)) if isinstance(c_cond, torch.Tensor) else -1
        last_key = getattr(self, "_last_observe_scale_key", None)
        if last_key is not None:
            lk_step, lk_ref_r, lk_vr, lk_ref_f, lk_vf, _, lk_ref_c, lk_vc = last_key
            if (
                lk_step == step_tag
                and lk_vr == xr_ver
                and lk_ref_r() is x_real
                and (
                    (x_fake is None and lk_ref_f is None)
                    or (x_fake is not None and lk_ref_f is not None and lk_vf == xf_ver and lk_ref_f() is x_fake)
                )
                and (
                    (not isinstance(c_cond, torch.Tensor) and lk_ref_c is None)
                    or (
                        isinstance(c_cond, torch.Tensor)
                        and lk_ref_c is not None
                        and lk_vc == xc_ver
                        and lk_ref_c() is c_cond
                    )
                )
            ):
                self._step_scale_observed = True
                return

        dev = x_real.device
        z64, o64 = self._get_c64_consts(dev)[:2]
        xr_raw = x_real.detach().reshape(x_real.shape[0], -1)
        xr = xr_raw if xr_raw.dtype == torch.float32 else xr_raw.float()
        b_sz = int(xr.shape[0])
        dim_s = int(xr.shape[1])
        prev_b_ema = float(getattr(self, "_ema_batch_size", 0.0))
        self._ema_batch_size = float(b_sz) if prev_b_ema <= 0.0 else (0.75 * prev_b_ema + 0.25 * float(b_sz))
        has_fake_pair = (
            x_fake is not None
            and x_fake.ndim >= 2
            and int(x_fake.shape[0]) == b_sz
            and int(x_fake.numel()) == int(x_real.numel())
        )
        xf: Optional[torch.Tensor] = None
        if has_fake_pair:
            assert x_fake is not None
            xf_raw = x_fake.detach().reshape(x_fake.shape[0], -1)
            xf = xf_raw if xf_raw.dtype == torch.float32 else xf_raw.float()

        use_sparse_check = dim_s >= 128 and not _has_spatial_dims(x_real)
        xrf_stacked: Optional[torch.Tensor] = None
        if xf is not None and not use_sparse_check:
            # F2 + D3 stacked FP32 [2, B, D] reductions (ema6 stores FP32, eliminating 6 redundant .double()/.float() casts):
            xrf_stacked = torch.stack((xr, xf), dim=0)
            sc_both = (xrf_stacked * xrf_stacked).sum(dim=-1).mean(dim=-1).sqrt()
            sc_real_raw, sc_fake_raw = sc_both.unbind(0)
            sc = torch.where(sc_real_raw <= (1e-12 * sc_fake_raw), sc_fake_raw, sc_real_raw).clamp_min(1e-12)
        else:
            if use_sparse_check:
                obs_rate = (xr != 0).float().mean()
                is_sparse = (obs_rate < 0.50) & (obs_rate > 1e-4)
                p_eff = torch.where(is_sparse, obs_rate.clamp_min(1e-4), obs_rate.new_ones(()))
                sc_real_raw = ((xr * xr).sum(dim=-1).mean() / p_eff).clamp_min(0.0).sqrt()
            else:
                sc_real_raw = (xr * xr).sum(dim=-1).mean().sqrt()
            if xf is not None:
                sc_fake_raw = (xf * xf).sum(dim=-1).mean().sqrt()
                sc = torch.where(sc_real_raw <= (1e-12 * sc_fake_raw), sc_fake_raw, sc_real_raw).clamp_min(1e-12)
            else:
                sc = sc_real_raw.clamp_min(1e-12)
        fin_sc = torch.isfinite(sc)

        ema6 = self._ensure_ema6(dev)
        prev_sc, prev_pr_init = ema6[3:5].unbind(0)
        prev_q_init, prev_v_init = ema6[6:8].unbind(0)

        if step_tag > 0:
            ds_ratio_s = sc / prev_sc.clamp_min(1e-30)
            ds_shift_s = torch.maximum(ds_ratio_s, 1.0 / ds_ratio_s.clamp_min(1e-30))
            self._step_scale_shock_t = torch.where(
                fin_sc & (prev_sc > 1e-30) & (ds_shift_s > 1.5),
                o64,
                z64,
            )
            self._step_scale_shock_val = False
        else:
            self._step_scale_shock_t = None
            self._step_scale_shock_val = False

        sc_cap = sc if step_tag == 0 else sc.clamp(min=prev_sc * 0.25, max=prev_sc * 4.0)
        cand_sc = sc if step_tag == 0 else (0.95 * prev_sc + 0.05 * sc_cap)
        new_sc = torch.where(fin_sc, cand_sc, prev_sc)

        if xf is not None:
            has_carrier_cond = (
                isinstance(c_cond, torch.Tensor)
                and c_cond.is_floating_point()
                and c_cond.ndim >= 2
                and int(c_cond.shape[0]) == b_sz
                and int(c_cond.numel()) == int(xr.numel())
            )
            if b_sz >= 64 and not has_carrier_cond:
                # Preserve exact calibrated B>=64 plug-in push_res scale (bit-exact with stock unified_v22).
                if xrf_stacked is not None:
                    m_both = xrf_stacked.mean(dim=1)
                    mean_gap = (m_both[1] - m_both[0]).norm()
                    s_both = xrf_stacked.flatten(1).std(dim=1)
                    std_gap = (s_both[1] - s_both[0]).abs()
                else:
                    mean_gap = (xf.mean(dim=0) - xr.mean(dim=0)).norm()
                    std_gap = (xf.std() - xr.std()).abs()
                rel_gap = ((mean_gap + 0.5 * std_gap) / new_sc.clamp_min(1e-12)).clamp_max(10.0)
                cand_pr = rel_gap if step_tag == 0 else (0.92 * prev_pr_init + 0.08 * rel_gap)
                new_pr = torch.where(torch.isfinite(rel_gap), cand_pr, prev_pr_init)
                ema6[3:5].copy_(torch.stack((new_sc, new_pr)))
                self._ema6_dirty |= (1 << 3) | (1 << 4)
            else:
                is_carrier: Optional[torch.Tensor] = None
                if has_carrier_cond and b_sz >= 2:
                    assert c_cond is not None
                    c_flat = c_cond.detach().reshape(b_sz, -1)
                    c_f = c_flat if c_flat.dtype == torch.float32 else c_flat.float()
                    if c_f.device != dev:
                        c_f = c_f.to(device=dev)
                    cc = (c_f * c_f).sum(dim=-1).mean()
                    alpha_c = ((xr * c_f).sum(dim=-1).mean() / cc.clamp_min(1e-12)).clamp(0.0, 1.5)
                    xr_res = xr - alpha_c * c_f
                    xf_res = xf - alpha_c * c_f
                    sc_r_res = (xr_res * xr_res).sum(dim=-1).mean().sqrt()
                    is_carrier = (
                        torch.isfinite(cc)
                        & torch.isfinite(sc_r_res)
                        & (cc > 1e-12)
                        & (sc_r_res > 1e-12)
                        & (sc_r_res < (0.70 * sc_real_raw))
                    )
                    xr_eff = torch.where(is_carrier, xr_res, xr)
                    xf_eff = torch.where(is_carrier, xf_res, xf)
                    sc_eff = torch.where(is_carrier, sc_r_res, new_sc).clamp_min(1e-12)
                else:
                    xr_eff = xr
                    xf_eff = xf
                    sc_eff = new_sc.clamp_min(1e-12)

                if b_sz >= 2:
                    mr = xr_eff.mean(dim=0)
                    mf = xf_eff.mean(dim=0)
                    inv_bm1 = 1.0 / float(b_sz - 1)
                    vr = (xr_eff - mr).square().sum() * inv_bm1
                    vf = (xf_eff - mf).square().sum() * inv_bm1
                    sc_sq = (sc_eff * sc_eff).clamp_min(1e-24)
                    # Debias excess finite-sample variance relative to calibrated B_ref=128 Nash floor (0.125):
                    # clears _MEM_PUSH_LO=0.17 & _SPIKE_LOCK_PUSH_LO=0.15 without falsely tripping _CRITIC_EQ_PUSH_HI=0.042.
                    excess_inv_b = max(0.0, (1.0 / float(b_sz)) - (1.0 / 128.0))
                    q_mean = (((mf - mr).square().sum() - (vr + vf) * excess_inv_b) / sc_sq).clamp(-4.0, 100.0)
                    d_var = ((vf - vr) / sc_sq).clamp(-4.0, 100.0)
                    is_uncond_sb = b_sz < 8 and c_cond is None and (not bool(getattr(self, "t1c_cond_initialized", False)))
                    if is_uncond_sb:
                        alpha_q = 0.08 * ((float(b_sz) / 8.0) ** 2)
                    elif b_sz < 8:
                        alpha_q = 0.08 * ((float(b_sz) / 8.0) ** 1.5)
                    else:
                        alpha_q = 0.08
                    cand_q = q_mean if step_tag == 0 else ((1.0 - alpha_q) * prev_q_init + alpha_q * q_mean)
                    cand_v = d_var if step_tag == 0 else ((1.0 - alpha_q) * prev_v_init + alpha_q * d_var)
                    fin_qv = torch.isfinite(q_mean) & torch.isfinite(d_var)
                    new_q = torch.where(fin_qv, cand_q, prev_q_init)
                    new_v = torch.where(fin_qv, cand_v, prev_v_init)
                    dim_s = max(1, int(xr_eff.shape[1]))
                    inv_sqrt_d = 1.0 / math.sqrt(float(dim_s))
                    std_rel = ((1.0 + new_v).clamp_min(0.0).sqrt() - 1.0).abs()
                    u_col = ((std_rel - 0.22) * (1.0 / 0.25)).clamp(0.0, 1.0)
                    g_col = u_col * u_col * (3.0 - 2.0 * u_col)
                    var_term = (0.5 * inv_sqrt_d + 0.5 * (1.0 - inv_sqrt_d) * g_col) * std_rel
                    rel_gap_deb = (new_q.clamp_min(0.0).sqrt() + var_term).clamp_max(10.0)
                    if b_sz >= 64 and is_carrier is not None:
                        mean_gap_st = (xf.mean(dim=0) - xr.mean(dim=0)).norm()
                        std_gap_st = (xf.std() - xr.std()).abs()
                        rel_gap_st = ((mean_gap_st + 0.5 * std_gap_st) / new_sc.clamp_min(1e-12)).clamp_max(10.0)
                        rel_gap = torch.where(is_carrier, rel_gap_deb, rel_gap_st)
                    else:
                        rel_gap = rel_gap_deb
                    cand_pr = rel_gap if step_tag == 0 else (0.92 * prev_pr_init + 0.08 * rel_gap)
                    new_pr = torch.where(torch.isfinite(rel_gap), cand_pr, prev_pr_init)
                    ema6[3:5].copy_(torch.stack((new_sc, new_pr)))
                    ema6[6:8].copy_(torch.stack((new_q, new_v)))
                    self._ema6_dirty |= (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7)
                else:
                    mean_gap = (xf_eff - xr_eff).norm()
                    std_gap = (xf_eff.std() - xr_eff.std()).abs() if xr_eff.numel() > 1 else mean_gap.new_zeros(())
                    rel_gap = ((mean_gap + 0.5 * std_gap) / sc_eff).clamp_max(10.0)
                    cand_pr = rel_gap if step_tag == 0 else (0.92 * prev_pr_init + 0.08 * rel_gap)
                    new_pr = torch.where(torch.isfinite(rel_gap), cand_pr, prev_pr_init)
                    ema6[3:5].copy_(torch.stack((new_sc, new_pr)))
                    self._ema6_dirty |= (1 << 3) | (1 << 4)
        else:
            ema6[3].copy_(new_sc)
            self._ema6_dirty |= 1 << 3

        self._step_scale_observed = True
        try:
            ref_r_new = weakref.ref(x_real)
            ref_f_new = weakref.ref(x_fake) if x_fake is not None else None
            ref_c_new = weakref.ref(c_cond) if isinstance(c_cond, torch.Tensor) else None
        except TypeError:
            self._last_observe_scale_key = None
        else:
            # Preserve bool(xf is not None) at index [5] (consumed by prior.py pullback dedup checks).
            self._last_observe_scale_key = (
                step_tag,
                ref_r_new,
                xr_ver,
                ref_f_new,
                xf_ver,
                bool(xf is not None),
                ref_c_new,
                xc_ver,
            )

    @torch.no_grad()
    def observe_spatial_contrast_features(self, feat_2d: torch.Tensor) -> torch.Tensor:
        """Accumulate small-B (B < 8) unique spatial-contrast features into a checkpointed FIFO ring (N <= 16)."""
        if not isinstance(feat_2d, torch.Tensor) or feat_2d.ndim != 2 or int(feat_2d.shape[0]) < 1:
            return feat_2d
        b_n = int(feat_2d.shape[0])
        if b_n >= 8:
            return feat_2d
        dim = int(feat_2d.shape[1])
        if dim < 1:
            return feat_2d
        dev = feat_2d.device
        ring = getattr(self, "_contrast_ring", None)
        has_valid_ring = (
            isinstance(ring, dict)
            and ring.get("dim") == dim
            and isinstance(ring.get("data"), torch.Tensor)
            and ring["data"].ndim == 2
            and int(ring["data"].shape[1]) == dim
        )
        critic_ref = getattr(self, "_etc_critic_ref", None)
        critic_mod = critic_ref() if critic_ref is not None else None
        read_only = (
            getattr(self, "_in_probe", False)
            or getattr(self, "_in_protected_probe", False)
            or getattr(self, "_in_penalty", False)
            or (critic_mod is not None and not critic_mod.training)
        )
        if read_only:
            if has_valid_ring:
                assert ring is not None
                buf = ring["data"]
                return buf if (buf.device == dev and buf.dtype == torch.float32) else buf.to(device=dev, dtype=torch.float32)
            return feat_2d
        rows = feat_2d.detach().to(dtype=torch.float32)
        prev_buf: Optional[torch.Tensor] = None
        if has_valid_ring:
            assert ring is not None
            prev_buf = ring["data"]
            if prev_buf.device != dev or prev_buf.dtype != torch.float32:
                prev_buf = prev_buf.to(device=dev, dtype=torch.float32)
        # Scale-invariant deduplication (1e-6 * RMS) prevents finite-pool repeat rows from causing d_nn==0 -> t1c_ot blips.
        # Uses index_select (avoiding CUDA nonzero under torch.use_deterministic_algorithms(True)).
        row_rms = rows.square().sum(dim=-1).mean().sqrt()
        if prev_buf is not None:
            ref_rms = torch.maximum(prev_buf.square().sum(dim=-1).mean().sqrt(), row_rms).clamp_min(1e-12)
            dup_tol = 1e-6 * ref_rms
            keep_mask = torch.cdist(rows, prev_buf, p=2.0).amin(dim=1) > dup_tol
        else:
            dup_tol = 1e-6 * row_rms.clamp_min(1e-12)
            keep_mask = torch.ones((b_n,), device=dev, dtype=torch.bool)
        if b_n > 1:
            d_self = torch.cdist(rows, rows, p=2.0)
            lower_tri = torch.tril(torch.ones((b_n, b_n), device=dev, dtype=torch.bool), diagonal=-1)
            keep_mask = keep_mask & (~((d_self <= dup_tol) & lower_tri).any(dim=1))
        keep_idx = [i for i, keep in enumerate(keep_mask.tolist()) if keep]
        if len(keep_idx) == b_n:
            fresh_rows: Optional[torch.Tensor] = rows
        elif keep_idx:
            fresh_rows = rows.index_select(0, torch.tensor(keep_idx, device=dev, dtype=torch.long))
        else:
            fresh_rows = None
        if prev_buf is not None:
            if fresh_rows is not None:
                merged = torch.cat((prev_buf, fresh_rows), dim=0)
                if int(merged.shape[0]) > _CONTRAST_RING_MAX_SAMPLES:
                    merged = merged[-_CONTRAST_RING_MAX_SAMPLES:].contiguous()
            else:
                merged = prev_buf
        else:
            merged = (
                fresh_rows[-_CONTRAST_RING_MAX_SAMPLES:].contiguous()
                if fresh_rows is not None
                else rows[:1].contiguous()
            )
        self._contrast_ring = {"dim": dim, "data": merged}
        return merged

    def clear_transient_captures(self) -> None:
        if hasattr(self, "_live_captures") and self._live_captures:
            _clear_live_capture_entries(self._live_captures)
        self._last_probe_actual_input = None
        self._step_margin_jump_t = None
        self._step_margin_cur_t = None
        self._step_scale_shock_t = None
        self._step_margin_jump_val = 0.0
        self._step_margin_cur_val = None
        self._step_scale_shock_val = False
        self._step_margin_observed = False
        self._g_root_in_flight = False
        if hasattr(self, "_g_submod_probes") and self._g_submod_probes:
            self._g_submod_probes.clear()
        self._g_xfake_grad_box = None
        self._g_xfake_meta = None
        self._g_xfake_tensor_ref = None

    def clear_step_probes(self) -> None:
        if hasattr(self, "_d_probe_list") and self._d_probe_list:
            self._d_probe_list.clear()

    def _unified_v22_packet(self) -> Dict[str, Any]:
        etc_ring_pkt: Optional[Dict[str, Any]] = None
        etc_ring = getattr(self, "_etc_ring", None)
        if isinstance(etc_ring, dict) and isinstance(etc_ring.get("data"), torch.Tensor):
            etc_ring_pkt = {
                "shape": tuple(int(s) for s in etc_ring["shape"]),
                "data": etc_ring["data"].detach().cpu().clone(),
            }
        contrast_ring_pkt: Optional[Dict[str, Any]] = None
        contrast_ring = getattr(self, "_contrast_ring", None)
        if isinstance(contrast_ring, dict) and isinstance(contrast_ring.get("data"), torch.Tensor):
            contrast_ring_pkt = {
                "dim": int(contrast_ring["dim"]),
                "data": contrast_ring["data"].detach().cpu().clone(),
            }
        return {
            **self._t1c_packet(),
            "step_scale": float(self._step_scale),
            "ema_margin": float(self.ema_margin),
            "ema_data_scale": float(self.ema_data_scale),
            "ema_push_res": float(self.ema_push_res),
            "ema_push_sq": float(self.ema_push_sq),
            "ema_var_gap": float(self.ema_var_gap),
            "margin_initialized": bool(self.margin_initialized),
            "ema_grad_sq": float(self.ema_grad_sq),
            "grad_sq_initialized": bool(self.grad_sq_initialized),
            "g_func_gain": float(self._g_func_gain),
            "etc_phase": float(self.etc_phase),
            "etc_ring": etc_ring_pkt,
            "contrast_ring": contrast_ring_pkt,
            "ema_rt": float(self.ema_rt),
            "p_mem": float(self.p_mem),
            "d_action_acc": float(self.d_action_acc),
            "d_amort_count": float(self.d_amort_count),
            "ema_batch_size": float(self._ema_batch_size),
            "cond_seed_gate": float(self._t1c_cond_seed_gate),
            "cond_fiber_bank": self.cond_fiber_bank.to_packet(),
        }

    def prepare_step_etc(self, x_real: Any) -> None:
        """Prepare deterministic phi-keyed half-batch Empirical-Tangent Gaussian Convolution for one step."""
        self.clear_step_etc()
        self.etc_phase = (float(self.etc_phase) + _ETC_GOLDEN_CONJ) % 1.0
        if (
            not isinstance(x_real, torch.Tensor)
            or not x_real.is_floating_point()
            or x_real.ndim < 2
            or int(x_real.shape[0]) < 2
            or int(x_real[0].numel()) < 1
        ):
            return
        b_raw = int(x_real.shape[0])
        elem_dim_raw = int(x_real[0].numel())
        x_source = x_real
        if b_raw < 6:
            if elem_dim_raw > _ETC_RING_MAX_DIM:
                return
            x_shape = tuple(int(s) for s in x_real.shape[1:])
            ring_dtype = torch.float16 if x_real.device.type == "cuda" else torch.float32
            x_push = x_real.detach().to(dtype=ring_dtype)
            ring = getattr(self, "_etc_ring", None)
            prev_buf: Optional[torch.Tensor] = None
            if (
                isinstance(ring, dict)
                and ring.get("shape") == x_shape
                and isinstance(ring.get("data"), torch.Tensor)
                and ring["data"].ndim == x_push.ndim
                and tuple(int(s) for s in ring["data"].shape[1:]) == x_shape
            ):
                prev_buf = ring["data"]
                if prev_buf.device != x_push.device or prev_buf.dtype != ring_dtype:
                    prev_buf = prev_buf.to(device=x_push.device, dtype=ring_dtype)
            # Scale-invariant deduplication (1e-6 * RMS) prevents finite-pool/epoch-boundary repeat rows
            # inside the 16-sample small-B ETC ring from tripping dup_2 > _ETC_DUP_MAX (0.05) and killing ETC.
            # Uses index_select (avoiding CUDA nonzero under torch.use_deterministic_algorithms(True)).
            push_flat = x_push.float().reshape(b_raw, -1)
            push_rms = push_flat.square().sum(dim=-1).mean().sqrt()
            if prev_buf is not None and int(prev_buf.shape[0]) > 0:
                prev_flat = prev_buf.float().reshape(int(prev_buf.shape[0]), -1)
                ref_rms = torch.maximum(prev_flat.square().sum(dim=-1).mean().sqrt(), push_rms).clamp_min(1e-12)
                dup_tol = 1e-6 * ref_rms
                keep_mask = torch.cdist(push_flat, prev_flat, p=2.0).amin(dim=1) > dup_tol
            else:
                dup_tol = 1e-6 * push_rms.clamp_min(1e-12)
                keep_mask = torch.ones((b_raw,), device=x_push.device, dtype=torch.bool)
            if b_raw > 1:
                d_self = torch.cdist(push_flat, push_flat, p=2.0)
                lower_tri = torch.tril(torch.ones((b_raw, b_raw), device=x_push.device, dtype=torch.bool), diagonal=-1)
                keep_mask = keep_mask & (~((d_self <= dup_tol) & lower_tri).any(dim=1))
            keep_idx = [i for i, keep in enumerate(keep_mask.tolist()) if keep]
            if len(keep_idx) == b_raw:
                fresh_push: Optional[torch.Tensor] = x_push
            elif keep_idx:
                fresh_push = x_push.index_select(0, torch.tensor(keep_idx, device=x_push.device, dtype=torch.long))
            else:
                fresh_push = None
            if prev_buf is not None:
                if fresh_push is not None:
                    merged = torch.cat((prev_buf, fresh_push), dim=0)
                    if int(merged.shape[0]) > _ETC_RING_MAX_SAMPLES:
                        merged = merged[-_ETC_RING_MAX_SAMPLES:].contiguous()
                else:
                    merged = prev_buf
            else:
                merged = (
                    fresh_push[-_ETC_RING_MAX_SAMPLES:].contiguous()
                    if fresh_push is not None
                    else x_push[:1].contiguous()
                )
            self._etc_ring = {"shape": x_shape, "data": merged}
            x_source = merged
            if int(x_source.shape[0]) < 6:
                return
        ema_pr = (
            float(self._ema_push_res_val)
            if (self._ema6_t is None or (self._ema6_dirty & (1 << 4)) == 0)
            else float(self.ema_push_res)
        )
        if not math.isfinite(ema_pr):
            return
        g_onman = _etc_smoothstep01((_ETC_PUSH_HI - ema_pr) / (_ETC_PUSH_HI - _ETC_PUSH_LO))
        if g_onman <= 0.0:
            return
        pm_val = (
            float(self._p_mem_val)
            if (self._ema6_t is None or (self._ema6_dirty & (1 << 2)) == 0)
            else float(self.p_mem)
        )
        if not math.isfinite(pm_val) or pm_val <= 0.0:
            return
        p_etc = min(1.0, _MEM_ETC_GAIN * pm_val)
        with torch.no_grad():
            b = int(x_source.shape[0])
            half = b // 2
            if half < 3:
                return
            x_det = x_source.detach()
            elem_dim = int(x_det[0].numel())
            if elem_dim <= _ETC_FLAT_MAX_DIM:
                feat = x_det.reshape(b, -1).float()
            else:
                feat = project_transport_features(x_det, max_spatial=8).float()
            if feat.ndim != 2 or int(feat.shape[0]) != b:
                feat = x_det.reshape(b, -1).float()
            # P3G-6: Compute ETC stats FIRST & short-circuit BEFORE gathering v_a/v_b chords when eff_rho == 0!
            nn_idx_2, med_2, dup_2, rnn_2 = _etc_both_half_stats(feat, half)
            ok_2 = torch.isfinite(med_2) & (med_2 > 1e-12) & (dup_2 <= _ETC_DUP_MAX)
            both_ok = ok_2.all()
            g_2 = torch.where(ok_2, _etc_smoothstep01_t((rnn_2 - _ETC_RNN_LO) / _ETC_RNN_WIDTH), med_2.new_zeros(()))
            g_sp = 0.5 * g_2.sum()
            eff_rho_t = torch.where(both_ok, g_sp * (_ETC_BASE_RHO * g_onman * p_etc), g_sp.new_zeros(()))
            if float(eff_rho_t.item()) <= 0.0:
                return
            flat_2 = x_det[: 2 * half].float().reshape(2, half, -1)
            v_a = flat_2[0].index_select(0, nn_idx_2[0]) - flat_2[0]
            v_b = flat_2[1].index_select(0, nn_idx_2[1]) - flat_2[1]
            v_ok = torch.isfinite(v_a).all() & torch.isfinite(v_b).all()
            self._etc_v_a = torch.where(v_ok, v_a, torch.zeros_like(v_a))
            self._etc_v_b = torch.where(v_ok, v_b, torch.zeros_like(v_b))
            self._etc_eff_rho = torch.where(v_ok, eff_rho_t, eff_rho_t.new_zeros(()))
            self._etc_shape = tuple(int(s) for s in x_det.shape[1:])
            self._etc_call_salt = 0
            self._etc_active = True

    def clear_step_etc(self) -> None:
        """Clear all transient per-step ETC buffers and any stashed critic input keys."""
        self._etc_active = False
        self._etc_v_a = None
        self._etc_v_b = None
        self._etc_eff_rho = None
        self._etc_shape = None
        self._etc_call_salt = 0
        critic_ref = getattr(self, "_etc_critic_ref", None)
        if critic_ref is not None:
            critic_mod = critic_ref()
            if critic_mod is not None:
                if getattr(critic_mod, "_v22_etc_raw_x", None) is not None:
                    critic_mod._v22_etc_raw_x = None
                if getattr(critic_mod, "_v22_etc_own_source_key", False):
                    critic_mod._v22_etc_own_source_key = False
                    critic_mod._t2_pending_source_key = None

    def restore_device_state(self, device: torch.device) -> None:
        super().restore_device_state(device)

    def _restore_unified_v22_packet(self, packet: Dict[str, Any]) -> None:
        _validate_unified_v22_packet(packet)
        t1c_sub = {k: packet[k] for k in _T1C_PACKET_KEYS}
        if "atomic_ledger" in packet:
            t1c_sub["atomic_ledger"] = packet["atomic_ledger"]
        self._restore_t1c_packet(t1c_sub)
        self._step_scale = float(packet["step_scale"])
        self.ema_margin = float(packet["ema_margin"])
        self.ema_data_scale = float(packet["ema_data_scale"])
        self.ema_push_res = float(packet["ema_push_res"])
        self.ema_push_sq = float(packet["ema_push_sq"])
        self.ema_var_gap = float(packet["ema_var_gap"])
        self.margin_initialized = bool(packet["margin_initialized"])
        self.ema_grad_sq = float(packet["ema_grad_sq"])
        self.grad_sq_initialized = bool(packet["grad_sq_initialized"])
        self._g_func_gain = float(packet["g_func_gain"])
        self.etc_phase = float(packet["etc_phase"])
        etc_ring_pkt = packet["etc_ring"]
        self._etc_ring = (
            {"shape": tuple(int(s) for s in etc_ring_pkt["shape"]), "data": etc_ring_pkt["data"].detach().cpu().clone()}
            if etc_ring_pkt is not None
            else None
        )
        contrast_ring_pkt = packet["contrast_ring"]
        self._contrast_ring = (
            {"dim": int(contrast_ring_pkt["dim"]), "data": contrast_ring_pkt["data"].detach().cpu().clone()}
            if contrast_ring_pkt is not None
            else None
        )
        self.ema_rt = float(packet["ema_rt"])
        self.p_mem = float(packet["p_mem"])
        self.d_action_acc = float(packet["d_action_acc"])
        self.d_amort_count = float(packet["d_amort_count"])
        self._ema_batch_size = float(packet["ema_batch_size"])
        self._t1c_cond_seed_gate = float(packet["cond_seed_gate"])
        self._ema6_t = None
        self._ema6_dirty = 0
        self.cond_fiber_bank.load_packet(packet["cond_fiber_bank"])
        self._t1c_disc_gate = 0.0
        self._simplicial_step = False
        self._step_scale_observed = False
        self.clear_transient_captures()
        self.clear_step_etc()
        self._live_captures = []
        self._d_probe_list = []
        self._g_probe_cache = None
        self._singular_manifold_cache = None
        self._v22_y_manifold_cache = None
        self._v22_y_atomic_b12_cache = None
        self._v22_y_contrast_cache = None
        self._v22_y_mask_bin_cache = None
        self._last_observe_scale_key = None
        self._last_probe_actual_input = None
        self._in_probe = False

    def _copy_unified_v22_to(self, dup: Any) -> None:
        self._copy_t1c_to(dup)
        dup._step_scale = self._step_scale
        dup.ema_margin = self.ema_margin
        dup.ema_data_scale = self.ema_data_scale
        dup.ema_push_res = self.ema_push_res
        dup.ema_push_sq = self.ema_push_sq
        dup.ema_var_gap = self.ema_var_gap
        dup.margin_initialized = self.margin_initialized
        dup.ema_grad_sq = self.ema_grad_sq
        dup.grad_sq_initialized = self.grad_sq_initialized
        dup._g_func_gain = self._g_func_gain
        dup.etc_phase = float(self.etc_phase)
        dup._etc_ring = (
            {"shape": tuple(int(s) for s in self._etc_ring["shape"]), "data": self._etc_ring["data"].detach().clone()}
            if isinstance(self._etc_ring, dict) and isinstance(self._etc_ring.get("data"), torch.Tensor)
            else None
        )
        dup._contrast_ring = (
            {"dim": int(self._contrast_ring["dim"]), "data": self._contrast_ring["data"].detach().clone()}
            if isinstance(self._contrast_ring, dict) and isinstance(self._contrast_ring.get("data"), torch.Tensor)
            else None
        )
        dup.ema_rt = float(self.ema_rt)
        dup.p_mem = float(self.p_mem)
        dup.d_action_acc = float(self.d_action_acc)
        dup.d_amort_count = float(self.d_amort_count)
        dup._ema_batch_size = float(self._ema_batch_size)
        dup._t1c_cond_seed_gate = float(self._t1c_cond_seed_gate)
        dup._ema6_t = None
        dup._ema6_dirty = 0
        dup._step_margin_jump_t = None
        dup._step_margin_cur_t = None
        dup._step_scale_shock_t = None
        dup._step_margin_jump_val = 0.0
        dup._step_margin_cur_val = None
        dup._step_scale_shock_val = False
        dup._step_margin_observed = False
        dup._step_scale_observed = False
        dup._last_observe_scale_key = None
        dup.cond_fiber_bank = self.cond_fiber_bank.copy()
        dup._t1c_disc_gate = 0.0
        dup._simplicial_step = False
        dup._live_captures = []
        dup._d_probe_list = []
        dup._g_probe_cache = None
        dup._g_root_in_flight = False
        dup._g_submod_probes = []
        dup._g_xfake_grad_box = None
        dup._g_xfake_meta = None
        dup._g_xfake_tensor_ref = None
        dup._singular_manifold_cache = None
        dup._v22_y_manifold_cache = None
        dup._v22_y_atomic_b12_cache = None
        dup._v22_y_contrast_cache = None
        dup._v22_y_mask_bin_cache = None
        dup._last_probe_actual_input = None
        dup._in_probe = False
        dup._enable_secant_probe = self._enable_secant_probe
        dup._etc_critic_ref = None
        dup._critic_spatial_cap = float(getattr(self, "_critic_spatial_cap", 0.0))
        dup._critic_has_batchnorm = bool(getattr(self, "_critic_has_batchnorm", False))
        dup._critic_has_per_sample_norm = bool(getattr(self, "_critic_has_per_sample_norm", False))
        dup._critic_has_attention = bool(getattr(self, "_critic_has_attention", False))
        dup._critic_bn_weight_ids = getattr(self, "_critic_bn_weight_ids", frozenset())
        dup._critic_pre_bn_conv_ids = getattr(self, "_critic_pre_bn_conv_ids", frozenset())
        dup.clear_step_etc()


class _UnifiedV22ObserverStepRecord(_UnifiedV22RecordMixin, CriticStepRecord):
    """Observer record for UnifiedV11EquilibratedOptimizer, DualNorm, and plain Adam critics."""

    def __init__(self) -> None:
        super().__init__()
        self._init_unified_v22_fields()

    def record_step(self, optimizer_or_lr: Any) -> None:
        super().record_step(optimizer_or_lr)
        self._capture_ring = OrderedDict()
        self._step_scale_observed = False
        self.clear_transient_captures()
        self.clear_step_probes()

    def state_dict(self) -> Dict[str, Any]:
        return {**super().state_dict(), "unified_v22": self._unified_v22_packet()}

    @staticmethod
    def base_state(state: Any) -> Dict[str, Any]:
        if not isinstance(state, dict) or "unified_v22" not in state:
            raise ValueError("unified_v22 observer checkpoint is missing 'unified_v22' state")
        if set(state) != {*CriticStepRecord.KEYS, "unified_v22"}:
            raise ValueError("invalid unified_v22 observer record fields")
        _validate_unified_v22_packet(state["unified_v22"])
        return {key: state[key] for key in CriticStepRecord.KEYS}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        super().load_state_dict(self.base_state(state))
        self._restore_unified_v22_packet(state["unified_v22"])

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_UnifiedV22ObserverStepRecord":
        dup = _UnifiedV22ObserverStepRecord()
        memo[id(self)] = dup
        dup.lr_max = self.lr_max
        dup.lr_last = self.lr_last
        dup.anchor_started = self.anchor_started
        dup.calls = self.calls
        dup.observed_steps = self.observed_steps
        self._copy_unified_v22_to(dup)
        return dup


class UnifiedV22StepRecord(_UnifiedV22RecordMixin, CriticStepRecord):
    """Formulation critic step record traveling with ``UnifiedV22CriticAdam.state_dict()``."""

    RECORD_KEYS = (*CriticStepRecord.KEYS, "formulation", "unified_v22")

    def __init__(self) -> None:
        super().__init__(anchor=None)
        self._init_unified_v22_fields()

    def record_step(self, optimizer: torch.optim.Optimizer) -> None:
        lr = max(float(group["lr"]) for group in optimizer.param_groups)
        self.lr_last = lr
        self.lr_max = max(self.lr_max, lr)
        self.observed_steps += 1
        self._capture_ring = OrderedDict()
        self._step_scale_observed = False
        self.clear_transient_captures()
        self.clear_step_probes()

    def state_dict(self) -> Dict[str, Any]:
        return {**super().state_dict(), "formulation": "unified_v22", "unified_v22": self._unified_v22_packet()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or set(state) != set(self.RECORD_KEYS):
            raise ValueError("invalid UnifiedV22StepRecord checkpoint keys")
        if state.get("formulation") != "unified_v22":
            raise ValueError("checkpoint formulation is not 'unified_v22'")
        for key in ("calls", "observed_steps"):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(f"invalid UnifiedV22StepRecord {key}")
        if state["anchor_started"] is not False:
            raise ValueError("UnifiedV22StepRecord cannot restore a critic anchor")
        for key in ("lr_max", "lr_last"):
            val = state[key]
            if key == "lr_last" and val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"invalid UnifiedV22StepRecord {key}")
        _validate_unified_v22_packet(state["unified_v22"])
        super().load_state_dict({key: state[key] for key in CriticStepRecord.KEYS})
        self._restore_unified_v22_packet(state["unified_v22"])

    def __deepcopy__(self, memo: Dict[int, Any]) -> "UnifiedV22StepRecord":
        dup = UnifiedV22StepRecord()
        memo[id(self)] = dup
        dup.lr_max = self.lr_max
        dup.lr_last = self.lr_last
        dup.anchor_started = self.anchor_started
        dup.calls = self.calls
        dup.observed_steps = self.observed_steps
        self._copy_unified_v22_to(dup)
        return dup


def _unified_v22_critic_pre_hook(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
    """Apply deterministic phi-keyed half-batch ETC strictly on active training critic calls (0 RNG, 0 fwAD leak)."""
    rec = getattr(module, "_unified_v22_record", getattr(module, "_t1c_record", None))
    if (
        rec is None
        or not getattr(rec, "_etc_active", False)
        or getattr(rec, "_in_penalty", False)
        or getattr(rec, "_in_probe", False)
        or getattr(rec, "_in_protected_probe", False)
        or not torch.is_grad_enabled()
        or len(args) != 1
        or bool(kwargs)
        or not isinstance(args[0], torch.Tensor)
    ):
        return None
    x = args[0]
    if (
        not x.is_floating_point()
        or x.ndim < 2
        or int(x.shape[0]) < 2
        or fwAD.unpack_dual(x)[1] is not None
    ):
        return None
    v_a = getattr(rec, "_etc_v_a", None)
    v_b = getattr(rec, "_etc_v_b", None)
    eff_rho_t = getattr(rec, "_etc_eff_rho", None)
    v_shape = getattr(rec, "_etc_shape", None)
    if v_a is None or v_b is None or eff_rho_t is None or v_shape is None:
        return None
    if tuple(int(s) for s in x.shape[1:]) != v_shape:
        return None
    bx = int(x.shape[0])
    n_a = int(v_a.shape[0])
    n_b = int(v_b.shape[0])
    if bx > (n_a + n_b + 1):
        return None
    with torch.no_grad():
        salt = int(getattr(rec, "_etc_call_salt", 0))
        rec._etc_call_salt = salt + 1
        phi = float(getattr(rec, "etc_phase", 0.0))
        dev = x.device
        v_a_d = v_a if v_a.device == dev else v_a.to(device=dev)
        v_b_d = v_b if v_b.device == dev else v_b.to(device=dev)
        rho_d = eff_rho_t if eff_rho_t.device == dev else eff_rho_t.to(device=dev)
        hx = bx // 2
        if n_a == n_b:
            # F2 merged SplitMix draw when half-batch sizes match (saves 1 full _etc_splitmix_randn pass):
            g_all = _etc_splitmix_randn((bx, n_b), phi, salt * 2, dev)
            rho_s = rho_d * (1.0 / math.sqrt(float(max(1, n_b))))
            delta = (torch.cat((g_all[:hx] @ v_b_d, g_all[hx:] @ v_a_d), dim=0) * rho_s).reshape_as(x)
        else:
            g1 = _etc_splitmix_randn((hx, n_b), phi, salt * 2, dev)
            g2 = _etc_splitmix_randn((bx - hx, n_a), phi, salt * 2 + 1, dev)
            d1 = (g1 @ v_b_d) * (rho_d * (1.0 / math.sqrt(float(max(1, n_b)))))
            d2 = (g2 @ v_a_d) * (rho_d * (1.0 / math.sqrt(float(max(1, n_a)))))
            delta = torch.cat((d1, d2), dim=0).reshape_as(x)
        delta = torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta)).to(dtype=x.dtype)
    x_tilde = x + delta
    if getattr(module, "_t2_pending_source_key", None) is None:
        module._t2_pending_source_key = _tensor_identity_key(x)
        module._v22_etc_own_source_key = True
    module._v22_etc_raw_x = x
    return (x_tilde, *args[1:]), kwargs


def _resolve_primary_kwarg(
    module: nn.Module,
    kwargs: Dict[str, Any],
    pending_src_key: Optional[Tuple[int, int, Tuple[int, ...], str]],
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    """Locate the primary candidate tensor when a critic is invoked purely via keyword arguments."""
    if not kwargs:
        return None, None
    fwd = getattr(type(module), "forward", None)
    code = getattr(fwd, "__code__", None)
    first_param: Optional[str] = (
        code.co_varnames[1]
        if (code is not None and (code.co_argcount + code.co_kwonlyargcount) >= 2)
        else None
    )
    if pending_src_key is not None:
        if first_param is not None:
            val = kwargs.get(first_param)
            if isinstance(val, torch.Tensor) and _tensor_identity_key(val) == pending_src_key:
                return first_param, val
        for key, val in kwargs.items():
            if isinstance(val, torch.Tensor) and _tensor_identity_key(val) == pending_src_key:
                return key, val
    if first_param is not None:
        val = kwargs.get(first_param)
        if isinstance(val, torch.Tensor):
            return first_param, val
    for key, val in kwargs.items():
        if isinstance(val, torch.Tensor):
            return key, val
    return None, None


def _unified_v22_critic_forward_hook(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    output: Any,
) -> Any:
    """Instance-bound critic forward hook capturing live endpoints, secant probes, chart inputs, and thermal cooling."""
    pending_src_key = getattr(module, "_t2_pending_source_key", None)
    raw_x = getattr(module, "_v22_etc_raw_x", None)
    if raw_x is not None:
        module._v22_etc_raw_x = None
    if getattr(module, "_v22_etc_own_source_key", False):
        module._v22_etc_own_source_key = False
        module._t2_pending_source_key = None

    rec = getattr(module, "_unified_v22_record", getattr(module, "_t1c_record", None))
    if rec is not None and getattr(rec, "_in_probe", False):
        return None
    cand_kwarg: Optional[str] = None
    if args and isinstance(args[0], torch.Tensor):
        x_first_raw = args[0]
    elif not args and kwargs:
        cand_kwarg, x_first_raw = _resolve_primary_kwarg(module, kwargs, pending_src_key)
    else:
        x_first_raw = None
    x_first = raw_x if raw_x is not None else x_first_raw
    clean_args = (x_first, *args[1:]) if (raw_x is not None and args) else args

    if rec is not None and getattr(rec, "_in_penalty", False):
        if x_first is not None:
            rec._last_probe_actual_input = x_first.detach()
        return None

    raw_target = output[0] if isinstance(output, (tuple, list)) and output else output
    if not isinstance(raw_target, torch.Tensor) or raw_target.ndim < 1:
        return None

    if (
        rec is not None
        and x_first is not None
        and module.training
        and torch.is_grad_enabled()
        and raw_target.requires_grad
        and not x_first.requires_grad
        and not any(isinstance(t, torch.Tensor) and t.requires_grad for t in clean_args[1:])
        and not any(
            isinstance(v, torch.Tensor) and v.requires_grad
            for k, v in kwargs.items()
            if k != cand_kwarg
        )
    ):
        src_key = pending_src_key or _tensor_identity_key(x_first)
        if src_key is not None:
            unscaled = raw_target.float() if raw_target.dtype == torch.bfloat16 else raw_target
            # Evaluate Law 2 fwAD gradient penalty at the exact perturbed endpoint x_tilde that produced raw_target,
            # smoothing ||grad_x D||^2 across the empirical tangent neighborhood (not only discrete memorized centers).
            x_act = x_first_raw.detach() if x_first_raw is not None else x_first.detach()
            captures = getattr(rec, "_live_captures", None)
            if captures is None:
                captures = []
                rec._live_captures = captures
            cond_kwargs = (
                {k: v for k, v in kwargs.items() if k != cand_kwarg}
                if cand_kwarg is not None
                else kwargs
            )
            c_sig = _cond_signature(clean_args, cond_kwargs)
            step_tag = int(getattr(rec, "observed_steps", 0))
            alive = [True]
            entry: List[Any] = [step_tag, src_key, c_sig, x_act, unscaled, alive]
            raw_target.register_hook(lambda _g, _a=alive: _a.clear())
            captures.append(entry)
            _trim_live_captures(captures)

    modified = False
    target = raw_target
    if rec is not None and torch.is_grad_enabled():
        s = float(getattr(rec, "_thermal_scale", 1.0))
        if s < 1.0 and target.requires_grad:
            # Straight-through thermal cooling applies during D-steps (module.training) and G-steps
            # (critic_g_step_mode freezes critic params, or x_first comes from G with grad_fn); do not
            # corrupt standalone D.eval() leaf-input Jacobian probes (e.g. exact critic slope checks).
            in_eval_grad_probe = (
                (not module.training)
                and (x_first is None or x_first.grad_fn is None)
                and any(p.requires_grad for p in module.parameters())
            )
            if not in_eval_grad_probe:
                scaled = target * s + target.detach() * (1.0 - s)
                scaled._t1c_thermally_scaled = True
                if isinstance(output, torch.Tensor):
                    output = scaled
                    modified = True
                elif isinstance(output, tuple):
                    output = (scaled, *output[1:])
                    modified = True
                elif isinstance(output, list):
                    output = [scaled, *output[1:]]
                    modified = True
                target = scaled

    if (
        rec is not None
        and x_first is not None
        and x_first.is_floating_point()
        and x_first.ndim >= 2
        and int(x_first.shape[0]) >= 1
        and x_first.requires_grad
        and torch.is_grad_enabled()
        and getattr(rec, "_enable_secant_probe", True)
        and getattr(rec, "_g_probe_cache_val", None) is None
        and getattr(rec, "_g_probe_pending", None) is None
        and bool(getattr(rec, "_g_submod_probes", None))
    ):
        prev_xf_ref = getattr(rec, "_g_xfake_tensor_ref", None)
        if prev_xf_ref is None or prev_xf_ref() is not x_first:
            xf_grad_box: List[Optional[torch.Tensor]] = [None]

            def _capture_xfake_grad(
                g: torch.Tensor,
                _box: List[Optional[torch.Tensor]] = xf_grad_box,
            ) -> None:
                _box[0] = g.detach().float()

            x_first.register_hook(_capture_xfake_grad)
            rec._g_xfake_grad_box = xf_grad_box
            with torch.no_grad():
                rec._g_xfake_meta = (
                    int(x_first.shape[0]),
                    max(1, int(x_first[0].numel())),
                    x_first.detach().float().square().mean().sqrt(),
                )
            try:
                rec._g_xfake_tensor_ref = weakref.ref(x_first)
            except TypeError:
                rec._g_xfake_tensor_ref = None

    max_t1c_dim = 4096 if (x_first is not None and _has_spatial_dims(x_first)) else 1024
    if (
        x_first is not None
        and x_first.ndim >= 2
        and x_first.shape[0] > 0
        and x_first[0].numel() > max_t1c_dim
        and len(clean_args) == 1
        and not kwargs
    ):
        target._t1c_bypassed = True
        if rec is not None:
            target._t1c_record = rec
        return output if modified else None

    x_in, cond_disc, has_cont_cond, float_parts = _extract_t1c_inputs_parts(
        clean_args, kwargs, int(target.shape[0])
    )
    if x_in is not None:
        _record_t1c_capture(
            output,
            x_in,
            cond_disc,
            rec,
            has_cont_cond=has_cont_cond,
            float_parts=float_parts,
            overwrite=True,
        )
    return output if modified else None


def _module_needs_eval_probe_baseline(
    module: nn.Module,
    p_args: Optional[Tuple[Any, ...]] = None,
    p_kwargs: Optional[Dict[str, Any]] = None,
    raw_slice: Optional[torch.Tensor] = None,
    record: Any = None,
) -> bool:
    cached = getattr(module, "_unified_v22_has_bn", getattr(module, "_unified_v22_gen_has_bn", None))
    if isinstance(cached, bool):
        if cached:
            return True
    elif any(
        isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd))
        for m in module.modules()
    ):
        return True
    verified = getattr(module, "_unified_v22_eval_verified", None)
    if isinstance(verified, bool):
        return verified
    if p_args is not None and p_kwargs is not None and raw_slice is not None and module.training:
        y_eval = _eval_v22_probe_forward(module, p_args, p_kwargs, record)
        if y_eval is not None and y_eval.shape == raw_slice.shape:
            differs = not bool(torch.allclose(y_eval, raw_slice, atol=1e-4, rtol=1e-3))
            module._unified_v22_eval_verified = differs
            return differs
    return False


def record_unified_v22_generator_probe(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    output: Any,
    record: Any,
    *,
    require_module_training: bool = True,
) -> bool:
    """Capture a stratified element-budgeted generator probe for Unified-v22 function-space secant regulation.

    Supports single-tensor and multi-input/composite generator modules whose ``forward(*args, **kwargs)``
    replays the full generator computation from sampled latent (and conditioning) to generated output.
    """
    if (
        record is None
        or getattr(record, "_in_probe", False)
        or getattr(record, "_in_penalty", False)
        or getattr(record, "_in_protected_probe", False)
        or not getattr(record, "_enable_secant_probe", True)
        or (require_module_training and not module.training)
        or not torch.is_grad_enabled()
    ):
        return False
    raw_out = output[0] if isinstance(output, (tuple, list)) and output else output
    if (
        not isinstance(raw_out, torch.Tensor)
        or not raw_out.is_floating_point()
        or not raw_out.requires_grad
        or raw_out.ndim < 2
        or raw_out.shape[0] < 1
    ):
        return False
    import torch.autograd.forward_ad as fwAD
    if fwAD.unpack_dual(raw_out).tangent is not None:
        return False
    if (
        isinstance(record, _UnifiedV22RecordMixin)
        and raw_out.numel() <= 16384
        and getattr(module, "_unified_v22_gen_has_bn", None) is False
        and getattr(module, "_unified_v22_eval_verified", None) is False
    ):
        record._g_probe_cache_val = None
        record._g_probe_pending = (module, _detach_probe_arg(args), _detach_probe_arg(kwargs), raw_out.detach())
        if getattr(record, "_g_submod_probes", None):
            record._g_submod_probes.clear()
        record._g_xfake_grad_box = None
        record._g_xfake_meta = None
        record._g_xfake_tensor_ref = None
        return True
    materialized = _materialize_v22_generator_probe((module, args, kwargs, raw_out.detach()), record)
    if materialized is None:
        return False
    record._g_probe_cache = materialized
    if getattr(record, "_g_submod_probes", None):
        record._g_submod_probes.clear()
    record._g_xfake_grad_box = None
    record._g_xfake_meta = None
    record._g_xfake_tensor_ref = None
    return True


def _unified_v22_generator_pre_hook(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> None:
    """Mark root generator forward in flight so leaf-submodule fallback hooks short-circuit in O(1)."""
    rec = getattr(module, "_unified_v22_record", None)
    if rec is not None:
        rec._g_root_in_flight = True


def _unified_v22_gen_submod_forward_hook(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    output: Any,
) -> None:
    """Automatic leaf-submodule secant probe fallback for hook-injected adapters whose root ``forward()`` is bypassed."""
    rec = getattr(module, "_unified_v22_record", None)
    if (
        rec is None
        or getattr(rec, "_g_root_in_flight", False)
        or getattr(rec, "_in_probe", False)
        or getattr(rec, "_in_penalty", False)
        or getattr(rec, "_in_protected_probe", False)
        or not getattr(rec, "_enable_secant_probe", True)
        or not module.training
        or not torch.is_grad_enabled()
    ):
        return
    if kwargs or len(args) != 1 or not isinstance(args[0], torch.Tensor):
        return
    if not isinstance(output, torch.Tensor) or not output.is_floating_point() or not output.requires_grad:
        return
    if output.ndim < 2 or int(output.shape[0]) < 1 or fwAD.unpack_dual(output).tangent is not None:
        return
    x_in = args[0]
    if not x_in.is_floating_point() or x_in.ndim < 2 or int(x_in.shape[0]) != int(output.shape[0]):
        return
    probes = getattr(rec, "_g_submod_probes", None)
    if probes is None:
        probes = []
        rec._g_submod_probes = probes
    if len(probes) >= _G_SUBMOD_PROBE_CAP:
        return
    b_full = int(output.shape[0])
    out_dim = max(1, int(output[0].numel()))
    b_p = _probe_batch_count(b_full, out_dim)
    x_cap = x_in.detach()[:b_p]
    y_pre_cap: Optional[torch.Tensor] = None
    first_p = next(module.parameters(), None)
    if first_p is not None and first_p.is_floating_point() and x_cap.dtype != first_p.dtype:
        x_cap = x_cap.to(dtype=first_p.dtype)
        # Mode-match y_pre to the FP32 replay outside autocast so dW==0 yields exact 0 displacement under BF16 autocast.
        dev_type = x_cap.device.type
        if dev_type in ("cpu", "cuda"):
            with torch.autocast(device_type=dev_type, enabled=False):
                y_pre_cap = _eval_v22_probe_forward(module, (x_cap,), {}, rec)
        else:
            y_pre_cap = _eval_v22_probe_forward(module, (x_cap,), {}, rec)
    if y_pre_cap is None or y_pre_cap.shape != tuple(output[:b_p].shape):
        y_pre_cap = output.detach()[:b_p].float()
    grad_box: List[Optional[torch.Tensor]] = [None]

    def _capture_submod_grad(
        g: torch.Tensor,
        _box: List[Optional[torch.Tensor]] = grad_box,
        _bp: int = b_p,
    ) -> None:
        _box[0] = g.detach()[:_bp].float()

    output.register_hook(_capture_submod_grad)
    probes.append([module, x_cap, y_pre_cap, b_p, b_full, grad_box])


def _unified_v22_generator_forward_hook(
    module: nn.Module,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    output: Any,
) -> None:
    """Capture a dimension-agnostic element-budgeted generator slice for function-space secant trust-band regulation."""
    rec = getattr(module, "_unified_v22_record", None)
    if rec is not None:
        rec._g_root_in_flight = False
    if not getattr(module, "_unified_v22_allow_multi_input", True) and (len(args) != 1 or bool(kwargs)):
        return
    record_unified_v22_generator_probe(module, args, kwargs, output, rec, require_module_training=True)


def _to_fp32_preserving_dual(value: Any) -> Any:
    """Cast floating tensors inside ``value`` to FP32 while preserving ``fwAD`` dual tangents."""
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point() or value.dtype == torch.float32:
            return value
        primal, tangent = fwAD.unpack_dual(value)
        if tangent is None:
            return value.float()
        if primal.dtype == tangent.dtype:
            return value.float()
        return fwAD.make_dual(primal.float(), tangent.float())
    if isinstance(value, tuple):
        converted = tuple(_to_fp32_preserving_dual(v) for v in value)
        return value if all(new is old for new, old in zip(converted, value)) else converted
    if isinstance(value, list):
        converted = [_to_fp32_preserving_dual(v) for v in value]
        return value if all(new is old for new, old in zip(converted, value)) else converted
    if isinstance(value, dict):
        if not value:
            return value
        converted = {k: _to_fp32_preserving_dual(v) for k, v in value.items()}
        return value if all(converted[k] is value[k] for k in value) else converted
    return value


class _FP32ReadoutForward:
    """Picklable instance forward wrapper keeping a critic readout layer in FP32 under BF16/FP16 autocast.

    Prevents catastrophic BF16 score cancellation when ``w @ h`` and readout bias ``b`` drift into large
    canceling offsets (e.g., ``+35.11`` and ``-35.11`` with true margin ``~0.01`` where BF16 ULP is ``0.25``),
    while leaving FP32 runs, pure-BF16 parameter models, and quantized/emulated layers completely untouched.
    """

    def __init__(self, module: nn.Module, orig_forward: Any) -> None:
        self._module = module
        self._orig_forward = orig_forward

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        w = getattr(self._module, "weight", None)
        if isinstance(w, torch.Tensor) and w.dtype == torch.float32:
            if (
                w.is_cuda
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
            ):
                fp32_args = _to_fp32_preserving_dual(args)
                fp32_kwargs = _to_fp32_preserving_dual(kwargs) if kwargs else kwargs
                with torch.autocast("cuda", enabled=False):
                    return self._orig_forward(*fp32_args, **fp32_kwargs)
            if (
                w.device.type == "cpu"
                and torch.is_autocast_enabled("cpu")
                and torch.get_autocast_dtype("cpu") in (torch.bfloat16, torch.float16)
            ):
                fp32_args = _to_fp32_preserving_dual(args)
                fp32_kwargs = _to_fp32_preserving_dual(kwargs) if kwargs else kwargs
                with torch.autocast("cpu", enabled=False):
                    return self._orig_forward(*fp32_args, **fp32_kwargs)
        return self._orig_forward(*args, **kwargs)


def _is_standard_readout_candidate(mod: nn.Module) -> bool:
    if not isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return False
    cls_name = type(mod).__name__
    if "Emulated" in cls_name or "Quantized" in cls_name:
        return False
    if getattr(mod, "format", None) in ("nvfp4", "mxfp8"):
        return False
    return True


def _find_fp32_readout_modules(critic: nn.Module) -> List[nn.Module]:
    """Identify scalar (and fallback terminal) readout layers in ``critic`` for FP32 autocast protection."""
    scalar_heads: List[nn.Module] = []
    last_candidate: Optional[nn.Module] = None
    for mod in critic.modules():
        if not _is_standard_readout_candidate(mod):
            continue
        last_candidate = mod
        if isinstance(mod, nn.Linear) and int(mod.out_features) == 1:
            scalar_heads.append(mod)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and int(mod.out_channels) == 1 and int(mod.groups) == 1:
            scalar_heads.append(mod)
    if scalar_heads:
        return scalar_heads
    return [last_candidate] if last_candidate is not None else []


def _attach_fp32_readout_guards(critic: nn.Module) -> None:
    """Keep critic scalar readout layers in FP32 under BF16/FP16 autocast (idempotent, picklable, 0-sync)."""
    for mod in _find_fp32_readout_modules(critic):
        if isinstance(mod.forward, _FP32ReadoutForward):
            continue
        mod.forward = _FP32ReadoutForward(mod, mod.forward)  # type: ignore[method-assign]


_ATTN_CAP_MODULE_TYPES: Tuple[type, ...] = (
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
    nn.TransformerDecoderLayer,
    nn.Softmax,
    nn.LogSoftmax,
    nn.Softmax2d,
)

_ATTN_CAP_CODE_NAMES: frozenset[str] = frozenset({
    "scaled_dot_product_attention",
    "softmax",
    "log_softmax",
    "softmin",
    "gumbel_softmax",
    "multi_head_attention_forward",
})

_PSN_FUNC_CODE_NAMES: frozenset[str] = frozenset({
    "layer_norm",
    "rms_norm",
    "group_norm",
    "instance_norm",
})

_RSQRT_CODE_NAMES: frozenset[str] = frozenset({"rsqrt"})

_STD_PARAM_LAYER_TYPES: Tuple[type, ...] = (
    nn.Linear,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
    nn.Embedding,
    torch.nn.modules.batchnorm._BatchNorm,
)


def _code_has_names(
    fn: Any,
    target_names: frozenset[str],
    *,
    owner: Optional[nn.Module] = None,
    max_depth: int = 6,
    visited: Optional[set[int]] = None,
) -> bool:
    """Bounded static inspection for op names in module forward methods (0 runtime overhead)."""
    if fn is None or max_depth < 0:
        return False
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    if visited is None:
        visited = set()
    key = id(code)
    if key in visited:
        return False
    visited.add(key)
    names = code.co_names
    if any(name in target_names for name in names):
        return True
    if max_depth == 0:
        return False
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        for name in names:
            target = fn_globals.get(name)
            if target is not None and callable(target) and getattr(target, "__code__", None) is not None:
                mod_name = getattr(target, "__module__", "") or ""
                if not mod_name.startswith("torch."):
                    if _code_has_names(target, target_names, owner=None, max_depth=max_depth - 1, visited=visited):
                        return True
    if owner is not None:
        owner_cls = type(owner)
        for name in names:
            attr = getattr(owner_cls, name, None)
            if attr is not None and callable(attr) and getattr(attr, "__code__", None) is not None:
                if _code_has_names(attr, target_names, owner=owner, max_depth=max_depth - 1, visited=visited):
                    return True
    return False


def _code_has_attn_cap_ops(
    fn: Any,
    *,
    owner: Optional[nn.Module] = None,
    max_depth: int = 6,
    visited: Optional[set[int]] = None,
) -> bool:
    """Bounded static inspection for attention/SDPA/softmax ops in critic forward methods (0 runtime overhead)."""
    return _code_has_names(fn, _ATTN_CAP_CODE_NAMES, owner=owner, max_depth=max_depth, visited=visited)


def _detect_per_sample_norm(critic: nn.Module) -> bool:
    """Detect module, functional (F.rms_norm/layer_norm/group_norm/instance_norm), and inline rsqrt RMSNorm critics."""
    per_sample_norm_types: Tuple[type, ...] = (
        nn.GroupNorm,
        nn.LayerNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    ) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())
    visited_psn: set[int] = set()
    for mod in critic.modules():
        if isinstance(mod, per_sample_norm_types) or ("rmsnorm" in type(mod).__name__.lower()):
            return True
        cls_fwd = getattr(type(mod), "forward", None)
        inst_fwd = mod.__dict__.get("forward")
        if _code_has_names(cls_fwd, _PSN_FUNC_CODE_NAMES, owner=mod, visited=visited_psn):
            return True
        if inst_fwd is not None and _code_has_names(inst_fwd, _PSN_FUNC_CODE_NAMES, owner=mod, visited=visited_psn):
            return True
        if not isinstance(mod, _STD_PARAM_LAYER_TYPES):
            has_1d_scale = any(p.ndim == 1 and int(p.numel()) > 1 for _, p in mod.named_parameters(recurse=False))
            if has_1d_scale:
                if _code_has_names(cls_fwd, _RSQRT_CODE_NAMES, owner=mod, visited=set()):
                    return True
                if inst_fwd is not None and _code_has_names(inst_fwd, _RSQRT_CODE_NAMES, owner=mod, visited=set()):
                    return True
    return False


def _critic_has_attention_ops(critic: nn.Module) -> bool:
    """True iff ``critic`` contains Attention/Transformer/SDPA/Softmax ops (excludes pure MLPs/LN-MLPs)."""
    visited: set[int] = set()
    for mod in critic.modules():
        if isinstance(mod, _ATTN_CAP_MODULE_TYPES):
            return True
        if _code_has_attn_cap_ops(getattr(type(mod), "forward", None), owner=mod, visited=visited):
            return True
        inst_fwd = mod.__dict__.get("forward")
        if inst_fwd is not None and _code_has_attn_cap_ops(inst_fwd, owner=mod, visited=visited):
            return True
    return False


def _compute_critic_cap(critic: nn.Module) -> float:
    """Deterministic architecture-agnostic critic capacity ramp (0 on MLPs & narrow <=48; 1 on wide >=128).

    Covers:
    - 4D ``Conv2d`` / ``ConvTranspose2d`` with spatial kernels (``kh > 1 or kw > 1``),
    - 3D ``Conv1d`` / ``ConvTranspose1d`` with sequence kernels (``k > 1``),
    - Attention / Transformer critics (``MultiheadAttention`` ``embed_dim``, non-readout 2D ``Linear``
      projections, and non-conv 3D batched ``[E, out, in]`` expert projections).
    Pure MLPs (including LN/RMSNorm MLPs) and narrow ViTs (``d_model <= 48``) stay identically ``0.0``.
    """
    conv2d_layouts: Dict[int, Tuple[bool, int]] = {}
    conv1d_layouts: Dict[int, Tuple[bool, int]] = {}
    for mod in critic.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor):
                conv2d_layouts[id(w)] = (
                    isinstance(mod, nn.ConvTranspose2d),
                    max(1, int(getattr(mod, "groups", 1))),
                )
        elif isinstance(mod, (nn.Conv1d, nn.ConvTranspose1d)):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor):
                conv1d_layouts[id(w)] = (
                    isinstance(mod, nn.ConvTranspose1d),
                    max(1, int(getattr(mod, "groups", 1))),
                )
    max_cap_m = 0
    for p in critic.parameters():
        if p.ndim == 4:
            c0, c1, kh, kw = (int(s) for s in p.shape)
            if kh <= 1 and kw <= 1:
                continue
            is_trans, groups_c = conv2d_layouts.get(id(p), (False, 1))
            out_ch = c1 * groups_c if is_trans else c0
            in_ch = c0 if is_trans else c1 * groups_c
            cap_w = max(1, min(out_ch, in_ch))
            if cap_w > max_cap_m:
                max_cap_m = cap_w
        elif p.ndim == 3 and id(p) in conv1d_layouts:
            c0, c1, k1 = (int(s) for s in p.shape)
            if k1 <= 1:
                continue
            is_trans, groups_c = conv1d_layouts[id(p)]
            out_ch = c1 * groups_c if is_trans else c0
            in_ch = c0 if is_trans else c1 * groups_c
            cap_w = max(1, min(out_ch, in_ch))
            if cap_w > max_cap_m:
                max_cap_m = cap_w
    if _critic_has_attention_ops(critic):
        for mod in critic.modules():
            if isinstance(mod, nn.MultiheadAttention):
                cap_w = int(getattr(mod, "embed_dim", 0))
                if cap_w > max_cap_m:
                    max_cap_m = cap_w
            elif isinstance(mod, nn.Linear):
                out_f = int(mod.out_features)
                in_f = int(mod.in_features)
                if out_f > 1 and in_f > 1:
                    cap_w = min(out_f, in_f)
                    if cap_w > max_cap_m:
                        max_cap_m = cap_w
        for p in critic.parameters():
            if p.ndim == 3 and id(p) not in conv1d_layouts:
                e_cnt, r_e, c_e = (int(s) for s in p.shape)
                if e_cnt >= 2 and r_e > 1 and c_e > 1:
                    cap_w = min(r_e, c_e)
                    if cap_w > max_cap_m:
                        max_cap_m = cap_w
    if max_cap_m <= 0:
        return 0.0
    return _etc_smoothstep01((float(max_cap_m) - 48.0) / 80.0)


_compute_critic_spatial_cap = _compute_critic_cap


def _attach_unified_v22_critic_hook(critic: nn.Module | None, record: CriticStepRecord) -> None:
    """Attach instance-local unified_v22 forward hook to ``critic`` (zero global state)."""
    if not hasattr(record, "_in_penalty"):
        record._in_penalty = False
    if not hasattr(record, "_in_protected_probe"):
        record._in_protected_probe = False
    if not hasattr(record, "_in_probe"):
        record._in_probe = False
    if not hasattr(record, "_capture_ring"):
        record._capture_ring = OrderedDict()
    if not hasattr(record, "_live_captures"):
        record._live_captures = []
    if not hasattr(record, "_d_probe_list"):
        record._d_probe_list = []
    if getattr(record, "legacy_thermal_channel", True):
        _LEGACY_THERMAL_CHANNEL.clear()
    if not isinstance(critic, nn.Module):
        return
    critic._unified_v22_record = record
    critic._unified_record = record
    critic._t1c_record = record
    critic._t2_record = record
    critic._unified_v22_has_bn = any(
        isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd))
        for m in critic.modules()
    )
    record._etc_critic_ref = weakref.ref(critic)
    record._critic_spatial_cap = _compute_critic_spatial_cap(critic)
    record._critic_has_batchnorm = any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        for m in critic.modules()
    )
    record._critic_has_per_sample_norm = _detect_per_sample_norm(critic)
    record._critic_has_attention = _critic_has_attention_ops(critic)
    bn_weight_ids = frozenset(
        id(m.weight)
        for m in critic.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        and getattr(m, "weight", None) is not None
        and m.weight.requires_grad
    )
    pre_bn_conv_ids = (
        frozenset(
            id(m.weight)
            for m in critic.modules()
            if isinstance(m, nn.Conv2d)
            and m.bias is None
            and int(getattr(m, "groups", 1)) == 1
            and (int(m.kernel_size[0]) * int(m.kernel_size[1]) > 1)
            and m.weight.requires_grad
        )
        if record._critic_has_batchnorm
        else frozenset()
    )
    record._critic_bn_weight_ids = bn_weight_ids
    record._critic_pre_bn_conv_ids = pre_bn_conv_ids
    _attach_fp32_readout_guards(critic)
    if getattr(critic, "_unified_v22_hook_registered", False):
        return
    critic.register_forward_pre_hook(_unified_v22_critic_pre_hook, with_kwargs=True)
    critic.register_forward_hook(_unified_v22_critic_forward_hook, with_kwargs=True)
    critic._unified_v22_hook_registered = True


def _attach_unified_v22_generator_hook(
    generator: nn.Module | None,
    record: CriticStepRecord,
    *,
    allow_multi_input: bool = True,
) -> None:
    """Attach instance-local unified_v22 secant probe hooks to ``generator`` and its trainable leaf submodules."""
    if not isinstance(generator, nn.Module):
        return
    generator._unified_v22_record = record
    generator._unified_v22_allow_multi_input = bool(allow_multi_input)
    generator._unified_v22_gen_has_bn = any(
        isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd))
        for m in generator.modules()
    )
    for sub in generator.modules():
        if sub is generator or not isinstance(sub, _G_SUBMOD_LEAF_TYPES):
            continue
        if not any(p.requires_grad for p in sub.parameters(recurse=False)):
            continue
        sub._unified_v22_record = record
        if not getattr(sub, "_unified_v22_submod_hook_registered", False):
            sub.register_forward_hook(_unified_v22_gen_submod_forward_hook, with_kwargs=True)
            sub._unified_v22_submod_hook_registered = True
    if getattr(generator, "_unified_v22_gen_hook_registered", False):
        return
    generator.register_forward_pre_hook(_unified_v22_generator_pre_hook, with_kwargs=True)
    generator.register_forward_hook(_unified_v22_generator_forward_hook, with_kwargs=True)
    generator._unified_v22_gen_hook_registered = True


def bind_unified_v22_record(record: Any, *consumers: Any) -> None:
    """Bind instance-local ``unified_v22`` critic record to losses, optimizers, and priors."""
    if record is not None:
        record.legacy_thermal_channel = False
    for consumer in consumers:
        if consumer is None:
            continue
        if hasattr(consumer, "record"):
            consumer.record = record
        if hasattr(consumer, "thermal_source"):
            consumer.thermal_source = record
        if hasattr(consumer, "empf_record"):
            consumer.empf_record = record
        if hasattr(consumer, "unified_record"):
            consumer.unified_record = record
        if hasattr(consumer, "unified_v22_record"):
            consumer.unified_v22_record = record


class UnifiedV22CriticAdam(K3PCriticAdam):
    """Formulation critic Adam for ``critic_formulation='unified_v22'`` (zero EMA critic copy)."""

    def __init__(
        self,
        params: Any,
        *,
        critic: nn.Module | None = None,
        ema_critic: nn.Module | None = None,
        guard_ratio: float = 0.0,
        guard_min_steps: int = 200,
        **adam_kwargs: Any,
    ) -> None:
        del ema_critic
        super().__init__(
            params,
            critic=critic,
            ema_critic=None,
            anchor_decay=0.0,
            guard_ratio=guard_ratio,
            guard_min_steps=guard_min_steps,
            **adam_kwargs,
        )
        self.record = UnifiedV22StepRecord()
        self._t1c_record = self.record
        self._t2_record = self.record
        self._unified_record = self.record
        self._unified_v22_record = self.record
        _attach_unified_v22_critic_hook(critic, self.record)

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        super().load_state_dict(state)
        if self.param_groups and self.param_groups[0]["params"]:
            self.record.restore_device_state(self.param_groups[0]["params"][0].device)


__all__ = [
    "UnifiedV22CriticAdam",
    "UnifiedV22StepRecord",
    "_UnifiedV22ObserverStepRecord",
    "_attach_unified_v22_critic_hook",
    "_attach_unified_v22_generator_hook",
    "_cond_signature",
    "_eval_v22_probe_forward",
    "_extract_t1c_inputs_parts",
    "_lookup_t1c_capture_parts",
    "_record_t1c_capture",
    "_tensor_identity_key",
    "_validate_unified_v22_packet",
    "bind_unified_v22_record",
    "record_unified_v22_generator_probe",
]
