"""Unified-v19 1st-Order Forward-Mode AD & Central-Secant Born-Infeld Critic Penalty (0 autograd.grad)."""
from __future__ import annotations

import math
import types
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .charts import project_transport_features
from .loss import UnifiedV19CouplingLoss as T1CouplingLoss
from .._t2_critic.penalty import (
    _format_logits_2d,
    _murmur32_signs,
    _separable_image_unit_perturbation,
)
from .._unified.penalty import (
    _GOLDEN_CONJ,
    _PLASTIC_CONJ,
    _UnifiedPenaltyKernel,
    _eval_lowd_forward_grad_sq,
)
from ..k3p import CriticPenalty as _K3PCriticPenalty, K3PCriticAdam, _first_output
from .critic import (
    UnifiedV19CriticAdam,
    UnifiedV19StepRecord,
    _attach_unified_v19_critic_hook,
    _cond_signature,
)
from .._unified_v11.optimizer import UnifiedV11EquilibratedOptimizer
from .optimizer import UnifiedV19Optimizer

_BAT_TANGENT_CACHE: Dict[Tuple[int, int, int, torch.device], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

_ATTN_FWAD_MODULE_TYPES = (
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
    nn.TransformerDecoderLayer,
    nn.Softmax,
    nn.LogSoftmax,
    nn.Softmax2d,
    nn.LayerNorm,
)
_ATTN_FWAD_CODE_NAMES = frozenset({
    "scaled_dot_product_attention",
    "softmax",
    "log_softmax",
    "softmin",
    "gumbel_softmax",
    "multi_head_attention_forward",
    "layer_norm",
})
_SOFTMAX_FUNCS = (F.softmax, torch.softmax, torch.Tensor.softmax)
_LOG_SOFTMAX_FUNCS = (F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax)
_LAYERNORM_FUNCS = (F.layer_norm, torch.layer_norm)

# Deterministic attention fwAD chunking & SDPA Q-tiling budgets (zero mutable state for checkpoint/resume).
_ATTN_FWAD_ELEM_BUDGET: int = 393_216     # 128 * 3072 (CIFAR-10 chunk_b=128)
_ATTN_FWAD_MAX_CHUNK_B: int = 128         # hard per-chunk batch cap for attention critics
_ATTN_SDPA_MAX_BLOCK_ELEMS: int = 16_777_216  # 64 MiB per FP32 score block

# Law 2.3 Stage-2 energy-bounded, resolution-invariant, scale-covariant on-manifold R1/R2 floor for wide spatial critics (dim > 16):
# sigma_coord^2 * E[||grad_x D||^2] (where sigma_coord^2 = var(x, dim=0).mean() = tr(Sigma)/D) is strictly invariant to
# input scaling x -> s*x, translation x -> x+c, orthogonal rotations Q*x, 2D-vs-4D tensor layout, AND spatial pixel count C*H*W;
# gated causally on-device by anti-windup ADA memorization smoothstep((p_mem - 0.18) / 0.27), deterministic spatial critic
# capacity cap (0 on MLPs & narrow D<=48), dimensionless per-coordinate slope floor smoothstep((||grad_x D||*sigma_coord -
# 0.006)/0.0045), and starved-negative-margin guard (1 - smoothstep((-ema_margin - 0.02)/0.03)) on non-BN critics.
# For BatchNorm critics (has_batchnorm=True), fwAD evaluates under BN.eval() (detaching running_var and breaking BN.train()
# scale invariance), so Stage 2 uses a bounded negative-feedback ceiling (_COV_R1_FLOOR_BN=0.60, _COV_R1_ENERGY_CAP_BN=0.20,
# lip floor 0.12/0.12, positive-margin non-collapse floor 0.30/0.25) to prevent O(lam/gamma) upstream BN radial shrinkage.
_COV_R1_FLOOR: float = 52.0
_COV_R1_ENERGY_CAP: float = 0.32
_COV_R1_PUSH_HI: float = 0.35
_COV_R1_PUSH_WIDTH: float = 0.15
_COV_R1_PMEM_LO: float = 0.18
_COV_R1_PMEM_WIDTH: float = 0.27
_COV_R1_LIP_LO: float = 0.0060
_COV_R1_LIP_WIDTH: float = 0.0045
_COV_R1_STARVED_MARGIN_LO: float = 0.02
_COV_R1_STARVED_MARGIN_WIDTH: float = 0.03
_COV_R1_FLOOR_BN: float = 0.60
_COV_R1_ENERGY_CAP_BN: float = 0.20
_COV_R1_PMEM_LO_BN: float = 0.25
_COV_R1_PMEM_WIDTH_BN: float = 0.40
_COV_R1_LIP_LO_BN: float = 0.12
_COV_R1_LIP_WIDTH_BN: float = 0.12
_COV_R1_MARGIN_LO_BN: float = 0.30
_COV_R1_MARGIN_WIDTH_BN: float = 0.25

_OOM_EXCEPTIONS: Tuple[type[BaseException], ...] = tuple(
    dict.fromkeys(
        exc
        for exc in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(exc, type) and issubclass(exc, BaseException)
    )
)


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a CUDA/device/host out-of-memory error."""
    if _OOM_EXCEPTIONS and isinstance(exc, _OOM_EXCEPTIONS):
        return True
    if isinstance(exc, MemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _attn_chunk_batch_size(b_p: int, dim: int) -> int:
    """Deterministic per-chunk batch size for attention fwAD / secant checkpointing."""
    if b_p <= 1:
        return max(1, b_p)
    elem_b = max(16, _ATTN_FWAD_ELEM_BUDGET // max(1, dim))
    return max(1, min(b_p, _ATTN_FWAD_MAX_CHUNK_B, elem_b))


def _reduce_grad_to_shape(grad: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
    """Sum-reduce broadcast dimensions of ``grad`` to match ``target_shape``."""
    if tuple(grad.shape) == target_shape:
        return grad
    out = grad
    while out.ndim > len(target_shape):
        out = out.sum(dim=0)
    reduce_dims = [i for i, (g_s, t_s) in enumerate(zip(out.shape, target_shape)) if t_s == 1 and g_s != 1]
    if reduce_dims:
        out = out.sum(dim=reduce_dims, keepdim=True)
    return out


def _make_torch_function_bypass(fn: Callable[..., Any]) -> Optional[Callable[..., Any]]:
    """Build a thread-safe clone of a composite ``F.*`` Python wrapper that keeps ``TorchFunctionMode`` active inside."""
    code = getattr(fn, "__code__", None)
    fn_globals = getattr(fn, "__globals__", None)
    if code is None or not isinstance(fn_globals, dict):
        return None
    patched_globals = dict(fn_globals)
    patched_globals["has_torch_function"] = lambda *_a, **_kw: False
    patched_globals["has_torch_function_unary"] = lambda *_a, **_kw: False
    patched_globals["has_torch_function_variadic"] = lambda *_a, **_kw: False
    cloned = types.FunctionType(
        code,
        patched_globals,
        fn.__name__,
        getattr(fn, "__defaults__", None),
        getattr(fn, "__closure__", None),
    )
    cloned.__kwdefaults__ = getattr(fn, "__kwdefaults__", None)
    return cloned


_FWAD_COMPOSITE_BYPASS: Dict[Any, Callable[..., Any]] = {
    fn: wrapped
    for fn in (F.multi_head_attention_forward, F.softmin, F.gumbel_softmax)
    if (wrapped := _make_torch_function_bypass(fn)) is not None
}


def _cast_dual_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast a tensor (or ``fwAD`` dual tensor) to ``dtype``, aligning primal and tangent dtypes cleanly."""
    primal, tangent = fwAD.unpack_dual(t)
    if primal.dtype == dtype and (tangent is None or tangent.dtype == dtype):
        return t
    if tangent is None:
        return primal.to(dtype=dtype)
    if primal.dtype == tangent.dtype:
        return t.to(dtype=dtype)
    return fwAD.make_dual(primal.to(dtype=dtype), tangent.to(dtype=dtype))


class _ExactFwADSoftmax(torch.autograd.Function):
    """Memory-minimal analytical ``fwAD + .backward()`` softmax / log_softmax (saves only ``(p, u)``)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_p: torch.Tensor,
        x_t: torch.Tensor,
        dim: int,
        is_log: bool,
        calc_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.dim = dim
        ctx.is_log = is_log
        ctx.calc_dtype = calc_dtype
        ctx.xp_dtype = x_p.dtype
        ctx.xt_dtype = x_t.dtype
        xp_c = x_p.to(dtype=calc_dtype)
        xt_c = x_t.to(dtype=calc_dtype)
        max_val = xp_c.amax(dim=dim, keepdim=True)
        has_valid = torch.isfinite(max_val)
        safe_max = torch.where(has_valid, max_val, torch.zeros_like(max_val))
        shifted = xp_c - safe_max
        ex = torch.exp(shifted)
        sum_ex = ex.sum(dim=dim, keepdim=True)
        valid = has_valid & (sum_ex > 0.0)
        safe_sum = torch.where(valid, sum_ex, torch.ones_like(sum_ex))
        p = torch.where(valid, ex / safe_sum, torch.zeros_like(ex))
        p_xt = torch.where(p > 0.0, p * xt_c, torch.zeros_like(p))
        dot = p_xt.sum(dim=dim, keepdim=True)
        u = xt_c - dot
        if is_log:
            log_sum = torch.where(valid, torch.log(safe_sum), torch.zeros_like(safe_sum))
            y_p = shifted - log_sum
            y_t = u
        else:
            y_p = p
            y_t = torch.where(p > 0.0, p * u, torch.zeros_like(p))
        ctx.save_for_backward(p, u)
        return y_p.to(dtype=out_dtype), y_t.to(dtype=out_dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_yp: Optional[torch.Tensor],
        grad_yt: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], None, None, None, None]:
        if grad_yp is None and grad_yt is None:
            return None, None, None, None, None, None
        p, u = ctx.saved_tensors
        dim = ctx.dim
        calc_dtype = ctx.calc_dtype
        gp = grad_yp.to(dtype=calc_dtype) if grad_yp is not None else None
        gt = grad_yt.to(dtype=calc_dtype) if grad_yt is not None else None
        pos = p > 0.0
        zeros = torch.zeros_like(p)

        if ctx.is_log:
            s_g = gp.sum(dim=dim, keepdim=True) if gp is not None else None
            if gt is not None:
                s_h = gt.sum(dim=dim, keepdim=True)
                dx_t: Optional[torch.Tensor] = gt - s_h * p
                pu = torch.where(pos, p * u, zeros)
                term_h = s_h * pu
            else:
                dx_t = None
                term_h = None
            dx_p: Optional[torch.Tensor]
            if gp is not None and s_g is not None:
                dx_p = gp - s_g * p
                if term_h is not None:
                    dx_p = dx_p - term_h
            elif term_h is not None:
                dx_p = -term_h
            else:
                dx_p = None
        else:
            if gt is not None:
                p_gt = torch.where(pos, p * gt, zeros).sum(dim=dim, keepdim=True)
                gt_c = gt - p_gt
                dx_t = torch.where(pos, p * gt_c, zeros)
                g_p_bar = gt_c * u if gp is None else (gp + gt_c * u)
            else:
                dx_t = None
                g_p_bar = gp
            if g_p_bar is not None:
                p_gpb = torch.where(pos, p * g_p_bar, zeros).sum(dim=dim, keepdim=True)
                dx_p = torch.where(pos, p * (g_p_bar - p_gpb), zeros)
            else:
                dx_p = None

        return (
            dx_p.to(dtype=ctx.xp_dtype) if dx_p is not None else None,
            dx_t.to(dtype=ctx.xt_dtype) if dx_t is not None else None,
            None,
            None,
            None,
            None,
        )


def _fwad_safe_softmax(
    x: torch.Tensor,
    dim: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    *,
    is_log: bool = False,
) -> torch.Tensor:
    """Exact out-of-place ``fwAD + .backward()``-safe softmax / log_softmax with FP32 accumulation under BF16/FP16."""
    if dim is None:
        dim = 0 if x.ndim in (0, 1, 3) else 1
    orig_dtype = x.dtype
    autocast_fp32 = (
        dtype is None
        and orig_dtype in (torch.bfloat16, torch.float16)
        and (
            (x.is_cuda and torch.is_autocast_enabled("cuda"))
            or (x.device.type == "cpu" and torch.is_autocast_enabled("cpu"))
        )
    )
    out_dtype = dtype if dtype is not None else (torch.float32 if autocast_fp32 else orig_dtype)
    calc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    if x.ndim == 0 or x.numel() == 0 or x.size(dim) == 0:
        x_c = _cast_dual_dtype(x, calc_dtype)
        if x_c.numel() == 0 or (x_c.ndim > 0 and x_c.size(dim) == 0):
            return _cast_dual_dtype(x_c, out_dtype)
        primal_0, tang_0 = fwAD.unpack_dual(x_c)
        val_0 = torch.zeros_like(primal_0, dtype=out_dtype) if is_log else torch.ones_like(primal_0, dtype=out_dtype)
        if tang_0 is None:
            return val_0
        return fwAD.make_dual(val_0, torch.zeros_like(val_0))

    norm_dim = dim % x.ndim
    primal, tangent = fwAD.unpack_dual(x)
    if tangent is None:
        x_p = primal.to(dtype=calc_dtype)
        res = F.log_softmax(x_p, dim=norm_dim) if is_log else F.softmax(x_p, dim=norm_dim)
        return res.to(dtype=out_dtype)
    y_p, y_t = _ExactFwADSoftmax.apply(primal, tangent, norm_dim, is_log, calc_dtype, out_dtype)
    return fwAD.make_dual(y_p, y_t)


def _fwad_safe_layer_norm(
    x: torch.Tensor,
    normalized_shape: Any,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact out-of-place ``fwAD + .backward()``-safe LayerNorm avoiding PyTorch native_layer_norm 2nd-order bug."""
    if isinstance(normalized_shape, int):
        n_dims = 1
    else:
        n_dims = len(normalized_shape)
    dims = tuple(range(x.ndim - n_dims, x.ndim))
    orig_dtype = x.dtype
    autocast_fp32 = (
        orig_dtype in (torch.bfloat16, torch.float16)
        and (
            (x.is_cuda and torch.is_autocast_enabled("cuda"))
            or (x.device.type == "cpu" and torch.is_autocast_enabled("cpu"))
        )
    )
    out_dtype = torch.float32 if autocast_fp32 else orig_dtype
    calc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    x_c = _cast_dual_dtype(x, calc_dtype)
    mean = x_c.mean(dim=dims, keepdim=True)
    centered = x_c - mean
    var = centered.square().mean(dim=dims, keepdim=True)
    y = centered * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * _cast_dual_dtype(weight, calc_dtype)
    if bias is not None:
        y = y + _cast_dual_dtype(bias, calc_dtype)
    return _cast_dual_dtype(y, out_dtype)


def _sdpa_block_scores_and_probs(
    qpc: torch.Tensor,
    qtc: Optional[torch.Tensor],
    kp_T: torch.Tensor,
    kt_T: Optional[torch.Tensor],
    *,
    scale_factor: float,
    calc_dtype: torch.dtype,
    is_causal: bool,
    q_start: int,
    q_end: int,
    s_len: int,
    attn_mask: Optional[torch.Tensor],
    l_len: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute FP32/FP64 ``(p, u, pt)`` for a single SDPA query block without saving ``[B, H, L, S]``."""
    sp = torch.matmul(qpc, kp_T).to(dtype=calc_dtype) * scale_factor
    st: Optional[torch.Tensor] = None
    if qtc is not None:
        st = torch.matmul(qtc, kp_T)
    if kt_T is not None:
        term_k = torch.matmul(qpc, kt_T)
        st = term_k if st is None else (st + term_k)
    if st is not None:
        st = st.to(dtype=calc_dtype) * scale_factor

    invalid_mask: Optional[torch.Tensor] = None
    if is_causal:
        q_pos = torch.arange(q_start, q_end, device=qpc.device).unsqueeze(1)
        k_pos = torch.arange(0, s_len, device=qpc.device).unsqueeze(0)
        invalid_mask = k_pos > q_pos
        sp = sp.masked_fill(invalid_mask, float("-inf"))
    elif attn_mask is not None:
        mask_c = (
            attn_mask[..., q_start:q_end, :]
            if (attn_mask.ndim >= 2 and attn_mask.size(-2) == l_len)
            else attn_mask
        )
        if mask_c.dtype == torch.bool:
            invalid_mask = ~mask_c
            sp = sp.masked_fill(invalid_mask, float("-inf"))
        else:
            sp = sp + mask_c.to(dtype=calc_dtype)

    if invalid_mask is not None and st is not None:
        st = st.masked_fill(invalid_mask, 0.0)

    max_val = sp.amax(dim=-1, keepdim=True)
    has_valid = torch.isfinite(max_val)
    safe_max = torch.where(has_valid, max_val, torch.zeros_like(max_val))
    ex = torch.exp(sp - safe_max)
    sum_ex = ex.sum(dim=-1, keepdim=True)
    valid = has_valid & (sum_ex > 0.0)
    safe_sum = torch.where(valid, sum_ex, torch.ones_like(sum_ex))
    p = torch.where(valid, ex / safe_sum, torch.zeros_like(ex))

    if st is None:
        return p, None, None
    pos = p > 0.0
    zeros = torch.zeros_like(p)
    p_st = torch.where(pos, p * st, zeros)
    dot = p_st.sum(dim=-1, keepdim=True)
    u = st - dot
    pt = torch.where(pos, p * u, zeros)
    return p, u, pt


class _ExactFwADSDPA(torch.autograd.Function):
    """Exact ``fwAD + .backward()`` SDPA saving only ``(q_p, q_t, k_p, k_t, v_p, v_t)`` (0 saved ``[B, H, L, S]``)."""

    @staticmethod
    def forward(
        ctx: Any,
        qp: torch.Tensor,
        qt: Optional[torch.Tensor],
        kp: torch.Tensor,
        kt: Optional[torch.Tensor],
        vp: torch.Tensor,
        vt: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
        scale_factor: float,
        calc_dtype: torch.dtype,
        q_blk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.is_causal = is_causal
        ctx.scale_factor = scale_factor
        ctx.calc_dtype = calc_dtype
        ctx.q_blk = q_blk

        dt = qp.dtype
        l_len, s_len = int(qp.size(-2)), int(kp.size(-2))
        d_v = int(vp.size(-1))
        batch_shapes: List[Tuple[int, ...]] = [tuple(qp.shape[:-2]), tuple(kp.shape[:-2]), tuple(vp.shape[:-2])]
        if attn_mask is not None and attn_mask.ndim >= 3:
            batch_shapes.append(tuple(attn_mask.shape[:-2]))
        out_batch_shape = tuple(torch.broadcast_shapes(*batch_shapes)) if batch_shapes else ()

        kp_T = kp.transpose(-2, -1)
        kt_T = kt.transpose(-2, -1) if kt is not None else None

        if q_blk >= l_len:
            p, u, pt = _sdpa_block_scores_and_probs(
                qp,
                qt,
                kp_T,
                kt_T,
                scale_factor=scale_factor,
                calc_dtype=calc_dtype,
                is_causal=is_causal,
                q_start=0,
                q_end=l_len,
                s_len=s_len,
                attn_mask=attn_mask,
                l_len=l_len,
            )
            if p.numel() <= 4_194_304:
                ctx.save_for_backward(qp, qt, kp, kt, vp, vt, attn_mask, p, u, pt)
            else:
                ctx.save_for_backward(qp, qt, kp, kt, vp, vt, attn_mask, None, None, None)
            p_m = p.to(dtype=dt)
            out_p = torch.matmul(p_m, vp)
            out_t: Optional[torch.Tensor] = None
            if pt is not None:
                out_t = torch.matmul(pt.to(dtype=dt), vp)
            if vt is not None:
                term_v = torch.matmul(p_m, vt)
                out_t = term_v if out_t is None else (out_t + term_v)
            if out_t is None:
                out_t = torch.zeros_like(out_p)
            return out_p, out_t

        ctx.save_for_backward(qp, qt, kp, kt, vp, vt, attn_mask, None, None, None)

        out_p = qp.new_empty(out_batch_shape + (l_len, d_v))
        out_t = qp.new_empty(out_batch_shape + (l_len, d_v))
        for s in range(0, l_len, q_blk):
            e = min(l_len, s + q_blk)
            qpc = qp[..., s:e, :]
            qtc = qt[..., s:e, :] if qt is not None else None
            p, _, pt = _sdpa_block_scores_and_probs(
                qpc,
                qtc,
                kp_T,
                kt_T,
                scale_factor=scale_factor,
                calc_dtype=calc_dtype,
                is_causal=is_causal,
                q_start=s,
                q_end=e,
                s_len=s_len,
                attn_mask=attn_mask,
                l_len=l_len,
            )
            p_m = p.to(dtype=dt)
            out_p[..., s:e, :] = torch.matmul(p_m, vp)
            ot_c: Optional[torch.Tensor] = None
            if pt is not None:
                ot_c = torch.matmul(pt.to(dtype=dt), vp)
            if vt is not None:
                term_v = torch.matmul(p_m, vt)
                ot_c = term_v if ot_c is None else (ot_c + term_v)
            if ot_c is None:
                out_t[..., s:e, :].zero_()
            else:
                out_t[..., s:e, :] = ot_c
        return out_p, out_t

    @staticmethod
    def backward(
        ctx: Any,
        grad_op: Optional[torch.Tensor],
        grad_ot: Optional[torch.Tensor],
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None,
        None,
        None,
        None,
        None,
    ]:
        if grad_op is None and grad_ot is None:
            return (None,) * 11
        qp, qt, kp, kt, vp, vt, attn_mask, saved_p, saved_u, saved_pt = ctx.saved_tensors
        is_causal: bool = ctx.is_causal
        scale_factor: float = ctx.scale_factor
        calc_dtype: torch.dtype = ctx.calc_dtype
        q_blk: int = ctx.q_blk
        dt = qp.dtype

        gop = grad_op.to(dtype=dt) if grad_op is not None else None
        got = grad_ot.to(dtype=dt) if grad_ot is not None else None

        l_len, s_len = int(qp.size(-2)), int(kp.size(-2))
        d_k = int(qp.size(-1))
        need_qp, need_qt, need_kp, need_kt, need_vp, need_vt = ctx.needs_input_grad[:6]
        need_qt = bool(need_qt and qt is not None)
        need_kt = bool(need_kt and kt is not None)
        need_vt = bool(need_vt and vt is not None)

        kp_T = kp.transpose(-2, -1)
        kt_T = kt.transpose(-2, -1) if kt is not None else None
        vp_T = vp.transpose(-2, -1)
        vt_T = vt.transpose(-2, -1) if vt is not None else None

        def _block_bwd(
            s: int,
            e: int,
        ) -> Tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]:
            qpc = qp[..., s:e, :]
            qtc = qt[..., s:e, :] if qt is not None else None
            gopc = gop[..., s:e, :] if gop is not None else None
            gotc = got[..., s:e, :] if got is not None else None

            if saved_p is not None and s == 0 and e == l_len:
                p, u, pt = saved_p, saved_u, saved_pt
            else:
                p, u, pt = _sdpa_block_scores_and_probs(
                    qpc,
                    qtc,
                    kp_T,
                    kt_T,
                    scale_factor=scale_factor,
                    calc_dtype=calc_dtype,
                    is_causal=is_causal,
                    q_start=s,
                    q_end=e,
                    s_len=s_len,
                    attn_mask=attn_mask,
                    l_len=l_len,
                )
            p_m = p.to(dtype=dt)
            pt_m = pt.to(dtype=dt) if pt is not None else None

            b_dvp: Optional[torch.Tensor] = None
            if need_vp:
                if gopc is not None:
                    b_dvp = torch.matmul(p_m.transpose(-2, -1), gopc)
                if gotc is not None and pt_m is not None:
                    term = torch.matmul(pt_m.transpose(-2, -1), gotc)
                    b_dvp = term if b_dvp is None else (b_dvp + term)

            b_dvt: Optional[torch.Tensor] = None
            if need_vt and gotc is not None:
                b_dvt = torch.matmul(p_m.transpose(-2, -1), gotc)

            if not (need_qp or need_qt or need_kp or need_kt):
                return None, None, None, None, b_dvp, b_dvt

            gp: Optional[torch.Tensor] = None
            if gopc is not None:
                gp = torch.matmul(gopc, vp_T).to(dtype=calc_dtype)
            if gotc is not None and vt_T is not None:
                term_gp = torch.matmul(gotc, vt_T).to(dtype=calc_dtype)
                gp = term_gp if gp is None else (gp + term_gp)

            gt: Optional[torch.Tensor] = None
            if gotc is not None and u is not None:
                gt = torch.matmul(gotc, vp_T).to(dtype=calc_dtype)

            pos = p > 0.0
            zeros = torch.zeros_like(p)
            dst_m: Optional[torch.Tensor] = None
            g_p_bar: Optional[torch.Tensor] = gp
            if gt is not None and u is not None:
                p_gt = torch.where(pos, p * gt, zeros).sum(dim=-1, keepdim=True)
                gt_c = gt - p_gt
                dst_m = (torch.where(pos, p * gt_c, zeros) * scale_factor).to(dtype=dt)
                g_p_bar = gt_c * u if g_p_bar is None else (g_p_bar + gt_c * u)

            dsp_m: Optional[torch.Tensor] = None
            if g_p_bar is not None:
                p_gpb = torch.where(pos, p * g_p_bar, zeros).sum(dim=-1, keepdim=True)
                dsp_m = (torch.where(pos, p * (g_p_bar - p_gpb), zeros) * scale_factor).to(dtype=dt)

            b_dqp: Optional[torch.Tensor] = None
            if need_qp:
                if dsp_m is not None:
                    b_dqp = torch.matmul(dsp_m, kp)
                if dst_m is not None and kt is not None:
                    term = torch.matmul(dst_m, kt)
                    b_dqp = term if b_dqp is None else (b_dqp + term)

            b_dqt: Optional[torch.Tensor] = None
            if need_qt and dst_m is not None:
                b_dqt = torch.matmul(dst_m, kp)

            b_dkp: Optional[torch.Tensor] = None
            if need_kp:
                if dsp_m is not None:
                    b_dkp = torch.matmul(dsp_m.transpose(-2, -1), qpc)
                if dst_m is not None and qtc is not None:
                    term = torch.matmul(dst_m.transpose(-2, -1), qtc)
                    b_dkp = term if b_dkp is None else (b_dkp + term)

            b_dkt: Optional[torch.Tensor] = None
            if need_kt and dst_m is not None:
                b_dkt = torch.matmul(dst_m.transpose(-2, -1), qpc)

            return b_dqp, b_dqt, b_dkp, b_dkt, b_dvp, b_dvt

        if q_blk >= l_len:
            dqp, dqt, dkp, dkt, dvp, dvt = _block_bwd(0, l_len)
            return (
                _reduce_grad_to_shape(dqp, tuple(qp.shape)) if dqp is not None else None,
                _reduce_grad_to_shape(dqt, tuple(qt.shape)) if (dqt is not None and qt is not None) else None,
                _reduce_grad_to_shape(dkp, tuple(kp.shape)) if dkp is not None else None,
                _reduce_grad_to_shape(dkt, tuple(kt.shape)) if (dkt is not None and kt is not None) else None,
                _reduce_grad_to_shape(dvp, tuple(vp.shape)) if dvp is not None else None,
                _reduce_grad_to_shape(dvt, tuple(vt.shape)) if (dvt is not None and vt is not None) else None,
                None,
                None,
                None,
                None,
                None,
            )

        dqp_acc = torch.zeros_like(qp) if need_qp else None
        dqt_acc = torch.zeros_like(qt) if (need_qt and qt is not None) else None
        dkp_acc = torch.zeros_like(kp) if need_kp else None
        dkt_acc = torch.zeros_like(kt) if (need_kt and kt is not None) else None
        dvp_acc = torch.zeros_like(vp) if need_vp else None
        dvt_acc = torch.zeros_like(vt) if (need_vt and vt is not None) else None
        qp_blk_shape = tuple(qp.shape[:-2]) + (0, d_k)
        for s in range(0, l_len, q_blk):
            e = min(l_len, s + q_blk)
            blk_q_shape = qp_blk_shape[:-2] + (e - s, d_k)
            b_dqp, b_dqt, b_dkp, b_dkt, b_dvp, b_dvt = _block_bwd(s, e)
            if dqp_acc is not None and b_dqp is not None:
                dqp_acc[..., s:e, :] = _reduce_grad_to_shape(b_dqp, blk_q_shape)
            if dqt_acc is not None and b_dqt is not None:
                dqt_acc[..., s:e, :] = _reduce_grad_to_shape(b_dqt, blk_q_shape)
            if dkp_acc is not None and b_dkp is not None:
                dkp_acc.add_(_reduce_grad_to_shape(b_dkp, tuple(kp.shape)))
            if dkt_acc is not None and b_dkt is not None and kt is not None:
                dkt_acc.add_(_reduce_grad_to_shape(b_dkt, tuple(kt.shape)))
            if dvp_acc is not None and b_dvp is not None:
                dvp_acc.add_(_reduce_grad_to_shape(b_dvp, tuple(vp.shape)))
            if dvt_acc is not None and b_dvt is not None and vt is not None:
                dvt_acc.add_(_reduce_grad_to_shape(b_dvt, tuple(vt.shape)))
        return dqp_acc, dqt_acc, dkp_acc, dkt_acc, dvp_acc, dvt_acc, None, None, None, None, None


def _fwad_safe_sdpa_decomposed(
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    *,
    attn_mask: Optional[torch.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale_factor: float,
    target_dtype: torch.dtype,
    calc_dtype: torch.dtype,
) -> torch.Tensor:
    """Decomposed exact ``fwAD + .backward()`` math SDPA fallback (used for ``dropout_p > 0`` or dual masks)."""
    l_len, s_len = int(q_m.size(-2)), int(k_m.size(-2))
    attn_weight = torch.matmul(q_m, k_m.transpose(-2, -1))
    attn_weight = _cast_dual_dtype(attn_weight, calc_dtype) * scale_factor
    if is_causal:
        causal_mask = torch.ones((l_len, s_len), dtype=torch.bool, device=q_m.device).tril(diagonal=0)
        attn_weight = attn_weight.masked_fill(~causal_mask, float("-inf"))
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_weight = attn_weight.masked_fill(~attn_mask, float("-inf"))
        else:
            attn_weight = attn_weight + _cast_dual_dtype(attn_mask, calc_dtype)

    attn_weight = _fwad_safe_softmax(attn_weight, dim=-1, dtype=calc_dtype, is_log=False)
    if dropout_p > 0.0:
        attn_weight = F.dropout(attn_weight, p=float(dropout_p), training=True)
    attn_weight = _cast_dual_dtype(attn_weight, target_dtype)
    return torch.matmul(attn_weight, v_m)


def _fwad_safe_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Exact ``fwAD + .backward()``-safe SDPA with analytical zero-``[B,H,L,S]``-saved backward and Q-tiling."""
    if is_causal and attn_mask is not None:
        raise RuntimeError("Explicit attn_mask should not be set when is_causal=True")
    l_len, s_len = int(query.size(-2)), int(key.size(-2))
    scale_factor = (1.0 / math.sqrt(float(query.size(-1)))) if scale is None else float(scale)

    if enable_gqa and query.ndim >= 3 and key.ndim >= 3 and query.size(-3) != key.size(-3):
        hq, hk = int(query.size(-3)), int(key.size(-3))
        if hk <= 0 or hq % hk != 0:
            raise RuntimeError(
                f"Expected query heads ({hq}) to be divisible by key/value heads ({hk}) for enable_gqa=True"
            )
        rep = hq // hk
        key = key.repeat_interleave(rep, dim=-3)
        value = value.repeat_interleave(rep, dim=-3)

    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        target_dtype = torch.get_autocast_dtype("cuda")
    elif query.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        target_dtype = torch.get_autocast_dtype("cpu")
    else:
        target_dtype = query.dtype

    q_m = _cast_dual_dtype(query, target_dtype)
    k_m = _cast_dual_dtype(key, target_dtype)
    v_m = _cast_dual_dtype(value, target_dtype)
    calc_dtype = torch.float32 if target_dtype in (torch.bfloat16, torch.float16) else target_dtype

    mask_has_dual_or_grad = False
    if attn_mask is not None:
        mask_p, mask_t = fwAD.unpack_dual(attn_mask)
        mask_has_dual_or_grad = bool(mask_t is not None or mask_p.requires_grad)

    qp, qt = fwAD.unpack_dual(q_m)
    kp, kt = fwAD.unpack_dual(k_m)
    vp, vt = fwAD.unpack_dual(v_m)
    has_dual = (qt is not None) or (kt is not None) or (vt is not None)

    if (
        not has_dual
        or dropout_p > 0.0
        or mask_has_dual_or_grad
        or l_len == 0
        or s_len == 0
    ):
        return _fwad_safe_sdpa_decomposed(
            q_m,
            k_m,
            v_m,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale_factor=scale_factor,
            target_dtype=target_dtype,
            calc_dtype=calc_dtype,
        )

    batch_shapes: List[Tuple[int, ...]] = [tuple(qp.shape[:-2]), tuple(kp.shape[:-2]), tuple(vp.shape[:-2])]
    if attn_mask is not None and attn_mask.ndim >= 3:
        batch_shapes.append(tuple(attn_mask.shape[:-2]))
    out_batch_shape = tuple(torch.broadcast_shapes(*batch_shapes)) if batch_shapes else ()
    batch_heads = math.prod(out_batch_shape) if out_batch_shape else 1
    if batch_heads * l_len * s_len <= _ATTN_SDPA_MAX_BLOCK_ELEMS and l_len <= 256:
        q_blk = l_len
    else:
        q_blk = max(32, min(256, l_len, _ATTN_SDPA_MAX_BLOCK_ELEMS // max(1, batch_heads * s_len)))

    op, ot = _ExactFwADSDPA.apply(
        qp,
        qt,
        kp,
        kt,
        vp,
        vt,
        attn_mask,
        is_causal,
        scale_factor,
        calc_dtype,
        q_blk,
    )
    return fwAD.make_dual(op, ot)


class _FwADSafeAttentionMode(TorchFunctionMode):
    """Context-scoped ``TorchFunctionMode`` enabling exact ``fwAD + .backward()`` through softmax/SDPA/MHA/LN."""

    def __torch_function__(
        self,
        func: Any,
        types_: Tuple[type, ...],
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if func is F.scaled_dot_product_attention:
            return _fwad_safe_sdpa(*args, **(kwargs or {}))
        if func in _SOFTMAX_FUNCS:
            kw = kwargs or {}
            x = args[0]
            dim = args[1] if len(args) > 1 else kw.get("dim", None)
            if func is F.softmax:
                dtype = args[3] if len(args) > 3 else kw.get("dtype", None)
            else:
                dtype = args[2] if len(args) > 2 else kw.get("dtype", None)
            return _fwad_safe_softmax(x, dim=dim, dtype=dtype, is_log=False)
        if func in _LOG_SOFTMAX_FUNCS:
            kw = kwargs or {}
            x = args[0]
            dim = args[1] if len(args) > 1 else kw.get("dim", None)
            if func is F.log_softmax:
                dtype = args[3] if len(args) > 3 else kw.get("dtype", None)
            else:
                dtype = args[2] if len(args) > 2 else kw.get("dtype", None)
            return _fwad_safe_softmax(x, dim=dim, dtype=dtype, is_log=True)
        if func in _LAYERNORM_FUNCS:
            return _fwad_safe_layer_norm(*args, **(kwargs or {}))
        bypass = _FWAD_COMPOSITE_BYPASS.get(func)
        if bypass is not None:
            with self:
                return bypass(*args, **(kwargs or {}))
        if kwargs is None:
            return func(*args)
        return func(*args, **kwargs)


_FWAD_SAFE_ATTN_MODE = _FwADSafeAttentionMode()


@contextmanager
def _fwad_dual_context(use_attn_mode: bool) -> Iterator[None]:
    """Enter ``fwAD.dual_level()``, scoping ``_FwADSafeAttentionMode`` strictly to attention/softmax/LN critics."""
    if use_attn_mode:
        with _FWAD_SAFE_ATTN_MODE, fwAD.dual_level():
            yield
    else:
        with fwAD.dual_level():
            yield


def _has_spatial_dims(x: torch.Tensor) -> bool:
    """Return True iff ``x`` has non-singleton spatial dimensions beyond ``(B, C)``."""
    return x.ndim >= 3 and any(int(s) > 1 for s in x.shape[2:])


def _get_batched_tangent_helpers(
    m: int, b: int, dim: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (m, b, dim, device)
    cached = _BAT_TANGENT_CACHE.get(key)
    if cached is None:
        salts_t = torch.arange(1, m + 1, device=device, dtype=torch.int64).view(m, 1, 1)
        col_idx = torch.arange(dim, device=device, dtype=torch.int64).view(1, 1, dim)
        arange_b = torch.arange(b, device=device, dtype=torch.int64).view(1, b).expand(m, b)
        cached = (salts_t, col_idx, arange_b)
        if len(_BAT_TANGENT_CACHE) < 64:
            _BAT_TANGENT_CACHE[key] = cached
    return cached


@torch.no_grad()
def _prepare_batched_highd_tangent_plans(
    x_stack: torch.Tensor,
    phase: float,
    *,
    pool_k: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact batched ``[M, B, D]`` version of ``_prepare_spatial_tangent_plan`` for unconditioned ``dim > 16``."""
    m, b, dim = int(x_stack.shape[0]), int(x_stack.shape[1]), int(x_stack.shape[2])
    flat = x_stack.float()
    salts_t, col_idx, arange_b = _get_batched_tangent_helpers(m, b, dim, flat.device)
    proj = flat[:, :, 0] + 0.61803398875 * flat[:, :, 1]
    order = torch.argsort(proj, dim=1, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, arange_b)
    p_base = int(phase * 1073741824.0)
    p_int = (p_base + salts_t * 7919) & 0xFFFFFFFF
    h = (ranks.unsqueeze(2) * 2654435761 + col_idx * 2246822519 + p_int * 3266489917 + 374761393) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 3266489917) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    u_all = (torch.where((h & 1) == 0, 1.0, -1.0) / math.sqrt(float(dim))).to(dtype=x_stack.dtype)

    k_eff = min(pool_k, b)
    d2 = torch.stack([torch.cdist(flat[i], flat[i], p=2.0) for i in range(m)], dim=0).pow(2)
    knn_d2, knn_idx = torch.topk(d2, k=k_eff, dim=2, largest=False)
    bw2 = knn_d2[:, :, min(k_eff - 1, max(1, k_eff // 2))].clamp_min(1e-5).unsqueeze(2)
    weights = torch.exp(-0.5 * knn_d2 / bw2)
    weights.div_(weights.sum(dim=2, keepdim=True).clamp_min_(1e-12))
    return u_all, knn_idx, weights


def _universal_image_unit_tangent(x: torch.Tensor, phase: float, salt: int) -> torch.Tensor:
    """Zero-RNG isotropic unit tangent ``||u_i||_2 = 1`` for any tensor."""
    b = int(x.shape[0])
    d = max(1, int(x[0].numel()))
    if d <= 8192:
        ranks = torch.arange(b, device=x.device, dtype=torch.int64)
        u = _murmur32_signs(ranks, d, phase, salt, x.device)
        u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return u.to(dtype=x.dtype).reshape_as(x)
    return _separable_image_unit_perturbation(x, phase, salt=salt)


@torch.no_grad()
def _orthogonal_unit_probes(
    x: torch.Tensor,
    phase: float,
    *,
    salt: int,
    k_probes: int,
) -> List[torch.Tensor]:
    """Generate ``k_probes`` zero-RNG, zero-sync per-sample orthonormal unit probes ``||u_k||_2 = 1``."""
    b = int(x.shape[0])
    d = max(1, int(x[0].numel()))
    k_eff = max(1, min(int(k_probes), d))
    if k_eff == 1 and d > 8192:
        return [_separable_image_unit_perturbation(x, phase, salt=salt)]
    ranks = torch.arange(b, device=x.device, dtype=torch.int64)
    probes_f: List[torch.Tensor] = []
    for k in range(k_eff):
        ph_k = (phase + float(k) * _GOLDEN_CONJ) % 1.0
        salt_k = salt + 31 * k
        if d <= 8192:
            u = _murmur32_signs(ranks + 257 * k, d, ph_k, salt_k, x.device)
        else:
            u = _separable_image_unit_perturbation(x, ph_k, salt=salt_k).reshape(b, d).float()
        for prev in probes_f:
            u = u - (u * prev).sum(dim=1, keepdim=True) * prev
        nrm = u.norm(dim=1, keepdim=True)
        if probes_f:
            bad = nrm < 1e-5
            alt = torch.roll(probes_f[-1], shifts=1, dims=1)
            alt[:, 0] = -alt[:, 0]
            for prev in probes_f:
                alt = alt - (alt * prev).sum(dim=1, keepdim=True) * prev
            u = torch.where(bad, alt, u)
            nrm = u.norm(dim=1, keepdim=True)
        probes_f.append(u / nrm.clamp_min(1e-8))
    return [u.to(dtype=x.dtype).reshape_as(x) for u in probes_f]


def _bn_dual_bf16_hook(
    _module: nn.Module,
    _inputs: Tuple[Any, ...],
    output: Any,
) -> Any:
    """Keep BatchNorm/InstanceNorm dual primal + tangent aligned in BF16 during autocast fwAD passes."""
    if isinstance(output, torch.Tensor):
        primal, tangent = fwAD.unpack_dual(output)
        if tangent is not None and (primal.dtype != torch.bfloat16 or tangent.dtype != torch.bfloat16):
            return fwAD.make_dual(primal.to(dtype=torch.bfloat16), tangent.to(dtype=torch.bfloat16))
    return output


def _code_references_attn_ops(
    fn: Any,
    *,
    owner: Optional[Any] = None,
    max_depth: int = 4,
    visited: Optional[set[int]] = None,
) -> bool:
    """Recursively inspect ``fn`` code objects (and local helper calls up to ``max_depth``) for softmax/SDPA/LN."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    if visited is None:
        visited = set()
    cid = id(code)
    if cid in visited:
        return False
    visited.add(cid)

    names = set(code.co_names)
    if _ATTN_FWAD_CODE_NAMES & names:
        return True
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            if _ATTN_FWAD_CODE_NAMES & set(const.co_names):
                return True
    if max_depth <= 0:
        return False

    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict):
        for name in names:
            target = fn_globals.get(name)
            if target is not None and callable(target) and getattr(target, "__code__", None) is not None:
                mod_name = getattr(target, "__module__", "") or ""
                if not mod_name.startswith("torch."):
                    if _code_references_attn_ops(target, owner=None, max_depth=max_depth - 1, visited=visited):
                        return True
    if owner is not None:
        owner_cls = type(owner)
        for name in names:
            attr = getattr(owner_cls, name, None)
            if attr is not None and callable(attr) and getattr(attr, "__code__", None) is not None:
                if _code_references_attn_ops(attr, owner=owner, max_depth=max_depth - 1, visited=visited):
                    return True
    return False


def _critic_needs_fwad_attn_mode(critic: Optional[nn.Module]) -> bool:
    """Detect Attention/SDPA/Softmax/LayerNorm critics that benefit from ``_FwADSafeAttentionMode`` (0 DCGAN overhead)."""
    if not isinstance(critic, nn.Module):
        return True
    visited: set[int] = set()
    for mod in critic.modules():
        if isinstance(mod, _ATTN_FWAD_MODULE_TYPES):
            return True
        if _code_references_attn_ops(getattr(type(mod), "forward", None), owner=mod, visited=visited):
            return True
        inst_fwd = mod.__dict__.get("forward")
        if inst_fwd is not None and _code_references_attn_ops(inst_fwd, owner=mod, visited=visited):
            return True
    return False


def _critic_needs_secant(critic: Optional[nn.Module]) -> bool:
    """Attention/SDPA/Softmax critics now execute on exact ``fwAD`` via ``_FwADSafeAttentionMode``."""
    del critic
    return False


def _scale_safe_row_norm(flat: torch.Tensor) -> torch.Tensor:
    """Exact ``1e-30``-safe, overflow-safe per-row Euclidean norm without FP32 squaring underflow."""
    max_abs = flat.abs().amax(dim=1, keepdim=True)
    safe_max = torch.where(max_abs > 0.0, max_abs, torch.ones_like(max_abs))
    return (flat / safe_max).norm(dim=1) * max_abs.squeeze(1)


def _is_bf16_eval_context(x_probe: torch.Tensor, critic_module: Optional[nn.Module]) -> Tuple[bool, bool]:
    """Return ``(is_bf16, cuda_bf16_autocast)`` for dtype-aware fwAD hooks and central-secant step size."""
    cuda_bf16_autocast = bool(
        x_probe.is_cuda
        and (
            (isinstance(critic_module, nn.Module) and bool(getattr(critic_module, "bf16", False)))
            or (
                torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
            )
        )
    )
    is_bf16 = bool(
        cuda_bf16_autocast
        or x_probe.dtype == torch.bfloat16
        or (
            isinstance(critic_module, nn.Module)
            and any(p.dtype == torch.bfloat16 for p in critic_module.parameters())
        )
    )
    return is_bf16, cuda_bf16_autocast


def _secant_step_size(
    x_probe: torch.Tensor,
    *,
    is_bf16: bool,
    quantized_fprop: bool,
) -> float:
    """Compute scale-equivariant, dtype-aware central-secant step ``h`` (1e-3*scale FP32, 1e-2*scale BF16)."""
    with torch.no_grad():
        scale = float(_scale_safe_row_norm(x_probe.detach().float().flatten(1)).mean().item())
    if not math.isfinite(scale) or scale <= 1e-30:
        scale = math.sqrt(float(max(1, int(x_probe[0].numel()))))
    h_coeff = 1e-2 if is_bf16 else 1e-3
    if quantized_fprop:
        h_coeff = max(h_coeff, 0.04)
    return float(h_coeff * scale)


def _debiased_fwad_sq(sq: torch.Tensor) -> torch.Tensor:
    """Unbiased batch-shrinkage variance reduction for probe sq before convex EBI cap (L2-4)."""
    n = int(sq.shape[0])
    if n < 2:
        return sq
    alpha = 0.88 * (float(n - 1) / float(n))
    return (1.0 - alpha) * sq + alpha * sq.mean()


_BCE_HALF_CURVATURE_MARGIN: float = 4.0 * math.log(1.0 + math.sqrt(2.0))


class _UnifiedV19PenaltyKernel(_UnifiedPenaltyKernel):
    """Unified-v19 strictly zero-``autograd.grad`` 3-regime Born-Infeld critic penalty kernel.

    Regimes:
    - ``fwad_exact``: batched identity-basis ``fwAD`` (``[B * d, ...]`` with ``eye(d)`` tangents) for ``d <= 16``.
    - ``fwad_debiased``: native multi-probe ``fwAD`` for Conv2d / BN / GN / LN / EmulatedLinear / Attention /
      SDPA / Softmax critics (FP32 & BF16, using context-scoped ``_FwADSafeAttentionMode`` when needed).
    - ``secant_debiased``: 1st-order central-secant Hutchinson fallback strictly for ops that genuinely raise
      under ``fwAD`` (dtype-aware ``h``: ``1e-3 * scale`` FP32, ``1e-2 * scale`` BF16).
    """

    def __init__(self, *, record: Any = None, **kwargs: Any) -> None:
        rec = UnifiedV19StepRecord() if record is None else record
        super().__init__(record=rec, **kwargs)
        self.arm = "unified_v19"
        self._last_image_grad_mode: str = ""
        self._fwad_unsupported: set[int] = set()
        self._critic_attn_cache: "weakref.WeakKeyDictionary[nn.Module, bool]" = weakref.WeakKeyDictionary()

    def _should_use_fwad_attn_mode(self, critic_module: Optional[nn.Module]) -> bool:
        if not isinstance(critic_module, nn.Module):
            return True
        cached = self._critic_attn_cache.get(critic_module)
        if cached is not None:
            return cached
        flag = _critic_needs_fwad_attn_mode(critic_module)
        self._critic_attn_cache[critic_module] = flag
        return flag

    def _run_fwad_call(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x_in: torch.Tensor,
        u_in: torch.Tensor,
        *,
        critic_module: Optional[nn.Module],
        use_attn_mode: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            with _fwad_dual_context(use_attn_mode):
                yd = fn(fwAD.make_dual(x_in, u_in))
                y_out, jvp = fwAD.unpack_dual(yd)
        except (RuntimeError, NotImplementedError, TypeError) as exc:
            if _is_oom_error(exc):
                raise
            if use_attn_mode:
                raise
            if isinstance(critic_module, nn.Module):
                self._critic_attn_cache[critic_module] = True
            with _fwad_dual_context(True):
                yd = fn(fwAD.make_dual(x_in, u_in))
                y_out, jvp = fwAD.unpack_dual(yd)
        if jvp is None:
            raise NotImplementedError("dual tangent dropped")
        return y_out, jvp

    @property
    def beta(self) -> float:
        return self.ebi_beta

    @torch.no_grad()
    def _build_geodesic_chord(
        self,
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        *,
        is_conditioned: bool = False,
    ) -> Tuple[torch.Tensor, float]:
        """Exact fast-path geodesic chord: zero-sync ``ell_t``, fast sort quantile, and 1-buffer in-place Sinkhorn."""
        b_n = x_real.shape[0]
        phi = float(getattr(self.record, "t1c_chord_phase", 0.0))
        next_phi = (phi + _GOLDEN_CONJ) % 1.0
        if hasattr(self.record, "t1c_chord_phase"):
            self.record.t1c_chord_phase = next_phi
        idx_f = (torch.arange(b_n, device=x_real.device, dtype=torch.float32) + 0.5) / float(b_n)
        alpha_1d = ((idx_f + phi) % 1.0).to(dtype=x_real.dtype)
        alpha = alpha_1d.reshape(b_n, *([1] * (x_real.ndim - 1)))
        if is_conditioned or b_n <= 1:
            y_pair = x_real.detach()
        else:
            ell_init = bool(getattr(self.record, "t1c_ell_initialized", False))
            ell_t: Optional[torch.Tensor] = None
            reusable_buf: Optional[torch.Tensor] = None
            if ell_init:
                ell_cached = getattr(self.record, "_t1c_ell_t", None)
                if ell_cached is not None and ell_cached.device == x_real.device:
                    ell_t = ell_cached.detach().float()
                else:
                    ell_s = float(getattr(self.record, "t1c_ell_ema", 0.0))
                    if ell_s > 1e-6:
                        ell_t = x_real.new_full((), ell_s, dtype=torch.float32)
            if ell_t is None:
                y_flat = project_transport_features(x_real.detach(), max_spatial=8).float()
                dim_y = max(1, y_flat.shape[-1])
                akt_exp = max(0.0, (1.0 / float(dim_y)) - 0.5)
                if self.akt_horizon and akt_exp > 0.0:
                    if self.akt_mode == "weibull":
                        q_rate = max(1e-6, -math.log(max(1e-6, 1.0 - 0.25)))
                        akt_factor = ((2.0 * math.e * float(b_n)) / q_rate) ** akt_exp
                    else:
                        akt_factor = float(b_n) ** akt_exp
                else:
                    akt_factor = 1.0
                scale = y_flat.abs().amax().clamp_min(1.0)
                y_unit = y_flat / scale
                dist_unit = torch.cdist(y_unit, y_unit, p=2.0)
                dist_unit.fill_diagonal_(0.0)
                d_max = dist_unit.amax()
                thresh = 1e-5 * d_max
                dist_unit.fill_diagonal_(float("inf"))
                k_nn = min(b_n - 1, max(1, b_n // 200))
                if k_nn == 1:
                    nn_dist = dist_unit.amin(dim=-1)
                else:
                    nn_dist = torch.topk(dist_unit, k=k_nn, dim=-1, largest=False).values[:, -1]
                s_nn = nn_dist.sort().values
                pos_q = 0.25 * float(b_n - 1)
                lo_q = int(math.floor(pos_q))
                hi_q = int(math.ceil(pos_q))
                q_raw = s_nn[lo_q] if lo_q == hi_q else torch.lerp(s_nn[lo_q], s_nn[hi_q], pos_q - float(lo_q))
                dist_unit.masked_fill_(dist_unit <= thresh, float("inf"))
                pos_min = dist_unit.amin()
                rms_unit = y_unit.square().mean().sqrt()
                tie_base = torch.where(torch.isfinite(pos_min), 0.15 * pos_min, 0.05 * d_max)
                raw_unit = torch.where(q_raw <= thresh, tie_base, q_raw)
                nonzero_val = scale * akt_factor * raw_unit + 1e-6
                dirac_val = 0.05 * torch.clamp_min(scale * rms_unit, 1.0) + 1e-6
                ell_t = torch.where(d_max == 0.0, dirac_val, nonzero_val)
                reusable_buf = dist_unit

            c_hat = T1CouplingLoss._born_infeld_c_hat_detached(x_fake, x_real, ell_t)
            L_bal = -c_hat.float() * 4.0
            v_s = -torch.logsumexp(L_bal, dim=0)
            u_s = -torch.logsumexp(L_bal + v_s.unsqueeze(0), dim=1)
            for _ in range(5):
                v_s = -torch.logsumexp(L_bal + u_s.unsqueeze(1), dim=0)
                u_s = -torch.logsumexp(L_bal + v_s.unsqueeze(0), dim=1)
            buf = reusable_buf if (reusable_buf is not None and reusable_buf.shape == L_bal.shape) else torch.empty_like(L_bal)
            torch.add(L_bal, u_s.unsqueeze(1), out=buf)
            buf.add_(v_s.unsqueeze(0)).exp_()
            buf.div_(buf.sum(dim=1, keepdim=True).clamp_min_(1e-12))
            cdf = buf.cumsum_(dim=1)
            u_qmc = (idx_f + ((phi * _PLASTIC_CONJ) % 1.0)) % 1.0
            j_idx = (cdf < u_qmc.unsqueeze(1)).sum(dim=1).clamp_(0, b_n - 1)
            y_pair = x_real.detach()[j_idx]
        return ((1.0 - alpha) * x_fake.detach() + alpha * y_pair).detach(), phi

    @staticmethod
    def _enter_bn_eval_and_hooks(
        critic_module: Optional[nn.Module],
        *,
        has_batchnorm: bool,
        has_instancenorm: bool,
        attach_bf16_dual_hook: bool,
    ) -> Tuple[List[Tuple[nn.Module, bool]], List[Any]]:
        bn_modes: List[Tuple[nn.Module, bool]] = []
        bn_hooks: List[Any] = []
        if not isinstance(critic_module, nn.Module):
            return bn_modes, bn_hooks
        if has_batchnorm or (has_instancenorm and attach_bf16_dual_hook):
            for mod in critic_module.modules():
                if has_batchnorm and isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    bn_modes.append((mod, mod.training))
                    mod.eval()
                    if attach_bf16_dual_hook:
                        bn_hooks.append(mod.register_forward_hook(_bn_dual_bf16_hook))
                elif (
                    has_instancenorm
                    and attach_bf16_dual_hook
                    and isinstance(mod, torch.nn.modules.instancenorm._InstanceNorm)
                ):
                    bn_hooks.append(mod.register_forward_hook(_bn_dual_bf16_hook))
        return bn_modes, bn_hooks

    @staticmethod
    def _exit_bn_eval_and_hooks(bn_modes: List[Tuple[nn.Module, bool]], bn_hooks: List[Any]) -> None:
        for h in bn_hooks:
            h.remove()
        for mod, flag in bn_modes:
            mod.training = flag

    def _eval_fwad_exact_sq(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]],
        x_probe: torch.Tensor,
        *,
        can_stack_basis: bool,
        batch_mult: int = 1,
        has_batchnorm: bool,
        has_instancenorm: bool,
        critic_module: Optional[nn.Module],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact low-D (``d <= 16``) batched identity-basis ``fwAD`` (``[B * d, ...]`` with ``eye(d)`` tangents)."""
        x_det = x_probe.detach()
        b_p = int(x_det.shape[0])
        dim = max(1, int(x_det[0].numel()))
        tail_ones = (1,) * (x_det.ndim - 1)
        rep_fn = live_rep if live_rep is not None else (lambda z_in, _m: live(z_in))

        _, cuda_bf16_autocast = _is_bf16_eval_context(x_det, critic_module)
        use_bf16_dual_hook = bool(
            (has_batchnorm or has_instancenorm)
            and cuda_bf16_autocast
            and isinstance(critic_module, nn.Module)
        )
        in_dtype = torch.bfloat16 if use_bf16_dual_hook else x_det.dtype
        x_in = x_det.to(dtype=in_dtype)
        eye_d = torch.eye(dim, device=x_det.device, dtype=in_dtype)
        use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
        use_ckpt_axes = bool(
            use_attn_mode
            and dim > 1
            and torch.is_grad_enabled()
            and (dim * b_p > _ATTN_FWAD_MAX_CHUNK_B)
        )

        if use_ckpt_axes:
            def _run_axis_first(x_c: torch.Tensor, u_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                self.record._in_penalty = True
                c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    attach_bf16_dual_hook=use_bf16_dual_hook,
                )
                try:
                    y_a, jvp_a = self._run_fwad_call(
                        live,
                        x_c,
                        u_c,
                        critic_module=critic_module,
                        use_attn_mode=True,
                    )
                    return _format_logits_2d(y_a, b_p), _format_logits_2d(jvp_a.float(), b_p).square().mean(dim=-1)
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            def _run_axis_sq(x_c: torch.Tensor, u_c: torch.Tensor) -> torch.Tensor:
                prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                self.record._in_penalty = True
                c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    attach_bf16_dual_hook=use_bf16_dual_hook,
                )
                try:
                    _, jvp_a = self._run_fwad_call(
                        live,
                        x_c,
                        u_c,
                        critic_module=critic_module,
                        use_attn_mode=True,
                    )
                    return _format_logits_2d(jvp_a.float(), b_p).square().mean(dim=-1)
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            y_first_c: Optional[torch.Tensor] = None
            sq_acc_c = x_det.new_zeros((b_p,), dtype=torch.float32)
            for axis in range(dim):
                u_axis = eye_d[axis].unsqueeze(0).expand(b_p, dim).reshape_as(x_in).contiguous()
                if y_first_c is None:
                    y_first_c, sq_a = _grad_checkpoint(
                        _run_axis_first,
                        x_in,
                        u_axis,
                        use_reentrant=False,
                        preserve_rng_state=True,
                    )
                else:
                    sq_a = _grad_checkpoint(
                        _run_axis_sq,
                        x_in,
                        u_axis,
                        use_reentrant=False,
                        preserve_rng_state=True,
                    )
                sq_acc_c = sq_acc_c + sq_a
            assert y_first_c is not None
            return y_first_c, sq_acc_c

        bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
            critic_module,
            has_batchnorm=has_batchnorm,
            has_instancenorm=has_instancenorm,
            attach_bf16_dual_hook=use_bf16_dual_hook,
        )
        try:
            if dim == 1:
                u1 = torch.ones_like(x_in)
                y_1, jvp_1 = self._run_fwad_call(
                    lambda z_d: rep_fn(z_d, batch_mult),
                    x_in,
                    u1,
                    critic_module=critic_module,
                    use_attn_mode=use_attn_mode,
                )
                return _format_logits_2d(y_1, b_p), _format_logits_2d(jvp_1.float(), b_p).square().mean(dim=-1)

            allow_stack_basis = bool(
                can_stack_basis
                and not has_batchnorm
                and (not use_attn_mode or (dim * b_p <= _ATTN_FWAD_MAX_CHUNK_B))
            )
            if allow_stack_basis:
                x_rep = x_in.repeat((dim,) + tail_ones)
                u_rep = eye_d.repeat_interleave(b_p, dim=0).reshape_as(x_rep)
                y_rep, jvp_rep = self._run_fwad_call(
                    lambda z_d: rep_fn(z_d, dim * batch_mult),
                    x_rep,
                    u_rep,
                    critic_module=critic_module,
                    use_attn_mode=use_attn_mode,
                )
                y_2d = _format_logits_2d(y_rep[:b_p], b_p)
                sq = _format_logits_2d(jvp_rep.float(), dim * b_p).square().mean(dim=-1).reshape(dim, b_p).sum(dim=0)
                return y_2d, sq

            y_first: Optional[torch.Tensor] = None
            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            for axis in range(dim):
                u_axis = eye_d[axis].unsqueeze(0).expand(b_p, dim).reshape_as(x_in).contiguous()
                use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
                y_a, jvp_a = self._run_fwad_call(
                    live,
                    x_in,
                    u_axis,
                    critic_module=critic_module,
                    use_attn_mode=use_attn_mode,
                )
                if y_first is None:
                    y_first = _format_logits_2d(y_a, b_p)
                sq_acc = sq_acc + _format_logits_2d(jvp_a.float(), b_p).square().mean(dim=-1)
            assert y_first is not None
            return y_first, sq_acc
        finally:
            self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)

    def _eval_fwad_debiased_sq(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]],
        x_probe: torch.Tensor,
        phi: float,
        *,
        salt: int,
        dim: int,
        k_probes: int,
        can_stack_probes: bool,
        has_batchnorm: bool,
        has_instancenorm: bool,
        critic_module: Optional[nn.Module],
        can_slice_batch: bool = False,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        prefer_checkpoint: bool = False,
    ) -> torch.Tensor:
        """Multi-probe orthogonal ``fwAD`` estimator ``(dim / K) * sum_k ||J_D(x) u_k||_2^2`` (0 ``autograd.grad``)."""
        x_det = x_probe.detach()
        b_p = int(x_det.shape[0])
        probes = _orthogonal_unit_probes(x_det, phi, salt=salt, k_probes=k_probes)
        k_eff = len(probes)
        _, cuda_bf16_autocast = _is_bf16_eval_context(x_det, critic_module)
        use_bf16_dual_hook = bool(
            (has_batchnorm or has_instancenorm)
            and cuda_bf16_autocast
            and isinstance(critic_module, nn.Module)
        )
        in_dtype = torch.bfloat16 if use_bf16_dual_hook else x_det.dtype
        x_in = x_det.to(dtype=in_dtype)
        is_cl = x_in.ndim == 4 and x_in.is_contiguous(memory_format=torch.channels_last)
        use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
        chunk_b = _attn_chunk_batch_size(b_p, dim) if can_slice_batch else b_p

        if use_attn_mode:
            total_elems = k_eff * b_p * dim
            use_ckpt = bool(
                torch.is_grad_enabled()
                and (
                    chunk_b < b_p
                    or total_elems > (2 * _ATTN_FWAD_ELEM_BUDGET)
                    or (prefer_checkpoint and total_elems > _ATTN_FWAD_ELEM_BUDGET)
                )
            )
            max_stack_b = (
                max(1, min(2 * _ATTN_FWAD_MAX_CHUNK_B, max(16, (2 * _ATTN_FWAD_ELEM_BUDGET) // max(1, dim))))
                if not use_ckpt
                else max(1, min(_ATTN_FWAD_MAX_CHUNK_B, max(16, _ATTN_FWAD_ELEM_BUDGET // max(1, dim))))
            )
            g_stack = (
                min(k_eff, max(1, max_stack_b // max(1, b_p)))
                if (can_stack_probes and not has_batchnorm and k_eff > 1 and live_rep is not None and chunk_b >= b_p)
                else 1
            )
            if not use_ckpt and chunk_b >= b_p:
                bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    attach_bf16_dual_hook=use_bf16_dual_hook,
                )
                try:
                    sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
                    if g_stack > 1 and live_rep is not None:
                        tail_ones = (1,) * (x_in.ndim - 1)
                        for s_k in range(0, k_eff, g_stack):
                            sub_probes = probes[s_k : s_k + g_stack]
                            g_cur = len(sub_probes)
                            x_rep = x_in.repeat((g_cur,) + tail_ones) if g_cur > 1 else x_in
                            if is_cl and g_cur > 1:
                                x_rep = x_rep.contiguous(memory_format=torch.channels_last)
                            if is_cl:
                                u_rep = torch.cat(
                                    [u.to(dtype=in_dtype, memory_format=torch.channels_last) for u in sub_probes],
                                    dim=0,
                                ).contiguous(memory_format=torch.channels_last)
                            else:
                                u_rep = torch.cat([u.to(dtype=in_dtype) for u in sub_probes], dim=0)
                            _, jvp_g = self._run_fwad_call(
                                (lambda z_d, _m=g_cur: live_rep(z_d, _m)) if g_cur > 1 else live,
                                x_rep,
                                u_rep,
                                critic_module=critic_module,
                                use_attn_mode=True,
                            )
                            j2d_g = _format_logits_2d(jvp_g.float(), g_cur * b_p)
                            sq_acc = sq_acc + j2d_g.square().mean(dim=-1).reshape(g_cur, b_p).sum(dim=0)
                    else:
                        for u_k in probes:
                            u_in = (
                                u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                                if is_cl
                                else u_k.to(dtype=in_dtype)
                            )
                            _, jvp_k = self._run_fwad_call(
                                live,
                                x_in,
                                u_in,
                                critic_module=critic_module,
                                use_attn_mode=True,
                            )
                            j2d_k = _format_logits_2d(jvp_k.float(), b_p)
                            sq_acc = sq_acc + j2d_k.square().mean(dim=-1)
                    return (float(dim) / float(k_eff)) * sq_acc
                finally:
                    self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)

            slice_fn = live_slice if live_slice is not None else (lambda z_d, _s, _e: live(z_d))

            def _run_attn_chunk(
                x_c: torch.Tensor,
                u_c: torch.Tensor,
                start_idx: int,
                end_idx: int,
            ) -> torch.Tensor:
                prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                self.record._in_penalty = True
                c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    attach_bf16_dual_hook=use_bf16_dual_hook,
                )
                try:
                    fn_c = (
                        (lambda z_d: slice_fn(z_d, start_idx, end_idx))
                        if (start_idx != 0 or end_idx != b_p)
                        else live
                    )
                    _, jvp_c = self._run_fwad_call(
                        fn_c,
                        x_c,
                        u_c,
                        critic_module=critic_module,
                        use_attn_mode=True,
                    )
                    j2d_c = _format_logits_2d(jvp_c.float(), end_idx - start_idx)
                    return j2d_c.square().mean(dim=-1)
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            for u_k in probes:
                if can_slice_batch and chunk_b < b_p:
                    parts: List[torch.Tensor] = []
                    for s in range(0, b_p, chunk_b):
                        e = min(b_p, s + chunk_b)
                        x_c = x_in[s:e]
                        u_c = (
                            u_k[s:e].to(dtype=in_dtype, memory_format=torch.channels_last)
                            if is_cl
                            else u_k[s:e].to(dtype=in_dtype)
                        )
                        if use_ckpt:
                            sq_c = _grad_checkpoint(
                                _run_attn_chunk,
                                x_c,
                                u_c,
                                s,
                                e,
                                use_reentrant=False,
                                preserve_rng_state=True,
                            )
                        else:
                            sq_c = _run_attn_chunk(x_c, u_c, s, e)
                        parts.append(sq_c)
                    sq_k = torch.cat(parts, dim=0)
                else:
                    u_in = (
                        u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                        if is_cl
                        else u_k.to(dtype=in_dtype)
                    )
                    if use_ckpt:
                        sq_k = _grad_checkpoint(
                            _run_attn_chunk,
                            x_in,
                            u_in,
                            0,
                            b_p,
                            use_reentrant=False,
                            preserve_rng_state=True,
                        )
                    else:
                        sq_k = _run_attn_chunk(x_in, u_in, 0, b_p)
                sq_acc = sq_acc + sq_k
            return (float(dim) / float(k_eff)) * sq_acc

        bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
            critic_module,
            has_batchnorm=has_batchnorm,
            has_instancenorm=has_instancenorm,
            attach_bf16_dual_hook=use_bf16_dual_hook,
        )
        try:
            if can_stack_probes and not has_batchnorm and k_eff > 1 and live_rep is not None:
                tail_ones = (1,) * (x_in.ndim - 1)
                x_rep = x_in.repeat((k_eff,) + tail_ones)
                if is_cl:
                    x_rep = x_rep.contiguous(memory_format=torch.channels_last)
                    u_rep = torch.cat(
                        [u.to(dtype=in_dtype, memory_format=torch.channels_last) for u in probes], dim=0
                    ).contiguous(memory_format=torch.channels_last)
                else:
                    u_rep = torch.cat([u.to(dtype=in_dtype) for u in probes], dim=0)
                _, jvp_rep = self._run_fwad_call(
                    lambda z_d: live_rep(z_d, k_eff),
                    x_rep,
                    u_rep,
                    critic_module=critic_module,
                    use_attn_mode=False,
                )
                j2d = _format_logits_2d(jvp_rep.float(), k_eff * b_p)
                return (float(dim) / float(k_eff)) * j2d.square().mean(dim=-1).reshape(k_eff, b_p).sum(dim=0)

            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            for u_k in probes:
                u_in = (
                    u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                    if is_cl
                    else u_k.to(dtype=in_dtype)
                )
                use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
                _, jvp = self._run_fwad_call(
                    live,
                    x_in,
                    u_in,
                    critic_module=critic_module,
                    use_attn_mode=use_attn_mode,
                )
                j2d = _format_logits_2d(jvp.float(), b_p)
                sq_acc = sq_acc + j2d.square().mean(dim=-1)
            return (float(dim) / float(k_eff)) * sq_acc
        finally:
            self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)

    def _eval_secant_debiased_sq(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]],
        x_probe: torch.Tensor,
        phi: float,
        *,
        salt: int,
        dim: int,
        k_probes: int,
        exact_basis: bool,
        can_stack_probes: bool,
        batch_mult: int = 1,
        has_batchnorm: bool,
        critic_module: Optional[nn.Module],
        quantized_fprop: bool,
        can_slice_batch: bool = False,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        prefer_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """1st-order central-secant Hutchinson probes ``t_k = (D(x + h v_k) - D(x - h v_k)) / (2 h)`` (0 autograd.grad)."""
        x_det = x_probe.detach()
        b_p = int(x_det.shape[0])
        is_bf16, _ = _is_bf16_eval_context(x_det, critic_module)
        h = _secant_step_size(x_det, is_bf16=is_bf16, quantized_fprop=quantized_fprop)
        rep_fn = live_rep if live_rep is not None else (lambda z_in, _m: live(z_in))

        if exact_basis:
            eye_d = torch.eye(dim, device=x_det.device, dtype=torch.float32)
            probes = [eye_d[a].unsqueeze(0).expand(b_p, dim).reshape_as(x_det) for a in range(dim)]
            scale_mult = 1.0
        else:
            probes = _orthogonal_unit_probes(x_det, phi, salt=salt, k_probes=k_probes)
            scale_mult = float(dim) / float(len(probes))

        k_eff = len(probes)
        use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
        chunk_b = _attn_chunk_batch_size(b_p, dim) if can_slice_batch else b_p
        total_sec_elems = 2 * k_eff * b_p * dim
        large_secant = bool(
            chunk_b < b_p
            or total_sec_elems > (2 * _ATTN_FWAD_ELEM_BUDGET)
            or (prefer_checkpoint and total_sec_elems > _ATTN_FWAD_ELEM_BUDGET)
            or (use_attn_mode and (2 * k_eff * b_p > _ATTN_FWAD_MAX_CHUNK_B))
        )
        if large_secant and (k_eff > 1 or chunk_b < b_p or prefer_checkpoint):
            use_ckpt = bool(
                torch.is_grad_enabled()
                and (
                    chunk_b < b_p
                    or total_sec_elems > (2 * _ATTN_FWAD_ELEM_BUDGET)
                    or (prefer_checkpoint and total_sec_elems > _ATTN_FWAD_ELEM_BUDGET)
                )
            )
            slice_fn = live_slice if live_slice is not None else (lambda z_d, _s, _e: live(z_d))

            def _run_sec_chunk_with_y(
                x_c: torch.Tensor,
                v_c: torch.Tensor,
                start_idx: int,
                end_idx: int,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                self.record._in_penalty = True
                c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=False,
                    attach_bf16_dual_hook=False,
                )
                try:
                    fn_c = (
                        (lambda z_d: slice_fn(z_d, start_idx, end_idx))
                        if (start_idx != 0 or end_idx != b_p)
                        else live
                    )
                    n_c = end_idx - start_idx
                    xp_c = (x_c.float() + h * v_c.float()).to(dtype=x_det.dtype).detach()
                    xm_c = (x_c.float() - h * v_c.float()).to(dtype=x_det.dtype).detach()
                    yp_c = _format_logits_2d(fn_c(xp_c).float(), n_c)
                    ym_c = _format_logits_2d(fn_c(xm_c).float(), n_c)
                    step_len = _scale_safe_row_norm((xp_c.float() - xm_c.float()).flatten(1)).clamp_min(1e-30)
                    t_sq = ((yp_c - ym_c) / step_len.unsqueeze(-1)).square().mean(dim=-1)
                    y_mid = (0.5 * (yp_c + ym_c)).to(dtype=x_det.dtype)
                    return y_mid, t_sq
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            def _run_sec_chunk_sq(
                x_c: torch.Tensor,
                v_c: torch.Tensor,
                start_idx: int,
                end_idx: int,
            ) -> torch.Tensor:
                _, t_sq = _run_sec_chunk_with_y(x_c, v_c, start_idx, end_idx)
                return t_sq

            y_first_sec: Optional[torch.Tensor] = None
            sq_acc_sec = x_det.new_zeros((b_p,), dtype=torch.float32)
            for idx_k, v_k in enumerate(probes):
                if can_slice_batch and chunk_b < b_p:
                    y_parts: List[torch.Tensor] = []
                    sq_parts: List[torch.Tensor] = []
                    for s in range(0, b_p, chunk_b):
                        e = min(b_p, s + chunk_b)
                        if idx_k == 0:
                            if use_ckpt:
                                yc, sqc = _grad_checkpoint(
                                    _run_sec_chunk_with_y,
                                    x_det[s:e],
                                    v_k[s:e],
                                    s,
                                    e,
                                    use_reentrant=False,
                                    preserve_rng_state=True,
                                )
                            else:
                                yc, sqc = _run_sec_chunk_with_y(x_det[s:e], v_k[s:e], s, e)
                            y_parts.append(yc)
                            sq_parts.append(sqc)
                        else:
                            if use_ckpt:
                                sqc = _grad_checkpoint(
                                    _run_sec_chunk_sq,
                                    x_det[s:e],
                                    v_k[s:e],
                                    s,
                                    e,
                                    use_reentrant=False,
                                    preserve_rng_state=True,
                                )
                            else:
                                sqc = _run_sec_chunk_sq(x_det[s:e], v_k[s:e], s, e)
                            sq_parts.append(sqc)
                    if idx_k == 0:
                        y_first_sec = torch.cat(y_parts, dim=0)
                    sq_acc_sec = sq_acc_sec + torch.cat(sq_parts, dim=0)
                else:
                    if idx_k == 0:
                        if use_ckpt:
                            y_first_sec, sq_k = _grad_checkpoint(
                                _run_sec_chunk_with_y,
                                x_det,
                                v_k,
                                0,
                                b_p,
                                use_reentrant=False,
                                preserve_rng_state=True,
                            )
                        else:
                            y_first_sec, sq_k = _run_sec_chunk_with_y(x_det, v_k, 0, b_p)
                    else:
                        if use_ckpt:
                            sq_k = _grad_checkpoint(
                                _run_sec_chunk_sq,
                                x_det,
                                v_k,
                                0,
                                b_p,
                                use_reentrant=False,
                                preserve_rng_state=True,
                            )
                        else:
                            sq_k = _run_sec_chunk_sq(x_det, v_k, 0, b_p)
                    sq_acc_sec = sq_acc_sec + sq_k
            assert y_first_sec is not None
            return y_first_sec, scale_mult * sq_acc_sec

        bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
            critic_module,
            has_batchnorm=has_batchnorm,
            has_instancenorm=False,
            attach_bf16_dual_hook=False,
        )
        try:
            allow_stack_sec = bool(
                can_stack_probes
                and not has_batchnorm
                and k_eff > 1
                and not large_secant
            )
            if allow_stack_sec:
                tail_ones = (1,) * (x_det.ndim - 1)
                x_rep = x_det.repeat((k_eff,) + tail_ones)
                v_rep = torch.cat([u.float() for u in probes], dim=0)
                xp = (x_rep.float() + h * v_rep).to(dtype=x_det.dtype).detach()
                xm = (x_rep.float() - h * v_rep).to(dtype=x_det.dtype).detach()
                yp = _format_logits_2d(rep_fn(xp, k_eff * batch_mult).float(), k_eff * b_p)
                ym = _format_logits_2d(rep_fn(xm, k_eff * batch_mult).float(), k_eff * b_p)
                step_len = _scale_safe_row_norm((xp.float() - xm.float()).flatten(1)).clamp_min(1e-30)
                t_sq = ((yp - ym) / step_len.unsqueeze(-1)).square().mean(dim=-1).reshape(k_eff, b_p).sum(dim=0)
                y_mid = (0.5 * (yp[:b_p] + ym[:b_p])).to(dtype=x_det.dtype)
                return y_mid, scale_mult * t_sq

            y_first: Optional[torch.Tensor] = None
            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            for v_k in probes:
                xp = (x_det.float() + h * v_k.float()).to(dtype=x_det.dtype).detach()
                xm = (x_det.float() - h * v_k.float()).to(dtype=x_det.dtype).detach()
                yp = _format_logits_2d(live(xp).float(), b_p)
                ym = _format_logits_2d(live(xm).float(), b_p)
                if y_first is None:
                    y_first = (0.5 * (yp + ym)).to(dtype=x_det.dtype)
                step_len = _scale_safe_row_norm((xp.float() - xm.float()).flatten(1)).clamp_min(1e-30)
                t_k = (yp - ym) / step_len.unsqueeze(-1)
                sq_acc = sq_acc + t_k.square().mean(dim=-1)
            assert y_first is not None
            return y_first, scale_mult * sq_acc
        finally:
            self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)

    def _compute_eff_beta(self) -> float:
        eff_beta = self.ebi_beta
        if self.settle_beta > 0.0 and bool(getattr(self.record, "t1c_thermal_initialized", False)):
            if self.settle_mode == "thermal":
                s_th = float(getattr(self.record, "_thermal_scale", 1.0))
                settle_u = min(1.0, max(0.0, 1.0 - s_th))
            else:
                res = float(getattr(self.record, "ema_residual", 1.0))
                settle_u = min(1.0, max(0.0, 1.0 - res / 0.22))
            eff_beta = eff_beta + self.settle_beta * (settle_u * settle_u)
        return eff_beta

    def _device_abs_ema_margin(self, dev: torch.device) -> torch.Tensor:
        """Zero-sync read of ``|ema_margin|`` when ``margin_initialized`` is active, else ``0.0`` (FP64 scalar)."""
        rec = self.record
        init_t = getattr(rec, "_margin_init_t", None)
        if init_t is not None and init_t.device == dev:
            is_init = init_t > 0.5
        else:
            if init_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            init_flag = bool(getattr(rec, "_margin_initialized_val", getattr(rec, "margin_initialized", False)))
            is_init = torch.tensor(init_flag, device=dev, dtype=torch.bool)
        m_t = getattr(rec, "_ema_margin_t", None)
        if m_t is not None and m_t.device == dev:
            m_val = m_t.detach().double()
        else:
            if m_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            m_val = torch.tensor(
                float(getattr(rec, "_ema_margin_val", getattr(rec, "ema_margin", 0.0))),
                device=dev,
                dtype=torch.float64,
            )
        return torch.where(is_init & torch.isfinite(m_val), m_val.abs(), m_val.new_zeros(()))

    def _compute_gauge_penalty(
        self,
        d_r_2d: torch.Tensor,
        d_f_2d: torch.Tensor,
        ref_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact BCE half-curvature-thresholded logit gauge anchor (Law 2.1, 0 host syncs).

        For non-saturating BCE at separation ``Delta = E[D_r] - E[D_f]``, the intrinsic
        adversarial curvature anchoring ``mean(D) = 0`` decays as ``sech^2(Delta / 4)``.
        It drops below half its equilibrium value precisely at the analytical threshold
        ``Delta_half = 4 * arccosh(sqrt(2)) = 4 * ln(1 + sqrt(2)) ≈ 3.5255``.
        For ``|Delta| <= Delta_half``, BCE retains ``> 50%`` of its intrinsic gauge curvature,
        so the anchor stays identically ``gamma_gauge * mean_logit^2`` (preserving unsaturated
        vector, chart, and cold-wakeup trajectories bit-for-bit). Above ``Delta_half`` (deep
        sigmoid saturation), scaling ``gamma_gauge`` causally by the ``C^1``-smooth bounded
        factor ``1 + (0.25 / 0.03) * tanh^2(relu(|ema_margin| - Delta_half) / 4)`` restores
        the missing ``0.25 * tanh^2`` gauge curvature without exponential overshoot, while
        staying linear in ``gamma_gauge``, strictly scale-equivariant, clock-free, and exact
        zero-gradient at ``mean_logit == 0``.
        """
        if self.gamma_gauge <= 0.0:
            zero = ref_tensor.new_zeros((), dtype=torch.float32)
            return zero, zero
        mean_logit = 0.5 * (d_r_2d.float().mean() + d_f_2d.float().mean())
        abs_m = self._device_abs_ema_margin(mean_logit.device)
        e = (abs_m - _BCE_HALF_CURVATURE_MARGIN).clamp_min(0.0) * 0.25
        th2 = torch.tanh(e).square()
        gauge_scale = (1.0 + (0.25 / 0.03) * th2).to(dtype=torch.float32).detach()
        gauge_pen = (self.gamma_gauge * gauge_scale) * mean_logit.square()
        return mean_logit, gauge_pen

    def _compute_zero_jensen_hill_lambda(
        self,
        s_batch: torch.Tensor,
        *,
        img_floor: float,
        coord_var: Optional[torch.Tensor] = None,
        alpha_ema: float = 0.35,
        has_batchnorm: bool = False,
    ) -> torch.Tensor:
        """Strictly causal, zero-Jensen Anticipatory C^1 Hill-Cap ``lam_eff`` (0 host syncs).

        Evaluates ``lam_eff`` strictly from pre-update ``ema_grad_sq`` so it is statistically
        independent of the current stochastic probe direction ``u``:
        - Exact zero-Jensen linearity wrt current batch probe (unbiased RoR gradient, cosine -> 1.0).
        - Exact zero cap below ``0.85 * kappa`` (preserves D-09 floor & negative control cleanly).
        - Smooth ``C^1`` anticipatory Hill ramp ``e^2 / (e^2 + w^2)`` (``w = 0.30 * kappa``)
          eliminating delayed-feedback phase-lag overshoot across the Lipschitz boundary.
        - Updates ``record._ema_grad_sq_t`` AFTER computing ``lam_eff`` via symmetric unbiased EMA.
        """
        dev = s_batch.device
        s_det = s_batch.detach().double().clamp_min(0.0)
        fin_s = torch.isfinite(s_det)
        rec = self.record

        prev_t = getattr(rec, "_ema_grad_sq_t", None)
        if prev_t is not None and prev_t.device == dev:
            prev_s = prev_t
        else:
            if prev_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            prev_s = s_det.new_full((), float(getattr(rec, "_ema_grad_sq_val", getattr(rec, "ema_grad_sq", 0.0))))

        init_t = getattr(rec, "_grad_sq_init_t", None)
        if init_t is not None and init_t.device == dev:
            prev_init = init_t
        else:
            if init_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            init_flag = bool(getattr(rec, "_grad_sq_initialized_val", getattr(rec, "grad_sq_initialized", False)))
            prev_init = s_det.new_full((), 1.0 if init_flag else 0.0)

        was_init = prev_init > 0.5
        if img_floor > 0.0:
            s_ref = torch.where(was_init, prev_s.clamp_min(0.0), s_det.new_zeros(()))
        else:
            s_ref = torch.where(was_init, prev_s.clamp_min(0.0), torch.where(fin_s, s_det, s_det.new_zeros(())))

        r_bar = s_ref.clamp_min(0.0).sqrt()
        k_eff = float(self.kappa)
        onset = 0.85 * k_eff
        half_w = max(0.30 * k_eff, 1e-6)
        excess = torch.relu(r_bar - onset)
        ex2 = excess * excess
        lam_cap = ex2 / (ex2 + half_w * half_w)
        cov_floor = s_det.new_zeros(())
        spatial_cap = float(getattr(rec, "_critic_spatial_cap", 0.0))
        cov_r1_floor = float(_COV_R1_FLOOR_BN if has_batchnorm else _COV_R1_FLOOR)
        if img_floor > 0.0 and cov_r1_floor > 0.0 and spatial_cap > 0.0 and coord_var is not None:
            pr_t = getattr(rec, "_ema_push_res_t", None)
            if pr_t is not None and pr_t.device == dev:
                pr_val = pr_t
            else:
                pr_val = s_det.new_full((), float(getattr(rec, "_ema_push_res_val", getattr(rec, "ema_push_res", 1.0))))
            pm_t = getattr(rec, "_p_mem_t", None)
            if pm_t is not None and pm_t.device == dev:
                pm_val = pm_t
            else:
                pm_val = s_det.new_full((), float(getattr(rec, "_p_mem_val", getattr(rec, "p_mem", 0.0))))
            m_init_t = getattr(rec, "_margin_init_t", None)
            if m_init_t is not None and m_init_t.device == dev:
                m_init = m_init_t > 0.5
            else:
                m_init_flag = bool(getattr(rec, "_margin_initialized_val", getattr(rec, "margin_initialized", False)))
                m_init = s_det.new_full((), 1.0 if m_init_flag else 0.0) > 0.5
            m_t = getattr(rec, "_ema_margin_t", None)
            if m_t is not None and m_t.device == dev:
                m_val = m_t
            else:
                m_val = s_det.new_full((), float(getattr(rec, "_ema_margin_val", getattr(rec, "ema_margin", 0.0))))
            u_pr = ((_COV_R1_PUSH_HI - pr_val) / _COV_R1_PUSH_WIDTH).clamp(0.0, 1.0)
            g_onman = torch.where(torch.isfinite(pr_val), u_pr * u_pr * (3.0 - 2.0 * u_pr), pr_val.new_zeros(()))
            if has_batchnorm:
                cov_energy_cap = float(_COV_R1_ENERGY_CAP_BN)
                u_pm = ((pm_val - _COV_R1_PMEM_LO_BN) / _COV_R1_PMEM_WIDTH_BN).clamp(0.0, 1.0)
                g_stage2 = torch.where(torch.isfinite(pm_val), u_pm * u_pm * (3.0 - 2.0 * u_pm), pm_val.new_zeros(()))
                u_mg = ((m_val - _COV_R1_MARGIN_LO_BN) / _COV_R1_MARGIN_WIDTH_BN).clamp(0.0, 1.0)
                g_margin = torch.where(
                    m_init & torch.isfinite(m_val),
                    u_mg * u_mg * (3.0 - 2.0 * u_mg),
                    m_val.new_zeros(()),
                )
                cov_lip_lo = _COV_R1_LIP_LO_BN
                cov_lip_width = _COV_R1_LIP_WIDTH_BN
            else:
                cov_energy_cap = float(_COV_R1_ENERGY_CAP)
                u_pm = ((pm_val - _COV_R1_PMEM_LO) / _COV_R1_PMEM_WIDTH).clamp(0.0, 1.0)
                g_stage2 = torch.where(torch.isfinite(pm_val), u_pm * u_pm * (3.0 - 2.0 * u_pm), pm_val.new_zeros(()))
                u_st = ((-m_val - _COV_R1_STARVED_MARGIN_LO) / _COV_R1_STARVED_MARGIN_WIDTH).clamp(0.0, 1.0)
                g_margin = torch.where(
                    m_init & torch.isfinite(m_val),
                    1.0 - u_st * u_st * (3.0 - 2.0 * u_st),
                    m_val.new_zeros(()),
                )
                cov_lip_lo = _COV_R1_LIP_LO
                cov_lip_width = _COV_R1_LIP_WIDTH
            var_d = coord_var.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
            s_cap_ref = torch.where(was_init, s_ref, torch.where(fin_s, s_det, s_det.new_zeros(())))
            lip_coord = (s_cap_ref.clamp_min(0.0) * var_d).sqrt()
            u_lip = ((lip_coord - cov_lip_lo) / cov_lip_width).clamp(0.0, 1.0)
            g_lip = torch.where(torch.isfinite(lip_coord), u_lip * u_lip * (3.0 - 2.0 * u_lip), lip_coord.new_zeros(()))
            raw_cov = (cov_r1_floor * spatial_cap * g_onman * g_stage2 * g_margin * g_lip) * var_d
            cov_bounded = raw_cov / (1.0 + (raw_cov * s_cap_ref) * (1.0 / cov_energy_cap))
            cov_floor = torch.where(torch.isfinite(var_d) & torch.isfinite(cov_bounded), cov_bounded, cov_floor)
        lam_eff = (lam_cap + float(img_floor) + cov_floor).to(dtype=torch.float32).detach()

        updated_s = torch.where(was_init, (1.0 - alpha_ema) * prev_s + alpha_ema * s_det, s_det)
        if hasattr(rec, "_ema_grad_sq_t") and hasattr(rec, "_grad_sq_init_t"):
            rec._ema_grad_sq_t = torch.where(fin_s, updated_s, prev_s)
            rec._grad_sq_init_t = torch.where(fin_s, prev_init.new_full((), 1.0), prev_init)
        elif hasattr(rec, "ema_grad_sq") and bool(fin_s.item()):
            rec.ema_grad_sq = float(updated_s.item())
            if hasattr(rec, "grad_sq_initialized"):
                rec.grad_sq_initialized = True
        return lam_eff

    def _finish_vector_penalty(
        self,
        x_real: torch.Tensor,
        d_r_2d: torch.Tensor,
        d_f_2d: torch.Tensor,
        sq_r: torch.Tensor,
        sq_f: torch.Tensor,
        sq_c: Optional[torch.Tensor],
        *,
        coefficient: float,
        eff_beta: float,
        collect_stats: bool,
        grad_mode: str,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        norm_r = (sq_r + 1e-12).sqrt()
        norm_f = (sq_f + 1e-12).sqrt()
        cap_r = F.softplus(norm_r - self.kappa, beta=eff_beta).square().mean()
        cap_f = F.softplus(norm_f - self.kappa, beta=eff_beta).square().mean()
        if sq_c is not None:
            norm_c = (sq_c + 1e-12).sqrt()
            cap_c = F.softplus(norm_c - self.kappa, beta=eff_beta).square().mean()
            total = self.real_weight * cap_r + self.fake_weight * (
                (1.0 - self.chord_weight) * cap_f + self.chord_weight * cap_c
            )
        else:
            total = self.real_weight * cap_r + self.fake_weight * cap_f

        if self.lambda_floor > 0.0:
            total = total + self.lambda_floor * (
                self.real_weight * sq_r.mean() + self.fake_weight * sq_f.mean()
            )
        mean_logit, gauge_pen = self._compute_gauge_penalty(d_r_2d, d_f_2d, x_real)

        norm_stat = 0.5 * (norm_r.detach().mean() + norm_f.detach().mean())
        pen_lip = 0.5 * coefficient * total
        pen_gauge = 0.5 * coefficient * gauge_pen
        s_therm = float(getattr(self.record, "_thermal_scale", 1.0))
        if s_therm < 1.0:
            if pen_lip.requires_grad:
                pen_lip = pen_lip * s_therm + pen_lip.detach() * (1.0 - s_therm)
            if pen_gauge.requires_grad:
                g_u = ((mean_logit.detach().abs() - 0.5) / 1.0).clamp(0.0, 1.0)
                g_gate = g_u * g_u * (3.0 - 2.0 * g_u)
                s_gauge = s_therm + g_gate * (math.sqrt(max(0.0, s_therm)) - s_therm)
                pen_gauge = pen_gauge * s_gauge + pen_gauge.detach() * (1.0 - s_gauge)
        pen = pen_lip + pen_gauge
        self._last_image_grad_mode = grad_mode

        if not collect_stats:
            return pen, {}

        ell_t = getattr(self.record, "_t1c_ell_t", None)
        if ell_t is not None and ell_t.device == pen.device:
            pen_v, mean_norm, ell_v = torch.stack(
                (pen.detach().float(), norm_stat.float(), ell_t.detach().float())
            ).tolist()
        else:
            pen_v, mean_norm = torch.stack((pen.detach().float(), norm_stat.float())).tolist()
            ell_v = float(getattr(self.record, "t1c_ell_ema", 0.0))
        return pen, {
            "applied": True,
            "pen": float(pen_v),
            "center": self.kappa,
            "phase": self.arm,
            "mean_grad_norm": float(mean_norm),
            "t1c_ell": float(ell_v),
            "s_thermal": float(s_therm),
            "live_endpoints_reused": False,
            "grad_mode": grad_mode,
        }

    def _penalty_lowd_exact(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]],
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        step: int,
        collect_stats: bool = False,
        *,
        is_conditioned: bool = False,
        can_concat_batches: bool = False,
        quantized_fprop: bool = False,
        has_batchnorm: bool = False,
        has_instancenorm: bool = False,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Low-D (``d <= 16``) exact identity-basis ``fwad_exact`` with ``secant_debiased`` fallback."""
        if self.input_domain == "categorical" and (x_real.ndim != 2 or x_fake.ndim != 2):
            raise ValueError("categorical unified inputs require native [batch, categories] tensors")
        if (
            self.coeff == 0.0
            or (
                self.real_weight == 0.0
                and self.fake_weight == 0.0
                and self.gamma_gauge == 0.0
                and self.chord_weight == 0.0
            )
            or (self.lazy_k > 1 and step % self.lazy_k != 0)
        ):
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()
            zero = x_real.new_zeros(())
            return zero, ({"applied": False, "pen": 0.0, "center": self.kappa} if collect_stats else {})

        self.record.calls += 1
        coefficient = self.coeff * self.lazy_k if self.lazy_k > 1 else self.coeff
        b_r = int(x_real.shape[0])
        dim = max(1, int(x_real[0].numel()))
        eff_beta = self._compute_eff_beta()
        safe_concat = bool(can_concat_batches and not has_batchnorm)
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)

        try:
            use_chord = (
                self.chord_weight > 0.0
                and not is_conditioned
                and not _has_spatial_dims(x_real)
                and dim >= 2
                and x_real.shape == x_fake.shape
                and x_real.dtype == x_fake.dtype
                and b_r > 0
            )
            if use_chord:
                x_chord, phi = self._build_geodesic_chord(x_real, x_fake, is_conditioned=is_conditioned)
            else:
                x_chord = None
                phi = float(getattr(self.record, "t1c_chord_phase", 0.0))
                if hasattr(self.record, "t1c_chord_phase"):
                    self.record.t1c_chord_phase = (phi + _GOLDEN_CONJ) % 1.0

            self.record._in_penalty = True
            try:
                grad_mode = "fwad_exact"
                d_r_2d: Optional[torch.Tensor] = None
                d_f_2d: Optional[torch.Tensor] = None
                sq_r: Optional[torch.Tensor] = None
                sq_f: Optional[torch.Tensor] = None
                sq_c: Optional[torch.Tensor] = None
                if not needs_secant:
                    try:
                        if safe_concat and not is_conditioned and x_real.shape == x_fake.shape and x_real.dtype == x_fake.dtype:
                            stack_parts = [x_real, x_fake] + ([x_chord] if x_chord is not None else [])
                            x_fused = torch.cat(stack_parts, dim=0)
                            y_fused, sq_fused = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_fused,
                                can_stack_basis=True,
                                batch_mult=len(stack_parts),
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                            )
                            d_r_2d, d_f_2d = y_fused[:b_r], y_fused[b_r : 2 * b_r]
                            sq_r, sq_f = sq_fused[:b_r], sq_fused[b_r : 2 * b_r]
                            sq_c = sq_fused[2 * b_r :] if x_chord is not None else None
                        else:
                            d_r_2d, sq_r = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_real,
                                can_stack_basis=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                            )
                            d_f_2d, sq_f = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_fake,
                                can_stack_basis=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                            )
                            if x_chord is not None:
                                _, sq_c = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    x_chord,
                                    can_stack_basis=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                )
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        d_r_2d = d_f_2d = sq_r = sq_f = sq_c = None

                if needs_secant or d_r_2d is None or d_f_2d is None or sq_r is None or sq_f is None:
                    grad_mode = "secant_debiased"
                    if safe_concat and not is_conditioned and x_real.shape == x_fake.shape and x_real.dtype == x_fake.dtype:
                        stack_parts = [x_real, x_fake] + ([x_chord] if x_chord is not None else [])
                        x_fused = torch.cat(stack_parts, dim=0)
                        y_fused, sq_fused = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            x_fused,
                            phi,
                            salt=3,
                            dim=dim,
                            k_probes=dim,
                            exact_basis=True,
                            can_stack_probes=True,
                            batch_mult=len(stack_parts),
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                        )
                        d_r_2d, d_f_2d = y_fused[:b_r], y_fused[b_r : 2 * b_r]
                        sq_r, sq_f = sq_fused[:b_r], sq_fused[b_r : 2 * b_r]
                        sq_c = sq_fused[2 * b_r :] if x_chord is not None else None
                    else:
                        d_r_2d, sq_r = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            x_real,
                            phi,
                            salt=3,
                            dim=dim,
                            k_probes=dim,
                            exact_basis=True,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                        )
                        d_f_2d, sq_f = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            x_fake,
                            phi,
                            salt=11,
                            dim=dim,
                            k_probes=dim,
                            exact_basis=True,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                        )
                        sq_c = None
                        if x_chord is not None:
                            _, sq_c = self._eval_secant_debiased_sq(
                                live,
                                live_rep,
                                x_chord,
                                phi,
                                salt=19,
                                dim=dim,
                                k_probes=dim,
                                exact_basis=True,
                                can_stack_probes=safe_concat,
                                has_batchnorm=has_batchnorm,
                                critic_module=critic_module,
                                quantized_fprop=quantized_fprop,
                            )
            finally:
                self.record._in_penalty = False

            return self._finish_vector_penalty(
                x_real,
                d_r_2d,
                d_f_2d,
                sq_r,
                sq_f,
                sq_c,
                coefficient=coefficient,
                eff_beta=eff_beta,
                collect_stats=collect_stats,
                grad_mode=grad_mode,
            )
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()

    def _penalty_highd_batched(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        step: int,
        collect_stats: bool = False,
        *,
        can_concat_batches: bool = False,
        can_slice_batch: bool = False,
        quantized_fprop: bool = False,
        has_batchnorm: bool = False,
        has_instancenorm: bool = False,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Batched high-D (``dim > 16``, unconditioned 2D) penalty with BN eval safety and SDPA secant fallback."""
        if (
            self.coeff == 0.0
            or (
                self.real_weight == 0.0
                and self.fake_weight == 0.0
                and self.gamma_gauge == 0.0
                and self.chord_weight == 0.0
            )
            or (self.lazy_k > 1 and step % self.lazy_k != 0)
        ):
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()
            zero = x_real.new_zeros(())
            return zero, ({"applied": False, "pen": 0.0, "center": self.kappa} if collect_stats else {})

        self.record.calls += 1
        coefficient = self.coeff * self.lazy_k if self.lazy_k > 1 else self.coeff
        b_n = int(x_real.shape[0])
        tail_shape = tuple(x_real.shape[1:])
        dim = max(1, int(x_real[0].numel()))
        xr_2d = x_real.detach().reshape(b_n, dim)
        xf_2d = x_fake.detach().reshape(b_n, dim)
        eff_beta = self._compute_eff_beta()
        safe_concat = bool(can_concat_batches and not has_batchnorm)
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)
        is_bf16, cuda_bf16_autocast = _is_bf16_eval_context(x_real, critic_module)
        use_bf16_dual_hook = bool(
            (has_batchnorm or has_instancenorm)
            and cuda_bf16_autocast
            and isinstance(critic_module, nn.Module)
        )
        use_attn_mode = self._should_use_fwad_attn_mode(critic_module)

        try:
            use_chord = self.chord_weight > 0.0
            if use_chord:
                x_chord, phi = self._build_geodesic_chord(xr_2d, xf_2d, is_conditioned=False)
                x_stack = torch.stack((xr_2d, xf_2d, x_chord), dim=0)
                m_cnt = 3
            else:
                phi = float(getattr(self.record, "t1c_chord_phase", 0.0))
                if hasattr(self.record, "t1c_chord_phase"):
                    self.record.t1c_chord_phase = (phi + _GOLDEN_CONJ) % 1.0
                x_stack = torch.stack((xr_2d, xf_2d), dim=0)
                m_cnt = 2

            chunk_b = _attn_chunk_batch_size(b_n, dim) if can_slice_batch else b_n
            use_attn_chunked = bool(use_attn_mode and (m_cnt * b_n > chunk_b))
            use_concat_highd = bool(safe_concat and not use_attn_chunked)

            self.record._in_penalty = True
            bn_modes: List[Tuple[nn.Module, bool]] = []
            bn_hooks: List[Any] = []
            if not use_attn_chunked:
                bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
                    critic_module,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    attach_bf16_dual_hook=use_bf16_dual_hook and not needs_secant,
                )
            try:
                u_all, knn_idx, weights = _prepare_batched_highd_tangent_plans(x_stack, phi)
                grad_mode = "fwad_debiased"
                if use_concat_highd:
                    x_cat = x_stack.reshape(m_cnt * b_n, *tail_shape)
                    u_cat = u_all.reshape(m_cnt * b_n, *tail_shape)
                    y_2d: Optional[torch.Tensor] = None
                    tau_sq_cat: Optional[torch.Tensor] = None
                    if not needs_secant:
                        try:
                            in_dtype = torch.bfloat16 if use_bf16_dual_hook else x_cat.dtype
                            y_cat, jvp_cat = self._run_fwad_call(
                                live,
                                x_cat.to(dtype=in_dtype),
                                u_cat.to(dtype=in_dtype),
                                critic_module=critic_module,
                                use_attn_mode=self._should_use_fwad_attn_mode(critic_module),
                            )
                            y_2d = _format_logits_2d(y_cat, m_cnt * b_n)
                            tau_sq_cat = _format_logits_2d(jvp_cat.float(), m_cnt * b_n).square().mean(dim=-1)
                        except (RuntimeError, NotImplementedError, TypeError) as exc:
                            if _is_oom_error(exc):
                                raise
                            self._fwad_unsupported.add(cid)
                            y_2d = None
                    if y_2d is None or tau_sq_cat is None:
                        grad_mode = "secant_debiased"
                        h = _secant_step_size(x_cat, is_bf16=is_bf16, quantized_fprop=quantized_fprop)
                        xp = (x_cat.float() + h * u_cat.float()).to(dtype=x_cat.dtype).detach()
                        xm = (x_cat.float() - h * u_cat.float()).to(dtype=x_cat.dtype).detach()
                        y_p = _format_logits_2d(live(xp).float(), m_cnt * b_n)
                        y_m = _format_logits_2d(live(xm).float(), m_cnt * b_n)
                        y_2d = (0.5 * (y_p + y_m)).to(dtype=x_cat.dtype)
                        step_len = _scale_safe_row_norm((xp.float() - xm.float()).flatten(1)).clamp_min(1e-30)
                        tau_sq_cat = ((y_p - y_m) / step_len.unsqueeze(-1)).square().mean(dim=-1)
                    d_r_2d = y_2d[:b_n]
                    d_f_2d = y_2d[b_n : 2 * b_n]
                    tau_m = tau_sq_cat.view(m_cnt, b_n)
                elif use_attn_chunked:
                    use_ckpt_hd = torch.is_grad_enabled()

                    def _run_hd_fwad_chunk(x_c: torch.Tensor, u_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                        prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                        prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                        self.record._in_penalty = True
                        c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                            critic_module,
                            has_batchnorm=has_batchnorm,
                            has_instancenorm=has_instancenorm,
                            attach_bf16_dual_hook=use_bf16_dual_hook,
                        )
                        try:
                            n_c = int(x_c.shape[0])
                            in_dt = torch.bfloat16 if use_bf16_dual_hook else x_c.dtype
                            y_c, jvp_c = self._run_fwad_call(
                                live,
                                x_c.to(dtype=in_dt),
                                u_c.to(dtype=in_dt),
                                critic_module=critic_module,
                                use_attn_mode=True,
                            )
                            return _format_logits_2d(y_c, n_c), _format_logits_2d(jvp_c.float(), n_c).square().mean(dim=-1)
                        finally:
                            self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                            self.record._last_probe_actual_input = prev_last_inp
                            self.record._in_penalty = prev_in_pen

                    def _run_hd_sec_chunk(
                        x_c: torch.Tensor,
                        u_c: torch.Tensor,
                        h_val: float,
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
                        prev_in_pen = bool(getattr(self.record, "_in_penalty", False))
                        prev_last_inp = getattr(self.record, "_last_probe_actual_input", None)
                        self.record._in_penalty = True
                        c_bn_modes, c_bn_hooks = self._enter_bn_eval_and_hooks(
                            critic_module,
                            has_batchnorm=has_batchnorm,
                            has_instancenorm=False,
                            attach_bf16_dual_hook=False,
                        )
                        try:
                            n_c = int(x_c.shape[0])
                            xp_c = (x_c.float() + h_val * u_c.float()).to(dtype=x_c.dtype).detach()
                            xm_c = (x_c.float() - h_val * u_c.float()).to(dtype=x_c.dtype).detach()
                            y_p = _format_logits_2d(live(xp_c).float(), n_c)
                            y_m = _format_logits_2d(live(xm_c).float(), n_c)
                            y_mid = (0.5 * (y_p + y_m)).to(dtype=x_c.dtype)
                            step_len = _scale_safe_row_norm((xp_c.float() - xm_c.float()).flatten(1)).clamp_min(1e-30)
                            t_sq = ((y_p - y_m) / step_len.unsqueeze(-1)).square().mean(dim=-1)
                            return y_mid, t_sq
                        finally:
                            self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                            self.record._last_probe_actual_input = prev_last_inp
                            self.record._in_penalty = prev_in_pen

                    logits_parts_c: List[torch.Tensor] = []
                    tau_parts_c: List[torch.Tensor] = []
                    for i in range(m_cnt):
                        x_i = x_stack[i].reshape(b_n, *tail_shape)
                        u_i = u_all[i].reshape(b_n, *tail_shape)
                        y_i_2d_c: Optional[torch.Tensor] = None
                        t_i_sq_c: Optional[torch.Tensor] = None
                        if not needs_secant:
                            try:
                                if can_slice_batch and chunk_b < b_n:
                                    y_ch: List[torch.Tensor] = []
                                    t_ch: List[torch.Tensor] = []
                                    for s in range(0, b_n, chunk_b):
                                        e = min(b_n, s + chunk_b)
                                        if use_ckpt_hd:
                                            yc, tc = _grad_checkpoint(
                                                _run_hd_fwad_chunk,
                                                x_i[s:e],
                                                u_i[s:e],
                                                use_reentrant=False,
                                                preserve_rng_state=True,
                                            )
                                        else:
                                            yc, tc = _run_hd_fwad_chunk(x_i[s:e], u_i[s:e])
                                        y_ch.append(yc)
                                        t_ch.append(tc)
                                    y_i_2d_c = torch.cat(y_ch, dim=0)
                                    t_i_sq_c = torch.cat(t_ch, dim=0)
                                else:
                                    if use_ckpt_hd:
                                        y_i_2d_c, t_i_sq_c = _grad_checkpoint(
                                            _run_hd_fwad_chunk,
                                            x_i,
                                            u_i,
                                            use_reentrant=False,
                                            preserve_rng_state=True,
                                        )
                                    else:
                                        y_i_2d_c, t_i_sq_c = _run_hd_fwad_chunk(x_i, u_i)
                            except (RuntimeError, NotImplementedError, TypeError) as exc:
                                if _is_oom_error(exc):
                                    raise
                                self._fwad_unsupported.add(cid)
                                needs_secant = True
                                y_i_2d_c = None
                        if y_i_2d_c is None or t_i_sq_c is None:
                            grad_mode = "secant_debiased"
                            h_i = _secant_step_size(x_i, is_bf16=is_bf16, quantized_fprop=quantized_fprop)
                            if can_slice_batch and chunk_b < b_n:
                                y_ch = []
                                t_ch = []
                                for s in range(0, b_n, chunk_b):
                                    e = min(b_n, s + chunk_b)
                                    if use_ckpt_hd:
                                        yc, tc = _grad_checkpoint(
                                            _run_hd_sec_chunk,
                                            x_i[s:e],
                                            u_i[s:e],
                                            h_i,
                                            use_reentrant=False,
                                            preserve_rng_state=True,
                                        )
                                    else:
                                        yc, tc = _run_hd_sec_chunk(x_i[s:e], u_i[s:e], h_i)
                                    y_ch.append(yc)
                                    t_ch.append(tc)
                                y_i_2d_c = torch.cat(y_ch, dim=0)
                                t_i_sq_c = torch.cat(t_ch, dim=0)
                            else:
                                if use_ckpt_hd:
                                    y_i_2d_c, t_i_sq_c = _grad_checkpoint(
                                        _run_hd_sec_chunk,
                                        x_i,
                                        u_i,
                                        h_i,
                                        use_reentrant=False,
                                        preserve_rng_state=True,
                                    )
                                else:
                                    y_i_2d_c, t_i_sq_c = _run_hd_sec_chunk(x_i, u_i, h_i)
                        logits_parts_c.append(y_i_2d_c)
                        tau_parts_c.append(t_i_sq_c)
                    d_r_2d, d_f_2d = logits_parts_c[0], logits_parts_c[1]
                    tau_m = torch.stack(tau_parts_c, dim=0)
                else:
                    logits_parts: List[torch.Tensor] = []
                    tau_parts: List[torch.Tensor] = []
                    for i in range(m_cnt):
                        x_i = x_stack[i].reshape(b_n, *tail_shape)
                        u_i = u_all[i].reshape(b_n, *tail_shape)
                        y_i_2d: Optional[torch.Tensor] = None
                        t_i_sq: Optional[torch.Tensor] = None
                        if not needs_secant:
                            try:
                                in_dtype = torch.bfloat16 if use_bf16_dual_hook else x_i.dtype
                                y_i, jvp_i = self._run_fwad_call(
                                    live,
                                    x_i.to(dtype=in_dtype),
                                    u_i.to(dtype=in_dtype),
                                    critic_module=critic_module,
                                    use_attn_mode=self._should_use_fwad_attn_mode(critic_module),
                                )
                                y_i_2d = _format_logits_2d(y_i, b_n)
                                t_i_sq = _format_logits_2d(jvp_i.float(), b_n).square().mean(dim=-1)
                            except (RuntimeError, NotImplementedError, TypeError) as exc:
                                if _is_oom_error(exc):
                                    raise
                                self._fwad_unsupported.add(cid)
                                needs_secant = True
                                y_i_2d = None
                        if y_i_2d is None or t_i_sq is None:
                            grad_mode = "secant_debiased"
                            h = _secant_step_size(x_i, is_bf16=is_bf16, quantized_fprop=quantized_fprop)
                            xp = (x_i.float() + h * u_i.float()).to(dtype=x_i.dtype).detach()
                            xm = (x_i.float() - h * u_i.float()).to(dtype=x_i.dtype).detach()
                            y_p = _format_logits_2d(live(xp).float(), b_n)
                            y_m = _format_logits_2d(live(xm).float(), b_n)
                            y_i_2d = (0.5 * (y_p + y_m)).to(dtype=x_i.dtype)
                            step_len = _scale_safe_row_norm((xp.float() - xm.float()).flatten(1)).clamp_min(1e-30)
                            t_i_sq = ((y_p - y_m) / step_len.unsqueeze(-1)).square().mean(dim=-1)
                        logits_parts.append(y_i_2d)
                        tau_parts.append(t_i_sq)
                    d_r_2d, d_f_2d = logits_parts[0], logits_parts[1]
                    tau_m = torch.stack(tau_parts, dim=0)

                k_eff = int(knn_idx.shape[2])
                gathered = torch.gather(tau_m, 1, knn_idx.reshape(m_cnt, b_n * k_eff)).view(m_cnt, b_n, k_eff)
                sq_all = float(dim) * (weights.to(dtype=tau_m.dtype) * gathered).sum(dim=2)
                sq_r, sq_f = sq_all[0], sq_all[1]
                sq_c = sq_all[2] if m_cnt == 3 else None
            finally:
                self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)
                self.record._in_penalty = False

            return self._finish_vector_penalty(
                x_real,
                d_r_2d,
                d_f_2d,
                sq_r,
                sq_f,
                sq_c,
                coefficient=coefficient,
                eff_beta=eff_beta,
                collect_stats=collect_stats,
                grad_mode=grad_mode,
            )
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()

    def _penalty_highd_general(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]],
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        step: int,
        collect_stats: bool = False,
        *,
        is_conditioned: bool = False,
        can_concat_batches: bool = False,
        can_slice_batch: bool = False,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        quantized_fprop: bool = False,
        has_batchnorm: bool = False,
        has_instancenorm: bool = False,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """General high-D (``dim > 16``, conditioned or uneven batch) non-image penalty (0 ``autograd.grad``)."""
        if (
            self.coeff == 0.0
            or (
                self.real_weight == 0.0
                and self.fake_weight == 0.0
                and self.gamma_gauge == 0.0
                and self.chord_weight == 0.0
            )
            or (self.lazy_k > 1 and step % self.lazy_k != 0)
        ):
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()
            zero = x_real.new_zeros(())
            return zero, ({"applied": False, "pen": 0.0, "center": self.kappa} if collect_stats else {})

        self.record.calls += 1
        coefficient = self.coeff * self.lazy_k if self.lazy_k > 1 else self.coeff
        b_r, b_f = int(x_real.shape[0]), int(x_fake.shape[0])
        dim = max(1, int(x_real[0].numel()))
        eff_beta = self._compute_eff_beta()
        safe_concat = bool(can_concat_batches and not has_batchnorm)
        can_slice_r = bool(can_slice_batch)
        can_slice_f = bool(can_slice_batch and (not is_conditioned or b_f == b_r))
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)
        k_probes = 4 if dim <= 1024 else 2

        try:
            phi = float(getattr(self.record, "t1c_chord_phase", 0.0))
            if hasattr(self.record, "t1c_chord_phase"):
                self.record.t1c_chord_phase = (phi + _GOLDEN_CONJ) % 1.0

            self.record._in_penalty = True
            try:
                grad_mode = "fwad_debiased"
                sq_r_raw: Optional[torch.Tensor] = None
                sq_f_raw: Optional[torch.Tensor] = None
                d_r_2d: Optional[torch.Tensor] = None
                d_f_2d: Optional[torch.Tensor] = None
                if not needs_secant:
                    try:
                        bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
                            critic_module,
                            has_batchnorm=has_batchnorm,
                            has_instancenorm=False,
                            attach_bf16_dual_hook=False,
                        )
                        try:
                            d_r_2d = _format_logits_2d(live(x_real.detach()), b_r)
                            d_f_2d = _format_logits_2d(live(x_fake.detach()), b_f)
                        finally:
                            self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)
                        sq_r_raw = self._eval_fwad_debiased_sq(
                            live,
                            live_rep,
                            x_real,
                            phi,
                            salt=3,
                            dim=dim,
                            k_probes=k_probes,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            has_instancenorm=has_instancenorm,
                            critic_module=critic_module,
                            can_slice_batch=can_slice_r,
                            live_slice=live_slice,
                            prefer_checkpoint=True,
                        )
                        sq_f_raw = self._eval_fwad_debiased_sq(
                            live,
                            live_rep,
                            x_fake,
                            phi,
                            salt=11,
                            dim=dim,
                            k_probes=k_probes,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            has_instancenorm=has_instancenorm,
                            critic_module=critic_module,
                            can_slice_batch=can_slice_f,
                            live_slice=live_slice,
                            prefer_checkpoint=True,
                        )
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        sq_r_raw = sq_f_raw = None

                if needs_secant or sq_r_raw is None or sq_f_raw is None or d_r_2d is None or d_f_2d is None:
                    grad_mode = "secant_debiased"
                    d_r_2d, sq_r_raw = self._eval_secant_debiased_sq(
                        live,
                        live_rep,
                        x_real,
                        phi,
                        salt=3,
                        dim=dim,
                        k_probes=k_probes,
                        exact_basis=False,
                        can_stack_probes=safe_concat,
                        has_batchnorm=has_batchnorm,
                        critic_module=critic_module,
                        quantized_fprop=quantized_fprop,
                        can_slice_batch=can_slice_r,
                        live_slice=live_slice,
                        prefer_checkpoint=True,
                    )
                    d_f_2d, sq_f_raw = self._eval_secant_debiased_sq(
                        live,
                        live_rep,
                        x_fake,
                        phi,
                        salt=11,
                        dim=dim,
                        k_probes=k_probes,
                        exact_basis=False,
                        can_stack_probes=safe_concat,
                        has_batchnorm=has_batchnorm,
                        critic_module=critic_module,
                        quantized_fprop=quantized_fprop,
                        can_slice_batch=can_slice_f,
                        live_slice=live_slice,
                        prefer_checkpoint=True,
                    )
                sq_r_cap = _debiased_fwad_sq(sq_r_raw)
                sq_f_cap = _debiased_fwad_sq(sq_f_raw)
            finally:
                self.record._in_penalty = False

            return self._finish_vector_penalty(
                x_real,
                d_r_2d,
                d_f_2d,
                sq_r_cap,
                sq_f_cap,
                None,
                coefficient=coefficient,
                eff_beta=eff_beta,
                collect_stats=collect_stats,
                grad_mode=grad_mode,
            )
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()

    def penalty(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        step: int,
        collect_stats: bool = False,
        *,
        is_conditioned: bool = False,
        cond_tensors: Sequence[torch.Tensor] = (),
        cond_sig: Tuple[Any, ...] = (),
        allow_live_reuse: bool = True,
        can_concat_batches: bool = False,
        can_interleave_eval: bool = False,
        can_slice_batch: Optional[bool] = None,
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        quantized_fprop: bool = False,
        has_batchnorm: bool = False,
        has_instancenorm: bool = False,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        del cond_tensors
        safe_concat = bool(can_concat_batches and not has_batchnorm)
        resolved_can_slice = (
            bool(can_slice_batch)
            if can_slice_batch is not None
            else bool(can_interleave_eval or (not is_conditioned and can_concat_batches))
        )
        has_spatial = _has_spatial_dims(x_real)
        is_image_tensor = has_spatial and self.input_domain != "continuous"
        if not is_image_tensor:
            b_r_ni = int(x_real.shape[0])
            dim_ni = max(1, int(x_real[0].numel())) if b_r_ni > 0 else 0
            if dim_ni <= 16:
                res = self._penalty_lowd_exact(
                    live,
                    live_rep,
                    x_real,
                    x_fake,
                    step,
                    collect_stats,
                    is_conditioned=is_conditioned,
                    can_concat_batches=safe_concat,
                    quantized_fprop=quantized_fprop,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    critic_module=critic_module,
                )
            elif (
                not is_conditioned
                and not has_spatial
                and not _has_spatial_dims(x_fake)
                and x_real.ndim >= 2
                and x_fake.ndim >= 2
                and b_r_ni >= 2
                and int(x_fake.shape[0]) == b_r_ni
                and int(x_fake[0].numel()) == dim_ni
                and x_real.dtype == x_fake.dtype
            ):
                res = self._penalty_highd_batched(
                    live,
                    x_real,
                    x_fake,
                    step,
                    collect_stats,
                    can_concat_batches=safe_concat,
                    can_slice_batch=resolved_can_slice,
                    quantized_fprop=quantized_fprop,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    critic_module=critic_module,
                )
            else:
                res = self._penalty_highd_general(
                    live,
                    live_rep,
                    x_real,
                    x_fake,
                    step,
                    collect_stats,
                    is_conditioned=is_conditioned,
                    can_concat_batches=safe_concat,
                    can_slice_batch=resolved_can_slice,
                    live_slice=live_slice,
                    quantized_fprop=quantized_fprop,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    critic_module=critic_module,
                )
            if hasattr(self.record, "observe_scale") and not getattr(self.record, "_capture_ring", None):
                self.record.observe_scale(x_real, x_fake)
            return res

        if (
            self.coeff == 0.0
            or (
                self.real_weight == 0.0
                and self.fake_weight == 0.0
                and self.gamma_gauge == 0.0
                and self.chord_weight == 0.0
            )
            or (self.lazy_k > 1 and step % self.lazy_k != 0)
        ):
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()
            zero = x_real.new_zeros(())
            return zero, ({"applied": False, "pen": 0.0, "center": self.kappa} if collect_stats else {})

        self.record.calls += 1
        coefficient = self.coeff * self.lazy_k if self.lazy_k > 1 else self.coeff
        b_r, b_f = int(x_real.shape[0]), int(x_fake.shape[0])
        dim = max(1, int(x_real[0].numel()))
        eff_beta = self._compute_eff_beta()
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)
        if dim <= 1024:
            k_probes = 8
        elif dim <= 8192:
            # Law 5 constant-element-budget schedule (393_216 = 128 * 3072) for Zero-Jensen Linear EBI:
            # keeps k=8 at b_r+b_f=8 (smooth_vit eval exact parity), k=2 at b_r+b_f=64 (128 probes),
            # and k=1 full-batch at b_r+b_f>=128 (128..512 independent probes/step, 2x faster on 32x32 RGB).
            k_probes = max(1, min(8, _ATTN_FWAD_ELEM_BUDGET // max(1, (b_r + b_f) * dim)))
        else:
            k_probes = 1

        reused_endpoints = False
        try:
            phi = float(getattr(self.record, "t1c_chord_phase", 0.0))
            if hasattr(self.record, "t1c_chord_phase"):
                self.record.t1c_chord_phase = (phi + _GOLDEN_CONJ) % 1.0

            hit_r = self._lookup_live_endpoint(x_real, cond_sig) if allow_live_reuse else None
            hit_f = (
                self._lookup_live_endpoint(
                    x_fake,
                    cond_sig,
                    exclude_out=hit_r[1] if hit_r is not None else None,
                )
                if allow_live_reuse
                else None
            )
            reused_endpoints = bool(hit_r is not None and hit_f is not None)

            self.record._in_penalty = True
            try:
                bn_ep_modes: List[Tuple[nn.Module, bool]] = []
                if has_batchnorm and (hit_r is None or hit_f is None) and isinstance(critic_module, nn.Module):
                    for mod in critic_module.modules():
                        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                            bn_ep_modes.append((mod, mod.training))
                            mod.eval()
                try:
                    if hit_r is not None:
                        z_r, d_r_raw = hit_r
                        z_r = z_r.detach().to(dtype=x_real.dtype)
                    else:
                        self.record._last_probe_actual_input = None
                        x_r_det = x_real.detach()
                        d_r_raw = live(x_r_det)
                        act_r = getattr(self.record, "_last_probe_actual_input", None)
                        z_r = (
                            act_r.detach().to(dtype=x_real.dtype)
                            if isinstance(act_r, torch.Tensor) and act_r.shape == x_r_det.shape
                            else x_r_det
                        )

                    if hit_f is not None:
                        z_f, d_f_raw = hit_f
                        z_f = z_f.detach().to(dtype=x_fake.dtype)
                    else:
                        self.record._last_probe_actual_input = None
                        x_f_det = x_fake.detach()
                        d_f_raw = live(x_f_det)
                        act_f = getattr(self.record, "_last_probe_actual_input", None)
                        z_f = (
                            act_f.detach().to(dtype=x_fake.dtype)
                            if isinstance(act_f, torch.Tensor) and act_f.shape == x_f_det.shape
                            else x_f_det
                        )
                finally:
                    for mod, flag in bn_ep_modes:
                        mod.training = flag

                d_r_2d = _format_logits_2d(d_r_raw, b_r)
                d_f_2d = _format_logits_2d(d_f_raw, b_f)

                # Three strictly zero-autograd.grad regimes:
                # 1) fwad_exact: batched identity-basis fwAD for low-D spatial tensors (d <= 16).
                # 2) fwad_debiased: native multi-probe fwAD for Conv2d / BN / GN / LN / EmulatedLinear critics
                #    (1-pass interleaved half-real/half-fake under BN.eval() for high-res d > 8192, k=1).
                # 3) secant_debiased: 1st-order central-secant Hutchinson probes for Attention/SDPA/Softmax
                #    or any op raising NotImplementedError/RuntimeError under fwAD.
                can_cat_rf = bool(
                    safe_concat
                    and not is_conditioned
                    and b_r == b_f
                    and z_r.shape == z_f.shape
                    and z_r.dtype == z_f.dtype
                )
                can_interleave_rf = bool(
                    can_interleave_eval
                    and dim > 8192
                    and k_probes == 1
                    and not is_conditioned
                    and b_r == b_f
                    and b_r >= 2
                    and z_r.shape == z_f.shape
                    and z_r.dtype == z_f.dtype
                )
                sq_r_raw: Optional[torch.Tensor] = None
                sq_f_raw: Optional[torch.Tensor] = None
                grad_mode = "fwad_exact" if dim <= 16 else "fwad_debiased"

                if not needs_secant:
                    try:
                        if dim <= 16:
                            grad_mode = "fwad_exact"
                            if can_cat_rf:
                                x_cat = torch.cat((z_r, z_f), dim=0)
                                _, sq_cat = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    x_cat,
                                    can_stack_basis=True,
                                    batch_mult=2,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                )
                                sq_r_raw, sq_f_raw = sq_cat[:b_r], sq_cat[b_r:]
                            else:
                                _, sq_r_raw = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    z_r,
                                    can_stack_basis=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                )
                                _, sq_f_raw = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    z_f,
                                    can_stack_basis=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                )
                        else:
                            grad_mode = "fwad_debiased"
                            if can_interleave_rf:
                                # Element-budgeted cyclic real/fake half-split under BN.eval():
                                # Linear Zero-Jensen penalty stays unbiased while bounding high-res fwAD latency/VRAM.
                                b_reg = min(b_r, max(4, max(b_r // 4, 131072 // dim)))
                                half = max(1, b_reg // 2)
                                sr = int(phi * float(b_r)) % b_r
                                sf = int(((phi + 0.5) % 1.0) * float(b_f)) % b_f
                                zr_s = (
                                    z_r[sr : sr + half]
                                    if sr + half <= b_r
                                    else torch.cat((z_r[sr:], z_r[: sr + half - b_r]), dim=0)
                                )
                                zf_s = (
                                    z_f[sf : sf + half]
                                    if sf + half <= b_f
                                    else torch.cat((z_f[sf:], z_f[: sf + half - b_f]), dim=0)
                                )
                                x_probe = torch.cat((zr_s, zf_s), dim=0)
                                sq_mix = self._eval_fwad_debiased_sq(
                                    live,
                                    live_rep,
                                    x_probe,
                                    phi,
                                    salt=3,
                                    dim=dim,
                                    k_probes=1,
                                    can_stack_probes=False,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    can_slice_batch=resolved_can_slice,
                                    live_slice=live_slice,
                                )
                                sq_r_raw, sq_f_raw = sq_mix[:half], sq_mix[half:]
                            elif can_cat_rf:
                                x_cat = torch.cat((z_r, z_f), dim=0)
                                sq_cat = self._eval_fwad_debiased_sq(
                                    live,
                                    live_rep,
                                    x_cat,
                                    phi,
                                    salt=3,
                                    dim=dim,
                                    k_probes=k_probes,
                                    can_stack_probes=True,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    can_slice_batch=resolved_can_slice,
                                    live_slice=live_slice,
                                )
                                sq_r_raw, sq_f_raw = sq_cat[:b_r], sq_cat[b_r:]
                            else:
                                can_slice_r = resolved_can_slice
                                can_slice_f = bool(resolved_can_slice and (not is_conditioned or b_f == b_r))
                                sq_r_raw = self._eval_fwad_debiased_sq(
                                    live,
                                    live_rep,
                                    z_r,
                                    phi,
                                    salt=3,
                                    dim=dim,
                                    k_probes=k_probes,
                                    can_stack_probes=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    can_slice_batch=can_slice_r,
                                    live_slice=live_slice,
                                    prefer_checkpoint=True,
                                )
                                sq_f_raw = self._eval_fwad_debiased_sq(
                                    live,
                                    live_rep,
                                    z_f,
                                    phi,
                                    salt=11,
                                    dim=dim,
                                    k_probes=k_probes,
                                    can_stack_probes=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    can_slice_batch=can_slice_f,
                                    live_slice=live_slice,
                                    prefer_checkpoint=True,
                                )
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        sq_r_raw = sq_f_raw = None

                if needs_secant or sq_r_raw is None or sq_f_raw is None:
                    grad_mode = "secant_debiased"
                    exact_b = dim <= 16
                    if can_cat_rf:
                        x_cat = torch.cat((z_r, z_f), dim=0)
                        _, sq_cat = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            x_cat,
                            phi,
                            salt=3,
                            dim=dim,
                            k_probes=dim if exact_b else k_probes,
                            exact_basis=exact_b,
                            can_stack_probes=True,
                            batch_mult=2,
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                            can_slice_batch=resolved_can_slice,
                            live_slice=live_slice,
                        )
                        sq_r_raw, sq_f_raw = sq_cat[:b_r], sq_cat[b_r:]
                    else:
                        can_slice_r = resolved_can_slice
                        can_slice_f = bool(resolved_can_slice and (not is_conditioned or b_f == b_r))
                        _, sq_r_raw = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            z_r,
                            phi,
                            salt=3,
                            dim=dim,
                            k_probes=dim if exact_b else k_probes,
                            exact_basis=exact_b,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                            can_slice_batch=can_slice_r,
                            live_slice=live_slice,
                            prefer_checkpoint=True,
                        )
                        _, sq_f_raw = self._eval_secant_debiased_sq(
                            live,
                            live_rep,
                            z_f,
                            phi,
                            salt=11,
                            dim=dim,
                            k_probes=dim if exact_b else k_probes,
                            exact_basis=exact_b,
                            can_stack_probes=safe_concat,
                            has_batchnorm=has_batchnorm,
                            critic_module=critic_module,
                            quantized_fprop=quantized_fprop,
                            can_slice_batch=can_slice_f,
                            live_slice=live_slice,
                            prefer_checkpoint=True,
                        )

                self._last_image_grad_mode = grad_mode
                img_floor = float(self.lambda_floor) if self.lambda_floor > 0.0 else 0.0
                total = x_real.new_zeros((), dtype=torch.float32)
                if dim <= 16:
                    norm_r = (sq_r_raw + 1e-12).sqrt()
                    norm_f = (sq_f_raw + 1e-12).sqrt()
                    if self.real_weight > 0.0:
                        total = total + self.real_weight * F.softplus(norm_r - self.kappa, beta=eff_beta).square().mean()
                        if img_floor > 0.0:
                            total = total + self.real_weight * img_floor * sq_r_raw.mean()
                    if self.fake_weight > 0.0:
                        total = total + self.fake_weight * F.softplus(norm_f - self.kappa, beta=eff_beta).square().mean()
                        if img_floor > 0.0:
                            total = total + self.fake_weight * img_floor * sq_f_raw.mean()
                    norm_stat = 0.5 * (norm_r.detach().mean() + norm_f.detach().mean())
                else:
                    # Zero-Jensen Linear EBI with strictly causal Anticipatory C^1 Hill-Cap (Law 2.3):
                    # Linear in directional slope squared -> exact RoR direction in expectation,
                    # zero Jensen bias below kappa, uniform recipe floor/gauge across all critic architectures.
                    w_sum = float(self.real_weight + self.fake_weight)
                    if w_sum > 0.0:
                        sq_weighted = x_real.new_zeros((), dtype=torch.float32)
                        if self.real_weight > 0.0:
                            sq_weighted = sq_weighted + self.real_weight * sq_r_raw.mean()
                        if self.fake_weight > 0.0:
                            sq_weighted = sq_weighted + self.fake_weight * sq_f_raw.mean()
                        s_batch = sq_weighted / w_sum
                        coord_var: Optional[torch.Tensor] = None
                        cov_r1_floor_chk = _COV_R1_FLOOR_BN if has_batchnorm else _COV_R1_FLOOR
                        if img_floor > 0.0 and cov_r1_floor_chk > 0.0:
                            if b_r >= 2:
                                xr_flat = x_real.detach().float().reshape(b_r, -1)
                                coord_var = xr_flat.var(dim=0, unbiased=False).mean().double().clamp_min(0.0)
                            else:
                                inv_dim = 1.0 / float(max(1, dim))
                                ds_t = getattr(self.record, "_ema_data_scale_t", None)
                                if ds_t is not None and ds_t.device == x_real.device:
                                    coord_var = ds_t.detach().double().square() * inv_dim
                                else:
                                    ds_v = float(getattr(self.record, "_ema_data_scale_val", 0.0))
                                    coord_var = x_real.new_full((), (ds_v * ds_v) * inv_dim, dtype=torch.float64)
                        lam_eff = self._compute_zero_jensen_hill_lambda(
                            s_batch, img_floor=img_floor, coord_var=coord_var, has_batchnorm=has_batchnorm
                        )
                        total = lam_eff * sq_weighted
                        norm_stat = (s_batch.detach().clamp_min(0.0) + 1e-12).sqrt()
                    else:
                        norm_stat = x_real.new_zeros((), dtype=torch.float32)

                _, gauge_pen = self._compute_gauge_penalty(d_r_2d, d_f_2d, x_real)
            finally:
                self.record._in_penalty = False

            if hasattr(self.record, "observe_scale") and not getattr(self.record, "_capture_ring", None):
                self.record.observe_scale(z_r, z_f)

            pen_lip = 0.5 * coefficient * total
            pen_gauge = 0.5 * coefficient * gauge_pen
            s_therm = float(getattr(self.record, "_thermal_scale", 1.0))
            if s_therm < 1.0 and pen_lip.requires_grad:
                pen_lip = pen_lip * s_therm + pen_lip.detach() * (1.0 - s_therm)
            pen = pen_lip + pen_gauge

            if not collect_stats:
                return pen, {}

            pen_v, mean_norm = torch.stack((pen.detach().float(), norm_stat.float())).tolist()
            ell_v = float(getattr(self.record, "t1c_ell_ema", 0.0))
            return pen, {
                "applied": True,
                "pen": float(pen_v),
                "center": self.kappa,
                "phase": self.arm,
                "mean_grad_norm": float(mean_norm),
                "t1c_ell": float(ell_v),
                "s_thermal": float(s_therm),
                "live_endpoints_reused": bool(reused_endpoints),
                "grad_mode": self._last_image_grad_mode,
            }
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()


class UnifiedV19CriticPenalty(_K3PCriticPenalty):
    """Recipe-facing Unified-v19 1st-order Forward-Mode AD & Central-Secant critic penalty (0 autograd.grad)."""

    def __init__(
        self,
        recipe: Any,
        optimizer: Any,
        *,
        output: Any = None,
        collect_stats: bool = False,
        **penalty_overrides: Any,
    ) -> None:
        from ..discriminators import BatchDistanceDiscriminator
        from ..optim.dualnorm import NormalizedOptimizer
        from ..tensorflow_adam import TensorFlowV1Adam

        if not (
            isinstance(optimizer, (UnifiedV19CriticAdam, K3PCriticAdam))
            or (
                type(optimizer) in (torch.optim.Adam, TensorFlowV1Adam)
                and getattr(optimizer, "recipe_optimizer_family", None) == "adam"
            )
            or (
                isinstance(optimizer, (NormalizedOptimizer, UnifiedV11EquilibratedOptimizer, UnifiedV19Optimizer))
                and hasattr(optimizer, "record")
            )
        ):
            raise TypeError("optimizer must come from recipe.make_critic_optimizer or recipe.make_optimizers")

        self.recipe, self.optimizer, self.critic = recipe, optimizer, optimizer.critic
        _attach_unified_v19_critic_hook(self.critic, optimizer.record)
        options = recipe._penalty_options(**penalty_overrides)
        self.regularizer = _UnifiedV19PenaltyKernel(record=optimizer.record, **options)
        self.initial_coeff = self.regularizer.coeff
        self.output = _first_output if output is None else output
        self.collect_stats = bool(collect_stats)
        self.last_stats: Dict[str, Any] = {}
        self._names = {id(module): name for name, module in self.critic.named_modules()}
        self._verified_critics: set[int] = set()
        self._has_batchnorm = isinstance(self.critic, nn.Module) and any(
            isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in self.critic.modules()
        )
        self._has_instancenorm = isinstance(self.critic, nn.Module) and any(
            isinstance(m, torch.nn.modules.instancenorm._InstanceNorm) for m in self.critic.modules()
        )
        self._has_batch_distance = isinstance(self.critic, nn.Module) and any(
            isinstance(m, BatchDistanceDiscriminator) for m in self.critic.modules()
        )
        self._has_quantized_fprop = isinstance(self.critic, nn.Module) and any(
            getattr(m, "format", None) in ("nvfp4", "mxfp8")
            or "Emulated" in type(m).__name__
            or "Quantized" in type(m).__name__
            for m in self.critic.modules()
        )

    @property
    def coefficient(self) -> float:
        return float(self.regularizer.coeff)

    def __call__(
        self,
        critic: nn.Module,
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        *condition: Any,
        **condition_kwargs: Any,
    ) -> torch.Tensor:
        from ..discriminators import BatchDistanceDiscriminator
        from ..recipe_schedules import apply_penalty_schedule

        cid = id(critic)
        if cid not in self._verified_critics:
            self._ema_view(critic)
            self._verified_critics.add(cid)
        if getattr(self, "recipe", None) is not None:
            apply_penalty_schedule(self.optimizer.record.observed_steps, self.recipe, self)
        output = self.output

        def live(x: torch.Tensor) -> torch.Tensor:
            return output(critic(x, *condition, **condition_kwargs))

        base_b = int(x_real.shape[0])

        def live_rep(x: torch.Tensor, m: int) -> torch.Tensor:
            if m <= 1 or (not condition and not condition_kwargs) or x.shape[0] != m * base_b:
                return output(critic(x, *condition, **condition_kwargs))
            rep_args = tuple(
                t.repeat((m,) + (1,) * (t.ndim - 1))
                if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == base_b
                else t
                for t in condition
            )
            rep_kwargs = {
                k: (
                    v.repeat((m,) + (1,) * (v.ndim - 1))
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == base_b
                    else v
                )
                for k, v in condition_kwargs.items()
            }
            return output(critic(x, *rep_args, **rep_kwargs))

        def live_slice(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
            if (not condition and not condition_kwargs) or (start == 0 and end == base_b):
                return output(critic(x, *condition, **condition_kwargs))
            sl_args = tuple(
                t[start:end]
                if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == base_b
                else t
                for t in condition
            )
            sl_kwargs = {
                k: (
                    v[start:end]
                    if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == base_b
                    else v
                )
                for k, v in condition_kwargs.items()
            }
            return output(critic(x, *sl_args, **sl_kwargs))

        has_batch_state = isinstance(critic, torch.nn.Module) and any(
            isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == base_b
            for v in vars(critic).values()
        )
        uses_input_noise = float(getattr(critic, "std", 0.0)) > 0.0
        is_conditioned = bool(has_batch_state or condition or condition_kwargs)
        cond_tensors = [
            t.detach()
            for t in (*condition, *(condition_kwargs[k] for k in sorted(condition_kwargs)))
            if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == base_b
        ]
        cond_sig = _cond_signature((x_real, *condition), condition_kwargs)
        if critic is self.critic:
            has_batchnorm = self._has_batchnorm
            has_instancenorm = self._has_instancenorm
            has_batch_distance = self._has_batch_distance
            quantized_fprop = self._has_quantized_fprop
        else:
            has_batchnorm = isinstance(critic, nn.Module) and any(
                isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in critic.modules()
            )
            has_instancenorm = isinstance(critic, nn.Module) and any(
                isinstance(m, torch.nn.modules.instancenorm._InstanceNorm) for m in critic.modules()
            )
            has_batch_distance = isinstance(critic, nn.Module) and any(
                isinstance(m, BatchDistanceDiscriminator) for m in critic.modules()
            )
            quantized_fprop = bool(
                self._has_quantized_fprop
                or (
                    isinstance(critic, nn.Module)
                    and any(
                        getattr(m, "format", None) in ("nvfp4", "mxfp8")
                        or "Emulated" in type(m).__name__
                        or "Quantized" in type(m).__name__
                        for m in critic.modules()
                    )
                )
            )
        allow_live_reuse = (output is _first_output) and not has_batch_state
        can_interleave_eval = (
            not is_conditioned
            and not has_batch_distance
            and not has_batch_state
            and not uses_input_noise
            and (output is _first_output)
        )
        can_slice_cond = all(
            isinstance(t, torch.Tensor) or not isinstance(t, (list, tuple, dict))
            for t in condition
        ) and all(
            isinstance(v, torch.Tensor) or not isinstance(v, (list, tuple, dict))
            for v in condition_kwargs.values()
        )
        can_slice_batch = bool(
            not has_batch_distance
            and not has_batch_state
            and not uses_input_noise
            and (output is _first_output)
            and can_slice_cond
        )
        can_concat_batches = (
            not has_batchnorm
            and not has_batch_distance
            and not has_batch_state
            and not uses_input_noise
            and (output is _first_output)
        )

        step = self.optimizer.record.observed_steps + 1
        penalty, stats = self.regularizer.penalty(
            live,
            x_real,
            x_fake,
            step,
            self.collect_stats,
            is_conditioned=is_conditioned,
            cond_tensors=cond_tensors,
            cond_sig=cond_sig,
            allow_live_reuse=allow_live_reuse,
            can_concat_batches=can_concat_batches,
            can_interleave_eval=can_interleave_eval,
            can_slice_batch=can_slice_batch,
            live_rep=live_rep,
            live_slice=live_slice,
            quantized_fprop=quantized_fprop,
            has_batchnorm=has_batchnorm,
            has_instancenorm=has_instancenorm,
            critic_module=critic,
        )
        self.last_stats = stats
        if getattr(getattr(self, "recipe", None), "critic_step_mode", "none") == "finite_cap":
            real_c, fake_c = x_real.detach().clone(), x_fake.detach().clone()

            def finite_cap() -> torch.Tensor:
                _, sq_rc = _eval_lowd_forward_grad_sq(
                    live_rep, real_c, can_stack_basis=can_concat_batches, quantized_fprop=quantized_fprop
                )
                _, sq_fc = _eval_lowd_forward_grad_sq(
                    live_rep, fake_c, can_stack_basis=can_concat_batches, quantized_fprop=quantized_fprop
                )
                return torch.maximum((sq_rc + 1e-12).sqrt().max(), (sq_fc + 1e-12).sqrt().max())

            self.optimizer.bind_cap_panel(finite_cap, self.regularizer.kappa)
        return penalty

    def diagnostics(self) -> Dict[str, Any]:
        out = super().diagnostics()
        record = self.optimizer.record
        bank = getattr(record, "cond_fiber_bank", None)
        out.update(
            unified_v19_ell=float(getattr(record, "t1c_ell_ema", 0.0)),
            unified_v19_ell_initialized=bool(getattr(record, "t1c_ell_initialized", False)),
            unified_v19_chord_phase=float(getattr(record, "t1c_chord_phase", 0.0)),
            unified_v19_thermal_scale=float(getattr(record, "_thermal_scale", 1.0)),
            unified_v19_step_scale=float(getattr(record, "_step_scale", 1.0)),
            unified_v19_ema_grad_sq=float(getattr(record, "ema_grad_sq", 0.0)),
            unified_v19_num_charts=0 if getattr(record, "chart_count", None) is None else int(record.chart_count.shape[0]),
            unified_v19_cond_strata=0 if bank is None else len(bank.strata),
        )
        return out


__all__ = [
    "UnifiedV19CriticPenalty",
    "_UnifiedV19PenaltyKernel",
]
