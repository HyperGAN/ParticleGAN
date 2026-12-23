"""Unified-v22 1st-Order Forward-Mode AD & Central-Secant Born-Infeld Critic Penalty (0 autograd.grad)."""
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
from .loss import UnifiedV22CouplingLoss as T1CouplingLoss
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
    UnifiedV22CriticAdam,
    UnifiedV22StepRecord,
    _attach_unified_v22_critic_hook,
    _cond_signature,
    _critic_has_attention_ops,
)
from .._unified_v11.optimizer import UnifiedV11EquilibratedOptimizer
from .optimizer import UnifiedV22Optimizer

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

# Causal, degree-0 scale-invariant, H5-cadence-invariant fwAD non-degeneracy critic-slope floor for wide conditioned
# non-BN critics: prevents logistic equilibrium weight decay (+(1/8)E[D^2]) from collapsing ||grad_x D|| -> 0 once G
# converges quickly (e.g., high-SNR carrier / zero-init LoRA adapters). Identically 0.0 on all unconditioned controls,
# BN critics, step 0 (uninitialized ema_grad_sq), healthy slopes (lip_coord >= 0.022), and memorizing critics
# (p_mem >= 0.14). Denominator max(s_ref, s_det) guarantees |lam_up * s_batch| <= _NONDEGEN_E_CAP per step pointwise.
_NONDEGEN_LIP_HI: float = 0.0155
_NONDEGEN_LIP_WIDTH: float = 0.0055
_NONDEGEN_PMEM_LO: float = 0.04
_NONDEGEN_PMEM_WIDTH: float = 0.10
_NONDEGEN_E_CAP: float = 0.0010
# Vector-space (dim > 16, non-image) non-degeneracy calibration: wide conditioned MLPs/Transformers on sparse
# high-D targets collapse faster under logistic equilibrium weight decay than 4D conv critics, requiring a higher
# revival knee (0.030) and pointwise energy cap (0.010); 4D image critics retain exact v21 constants.
_NONDEGEN_LIP_HI_VEC: float = 0.030
_NONDEGEN_LIP_WIDTH_VEC: float = 0.010
_NONDEGEN_E_CAP_VEC: float = 0.010

# Law 2.1/2.3 exact degree-0 scale-, translation-, rotation-, and 2D/3D-layout-equivariant whitened-span
# normalization reference for high-D non-image critics (dim > 16, not 4D image):
# s_hat = (R_data / _HIGHD_SPAN_KAPPA)^2 * ||grad_x D||^2, where R_data = sqrt(dim * var(x_real)).
# Equals 1.0 identically when R_data == _HIGHD_SPAN_KAPPA (~2.5) and keeps dim <= 16 & 4D images 0.00e+00 vs v21.
_HIGHD_SPAN_KAPPA: float = 2.5

_COV_R1_SS_CACHE: Dict[Tuple[bool, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_cov_r1_ss_consts(has_batchnorm: bool, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (bool(has_batchnorm), str(dev))
    cached = _COV_R1_SS_CACHE.get(key)
    if cached is not None:
        return cached
    if has_batchnorm:
        mul_vals = (
            -1.0 / _COV_R1_PUSH_WIDTH,
            1.0 / _COV_R1_PMEM_WIDTH_BN,
            1.0 / _COV_R1_MARGIN_WIDTH_BN,
            1.0 / _COV_R1_LIP_WIDTH_BN,
        )
        add_vals = (
            _COV_R1_PUSH_HI / _COV_R1_PUSH_WIDTH,
            -_COV_R1_PMEM_LO_BN / _COV_R1_PMEM_WIDTH_BN,
            -_COV_R1_MARGIN_LO_BN / _COV_R1_MARGIN_WIDTH_BN,
            -_COV_R1_LIP_LO_BN / _COV_R1_LIP_WIDTH_BN,
        )
    else:
        mul_vals = (
            -1.0 / _COV_R1_PUSH_WIDTH,
            1.0 / _COV_R1_PMEM_WIDTH,
            -1.0 / _COV_R1_STARVED_MARGIN_WIDTH,
            1.0 / _COV_R1_LIP_WIDTH,
        )
        add_vals = (
            _COV_R1_PUSH_HI / _COV_R1_PUSH_WIDTH,
            -_COV_R1_PMEM_LO / _COV_R1_PMEM_WIDTH,
            -_COV_R1_STARVED_MARGIN_LO / _COV_R1_STARVED_MARGIN_WIDTH,
            -_COV_R1_LIP_LO / _COV_R1_LIP_WIDTH,
        )
    mul4 = torch.stack([torch.full((), v, device=dev, dtype=torch.float64) for v in mul_vals])
    add4 = torch.stack([torch.full((), v, device=dev, dtype=torch.float64) for v in add_vals])
    z64 = torch.zeros((), device=dev, dtype=torch.float64)
    cached = (mul4, add4, z64)
    if len(_COV_R1_SS_CACHE) < 32:
        _COV_R1_SS_CACHE[key] = cached
    return cached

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
    xp, xt = fwAD.unpack_dual(x)
    wt = fwAD.unpack_dual(weight)[1] if isinstance(weight, torch.Tensor) else None
    bt = fwAD.unpack_dual(bias)[1] if isinstance(bias, torch.Tensor) else None
    if xt is None and wt is None and bt is None:
        shape = (normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape
        return F.layer_norm(xp, shape, weight, bias, eps)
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
    qp_0, qt_0 = fwAD.unpack_dual(query)
    kp_0, kt_0 = fwAD.unpack_dual(key)
    vp_0, vt_0 = fwAD.unpack_dual(value)
    mask_t_0 = fwAD.unpack_dual(attn_mask)[1] if isinstance(attn_mask, torch.Tensor) else None
    if qt_0 is None and kt_0 is None and vt_0 is None and mask_t_0 is None:
        sdpa_kwargs: Dict[str, Any] = {
            "attn_mask": attn_mask,
            "dropout_p": dropout_p,
            "is_causal": is_causal,
            "scale": scale,
        }
        if enable_gqa:
            sdpa_kwargs["enable_gqa"] = True
        return F.scaled_dot_product_attention(qp_0, kp_0, vp_0, **sdpa_kwargs)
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
            kw = kwargs or {}
            q0 = args[0] if len(args) > 0 else kw.get("query")
            k0 = args[1] if len(args) > 1 else kw.get("key")
            v0 = args[2] if len(args) > 2 else kw.get("value")
            m0 = args[3] if len(args) > 3 else kw.get("attn_mask")
            if (
                (not isinstance(q0, torch.Tensor) or fwAD.unpack_dual(q0)[1] is None)
                and (not isinstance(k0, torch.Tensor) or fwAD.unpack_dual(k0)[1] is None)
                and (not isinstance(v0, torch.Tensor) or fwAD.unpack_dual(v0)[1] is None)
                and (not isinstance(m0, torch.Tensor) or fwAD.unpack_dual(m0)[1] is None)
            ):
                return func(*args) if kwargs is None else func(*args, **kwargs)
            return _fwad_safe_sdpa(*args, **kw)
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
            kw = kwargs or {}
            x0 = args[0] if len(args) > 0 else kw.get("input")
            w0 = args[2] if len(args) > 2 else kw.get("weight")
            b0 = args[3] if len(args) > 3 else kw.get("bias")
            if (
                (not isinstance(x0, torch.Tensor) or fwAD.unpack_dual(x0)[1] is None)
                and (not isinstance(w0, torch.Tensor) or fwAD.unpack_dual(w0)[1] is None)
                and (not isinstance(b0, torch.Tensor) or fwAD.unpack_dual(b0)[1] is None)
            ):
                return func(*args) if kwargs is None else func(*args, **kwargs)
            return _fwad_safe_layer_norm(*args, **kw)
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


def _is_2d_image_spatial(x: torch.Tensor) -> bool:
    """Return True iff ``x`` is a 4D+ image/volume tensor with non-singleton spatial dims beyond ``(B, C)``."""
    return x.ndim >= 4 and any(int(s) > 1 for s in x.shape[2:])


_has_spatial_dims = _is_2d_image_spatial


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
    max_depth: int = 6,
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
    # Opt-in fast path for critics whose live fwAD candidate path is attention/SDPA/LN-free
    # (e.g. detached/frozen attention prefix + plain MLP scoring head), honoring arbitrarily
    # nested `.critic` / `.module` wrappers (ScoredCritic, DDP, etc.) with cycle protection.
    # `_should_use_fwad_attn_mode` checks `_critic_attn_cache` first, so `_run_fwad_call`'s
    # runtime fallback to `True` on NotImplementedError still sticks.
    seen_wrap: set[int] = set()
    stack_wrap: List[Any] = [critic]
    while stack_wrap:
        cur = stack_wrap.pop()
        if cur is None:
            continue
        cid_w = id(cur)
        if cid_w in seen_wrap:
            continue
        seen_wrap.add(cid_w)
        if bool(getattr(cur, "_fwad_path_is_attn_free", False)):
            return False
        for attr_w in ("critic", "module"):
            inner_w = getattr(cur, attr_w, None)
            if isinstance(inner_w, nn.Module) and id(inner_w) not in seen_wrap:
                stack_wrap.append(inner_w)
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
    safe_max = torch.where(max_abs > 0.0, max_abs, max_abs.new_ones(()))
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


def _smoothstep01(u: float) -> float:
    t = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else float(u))
    return t * t * (3.0 - 2.0 * t)


def _smoothstep01_t(u: torch.Tensor) -> torch.Tensor:
    t = u.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _read_rec_host_attr(rec: Any, priv: str, pub: str, default: Any) -> Any:
    """Read host-cached ``priv`` attribute without eagerly invoking a flushing ``@property`` ``pub``."""
    if hasattr(rec, priv):
        return getattr(rec, priv)
    return getattr(rec, pub, default)


@torch.no_grad()
def _combine_signal_exempt_rank1(
    t_vec: torch.Tensor,
    wt: torch.Tensor,
    e_vec: torch.Tensor,
    we: torch.Tensor,
    g_off: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Combine unoriented tangent ``t_vec`` and transport ray ``e_vec`` into a smooth 1D unit vector and weight."""
    dot_te = (t_vec * e_vec).sum(dim=1, keepdim=True)
    t_al = torch.where(dot_te < 0.0, -t_vec, t_vec)
    c_t = (1.0 - g_off) * wt
    c_e = we
    raw = c_t.unsqueeze(1) * t_al + c_e.unsqueeze(1) * e_vec
    raw_n = raw.norm(dim=-1)
    valid = (raw_n > 1e-8) & torch.isfinite(raw_n)
    q1 = torch.where(valid.unsqueeze(1), raw / raw_n.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(raw))
    a1 = torch.where(valid, (c_t + c_e).clamp(0.0, 1.0), torch.zeros_like(raw_n))
    return q1, a1


@torch.no_grad()
def _combine_signal_exempt_rank2(
    t_vec: torch.Tensor,
    wt: torch.Tensor,
    e_vec: torch.Tensor,
    we: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gram-Schmidt ``{t_vec, e_vec}`` into at most rank-2 orthonormal vectors with smooth weights in ``[0, 1]``."""
    use_e_first = we >= wt
    q1 = torch.where(use_e_first.unsqueeze(1), e_vec, t_vec)
    a1 = torch.where(use_e_first, we, wt)
    v2 = torch.where(use_e_first.unsqueeze(1), t_vec, e_vec)
    w2 = torch.where(use_e_first, wt, we)
    v2_orth = v2 - (v2 * q1).sum(dim=1, keepdim=True) * q1
    n2 = v2_orth.norm(dim=-1)
    ok2 = (w2 > 0.0) & (n2 > 1e-4) & torch.isfinite(n2)
    q2 = torch.where(ok2.unsqueeze(1), v2_orth / n2.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(v2_orth))
    a2 = torch.where(ok2, w2.clamp(0.0, 1.0), torch.zeros_like(w2))
    return q1, a1.clamp(0.0, 1.0), q2, a2


@torch.no_grad()
def _build_signal_exempt_basis(
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    *,
    ema_push_res_t: torch.Tensor,
    is_conditioned: bool,
    max_rank: int,
    max_feat_dim: int = 8192,
    need_secant_meta: bool = True,
) -> Dict[str, Any]:
    """Build zero-sync, 50-decade scale-safe normal-bundle tangent & transport-ray basis (0 svd/eigh/pinv)."""
    b_r = int(x_real.shape[0])
    b_f = int(x_fake.shape[0])
    dim = max(1, int(x_real[0].numel())) if b_r > 0 else 1
    dev = x_real.device
    xr_det = x_real.detach()
    xf_det = x_fake.detach()
    xr_f = (xr_det if xr_det.dtype == torch.float32 else xr_det.float()).reshape(b_r, dim)
    xf_f = (xf_det if xf_det.dtype == torch.float32 else xf_det.float()).reshape(b_f, dim)
    z0 = xr_f.new_zeros(())
    g_off = _smoothstep01_t((ema_push_res_t.to(device=dev, dtype=torch.float32) - 0.12) / 0.18)

    if dim <= max_feat_dim:
        feat_r, feat_f = xr_f, xf_f
    else:
        feat_r = project_transport_features(xr_det, max_spatial=8).float()
        feat_f = project_transport_features(xf_det, max_spatial=8).float()
        if (
            feat_r.ndim != 2
            or feat_f.ndim != 2
            or int(feat_r.shape[0]) != b_r
            or int(feat_f.shape[0]) != b_f
            or int(feat_r.shape[1]) != int(feat_f.shape[1])
        ):
            feat_r, feat_f = xr_f, xf_f

    mean_r = feat_r.mean(dim=0, keepdim=True) if b_r > 0 else feat_r.new_zeros((1, feat_r.shape[1]))
    same_feat_space = feat_r is xr_f and feat_f is xf_f
    if b_r == b_f and b_r > 0:
        rf_c = torch.stack((feat_r, feat_f), dim=0) - mean_r
        c_scale = rf_c.abs().amax().clamp_min(1e-38)
        fin_c_scale = torch.isfinite(c_scale)
        rf_u = rf_c / c_scale
        scale_both = rf_u.norm(dim=-1).mean(dim=1)
        fr_u, ff_u = rf_u[0], rf_u[1]
        scale_r_u, scale_f_u = scale_both[0], scale_both[1]
        scale_rf_u = scale_both.amax()
    else:
        fr_c = feat_r - mean_r
        ff_c = feat_f - mean_r
        max_r = fr_c.abs().amax() if b_r > 0 else z0
        max_f = ff_c.abs().amax() if b_f > 0 else z0
        c_scale = torch.maximum(max_r, max_f).clamp_min(1e-38)
        fin_c_scale = torch.isfinite(c_scale)
        fr_u = fr_c / c_scale
        ff_u = ff_c / c_scale
        scale_r_u = fr_u.norm(dim=-1).mean() if b_r > 0 else z0
        scale_f_u = ff_u.norm(dim=-1).mean() if b_f > 0 else z0
        scale_rf_u = torch.maximum(scale_r_u, scale_f_u)

    if (not is_conditioned) and b_r >= 2:
        top2_i_mat: Optional[torch.Tensor] = None
        top2_d_mat: Optional[torch.Tensor] = None
        if b_r <= 1024:
            d_rr = torch.cdist(fr_u, fr_u, p=2.0)
            d_rr.fill_diagonal_(float("inf"))
            if b_r >= 3:
                top2_d_mat, top2_i_mat = torch.topk(d_rr, k=2, dim=1, largest=False)
                nn_d_rr, nn_rr = top2_d_mat[:, 0], top2_i_mat[:, 0]
                nn_d_rr2, nn_rr2 = top2_d_mat[:, 1], top2_i_mat[:, 1]
            else:
                nn_d_rr, nn_rr = d_rr.min(dim=1)
                nn_d_rr2, nn_rr2 = nn_d_rr, nn_rr
            del d_rr
        else:
            # R4.2 + C6.2: Tiled 1024-row 2-NN (peak 8 MiB at b_r=2048 vs 64+ MiB, 0 syncs, bit-exact)
            nn_d_rr = fr_u.new_empty((b_r,))
            nn_d_rr2 = fr_u.new_empty((b_r,))
            top2_i_mat = torch.empty((b_r, 2), device=dev, dtype=torch.long)
            blk = 1024
            for i0 in range(0, b_r, blk):
                i1 = min(i0 + blk, b_r)
                d_blk = torch.cdist(fr_u[i0:i1], fr_u, p=2.0)
                d_blk[:, i0:i1].fill_diagonal_(float("inf"))
                t2_d, t2_i = torch.topk(d_blk, k=2, dim=1, largest=False)
                nn_d_rr[i0:i1] = t2_d[:, 0]
                nn_d_rr2[i0:i1] = t2_d[:, 1]
                top2_i_mat[i0:i1] = t2_i
                del d_blk, t2_d, t2_i
            nn_rr, nn_rr2 = top2_i_mat[:, 0], top2_i_mat[:, 1]
        dup_thresh_r = 1e-4 * scale_r_u
        is_dup = (scale_r_u <= 1e-12) | (nn_d_rr < dup_thresh_r)
        dup_frac = is_dup.float().mean()
        g_cont = 1.0 - _smoothstep01_t((dup_frac - 0.02) / 0.06)
        if same_feat_space and top2_i_mat is not None and b_r >= 3 and dim >= 2:
            # 3D-P2 + P3F-7: Fused single top-2 gather + norm + 1 packed isfinite across top2_d & len_top2_u!
            diff_top2 = fr_u[top2_i_mat] - fr_u.unsqueeze(1)
            len_top2_u = diff_top2.norm(dim=-1)
            len_rr_u = len_top2_u[:, 0]
            len_rr2_u = len_top2_u[:, 1]
            u_top2 = diff_top2 / len_top2_u.clamp_min(1e-38).unsqueeze(-1)
            del diff_top2, top2_i_mat
            if top2_d_mat is None:
                top2_d_mat = torch.stack((nn_d_rr, nn_d_rr2), dim=1)
            fin_t2 = torch.isfinite(torch.cat((top2_d_mat, len_top2_u), dim=1))
            del top2_d_mat
            if need_secant_meta:
                len_rr = len_rr_u * c_scale
                fin_rr = torch.isfinite(len_rr)
            else:
                len_rr = len_rr_u
                fin_rr = fin_t2[:, 2] & fin_c_scale
            valid_t = (~is_dup) & fin_t2[:, 0] & (len_rr_u > 0.0) & fin_rr
            t_r = torch.where(valid_t.unsqueeze(1), u_top2[:, 0], z0)
            valid_t2 = valid_t & fin_t2[:, 1] & (nn_d_rr2 >= dup_thresh_r) & (len_rr2_u > 0.0) & fin_t2[:, 3]
            cos12_sq = (u_top2[:, 0] * u_top2[:, 1]).sum(dim=1).square().clamp(0.0, 1.0)
            del u_top2
            valid_f = valid_t2.float()
            n_val = valid_f.sum()
            mean_cos12_sq = torch.where(
                n_val > 0.5,
                (cos12_sq * valid_f).sum() / n_val.clamp_min(1.0),
                z0,
            )
            inv_d = 1.0 / float(dim)
            a_thin = (mean_cos12_sq - inv_d) / max(1.0 - inv_d, 1e-12)
            g_thin = torch.where(n_val > 0.5, _smoothstep01_t((a_thin - 0.25) / 0.35), z0)
        else:
            del top2_i_mat
            if same_feat_space:
                diff_rr_u = fr_u.index_select(0, nn_rr) - fr_u
                len_rr_u = diff_rr_u.norm(dim=-1)
                if need_secant_meta:
                    len_rr = len_rr_u * c_scale
                    fin_rr = torch.isfinite(len_rr)
                else:
                    len_rr = len_rr_u
                    fin_rr = torch.isfinite(len_rr_u) & torch.isfinite(c_scale)
                valid_t = (~is_dup) & torch.isfinite(nn_d_rr) & (len_rr_u > 0.0) & fin_rr
                t_r = torch.where(
                    valid_t.unsqueeze(1), diff_rr_u / len_rr_u.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xr_f)
                )
                del diff_rr_u
            else:
                diff_rr = xr_f.index_select(0, nn_rr) - xr_f
                len_rr = _scale_safe_row_norm(diff_rr)
                valid_t = (~is_dup) & torch.isfinite(nn_d_rr) & (len_rr > 0.0) & torch.isfinite(len_rr)
                t_r = torch.where(valid_t.unsqueeze(1), diff_rr / len_rr.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xr_f))
                del diff_rr
            # R4.1: Exact dimension-free 2-NN excess squared collinearity A_thin = (E[<u1,u2>^2] - 1/d)/(1 - 1/d):
            if b_r >= 3 and dim >= 2:
                diff_rr2 = xr_f.index_select(0, nn_rr2) - xr_f
                len_rr2 = _scale_safe_row_norm(diff_rr2)
                valid_t2 = (
                    valid_t
                    & torch.isfinite(nn_d_rr2)
                    & (nn_d_rr2 >= dup_thresh_r)
                    & (len_rr2 > 0.0)
                    & torch.isfinite(len_rr2)
                )
                u2 = torch.where(
                    valid_t2.unsqueeze(1),
                    diff_rr2 / len_rr2.clamp_min(1e-38).unsqueeze(1),
                    torch.zeros_like(xr_f),
                )
                del diff_rr2
                cos12_sq = (t_r * u2).sum(dim=1).square().clamp(0.0, 1.0)
                del u2
                valid_f = valid_t2.float()
                n_val = valid_f.sum()
                mean_cos12_sq = torch.where(
                    n_val > 0.5,
                    (cos12_sq * valid_f).sum() / n_val.clamp_min(1.0),
                    xr_f.new_zeros(()),
                )
                inv_d = 1.0 / float(dim)
                a_thin = (mean_cos12_sq - inv_d) / max(1.0 - inv_d, 1e-12)
                g_thin = torch.where(n_val > 0.5, _smoothstep01_t((a_thin - 0.25) / 0.35), xr_f.new_zeros(()))
            else:
                g_thin = xr_f.new_zeros(())
        wt_r = torch.where(valid_t, g_cont * g_thin, torch.zeros_like(len_rr))
    else:
        nn_rr = torch.arange(b_r, device=dev, dtype=torch.long) if need_secant_meta else None
        len_rr = xr_f.new_zeros((b_r,)) if need_secant_meta else None
        valid_t = torch.zeros((b_r,), device=dev, dtype=torch.bool) if need_secant_meta else None
        t_r = torch.zeros_like(xr_f)
        wt_r = xr_f.new_zeros((b_r,))
        g_cont = xr_f.new_zeros(())
        g_thin = xr_f.new_zeros(())

    e_rf_batched: Optional[torch.Tensor] = None
    we_rf_batched: Optional[torch.Tensor] = None
    if is_conditioned:
        if b_r == b_f and b_r > 0:
            nn_rf = torch.arange(b_r, device=dev, dtype=torch.long) if need_secant_meta else None
            nn_fr = torch.arange(b_f, device=dev, dtype=torch.long) if need_secant_meta else None
            diff_rf = xr_f - xf_f
            diff_fr = diff_rf
            len_rf = _scale_safe_row_norm(diff_rf)
            len_fr = len_rf
            xr_m = xr_f.mean(dim=0, keepdim=True)
            full_sc = torch.maximum(_scale_safe_row_norm(xr_f - xr_m).mean(), _scale_safe_row_norm(xf_f - xr_m).mean())
            valid_er = (full_sc > 0.0) & (len_rf >= 1e-4 * full_sc) & torch.isfinite(len_rf)
            valid_ef = valid_er
        else:
            nn_rf = torch.zeros((b_r,), device=dev, dtype=torch.long) if need_secant_meta else None
            nn_fr = torch.zeros((b_f,), device=dev, dtype=torch.long) if need_secant_meta else None
            diff_rf = torch.zeros_like(xr_f)
            diff_fr = torch.zeros_like(xf_f)
            len_rf = xr_f.new_zeros((b_r,))
            len_fr = xf_f.new_zeros((b_f,))
            valid_er = torch.zeros((b_r,), device=dev, dtype=torch.bool)
            valid_ef = torch.zeros((b_f,), device=dev, dtype=torch.bool)
        e_r = torch.where(valid_er.unsqueeze(1), diff_rf / len_rf.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xr_f))
        e_f = torch.where(valid_ef.unsqueeze(1), diff_fr / len_fr.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xf_f))
    elif b_r > 0 and b_f > 0:
        if b_r <= 1024:
            d_rf = torch.cdist(fr_u, ff_u, p=2.0)
            nn_d_rf, nn_rf = d_rf.min(dim=1)
            nn_d_fr, nn_fr = d_rf.min(dim=0)
            del d_rf
        else:
            # R4.2 + C6.2: Tiled 1024-row cross 1-NN (peak 8 MiB at b_r=2048, 0 syncs, bit-exact tie-breaking)
            nn_d_rf = fr_u.new_empty((b_r,))
            nn_rf = torch.empty((b_r,), device=dev, dtype=torch.long)
            nn_d_fr = fr_u.new_full((b_f,), float("inf"))
            nn_fr = torch.zeros((b_f,), device=dev, dtype=torch.long)
            blk = 1024
            for i0 in range(0, b_r, blk):
                i1 = min(i0 + blk, b_r)
                d_blk = torch.cdist(fr_u[i0:i1], ff_u, p=2.0)
                r_d, r_i = d_blk.min(dim=1)
                nn_d_rf[i0:i1] = r_d
                nn_rf[i0:i1] = r_i
                c_d, c_i = d_blk.min(dim=0)
                better = c_d < nn_d_fr
                nn_d_fr = torch.where(better, c_d, nn_d_fr)
                nn_fr = torch.where(better, c_i + i0, nn_fr)
                del d_blk, r_d, r_i, c_d, c_i, better
        dup_thresh_rf = 1e-4 * scale_rf_u
        if same_feat_space:
            # 3D-P2: Batched [b_r + b_f] cross-ray norm & normalization:
            diff_e = torch.cat((fr_u - ff_u.index_select(0, nn_rf), fr_u.index_select(0, nn_fr) - ff_u), dim=0)
            len_e_u = diff_e.norm(dim=-1)
            nn_d_e = torch.cat((nn_d_rf, nn_d_fr), dim=0)
            if need_secant_meta:
                len_e = len_e_u * c_scale
                fin_e = torch.isfinite(len_e)
                len_rf, len_fr = len_e[:b_r], len_e[b_r:]
            else:
                len_rf, len_fr = None, None
                fin_e = torch.isfinite(len_e_u) & fin_c_scale
            valid_e = (scale_rf_u > 1e-12) & (nn_d_e >= dup_thresh_rf) & (len_e_u > 0.0) & fin_e
            e_rf_batched = torch.where(
                valid_e.unsqueeze(1), diff_e / len_e_u.clamp_min(1e-38).unsqueeze(1), z0
            )
            we_rf_batched = torch.where(valid_e, g_off, z0)
            valid_er, valid_ef = (valid_e[:b_r], valid_e[b_r:]) if need_secant_meta else (None, None)
            del diff_e
        else:
            diff_rf = xr_f - xf_f.index_select(0, nn_rf)
            diff_fr = xr_f.index_select(0, nn_fr) - xf_f
            len_rf = _scale_safe_row_norm(diff_rf)
            len_fr = _scale_safe_row_norm(diff_fr)
            valid_er = (scale_rf_u > 1e-12) & (nn_d_rf >= dup_thresh_rf) & (len_rf > 0.0) & torch.isfinite(len_rf)
            valid_ef = (scale_rf_u > 1e-12) & (nn_d_fr >= dup_thresh_rf) & (len_fr > 0.0) & torch.isfinite(len_fr)
            e_r = torch.where(valid_er.unsqueeze(1), diff_rf / len_rf.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xr_f))
            e_f = torch.where(valid_ef.unsqueeze(1), diff_fr / len_fr.clamp_min(1e-38).unsqueeze(1), torch.zeros_like(xf_f))
    else:
        nn_rf = torch.zeros((b_r,), device=dev, dtype=torch.long) if need_secant_meta else None
        nn_fr = torch.zeros((b_f,), device=dev, dtype=torch.long) if need_secant_meta else None
        len_rf = xr_f.new_zeros((b_r,))
        len_fr = xf_f.new_zeros((b_f,))
        valid_er = torch.zeros((b_r,), device=dev, dtype=torch.bool)
        valid_ef = torch.zeros((b_f,), device=dev, dtype=torch.bool)
        e_r = torch.zeros_like(xr_f)
        e_f = torch.zeros_like(xf_f)

    if e_rf_batched is None:
        e_rf_batched = torch.cat((e_r, e_f), dim=0)
        we_r = torch.where(valid_er, g_off, torch.zeros_like(len_rf))  # type: ignore[arg-type]
        we_f = torch.where(valid_ef, g_off, torch.zeros_like(len_fr))  # type: ignore[arg-type]
        we_rf_batched = torch.cat((we_r, we_f), dim=0)
    if (not is_conditioned) and b_r >= 2 and b_f > 0:
        assert nn_fr is not None
        t_f = t_r.index_select(0, nn_fr)
        wt_f = wt_r.index_select(0, nn_fr)
    else:
        t_f = torch.zeros_like(xf_f)
        wt_f = xf_f.new_zeros((b_f,))

    # 3D-P2: Single batched (real, fake) rank-1/rank-2 orthogonalization:
    t_rf = torch.cat((t_r, t_f), dim=0)
    wt_rf = torch.cat((wt_r, wt_f), dim=0)
    assert we_rf_batched is not None
    if max_rank >= 2:
        q1_rf, a1_rf, q2_rf, a2_rf = _combine_signal_exempt_rank2(t_rf, wt_rf, e_rf_batched, we_rf_batched)
        q2_r: Optional[torch.Tensor] = q2_rf[:b_r]
        q2_f: Optional[torch.Tensor] = q2_rf[b_r:]
        a2_r: Optional[torch.Tensor] = a2_rf[:b_r]
        a2_f: Optional[torch.Tensor] = a2_rf[b_r:]
    else:
        q1_rf, a1_rf = _combine_signal_exempt_rank1(t_rf, wt_rf, e_rf_batched, we_rf_batched, g_off)
        q2_rf = a2_rf = q2_r = a2_r = q2_f = a2_f = None
    q1_r, q1_f = q1_rf[:b_r], q1_rf[b_r:]
    a1_r, a1_f = a1_rf[:b_r], a1_rf[b_r:]

    return {
        "q1_rf": q1_rf,
        "a1_rf": a1_rf,
        "q2_rf": q2_rf,
        "a2_rf": a2_rf,
        "q1_r": q1_r,
        "a1_r": a1_r,
        "q2_r": q2_r,
        "a2_r": a2_r,
        "q1_f": q1_f,
        "a1_f": a1_f,
        "q2_f": q2_f,
        "a2_f": a2_f,
        "nn_rr": nn_rr,
        "len_rr": len_rr,
        "valid_t": valid_t,
        "nn_rf": nn_rf,
        "len_rf": len_rf,
        "valid_er": valid_er,
        "nn_fr": nn_fr,
        "len_fr": len_fr,
        "valid_ef": valid_ef,
        "g_off": g_off,
        "g_cont": g_cont,
        "g_thin": g_thin,
        "max_rank": int(max_rank),
    }


def _apply_exact_signal_exempt_floor(
    g_jvp: torch.Tensor,
    sq_full: torch.Tensor,
    q1: torch.Tensor,
    a1: torch.Tensor,
    q2: Optional[torch.Tensor] = None,
    a2: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Subtract squared gradient projections onto the detached signal-exempt basis from ``sq_full``."""
    proj1 = (g_jvp * q1.unsqueeze(1)).sum(dim=-1).square().mean(dim=-1)
    sub = a1 * proj1
    if q2 is not None and a2 is not None:
        proj2 = (g_jvp * q2.unsqueeze(1)).sum(dim=-1).square().mean(dim=-1)
        sub = sub + a2 * proj2
    return (sq_full - sub).clamp_min(0.0)


@torch.no_grad()
def _project_probes_signal_exempt(
    probes: List[torch.Tensor],
    *,
    q1: torch.Tensor,
    a1: torch.Tensor,
    q2: Optional[torch.Tensor] = None,
    a2: Optional[torch.Tensor] = None,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Project orthonormal probes orthogonal to signal-exempt axes with exact unbiased ``eff_dim`` scaling."""
    k_eff = len(probes)
    b_p = int(q1.shape[0])
    dim = int(q1.shape[1])
    out_dtype = probes[0].dtype
    out_shape = tuple(probes[0].shape)
    full1 = a1 >= 0.9999
    part1 = (a1 > 0.0) & (~full1)
    c1 = torch.where(part1, 1.0 - torch.sqrt((1.0 - a1).clamp_min(0.0)), torch.zeros_like(a1)).unsqueeze(1)
    if q2 is not None and a2 is not None:
        full2 = a2 >= 0.9999
        part2 = (a2 > 0.0) & (~full2)
        c2: Optional[torch.Tensor] = torch.where(
            part2, 1.0 - torch.sqrt((1.0 - a2).clamp_min(0.0)), torch.zeros_like(a2)
        ).unsqueeze(1)
        has_q2 = True
    else:
        full2 = torch.zeros_like(full1)
        c2 = None
        has_q2 = False
    any_full = full1 | full2
    f1_col = full1.unsqueeze(1)
    f2_col = full2.unsqueeze(1)
    af_col = any_full.unsqueeze(1)
    eff_dim = float(dim) - full1.float() - full2.float()

    # C4 1-pass fused in-place projection for single-probe high-D images/vectors (12x DRAM cut; 0 dead torch.roll!):
    if (not has_q2) and k_eff == 1 and dim >= 32:
        u = probes[0].reshape(b_p, dim).to(dtype=torch.float32, copy=True)
        coeff1 = torch.where(f1_col, c1.new_ones(()), c1)
        dot1 = (u * q1).sum(dim=1, keepdim=True)
        u.addcmul_(q1, -(coeff1 * dot1))
        nrm_f = u.norm(dim=1, keepdim=True)
        scale_row = torch.where(f1_col & (nrm_f > 1e-8), 1.0 / nrm_f.clamp_min(1e-8), nrm_f.new_ones(()))
        u.mul_(scale_row)
        out0 = u if out_dtype == torch.float32 else u.to(dtype=out_dtype)
        return [out0.reshape(out_shape)], eff_dim

    proj_f: List[torch.Tensor] = []
    if dim >= 32:
        f1_f = f1_col.to(dtype=torch.float32)
        f2_f = f2_col.to(dtype=torch.float32) if (has_q2 and q2 is not None) else None
        af_f = af_col.to(dtype=torch.float32)
        for k in range(k_eff):
            u_orig = probes[k].reshape(b_p, dim).float()
            u_f = u_orig.clone()
            u_f.addcmul_(q1, -(f1_f * (u_f * q1).sum(dim=1, keepdim=True)))
            if has_q2 and q2 is not None and f2_f is not None:
                u_f.addcmul_(q2, -(f2_f * (u_f * q2).sum(dim=1, keepdim=True)))
            for prev in proj_f:
                u_f.addcmul_(prev, -(af_f * (u_f * prev).sum(dim=1, keepdim=True)))
            nrm_f = u_f.norm(dim=1, keepdim=True)
            u_f.mul_(torch.where(af_col & (nrm_f > 1e-8), 1.0 / nrm_f.clamp_min(1e-8), nrm_f.new_ones(())))
            u = torch.where(af_col & (nrm_f <= 1e-8), u_orig, u_f)
            proj_f.append(u)
    else:
        for k in range(k_eff):
            u_orig = probes[k].reshape(b_p, dim).float()
            u_f = torch.where(f1_col, u_orig - (u_orig * q1).sum(dim=1, keepdim=True) * q1, u_orig)
            if has_q2 and q2 is not None:
                u_f = torch.where(f2_col, u_f - (u_f * q2).sum(dim=1, keepdim=True) * q2, u_f)
            for prev in proj_f:
                u_f = u_f - (u_f * prev).sum(dim=1, keepdim=True) * prev
            nrm_f = u_f.norm(dim=1, keepdim=True)
            for shift_try in (1, 2):
                bad = any_full & (nrm_f.squeeze(1) < 1e-4)
                alt = torch.roll(u_orig, shifts=k + shift_try, dims=1)
                alt[:, (k + shift_try - 1) % dim] = -alt[:, (k + shift_try - 1) % dim]
                alt = torch.where(f1_col, alt - (alt * q1).sum(dim=1, keepdim=True) * q1, alt)
                if has_q2 and q2 is not None:
                    alt = torch.where(f2_col, alt - (alt * q2).sum(dim=1, keepdim=True) * q2, alt)
                for prev in proj_f:
                    alt = alt - (alt * prev).sum(dim=1, keepdim=True) * prev
                u_f = torch.where(bad.unsqueeze(1), alt, u_f)
                nrm_f = u_f.norm(dim=1, keepdim=True)
            u_f = torch.where(nrm_f > 1e-8, u_f / nrm_f.clamp_min(1e-8), u_orig)
            u = torch.where(af_col, u_f, u_orig)
            proj_f.append(u)

    out_probes: List[torch.Tensor] = []
    for u in proj_f:
        u.addcmul_(q1, -(c1 * (u * q1).sum(dim=1, keepdim=True)))
        if has_q2 and q2 is not None and c2 is not None:
            u.addcmul_(q2, -(c2 * (u * q2).sum(dim=1, keepdim=True)))
        out_probes.append((u if out_dtype == torch.float32 else u.to(dtype=out_dtype)).reshape(out_shape))
    return out_probes, eff_dim


@torch.no_grad()
def _estimate_exempt_secant_sq(
    d_r_2d: torch.Tensor,
    d_f_2d: torch.Tensor,
    basis: Dict[str, Any],
    *,
    real_weight: float,
    fake_weight: float,
    has_batchnorm: bool,
) -> torch.Tensor:
    """Zero-forward detached secant slope squared along exempted tangent/ray axes for causal ``ema_grad_sq``."""
    dr = d_r_2d.detach().float().mean(dim=-1)
    df = d_f_2d.detach().float().mean(dim=-1)
    g_off = basis["g_off"]
    g_cont = basis["g_cont"]
    valid_t = basis["valid_t"]
    len_rr = basis["len_rr"]
    nn_rr = basis["nn_rr"]
    s_tan_r = torch.where(
        valid_t & (len_rr > 1e-30),
        (dr.index_select(0, nn_rr) - dr).abs() / len_rr.clamp_min(1e-30),
        torch.zeros_like(dr),
    )
    if not has_batchnorm and int(df.shape[0]) > 0 and int(dr.shape[0]) > 0:
        valid_er = basis["valid_er"]
        len_rf = basis["len_rf"]
        nn_rf = basis["nn_rf"]
        valid_ef = basis["valid_ef"]
        len_fr = basis["len_fr"]
        nn_fr = basis["nn_fr"]
        s_ray_r = torch.where(
            valid_er & (len_rf > 1e-30),
            (dr - df.index_select(0, nn_rf)).abs() / len_rf.clamp_min(1e-30),
            torch.zeros_like(dr),
        )
        s_ray_f = torch.where(
            valid_ef & (len_fr > 1e-30),
            (dr.index_select(0, nn_fr) - df).abs() / len_fr.clamp_min(1e-30),
            torch.zeros_like(df),
        )
    else:
        s_ray_r = torch.zeros_like(dr)
        s_ray_f = torch.zeros_like(df)

    if int(basis["max_rank"]) >= 2:
        sq_ex_r = g_cont * s_tan_r.square() + g_off * s_ray_r.square()
        sq_ex_f = g_off * s_ray_f.square()
    else:
        sq_ex_r = ((1.0 - g_off) * g_cont * s_tan_r + g_off * s_ray_r).square()
        sq_ex_f = (g_off * s_ray_f).square()
    sq_ex_r = torch.where(torch.isfinite(sq_ex_r), sq_ex_r, torch.zeros_like(sq_ex_r))
    sq_ex_f = torch.where(torch.isfinite(sq_ex_f), sq_ex_f, torch.zeros_like(sq_ex_f))
    w_sum = float(real_weight + fake_weight)
    if w_sum <= 0.0:
        return dr.new_zeros((), dtype=torch.float64)
    val = (
        float(real_weight) * (sq_ex_r.mean().double() if sq_ex_r.numel() > 0 else dr.new_zeros((), dtype=torch.float64))
        + float(fake_weight) * (sq_ex_f.mean().double() if sq_ex_f.numel() > 0 else df.new_zeros((), dtype=torch.float64))
    ) / w_sum
    return torch.where(torch.isfinite(val), val.clamp_min(0.0), dr.new_zeros((), dtype=torch.float64))


_BCE_HALF_CURVATURE_MARGIN: float = 4.0 * math.log(1.0 + math.sqrt(2.0))


class _UnifiedV22PenaltyKernel(_UnifiedPenaltyKernel):
    """Unified-v22 strictly zero-``autograd.grad`` 3-regime Born-Infeld critic penalty kernel.

    Regimes:
    - ``fwad_exact``: batched identity-basis ``fwAD`` (``[B * d, ...]`` with ``eye(d)`` tangents) for ``d <= 16``.
    - ``fwad_debiased``: native multi-probe ``fwAD`` for Conv2d / BN / GN / LN / EmulatedLinear / Attention /
      SDPA / Softmax critics (FP32 & BF16, using context-scoped ``_FwADSafeAttentionMode`` when needed).
    - ``secant_debiased``: 1st-order central-secant Hutchinson fallback strictly for ops that genuinely raise
      under ``fwAD`` (dtype-aware ``h``: ``1e-3 * scale`` FP32, ``1e-2 * scale`` BF16).
    """

    def __init__(
        self,
        *,
        record: Any = None,
        h2_hill: bool = True,
        h5_amort: bool = True,
        **kwargs: Any,
    ) -> None:
        if type(h2_hill) is not bool:
            raise ValueError("h2_hill must be a boolean")
        if type(h5_amort) is not bool:
            raise ValueError("h5_amort must be a boolean")
        rec = UnifiedV22StepRecord() if record is None else record
        super().__init__(record=rec, **kwargs)
        self.arm = "unified_v22"
        self.h2_hill: bool = h2_hill
        self.h5_amort: bool = h5_amort
        self._last_image_grad_mode: str = ""
        self._fwad_unsupported: set[int] = set()
        self._critic_attn_cache: "weakref.WeakKeyDictionary[nn.Module, bool]" = weakref.WeakKeyDictionary()
        self._critic_attn_ops_cache: "weakref.WeakKeyDictionary[nn.Module, bool]" = weakref.WeakKeyDictionary()

    def _has_attention_ops(self, critic_module: Optional[nn.Module]) -> bool:
        if not isinstance(critic_module, nn.Module):
            return False
        cached = self._critic_attn_ops_cache.get(critic_module)
        if cached is not None:
            return cached
        flag = _critic_has_attention_ops(critic_module)
        self._critic_attn_ops_cache[critic_module] = flag
        return flag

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
        return_grad_vec: bool = False,
    ) -> Tuple[Any, ...]:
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
                    j2d = _format_logits_2d(jvp_a.float(), b_p)
                    return _format_logits_2d(y_a, b_p), (j2d if return_grad_vec else j2d.square().mean(dim=-1))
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
                    j2d = _format_logits_2d(jvp_a.float(), b_p)
                    return j2d if return_grad_vec else j2d.square().mean(dim=-1)
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            y_first_c: Optional[torch.Tensor] = None
            sq_acc_c = x_det.new_zeros((b_p,), dtype=torch.float32)
            jvp_axes_c: List[torch.Tensor] = []
            for axis in range(dim):
                u_axis = eye_d[axis].unsqueeze(0).expand(b_p, dim).reshape_as(x_in).contiguous()
                if y_first_c is None:
                    y_first_c, out_a = _grad_checkpoint(
                        _run_axis_first,
                        x_in,
                        u_axis,
                        use_reentrant=False,
                        preserve_rng_state=True,
                    )
                else:
                    out_a = _grad_checkpoint(
                        _run_axis_sq,
                        x_in,
                        u_axis,
                        use_reentrant=False,
                        preserve_rng_state=True,
                    )
                if return_grad_vec:
                    jvp_axes_c.append(out_a)
                else:
                    sq_acc_c = sq_acc_c + out_a
            assert y_first_c is not None
            if return_grad_vec:
                g_jvp_c = torch.stack(jvp_axes_c, dim=-1)
                return y_first_c, g_jvp_c.square().sum(dim=-1).mean(dim=-1), g_jvp_c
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
                j1_2d = _format_logits_2d(jvp_1.float(), b_p)
                if return_grad_vec:
                    return _format_logits_2d(y_1, b_p), j1_2d.square().mean(dim=-1), j1_2d.unsqueeze(-1)
                return _format_logits_2d(y_1, b_p), j1_2d.square().mean(dim=-1)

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
                j2d_rep = _format_logits_2d(jvp_rep.float(), dim * b_p)
                if return_grad_vec:
                    g_jvp = j2d_rep.reshape(dim, b_p, -1).permute(1, 2, 0)
                    return y_2d, g_jvp.square().sum(dim=-1).mean(dim=-1), g_jvp
                sq = j2d_rep.square().mean(dim=-1).reshape(dim, b_p).sum(dim=0)
                return y_2d, sq

            y_first: Optional[torch.Tensor] = None
            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            jvp_axes: List[torch.Tensor] = []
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
                j2d_a = _format_logits_2d(jvp_a.float(), b_p)
                if return_grad_vec:
                    jvp_axes.append(j2d_a)
                else:
                    sq_acc = sq_acc + j2d_a.square().mean(dim=-1)
            assert y_first is not None
            if return_grad_vec:
                g_jvp_seq = torch.stack(jvp_axes, dim=-1)
                return y_first, g_jvp_seq.square().sum(dim=-1).mean(dim=-1), g_jvp_seq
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
        batch_mult: int = 1,
        has_batchnorm: bool,
        has_instancenorm: bool,
        critic_module: Optional[nn.Module],
        can_slice_batch: bool = False,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        prefer_checkpoint: bool = False,
        custom_probes: Optional[List[torch.Tensor]] = None,
        probe_scale: Optional[torch.Tensor] = None,
        return_first_y: bool = False,
    ) -> Any:
        """Multi-probe orthogonal ``fwAD`` estimator ``(dim / K) * sum_k ||J_D(x) u_k||_2^2`` (0 ``autograd.grad``)."""
        x_det = x_probe.detach()
        b_p = int(x_det.shape[0])
        probes = (
            custom_probes
            if custom_probes is not None
            else _orthogonal_unit_probes(x_det, phi, salt=salt, k_probes=k_probes)
        )
        k_eff = len(probes)
        scale_val: Any = (
            probe_scale.to(device=x_det.device, dtype=torch.float32)
            if probe_scale is not None
            else (float(dim) / float(k_eff))
        )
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
                    y_first_a: Optional[torch.Tensor] = None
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
                            y_g, jvp_g = self._run_fwad_call(
                                (lambda z_d, _m=g_cur * batch_mult: live_rep(z_d, _m))
                                if (g_cur > 1 or batch_mult > 1)
                                else live,
                                x_rep,
                                u_rep,
                                critic_module=critic_module,
                                use_attn_mode=True,
                            )
                            if return_first_y and y_first_a is None:
                                y_first_a = _format_logits_2d(y_g[:b_p], b_p)
                            j2d_g = _format_logits_2d(jvp_g.float(), g_cur * b_p)
                            sq_acc = sq_acc + j2d_g.square().mean(dim=-1).reshape(g_cur, b_p).sum(dim=0)
                    else:
                        for u_k in probes:
                            u_in = (
                                u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                                if is_cl
                                else u_k.to(dtype=in_dtype)
                            )
                            y_k, jvp_k = self._run_fwad_call(
                                (lambda z_d: live_rep(z_d, batch_mult))
                                if (batch_mult > 1 and live_rep is not None)
                                else live,
                                x_in,
                                u_in,
                                critic_module=critic_module,
                                use_attn_mode=True,
                            )
                            if return_first_y and y_first_a is None:
                                y_first_a = _format_logits_2d(y_k, b_p)
                            j2d_k = _format_logits_2d(jvp_k.float(), b_p)
                            sq_acc = sq_acc + j2d_k.square().mean(dim=-1)
                    sq_out = scale_val * sq_acc
                    if return_first_y:
                        assert y_first_a is not None
                        return y_first_a, sq_out
                    return sq_out
                finally:
                    self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)

            slice_fn = live_slice if live_slice is not None else (lambda z_d, _s, _e: live(z_d))

            def _run_attn_chunk(
                x_c: torch.Tensor,
                u_c: torch.Tensor,
                start_idx: int,
                end_idx: int,
                with_y: bool,
            ) -> Any:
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
                        else (
                            (lambda z_d: live_rep(z_d, batch_mult))
                            if (batch_mult > 1 and live_rep is not None)
                            else live
                        )
                    )
                    y_c, jvp_c = self._run_fwad_call(
                        fn_c,
                        x_c,
                        u_c,
                        critic_module=critic_module,
                        use_attn_mode=True,
                    )
                    n_c = end_idx - start_idx
                    sq_c_out = _format_logits_2d(jvp_c.float(), n_c).square().mean(dim=-1)
                    if with_y:
                        return _format_logits_2d(y_c, n_c), sq_c_out
                    return sq_c_out
                finally:
                    self._exit_bn_eval_and_hooks(c_bn_modes, c_bn_hooks)
                    self.record._last_probe_actual_input = prev_last_inp
                    self.record._in_penalty = prev_in_pen

            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            y_first_ck: Optional[torch.Tensor] = None
            for idx_k, u_k in enumerate(probes):
                want_y_k = bool(return_first_y and idx_k == 0)
                if can_slice_batch and chunk_b < b_p:
                    y_parts_ck: List[torch.Tensor] = []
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
                            res_c = _grad_checkpoint(
                                _run_attn_chunk,
                                x_c,
                                u_c,
                                s,
                                e,
                                want_y_k,
                                use_reentrant=False,
                                preserve_rng_state=True,
                            )
                        else:
                            res_c = _run_attn_chunk(x_c, u_c, s, e, want_y_k)
                        if want_y_k:
                            y_parts_ck.append(res_c[0])
                            parts.append(res_c[1])
                        else:
                            parts.append(res_c)
                    if want_y_k:
                        y_first_ck = torch.cat(y_parts_ck, dim=0)
                    sq_k = torch.cat(parts, dim=0)
                else:
                    u_in = (
                        u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                        if is_cl
                        else u_k.to(dtype=in_dtype)
                    )
                    if use_ckpt:
                        res_k = _grad_checkpoint(
                            _run_attn_chunk,
                            x_in,
                            u_in,
                            0,
                            b_p,
                            want_y_k,
                            use_reentrant=False,
                            preserve_rng_state=True,
                        )
                    else:
                        res_k = _run_attn_chunk(x_in, u_in, 0, b_p, want_y_k)
                    if want_y_k:
                        y_first_ck, sq_k = res_k
                    else:
                        sq_k = res_k
                sq_acc = sq_acc + sq_k
            sq_out = scale_val * sq_acc
            if return_first_y:
                assert y_first_ck is not None
                return y_first_ck, sq_out
            return sq_out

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
                y_rep, jvp_rep = self._run_fwad_call(
                    lambda z_d: live_rep(z_d, k_eff * batch_mult),
                    x_rep,
                    u_rep,
                    critic_module=critic_module,
                    use_attn_mode=False,
                )
                j2d = _format_logits_2d(jvp_rep.float(), k_eff * b_p)
                sq_out = scale_val * j2d.square().mean(dim=-1).reshape(k_eff, b_p).sum(dim=0)
                if return_first_y:
                    return _format_logits_2d(y_rep[:b_p], b_p), sq_out
                return sq_out

            sq_acc = x_det.new_zeros((b_p,), dtype=torch.float32)
            y_first_s: Optional[torch.Tensor] = None
            for u_k in probes:
                u_in = (
                    u_k.to(dtype=in_dtype, memory_format=torch.channels_last)
                    if is_cl
                    else u_k.to(dtype=in_dtype)
                )
                use_attn_mode = self._should_use_fwad_attn_mode(critic_module)
                y_k, jvp = self._run_fwad_call(
                    (lambda z_d: live_rep(z_d, batch_mult))
                    if (batch_mult > 1 and live_rep is not None)
                    else live,
                    x_in,
                    u_in,
                    critic_module=critic_module,
                    use_attn_mode=use_attn_mode,
                )
                if return_first_y and y_first_s is None:
                    y_first_s = _format_logits_2d(y_k, b_p)
                j2d = _format_logits_2d(jvp.float(), b_p)
                sq_acc = sq_acc + j2d.square().mean(dim=-1)
            sq_out = scale_val * sq_acc
            if return_first_y:
                assert y_first_s is not None
                return y_first_s, sq_out
            return sq_out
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
            init_flag = bool(_read_rec_host_attr(rec, "_margin_initialized_val", "margin_initialized", False))
            is_init = torch.full((), init_flag, device=dev, dtype=torch.bool)
        m_t = getattr(rec, "_ema_margin_t", None)
        if m_t is not None and m_t.device == dev:
            m_val = m_t.detach().double()
        else:
            if m_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            m_val = torch.full(
                (),
                float(_read_rec_host_attr(rec, "_ema_margin_val", "ema_margin", 0.0)),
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

    def _add_small_b_cond_carrier_gauge(
        self,
        gauge_pen: torch.Tensor,
        d_r_2d: torch.Tensor,
        d_f_2d: torch.Tensor,
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        *,
        is_conditioned: bool,
        has_batchnorm: bool,
        live_mix: Optional[Callable[[torch.Tensor], torch.Tensor]],
    ) -> torch.Tensor:
        """Small-B spatial conditioned Charbonnier carrier-baseline & carrier-chord gauge (0 syncs, 0 RNG, 0 state).

        Eliminates the unconstrained carrier offset nullspace ``g(c)`` of wide spatial conditioned non-BN critics
        trained on tiny ``B < 8`` batches (e.g. ``B = 2``), while staying strictly ``0.00e+00`` on all ``B >= 8``
        tasks, unconditioned tasks, BN critics, and MLPs (``_critic_spatial_cap == 0``).
        """
        if self.gamma_gauge <= 0.0 or (not is_conditioned) or has_batchnorm:
            return gauge_pen
        rec = self.record
        sp_cap = float(getattr(rec, "_critic_spatial_cap", 0.0))
        b_est = int(d_r_2d.shape[0])
        if (
            sp_cap <= 0.0
            or (not getattr(rec, "t1c_cond_initialized", False))
            or b_est <= 1
            or b_est >= 8
            or d_r_2d.shape != d_f_2d.shape
        ):
            return gauge_pen
        g_sb = sp_cap * _smoothstep01((8.0 - float(b_est)) / 6.0)
        if g_sb <= 0.0:
            return gauge_pen
        eps = 1e-4
        dr = d_r_2d.float()
        df = d_f_2d.float()
        mid = 0.5 * (dr + df)
        w = (torch.relu(dr * df) / (mid.square() + 1e-12)).clamp_max(1.0).detach()
        charb_mid = (mid.square() + eps * eps).sqrt() - eps
        out = gauge_pen + (0.30 * g_sb) * (w * charb_mid).mean()
        if (
            live_mix is not None
            and x_real.shape == x_fake.shape
            and int(x_real.shape[0]) == b_est
        ):
            abs_m = self._device_abs_ema_margin(d_r_2d.device)
            u_eq = ((0.50 - abs_m) * (1.0 / 0.35)).clamp(0.0, 1.0)
            g_eq = (u_eq * u_eq * (3.0 - 2.0 * u_eq)).to(dtype=torch.float32).detach()
            xm = 0.5 * (x_real.detach() + x_fake.detach())
            x_mix = (1.0 / 3.0) * xm + (2.0 / 3.0) * xm.roll(1, dims=0)
            was_in_pen = bool(getattr(rec, "_in_penalty", False))
            rec._in_penalty = True
            try:
                d_mix_raw = live_mix(x_mix)
            finally:
                rec._in_penalty = was_in_pen
            d_mix = _format_logits_2d(d_mix_raw, b_est).float()
            charb_mix = (d_mix.square() + eps * eps).sqrt() - eps
            out = out + ((0.70 * g_sb) * g_eq) * charb_mix.mean()
        return out

    def _device_pre_update_scalars(
        self, dev: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync read of ``(ema_grad_sq, grad_sq_init_bool, p_mem, ema_push_res)`` on ``dev``."""
        rec = self.record
        gs_t = getattr(rec, "_ema_grad_sq_t", None)
        if gs_t is not None and gs_t.device == dev:
            gs = gs_t.detach().double().clamp_min(0.0)
        else:
            if gs_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            gs = torch.full(
                (),
                max(0.0, float(_read_rec_host_attr(rec, "_ema_grad_sq_val", "ema_grad_sq", 0.0))),
                device=dev,
                dtype=torch.float64,
            )
        gi_t = getattr(rec, "_grad_sq_init_t", None)
        if gi_t is not None and gi_t.device == dev:
            gi = gi_t > 0.5
        else:
            if gi_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            gi = torch.full(
                (),
                bool(_read_rec_host_attr(rec, "_grad_sq_initialized_val", "grad_sq_initialized", False)),
                device=dev,
                dtype=torch.bool,
            )
        pm_t = getattr(rec, "_p_mem_t", None)
        if pm_t is not None and pm_t.device == dev:
            pm = pm_t.detach().double()
        else:
            if pm_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            pm = torch.full(
                (),
                float(_read_rec_host_attr(rec, "_p_mem_val", "p_mem", 0.0)),
                device=dev,
                dtype=torch.float64,
            )
        pr_t = getattr(rec, "_ema_push_res_t", None)
        if pr_t is not None and pr_t.device == dev:
            pr = pr_t.detach().double()
        else:
            if pr_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            pr = torch.full(
                (),
                float(_read_rec_host_attr(rec, "_ema_push_res_val", "ema_push_res", 1.0)),
                device=dev,
                dtype=torch.float64,
            )
        return gs, gi, pm, pr

    def _should_bypass_chord_sinkhorn(
        self,
        *,
        grad_init_pre: bool,
        r_bar_pre: float,
        ema_pr_pre: Optional[float],
    ) -> bool:
        """Deadband chord-Sinkhorn bypass when pre-update ``r_bar < 0.78*kappa`` and ``ema_push_res < 0.30``."""
        if not self.h5_amort or not grad_init_pre or self.kappa <= 0.0:
            return False
        if not (r_bar_pre < 0.78 * self.kappa):
            return False
        rec = self.record
        if ema_pr_pre is not None:
            return bool(math.isfinite(ema_pr_pre) and ema_pr_pre < 0.30)
        has_pr_dirty = (
            rec._has_dirty_ema6(4)
            if hasattr(rec, "_has_dirty_ema6")
            else (getattr(rec, "_ema_push_res_t", None) is not None)
        )
        if not has_pr_dirty:
            pr_v = float(_read_rec_host_attr(rec, "_ema_push_res_val", "ema_push_res", 1.0))
            return bool(math.isfinite(pr_v) and pr_v < 0.30)
        # Mathematically guaranteed pr_new >= 0.92 * prev_pr > 0.30 whenever prev_pr > 0.33 and step > 0 (0 syncs).
        if int(getattr(rec, "observed_steps", 0)) > 0:
            prev_pr = float(getattr(rec, "_ema_push_res_val", 1.0))
            if math.isfinite(prev_pr) and prev_pr >= 0.30:
                return False
        if hasattr(rec, "_flush_ema_scalars"):
            rec._flush_ema_scalars()
        pr_exact = float(getattr(rec, "ema_push_res", 1.0))
        return bool(math.isfinite(pr_exact) and pr_exact < 0.30)

    def _use_highd_span_norm(
        self,
        x_real: torch.Tensor,
        critic_module: Optional[nn.Module] = None,
    ) -> bool:
        """True iff high-D (``dim > 16``) non-image critic contains attention/Transformer ops.

        Attention/Transformer critics exhibit softmax scale sensitivity on high-radius sequences
        (e.g. HR ``R_data ~ 21..23`` vs UR ``R_data ~ 1``), requiring span-normalized slope
        ``(R_data / _HIGHD_SPAN_KAPPA) * ||grad_x D||`` and Zero-Jensen Linear EBI; non-attention
        MLPs (plain, BatchNorm, LayerNorm, and Branch-RMSNorm/ResBN residual MLPs/Conv1x1) retain
        ``unified_v21``'s unscaled slope regime and Partition-of-Unity kink.
        """
        if _has_spatial_dims(x_real):
            return False
        dim_v = int(x_real[0].numel()) if (x_real.ndim >= 2 and int(x_real.shape[0]) > 0) else 0
        if dim_v <= 16:
            return False
        rec = self.record
        if bool(getattr(rec, "_critic_has_attention", False)):
            return True
        if critic_module is not None and self._has_attention_ops(critic_module):
            return True
        return False

    def _highd_span_scale_sq_tensor(
        self,
        x_real: torch.Tensor,
        coord_var: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact translation/rotation/2D-3D-layout-invariant ``(R_data / _HIGHD_SPAN_KAPPA)^2`` (0 syncs)."""
        dev = x_real.device
        b_r = int(x_real.shape[0]) if x_real.ndim >= 1 else 0
        dim_v = int(x_real[0].numel()) if (x_real.ndim >= 2 and b_r > 0) else 1
        if coord_var is not None:
            cv = coord_var.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        elif b_r >= 2:
            cv = x_real.detach().double().reshape(b_r, -1).var(dim=0, unbiased=False).mean().clamp_min(0.0)
        else:
            ds_t = getattr(self.record, "_ema_data_scale_t", None)
            if ds_t is not None and ds_t.device == dev:
                ds_d = ds_t.detach().double().clamp_min(0.0)
            else:
                ds_d = x_real.new_full(
                    (),
                    float(_read_rec_host_attr(self.record, "_ema_data_scale_val", "ema_data_scale", 0.0)),
                    dtype=torch.float64,
                ).clamp_min(0.0)
            cv = (ds_d * ds_d) / float(max(1, dim_v))
        r_data_sq = float(max(1, dim_v)) * cv
        inv_k2 = 1.0 / (_HIGHD_SPAN_KAPPA * _HIGHD_SPAN_KAPPA)
        one64 = cv.new_ones(())
        scale_sq = torch.where(torch.isfinite(r_data_sq) & (r_data_sq > 1e-36), r_data_sq * inv_k2, one64)
        return scale_sq, cv

    def _highd_can_signal_exempt_host(self, *, span_norm: bool = False) -> bool:
        """Fast 0-sync host pre-check for pure floor regime (``lam_cap == 0`` & ``p_mem < 0.15``)."""
        if not self.h2_hill or self.lambda_floor <= 0.0:
            return False
        rec = self.record
        # 3G-M1 + 3I-2 (Law 2.4): Non-BN per-sample-norm critics (GN/LN/IN, including narrow GN+ViT) require
        # full-ray fwAD R1 + Stage-2 cov_floor along x_train - x_fake; exempting q1 breaks derivative parity & r_v.
        if getattr(rec, "_critic_has_per_sample_norm", False) and (not getattr(rec, "_critic_has_batchnorm", False)):
            return False
        if not span_norm:
            has_gs_t = (getattr(rec, "_grad_sq_init_t", None) is not None) or (getattr(rec, "_ema_grad_sq_t", None) is not None)
            grad_init_host = bool(_read_rec_host_attr(rec, "_grad_sq_initialized_val", "grad_sq_initialized", False))
            if grad_init_host:
                r_bar = math.sqrt(max(0.0, float(_read_rec_host_attr(rec, "_ema_grad_sq_val", "ema_grad_sq", 0.0))))
                if not has_gs_t:
                    if r_bar > 0.85 * self.kappa:
                        return False
                elif int(getattr(rec, "observed_steps", 0)) > 0 and r_bar > 1.06 * self.kappa:
                    # Even with alpha_ema=0.35 and 0 next obs, sqrt(0.65)*1.06 = 0.8546 > 0.85 (guaranteed lam_cap > 0, 0 syncs).
                    return False
        has_pm_dirty = (
            rec._has_dirty_ema6(2)
            if hasattr(rec, "_has_dirty_ema6")
            else (getattr(rec, "_p_mem_t", None) is not None)
        )
        if not has_pm_dirty:
            if float(_read_rec_host_attr(rec, "_p_mem_val", "p_mem", 0.0)) >= 0.15:
                return False
        elif float(getattr(rec, "_p_mem_val", 0.0)) > 0.20:
            return False
        return True

    def _step_h5_amort_gate(
        self,
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        cond_sig: Tuple[Any, ...],
        allow_live_reuse: bool,
        allow_gauge_reuse: Optional[bool] = None,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[bool, float, bool, float, Optional[float]]:
        """Clock-free arc-length & headroom-gated H5 fwAD amortization decision (0 syncs on guaranteed fire)."""
        rec = self.record
        grad_init_host = bool(_read_rec_host_attr(rec, "_grad_sq_initialized_val", "grad_sq_initialized", False))
        r_bar_host = math.sqrt(max(0.0, float(_read_rec_host_attr(rec, "_ema_grad_sq_val", "ema_grad_sq", 0.0))))
        # 3F-M1 + 3I-2: Prevent H5 fwAD/cov_floor skipping on non-BN per-sample-norm critics (GN/LN/IN,
        # including narrow GN+ViT), eliminating memorization sawtooth & probe cos_ror drops while keeping BN/NoNorm/MLP fast.
        psn_non_bn = bool(
            getattr(rec, "_critic_has_per_sample_norm", False)
            and (not getattr(rec, "_critic_has_batchnorm", False))
        )
        use_span_h5 = self._use_highd_span_norm(x_real, critic_module)
        if not self.h5_amort or self.lazy_k > 1 or psn_non_bn:
            if getattr(rec, "_ema_grad_sq_t", None) is not None or getattr(rec, "_grad_sq_init_t", None) is not None:
                grad_init_host = bool(getattr(rec, "grad_sq_initialized", False))
                r_bar_host = math.sqrt(max(0.0, float(getattr(rec, "ema_grad_sq", 0.0))))
            if use_span_h5 and grad_init_host:
                span_sc_sq_e, _ = self._highd_span_scale_sq_tensor(x_real)
                r_bar_host = r_bar_host * math.sqrt(max(1e-36, float(span_sc_sq_e.item())))
            return True, 1.0, grad_init_host, r_bar_host, None

        raw_d_eff = getattr(rec, "d_couple_f", None)
        if (
            isinstance(raw_d_eff, (int, float))
            and not isinstance(raw_d_eff, bool)
            and math.isfinite(raw_d_eff)
            and float(raw_d_eff) > 0.0
        ):
            d_eff_scale = float(raw_d_eff)
        else:
            step_sc = float(getattr(rec, "_step_scale", 1.0))
            d_eff_scale = step_sc if (math.isfinite(step_sc) and step_sc > 0.0) else 1.0

        acc_new = float(getattr(rec, "d_action_acc", 4.0)) + d_eff_scale
        cnt_new = float(getattr(rec, "d_amort_count", 0.0)) + 1.0

        has_gs_t = (getattr(rec, "_ema_grad_sq_t", None) is not None) or (getattr(rec, "_grad_sq_init_t", None) is not None)
        if hasattr(rec, "_has_dirty_ema6"):
            has_pr_t = rec._has_dirty_ema6(4)
            has_pm_t = rec._has_dirty_ema6(2)
        else:
            has_pr_t = getattr(rec, "_ema_push_res_t", None) is not None
            has_pm_t = getattr(rec, "_p_mem_t", None) is not None
        prev_pr_host = float(_read_rec_host_attr(rec, "_ema_push_res_val", "ema_push_res", 1.0))
        prev_pm_host = float(_read_rec_host_attr(rec, "_p_mem_val", "p_mem", 0.0))
        ext_shock = float(getattr(rec, "shock_gate", 0.0)) > 0.0
        step_tag = int(getattr(rec, "observed_steps", 0))

        dim_h5 = max(1, int(x_real[0].numel())) if int(x_real.shape[0]) > 0 else 1
        is_highd_non_img = use_span_h5
        # 3E-D1: Gate mid-band [0.55, 0.82)*kappa H5 skip strictly on high-D spatial tasks (dim > 16)
        # so low-D tasks keep the tight 0.55*kappa floor while spatial DCGAN retains full 62% H5 skip.
        is_spatial_h5 = dim_h5 > 16
        r_hi_mult = 0.82 if is_spatial_h5 else 0.55

        pr_high = (
            ((not has_pr_t) and prev_pr_host >= 0.25)
            or (has_pr_t and step_tag > 0 and math.isfinite(prev_pr_host) and prev_pr_host >= 0.25)
        )
        pm_high = (
            ((not has_pm_t) and prev_pm_host >= 0.15)
            or (has_pm_t and math.isfinite(prev_pm_host) and prev_pm_host >= 0.15)
        )
        pm_floor_hi = (
            ((not has_pm_t) and prev_pm_host >= 0.05)
            or (has_pm_t and step_tag > 0 and math.isfinite(prev_pm_host) and prev_pm_host >= 0.05)
        )
        r_floor_hi = (not is_highd_non_img) and (
            ((not has_gs_t) and r_bar_host >= r_hi_mult * self.kappa)
            or (has_gs_t and step_tag > 0 and math.isfinite(r_bar_host) and r_bar_host >= r_hi_mult * self.kappa)
        )
        r_mid_hi = bool(
            (not is_highd_non_img)
            and is_spatial_h5
            and (
                ((not has_gs_t) and r_bar_host >= 0.55 * self.kappa)
                or (has_gs_t and step_tag > 0 and math.isfinite(r_bar_host) and r_bar_host >= 0.55 * self.kappa)
            )
        )
        guaranteed_fire = bool(
            acc_new >= 4.0
            or cnt_new >= 4.0
            or ext_shock
            or (self.kappa <= 0.0 and acc_new >= 1.0)
            or ((not has_gs_t) and (not grad_init_host))
            or ((not is_highd_non_img) and (not has_gs_t) and r_bar_host >= r_hi_mult * self.kappa and acc_new >= 1.0)
            or (acc_new >= 2.05 and pr_high)
            or (acc_new >= 1.75 and pr_high and r_mid_hi)
            or (acc_new >= 1.0 and pr_high and (r_floor_hi or pm_floor_hi))
            or (acc_new >= 1.0 and pm_high)
        )
        if guaranteed_fire:
            # F5 zero-sync guaranteed_fire: use cached host EMAs without forcing a D2H flush
            # (r_bar_host only gates optional chord-Sinkhorn bypass; opt_d flushes all EMAs in its norm sync).
            ema_pr_exact: Optional[float] = prev_pr_host if not has_pr_t else None
            r_bar_ret = r_bar_host
            if is_highd_non_img and grad_init_host:
                span_sc_sq_g, _ = self._highd_span_scale_sq_tensor(x_real)
                r_bar_ret = r_bar_host * math.sqrt(max(1e-36, float(span_sc_sq_g.item())))
            rec.d_action_acc = 0.0
            rec.d_amort_count = 0.0
            return True, max(1.0, cnt_new), grad_init_host, r_bar_ret, ema_pr_exact

        # Candidate for H5 skip: flush all pending EMA scalars in one packed sync.
        if hasattr(rec, "_flush_ema_scalars"):
            rec._flush_ema_scalars()
        grad_init = bool(getattr(rec, "grad_sq_initialized", False))
        r_bar_raw = math.sqrt(max(0.0, float(getattr(rec, "ema_grad_sq", 0.0))))
        if is_highd_non_img:
            span_sc_sq_h, _ = self._highd_span_scale_sq_tensor(x_real)
            r_bar = r_bar_raw * math.sqrt(max(1e-36, float(span_sc_sq_h.item())))
        else:
            r_bar = r_bar_raw
        p_mem = float(getattr(rec, "p_mem", 0.0))
        ema_pr = float(getattr(rec, "ema_push_res", 1.0))
        ema_m_val = float(getattr(rec, "ema_margin", 0.0))
        m_jump = float(getattr(rec, "_step_margin_jump_val", 0.0))
        m_cur_val: Optional[float] = getattr(rec, "_step_margin_cur_val", None)
        can_reuse_chk = allow_live_reuse if allow_gauge_reuse is None else bool(allow_gauge_reuse)
        if (
            not getattr(rec, "_step_margin_observed", False)
            and can_reuse_chk
            and bool(getattr(rec, "margin_initialized", False))
        ):
            hit_r_chk = self._lookup_live_endpoint(x_real, cond_sig)
            hit_f_chk = (
                self._lookup_live_endpoint(
                    x_fake, cond_sig, exclude_out=hit_r_chk[1] if hit_r_chk is not None else None
                )
                if hit_r_chk is not None
                else None
            )
            if hit_r_chk is not None and hit_f_chk is not None:
                m_cur_val = float((hit_r_chk[1].detach().float().mean() - hit_f_chk[1].detach().float().mean()).item())
                if math.isfinite(m_cur_val):
                    # C5: Sigmoid-gauge tanh jump 4*|tanh(m/4) - tanh(m_bar/4)| (identical to |m - m_bar| near 0, bounded in saturation).
                    m_jump = 4.0 * abs(
                        math.tanh(m_cur_val * 0.25) - math.tanh(ema_m_val * 0.25)
                    )
        sc_shock = bool(getattr(rec, "_step_scale_shock_val", False)) or ext_shock

        # D1 (safety-audited): clock-free m_jump relaxation strictly in deep same-sign saturation with flat critic:
        deep_sat_relax = bool(
            grad_init
            and self.kappa > 0.0
            and r_bar < 0.35 * float(self.kappa)
            and m_cur_val is not None
            and math.isfinite(m_cur_val)
            and math.isfinite(ema_m_val)
            and abs(ema_m_val) > 2.0
            and (ema_m_val * m_cur_val > 0.0)
        )
        m_jump_eff = 0.0 if deep_sat_relax else m_jump

        if not grad_init or self.kappa <= 0.0:
            h_lip = 0.0
        else:
            k_eff = float(self.kappa)
            h_lip_on = (
                _smoothstep01((0.75 * k_eff - r_bar) / max(0.20 * k_eff, 1e-12))
                * _smoothstep01((0.15 - p_mem) / 0.10)
                * _smoothstep01((0.25 - ema_pr) / 0.15)
            )
            # R3 #4 + 3E-D1: Safe off-manifold H5 headroom floor (<0.55*k: max 2-skip/1-fire) +
            # spatial-only (dim > 16) mid-band cap ([0.55, 0.82)*k: h_lip_mid <= 0.25 -> strict max 1-skip/1-fire):
            if m_jump_eff <= 0.35:
                pm_gate_fl = _smoothstep01((0.05 - p_mem) / 0.05)
                h_lip_floor = (
                    0.35
                    * _smoothstep01((0.55 * k_eff - r_bar) / max(0.15 * k_eff, 1e-12))
                    * pm_gate_fl
                )
                h_lip_mid = (
                    0.25
                    * _smoothstep01((0.82 * k_eff - r_bar) / max(0.15 * k_eff, 1e-12))
                    * pm_gate_fl
                    if is_spatial_h5
                    else 0.0
                )
            else:
                h_lip_floor = 0.0
                h_lip_mid = 0.0
            # Variance-matched H5 cadence for B < 8 (exact 1.0 for all B >= 8):
            # H5-amortized R1/C2 step variance scales as w_acc^2 / B; clamping skips smoothly to 0 as B -> 2
            # prevents 4x penalty shocks on tiny batches while staying 0.00e+00 bit-exact for all B >= 8.
            b_h5 = max(2.0, float(getattr(rec, "_ema_batch_size", 64.0)))
            h_lip = max(h_lip_on, h_lip_floor, h_lip_mid) * _smoothstep01((b_h5 - 2.0) / 6.0)
        should_fire = bool(
            (not grad_init)
            or (acc_new >= (1.0 + 3.0 * h_lip))
            or (cnt_new >= 4.0)
            or (m_jump_eff > 0.50)
            or sc_shock
        )
        if should_fire:
            rec.d_action_acc = 0.0
            rec.d_amort_count = 0.0
            return True, max(1.0, cnt_new), grad_init, r_bar, ema_pr
        rec.d_action_acc = acc_new
        rec.d_amort_count = cnt_new
        return False, 0.0, grad_init, r_bar, ema_pr

    def _compute_nondegen_lam_up(
        self,
        s_ref: torch.Tensor,
        s_det: torch.Tensor,
        was_init: torch.Tensor,
        fin_s: torch.Tensor,
        coord_var: torch.Tensor,
        *,
        is_vector: bool = False,
    ) -> torch.Tensor:
        """Causal, degree-0 scale-invariant, pointwise-bounded non-degeneracy critic-slope floor (0 host syncs)."""
        rec = self.record
        dev = s_det.device
        ema6_nd = getattr(rec, "_ema6_t", None)
        if ema6_nd is not None and ema6_nd.device == dev:
            pm_nd = ema6_nd.double()[2]
        else:
            pm_t_nd = getattr(rec, "_p_mem_t", None)
            pm_nd = (
                pm_t_nd
                if (pm_t_nd is not None and pm_t_nd.device == dev)
                else s_det.new_full((), float(_read_rec_host_attr(rec, "_p_mem_val", "p_mem", 0.0)))
            )
        z64_nd = s_det.new_zeros(())
        var_nd = coord_var.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
        b_est = max(2.0, float(getattr(rec, "_ema_batch_size", 64.0)))
        sp_cap_nd = float(getattr(rec, "_critic_spatial_cap", 0.0))
        lip_hi_base = _NONDEGEN_LIP_HI_VEC if is_vector else _NONDEGEN_LIP_HI
        lip_w_base = _NONDEGEN_LIP_WIDTH_VEC if is_vector else _NONDEGEN_LIP_WIDTH
        e_cap_base = _NONDEGEN_E_CAP_VEC if is_vector else _NONDEGEN_E_CAP
        if sp_cap_nd > 0.0 and b_est < 8.0:
            u_sb_nd = sp_cap_nd * _smoothstep01((8.0 - b_est) / 6.0)
            lip_hi_eff = lip_hi_base + 0.0065 * u_sb_nd
            lip_w_eff = lip_w_base + 0.0022 * u_sb_nd
            e_cap_eff = e_cap_base + 0.0010 * u_sb_nd
        else:
            lip_hi_eff = lip_hi_base
            lip_w_eff = lip_w_base
            e_cap_eff = e_cap_base
        var_unb = var_nd * (b_est / (b_est - 1.0))
        lip_unb = (s_ref.clamp_min(0.0) * var_unb).sqrt()
        u_low = ((lip_hi_eff - lip_unb) * (1.0 / lip_w_eff)).clamp(0.0, 1.0)
        g_low = torch.where(torch.isfinite(lip_unb), u_low * u_low * (3.0 - 2.0 * u_low), z64_nd)
        u_nm = ((pm_nd - _NONDEGEN_PMEM_LO) * (1.0 / _NONDEGEN_PMEM_WIDTH)).clamp(0.0, 1.0)
        g_nomem = torch.where(torch.isfinite(pm_nd), 1.0 - u_nm * u_nm * (3.0 - 2.0 * u_nm), z64_nd)
        denom_up = torch.maximum(s_ref.clamp_min(0.0), s_det).clamp_min(1e-38)
        raw_up = e_cap_eff * g_low * g_nomem / denom_up
        return torch.where(was_init & (s_ref > 1e-38) & fin_s & torch.isfinite(raw_up), raw_up, z64_nd)

    def _compute_zero_jensen_hill_lambda(
        self,
        s_batch: torch.Tensor,
        *,
        img_floor: float,
        coord_var: Optional[torch.Tensor] = None,
        alpha_ema: float = 0.35,
        has_batchnorm: bool = False,
        is_conditioned: bool = False,
        w_acc: float = 1.0,
        s_obs_override: Optional[torch.Tensor] = None,
        seed_on_uninit: Optional[bool] = None,
        dim_data: int = 0,
        enable_cov_floor: bool = False,
        span_scale_sq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Strictly causal, zero-Jensen Anticipatory C^1 Hill-Cap ``lam_eff`` (0 host syncs).

        Evaluates ``lam_eff`` strictly from pre-update ``ema_grad_sq`` so it is statistically
        independent of the current stochastic probe direction ``u``:
        - Exact zero-Jensen linearity wrt current batch probe (unbiased RoR gradient, cosine -> 1.0).
        - Exact zero cap below ``0.85 * kappa`` (preserves D-09 floor & negative control cleanly).
        - Smooth ``C^1`` anticipatory Hill ramp ``e^2 / (e^2 + w^2)`` (``w = 0.30 * kappa``)
          eliminating delayed-feedback phase-lag overshoot across the Lipschitz boundary.
        - Exact degree-0 scale-, translation-, rotation-, and layout-equivariant whitened-span
          normalization on high-D non-image critics (``span_scale_sq = (R_data / _HIGHD_SPAN_KAPPA)^2``)
          while keeping ``dim <= 16`` and 4D image tensors bit-identical to ``unified_v21``.
        - Updates ``record._ema_grad_sq_t`` AFTER computing ``lam_eff`` via symmetric unbiased EMA.
        """
        del dim_data
        dev = s_batch.device
        s_det = (s_obs_override if s_obs_override is not None else s_batch).detach().double().clamp_min(0.0)
        fin_s = torch.isfinite(s_det)
        rec = self.record

        prev_t = getattr(rec, "_ema_grad_sq_t", None)
        if prev_t is not None and prev_t.device == dev:
            prev_s = prev_t
        else:
            if prev_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            prev_s = s_det.new_full((), float(_read_rec_host_attr(rec, "_ema_grad_sq_val", "ema_grad_sq", 0.0)))

        init_t = getattr(rec, "_grad_sq_init_t", None)
        if init_t is not None and init_t.device == dev:
            prev_init = init_t
        else:
            if init_t is not None and hasattr(rec, "_flush_ema_scalars"):
                rec._flush_ema_scalars()
            init_flag = bool(_read_rec_host_attr(rec, "_grad_sq_initialized_val", "grad_sq_initialized", False))
            prev_init = s_det.new_full((), 1.0 if init_flag else 0.0)

        was_init = prev_init > 0.5
        use_seed = (img_floor <= 0.0) if seed_on_uninit is None else bool(seed_on_uninit)
        if not use_seed:
            s_ref = torch.where(was_init, prev_s.clamp_min(0.0), s_det.new_zeros(()))
        else:
            s_ref = torch.where(was_init, prev_s.clamp_min(0.0), torch.where(fin_s, s_det, s_det.new_zeros(())))

        k_eff = float(self.kappa)
        onset = 0.85 * k_eff
        half_w = max(0.30 * k_eff, 1e-6)
        if span_scale_sq is not None:
            sc_sq = span_scale_sq.detach().to(device=dev, dtype=torch.float64).clamp_min(1e-36)
            r_bar = (s_ref.clamp_min(0.0) * sc_sq).sqrt()
            excess = torch.relu(r_bar - onset)
            ex2 = excess * excess
            lam_cap_total = (ex2 / (ex2 + half_w * half_w)) * sc_sq
        else:
            r_bar = s_ref.clamp_min(0.0).sqrt()
            excess = torch.relu(r_bar - onset)
            ex2 = excess * excess
            lam_cap_total = ex2 / (ex2 + half_w * half_w)

        var_d_opt: Optional[torch.Tensor] = (
            coord_var.detach().to(device=dev, dtype=torch.float64).clamp_min(0.0)
            if coord_var is not None
            else None
        )

        spatial_cap = float(getattr(rec, "_critic_spatial_cap", 0.0))
        cov_r1_floor = float(_COV_R1_FLOOR_BN if has_batchnorm else _COV_R1_FLOOR)
        narrow_cond_sp = bool(
            (not has_batchnorm)
            and is_conditioned
            and spatial_cap == 0.0
            and bool(getattr(rec, "_critic_has_per_sample_norm", False))
        )
        if (img_floor > 0.0 or enable_cov_floor) and cov_r1_floor > 0.0 and (spatial_cap > 0.0 or narrow_cond_sp) and var_d_opt is not None:
            ema6 = getattr(rec, "_ema6_t", None)
            if ema6 is not None and ema6.device == dev:
                ema6_d = ema6.double()
                m_val, pm_val, pr_val, m_init_f = ema6_d[0], ema6_d[2], ema6_d[4], ema6_d[5]
                m_init = m_init_f > 0.5
            else:
                pr_t = getattr(rec, "_ema_push_res_t", None)
                pr_val = (
                    pr_t
                    if (pr_t is not None and pr_t.device == dev)
                    else s_det.new_full((), float(_read_rec_host_attr(rec, "_ema_push_res_val", "ema_push_res", 1.0)))
                )
                pm_t = getattr(rec, "_p_mem_t", None)
                pm_val = (
                    pm_t
                    if (pm_t is not None and pm_t.device == dev)
                    else s_det.new_full((), float(_read_rec_host_attr(rec, "_p_mem_val", "p_mem", 0.0)))
                )
                m_init_t = getattr(rec, "_margin_init_t", None)
                if m_init_t is not None and m_init_t.device == dev:
                    m_init = m_init_t > 0.5
                else:
                    m_init_flag = bool(_read_rec_host_attr(rec, "_margin_initialized_val", "margin_initialized", False))
                    m_init = s_det.new_full((), 1.0 if m_init_flag else 0.0) > 0.5
                m_t = getattr(rec, "_ema_margin_t", None)
                m_val = (
                    m_t
                    if (m_t is not None and m_t.device == dev)
                    else s_det.new_full((), float(_read_rec_host_attr(rec, "_ema_margin_val", "ema_margin", 0.0)))
                )
            var_d = var_d_opt
            s_cap_ref = torch.where(was_init, s_ref, torch.where(fin_s, s_det, s_det.new_zeros(())))
            lip_coord = (s_cap_ref.clamp_min(0.0) * var_d).sqrt()
            # 3D-M2 + D3: Restore 8e1c5aed8 has_batchnorm-gated Stage-2 Covariant R1 in one packed [4] smoothstep:
            mul4, add4, z64_cov = _get_cov_r1_ss_consts(has_batchnorm, dev)
            g_in = torch.stack((pr_val, pm_val, m_val, lip_coord)) * mul4 + add4
            g_u = g_in.clamp(0.0, 1.0)
            fin4 = torch.isfinite(g_in)
            g_ss = torch.where(fin4, g_u * g_u * (3.0 - 2.0 * g_u), z64_cov)
            g_onman, g_stage2, g_m_raw, g_lip = g_ss.unbind(0)
            if has_batchnorm:
                cov_energy_cap = float(_COV_R1_ENERGY_CAP_BN)
                g_margin = torch.where(m_init, g_m_raw, z64_cov)
            else:
                cov_energy_cap = float(_COV_R1_ENERGY_CAP)
                g_margin = torch.where(m_init & fin4[2], 1.0 - g_m_raw, z64_cov)
            # Modest Stage-2 compensation when conditional D(x, c) runs without Stage-1 ETC (0.00e+00 on uncond controls);
            # gentle higher-slope-floored Stage-2 Cov-R1 on narrow conditioned non-BN spatial critics (0.00e+00 on uncond/wide/MLP/BN);
            # smooth sqrt(B/8) small-B Cov-R1 scaling for uncond B < 8 so Cov-R1 never crushes slp -> 0.02 or triggers p_mem sawtooth.
            cond_no_etc_boost = 1.25 if (is_conditioned and (not bool(getattr(rec, "_etc_active", False)))) else 1.0
            if narrow_cond_sp:
                t_ln = ((lip_coord - 0.08) * (1.0 / 0.06)).clamp(0.0, 1.0)
                g_lip = torch.where(torch.isfinite(lip_coord), t_ln * t_ln * (3.0 - 2.0 * t_ln), z64_cov)
                cov_energy_cap_eff = cov_energy_cap * 0.25
                raw_cov = (cov_r1_floor * 0.20 * g_onman * g_stage2 * g_margin * g_lip) * var_d
            else:
                b_est_cov = float(getattr(rec, "_ema_batch_size", 64.0))
                if (not has_batchnorm) and (not is_conditioned) and 0.0 < b_est_cov < 8.0:
                    s_b_cov = math.sqrt(max(0.25, b_est_cov / 8.0))
                    u_sb_cov = _smoothstep01((8.0 - b_est_cov) / 6.0)
                    lip_lo_sb = _COV_R1_LIP_LO + 0.016 * u_sb_cov
                    lip_w_sb = _COV_R1_LIP_WIDTH + 0.0115 * u_sb_cov
                    t_l = ((lip_coord - lip_lo_sb) * (1.0 / lip_w_sb)).clamp(0.0, 1.0)
                    g_lip = torch.where(torch.isfinite(lip_coord), t_l * t_l * (3.0 - 2.0 * t_l), z64_cov)
                else:
                    s_b_cov = 1.0
                cov_energy_cap_eff = cov_energy_cap * cond_no_etc_boost * s_b_cov
                raw_cov = (cov_r1_floor * cond_no_etc_boost * s_b_cov * spatial_cap * g_onman * g_stage2 * g_margin * g_lip) * var_d
            cov_bounded = raw_cov / (1.0 + (raw_cov * s_cap_ref) * (1.0 / cov_energy_cap_eff))
            cov_floor = torch.where(torch.isfinite(var_d) & torch.isfinite(cov_bounded), cov_bounded, z64_cov)
            lam_acc = lam_cap_total + (float(img_floor) * float(w_acc) if img_floor > 0.0 else 0.0) + cov_floor
        elif img_floor > 0.0:
            lam_acc = lam_cap_total + float(img_floor) * float(w_acc)
        else:
            lam_acc = lam_cap_total

        if img_floor > 0.0 and is_conditioned and (not has_batchnorm) and var_d_opt is not None:
            lam_up = self._compute_nondegen_lam_up(s_ref, s_det, was_init, fin_s, var_d_opt)
            w_sum_nd = max(1e-12, float(self.real_weight + self.fake_weight))
            lam_eff = (lam_acc - lam_up * (float(w_acc) / w_sum_nd)).to(dtype=torch.float32).detach()
        else:
            lam_eff = lam_acc.to(dtype=torch.float32).detach()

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
        sq_floor_r: Optional[torch.Tensor] = None,
        sq_floor_f: Optional[torch.Tensor] = None,
        sq_outlier_r: Optional[torch.Tensor] = None,
        sq_outlier_f: Optional[torch.Tensor] = None,
        w_acc: float = 1.0,
        s_obs_extra: Optional[torch.Tensor] = None,
        seed_on_uninit: bool = True,
        reused_endpoints: bool = False,
        is_conditioned: bool = False,
        has_batchnorm: bool = False,
        critic_module: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        norm_r = (sq_r.clamp_min(0.0) + 1e-12).sqrt()
        norm_f = (sq_f.clamp_min(0.0) + 1e-12).sqrt()
        if self.h2_hill:
            if sq_c is not None:
                sq_cap_mean = self.real_weight * sq_r.mean() + self.fake_weight * (
                    (1.0 - self.chord_weight) * sq_f.mean() + self.chord_weight * sq_c.mean()
                )
            else:
                sq_cap_mean = self.real_weight * sq_r.mean() + self.fake_weight * sq_f.mean()
            w_sum = float(self.real_weight + self.fake_weight)
            use_span_norm = self._use_highd_span_norm(x_real, critic_module)
            if w_sum > 0.0:
                s_batch = sq_cap_mean / w_sum
                s_obs = s_batch.detach().double().clamp_min(0.0)
                if s_obs_extra is not None:
                    s_obs = s_obs + s_obs_extra.detach().to(device=s_obs.device, dtype=torch.float64).clamp_min(0.0)
                # Capture pre-update causal ema_grad_sq for non-degeneracy floor on high-D conditioned non-BN critics
                # (gated directly on is_conditioned & not has_batchnorm, independent of t1c_cond_initialized;
                # continuous-conditioned MLPs with t1c_cond_initialized or spatial_cap==0 retain v21 constants
                # 0.0155/0.0055/0.0010, reserving stronger _NONDEGEN_*_VEC strictly for non-continuous-fiber
                # wide/spatial vector critics):
                dim_v_pre = int(x_real[0].numel()) if (x_real.ndim >= 2 and int(x_real.shape[0]) > 0) else 1
                spatial_cap_v = float(getattr(self.record, "_critic_spatial_cap", 0.0))
                t1c_cond_init_v = bool(getattr(self.record, "t1c_cond_initialized", False))
                is_cond_vec = bool(
                    dim_v_pre > 16
                    and self.lambda_floor > 0.0
                    and is_conditioned
                    and (not has_batchnorm)
                )
                use_high_vec_nondegen = bool((not t1c_cond_init_v) and (spatial_cap_v > 0.0))
                want_vec_cov = bool(
                    dim_v_pre > 64
                    and self.lambda_floor > 0.0
                    and spatial_cap_v > 0.0
                )
                span_sc_sq_v: Optional[torch.Tensor] = None
                cv_v: Optional[torch.Tensor] = None
                if use_span_norm:
                    span_sc_sq_v, cv_v = self._highd_span_scale_sq_tensor(x_real)
                elif is_cond_vec or want_vec_cov:
                    b_rv = int(x_real.shape[0])
                    if b_rv >= 2:
                        cv_v = (
                            x_real.detach()
                            .float()
                            .reshape(b_rv, -1)
                            .var(dim=0, unbiased=False)
                            .mean()
                            .double()
                            .clamp_min(0.0)
                        )
                    else:
                        ds_v = float(getattr(self.record, "_ema_data_scale_val", 0.0))
                        cv_v = s_obs.new_full((), (ds_v * ds_v) / float(max(1, dim_v_pre)))
                lam_up_vec: Optional[torch.Tensor] = None
                if is_cond_vec and cv_v is not None:
                    dev_v = s_batch.device
                    prev_tv = getattr(self.record, "_ema_grad_sq_t", None)
                    s_ref_v = (
                        prev_tv.detach().double().clamp_min(0.0)
                        if (prev_tv is not None and prev_tv.device == dev_v)
                        else s_obs.new_full((), float(_read_rec_host_attr(self.record, "_ema_grad_sq_val", "ema_grad_sq", 0.0))).clamp_min(0.0)
                    )
                    init_tv = getattr(self.record, "_grad_sq_init_t", None)
                    was_init_v = (
                        (init_tv.detach().double() > 0.5)
                        if (init_tv is not None and init_tv.device == dev_v)
                        else s_obs.new_full((), 1.0 if bool(_read_rec_host_attr(self.record, "_grad_sq_initialized_val", "grad_sq_initialized", False)) else 0.0) > 0.5
                    )
                    lam_up_vec = self._compute_nondegen_lam_up(
                        s_ref_v, s_obs, was_init_v, torch.isfinite(s_obs), cv_v, is_vector=use_high_vec_nondegen
                    ).to(dtype=torch.float32).detach()
                lam_cap = self._compute_zero_jensen_hill_lambda(
                    s_batch,
                    img_floor=0.0,
                    coord_var=cv_v,
                    has_batchnorm=has_batchnorm,
                    is_conditioned=is_conditioned,
                    w_acc=w_acc,
                    s_obs_override=s_obs,
                    seed_on_uninit=seed_on_uninit,
                    dim_data=dim_v_pre,
                    enable_cov_floor=want_vec_cov,
                    span_scale_sq=span_sc_sq_v,
                )
                total = lam_cap * sq_cap_mean
            else:
                span_sc_sq_v = None
                lam_cap = x_real.new_zeros((), dtype=torch.float32)
                total = x_real.new_zeros((), dtype=torch.float32)
                lam_up_vec = None

            # Law 2.3 Zero-Jensen Linear EBI on span-normalized high-D attention critics (exact unbiased
            # RoR direction, scale-equivariant via span_scale_sq); retain exact v21 Partition-of-Unity
            # kink on dim <= 16 and non-attention MLPs/ResBN/Conv1d/Conv1x1 (clamping lam_cap to [0, 1]
            # so Stage-2 cov_floor > 1 on wide Conv1d(k>1) critics never makes w_out negative).
            if not use_span_norm:
                n_out_r = (sq_outlier_r.clamp_min(0.0) + 1e-12).sqrt() if sq_outlier_r is not None else norm_r
                n_out_f = (sq_outlier_f.clamp_min(0.0) + 1e-12).sqrt() if sq_outlier_f is not None else norm_f
                dim_v = int(x_real[0].numel()) if (x_real.ndim >= 2 and int(x_real.shape[0]) > 0) else 1
                lam_cap_w = lam_cap.clamp(0.0, 1.0)
                w_out = (
                    (1.0 - 0.80 * lam_cap_w).detach()
                    if dim_v <= 16
                    else (0.50 - 0.30 * lam_cap_w).detach()
                )
                b_out = max(float(eff_beta), 10.0)
                k_out = self.kappa
                out_r = w_out * F.softplus(n_out_r - k_out, beta=b_out).square().mean()
                out_f = w_out * F.softplus(n_out_f - k_out, beta=b_out).square().mean()
                if sq_c is not None:
                    norm_c = (sq_c.clamp_min(0.0) + 1e-12).sqrt()
                    out_c = w_out * F.softplus(norm_c - k_out, beta=b_out).square().mean()
                    total = total + self.real_weight * out_r + self.fake_weight * (
                        (1.0 - self.chord_weight) * out_f + self.chord_weight * out_c
                    )
                else:
                    total = total + self.real_weight * out_r + self.fake_weight * out_f

            if self.lambda_floor > 0.0:
                fl_r = sq_floor_r if sq_floor_r is not None else sq_r
                fl_f = sq_floor_f if sq_floor_f is not None else sq_f
                if use_span_norm and span_sc_sq_v is not None:
                    fl_mult = (self.lambda_floor * float(w_acc)) * span_sc_sq_v.to(dtype=sq_r.dtype).detach()
                else:
                    fl_mult = self.lambda_floor * float(w_acc)
                total = total + fl_mult * (
                    self.real_weight * fl_r.mean() + self.fake_weight * fl_f.mean()
                )
                if lam_up_vec is not None:
                    w_sum_v = max(1e-12, float(self.real_weight + self.fake_weight))
                    total = total - (lam_up_vec * (float(w_acc) / w_sum_v)) * sq_cap_mean
        else:
            cap_r = F.softplus(norm_r - self.kappa, beta=eff_beta).square().mean()
            cap_f = F.softplus(norm_f - self.kappa, beta=eff_beta).square().mean()
            if sq_c is not None:
                norm_c = (sq_c.clamp_min(0.0) + 1e-12).sqrt()
                cap_c = F.softplus(norm_c - self.kappa, beta=eff_beta).square().mean()
                total = self.real_weight * cap_r + self.fake_weight * (
                    (1.0 - self.chord_weight) * cap_f + self.chord_weight * cap_c
                )
            else:
                total = self.real_weight * cap_r + self.fake_weight * cap_f

            if self.lambda_floor > 0.0:
                total = total + (self.lambda_floor * float(w_acc)) * (
                    self.real_weight * sq_r.mean() + self.fake_weight * sq_f.mean()
                )
            if self.h5_amort:
                w_sum = float(self.real_weight + self.fake_weight)
                if w_sum > 0.0:
                    s_batch = (self.real_weight * sq_r.mean() + self.fake_weight * sq_f.mean()) / w_sum
                    self._compute_zero_jensen_hill_lambda(
                        s_batch,
                        img_floor=0.0,
                        coord_var=None,
                        w_acc=1.0,
                        seed_on_uninit=seed_on_uninit,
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
            "live_endpoints_reused": bool(reused_endpoints),
            "grad_mode": grad_mode,
            "fwad_skipped": False,
            "w_acc": float(w_acc),
        }

    def _finish_h5_skipped_step(
        self,
        live: Callable[[torch.Tensor], torch.Tensor],
        x_real: torch.Tensor,
        x_fake: torch.Tensor,
        *,
        coefficient: float,
        collect_stats: bool,
        cond_sig: Tuple[Any, ...],
        allow_live_reuse: bool,
        allow_gauge_reuse: Optional[bool] = None,
        has_batchnorm: bool,
        critic_module: Optional[nn.Module],
        is_image_tensor: bool,
        is_conditioned: bool = False,
        live_mix: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Execute an H5-amortized skipped step: exact FREE zero-mean logit gauge reusing live ``d_loss`` endpoints."""
        reused_endpoints = False
        can_reuse_gauge = allow_live_reuse if allow_gauge_reuse is None else bool(allow_gauge_reuse)
        try:
            hit_r = self._lookup_live_endpoint(x_real, cond_sig) if can_reuse_gauge else None
            hit_f = (
                self._lookup_live_endpoint(
                    x_fake,
                    cond_sig,
                    exclude_out=hit_r[1] if hit_r is not None else None,
                )
                if can_reuse_gauge
                else None
            )
            reused_endpoints = bool(hit_r is not None and hit_f is not None)
            s_therm = float(getattr(self.record, "_thermal_scale", 1.0))
            if self.gamma_gauge > 0.0:
                b_r, b_f = int(x_real.shape[0]), int(x_fake.shape[0])
                if hit_r is not None and hit_f is not None:
                    d_r_raw, d_f_raw = hit_r[1], hit_f[1]
                else:
                    self.record._in_penalty = True
                    bn_ep_modes: List[Tuple[nn.Module, bool]] = []
                    if has_batchnorm and isinstance(critic_module, nn.Module):
                        for mod in critic_module.modules():
                            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                                bn_ep_modes.append((mod, mod.training))
                                mod.eval()
                    try:
                        d_r_raw = hit_r[1] if hit_r is not None else live(x_real.detach())
                        d_f_raw = hit_f[1] if hit_f is not None else live(x_fake.detach())
                    finally:
                        for mod, flag in bn_ep_modes:
                            mod.training = flag
                        self.record._in_penalty = False
                d_r_2d = _format_logits_2d(d_r_raw, b_r)
                d_f_2d = _format_logits_2d(d_f_raw, b_f)
                mean_logit, gauge_pen = self._compute_gauge_penalty(d_r_2d, d_f_2d, x_real)
                if is_image_tensor:
                    gauge_pen = self._add_small_b_cond_carrier_gauge(
                        gauge_pen,
                        d_r_2d,
                        d_f_2d,
                        x_real,
                        x_fake,
                        is_conditioned=is_conditioned,
                        has_batchnorm=has_batchnorm,
                        live_mix=live_mix,
                    )
                pen_gauge = 0.5 * coefficient * gauge_pen
                if s_therm < 1.0 and pen_gauge.requires_grad and not is_image_tensor:
                    g_u = ((mean_logit.detach().abs() - 0.5) / 1.0).clamp(0.0, 1.0)
                    g_gate = g_u * g_u * (3.0 - 2.0 * g_u)
                    s_gauge = s_therm + g_gate * (math.sqrt(max(0.0, s_therm)) - s_therm)
                    pen_gauge = pen_gauge * s_gauge + pen_gauge.detach() * (1.0 - s_gauge)
                pen = pen_gauge
            else:
                pen = x_real.new_zeros((), dtype=torch.float32)

            if hasattr(self.record, "observe_scale") and not getattr(self.record, "_step_scale_observed", False):
                self.record.observe_scale(x_real, x_fake)
            self._last_image_grad_mode = "fwad_amort_skip"
            if not collect_stats:
                return pen, {}
            r_bar_stat = math.sqrt(max(0.0, float(getattr(self.record, "ema_grad_sq", 0.0))))
            ell_v = float(getattr(self.record, "t1c_ell_ema", 0.0))
            return pen, {
                "applied": True,
                "pen": float(pen.detach().float().item()),
                "center": self.kappa,
                "phase": self.arm,
                "mean_grad_norm": float(r_bar_stat),
                "t1c_ell": float(ell_v),
                "s_thermal": float(s_therm),
                "live_endpoints_reused": bool(reused_endpoints),
                "grad_mode": "fwad_amort_skip",
                "fwad_skipped": True,
                "w_acc": 0.0,
            }
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()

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
        _already_accounted: bool = False,
        w_acc: float = 1.0,
        grad_init_pre: bool = False,
        r_bar_pre: float = 0.0,
        ema_pr_pre: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Low-D (``d <= 16``) exact identity-basis ``fwad_exact`` + unbiased ``K=2`` floor probes & ``secant_debiased``."""
        if not _already_accounted:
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
            grad_init_pre = bool(getattr(self.record, "grad_sq_initialized", False))
            r_bar_pre = math.sqrt(max(0.0, float(getattr(self.record, "ema_grad_sq", 0.0))))
            ema_pr_pre = None

        coefficient = self.coeff * self.lazy_k if self.lazy_k > 1 else self.coeff
        b_r = int(x_real.shape[0])
        dim = max(1, int(x_real[0].numel()))
        eff_beta = self._compute_eff_beta()
        safe_concat = bool(can_concat_batches and not has_batchnorm)
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)

        try:
            chord_bypass = self._should_bypass_chord_sinkhorn(
                grad_init_pre=grad_init_pre, r_bar_pre=r_bar_pre, ema_pr_pre=ema_pr_pre
            )
            use_chord = (
                self.chord_weight > 0.0
                and not chord_bypass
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

            # 3H-3: Exact GPU-vectorized fwad_exact across all low-D (dim <= 16) tasks (faster & noise-free vs K=2).
            use_lowd_k2 = False

            self.record._in_penalty = True
            try:
                grad_mode = "fwad_lowd_k2" if use_lowd_k2 else "fwad_exact"
                d_r_2d: Optional[torch.Tensor] = None
                d_f_2d: Optional[torch.Tensor] = None
                sq_r: Optional[torch.Tensor] = None
                sq_f: Optional[torch.Tensor] = None
                sq_c: Optional[torch.Tensor] = None
                sq_floor_r: Optional[torch.Tensor] = None
                sq_floor_f: Optional[torch.Tensor] = None
                sq_outlier_r: Optional[torch.Tensor] = None
                sq_outlier_f: Optional[torch.Tensor] = None
                s_obs_extra: Optional[torch.Tensor] = None
                seed_on_uninit = True

                if use_lowd_k2:
                    try:
                        seed_on_uninit = self.lambda_floor <= 0.0
                        want_k2_exempt = self._highd_can_signal_exempt_host()
                        k2_basis: Optional[Dict[str, Any]] = None
                        use_ex_k2_t: Optional[torch.Tensor] = None
                        if want_k2_exempt:
                            gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(x_real.device)
                            r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                            use_ex_k2_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                            k2_basis = _build_signal_exempt_basis(
                                x_real,
                                x_fake,
                                ema_push_res_t=pr_t,
                                is_conditioned=is_conditioned,
                                max_rank=2,
                            )
                            a1_r = torch.where(use_ex_k2_t, k2_basis["a1_r"], torch.zeros_like(k2_basis["a1_r"]))
                            a2_r = (
                                torch.where(use_ex_k2_t, k2_basis["a2_r"], torch.zeros_like(k2_basis["a2_r"]))
                                if k2_basis["a2_r"] is not None
                                else None
                            )
                            a1_f = torch.where(use_ex_k2_t, k2_basis["a1_f"], torch.zeros_like(k2_basis["a1_f"]))
                            a2_f = (
                                torch.where(use_ex_k2_t, k2_basis["a2_f"], torch.zeros_like(k2_basis["a2_f"]))
                                if k2_basis["a2_f"] is not None
                                else None
                            )
                            pr_r_raw = _orthogonal_unit_probes(x_real, phi, salt=3, k_probes=2)
                            pr_f_raw = _orthogonal_unit_probes(x_fake, phi, salt=11, k_probes=2)
                            pr_r, eff_r = _project_probes_signal_exempt(
                                pr_r_raw, q1=k2_basis["q1_r"], a1=a1_r, q2=k2_basis["q2_r"], a2=a2_r
                            )
                            pr_f, eff_f = _project_probes_signal_exempt(
                                pr_f_raw, q1=k2_basis["q1_f"], a1=a1_f, q2=k2_basis["q2_f"], a2=a2_f
                            )
                            sc_r = eff_r / float(len(pr_r))
                            sc_f = eff_f / float(len(pr_f))
                        else:
                            pr_r = _orthogonal_unit_probes(x_real, phi, salt=3, k_probes=2)
                            pr_f = _orthogonal_unit_probes(x_fake, phi, salt=11, k_probes=2)
                            sc_r = x_real.new_full((b_r,), float(dim) / float(len(pr_r)), dtype=torch.float32)
                            sc_f = x_fake.new_full((int(x_fake.shape[0]),), float(dim) / float(len(pr_f)), dtype=torch.float32)

                        if safe_concat and not is_conditioned and x_real.shape == x_fake.shape and x_real.dtype == x_fake.dtype:
                            stack_parts = [x_real, x_fake]
                            probe_parts = [pr_r, pr_f]
                            scale_parts = [sc_r, sc_f]
                            if x_chord is not None:
                                pr_c = _orthogonal_unit_probes(x_chord, phi, salt=19, k_probes=2)
                                stack_parts.append(x_chord)
                                probe_parts.append(pr_c)
                                scale_parts.append(x_chord.new_full((b_r,), float(dim) / float(len(pr_c)), dtype=torch.float32))
                            x_fused = torch.cat(stack_parts, dim=0)
                            probes_cat = [torch.cat([pp[k] for pp in probe_parts], dim=0) for k in range(len(pr_r))]
                            scale_cat = torch.cat(scale_parts, dim=0)
                            y_fused, sq_fused = self._eval_fwad_debiased_sq(
                                live,
                                live_rep,
                                x_fused,
                                phi,
                                salt=3,
                                dim=dim,
                                k_probes=len(probes_cat),
                                can_stack_probes=True,
                                batch_mult=len(stack_parts),
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                custom_probes=probes_cat,
                                probe_scale=scale_cat,
                                return_first_y=True,
                            )
                            d_r_2d, d_f_2d = y_fused[:b_r], y_fused[b_r : 2 * b_r]
                            sq_r, sq_f = sq_fused[:b_r], sq_fused[b_r : 2 * b_r]
                            sq_c = sq_fused[2 * b_r :] if x_chord is not None else None
                        else:
                            d_r_2d, sq_r = self._eval_fwad_debiased_sq(
                                live,
                                live_rep,
                                x_real,
                                phi,
                                salt=3,
                                dim=dim,
                                k_probes=len(pr_r),
                                can_stack_probes=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                custom_probes=pr_r,
                                probe_scale=sc_r,
                                return_first_y=True,
                            )
                            d_f_2d, sq_f = self._eval_fwad_debiased_sq(
                                live,
                                live_rep,
                                x_fake,
                                phi,
                                salt=11,
                                dim=dim,
                                k_probes=len(pr_f),
                                can_stack_probes=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                custom_probes=pr_f,
                                probe_scale=sc_f,
                                return_first_y=True,
                            )
                            if x_chord is not None:
                                sq_c = self._eval_fwad_debiased_sq(
                                    live,
                                    live_rep,
                                    x_chord,
                                    phi,
                                    salt=19,
                                    dim=dim,
                                    k_probes=2,
                                    can_stack_probes=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                )
                        sq_outlier_r = _debiased_fwad_sq(sq_r)
                        sq_outlier_f = _debiased_fwad_sq(sq_f)
                        if k2_basis is not None and use_ex_k2_t is not None and d_r_2d is not None and d_f_2d is not None:
                            raw_ex = _estimate_exempt_secant_sq(
                                d_r_2d,
                                d_f_2d,
                                k2_basis,
                                real_weight=self.real_weight,
                                fake_weight=self.fake_weight,
                                has_batchnorm=has_batchnorm,
                            )
                            s_obs_extra = torch.where(use_ex_k2_t, raw_ex, raw_ex.new_zeros(()))
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        d_r_2d = d_f_2d = sq_r = sq_f = sq_c = None
                        sq_outlier_r = sq_outlier_f = s_obs_extra = None

                if (not use_lowd_k2) and (not needs_secant):
                    grad_mode = "fwad_exact"
                    # 3M (no_h2_exempt_lowd): Keep exact isotropic R1 floor on low-D (dim <= 16); avoids
                    # _build_signal_exempt_basis overhead & eliminates L4 fl_law44/interp_saddle divergence
                    # while keeping dim > 16 signal-exemption (five_word/dcgan) 100% intact.
                    want_exact_exempt = False
                    g_r: Optional[torch.Tensor] = None
                    g_f: Optional[torch.Tensor] = None
                    ex_basis: Optional[Dict[str, Any]] = None
                    # R4.2: Hoist _build_signal_exempt_basis BEFORE _eval_fwad_exact_sq (runs outside live fwAD graph!)
                    if want_exact_exempt:
                        _, _, _, pr_t = self._device_pre_update_scalars(x_real.device)
                        ex_basis = _build_signal_exempt_basis(
                            x_real,
                            x_fake,
                            ema_push_res_t=pr_t,
                            is_conditioned=is_conditioned,
                            max_rank=1,
                            need_secant_meta=False,
                        )
                    g_rf_fused: Optional[torch.Tensor] = None
                    sq_rf_fused: Optional[torch.Tensor] = None
                    try:
                        if safe_concat and not is_conditioned and x_real.shape == x_fake.shape and x_real.dtype == x_fake.dtype:
                            stack_parts = [x_real, x_fake] + ([x_chord] if x_chord is not None else [])
                            x_fused = torch.cat(stack_parts, dim=0)
                            res_f = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_fused,
                                can_stack_basis=True,
                                batch_mult=len(stack_parts),
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                return_grad_vec=want_exact_exempt,
                            )
                            y_fused, sq_fused = res_f[0], res_f[1]
                            d_r_2d, d_f_2d = y_fused[:b_r], y_fused[b_r : 2 * b_r]
                            sq_rf_fused = sq_fused[: 2 * b_r]
                            sq_r, sq_f = sq_rf_fused[:b_r], sq_rf_fused[b_r:]
                            sq_c = sq_fused[2 * b_r :] if x_chord is not None else None
                            if want_exact_exempt:
                                g_rf_fused = res_f[2][: 2 * b_r]
                                g_r, g_f = g_rf_fused[:b_r], g_rf_fused[b_r:]
                        else:
                            res_r = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_real,
                                can_stack_basis=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                return_grad_vec=want_exact_exempt,
                            )
                            d_r_2d, sq_r = res_r[0], res_r[1]
                            if want_exact_exempt:
                                g_r = res_r[2]
                            res_fk = self._eval_fwad_exact_sq(
                                live,
                                live_rep,
                                x_fake,
                                can_stack_basis=safe_concat,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=has_instancenorm,
                                critic_module=critic_module,
                                return_grad_vec=want_exact_exempt,
                            )
                            d_f_2d, sq_f = res_fk[0], res_fk[1]
                            if want_exact_exempt:
                                g_f = res_fk[2]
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
                        if (
                            want_exact_exempt
                            and ex_basis is not None
                            and g_r is not None
                            and g_f is not None
                            and sq_r is not None
                            and sq_f is not None
                        ):
                            if g_rf_fused is not None and sq_rf_fused is not None:
                                sq_floor_rf = _apply_exact_signal_exempt_floor(
                                    g_rf_fused,
                                    sq_rf_fused,
                                    ex_basis["q1_rf"],
                                    ex_basis["a1_rf"],
                                    ex_basis["q2_rf"],
                                    ex_basis["a2_rf"],
                                )
                                sq_floor_r, sq_floor_f = sq_floor_rf[:b_r], sq_floor_rf[b_r:]
                            else:
                                sq_floor_r = _apply_exact_signal_exempt_floor(
                                    g_r, sq_r, ex_basis["q1_r"], ex_basis["a1_r"], ex_basis["q2_r"], ex_basis["a2_r"]
                                )
                                sq_floor_f = _apply_exact_signal_exempt_floor(
                                    g_f, sq_f, ex_basis["q1_f"], ex_basis["a1_f"], ex_basis["q2_f"], ex_basis["a2_f"]
                                )
                        ex_basis = None
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        d_r_2d = d_f_2d = sq_r = sq_f = sq_c = None
                        sq_floor_r = sq_floor_f = None
                        ex_basis = None

                if needs_secant or d_r_2d is None or d_f_2d is None or sq_r is None or sq_f is None:
                    grad_mode = "secant_debiased"
                    seed_on_uninit = True
                    sq_floor_r = sq_floor_f = sq_outlier_r = sq_outlier_f = s_obs_extra = None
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
                sq_floor_r=sq_floor_r,
                sq_floor_f=sq_floor_f,
                sq_outlier_r=sq_outlier_r,
                sq_outlier_f=sq_outlier_f,
                w_acc=w_acc,
                s_obs_extra=s_obs_extra,
                seed_on_uninit=seed_on_uninit,
                is_conditioned=is_conditioned,
                has_batchnorm=has_batchnorm,
                critic_module=critic_module,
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
        _already_accounted: bool = False,
        w_acc: float = 1.0,
        grad_init_pre: bool = False,
        r_bar_pre: float = 0.0,
        ema_pr_pre: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Batched high-D (``dim > 16``, unconditioned 2D) penalty with BN eval safety and SDPA secant fallback."""
        if not _already_accounted:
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
            grad_init_pre = bool(getattr(self.record, "grad_sq_initialized", False))
            r_bar_pre = math.sqrt(max(0.0, float(getattr(self.record, "ema_grad_sq", 0.0))))
            ema_pr_pre = None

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
            chord_bypass = self._should_bypass_chord_sinkhorn(
                grad_init_pre=grad_init_pre, r_bar_pre=r_bar_pre, ema_pr_pre=ema_pr_pre
            )
            use_chord = self.chord_weight > 0.0 and not chord_bypass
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
            use_attn_chunked = bool(
                use_attn_mode
                and (m_cnt * b_n > chunk_b)
                and (m_cnt * b_n * dim > 131072)
            )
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
            hd_basis: Optional[Dict[str, Any]] = None
            use_ex_hd_t: Optional[torch.Tensor] = None
            eff_dim_stack: Optional[torch.Tensor] = None
            s_obs_extra: Optional[torch.Tensor] = None
            try:
                u_all, knn_idx, weights = _prepare_batched_highd_tangent_plans(x_stack, phi)
                span_norm_hd = self._use_highd_span_norm(x_real, critic_module)
                if self._highd_can_signal_exempt_host(span_norm=span_norm_hd) and not needs_secant:
                    gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(x_real.device)
                    if span_norm_hd:
                        span_sc_sq_hd, _ = self._highd_span_scale_sq_tensor(x_real)
                        r_dev = torch.where(gi_t, (gs_t * span_sc_sq_hd).sqrt(), gs_t.new_zeros(()))
                    else:
                        r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                    use_ex_hd_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                    hd_basis = _build_signal_exempt_basis(
                        xr_2d,
                        xf_2d,
                        ema_push_res_t=pr_t,
                        is_conditioned=False,
                        max_rank=1,
                    )
                    a1_r = torch.where(use_ex_hd_t, hd_basis["a1_r"], torch.zeros_like(hd_basis["a1_r"]))
                    a1_f = torch.where(use_ex_hd_t, hd_basis["a1_f"], torch.zeros_like(hd_basis["a1_f"]))
                    u0_l, eff_r = _project_probes_signal_exempt([u_all[0]], q1=hd_basis["q1_r"], a1=a1_r)
                    u1_l, eff_f = _project_probes_signal_exempt([u_all[1]], q1=hd_basis["q1_f"], a1=a1_f)
                    if m_cnt == 3:
                        u_all = torch.stack((u0_l[0], u1_l[0], u_all[2]), dim=0)
                        eff_dim_stack = torch.stack((eff_r, eff_f, eff_r.new_full((b_n,), float(dim))), dim=0)
                    else:
                        u_all = torch.stack((u0_l[0], u1_l[0]), dim=0)
                        eff_dim_stack = torch.stack((eff_r, eff_f), dim=0)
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
                if eff_dim_stack is not None:
                    dim_scale = eff_dim_stack.to(device=tau_m.device, dtype=tau_m.dtype)
                else:
                    dim_scale = float(dim)
                sq_all = dim_scale * (weights.to(dtype=tau_m.dtype) * gathered).sum(dim=2)
                sq_r, sq_f = sq_all[0], sq_all[1]
                sq_c = sq_all[2] if m_cnt == 3 else None
                if hd_basis is not None and use_ex_hd_t is not None:
                    raw_ex_hd = _estimate_exempt_secant_sq(
                        d_r_2d,
                        d_f_2d,
                        hd_basis,
                        real_weight=self.real_weight,
                        fake_weight=self.fake_weight,
                        has_batchnorm=has_batchnorm,
                    )
                    s_obs_extra = torch.where(use_ex_hd_t, raw_ex_hd, raw_ex_hd.new_zeros(()))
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
                w_acc=w_acc,
                s_obs_extra=s_obs_extra,
                seed_on_uninit=(self.lambda_floor <= 0.0),
                is_conditioned=False,
                has_batchnorm=has_batchnorm,
                critic_module=critic_module,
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
        cond_sig: Tuple[Any, ...] = (),
        allow_live_reuse: bool = True,
        can_concat_batches: bool = False,
        can_slice_batch: bool = False,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        quantized_fprop: bool = False,
        has_batchnorm: bool = False,
        has_instancenorm: bool = False,
        critic_module: Optional[nn.Module] = None,
        _already_accounted: bool = False,
        w_acc: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """General high-D (``dim > 16``, conditioned or uneven batch) non-image penalty (0 ``autograd.grad``)."""
        if not _already_accounted:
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
        use_attn_hd = self._has_attention_ops(critic_module)
        if use_attn_hd:
            n_tot_hd = b_r + b_f
            k_probes = 2 if n_tot_hd >= 32 else 8
        else:
            k_probes = 4 if dim <= 1024 else 2
        if has_batchnorm and (b_r + b_f) >= 32 and self.h5_amort:
            k_probes = min(k_probes, 2)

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
            s_obs_extra: Optional[torch.Tensor] = None
            try:
                grad_mode = "fwad_debiased"
                sq_r_raw: Optional[torch.Tensor] = None
                sq_f_raw: Optional[torch.Tensor] = None
                d_r_2d: Optional[torch.Tensor] = None
                d_f_2d: Optional[torch.Tensor] = None
                z_r = x_real.detach()
                z_f = x_fake.detach()
                if hit_r is not None:
                    z_r_raw, d_r_raw = hit_r
                    if isinstance(z_r_raw, torch.Tensor) and z_r_raw.shape == x_real.shape:
                        z_r = z_r_raw.detach().to(dtype=x_real.dtype)
                    d_r_2d = _format_logits_2d(d_r_raw, b_r)
                if hit_f is not None:
                    z_f_raw, d_f_raw = hit_f
                    if isinstance(z_f_raw, torch.Tensor) and z_f_raw.shape == x_fake.shape:
                        z_f = z_f_raw.detach().to(dtype=x_fake.dtype)
                    d_f_2d = _format_logits_2d(d_f_raw, b_f)

                if not needs_secant:
                    try:
                        if d_r_2d is None or d_f_2d is None:
                            bn_modes, bn_hooks = self._enter_bn_eval_and_hooks(
                                critic_module,
                                has_batchnorm=has_batchnorm,
                                has_instancenorm=False,
                                attach_bf16_dual_hook=False,
                            )
                            try:
                                if d_r_2d is None:
                                    self.record._last_probe_actual_input = None
                                    d_r_2d = _format_logits_2d(live(z_r), b_r)
                                    act_r = getattr(self.record, "_last_probe_actual_input", None)
                                    if isinstance(act_r, torch.Tensor) and act_r.shape == z_r.shape:
                                        z_r = act_r.detach().to(dtype=x_real.dtype)
                                if d_f_2d is None:
                                    self.record._last_probe_actual_input = None
                                    d_f_2d = _format_logits_2d(live(z_f), b_f)
                                    act_f = getattr(self.record, "_last_probe_actual_input", None)
                                    if isinstance(act_f, torch.Tensor) and act_f.shape == z_f.shape:
                                        z_f = act_f.detach().to(dtype=x_fake.dtype)
                            finally:
                                self._exit_bn_eval_and_hooks(bn_modes, bn_hooks)
                        hg_pr_r: Optional[List[torch.Tensor]] = None
                        hg_sc_r: Optional[torch.Tensor] = None
                        hg_pr_f: Optional[List[torch.Tensor]] = None
                        hg_sc_f: Optional[torch.Tensor] = None
                        hg_basis: Optional[Dict[str, Any]] = None
                        use_ex_hg_t: Optional[torch.Tensor] = None
                        span_norm_hg = self._use_highd_span_norm(x_real, critic_module)
                        if self._highd_can_signal_exempt_host(span_norm=span_norm_hg):
                            gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(x_real.device)
                            if span_norm_hg:
                                span_sc_sq_hg, _ = self._highd_span_scale_sq_tensor(x_real)
                                r_dev = torch.where(gi_t, (gs_t * span_sc_sq_hg).sqrt(), gs_t.new_zeros(()))
                            else:
                                r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                            use_ex_hg_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                            hg_basis = _build_signal_exempt_basis(
                                z_r,
                                z_f,
                                ema_push_res_t=pr_t,
                                is_conditioned=is_conditioned,
                                max_rank=1,
                            )
                            a1_r = torch.where(use_ex_hg_t, hg_basis["a1_r"], torch.zeros_like(hg_basis["a1_r"]))
                            a1_f = torch.where(use_ex_hg_t, hg_basis["a1_f"], torch.zeros_like(hg_basis["a1_f"]))
                            raw_pr_r = _orthogonal_unit_probes(z_r, phi, salt=3, k_probes=k_probes)
                            raw_pr_f = _orthogonal_unit_probes(z_f, phi, salt=11, k_probes=k_probes)
                            hg_pr_r, eff_r = _project_probes_signal_exempt(raw_pr_r, q1=hg_basis["q1_r"], a1=a1_r)
                            hg_pr_f, eff_f = _project_probes_signal_exempt(raw_pr_f, q1=hg_basis["q1_f"], a1=a1_f)
                            hg_sc_r = eff_r / float(len(hg_pr_r))
                            hg_sc_f = eff_f / float(len(hg_pr_f))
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
                            custom_probes=hg_pr_r,
                            probe_scale=hg_sc_r,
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
                            custom_probes=hg_pr_f,
                            probe_scale=hg_sc_f,
                        )
                        if hg_basis is not None and use_ex_hg_t is not None:
                            raw_ex_hg = _estimate_exempt_secant_sq(
                                d_r_2d,
                                d_f_2d,
                                hg_basis,
                                real_weight=self.real_weight,
                                fake_weight=self.fake_weight,
                                has_batchnorm=has_batchnorm,
                            )
                            s_obs_extra = torch.where(use_ex_hg_t, raw_ex_hg, raw_ex_hg.new_zeros(()))
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        sq_r_raw = sq_f_raw = s_obs_extra = None

                if needs_secant or sq_r_raw is None or sq_f_raw is None or d_r_2d is None or d_f_2d is None:
                    grad_mode = "secant_debiased"
                    s_obs_extra = None
                    sec_d_r_2d, sq_r_raw = self._eval_secant_debiased_sq(
                        live,
                        live_rep,
                        z_r,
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
                    sec_d_f_2d, sq_f_raw = self._eval_secant_debiased_sq(
                        live,
                        live_rep,
                        z_f,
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
                    if d_r_2d is None:
                        d_r_2d = sec_d_r_2d
                    if d_f_2d is None:
                        d_f_2d = sec_d_f_2d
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
                w_acc=w_acc,
                s_obs_extra=s_obs_extra,
                seed_on_uninit=(self.lambda_floor <= 0.0),
                reused_endpoints=reused_endpoints,
                is_conditioned=is_conditioned,
                has_batchnorm=has_batchnorm,
                critic_module=critic_module,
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
        allow_gauge_reuse: Optional[bool] = None,
        can_concat_batches: bool = False,
        can_interleave_eval: bool = False,
        can_slice_batch: Optional[bool] = None,
        live_rep: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
        live_slice: Optional[Callable[[torch.Tensor, int, int], torch.Tensor]] = None,
        live_mix: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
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
        if not is_image_tensor and self.input_domain == "categorical" and (x_real.ndim != 2 or x_fake.ndim != 2):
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
        should_fire, w_acc, grad_init_pre, r_bar_pre, ema_pr_pre = self._step_h5_amort_gate(
            x_real,
            x_fake,
            cond_sig,
            allow_live_reuse,
            allow_gauge_reuse=allow_gauge_reuse,
            critic_module=critic_module,
        )
        if not should_fire:
            return self._finish_h5_skipped_step(
                live,
                x_real,
                x_fake,
                coefficient=coefficient,
                collect_stats=collect_stats,
                cond_sig=cond_sig,
                allow_live_reuse=allow_live_reuse,
                allow_gauge_reuse=allow_gauge_reuse,
                has_batchnorm=has_batchnorm,
                critic_module=critic_module,
                is_image_tensor=is_image_tensor,
                is_conditioned=is_conditioned,
                live_mix=live_mix,
            )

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
                    _already_accounted=True,
                    w_acc=w_acc,
                    grad_init_pre=grad_init_pre,
                    r_bar_pre=r_bar_pre,
                    ema_pr_pre=ema_pr_pre,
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
                    _already_accounted=True,
                    w_acc=w_acc,
                    grad_init_pre=grad_init_pre,
                    r_bar_pre=r_bar_pre,
                    ema_pr_pre=ema_pr_pre,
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
                    cond_sig=cond_sig,
                    allow_live_reuse=allow_live_reuse,
                    can_concat_batches=safe_concat,
                    can_slice_batch=resolved_can_slice,
                    live_slice=live_slice,
                    quantized_fprop=quantized_fprop,
                    has_batchnorm=has_batchnorm,
                    has_instancenorm=has_instancenorm,
                    critic_module=critic_module,
                    _already_accounted=True,
                    w_acc=w_acc,
                )
            if hasattr(self.record, "observe_scale") and not getattr(self.record, "_step_scale_observed", False):
                self.record.observe_scale(x_real, x_fake)
            return res

        b_r, b_f = int(x_real.shape[0]), int(x_fake.shape[0])
        dim = max(1, int(x_real[0].numel()))
        eff_beta = self._compute_eff_beta()
        cid = id(critic_module) if critic_module is not None else id(live)
        needs_secant = _critic_needs_secant(critic_module) or (cid in self._fwad_unsupported)
        if dim <= 1024:
            k_probes = 8
            if self._has_attention_ops(critic_module) and (b_r + b_f) >= 32:
                k_probes = 2
        elif dim <= 8192:
            # Law 5 constant-element-budget schedule (393_216 = 128 * 3072) for Zero-Jensen Linear EBI:
            # keeps k=8 at b_r+b_f=8 (smooth_vit eval exact parity), k=2 at b_r+b_f=64 (128 probes),
            # and k=1 full-batch at b_r+b_f>=128 (128..512 independent probes/step, 2x faster on 32x32 RGB).
            k_probes = max(1, min(8, _ATTN_FWAD_ELEM_BUDGET // max(1, (b_r + b_f) * dim)))
        else:
            k_probes = 1
        # H5 BN k_probes cap: Zero-Jensen Linear Hill-Cap is unbiased for any K >= 1; cap BN critics at K=2
        # when b_r + b_f >= 32 (bn_dcgan16: 20 -> 4 D.fwd/st), keeping K=8 on small-batch smooth_vit (b_r+b_f <= 16).
        if has_batchnorm and (b_r + b_f) >= 32 and self.h5_amort:
            k_probes = min(k_probes, 2)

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
                sq_floor_img_r: Optional[torch.Tensor] = None
                sq_floor_img_f: Optional[torch.Tensor] = None
                s_obs_extra_img: Optional[torch.Tensor] = None
                grad_mode = "fwad_exact" if dim <= 16 else "fwad_debiased"

                if not needs_secant:
                    try:
                        if dim <= 16:
                            grad_mode = "fwad_exact"
                            # 3M (no_h2_exempt_lowd): Exact isotropic R1 floor on low-D (dim <= 16).
                            want_img_ld_exempt = False
                            g_ir: Optional[torch.Tensor] = None
                            g_if: Optional[torch.Tensor] = None
                            img_ld_basis: Optional[Dict[str, Any]] = None
                            if want_img_ld_exempt:
                                _, _, _, pr_t = self._device_pre_update_scalars(z_r.device)
                                img_ld_basis = _build_signal_exempt_basis(
                                    z_r,
                                    z_f,
                                    ema_push_res_t=pr_t,
                                    is_conditioned=is_conditioned,
                                    max_rank=(2 if dim >= 4 else 1),
                                    need_secant_meta=False,
                                )
                            g_ic_fused: Optional[torch.Tensor] = None
                            sq_ic_fused: Optional[torch.Tensor] = None
                            if can_cat_rf:
                                x_cat = torch.cat((z_r, z_f), dim=0)
                                res_ic = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    x_cat,
                                    can_stack_basis=True,
                                    batch_mult=2,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    return_grad_vec=want_img_ld_exempt,
                                )
                                sq_ic_fused = res_ic[1]
                                sq_r_raw, sq_f_raw = sq_ic_fused[:b_r], sq_ic_fused[b_r:]
                                if want_img_ld_exempt:
                                    g_ic_fused = res_ic[2]
                                    g_ir, g_if = g_ic_fused[:b_r], g_ic_fused[b_r:]
                            else:
                                res_ir = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    z_r,
                                    can_stack_basis=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    return_grad_vec=want_img_ld_exempt,
                                )
                                sq_r_raw = res_ir[1]
                                if want_img_ld_exempt:
                                    g_ir = res_ir[2]
                                res_if = self._eval_fwad_exact_sq(
                                    live,
                                    live_rep,
                                    z_f,
                                    can_stack_basis=safe_concat,
                                    has_batchnorm=has_batchnorm,
                                    has_instancenorm=has_instancenorm,
                                    critic_module=critic_module,
                                    return_grad_vec=want_img_ld_exempt,
                                )
                                sq_f_raw = res_if[1]
                                if want_img_ld_exempt:
                                    g_if = res_if[2]
                            if (
                                want_img_ld_exempt
                                and img_ld_basis is not None
                                and g_ir is not None
                                and g_if is not None
                                and sq_r_raw is not None
                                and sq_f_raw is not None
                            ):
                                if g_ic_fused is not None and sq_ic_fused is not None:
                                    sq_floor_img_rf = _apply_exact_signal_exempt_floor(
                                        g_ic_fused,
                                        sq_ic_fused,
                                        img_ld_basis["q1_rf"],
                                        img_ld_basis["a1_rf"],
                                        img_ld_basis["q2_rf"],
                                        img_ld_basis["a2_rf"],
                                    )
                                    sq_floor_img_r, sq_floor_img_f = sq_floor_img_rf[:b_r], sq_floor_img_rf[b_r:]
                                else:
                                    sq_floor_img_r = _apply_exact_signal_exempt_floor(
                                        g_ir,
                                        sq_r_raw,
                                        img_ld_basis["q1_r"],
                                        img_ld_basis["a1_r"],
                                        img_ld_basis["q2_r"],
                                        img_ld_basis["a2_r"],
                                    )
                                    sq_floor_img_f = _apply_exact_signal_exempt_floor(
                                        g_if,
                                        sq_f_raw,
                                        img_ld_basis["q1_f"],
                                        img_ld_basis["a1_f"],
                                        img_ld_basis["q2_f"],
                                        img_ld_basis["a2_f"],
                                    )
                            img_ld_basis = None
                        else:
                            grad_mode = "fwad_debiased"
                            want_img_hd_exempt = self._highd_can_signal_exempt_host()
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
                                mix_probes: Optional[List[torch.Tensor]] = None
                                mix_scale: Optional[torch.Tensor] = None
                                if want_img_hd_exempt:
                                    gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(x_probe.device)
                                    r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                                    use_ex_m_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                                    m_basis = _build_signal_exempt_basis(
                                        zr_s,
                                        zf_s,
                                        ema_push_res_t=pr_t,
                                        is_conditioned=is_conditioned,
                                        max_rank=1,
                                    )
                                    q1_m = torch.cat((m_basis["q1_r"], m_basis["q1_f"]), dim=0)
                                    a1_m = torch.where(
                                        use_ex_m_t,
                                        torch.cat((m_basis["a1_r"], m_basis["a1_f"]), dim=0),
                                        q1_m.new_zeros((2 * half,)),
                                    )
                                    raw_m_pr = _orthogonal_unit_probes(x_probe, phi, salt=3, k_probes=1)
                                    mix_probes, eff_m = _project_probes_signal_exempt(raw_m_pr, q1=q1_m, a1=a1_m)
                                    mix_scale = eff_m
                                    dr_s = (
                                        d_r_2d[sr : sr + half]
                                        if sr + half <= b_r
                                        else torch.cat((d_r_2d[sr:], d_r_2d[: sr + half - b_r]), dim=0)
                                    )
                                    df_s = (
                                        d_f_2d[sf : sf + half]
                                        if sf + half <= b_f
                                        else torch.cat((d_f_2d[sf:], d_f_2d[: sf + half - b_f]), dim=0)
                                    )
                                    raw_ex_m = _estimate_exempt_secant_sq(
                                        dr_s,
                                        df_s,
                                        m_basis,
                                        real_weight=self.real_weight,
                                        fake_weight=self.fake_weight,
                                        has_batchnorm=has_batchnorm,
                                    )
                                    s_obs_extra_img = torch.where(use_ex_m_t, raw_ex_m, raw_ex_m.new_zeros(()))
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
                                    custom_probes=mix_probes,
                                    probe_scale=mix_scale,
                                )
                                sq_r_raw, sq_f_raw = sq_mix[:half], sq_mix[half:]
                            elif can_cat_rf:
                                x_cat = torch.cat((z_r, z_f), dim=0)
                                cat_probes: Optional[List[torch.Tensor]] = None
                                cat_scale: Optional[torch.Tensor] = None
                                if want_img_hd_exempt:
                                    gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(x_cat.device)
                                    r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                                    use_ex_c_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                                    c_basis = _build_signal_exempt_basis(
                                        z_r,
                                        z_f,
                                        ema_push_res_t=pr_t,
                                        is_conditioned=is_conditioned,
                                        max_rank=1,
                                    )
                                    q1_c = torch.cat((c_basis["q1_r"], c_basis["q1_f"]), dim=0)
                                    a1_c = torch.where(
                                        use_ex_c_t,
                                        torch.cat((c_basis["a1_r"], c_basis["a1_f"]), dim=0),
                                        q1_c.new_zeros((b_r + b_f,)),
                                    )
                                    raw_c_pr = _orthogonal_unit_probes(x_cat, phi, salt=3, k_probes=k_probes)
                                    cat_probes, eff_c = _project_probes_signal_exempt(raw_c_pr, q1=q1_c, a1=a1_c)
                                    cat_scale = eff_c / float(len(cat_probes))
                                    raw_ex_c = _estimate_exempt_secant_sq(
                                        d_r_2d,
                                        d_f_2d,
                                        c_basis,
                                        real_weight=self.real_weight,
                                        fake_weight=self.fake_weight,
                                        has_batchnorm=has_batchnorm,
                                    )
                                    s_obs_extra_img = torch.where(use_ex_c_t, raw_ex_c, raw_ex_c.new_zeros(()))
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
                                    custom_probes=cat_probes,
                                    probe_scale=cat_scale,
                                )
                                sq_r_raw, sq_f_raw = sq_cat[:b_r], sq_cat[b_r:]
                            else:
                                can_slice_r = resolved_can_slice
                                can_slice_f = bool(resolved_can_slice and (not is_conditioned or b_f == b_r))
                                img_pr_r: Optional[List[torch.Tensor]] = None
                                img_sc_r: Optional[torch.Tensor] = None
                                img_pr_f: Optional[List[torch.Tensor]] = None
                                img_sc_f: Optional[torch.Tensor] = None
                                if want_img_hd_exempt:
                                    gs_t, gi_t, pm_t, pr_t = self._device_pre_update_scalars(z_r.device)
                                    r_dev = torch.where(gi_t, gs_t.sqrt(), gs_t.new_zeros(()))
                                    use_ex_s_t = (r_dev <= (0.85 * float(self.kappa))) & (pm_t < 0.15)
                                    s_basis = _build_signal_exempt_basis(
                                        z_r,
                                        z_f,
                                        ema_push_res_t=pr_t,
                                        is_conditioned=is_conditioned,
                                        max_rank=1,
                                    )
                                    a1_r = torch.where(use_ex_s_t, s_basis["a1_r"], torch.zeros_like(s_basis["a1_r"]))
                                    a1_f = torch.where(use_ex_s_t, s_basis["a1_f"], torch.zeros_like(s_basis["a1_f"]))
                                    raw_r_pr = _orthogonal_unit_probes(z_r, phi, salt=3, k_probes=k_probes)
                                    raw_f_pr = _orthogonal_unit_probes(z_f, phi, salt=11, k_probes=k_probes)
                                    img_pr_r, eff_r = _project_probes_signal_exempt(raw_r_pr, q1=s_basis["q1_r"], a1=a1_r)
                                    img_pr_f, eff_f = _project_probes_signal_exempt(raw_f_pr, q1=s_basis["q1_f"], a1=a1_f)
                                    img_sc_r = eff_r / float(len(img_pr_r))
                                    img_sc_f = eff_f / float(len(img_pr_f))
                                    raw_ex_s = _estimate_exempt_secant_sq(
                                        d_r_2d,
                                        d_f_2d,
                                        s_basis,
                                        real_weight=self.real_weight,
                                        fake_weight=self.fake_weight,
                                        has_batchnorm=has_batchnorm,
                                    )
                                    s_obs_extra_img = torch.where(use_ex_s_t, raw_ex_s, raw_ex_s.new_zeros(()))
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
                                    custom_probes=img_pr_r,
                                    probe_scale=img_sc_r,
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
                                    custom_probes=img_pr_f,
                                    probe_scale=img_sc_f,
                                )
                    except (RuntimeError, NotImplementedError, TypeError) as exc:
                        if _is_oom_error(exc):
                            raise
                        self._fwad_unsupported.add(cid)
                        needs_secant = True
                        sq_r_raw = sq_f_raw = sq_floor_img_r = sq_floor_img_f = s_obs_extra_img = None

                if needs_secant or sq_r_raw is None or sq_f_raw is None:
                    grad_mode = "secant_debiased"
                    sq_floor_img_r = sq_floor_img_f = s_obs_extra_img = None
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
                if dim <= 16 and self.h2_hill:
                    self.record._in_penalty = False
                    if hasattr(self.record, "observe_scale") and not getattr(self.record, "_step_scale_observed", False):
                        self.record.observe_scale(z_r, z_f)
                    return self._finish_vector_penalty(
                        x_real,
                        d_r_2d,
                        d_f_2d,
                        sq_r_raw,
                        sq_f_raw,
                        None,
                        coefficient=coefficient,
                        eff_beta=eff_beta,
                        collect_stats=collect_stats,
                        grad_mode=grad_mode,
                        sq_floor_r=sq_floor_img_r,
                        sq_floor_f=sq_floor_img_f,
                        w_acc=w_acc,
                        seed_on_uninit=True,
                        reused_endpoints=reused_endpoints,
                        is_conditioned=is_conditioned,
                        has_batchnorm=has_batchnorm,
                    )

                total = x_real.new_zeros((), dtype=torch.float32)
                if dim <= 16:
                    norm_r = (sq_r_raw + 1e-12).sqrt()
                    norm_f = (sq_f_raw + 1e-12).sqrt()
                    if self.real_weight > 0.0:
                        total = total + self.real_weight * F.softplus(norm_r - self.kappa, beta=eff_beta).square().mean()
                        if img_floor > 0.0:
                            total = total + self.real_weight * (img_floor * float(w_acc)) * sq_r_raw.mean()
                    if self.fake_weight > 0.0:
                        total = total + self.fake_weight * F.softplus(norm_f - self.kappa, beta=eff_beta).square().mean()
                        if img_floor > 0.0:
                            total = total + self.fake_weight * (img_floor * float(w_acc)) * sq_f_raw.mean()
                    if self.h5_amort:
                        w_sum_ld = float(self.real_weight + self.fake_weight)
                        if w_sum_ld > 0.0:
                            s_ld = (self.real_weight * sq_r_raw.mean() + self.fake_weight * sq_f_raw.mean()) / w_sum_ld
                            self._compute_zero_jensen_hill_lambda(
                                s_ld, img_floor=0.0, coord_var=None, w_acc=1.0, seed_on_uninit=True
                            )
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
                        s_obs_img = (
                            s_batch.detach().double().clamp_min(0.0) + s_obs_extra_img
                            if s_obs_extra_img is not None
                            else None
                        )
                        coord_var: Optional[torch.Tensor] = None
                        spatial_cap_img = float(getattr(self.record, "_critic_spatial_cap", 0.0))
                        cov_floor_img = float(_COV_R1_FLOOR_BN if has_batchnorm else _COV_R1_FLOOR)
                        if b_r >= 2:
                            xr_flat = x_real.detach().float().reshape(b_r, -1)
                            coord_var = xr_flat.var(dim=0, unbiased=False).mean().double().clamp_min(0.0)
                        elif img_floor > 0.0 and ((cov_floor_img > 0.0 and spatial_cap_img > 0.0) or (is_conditioned and (not has_batchnorm))):
                            inv_dim = 1.0 / float(max(1, dim))
                            ds_t = getattr(self.record, "_ema_data_scale_t", None)
                            if ds_t is not None and ds_t.device == x_real.device:
                                coord_var = ds_t.detach().double().square() * inv_dim
                            else:
                                ds_v = float(getattr(self.record, "_ema_data_scale_val", 0.0))
                                coord_var = x_real.new_full((), (ds_v * ds_v) * inv_dim, dtype=torch.float64)
                        lam_eff = self._compute_zero_jensen_hill_lambda(
                            s_batch,
                            img_floor=img_floor,
                            coord_var=coord_var,
                            has_batchnorm=has_batchnorm,
                            is_conditioned=is_conditioned,
                            w_acc=w_acc,
                            s_obs_override=s_obs_img,
                            dim_data=dim,
                        )
                        total = lam_eff * sq_weighted
                        norm_stat = (s_batch.detach().clamp_min(0.0) + 1e-12).sqrt()
                    else:
                        norm_stat = x_real.new_zeros((), dtype=torch.float32)

                _, gauge_pen = self._compute_gauge_penalty(d_r_2d, d_f_2d, x_real)
                gauge_pen = self._add_small_b_cond_carrier_gauge(
                    gauge_pen,
                    d_r_2d,
                    d_f_2d,
                    x_real,
                    x_fake,
                    is_conditioned=is_conditioned,
                    has_batchnorm=has_batchnorm,
                    live_mix=live_mix,
                )
            finally:
                self.record._in_penalty = False

            if hasattr(self.record, "observe_scale") and not getattr(self.record, "_step_scale_observed", False):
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
                "fwad_skipped": False,
                "w_acc": float(w_acc),
            }
        finally:
            if hasattr(self.record, "clear_transient_captures"):
                self.record.clear_transient_captures()


class UnifiedV22CriticPenalty(_K3PCriticPenalty):
    """Recipe-facing Unified-v22 1st-order Forward-Mode AD & Central-Secant critic penalty (0 autograd.grad)."""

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
            isinstance(optimizer, (UnifiedV22CriticAdam, K3PCriticAdam))
            or (
                type(optimizer) in (torch.optim.Adam, TensorFlowV1Adam)
                and getattr(optimizer, "recipe_optimizer_family", None) == "adam"
            )
            or (
                isinstance(optimizer, (NormalizedOptimizer, UnifiedV11EquilibratedOptimizer, UnifiedV22Optimizer))
                and hasattr(optimizer, "record")
            )
        ):
            raise TypeError("optimizer must come from recipe.make_critic_optimizer or recipe.make_optimizers")

        self.recipe, self.optimizer, self.critic = recipe, optimizer, optimizer.critic
        _attach_unified_v22_critic_hook(self.critic, optimizer.record)
        options = recipe._penalty_options(**penalty_overrides)
        self.regularizer = _UnifiedV22PenaltyKernel(record=optimizer.record, **options)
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

    def _verify_critic(self, critic: Any) -> None:
        """Iteratively verify ``critic`` is or wraps the paired critic (0 closures, 0 ref cycles)."""
        if isinstance(critic, nn.Module):
            stack: List[nn.Module] = [critic]
            seen: set[int] = set()
            names = self._names
            while stack:
                mod = stack.pop()
                mid = id(mod)
                if mid in names:
                    return
                if mid in seen:
                    continue
                seen.add(mid)
                for child in mod._modules.values():
                    if isinstance(child, nn.Module):
                        stack.append(child)
        raise TypeError(
            "pass the critic paired with this penalty's optimizer, one of its submodules, "
            "or a module wrapping one of those"
        )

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
            self._verify_critic(critic)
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
        allow_gauge_reuse = output is _first_output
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

        cond_all = (*condition, *condition_kwargs.values())
        can_mix_cond = bool(
            cond_all
            and (not has_batchnorm)
            and (not has_batch_state)
            and 1 < base_b < 8
            and all(
                isinstance(t, torch.Tensor)
                and t.is_floating_point()
                and t.ndim >= 1
                and int(t.shape[0]) == base_b
                for t in cond_all
            )
        )
        live_mix: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        if can_mix_cond:

            def _live_mix(x_m: torch.Tensor) -> torch.Tensor:
                mix_args = tuple(
                    (1.0 / 3.0) * t.detach() + (2.0 / 3.0) * t.detach().roll(1, dims=0)
                    for t in condition
                )
                mix_kwargs = {
                    k: (1.0 / 3.0) * v.detach() + (2.0 / 3.0) * v.detach().roll(1, dims=0)
                    for k, v in condition_kwargs.items()
                }
                return output(critic(x_m, *mix_args, **mix_kwargs))

            live_mix = _live_mix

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
            allow_gauge_reuse=allow_gauge_reuse,
            can_concat_batches=can_concat_batches,
            can_interleave_eval=can_interleave_eval,
            can_slice_batch=can_slice_batch,
            live_rep=live_rep,
            live_slice=live_slice,
            live_mix=live_mix,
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
            unified_v22_ell=float(getattr(record, "t1c_ell_ema", 0.0)),
            unified_v22_ell_initialized=bool(getattr(record, "t1c_ell_initialized", False)),
            unified_v22_chord_phase=float(getattr(record, "t1c_chord_phase", 0.0)),
            unified_v22_thermal_scale=float(getattr(record, "_thermal_scale", 1.0)),
            unified_v22_step_scale=float(getattr(record, "_step_scale", 1.0)),
            unified_v22_ema_grad_sq=float(getattr(record, "ema_grad_sq", 0.0)),
            unified_v22_d_action_acc=float(getattr(record, "d_action_acc", 4.0)),
            unified_v22_d_amort_count=float(getattr(record, "d_amort_count", 0.0)),
            unified_v22_num_charts=0 if getattr(record, "chart_count", None) is None else int(record.chart_count.shape[0]),
            unified_v22_cond_strata=0 if bank is None else len(bank.strata),
        )
        return out


__all__ = [
    "UnifiedV22CriticPenalty",
    "_UnifiedV22PenaltyKernel",
]
