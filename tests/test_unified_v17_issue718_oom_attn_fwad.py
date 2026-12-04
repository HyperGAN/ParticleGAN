"""Regression & verification test suite for Issue #718 (unified_v17 attention fwAD OOM).

Covers all three exact-math fixes for Issue #718:
1. OOM propagation across all 6 fwAD catch sites in ``particlegan/_unified_v17/penalty.py``:
   - ``_run_fwad_call`` (non-attention and attention critics; must never poison ``_critic_attn_cache``
     or retry under ``_FwADSafeAttentionMode``),
   - ``_penalty_lowd_exact``,
   - ``_penalty_highd_batched`` (concat and non-concat / BatchNorm paths),
   - ``_penalty_highd_general``,
   - image ``penalty``.
   Verifies both ``torch.OutOfMemoryError`` and generic OOM ``RuntimeError`` propagate immediately
   without poisoning ``_fwad_unsupported`` or invoking secant fallback, while genuine non-OOM
   fwAD incompatibility still falls back cleanly to ``secant_debiased``.
2. Pre-execution CPU ``TorchDispatchMode`` allocation-budget guard covering:
   - CIFAR-10 ``B=256, 3x32x32`` TransGAN-shaped attention critic (``N=256, H=4``), rejecting the
     ``4B = 1024`` (``1,024 MiB``) stacking regression while keeping Law 2.3 ``k_probes=2``,
   - ``dim <= 1024`` (``B=128, 1x32x32, k_probes=8``), rejecting the ``16B = 2048`` stacking
     regression,
   - Large sequence length ``L > 256`` (``L=512``) Q-chunking in ``_fwad_safe_sdpa``.
3. Checkpointed recomputation invariants:
   - ``BatchNorm2d + Attention`` critic leaves ``bn.training``, ``num_batches_tracked``,
     ``running_mean``, ``running_var``, ``_live_captures``, and ``_in_penalty`` untouched across
     both forward and checkpointed ``.backward()``, matching an uncheckpointed reference,
   - Positional and keyword conditioned attention critics,
   - Zero forbidden ops (``autograd.grad``, ``svd``, ``svdvals``, ``eigh``, ``eigvalsh``, ``pinv``)
     across all attention paths and the secant fallback path,
   - Fresh-object and fresh-subprocess bit-exact checkpoint/resume under
     ``torch.use_deterministic_algorithms(True)``.
4. Exactness of analytical ``_fwad_safe_sdpa`` and ``_fwad_safe_softmax``:
   - FP64 ``torch.autograd.gradcheck`` across plain, causal, bool mask, float additive mask,
     custom ``scale``, ``enable_gqa=True``, asymmetric ``L != S``, partial dual inputs,
     ``F.softmax``, and ``F.log_softmax``,
   - All-``-inf`` masked row finite safety, 0-length sequence safety, ``dropout_p=0.25`` and
     dual ``attn_mask`` fallback safety,
   - Large non-divisible ``L > 256`` (``L=300, S=270`` and ``L=512, S=512``) Q-chunking parity
     against exact FP32 double-backward (CPU FP32 and CUDA BF16), plus manual SAGAN,
   - Non-attention DCGAN fast-path non-regression (``use_attn_mode=False`` still stacks cleanly).
5. CUDA peak-VRAM regression test on a full 3-stage ~11M-param CIFAR-10 TransGAN critic at
   ``B=256``, ``bf16_channels_last``, full ``loss_adv + penalty + backward()`` with
   ``serial_backward=True``, asserting ``peak_allocated < 18 GiB``.
"""
from __future__ import annotations

import copy
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    configure_bf16_autocast,
    get_recipe,
    init,
    unwrap_prior,
)
from particlegan._unified_v17.penalty import (
    _critic_needs_fwad_attn_mode,
    _fwad_dual_context,
)

CUDA_AVAILABLE = torch.cuda.is_available()
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pre-execution Allocation & Matmul Budget Guard (TorchDispatchMode)
# ---------------------------------------------------------------------------


def _dtype_itemsize(dtype: torch.dtype | None, *, fill_value: Any = None) -> int:
    if isinstance(dtype, torch.dtype):
        return int(dtype.itemsize)
    if fill_value is not None:
        if isinstance(fill_value, bool):
            return 1
        if isinstance(fill_value, int):
            return 8
        if isinstance(fill_value, complex):
            return 16
    return int(torch.get_default_dtype().itemsize)


def _broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    a_pad = (1,) * (n - len(a)) + tuple(int(v) for v in a)
    b_pad = (1,) * (n - len(b)) + tuple(int(v) for v in b)
    out: list[int] = []
    for da, db in zip(a_pad, b_pad):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            out.append(max(da, db))
    return tuple(out)


def _matmul_out_shape(a_shape: Sequence[int], b_shape: Sequence[int]) -> tuple[int, ...]:
    sa = tuple(int(v) for v in a_shape)
    sb = tuple(int(v) for v in b_shape)
    if len(sa) == 1 and len(sb) == 1:
        return ()
    if len(sa) == 2 and len(sb) == 1:
        return (sa[0],)
    if len(sa) == 1 and len(sb) == 2:
        return (sb[1],)
    prepend_a = len(sa) == 1
    append_b = len(sb) == 1
    ea = (1, sa[0]) if prepend_a else sa
    eb = (sb[0], 1) if append_b else sb
    batch = _broadcast_shapes(ea[:-2], eb[:-2])
    res = list(batch)
    if not prepend_a:
        res.append(ea[-2])
    if not append_b:
        res.append(eb[-1])
    return tuple(res)


class _AllocationBudgetGuard(TorchDispatchMode):
    """Pre-execution + post-output ``TorchDispatchMode`` enforcing a hard single-tensor byte cap."""

    _FACTORY_SIZE_ARG0 = frozenset({
        torch.ops.aten.zeros,
        torch.ops.aten.empty,
        torch.ops.aten.ones,
        torch.ops.aten.full,
        torch.ops.aten.empty_strided,
    })
    _NEW_FACTORY_SIZE_ARG1 = frozenset({
        torch.ops.aten.new_zeros,
        torch.ops.aten.new_empty,
    })

    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self.max_bytes = int(max_bytes)
        self.max_observed_bytes = 0
        self.max_observed_op = ""
        self.max_observed_shape: tuple[int, ...] = ()

    def _check_budget(
        self,
        op_name: str,
        shape: Sequence[int],
        itemsize: int,
        dtype_desc: Any,
    ) -> None:
        dims = tuple(int(d) for d in shape)
        if any(d < 0 for d in dims):
            return
        numel = math.prod(dims) if dims else 1
        nbytes = int(numel) * int(itemsize)
        if nbytes > self.max_observed_bytes:
            self.max_observed_bytes = nbytes
            self.max_observed_op = op_name
            self.max_observed_shape = dims
        if nbytes > self.max_bytes:
            raise AssertionError(
                f"Allocation/matmul budget exceeded in {op_name}: "
                f"shape={dims}, dtype={dtype_desc}, bytes={nbytes:,} > max_bytes={self.max_bytes:,}"
            )

    def _inspect_result(self, op_name: str, res: Any) -> None:
        if isinstance(res, torch.Tensor):
            self._check_budget(op_name, res.shape, int(res.element_size()), res.dtype)
        elif isinstance(res, (tuple, list)):
            for item in res:
                if isinstance(item, torch.Tensor):
                    self._check_budget(op_name, item.shape, int(item.element_size()), item.dtype)

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None) -> Any:
        kw = kwargs or {}
        pkt = getattr(func, "overloadpacket", func)
        op_name = str(func)

        if pkt in self._FACTORY_SIZE_ARG0:
            size = args[0]
            if isinstance(size, (tuple, list)):
                dtype = kw.get("dtype")
                fill_val = args[1] if pkt is torch.ops.aten.full and len(args) >= 2 else None
                self._check_budget(op_name, size, _dtype_itemsize(dtype, fill_value=fill_val), dtype or "default")
        elif pkt in self._NEW_FACTORY_SIZE_ARG1:
            base, size = args[0], args[1]
            if isinstance(base, torch.Tensor) and isinstance(size, (tuple, list)):
                dtype = kw.get("dtype") or base.dtype
                self._check_budget(op_name, size, _dtype_itemsize(dtype), dtype)
        elif pkt is torch.ops.aten.mm:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
                self._check_budget(op_name, (int(a.shape[0]), int(b.shape[1])), max(a.dtype.itemsize, b.dtype.itemsize), a.dtype)
        elif pkt is torch.ops.aten.bmm:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 3 and b.ndim == 3:
                self._check_budget(
                    op_name,
                    (int(a.shape[0]), int(a.shape[1]), int(b.shape[2])),
                    max(a.dtype.itemsize, b.dtype.itemsize),
                    a.dtype,
                )
        elif pkt is torch.ops.aten.matmul:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                self._check_budget(
                    op_name,
                    _matmul_out_shape(a.shape, b.shape),
                    max(a.dtype.itemsize, b.dtype.itemsize),
                    a.dtype,
                )
        elif pkt is torch.ops.aten.addmm:
            bias, mat1, mat2 = args[0], args[1], args[2]
            if (
                isinstance(bias, torch.Tensor)
                and isinstance(mat1, torch.Tensor)
                and isinstance(mat2, torch.Tensor)
                and mat1.ndim == 2
                and mat2.ndim == 2
            ):
                out_shape = _broadcast_shapes(bias.shape, (int(mat1.shape[0]), int(mat2.shape[1])))
                self._check_budget(
                    op_name,
                    out_shape,
                    max(bias.dtype.itemsize, mat1.dtype.itemsize, mat2.dtype.itemsize),
                    mat1.dtype,
                )

        res = func(*args, **kw)
        self._inspect_result(op_name, res)
        return res


# ---------------------------------------------------------------------------
# Shared Test Critics & Helpers
# ---------------------------------------------------------------------------


def _make_v17_penalty(critic: nn.Module, *, batch_size: int = 8, z_dim: int = 4):
    rec = get_recipe("unified_v17", num_particles=16, z_dim=z_dim, batch_size=batch_size)
    opt_d = rec.make_critic_optimizer(critic)
    pen = rec.make_critic_penalty(opt_d, collect_stats=True)
    return rec, opt_d, pen


def _is_dual_tensor(x: torch.Tensor) -> bool:
    _, tangent = fwAD.unpack_dual(x)
    return tangent is not None


class _OOMOnDualMixin:
    """Mixin raising a configurable OOM exception when invoked with a forward-AD dual tensor."""

    def _init_oom_spy(self, exc_factory: Callable[[], BaseException]) -> None:
        self._exc_factory = exc_factory
        self.dual_calls = 0
        self.non_dual_calls = 0
        self.non_dual_calls_after_oom = 0
        self._oom_raised = False

    def _record_and_maybe_oom(self, x: torch.Tensor) -> None:
        if _is_dual_tensor(x):
            self.dual_calls += 1
            self._oom_raised = True
            raise self._exc_factory()
        self.non_dual_calls += 1
        if self._oom_raised:
            self.non_dual_calls_after_oom += 1


class _NonAttnVecOOMCritic(_OOMOnDualMixin, nn.Module):
    def __init__(self, in_dim: int, exc_factory: Callable[[], BaseException], *, use_bn: bool = False) -> None:
        super().__init__()
        self._init_oom_spy(exc_factory)
        self.fc1 = nn.Linear(in_dim, 16)
        self.bn = nn.BatchNorm1d(16) if use_bn else None
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._record_and_maybe_oom(x)
        h = self.fc1(x)
        if self.bn is not None:
            h = self.bn(h)
        return self.head(F.silu(h)).squeeze(-1)


class _CondVecOOMCritic(_OOMOnDualMixin, nn.Module):
    def __init__(self, in_dim: int, cond_dim: int, exc_factory: Callable[[], BaseException]) -> None:
        super().__init__()
        self._init_oom_spy(exc_factory)
        self.fc_x = nn.Linear(in_dim, 16)
        self.fc_c = nn.Linear(cond_dim, 16)
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        self._record_and_maybe_oom(x)
        return self.head(F.silu(self.fc_x(x) + self.fc_c(c))).squeeze(-1)


class _AttnImgOOMCritic(_OOMOnDualMixin, nn.Module):
    def __init__(self, exc_factory: Callable[[], BaseException]) -> None:
        super().__init__()
        self._init_oom_spy(exc_factory)
        self.stem = nn.Conv2d(3, 16, 4, stride=4)
        self.norm = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48)
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._record_and_maybe_oom(x)
        h = self.norm(self.stem(x).flatten(2).transpose(1, 2))
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.head(out.mean(dim=1)).squeeze(-1)


class _LightTransGANAttnCritic(nn.Module):
    """Lightweight TransGAN-shaped attention critic with exact ``N`` tokens and ``H`` heads for fast CPU budget checks."""

    def __init__(
        self,
        in_ch: int = 3,
        patch_size: int = 2,
        dim: int = 16,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.patch = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 1)
        self.seen_dual_batches: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_dual_tensor(x):
            self.seen_dual_batches.append(int(x.shape[0]))
        h = self.patch(x).flatten(2).transpose(1, 2)
        b, n, c = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        h = h + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        return self.head(h.mean(dim=1)).squeeze(-1)


class _BNAttnCritic(nn.Module):
    """BatchNorm2d + LayerNorm + SDPA critic testing BN/hook isolation during checkpointed recomputation."""

    def __init__(self, dim: int = 8, heads: int = 2, patch: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.stem = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.bn = nn.BatchNorm2d(dim)
        self.ln = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn(self.stem(x))).flatten(2).transpose(1, 2)
        b, n, c = h.shape
        qkv = self.qkv(self.ln(h)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        h = h + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        return self.head(h.mean(dim=1)).squeeze(-1)


class _CondAttnCritic(nn.Module):
    """Conditioned SDPA critic accepting conditioning either positionally or via keyword."""

    def __init__(self, cond_dim: int = 8, dim: int = 8, heads: int = 2, patch: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.stem = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.ln = nn.LayerNorm(dim)
        self.cond_proj = nn.Linear(cond_dim, dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        assert cond is not None
        h = self.stem(x).flatten(2).transpose(1, 2)
        b, n, c = h.shape
        assert int(cond.shape[0]) == b, f"cond batch {cond.shape[0]} != x batch {b}"
        h = self.ln(h) + self.cond_proj(cond).unsqueeze(1)
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        h = h + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        return self.head(h.mean(dim=1)).squeeze(-1)


class _NoFwADOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.tanh(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        t = torch.tanh(x)
        return grad_out * (1.0 - t * t)


class _NoFwADImgCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 8, stride=8)
        self.head = nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _NoFwADOp.apply(self.conv(x)).mean(dim=(2, 3))
        return self.head(h).squeeze(-1)


class _ManualSAGANCritic(nn.Module):
    """Manual ``F.softmax`` self-attention critic (no ``F.scaled_dot_product_attention``)."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, dim, 4, stride=4)
        self.q = nn.Conv2d(dim, dim // 2, 1, bias=False)
        self.k = nn.Conv2d(dim, dim // 2, 1, bias=False)
        self.v = nn.Conv2d(dim, dim, 1, bias=False)
        self.o = nn.Conv2d(dim, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.full((1,), 0.5))
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem(x))
        b, c, hh, ww = h.shape
        q = self.q(h).flatten(2).transpose(1, 2)
        k = self.k(h).flatten(2).transpose(1, 2)
        v = self.v(h).flatten(2).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(q.shape[-1])))
        out = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).reshape(b, c, hh, ww)
        h = h + self.gamma * self.o(out)
        return self.head(h.mean(dim=(2, 3))).squeeze(-1)


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class _FullTransGAND(nn.Module):
    """Realistic 3-stage ~11M-param CIFAR-10 TransGAN critic matching Issue #718."""

    def __init__(self) -> None:
        super().__init__()
        self.p1 = nn.Conv2d(3, 288, 2, stride=2)  # 16x16 = 256 tokens
        self.s1 = nn.ModuleList([_TransformerBlock(288, 4, 4) for _ in range(3)])
        self.d12 = nn.Conv2d(288, 384, 2, stride=2)  # 8x8 = 64 tokens
        self.s2 = nn.ModuleList([_TransformerBlock(384, 4, 4) for _ in range(3)])
        self.d23 = nn.Conv2d(384, 384, 2, stride=2)  # 4x4 = 16 tokens
        self.s3 = nn.ModuleList([_TransformerBlock(384, 4, 4) for _ in range(1)])
        self.norm = nn.LayerNorm(384)
        self.head = nn.Linear(384, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.p1(x).flatten(2).transpose(1, 2)
        for blk in self.s1:
            h = blk(h)
        h = self.d12(h.transpose(1, 2).reshape(-1, 288, 16, 16)).flatten(2).transpose(1, 2)
        for blk in self.s2:
            h = blk(h)
        h = self.d23(h.transpose(1, 2).reshape(-1, 384, 8, 8)).flatten(2).transpose(1, 2)
        for blk in self.s3:
            h = blk(h)
        return self.head(self.norm(h).mean(dim=1))


# ---------------------------------------------------------------------------
# 1. OOM Propagation Across All 6 fwAD Catch Sites (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_cls,exc_msg",
    [
        pytest.param(torch.OutOfMemoryError, "CUDA out of memory. Tried to allocate 1024.00 MiB", id="oom_error"),
        pytest.param(RuntimeError, "CUDA out of memory. Tried to allocate 1024.00 MiB", id="runtime_oom"),
    ],
)
@pytest.mark.parametrize(
    "site",
    [
        "run_fwad_non_attn",
        "run_fwad_attn",
        "lowd_exact",
        "highd_batched_concat",
        "highd_batched_non_concat_bn",
        "highd_general",
        "image_penalty",
    ],
)
def test_issue718_oom_propagates_across_all_six_fwad_sites(
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    exc_cls: type[BaseException],
    exc_msg: str,
) -> None:
    """OOM must never poison ``_critic_attn_cache`` / ``_fwad_unsupported`` or enter secant fallback at any of the 6 sites."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7180)
    exc_factory = lambda: exc_cls(exc_msg)

    def _forbid_secant(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("_eval_secant_debiased_sq must never be called after OOM")

    if site == "run_fwad_non_attn":
        c = _NonAttnVecOOMCritic(32, exc_factory)
        _, _, pen = _make_v17_penalty(c, batch_size=4)
        reg = pen.regularizer
        assert reg._should_use_fwad_attn_mode(c) is False
        x32 = torch.randn((4, 32), generator=rng)
        u32 = torch.randn((4, 32), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            reg._run_fwad_call(c, x32, u32, critic_module=c, use_attn_mode=False)
        assert c.dual_calls == 1, f"expected 1 call without attn-mode retry, got {c.dual_calls}"
        assert reg._critic_attn_cache.get(c) is False, "_critic_attn_cache was poisoned on OOM"
        assert id(c) not in reg._fwad_unsupported
    elif site == "run_fwad_attn":
        c = _AttnImgOOMCritic(exc_factory)
        _, _, pen = _make_v17_penalty(c, batch_size=4)
        reg = pen.regularizer
        assert reg._should_use_fwad_attn_mode(c) is True
        x_img = torch.randn((4, 3, 16, 16), generator=rng)
        u_img = torch.randn((4, 3, 16, 16), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            reg._run_fwad_call(c, x_img, u_img, critic_module=c, use_attn_mode=True)
        assert c.dual_calls == 1
        assert id(c) not in reg._fwad_unsupported
    elif site == "lowd_exact":
        c = _NonAttnVecOOMCritic(4, exc_factory)
        _, _, pen = _make_v17_penalty(c, batch_size=6)
        monkeypatch.setattr(pen.regularizer, "_eval_secant_debiased_sq", _forbid_secant)
        xr4 = torch.randn((6, 4), generator=rng)
        xf4 = torch.randn((6, 4), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            _ = pen(c, xr4, xf4)
        assert c.dual_calls == 1
        assert c.non_dual_calls_after_oom == 0
        assert id(c) not in pen.regularizer._fwad_unsupported
        assert pen.regularizer._critic_attn_cache.get(c) is False
    elif site == "highd_batched_concat":
        c = _NonAttnVecOOMCritic(32, exc_factory, use_bn=False)
        _, _, pen = _make_v17_penalty(c, batch_size=6)
        monkeypatch.setattr(pen.regularizer, "_eval_secant_debiased_sq", _forbid_secant)
        xr32 = torch.randn((6, 32), generator=rng)
        xf32 = torch.randn((6, 32), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            _ = pen(c, xr32, xf32)
        assert c.dual_calls == 1
        assert c.non_dual_calls_after_oom == 0, "inline secant fallback ran after OOM in _penalty_highd_batched (concat)"
        assert id(c) not in pen.regularizer._fwad_unsupported
        assert pen.regularizer._critic_attn_cache.get(c) is False
    elif site == "highd_batched_non_concat_bn":
        c = _NonAttnVecOOMCritic(32, exc_factory, use_bn=True)
        _, _, pen = _make_v17_penalty(c, batch_size=6)
        monkeypatch.setattr(pen.regularizer, "_eval_secant_debiased_sq", _forbid_secant)
        xr32 = torch.randn((6, 32), generator=rng)
        xf32 = torch.randn((6, 32), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            _ = pen(c, xr32, xf32)
        assert c.dual_calls == 1
        assert c.non_dual_calls_after_oom == 0, "inline secant fallback ran after OOM in _penalty_highd_batched (non-concat)"
        assert id(c) not in pen.regularizer._fwad_unsupported
        assert pen.regularizer._critic_attn_cache.get(c) is False
    elif site == "highd_general":
        c = _CondVecOOMCritic(32, 4, exc_factory)
        _, _, pen = _make_v17_penalty(c, batch_size=6)
        monkeypatch.setattr(pen.regularizer, "_eval_secant_debiased_sq", _forbid_secant)
        xr32 = torch.randn((6, 32), generator=rng)
        xf32 = torch.randn((6, 32), generator=rng)
        cond4 = torch.randn((6, 4), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            _ = pen(c, xr32, xf32, cond4)
        assert c.dual_calls == 1
        assert c.non_dual_calls_after_oom == 0
        assert id(c) not in pen.regularizer._fwad_unsupported
        assert pen.regularizer._critic_attn_cache.get(c) is False
    else:
        assert site == "image_penalty"
        c = _AttnImgOOMCritic(exc_factory)
        _, _, pen = _make_v17_penalty(c, batch_size=4)
        monkeypatch.setattr(pen.regularizer, "_eval_secant_debiased_sq", _forbid_secant)
        xr_img = torch.randn((4, 3, 32, 32), generator=rng)
        xf_img = torch.randn((4, 3, 32, 32), generator=rng)
        with pytest.raises(exc_cls, match="out of memory"):
            _ = pen(c, xr_img, xf_img)
        assert c.dual_calls == 1
        assert c.non_dual_calls_after_oom == 0
        assert id(c) not in pen.regularizer._fwad_unsupported


def test_issue718_genuine_fwad_incompatibility_still_falls_back_to_secant() -> None:
    """Negative control: genuine non-OOM ``NotImplementedError`` still cleanly falls back to ``secant_debiased``."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7181)
    c_nf = _NoFwADImgCritic()
    _, _, pen = _make_v17_penalty(c_nf, batch_size=4)
    xr = torch.randn((4, 3, 32, 32), generator=rng)
    xf = torch.randn((4, 3, 32, 32), generator=rng)
    val = pen(c_nf, xr, xf)
    val.backward()
    assert pen.last_stats["grad_mode"] == "secant_debiased"
    assert id(c_nf) in pen.regularizer._fwad_unsupported
    assert torch.isfinite(val) and all(torch.isfinite(p.grad).all() for p in c_nf.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# 2. CPU Allocation-Budget & Saved-Tensor Guards (TorchDispatchMode + saved_tensors_hooks)
# ---------------------------------------------------------------------------


def test_issue718_cpu_allocation_budget_transgan_b256() -> None:
    """CIFAR-10 ``B=256, 3x32x32`` TransGAN-shaped attention critic must never allocate the ``4B`` (1,024 MiB) tensor."""
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(7182)

    critic_32 = _LightTransGANAttnCritic(in_ch=3, patch_size=2, dim=16, heads=4)
    _, _, pen_32 = _make_v17_penalty(critic_32, batch_size=256)
    seen_k: list[int] = []
    orig_eval = pen_32.regularizer._eval_fwad_debiased_sq

    def _spy_eval(*a: Any, **kw: Any) -> torch.Tensor:
        seen_k.append(int(kw["k_probes"]))
        return orig_eval(*a, **kw)

    pen_32.regularizer._eval_fwad_debiased_sq = _spy_eval  # type: ignore[method-assign]

    xr_256 = torch.randn((256, 3, 32, 32), generator=rng)
    xf_256 = torch.randn((256, 3, 32, 32), generator=rng)

    # Populate live endpoint captures first (matching GANTrainer / HyperGAN critic step),
    # so saved_tensors_hooks strictly measures what penalty() itself retains in the autograd graph.
    _dr = critic_32(xr_256)
    _df = critic_32(xf_256)

    # 300 MiB budget catches both 4B (1,024 MiB) and 2B (512 MiB) regressions before execution!
    guard_256 = _AllocationBudgetGuard(max_bytes=300 * 1024 * 1024)
    saved_attn_shapes: list[tuple[int, ...]] = []

    def _pack(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 2 and t.shape[-2:] == (256, 256):
            saved_attn_shapes.append(tuple(int(d) for d in t.shape))
        return t

    with guard_256:
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            val_32 = pen_32(critic_32, xr_256, xf_256)
        (F.softplus(-_dr).mean() + F.softplus(_df).mean() + val_32).backward()

    assert pen_32.last_stats["grad_mode"] == "fwad_debiased"
    assert pen_32.last_stats["live_endpoints_reused"] is True
    assert seen_k == [2], f"Law 2.3 k_probes changed: expected [2], got {seen_k}"
    assert critic_32.seen_dual_batches and max(critic_32.seen_dual_batches) <= 256, (
        f"Expected chunked dual batch <= 256, saw {critic_32.seen_dual_batches}"
    )
    assert not saved_attn_shapes, (
        f"Expected zero [*, 256, 256] attention matrices retained after penalty() forward, found {saved_attn_shapes}"
    )
    assert torch.isfinite(val_32)
    assert all(torch.isfinite(p.grad).all() for p in critic_32.parameters() if p.grad is not None)


def test_issue718_cpu_allocation_budget_dim1024_no_16b_stack() -> None:
    """``dim <= 1024`` (``B=128, 1x32x32, k_probes=8``) must never stack ``16B = 2,048`` dual samples."""
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(71820)

    critic_1024 = _LightTransGANAttnCritic(in_ch=1, patch_size=4, dim=16, heads=4)
    _, _, pen_1024 = _make_v17_penalty(critic_1024, batch_size=128)
    seen_k_1024: list[int] = []
    orig_eval_1024 = pen_1024.regularizer._eval_fwad_debiased_sq

    def _spy_eval_1024(*a: Any, **kw: Any) -> torch.Tensor:
        seen_k_1024.append(int(kw["k_probes"]))
        return orig_eval_1024(*a, **kw)

    pen_1024.regularizer._eval_fwad_debiased_sq = _spy_eval_1024  # type: ignore[method-assign]

    xr_128 = torch.randn((128, 1, 32, 32), generator=rng)
    xf_128 = torch.randn((128, 1, 32, 32), generator=rng)
    # 32 MiB budget catches 16B (128 MiB) and 8B (64 MiB) probe-stacking regressions!
    guard_1024 = _AllocationBudgetGuard(max_bytes=32 * 1024 * 1024)
    with guard_1024:
        val_1024 = pen_1024(critic_1024, xr_128, xf_128)
        val_1024.backward()
    assert pen_1024.last_stats["grad_mode"] == "fwad_debiased"
    assert seen_k_1024 == [8], f"Law 2.3 k_probes changed for dim<=1024: got {seen_k_1024}"
    assert critic_1024.seen_dual_batches and max(critic_1024.seen_dual_batches) <= 256, (
        f"Expected dual batch <= 256 (no 16B probe stacking), saw {critic_1024.seen_dual_batches}"
    )
    assert torch.isfinite(val_1024)


def test_issue718_cpu_sdpa_zero_saved_attn_matrix_and_large_seq_qchunk() -> None:
    """Analytical ``_fwad_safe_sdpa`` saves zero ``[B, H, L, S]`` tensors and Q-chunks large sequences ``L > 256``."""
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(71821)

    # 1. Verify zero [B, H, L, S] attention matrices are saved for backward even at L=64 (single-shot)
    q_s = torch.randn((2, 4, 64, 8), generator=rng, requires_grad=True)
    k_s = torch.randn((2, 4, 64, 8), generator=rng, requires_grad=True)
    v_s = torch.randn((2, 4, 64, 8), generator=rng, requires_grad=True)
    saved_64: list[tuple[int, ...]] = []

    def _pack_64(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 2 and t.shape[-2:] == (64, 64):
            saved_64.append(tuple(int(d) for d in t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack_64, lambda t: t), _fwad_dual_context(True):
        out_s = F.scaled_dot_product_attention(
            fwAD.make_dual(q_s, torch.randn_like(q_s)),
            fwAD.make_dual(k_s, torch.randn_like(k_s)),
            fwAD.make_dual(v_s, torch.randn_like(v_s)),
        )
        _, tang_s = fwAD.unpack_dual(out_s)
    tang_s.square().mean().backward()
    assert not saved_64, f"_fwad_safe_sdpa saved [*, 64, 64] attention tensors for backward: {saved_64}"

    # 2. Large sequence length L = 512, S = 512: full [4, 2, 512, 512] FP32 = 8 MiB; Q-chunking (q_blk <= 128) <= 2 MiB!
    q = torch.randn((4, 2, 512, 8), generator=rng, requires_grad=True)
    k = torch.randn((4, 2, 512, 8), generator=rng, requires_grad=True)
    v = torch.randn((4, 2, 512, 8), generator=rng, requires_grad=True)
    vq = torch.randn((4, 2, 512, 8), generator=rng)
    vk = torch.randn((4, 2, 512, 8), generator=rng)
    vv = torch.randn((4, 2, 512, 8), generator=rng)
    guard_seq = _AllocationBudgetGuard(max_bytes=4 * 1024 * 1024)  # 4 MiB < 8 MiB full [4,2,512,512] FP32
    with guard_seq:
        with _fwad_dual_context(True):
            out = F.scaled_dot_product_attention(
                fwAD.make_dual(q, vq),
                fwAD.make_dual(k, vk),
                fwAD.make_dual(v, vv),
            )
            _, tang = fwAD.unpack_dual(out)
        loss_seq = tang.square().mean()
        loss_seq.backward()
    assert torch.isfinite(loss_seq)
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))


# ---------------------------------------------------------------------------
# 3. Checkpointed Recomputation Invariants (CPU)
# ---------------------------------------------------------------------------


def test_issue718_bn_attention_checkpointed_recomputation_invariants() -> None:
    """BN + Attention critic must preserve BN stats/mode and avoid hook pollution during checkpointed backward."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7183)
    critic = _BNAttnCritic(dim=8, heads=2, patch=8)
    critic.train()
    # B=144, 3x32x32 (dim=3072, k_probes=2) -> k_eff * b_p = 288 > 128, exercising chunked checkpointing even with BN.
    xr = torch.randn((144, 3, 32, 32), generator=rng)
    xf = torch.randn((144, 3, 32, 32), generator=rng) + 3.0

    # Warm up BN stats so eval != train is non-trivial
    _ = critic(xr)
    tracked_before = int(critic.bn.num_batches_tracked.item())
    rm_before = critic.bn.running_mean.detach().clone()
    rv_before = critic.bn.running_var.detach().clone()

    _, opt_d, pen = _make_v17_penalty(critic, batch_size=144)
    critic.zero_grad(set_to_none=True)
    pen_val = pen(critic, xr, xf)

    # Check invariants after forward (before backward)
    assert critic.bn.training is True
    assert int(critic.bn.num_batches_tracked.item()) == tracked_before
    assert torch.equal(critic.bn.running_mean, rm_before)
    assert torch.equal(critic.bn.running_var, rv_before)
    assert len(opt_d.record._live_captures) == 0
    assert opt_d.record._in_penalty is False

    # Backward triggers checkpoint recomputation after penalty() exited its try/finally!
    pen_val.backward()
    assert pen.last_stats["grad_mode"] == "fwad_debiased"
    assert critic.bn.training is True
    assert int(critic.bn.num_batches_tracked.item()) == tracked_before, "BN num_batches_tracked mutated during backward recomputation!"
    assert torch.equal(critic.bn.running_mean, rm_before), "BN running_mean mutated during backward recomputation!"
    assert torch.equal(critic.bn.running_var, rv_before), "BN running_var mutated during backward recomputation!"
    assert len(opt_d.record._live_captures) == 0, "_live_captures polluted during checkpointed backward!"
    assert opt_d.record._in_penalty is False, "_in_penalty left True after checkpointed backward!"
    assert torch.isfinite(pen_val)
    assert all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None)

    # Verify checkpointed recomputation used BN.eval() (not BN.train() batch stats) at the exact chunked B=144:
    critic_eval = copy.deepcopy(critic)
    critic_eval.zero_grad(set_to_none=True)
    critic_eval.eval()
    _, _, pen_eval = _make_v17_penalty(critic_eval, batch_size=144)
    val_eval = pen_eval(critic_eval, xr, xf)
    val_eval.backward()
    assert abs(float(pen_val.item()) - float(val_eval.item())) < 1e-6
    for (na, pa_p), (nb, pb_p) in zip(critic.named_parameters(), critic_eval.named_parameters()):
        assert na == nb
        if pa_p.grad is not None or pb_p.grad is not None:
            assert torch.allclose(pa_p.grad, pb_p.grad, atol=1e-5, rtol=1e-5), (
                f"Checkpointed BN.train() vs BN.eval() grad mismatch on {na}"
            )


@pytest.mark.parametrize("as_kwarg", [False, True])
def test_issue718_conditioned_attention_critic_chunked_checkpoint(as_kwarg: bool) -> None:
    """Positional and keyword conditioned SDPA critics must work cleanly under chunked checkpointing."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7184)
    critic = _CondAttnCritic(cond_dim=8, dim=8, heads=2, patch=8)
    _, _, pen = _make_v17_penalty(critic, batch_size=144)
    xr = torch.randn((144, 3, 32, 32), generator=rng)
    xf = torch.randn((144, 3, 32, 32), generator=rng)
    cond = torch.randn((144, 8), generator=rng)

    critic.zero_grad(set_to_none=True)
    val = pen(critic, xr, xf, cond=cond) if as_kwarg else pen(critic, xr, xf, cond)
    val.backward()
    assert pen.last_stats["grad_mode"] == "fwad_debiased"
    assert torch.isfinite(val)
    assert all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None)


def test_issue718_zero_forbidden_ops_across_attention_and_secant_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime spy forbidding autograd.grad/svd/eigh/pinv across all attention regimes and secant fallback."""
    torch.set_num_threads(1)

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("forbidden primitive invoked inside unified_v17 penalty!")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _forbid)
    monkeypatch.setattr(torch.linalg, "eigh", _forbid)
    monkeypatch.setattr(torch.linalg, "svd", _forbid)
    monkeypatch.setattr(torch.linalg, "svdvals", _forbid)
    monkeypatch.setattr(torch.linalg, "pinv", _forbid)
    monkeypatch.setattr(torch, "svd", _forbid)

    rng = torch.Generator().manual_seed(7185)

    # 1. Unconditioned chunked image SDPA critic (B=144, 3x32x32 -> k_eff * 2B = 576)
    c_img = _LightTransGANAttnCritic(in_ch=3, patch_size=8, dim=8, heads=2)
    _, _, p_img = _make_v17_penalty(c_img, batch_size=144)
    xr_144 = torch.randn((144, 3, 32, 32), generator=rng)
    xf_144 = torch.randn((144, 3, 32, 32), generator=rng)
    v_img = p_img(c_img, xr_144, xf_144)
    v_img.backward()
    assert p_img.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_img)

    # 2. Conditioned image SDPA critic
    c_cond = _CondAttnCritic(cond_dim=4, dim=8, heads=2, patch=8)
    _, _, p_cond = _make_v17_penalty(c_cond, batch_size=144)
    v_cond = p_cond(c_cond, xr_144, xf_144, torch.randn((144, 4), generator=rng))
    v_cond.backward()
    assert p_cond.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_cond)

    # 3. BN + Attention critic
    c_bn = _BNAttnCritic(dim=8, heads=2, patch=8)
    _, _, p_bn = _make_v17_penalty(c_bn, batch_size=144)
    v_bn = p_bn(c_bn, xr_144, xf_144)
    v_bn.backward()
    assert p_bn.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_bn)

    # 4. Manual F.softmax SAGAN critic
    c_sagan = _ManualSAGANCritic(dim=8)
    _, _, p_sagan = _make_v17_penalty(c_sagan, batch_size=32)
    xr_32 = torch.randn((32, 3, 16, 16), generator=rng)
    xf_32 = torch.randn((32, 3, 16, 16), generator=rng)
    v_sagan = p_sagan(c_sagan, xr_32, xf_32)
    v_sagan.backward()
    assert p_sagan.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_sagan)

    # 5. Sequence Transformer critic (_penalty_highd_batched & _penalty_highd_general)
    class _SeqTransCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True)
            self.head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
            h = self.enc(x.view(x.shape[0], 4, 8))
            if c is not None:
                h = h + c.unsqueeze(1)
            return self.head(h.mean(dim=1)).squeeze(-1)

    c_seq = _SeqTransCritic()
    _, _, p_seq = _make_v17_penalty(c_seq, batch_size=32)
    x_seq_r = torch.randn((32, 32), generator=rng)
    x_seq_f = torch.randn((32, 32), generator=rng)
    v_seq_b = p_seq(c_seq, x_seq_r, x_seq_f)
    v_seq_b.backward()
    assert p_seq.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_seq_b)
    v_seq_g = p_seq(c_seq, x_seq_r, x_seq_f, torch.randn((32, 8), generator=rng))
    v_seq_g.backward()
    assert p_seq.last_stats["grad_mode"] == "fwad_debiased" and torch.isfinite(v_seq_g)

    # 6. Low-D attention critic (_penalty_lowd_exact, dim=8 <= 16)
    class _LowDAttnCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(4, 12)
            self.head = nn.Linear(4, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x.view(x.shape[0], 2, 4)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            out = F.scaled_dot_product_attention(q, k, v)
            return self.head(out.mean(dim=1)).squeeze(-1)

    c_ld = _LowDAttnCritic()
    _, _, p_ld = _make_v17_penalty(c_ld, batch_size=16)
    v_ld = p_ld(c_ld, torch.randn((16, 8), generator=rng), torch.randn((16, 8), generator=rng))
    v_ld.backward()
    assert p_ld.last_stats["grad_mode"] == "fwad_exact" and torch.isfinite(v_ld)

    # 7. Genuine secant fallback path (_eval_secant_debiased_sq)
    c_nf = _NoFwADImgCritic()
    _, _, p_nf = _make_v17_penalty(c_nf, batch_size=32)
    v_nf = p_nf(c_nf, xr_32, xf_32)
    v_nf.backward()
    assert p_nf.last_stats["grad_mode"] == "secant_debiased" and torch.isfinite(v_nf)


def test_issue718_transformer_fresh_object_and_subprocess_checkpoint_resume_bit_exact() -> None:
    """Fresh-object & fresh-subprocess resume on a chunked SDPA+LN critic must be bit-exact under deterministic mode."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        def _make_trainer() -> GANTrainer:
            gen = nn.Sequential(
                nn.Linear(4, 16 * 4 * 4),
                nn.SiLU(),
                nn.Unflatten(1, (16, 4, 4)),
                nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(4, 1, 4, stride=2, padding=1),  # 1x32x32 (dim=1024, k_probes=8)
            )
            disc = _LightTransGANAttnCritic(in_ch=1, patch_size=8, dim=8, heads=2)
            prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
            init.deterministic_orthogonal_(gen, seed=71, strict=False)
            init.deterministic_orthogonal_(disc, seed=72, strict=False)
            init.deterministic_orthogonal_(prior, seed=73)
            rec = get_recipe("unified_v17").replace(
                z_dim=4,
                num_particles=16,
                prior_kind="mog",
                training_precision="float32",
            )
            return GANTrainer(rec, gen, disc, prior=prior, seed=0, penalty_options={"collect_stats": True})

        rng = torch.Generator().manual_seed(7186)
        # B=80, 1x32x32 (dim=1024, k_probes=8) -> k_eff * 2B = 1280, guaranteeing chunked checkpointing runs!
        batches = [torch.randn((80, 1, 32, 32), generator=rng) for _ in range(4)]

        tr_full = _make_trainer()
        tr_split = _make_trainer()
        for b in batches[:2]:
            tr_full.step(b)
            tr_split.step(b)

        ckpt = copy.deepcopy(tr_split.state_dict())
        tr_resumed = _make_trainer()
        tr_resumed.load_state_dict(ckpt)
        for idx_b, b in enumerate(batches[2:]):
            tr_full.step(b, collect_stats=(idx_b == 1))
            tr_resumed.step(b, collect_stats=(idx_b == 1))

        assert tr_resumed.penalty.last_stats["grad_mode"] == "fwad_debiased"
        for pa, pb in zip(tr_full.G.parameters(), tr_resumed.G.parameters()):
            assert torch.equal(pa, pb)
        for pa, pb in zip(tr_full.D.parameters(), tr_resumed.D.parameters()):
            assert torch.equal(pa, pb)
        assert torch.equal(unwrap_prior(tr_full.prior).z, unwrap_prior(tr_resumed.prior).z)
        assert tr_full.opt_d.record.ema_grad_sq == tr_resumed.opt_d.record.ema_grad_sq
        assert tr_full.opt_d.record.ema_margin == tr_resumed.opt_d.record.ema_margin

        # Fresh-subprocess bit-exact resume
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "ckpt.pt"
            batch_path = Path(td) / "batches.pt"
            out_path = Path(td) / "out.pt"
            torch.save(ckpt, ckpt_path)
            torch.save(batches[2:], batch_path)

            script = (
                "import sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "import torch\n"
                "from torch import nn\n"
                "import torch.nn.functional as F\n"
                "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior\n"
                "torch.use_deterministic_algorithms(True)\n"
                "torch.set_num_threads(1)\n"
                "class _C(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.heads = 2\n"
                "        self.patch = nn.Conv2d(1, 8, kernel_size=8, stride=8)\n"
                "        self.norm1 = nn.LayerNorm(8)\n"
                "        self.qkv = nn.Linear(8, 24)\n"
                "        self.proj = nn.Linear(8, 8)\n"
                "        self.head = nn.Linear(8, 1)\n"
                "    def forward(self, x):\n"
                "        h = self.patch(x).flatten(2).transpose(1, 2)\n"
                "        b, n, c = h.shape\n"
                "        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)\n"
                "        q, k, v = qkv.unbind(0)\n"
                "        attn = F.scaled_dot_product_attention(q, k, v)\n"
                "        h = h + self.proj(attn.transpose(1, 2).reshape(b, n, c))\n"
                "        return self.head(h.mean(dim=1)).squeeze(-1)\n"
                "gen = nn.Sequential(\n"
                "    nn.Linear(4, 16 * 4 * 4), nn.SiLU(), nn.Unflatten(1, (16, 4, 4)),\n"
                "    nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1), nn.SiLU(),\n"
                "    nn.ConvTranspose2d(8, 4, 4, stride=2, padding=1), nn.SiLU(),\n"
                "    nn.ConvTranspose2d(4, 1, 4, stride=2, padding=1),\n"
                ")\n"
                "disc = _C()\n"
                "prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)\n"
                "init.deterministic_orthogonal_(gen, seed=71, strict=False)\n"
                "init.deterministic_orthogonal_(disc, seed=72, strict=False)\n"
                "init.deterministic_orthogonal_(prior, seed=73)\n"
                "rec = get_recipe('unified_v17').replace(z_dim=4, num_particles=16, prior_kind='mog', training_precision='float32')\n"
                "tr = GANTrainer(rec, gen, disc, prior=prior, seed=0, penalty_options={'collect_stats': True})\n"
                f"tr.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))\n"
                f"for b in torch.load({str(batch_path)!r}, weights_only=False):\n"
                "    tr.step(b)\n"
                "torch.save({\n"
                "    'g': [p.detach().clone() for p in tr.G.parameters()],\n"
                "    'd': [p.detach().clone() for p in tr.D.parameters()],\n"
                "    'z': unwrap_prior(tr.prior).z.detach().clone(),\n"
                "    'ema_grad_sq': float(tr.opt_d.record.ema_grad_sq),\n"
                "    'ema_margin': float(tr.opt_d.record.ema_margin),\n"
                f"}}, {str(out_path)!r})\n"
            )
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
            res = torch.load(out_path, weights_only=False)
            for pa, pb in zip(tr_full.G.parameters(), res["g"]):
                assert torch.equal(pa.detach(), pb)
            for pa, pb in zip(tr_full.D.parameters(), res["d"]):
                assert torch.equal(pa.detach(), pb)
            assert torch.equal(unwrap_prior(tr_full.prior).z.detach(), res["z"])
            assert tr_full.opt_d.record.ema_grad_sq == res["ema_grad_sq"]
            assert tr_full.opt_d.record.ema_margin == res["ema_margin"]
    finally:
        torch.use_deterministic_algorithms(prev_det)


# ---------------------------------------------------------------------------
# 4. Analytical _fwad_safe_sdpa & _fwad_safe_softmax Exactness (CPU + CUDA)
# ---------------------------------------------------------------------------


def test_issue718_fp64_gradcheck_sdpa_and_softmax_all_modes() -> None:
    """FP64 finite-difference ``gradcheck`` of forward-over-reverse SDPA & softmax across all supported options."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7187)

    def _sdpa_gradcheck(
        *,
        l_len: int = 4,
        s_len: int = 4,
        hq: int = 2,
        hk: int = 2,
        d_h: int = 4,
        is_causal: bool = False,
        mask_kind: str = "none",
        scale: float | None = None,
        enable_gqa: bool = False,
        dual_mask_flags: tuple[bool, bool, bool] = (True, True, True),
    ) -> None:
        qp = torch.randn((2, hq, l_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)
        qt = torch.randn((2, hq, l_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)
        kp = torch.randn((2, hk, s_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)
        kt = torch.randn((2, hk, s_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)
        vp = torch.randn((2, hk, s_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)
        vt = torch.randn((2, hk, s_len, d_h), dtype=torch.float64, generator=rng, requires_grad=True)

        attn_mask: torch.Tensor | None = None
        if mask_kind == "bool_2d":
            attn_mask = torch.tril(torch.ones((l_len, s_len), dtype=torch.bool))
            attn_mask[0, 0] = True
        elif mask_kind == "bool_4d":
            m = torch.ones((2, 1, l_len, s_len), dtype=torch.bool)
            m[0, 0, 1, -1] = False
            m[1, 0, -1, 0] = False
            attn_mask = m
        elif mask_kind == "float_2d":
            attn_mask = torch.randn((l_len, s_len), dtype=torch.float64, generator=rng) * 0.5
        elif mask_kind == "float_4d":
            attn_mask = torch.randn((2, 1, l_len, s_len), dtype=torch.float64, generator=rng) * 0.5

        use_qt, use_kt, use_vt = dual_mask_flags

        def _fn(qp_i, qt_i, kp_i, kt_i, vp_i, vt_i):
            with _fwad_dual_context(True):
                q_in = fwAD.make_dual(qp_i, qt_i) if use_qt else qp_i
                k_in = fwAD.make_dual(kp_i, kt_i) if use_kt else kp_i
                v_in = fwAD.make_dual(vp_i, vt_i) if use_vt else vp_i
                kw: dict[str, Any] = {"attn_mask": attn_mask, "is_causal": is_causal, "scale": scale}
                if enable_gqa:
                    kw["enable_gqa"] = True
                out = F.scaled_dot_product_attention(q_in, k_in, v_in, **kw)
                op, ot = fwAD.unpack_dual(out)
            return op, (torch.zeros_like(op) if ot is None else ot)

        inputs = (
            qp,
            qt if use_qt else qt.detach(),
            kp,
            kt if use_kt else kt.detach(),
            vp,
            vt if use_vt else vt.detach(),
        )
        assert torch.autograd.gradcheck(_fn, inputs, eps=1e-6, atol=1e-4, rtol=1e-3)

    _sdpa_gradcheck()
    _sdpa_gradcheck(is_causal=True, scale=0.37)
    _sdpa_gradcheck(l_len=5, s_len=7, mask_kind="bool_2d")
    _sdpa_gradcheck(l_len=4, s_len=5, mask_kind="bool_4d")
    _sdpa_gradcheck(l_len=5, s_len=6, mask_kind="float_2d")
    _sdpa_gradcheck(l_len=4, s_len=6, mask_kind="float_4d")
    _sdpa_gradcheck(hq=4, hk=2, is_causal=True, enable_gqa=True)
    _sdpa_gradcheck(dual_mask_flags=(True, False, False))
    _sdpa_gradcheck(dual_mask_flags=(False, False, True))

    # Standalone F.softmax and F.log_softmax gradcheck (dim=-1 and dim=1)
    for is_log in (False, True):
        for dim in (-1, 1):
            xp = torch.randn((2, 4, 5), dtype=torch.float64, generator=rng, requires_grad=True)
            xt = torch.randn((2, 4, 5), dtype=torch.float64, generator=rng, requires_grad=True)

            def _sm_fn(xp_i, xt_i, _is_log=is_log, _dim=dim):
                with _fwad_dual_context(True):
                    xd = fwAD.make_dual(xp_i, xt_i)
                    out = F.log_softmax(xd, dim=_dim) if _is_log else F.softmax(xd, dim=_dim)
                    op, ot = fwAD.unpack_dual(out)
                return op, ot

            assert torch.autograd.gradcheck(_sm_fn, (xp, xt), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_issue718_sdpa_edge_cases_all_masked_zero_len_dropout_and_dual_mask() -> None:
    """All-``-inf`` masked rows, 0-length sequences, ``dropout_p > 0``, and dual ``attn_mask`` stay finite & crash-free."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7188)

    # 1. All-masked row (all False in bool mask -> all -inf scores): must NOT produce NaN in forward or backward!
    q = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    k = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    v = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    vq = torch.randn((2, 2, 4, 8), generator=rng)
    vk = torch.randn((2, 2, 4, 8), generator=rng)
    vv = torch.randn((2, 2, 4, 8), generator=rng)
    bool_mask = torch.ones((4, 4), dtype=torch.bool)
    bool_mask[0, :] = False  # entire row 0 masked out
    with _fwad_dual_context(True):
        out = F.scaled_dot_product_attention(
            fwAD.make_dual(q, vq),
            fwAD.make_dual(k, vk),
            fwAD.make_dual(v, vv),
            attn_mask=bool_mask,
        )
        op, ot = fwAD.unpack_dual(out)
    assert torch.isfinite(op).all() and torch.isfinite(ot).all(), "NaN/Inf on all-masked row in SDPA forward!"
    (op.square().mean() + ot.square().mean()).backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v)), "NaN/Inf grad on all-masked row in SDPA backward!"

    # 2. 0-length sequence edge case (L=0 and S=0)
    for l_len, s_len in ((0, 4), (4, 0)):
        q0 = torch.randn((2, 2, l_len, 8), requires_grad=True)
        k0 = torch.randn((2, 2, s_len, 8), requires_grad=True)
        v0 = torch.randn((2, 2, s_len, 8), requires_grad=True)
        with _fwad_dual_context(True):
            out0 = F.scaled_dot_product_attention(
                fwAD.make_dual(q0, torch.zeros_like(q0)),
                fwAD.make_dual(k0, torch.zeros_like(k0)),
                fwAD.make_dual(v0, torch.zeros_like(v0)),
            )
            op0, ot0 = fwAD.unpack_dual(out0)
        assert op0.shape == (2, 2, l_len, 8)
        assert ot0 is None or ot0.shape == (2, 2, l_len, 8)

    # 3. dropout_p > 0 fallback safety
    q_d = torch.randn((2, 2, 6, 8), generator=rng, requires_grad=True)
    k_d = torch.randn((2, 2, 6, 8), generator=rng, requires_grad=True)
    v_d = torch.randn((2, 2, 6, 8), generator=rng, requires_grad=True)
    with _fwad_dual_context(True):
        out_d = F.scaled_dot_product_attention(
            fwAD.make_dual(q_d, torch.randn_like(q_d)),
            k_d,
            v_d,
            dropout_p=0.25,
        )
        _, ot_d = fwAD.unpack_dual(out_d)
    ot_d.square().mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q_d, k_d, v_d))

    # 4. Dual attn_mask (carries tangent & requires_grad) delegates cleanly without dropping mask tangent!
    q_m = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    k_m = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    v_m = torch.randn((2, 2, 4, 8), generator=rng, requires_grad=True)
    m_p = torch.randn((2, 1, 4, 4), generator=rng, requires_grad=True)
    m_t = torch.randn((2, 1, 4, 4), generator=rng)
    with _fwad_dual_context(True):
        out_m = F.scaled_dot_product_attention(
            q_m,
            k_m,
            v_m,
            attn_mask=fwAD.make_dual(m_p, m_t),
        )
        _, ot_m = fwAD.unpack_dual(out_m)
    assert ot_m is not None and float(ot_m.abs().max().item()) > 1e-6, "dual attn_mask tangent was dropped!"
    ot_m.square().mean().backward()
    assert m_p.grad is not None and torch.isfinite(m_p.grad).all()


@pytest.mark.parametrize("l_len,s_len,is_causal", [(300, 270, False), (512, 512, True)])
def test_issue718_large_seq_qchunk_exact_vs_double_backward_cpu(
    l_len: int,
    s_len: int,
    is_causal: bool,
) -> None:
    """Q-chunked SDPA for ``L > 256`` (including non-divisible ``L=300, S=270``) matches exact FP32 double-backward."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.set_num_threads(2)
    torch.manual_seed(7189)
    b, h, d_h = 2, 2, 8

    class _LargeSeqSDPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wq = nn.Linear(d_h, d_h, bias=False)
            self.wk = nn.Linear(d_h, d_h, bias=False)
            self.wv = nn.Linear(d_h, d_h, bias=False)

        def forward(self, xq: torch.Tensor, xk: torch.Tensor) -> torch.Tensor:
            q = self.wq(xq)
            k = self.wk(xk)
            v = self.wv(xk)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            return out.mean(dim=(1, 2, 3))

    m_fw = _LargeSeqSDPA()
    m_ref = copy.deepcopy(m_fw)
    xq = torch.randn((b, h, l_len, d_h))
    xk = torch.randn((b, h, s_len, d_h))
    vq = torch.randn_like(xq)
    vk = torch.randn_like(xk)

    with _fwad_dual_context(True):
        out_fw = m_fw(fwAD.make_dual(xq, vq), fwAD.make_dual(xk, vk))
        _, t_fw = fwAD.unpack_dual(out_fw)
    (t_fw.square().mean()).backward()
    g_fw = torch.cat([p.grad.detach().reshape(-1) for p in m_fw.parameters()])

    xq_r = xq.clone().requires_grad_(True)
    xk_r = xk.clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.MATH):
        out_r = m_ref(xq_r, xk_r)
        gq, gk = torch.autograd.grad(out_r.sum(), (xq_r, xk_r), create_graph=True)
        t_ref = (gq * vq).flatten(1).sum(dim=1) + (gk * vk).flatten(1).sum(dim=1)
        (t_ref.square().mean()).backward()
    g_ref = torch.cat([p.grad.detach().reshape(-1) for p in m_ref.parameters()])

    t_rel = float((t_fw.detach() - t_ref.detach()).norm() / t_ref.detach().norm().clamp_min(1e-12))
    g_rel = float((g_fw - g_ref).norm() / g_ref.norm().clamp_min(1e-12))
    g_cos = float(F.cosine_similarity(g_fw.unsqueeze(0), g_ref.unsqueeze(0)).item())
    assert t_rel < 1e-4, f"L={l_len}, S={s_len}, causal={is_causal}: tangent rel={t_rel:.3e}"
    assert g_rel < 1e-4 and g_cos > 0.99999, f"L={l_len}, S={s_len}: grad rel={g_rel:.3e}, cos={g_cos:.6f}"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for BF16 Q-chunked SDPA parity test")
def test_issue718_large_seq_qchunk_exact_vs_double_backward_cuda_bf16() -> None:
    """CUDA BF16 Q-chunked SDPA (``L=300, S=270``) and manual SAGAN match exact FP32 double-backward."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    dev = torch.device("cuda")
    torch.manual_seed(7190)
    b, h, l_len, s_len, d_h = 2, 2, 300, 270, 16

    class _LargeSeqSDPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wq = nn.Linear(d_h, d_h, bias=False)
            self.wk = nn.Linear(d_h, d_h, bias=False)
            self.wv = nn.Linear(d_h, d_h, bias=False)

        def forward(self, xq: torch.Tensor, xk: torch.Tensor) -> torch.Tensor:
            out = F.scaled_dot_product_attention(self.wq(xq), self.wk(xk), self.wv(xk))
            return out.mean(dim=(1, 2, 3))

    m_fw = _LargeSeqSDPA().to(dev)
    m_ref = copy.deepcopy(m_fw)
    xq = torch.randn((b, h, l_len, d_h), device=dev)
    xk = torch.randn((b, h, s_len, d_h), device=dev)
    vq = torch.randn_like(xq)
    vk = torch.randn_like(xk)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        with _fwad_dual_context(True):
            out_fw = m_fw(fwAD.make_dual(xq, vq), fwAD.make_dual(xk, vk))
            _, t_fw = fwAD.unpack_dual(out_fw)
        loss_fw = t_fw.float().square().mean()
    loss_fw.backward()
    g_fw = torch.cat([p.grad.detach().float().reshape(-1) for p in m_fw.parameters()])

    xq_r = xq.float().clone().requires_grad_(True)
    xk_r = xk.float().clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.MATH):
        out_r = m_ref(xq_r, xk_r)
        gq, gk = torch.autograd.grad(out_r.sum(), (xq_r, xk_r), create_graph=True)
        t_ref = (gq * vq).flatten(1).sum(dim=1) + (gk * vk).flatten(1).sum(dim=1)
        (t_ref.square().mean()).backward()
    g_ref = torch.cat([p.grad.detach().float().reshape(-1) for p in m_ref.parameters()])

    g_cos = float(F.cosine_similarity(g_fw.unsqueeze(0), g_ref.unsqueeze(0)).item())
    assert g_cos > 0.998, f"BF16 Q-chunked SDPA grad cosine dropped: {g_cos:.6f}"

    # Manual SAGAN BF16 parity check
    sagan_fw = _ManualSAGANCritic(dim=16).to(dev)
    sagan_ref = copy.deepcopy(sagan_fw)
    xi = torch.randn((4, 3, 16, 16), device=dev)
    vi = torch.randn_like(xi)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with _fwad_dual_context(True):
            out_s = sagan_fw(fwAD.make_dual(xi, vi))
            _, ts_fw = fwAD.unpack_dual(out_s)
        ls_fw = ts_fw.float().square().mean()
    ls_fw.backward()
    gs_fw = torch.cat([
        (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for p in sagan_fw.parameters()
    ])
    xi_r = xi.float().clone().requires_grad_(True)
    os_r = sagan_ref(xi_r)
    gi_r = torch.autograd.grad(os_r.sum(), xi_r, create_graph=True)[0]
    ts_ref = (gi_r * vi).flatten(1).sum(dim=1)
    (ts_ref.square().mean()).backward()
    gs_ref = torch.cat([
        (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1))
        for p in sagan_ref.parameters()
    ])
    gs_cos = float(F.cosine_similarity(gs_fw.unsqueeze(0), gs_ref.unsqueeze(0)).item())
    assert gs_cos > 0.998, f"BF16 manual SAGAN grad cosine dropped: {gs_cos:.6f}"


def test_issue718_dcgan_non_attention_fast_stacked_path_preserved() -> None:
    """Non-attention Conv2d DCGAN critics must keep ``use_attn_mode=False`` and their fast stacked ``fwAD`` path."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(7191)

    class _SpyDCGAN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(8, 16, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(16, 1, 8, stride=1, padding=0),
            )
            self.dual_batches: list[int] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if _is_dual_tensor(x):
                self.dual_batches.append(int(x.shape[0]))
            return self.net(x).flatten(1).squeeze(-1)

    dcgan = _SpyDCGAN()
    assert _critic_needs_fwad_attn_mode(dcgan) is False
    _, _, pen = _make_v17_penalty(dcgan, batch_size=32)
    xr = torch.randn((32, 3, 32, 32), generator=rng)
    xf = torch.randn((32, 3, 32, 32), generator=rng)
    val = pen(dcgan, xr, xf)
    val.backward()
    assert pen.last_stats["grad_mode"] == "fwad_debiased"
    assert pen.regularizer._critic_attn_cache.get(dcgan) is False
    # For B=32, 3x32x32 (dim=3072): k_probes = 4, can_cat_rf=True (2B=64), stacked = 4 * 64 = 256 in 1 fast call.
    assert dcgan.dual_batches == [256], f"DCGAN fast stacked path regressed: dual_batches={dcgan.dual_batches}"


# ---------------------------------------------------------------------------
# 5. CUDA Peak-VRAM Regression Test (Full 3-Stage CIFAR-10 TransGAN D, B=256)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for TransGAN B=256 peak-VRAM regression test")
def test_issue718_cuda_transgan_b256_bf16_peak_vram_under_18gb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full 3-stage ~11M CIFAR-10 TransGAN D step (B=256, BF16 channels_last) must stay well under 18 GiB."""
    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("torch.autograd.grad must not be called inside unified_v17 penalty!")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)

    dev = torch.device("cuda")
    torch.manual_seed(7192)
    disc = _FullTransGAND().to(dev, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in disc.parameters())
    assert 9_000_000 <= n_params <= 13_000_000

    rec = get_recipe("unified_v17", batch_size=256)
    configure_bf16_autocast(rec, disc, True)
    opt_d = rec.make_critic_optimizer(disc)
    pen = rec.make_critic_penalty(opt_d, collect_stats=True)

    xr = torch.randn((256, 3, 32, 32), device=dev).to(memory_format=torch.channels_last)
    xf = torch.randn((256, 3, 32, 32), device=dev).to(memory_format=torch.channels_last)

    disc.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    with torch.autograd.set_multithreading_enabled(False), torch.autocast("cuda", dtype=torch.bfloat16):
        dr = disc(xr)
        df = disc(xf)
        loss_adv = F.softplus(-dr).mean() + F.softplus(df).mean()
        pen_val = pen(disc, xr, xf)
        loss = loss_adv + pen_val
    loss.backward()
    torch.cuda.synchronize(dev)

    peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 3)
    assert pen.last_stats["grad_mode"] == "fwad_debiased"
    assert pen.last_stats["live_endpoints_reused"] is True
    assert torch.isfinite(loss) and torch.isfinite(pen_val)
    assert all(torch.isfinite(p.grad).all() for p in disc.parameters() if p.grad is not None)
    assert peak_gib < 18.0, f"TransGAN B=256 peak VRAM too high: {peak_gib:.2f} GiB >= 18.0 GiB"
