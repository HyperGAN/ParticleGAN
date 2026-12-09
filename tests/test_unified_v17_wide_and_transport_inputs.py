"""CPU-only regression and prevention tests for Unified-v17 wide inputs (#716) and explicit transport_inputs (#717).

Covers:
1. Reusable ``TorchDispatchMode`` allocation & matmul budget guard (64 MiB default)
   preventing ``O(D^2)`` / ``O(C^2)`` tensors before execution, with self-tests.
2. Exact Issue #716 reproduction (``B=2, D=119_808, C=239_648``) across
   ``unified_v17_conditional_loss``, ``_zero_shrinkage_pooled_mean``, and all
   legacy sibling conditional losses (``unified_v16``, ``unified_v15``,
   ``unified_v11``, ``cond_fiber``).
3. Default-recipe (``get_recipe()``) wide-input allocation-budget matrix covering
   wide paired continuous, wide response + narrow context, multi-arg spatial +
   vector context, wide batches with many binary 0/1 context columns,
   unconditional, discrete-conditioned, BiGAN ``joint_g_loss``, and explicit
   wide/compact ``transport_inputs``.
4. ``UnifiedV17CondFiberBank`` ``_MAX_BANK_DX = 256`` boundary, fail-closed packet
   validation, and bit-exact lazy-allocation parity across cold, active, and
   mixed-stratum batches.
5. Issue #717 explicit ``transport_inputs`` semantic controls: distillation
   teacher isolation, gradient routing, bit-exact critic-capture parity
   (including discrete strata and thermal scaling), critic-capture & masked-pair
   isolation, compact bank activation with bit-exact checkpoint/resume,
   ``cond_ot_weight == 0`` ablation control, fail-loud validation, and default
   zero-regression.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import particlegan
from particlegan import (
    ConditionalTransportInputs,
    CondFiberStepRecord,
    GANLoss,
    UnifiedV11StepRecord,
    UnifiedV15StepRecord,
    UnifiedV16StepRecord,
    UnifiedV17CondFiberBank,
    UnifiedV17GANLoss,
    UnifiedV17StepRecord,
    UnifiedV19GANLoss,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
)
from particlegan._cond_fiber.loss import cond_fiber_conditional_loss
from particlegan._t3_dynamics.metric import discrete_pair_mask
from particlegan._unified.loss import _zero_shrinkage_pooled_mean
from particlegan._unified_v11.loss import unified_v11_conditional_loss
from particlegan._unified_v15.loss import unified_v15_conditional_loss
from particlegan._unified_v16.loss import unified_v16_conditional_loss
from particlegan._unified_v17.bank import (
    _MAX_BANK_DC,
    _MAX_BANK_DX,
    sym_eigensplit_zero_eigh,
    validate_v17_bank_packet,
)
from particlegan._unified_v17.critic import _attach_unified_v17_critic_hook
from particlegan._unified_v17.fibers import (
    compute_eb_cond_fiber_loss,
    evaluate_eb_cond_fiber_stratum,
    split_embedded_discrete_strata,
)
from particlegan._unified_v17.loss import (
    _group_strata_cpu,
    _odd_frob_saturate,
    _odd_radial_saturate,
    unified_v17_conditional_loss,
)
from particlegan._unified_v17.obs_metric import (
    extract_complete_mask_conditioned_pair,
    extract_masked_pair,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

_ALLOC_BUDGET_BYTES = 64 * 1024 * 1024  # 64 MiB


# ---------------------------------------------------------------------------
# Allocation & Matmul Budget Guard (Pre-Execution TorchDispatchMode)
# ---------------------------------------------------------------------------


def _dtype_itemsize(dtype: Optional[torch.dtype], *, fill_value: Any = None) -> int:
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


def _broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
    n = max(len(a), len(b))
    a_pad = (1,) * (n - len(a)) + tuple(int(v) for v in a)
    b_pad = (1,) * (n - len(b)) + tuple(int(v) for v in b)
    out: List[int] = []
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


def _matmul_out_shape(a_shape: Sequence[int], b_shape: Sequence[int]) -> Tuple[int, ...]:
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
    m_dim = ea[-2]
    n_dim = eb[-1]
    res = list(batch)
    if not prepend_a:
        res.append(m_dim)
    if not append_b:
        res.append(n_dim)
    return tuple(res)


class _AllocationBudgetGuard(TorchDispatchMode):
    """Pre-execution ``TorchDispatchMode`` rejecting single allocations or matmul outputs > ``max_bytes``."""

    _FACTORY_SIZE_ARG0 = frozenset({
        torch.ops.aten.zeros,
        torch.ops.aten.empty,
        torch.ops.aten.ones,
        torch.ops.aten.full,
    })
    _NEW_FACTORY_SIZE_ARG1 = frozenset({
        torch.ops.aten.new_zeros,
        torch.ops.aten.new_empty,
    })

    def __init__(
        self,
        max_bytes: int = _ALLOC_BUDGET_BYTES,
        *,
        max_eye_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.max_bytes = int(max_bytes)
        self.max_eye_dim = None if max_eye_dim is None else int(max_eye_dim)
        self.max_observed_bytes = 0
        self.max_eye_dim_observed = 0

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
        if nbytes > self.max_bytes:
            raise AssertionError(
                f"Allocation/matmul budget exceeded before execution in {op_name}: "
                f"shape={dims}, dtype={dtype_desc}, bytes={nbytes:,} > max_bytes={self.max_bytes:,}"
            )

    def __torch_dispatch__(self, func: Any, types: Any, args: Tuple[Any, ...] = (), kwargs: Any = None) -> Any:
        kw = kwargs or {}
        pkt = getattr(func, "overloadpacket", func)
        op_name = str(func)

        if pkt is torch.ops.aten.eye:
            n = int(args[0])
            m = int(args[1]) if len(args) >= 2 and isinstance(args[1], int) else n
            eye_max = max(n, m)
            if eye_max > self.max_eye_dim_observed:
                self.max_eye_dim_observed = eye_max
            if self.max_eye_dim is not None and eye_max > self.max_eye_dim:
                raise AssertionError(
                    f"torch.eye dimension cap exceeded before execution in {op_name}: "
                    f"shape=({n}, {m}) > max_eye_dim={self.max_eye_dim}"
                )
            dtype = kw.get("dtype")
            if dtype is None and "out" in kw and isinstance(kw["out"], torch.Tensor):
                dtype = kw["out"].dtype
            self._check_budget(op_name, (n, m), _dtype_itemsize(dtype), dtype or torch.get_default_dtype())
        elif pkt in self._FACTORY_SIZE_ARG0:
            size = args[0]
            if isinstance(size, (tuple, list)):
                dtype = kw.get("dtype")
                fill_val = args[1] if pkt is torch.ops.aten.full and len(args) >= 2 else None
                itemsize = _dtype_itemsize(dtype, fill_value=fill_val)
                self._check_budget(op_name, size, itemsize, dtype or "default")
        elif pkt in self._NEW_FACTORY_SIZE_ARG1:
            base = args[0]
            size = args[1]
            if isinstance(base, torch.Tensor) and isinstance(size, (tuple, list)):
                dtype = kw.get("dtype") or base.dtype
                self._check_budget(op_name, size, _dtype_itemsize(dtype), dtype)
        elif pkt is torch.ops.aten.mm:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
                out_shape = (int(a.shape[0]), int(b.shape[1]))
                itemsize = max(int(a.dtype.itemsize), int(b.dtype.itemsize))
                self._check_budget(op_name, out_shape, itemsize, a.dtype)
        elif pkt is torch.ops.aten.bmm:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 3 and b.ndim == 3:
                out_shape = (int(a.shape[0]), int(a.shape[1]), int(b.shape[2]))
                itemsize = max(int(a.dtype.itemsize), int(b.dtype.itemsize))
                self._check_budget(op_name, out_shape, itemsize, a.dtype)
        elif pkt is torch.ops.aten.matmul:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                out_shape = _matmul_out_shape(a.shape, b.shape)
                itemsize = max(int(a.dtype.itemsize), int(b.dtype.itemsize))
                self._check_budget(op_name, out_shape, itemsize, a.dtype)
        elif pkt is torch.ops.aten.addmm:
            bias, mat1, mat2 = args[0], args[1], args[2]
            if (
                isinstance(bias, torch.Tensor)
                and isinstance(mat1, torch.Tensor)
                and isinstance(mat2, torch.Tensor)
                and mat1.ndim == 2
                and mat2.ndim == 2
            ):
                mm_shape = (int(mat1.shape[0]), int(mat2.shape[1]))
                out_shape = _broadcast_shapes(bias.shape, mm_shape)
                itemsize = max(int(bias.dtype.itemsize), int(mat1.dtype.itemsize), int(mat2.dtype.itemsize))
                self._check_budget(op_name, out_shape, itemsize, mat1.dtype)

        return func(*args, **kw)


# ---------------------------------------------------------------------------
# Lightweight Deterministic Helpers & Tiny Wide Modules
# ---------------------------------------------------------------------------


def _assert_bank_packets_bit_equal(pkt_a: Dict[str, Any], pkt_b: Dict[str, Any]) -> None:
    assert set(pkt_a.keys()) == set(pkt_b.keys())
    assert pkt_a["schema"] == pkt_b["schema"]
    assert pkt_a["d_c"] == pkt_b["d_c"]
    assert pkt_a["d_x"] == pkt_b["d_x"]
    assert len(pkt_a["strata"]) == len(pkt_b["strata"])
    for st_a, st_b in zip(pkt_a["strata"], pkt_b["strata"]):
        assert set(st_a.keys()) == set(st_b.keys())
        for key in st_a:
            va, vb = st_a[key], st_b[key]
            if isinstance(va, torch.Tensor):
                assert isinstance(vb, torch.Tensor)
                assert va.dtype == vb.dtype and va.shape == vb.shape
                assert torch.equal(va, vb), f"bank tensor mismatch on key {key!r}"
            else:
                assert va == vb, f"bank scalar mismatch on key {key!r}: {va!r} != {vb!r}"
    if "bigan_state" in pkt_a:
        assert pkt_a["bigan_state"] == pkt_b["bigan_state"]


def _assert_params_finite(module: nn.Module) -> None:
    for name, p in module.named_parameters():
        assert torch.isfinite(p).all(), f"non-finite parameter {name}"


def _assert_grads_finite_and_nonzero(module: nn.Module) -> None:
    total = 0.0
    for name, p in module.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite gradient on {name}"
            total += float(p.grad.detach().abs().sum().item())
    assert total > 0.0, "expected at least one non-zero finite gradient"


def _init_small_deterministic(module: nn.Module, seed: int) -> nn.Module:
    """Fast O(numel) deterministic initializer (avoids O(D) CPU QR overhead on wide linear layers)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            if p.ndim >= 2:
                fan_in = max(1, int(p[0].numel()))
                std = 1.0 / math.sqrt(float(fan_in))
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * std)
            else:
                p.zero_()
    return module


class _WidePairedGen(nn.Module):
    def __init__(self, z_dim: int, c_dim: int, x_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.fz = nn.Linear(z_dim, hidden)
        self.fc = nn.Linear(c_dim, hidden, bias=False)
        self.out = nn.Linear(hidden, x_dim)

    def forward(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fz(z) + self.fc(ctx))
        return self.out(h)


class _WidePairedCritic(nn.Module):
    def __init__(self, x_dim: int, c_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.fx = nn.Linear(x_dim, hidden)
        self.fc = nn.Linear(c_dim, hidden, bias=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fx(x) + self.fc(ctx))
        return self.head(h).squeeze(-1)


class _WideSpatialMultiArgGen(nn.Module):
    def __init__(self, z_dim: int, x_ch: int, ctx_ch: int, ctx_vec_dim: int) -> None:
        super().__init__()
        self.ctx_conv = nn.Conv2d(ctx_ch, x_ch, kernel_size=1)
        self.vec_proj = nn.Linear(z_dim + ctx_vec_dim, x_ch)

    def forward(self, z: torch.Tensor, ctx_img: torch.Tensor, ctx_vec: torch.Tensor) -> torch.Tensor:
        bias = self.vec_proj(torch.cat((z, ctx_vec), dim=-1)).unsqueeze(-1).unsqueeze(-1)
        return self.ctx_conv(ctx_img) + bias


class _WideSpatialMultiArgCritic(nn.Module):
    def __init__(self, x_ch: int, ctx_ch: int, ctx_vec_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.x_conv = nn.Conv2d(x_ch, hidden, kernel_size=1)
        self.ctx_conv = nn.Conv2d(ctx_ch, hidden, kernel_size=1, bias=False)
        self.vec_fc = nn.Linear(ctx_vec_dim, hidden, bias=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_img: torch.Tensor, ctx_img: torch.Tensor, ctx_vec: torch.Tensor) -> torch.Tensor:
        hx = self.x_conv(x_img).mean(dim=(2, 3))
        hc = self.ctx_conv(ctx_img).mean(dim=(2, 3))
        hv = self.vec_fc(ctx_vec)
        return self.head(F.silu(hx + hc + hv)).squeeze(-1)


class _WideUncondGen(nn.Module):
    def __init__(self, z_dim: int, x_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.SiLU(), nn.Linear(hidden, x_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _WideUncondCritic(nn.Module):
    def __init__(self, x_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _WideDiscreteGen(nn.Module):
    def __init__(self, z_dim: int, num_classes: int, x_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.fz = nn.Linear(z_dim, hidden)
        self.emb = nn.Embedding(num_classes, hidden)
        self.out = nn.Linear(hidden, x_dim)

    def forward(self, z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.fz(z) + self.emb(label)))


class _WideDiscreteCritic(nn.Module):
    def __init__(self, x_dim: int, num_classes: int, hidden: int = 4) -> None:
        super().__init__()
        self.fx = nn.Linear(x_dim, hidden)
        self.emb = nn.Embedding(num_classes, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        return self.head(F.silu(self.fx(x) + self.emb(label))).squeeze(-1)


class _WideBiGANEncoder(nn.Module):
    def __init__(self, x_dim: int, z_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hidden), nn.SiLU(), nn.Linear(hidden, z_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _WideBiGANCritic(nn.Module):
    def __init__(self, x_dim: int, z_dim: int, hidden: int = 4) -> None:
        super().__init__()
        self.fx = nn.Linear(x_dim, hidden)
        self.fz = nn.Linear(z_dim, hidden, bias=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.head(F.silu(self.fx(x) + self.fz(z))).squeeze(-1)


class _DistillationGenWithProj(nn.Module):
    """Generator + compact transport projection head owned jointly by ``opt_g``."""

    def __init__(self, z_dim: int, prompt_dim: int, full_dim: int, proj_dim: int, hidden: int = 8) -> None:
        super().__init__()
        self.fz = nn.Linear(z_dim, hidden)
        self.fp = nn.Linear(prompt_dim, hidden, bias=False)
        self.out = nn.Linear(hidden, full_dim)
        self.proj = nn.Linear(full_dim, proj_dim)

    def forward(self, z: torch.Tensor, prompt_ctx: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.fz(z) + self.fp(prompt_ctx)))

    def project(self, x_full: torch.Tensor) -> torch.Tensor:
        return self.proj(x_full)


class _MultiArgDiscCritic(nn.Module):
    def __init__(self, x_dim: int, c_dim: int, num_classes: int, hidden: int = 8) -> None:
        super().__init__()
        self.fx = nn.Linear(x_dim, hidden)
        self.fc = nn.Linear(c_dim, hidden, bias=False)
        self.emb = nn.Embedding(num_classes, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        return self.head(F.silu(self.fx(x) + self.fc(ctx) + self.emb(label))).squeeze(-1)


# ---------------------------------------------------------------------------
# Eager-Allocated Pre-Lazy Reference for Bit-Exactness Parity Checks
# ---------------------------------------------------------------------------


def _eager_reference_v17_conditional_loss(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    c_cont: torch.Tensor,
    *,
    cond_disc: Optional[torch.Tensor] = None,
    record: Any = None,
    mean_op_weight: float = 0.36,
    cov_op_weight: float = 0.30,
    imq_active_scale: float = 0.40,
    bank_mean_blend: float = 0.85,
) -> torch.Tensor:
    """Reference implementation allocating per-row bank operator buffers eagerly before the strata loop."""
    b_n = x_fake.shape[0]
    if b_n <= 1 or y_real.shape[0] != b_n or c_cont.shape[0] != b_n:
        return x_fake[:0].sum()

    x_flat = x_fake.reshape(b_n, -1)
    y_flat = y_real.detach().reshape(b_n, -1)
    orig_dev = x_flat.device
    dim = max(1, x_flat.shape[-1])
    fmax = torch.finfo(x_flat.dtype).max * (0.25 / math.sqrt(float(dim) + 1.0))

    bank: Optional[UnifiedV17CondFiberBank] = (
        getattr(record, "cond_fiber_bank", None) if record is not None else None
    )
    allow_state_update = (
        record is not None
        and torch.is_grad_enabled()
        and not getattr(record, "_in_protected_probe", False)
        and not getattr(record, "_in_probe", False)
    )

    with torch.no_grad():
        c_raw32 = c_cont.detach().reshape(b_n, -1).float()
        c_f32, disc_eff = split_embedded_discrete_strata(c_raw32, cond_disc)
        same_t = discrete_pair_mask(disc_eff, disc_eff, b_n, b_n)
        if same_t is None:
            same_t = torch.ones((b_n, b_n), dtype=torch.bool, device=orig_dev)
        m_hollow = same_t.clone()
        m_hollow.fill_diagonal_(False)
        valid_row = m_hollow.any(dim=1)
        m_valid = m_hollow & valid_row.unsqueeze(1) & valid_row.unsqueeze(0)
        if not bool(m_valid.any()):
            return x_fake[:0].sum()

        x_det32 = x_flat.detach().float()
        y_det32 = y_flat.float()
        d_c = int(c_f32.shape[1])

        cpu = torch.device("cpu")
        strata_groups = _group_strata_cpu(b_n, disc_eff)
        cxy_cpu64 = torch.cat((c_f32, x_det32, y_det32), dim=1).to(device=cpu, dtype=torch.float64)
        c_cpu64 = cxy_cpu64[:, :d_c]
        x_cpu64 = cxy_cpu64[:, d_c : d_c + dim]
        y_cpu64 = cxy_cpu64[:, d_c + dim :]

        has_op_row = torch.zeros(b_n, dtype=torch.bool, device=cpu)
        op_w_mat = torch.eye(dim, dtype=torch.float32, device=cpu).unsqueeze(0).expand(b_n, dim, dim).clone()
        op_dm_w = torch.zeros((b_n, dim), dtype=torch.float32, device=cpu)
        op_mx = torch.zeros((b_n, dim), dtype=torch.float32, device=cpu)
        op_ecov_w = torch.zeros((b_n, dim, dim), dtype=torch.float32, device=cpu)
        op_row_w = torch.zeros(b_n, dtype=torch.float32, device=cpu)
        m_pool_cpu = torch.zeros((b_n, dim), dtype=torch.float32, device=cpu)
        m_pool_gate = torch.zeros((b_n, 1), dtype=torch.float32, device=cpu)

        pending_updates: List[Tuple[Tuple[int, ...], torch.Tensor, float]] = []
        r_op_worst = 0.0
        r_ring_worst = 0.0
        eb_frames: List[Dict[str, Any]] = []
        eb_mhat_dev: Optional[torch.Tensor] = None
        eb_g_row: Optional[torch.Tensor] = None
        eb_g_mass = 0.0

        if bank is not None:
            for key, idx_cpu in strata_groups:
                n_g = int(idx_cpu.shape[0])
                if n_g == 0:
                    continue
                c_g = c_cpu64[idx_cpu]
                x_g = x_cpu64[idx_cpu]
                y_g = y_cpu64[idx_cpu]
                q = bank.query_stratum(key, c_g, x_g, y_g)
                z_innov = 0.0
                if q is not None:
                    ring_len = float(q["ring_len"])
                    w_mat_gate = ring_len / (ring_len + 32.0)
                    m_pool_cpu[idx_cpu] = q["m_pool"].float()
                    m_pool_gate[idx_cpu] = float(w_mat_gate)

                    w_mat = q["w_mat"]
                    dm_blend = (1.0 - bank_mean_blend) * q["delta_m_loo"] + bank_mean_blend * q["delta_m_bank"]
                    dm_w = _odd_radial_saturate(dm_blend @ w_mat, tau=3.0).float()

                    w_mat32 = w_mat.float()
                    dcov32 = q["delta_cov_loc"].float()
                    ecov_w = torch.matmul(w_mat32.unsqueeze(0), torch.matmul(dcov32, w_mat32.unsqueeze(0)))
                    ecov_w = _odd_frob_saturate(0.5 * (ecov_w + ecov_w.transpose(-1, -2)), tau=1.5)

                    omega_g = q["omega"].float()
                    omega_norm = omega_g / omega_g.mean().clamp_min(1e-6)

                    has_op_row[idx_cpu] = True
                    op_w_mat[idx_cpu] = w_mat32.unsqueeze(0)
                    op_dm_w[idx_cpu] = dm_w
                    op_mx[idx_cpu] = q["m_x"].float()
                    op_ecov_w[idx_cpu] = ecov_w
                    op_row_w[idx_cpu] = float(w_mat_gate) * omega_norm
                    z_innov = float(q["z_innov"])

                    r_stratum = float(q["mean_err_sq"])
                    if r_stratum > r_op_worst:
                        r_op_worst = r_stratum

                    st_b = bank.strata.get(key)
                    if st_b is not None:
                        idx_d = idx_cpu.to(device=orig_dev)
                        eb_info = evaluate_eb_cond_fiber_stratum(
                            st_b, idx_d, c_f32[idx_d], y_det32[idx_d], b_n=b_n
                        )
                        if eb_info is not None:
                            if eb_mhat_dev is None:
                                eb_mhat_dev = torch.zeros((b_n, dim), dtype=torch.float32, device=orig_dev)
                                eb_g_row = torch.zeros((b_n, 1), dtype=torch.float32, device=orig_dev)
                            g_d = float(eb_info["g_drift"])
                            eb_mhat_dev[idx_d] = eb_info["mu_eb"]
                            eb_g_row[idx_d] = g_d
                            eb_g_mass += g_d * float(eb_info["s_mass"])
                            if float(eb_info["r_ring_ex"]) > r_ring_worst:
                                r_ring_worst = float(eb_info["r_ring_ex"])
                            eb_frames.append(eb_info)
                pending_updates.append((key, idx_cpu, z_innov))

        has_any_op = bool(has_op_row.any())
        if has_any_op and bool(has_op_row.all()):
            m_hat32 = m_pool_cpu.to(device=orig_dev)
        else:
            z_pool32 = 0.5 * (x_det32 + y_det32)
            m_hat_fallback32 = _zero_shrinkage_pooled_mean(c_f32, z_pool32, disc_eff)
            if has_any_op:
                gate_dev = m_pool_gate.to(device=orig_dev)
                m_hat32 = gate_dev * m_pool_cpu.to(device=orig_dev) + (1.0 - gate_dev) * m_hat_fallback32
            else:
                m_hat32 = m_hat_fallback32
        if eb_frames:
            assert eb_g_row is not None and eb_mhat_dev is not None
            m_hat32 = eb_g_row * eb_mhat_dev + (1.0 - eb_g_row) * m_hat32

        if bank is not None and allow_state_update and pending_updates:
            for key, idx_cpu, z_innov in pending_updates:
                bank.update_stratum(
                    key,
                    c_cpu64[idx_cpu],
                    x_cpu64[idx_cpu],
                    y_cpu64[idx_cpu],
                    z_innov=z_innov,
                )

        c_scale = c_f32.abs().amax().clamp_min(1.0)
        d_c_mat = torch.cdist(c_f32 / c_scale, c_f32 / c_scale, p=2.0)
        d_c_max = d_c_mat.amax()
        d_c_masked = d_c_mat.masked_fill(~m_valid, float("inf"))
        k_top = min(4, b_n)
        d_sorted, sort_idx = torch.topk(d_c_masked, k=k_top, dim=1, largest=False)
        nn_idx = sort_idx[:, 0]

        n_i = m_valid.sum(dim=1)
        k_idx = torch.minimum(torch.full_like(n_i, min(3, k_top)), n_i.clamp_min(1)) - 1
        sigma_raw = d_sorted.gather(1, k_idx.unsqueeze(1)).squeeze(1)
        sigma_floor = 1e-3 * d_c_max + 1e-6
        sigma_i = torch.where(
            valid_row,
            torch.where(torch.isfinite(sigma_raw), sigma_raw, torch.zeros_like(sigma_raw)).clamp_min(0.0)
            + sigma_floor,
            torch.ones_like(sigma_raw),
        )

        y_res = y_det32 - m_hat32
        y_sc = y_res.abs().amax().clamp_min(1e-3)
        innov_d = (y_res - y_res[nn_idx]) * (1.0 / math.sqrt(2.0))
        same_valid = same_t & valid_row.unsqueeze(0) & valid_row.unsqueeze(1)
        f_mask = same_valid.float()
        f_cnt = f_mask.sum(dim=1).clamp_min(1.0).unsqueeze(1)
        ell_d_sq_raw = (f_mask @ innov_d.square()) / f_cnt
        ell_iso_sq = ell_d_sq_raw.mean(dim=-1, keepdim=True)
        ell_d_sq = 0.50 * ell_iso_sq + 0.50 * ell_d_sq_raw
        ell_d_floor = (1e-2 * y_sc / math.sqrt(float(dim))) + 1e-5
        ell_d = torch.where(
            valid_row.unsqueeze(1),
            ell_d_sq.sqrt().clamp_min(ell_d_floor),
            torch.ones_like(ell_d_sq),
        )
        ell_rms = ell_d.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
        w_coord = ell_rms / ell_d
        w_coord = w_coord / w_coord.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        ell_f = ell_rms * math.sqrt(float(dim))

        denom_2s = (2.0 * sigma_i.unsqueeze(1) * sigma_i.unsqueeze(0)).clamp_min(1e-12)
        k_c = torch.where(m_valid, torch.exp(-d_c_mat.square() / denom_2s), 0.0)
        deg_c = 1.0 + k_c.sum(dim=1)
        inv_sqrt_deg = torch.rsqrt(deg_c)
        w_imq = (k_c * inv_sqrt_deg.unsqueeze(1) * inv_sqrt_deg.unsqueeze(0)) / float(b_n)
        w_imq_sym = 0.5 * (w_imq + w_imq.T)
        w_imq_dt = w_imq_sym.to(x_flat.dtype)

        use_bank_op = has_any_op and (not eb_frames or eb_g_mass < 0.9999)
        use_bank_cov_op = use_bank_op and cov_op_weight > 0.0
        if has_any_op:
            if use_bank_cov_op:
                op_ecov_dev = op_ecov_w.to(device=orig_dev)
                op_epos_dev, op_eneg_dev = sym_eigensplit_zero_eigh(op_ecov_dev)
            op_w_mat_dev = op_w_mat.to(device=orig_dev)
            op_dm_w_dev = op_dm_w.to(device=orig_dev)
            op_mx_dev = op_mx.to(device=orig_dev)
            op_row_w_dev = op_row_w.to(device=orig_dev)
            op_bank_row_w_dev = op_row_w_dev * (1.0 - eb_g_row.squeeze(1)) if eb_frames else op_row_w_dev

    x_f32 = x_flat.float()
    xw = (x_f32 - m_hat32) * w_coord
    yw = (y_det32 - m_hat32) * w_coord
    sq_w_xy = (
        xw.square().sum(dim=-1, keepdim=True)
        + yw.square().sum(dim=-1).unsqueeze(0)
        - 2.0 * (xw @ yw.T)
    )
    sq_w_xy = sq_w_xy + (sq_w_xy.detach().clamp_min(0.0) - sq_w_xy.detach())
    sq_w_xx = (
        xw.square().sum(dim=-1, keepdim=True)
        + xw.square().sum(dim=-1).unsqueeze(0)
        - 2.0 * (xw @ xw.T)
    )
    sq_w_xx = sq_w_xx + (sq_w_xx.detach().clamp_min(0.0) - sq_w_xx.detach())

    psi_xy = torch.zeros_like(sq_w_xy)
    psi_xx = torch.zeros_like(sq_w_xx)
    for s_mult in (0.35, 1.0, 2.8):
        ell_s = ell_f * s_mult
        ell_s2 = ell_s.square()
        rad_s_xy = torch.sqrt(ell_s2 + sq_w_xy)
        psi_xy = psi_xy + (ell_s * sq_w_xy) / (rad_s_xy * (ell_s + rad_s_xy))
        rad_s_xx = torch.sqrt(ell_s2 + sq_w_xx)
        psi_xx = psi_xx + (ell_s * sq_w_xx) / (rad_s_xx * (ell_s + rad_s_xx))
    psi_xy_t = (psi_xy * (1.0 / 3.0)).clamp_max(fmax).to(x_flat.dtype)
    psi_xx_t = (psi_xx * (1.0 / 3.0)).clamp_max(fmax).to(x_flat.dtype)
    loss_imq = (w_imq_dt * psi_xy_t).sum() - 0.5 * (w_imq_dt * psi_xx_t).sum()

    loss_op = x_flat.new_zeros(())
    if use_bank_op and (mean_op_weight > 0.0 or use_bank_cov_op):
        inv_dim = 1.0 / float(dim)
        x_w = torch.einsum("nij,nj->ni", op_w_mat_dev, x_f32)
        if mean_op_weight > 0.0:
            mean_inner = (x_w * op_dm_w_dev).sum(dim=-1) * inv_dim
            loss_mean = (op_bank_row_w_dev * mean_inner).mean()
            loss_op = loss_op + float(mean_op_weight) * loss_mean.to(dtype=x_flat.dtype)
        if use_bank_cov_op:
            rx_w = torch.einsum("nij,nj->ni", op_w_mat_dev, x_f32 - op_mx_dev)
            cov_pos = 0.5 * torch.einsum("ni,nij,nj->n", rx_w, op_epos_dev, rx_w) * inv_dim
            rx_norm_sq = rx_w.square().sum(dim=-1, keepdim=True) / float(dim)
            rx_sat = rx_w * torch.rsqrt(1.0 + 0.25 * rx_norm_sq)
            cov_neg = 0.5 * torch.einsum("ni,nij,nj->n", rx_sat, op_eneg_dev, rx_sat) * inv_dim
            loss_cov = (op_bank_row_w_dev * (cov_pos + cov_neg)).mean()
            loss_op = loss_op + float(cov_op_weight) * loss_cov.to(dtype=x_flat.dtype)

    if eb_frames:
        loss_eb = compute_eb_cond_fiber_loss(x_f32, eb_frames).to(dtype=x_flat.dtype)
        loss_op = loss_op + loss_eb

    if (
        record is not None
        and hasattr(record, "t1c_cond_initialized")
        and allow_state_update
    ):
        with torch.no_grad():
            yw_det = yw.detach()
            sq_w_yy = (
                yw_det.square().sum(dim=-1, keepdim=True)
                + yw_det.square().sum(dim=-1).unsqueeze(0)
                - 2.0 * (yw_det @ yw_det.T)
            ).clamp_min(0.0)
            psi_yy = torch.zeros_like(sq_w_yy)
            for s_mult in (0.35, 1.0, 2.8):
                ell_s = ell_f * s_mult
                ell_s2 = ell_s.square()
                rad_s_yy = torch.sqrt(ell_s2 + sq_w_yy)
                psi_yy = psi_yy + (ell_s * sq_w_yy) / (rad_s_yy * (rad_s_yy + ell_s))
            psi_yy = psi_yy * (1.0 / 3.0)
            psi_xy_d = psi_xy.detach() * (1.0 / 3.0)
            psi_xx_d = psi_xx.detach() * (1.0 / 3.0)
            num_c = (w_imq_sym * (2.0 * psi_xy_d - psi_xx_d - psi_yy)).sum()
            den_c = (w_imq_sym * psi_yy).sum().clamp_min(1e-8)
            r_imq = max(-0.5, min(0.5, float((num_c / den_c).item())))
            g_eb = min(1.0, max(0.0, float(eb_g_mass)))
            r_bank_term = min(0.5, 0.11 * max(0.0, float(r_op_worst) - 0.10))
            r_eb_term = min(0.5, 0.12 * float(r_ring_worst))
            r_cond = r_imq + (1.0 - g_eb) * r_bank_term + g_eb * r_eb_term
            if not record.t1c_cond_initialized:
                record.t1c_cond_ema = max(0.18, r_cond)
                record.t1c_cond_initialized = True
            else:
                ema_a = 0.01 + g_eb * (0.025 - 0.01)
                record.t1c_cond_ema = (1.0 - ema_a) * float(record.t1c_cond_ema) + ema_a * r_cond
            s_hi = 0.050 + g_eb * (0.100 - 0.050)
            s_lo = 0.026 + g_eb * (0.032 - 0.026)
            sc_floor = 0.15 + g_eb * (0.25 - 0.15)
            u_cond = min(1.0, max(0.0, (s_hi - max(0.0, float(record.t1c_cond_ema))) / max(1e-4, s_hi - s_lo)))
            s_cond = u_cond * u_cond * (3.0 - 2.0 * u_cond)
            if hasattr(record, "_step_scale"):
                record._step_scale = float(1.0 - (1.0 - sc_floor) * s_cond)

    base_imq_scale = float(imq_active_scale) if (has_any_op and (mean_op_weight > 0.0 or cov_op_weight > 0.0)) else 1.0
    g_eb_s = min(1.0, max(0.0, float(eb_g_mass))) if eb_frames else 0.0
    imq_scale = (1.0 - g_eb_s) * base_imq_scale + g_eb_s * 0.70
    return (imq_scale * loss_imq + loss_op).clamp(-fmax, fmax).to(x_flat.dtype)


# ---------------------------------------------------------------------------
# 0. Guard Self-Test
# ---------------------------------------------------------------------------


def test_allocation_budget_guard_catches_quadratic_ops_before_allocating() -> None:
    """Verify the TorchDispatchMode guard rejects huge factory/matmul ops before execution."""
    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES) as guard:
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.eye(10_000)

        a = torch.zeros(10_000, 2)
        b = torch.zeros(2, 10_000)
        with pytest.raises(AssertionError, match="budget exceeded"):
            _ = a @ b

        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.zeros((10_000, 10_000))
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.empty((10_000, 10_000))
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.ones((10_000, 10_000))
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.full((10_000, 10_000), 1.0)
        with pytest.raises(AssertionError, match="budget exceeded"):
            a.new_zeros((10_000, 10_000))
        with pytest.raises(AssertionError, match="budget exceeded"):
            a.new_empty((10_000, 10_000))

        ba = torch.zeros(2, 5_000, 2)
        bb = torch.zeros(2, 2, 5_000)
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.bmm(ba, bb)
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.matmul(ba, bb)
        with pytest.raises(AssertionError, match="budget exceeded"):
            torch.addmm(torch.zeros(1), a, b)

        ok = torch.eye(16) @ torch.ones(16, 4)
        assert ok.shape == (16, 4)
        assert guard.max_observed_bytes > 0

    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        with pytest.raises(AssertionError, match="torch.eye dimension cap exceeded"):
            torch.eye(2048)


# ---------------------------------------------------------------------------
# 1. Exact Issue #716 Reproduction (Direct + Legacy Siblings)
# ---------------------------------------------------------------------------


def test_issue_716_unified_v17_conditional_loss_and_pooled_mean_wide() -> None:
    """Exact Issue #716 dimensions (B=2, D=119_808, C=239_648) stay strictly linear-memory."""
    b_n, d_x, d_c = 2, 119_808, 239_648
    gen = torch.Generator().manual_seed(716)
    fake_base = torch.randn((b_n, d_x), generator=gen)
    real = torch.randn((b_n, d_x), generator=gen)
    ctx = torch.randn((b_n, d_c), generator=gen)

    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        z_pool = 0.5 * (fake_base + real)
        m_hat = _zero_shrinkage_pooled_mean(ctx, z_pool, None)
        assert m_hat.shape == (b_n, d_x)
        assert torch.isfinite(m_hat).all()
        assert torch.allclose(m_hat, z_pool.mean(dim=0, keepdim=True).expand_as(z_pool))

        for use_record in (False, True):
            fake = fake_base.clone().requires_grad_(True)
            rec = UnifiedV17StepRecord() if use_record else None
            loss = unified_v17_conditional_loss(fake, real, ctx, record=rec)
            assert loss.ndim == 0
            assert torch.isfinite(loss)
            loss.backward()
            assert fake.grad is not None
            assert fake.grad.shape == fake.shape
            assert torch.isfinite(fake.grad).all()
            assert float(fake.grad.abs().sum().item()) > 0.0
            if rec is not None:
                assert rec.t1c_cond_initialized is True
                assert rec.cond_fiber_bank.strata == {}


@pytest.mark.parametrize(
    ("name", "loss_fn", "record_cls"),
    [
        ("unified_v16", unified_v16_conditional_loss, UnifiedV16StepRecord),
        ("unified_v15", unified_v15_conditional_loss, UnifiedV15StepRecord),
        ("unified_v11", unified_v11_conditional_loss, UnifiedV11StepRecord),
        ("cond_fiber", cond_fiber_conditional_loss, CondFiberStepRecord),
    ],
)
def test_issue_716_legacy_sibling_conditional_losses_wide(
    name: str,
    loss_fn: Any,
    record_cls: type,
) -> None:
    """Legacy sibling conditional losses also avoid O(D^2)/O(C^2) allocation on exact #716 dims."""
    b_n, d_x, d_c = 2, 119_808, 239_648
    gen = torch.Generator().manual_seed(7160)
    fake_base = torch.randn((b_n, d_x), generator=gen)
    real = torch.randn((b_n, d_x), generator=gen)
    ctx = torch.randn((b_n, d_c), generator=gen)

    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        for rec in (None, record_cls()):
            fake = fake_base.clone().requires_grad_(True)
            loss = loss_fn(fake, real, ctx, record=rec)
            assert loss.ndim == 0, f"{name}: expected scalar loss"
            assert torch.isfinite(loss), f"{name}: non-finite loss"
            loss.backward()
            assert fake.grad is not None
            assert fake.grad.shape == fake.shape
            assert torch.isfinite(fake.grad).all()
            assert float(fake.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Default-Recipe (get_recipe()) Wide-Input Allocation-Budget Matrix
# ---------------------------------------------------------------------------


def _run_default_recipe_paired_steps(
    *,
    b_n: int,
    d_x: int,
    d_c: int,
    steps: int,
    seed: int = 101,
    make_ctx_fn: Any = None,
) -> Tuple[Any, nn.Module, nn.Module]:
    recipe = get_recipe(batch_size=b_n, z_dim=4, num_particles=16)
    gan = recipe.make_loss()
    assert isinstance(gan, UnifiedV19GANLoss)

    gen_m = _init_small_deterministic(_WidePairedGen(recipe.z_dim, d_c, d_x, hidden=4), seed=seed)
    disc_m = _init_small_deterministic(_WidePairedCritic(d_x, d_c, hidden=4), seed=seed + 1)
    prior = recipe.make_prior()
    opt_g, opt_d = recipe.make_optimizers(gen_m, disc_m, prior, ema_critic=copy.deepcopy(disc_m))
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=gen_m)

    rng = torch.Generator().manual_seed(seed + 2)
    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        for _ in range(steps):
            real = torch.randn((b_n, d_x), generator=rng)
            ctx = make_ctx_fn(b_n, d_c, rng) if make_ctx_fn is not None else torch.randn((b_n, d_c), generator=rng)
            z, pids = prior.sample(b_n, generator=rng)
            fake = gen_m(z, ctx)

            opt_d.zero_grad(set_to_none=True)
            d_loss = gan.d_loss(disc_m(real, ctx), disc_m(fake.detach(), ctx))
            d_loss = d_loss + penalty(disc_m, real, fake.detach(), ctx)
            assert torch.isfinite(d_loss)
            d_loss.backward()
            _assert_grads_finite_and_nonzero(disc_m)
            opt_d.step()

            with critic_g_step_mode(disc_m):
                opt_g.zero_grad(set_to_none=True)
                g_loss = gan.g_loss(disc_m(fake, ctx), disc_m(real, ctx).detach())
                prior_loss = spread(prior.z[pids.unique()])
                total_g = g_loss + prior_loss
                assert torch.isfinite(total_g)
                if hasattr(opt_g, "set_sampled_rows"):
                    opt_g.set_sampled_rows(prior.z, pids)
                constraint_geometry_backward(total_g, opt_g, (g_loss,))
                _assert_grads_finite_and_nonzero(gen_m)
                opt_g.step()

    _assert_params_finite(gen_m)
    _assert_params_finite(disc_m)
    return opt_d, gen_m, disc_m


def test_default_recipe_wide_paired_continuous_two_steps() -> None:
    """Full default get_recipe() loop for B=2, D=119_808, C=239_648 over 2 updates within 64 MiB."""
    opt_d, _, _ = _run_default_recipe_paired_steps(b_n=2, d_x=119_808, d_c=239_648, steps=2, seed=201)
    assert opt_d.record.observed_steps == 2
    assert opt_d.record.t1c_cond_initialized is True
    assert opt_d.record.cond_fiber_bank.strata == {}


def test_default_recipe_wide_response_narrow_context_skips_bank() -> None:
    """Wide response + narrow continuous context (C <= 32, D > 256) skips quadratic bank cleanly."""
    opt_d_a, _, _ = _run_default_recipe_paired_steps(b_n=2, d_x=119_808, d_c=16, steps=2, seed=211)
    assert opt_d_a.record.cond_fiber_bank.strata == {}
    assert opt_d_a.record.cond_fiber_bank.d_x is None

    # B=16 over 2+ steps would reach n_eff ~ 31.36 >= max(p+2, 12)=20 if d_x > 256 were unguarded:
    opt_d_b, _, _ = _run_default_recipe_paired_steps(b_n=16, d_x=16_384, d_c=16, steps=3, seed=221)
    assert opt_d_b.record.observed_steps == 3
    assert opt_d_b.record.t1c_cond_initialized is True
    assert opt_d_b.record.cond_fiber_bank.strata == {}
    assert opt_d_b.record.cond_fiber_bank.d_x is None


def test_default_recipe_wide_multi_arg_spatial_and_vector_context() -> None:
    """Multi-arg D(x_img, ctx_img, ctx_vec) with exact D=119_808, C=239_648 fits in 64 MiB."""
    b_n = 2
    x_shape = (b_n, 3, 192, 208)      # D = 3 * 192 * 208 = 119_808
    ctx_img_shape = (b_n, 6, 192, 208)  # 239_616
    ctx_vec_shape = (b_n, 32)         # + 32 = 239_648
    assert math.prod(x_shape[1:]) == 119_808
    assert math.prod(ctx_img_shape[1:]) + ctx_vec_shape[1] == 239_648

    recipe = get_recipe(batch_size=b_n, z_dim=4, num_particles=16)
    gan = recipe.make_loss()
    gen_m = _init_small_deterministic(_WideSpatialMultiArgGen(recipe.z_dim, 3, 6, 32), seed=231)
    disc_m = _init_small_deterministic(_WideSpatialMultiArgCritic(3, 6, 32, hidden=4), seed=232)
    prior = recipe.make_prior()
    opt_g, opt_d = recipe.make_optimizers(gen_m, disc_m, prior, ema_critic=copy.deepcopy(disc_m))
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=gen_m)

    rng = torch.Generator().manual_seed(233)
    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        real_img = torch.randn(x_shape, generator=rng)
        ctx_img = torch.randn(ctx_img_shape, generator=rng)
        ctx_vec = torch.randn(ctx_vec_shape, generator=rng)
        z, pids = prior.sample(b_n, generator=rng)
        fake_img = gen_m(z, ctx_img, ctx_vec)

        opt_d.zero_grad(set_to_none=True)
        d_loss = gan.d_loss(disc_m(real_img, ctx_img, ctx_vec), disc_m(fake_img.detach(), ctx_img, ctx_vec))
        d_loss = d_loss + penalty(disc_m, real_img, fake_img.detach(), ctx_img, ctx_vec)
        assert torch.isfinite(d_loss)
        d_loss.backward()
        _assert_grads_finite_and_nonzero(disc_m)
        opt_d.step()

        with critic_g_step_mode(disc_m):
            opt_g.zero_grad(set_to_none=True)
            g_loss = gan.g_loss(
                disc_m(fake_img, ctx_img, ctx_vec),
                disc_m(real_img, ctx_img, ctx_vec).detach(),
            )
            prior_loss = spread(prior.z[pids.unique()])
            total_g = g_loss + prior_loss
            assert torch.isfinite(total_g)
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(total_g, opt_g, (g_loss,))
            _assert_grads_finite_and_nonzero(gen_m)
            opt_g.step()

    _assert_params_finite(gen_m)
    _assert_params_finite(disc_m)
    assert opt_d.record.t1c_cond_initialized is True
    assert opt_d.record.cond_fiber_bank.strata == {}


def test_wide_batch_many_binary_context_columns_no_quadratic_hang() -> None:
    """B=8 with 10_000 random binary 0/1 context columns (row sums != 1) avoids O(n_bin^2) hang."""
    b_n, d_x, d_c = 8, 4096, 20_000

    def _make_mixed_binary_ctx(rows: int, cols: int, rng: torch.Generator) -> torch.Tensor:
        half = cols // 2
        bin_part = torch.randint(0, 2, (rows, half), generator=rng).float()
        # Guarantee row sums != 1 (so the fast partition-of-unity check does not match):
        bin_part[:, :3] = 1.0
        cont_part = torch.randn((rows, cols - half), generator=rng)
        return torch.cat((bin_part, cont_part), dim=1)

    rng = torch.Generator().manual_seed(241)
    c_wide = _make_mixed_binary_ctx(b_n, d_c, rng)
    disc_in = torch.arange(b_n, dtype=torch.int64) % 2

    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        t0 = time.perf_counter()
        c_out_none, d_out_none = split_embedded_discrete_strata(c_wide, None)
        c_out_disc, d_out_disc = split_embedded_discrete_strata(c_wide, disc_in)
        elapsed_direct = time.perf_counter() - t0

    assert elapsed_direct < 1.0, f"split_embedded_discrete_strata took {elapsed_direct:.3f}s (expected < 1s)"
    assert torch.equal(c_out_none, c_wide)
    assert d_out_none is None
    assert torch.equal(c_out_disc, c_wide)
    assert d_out_disc is disc_in

    t1 = time.perf_counter()
    opt_d, _, _ = _run_default_recipe_paired_steps(
        b_n=b_n,
        d_x=d_x,
        d_c=d_c,
        steps=1,
        seed=245,
        make_ctx_fn=_make_mixed_binary_ctx,
    )
    elapsed_step = time.perf_counter() - t1
    assert elapsed_step < 1.0, f"wide binary-context recipe step took {elapsed_step:.3f}s (expected < 1s)"
    assert opt_d.record.cond_fiber_bank.strata == {}


def test_default_recipe_wide_unconditional_discrete_and_bigan() -> None:
    """Default get_recipe() stays within 64 MiB for wide unconditional, discrete-conditioned, and BiGAN."""
    b_n = 2

    # 1. Wide unconditional (D = 119_808)
    d_wide = 119_808
    recipe_u = get_recipe(batch_size=b_n, z_dim=4, num_particles=16)
    gan_u = recipe_u.make_loss()
    g_u = _init_small_deterministic(_WideUncondGen(recipe_u.z_dim, d_wide, hidden=4), seed=251)
    d_u = _init_small_deterministic(_WideUncondCritic(d_wide, hidden=4), seed=252)
    p_u = recipe_u.make_prior()
    opt_gu, opt_du = recipe_u.make_optimizers(g_u, d_u, p_u, ema_critic=copy.deepcopy(d_u))
    spread_u = recipe_u.make_prior_regularizer(prior=p_u)
    pen_u = recipe_u.make_critic_penalty(opt_du)
    bind_formulation_records(recipe_u, opt_du, gan_u, spread_u, generator=g_u)

    rng = torch.Generator().manual_seed(253)
    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        real_u = torch.randn((b_n, d_wide), generator=rng)
        z_u, pids_u = p_u.sample(b_n, generator=rng)
        fake_u = g_u(z_u)

        opt_du.zero_grad(set_to_none=True)
        dl_u = gan_u.d_loss(d_u(real_u), d_u(fake_u.detach())) + pen_u(d_u, real_u, fake_u.detach())
        assert torch.isfinite(dl_u)
        dl_u.backward()
        _assert_grads_finite_and_nonzero(d_u)
        opt_du.step()

        with critic_g_step_mode(d_u):
            opt_gu.zero_grad(set_to_none=True)
            gl_u = gan_u.g_loss(d_u(fake_u), d_u(real_u).detach())
            tot_u = gl_u + spread_u(p_u.z[pids_u.unique()])
            assert torch.isfinite(tot_u)
            if hasattr(opt_gu, "set_sampled_rows"):
                opt_gu.set_sampled_rows(p_u.z, pids_u)
            constraint_geometry_backward(tot_u, opt_gu, (gl_u,))
            _assert_grads_finite_and_nonzero(g_u)
            opt_gu.step()

    _assert_params_finite(g_u)
    _assert_params_finite(d_u)

    # 2. Wide discrete-conditioned (D = 119_808, label: int64)
    recipe_c = get_recipe(batch_size=b_n, z_dim=4, num_particles=16)
    gan_c = recipe_c.make_loss()
    g_c = _init_small_deterministic(_WideDiscreteGen(recipe_c.z_dim, 4, d_wide, hidden=4), seed=261)
    d_c = _init_small_deterministic(_WideDiscreteCritic(d_wide, 4, hidden=4), seed=262)
    p_c = recipe_c.make_prior()
    opt_gc, opt_dc = recipe_c.make_optimizers(g_c, d_c, p_c, ema_critic=copy.deepcopy(d_c))
    spread_c = recipe_c.make_prior_regularizer(prior=p_c)
    pen_c = recipe_c.make_critic_penalty(opt_dc)
    bind_formulation_records(recipe_c, opt_dc, gan_c, spread_c, generator=g_c)

    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        real_c = torch.randn((b_n, d_wide), generator=rng)
        labels = torch.tensor([0, 1], dtype=torch.int64)
        z_c, pids_c = p_c.sample(b_n, generator=rng)
        fake_c = g_c(z_c, labels)

        opt_dc.zero_grad(set_to_none=True)
        dl_c = gan_c.d_loss(d_c(real_c, labels), d_c(fake_c.detach(), labels))
        dl_c = dl_c + pen_c(d_c, real_c, fake_c.detach(), labels)
        assert torch.isfinite(dl_c)
        dl_c.backward()
        _assert_grads_finite_and_nonzero(d_c)
        opt_dc.step()

        with critic_g_step_mode(d_c):
            opt_gc.zero_grad(set_to_none=True)
            gl_c = gan_c.g_loss(d_c(fake_c, labels), d_c(real_c, labels).detach())
            tot_c = gl_c + spread_c(p_c.z[pids_c.unique()])
            assert torch.isfinite(tot_c)
            if hasattr(opt_gc, "set_sampled_rows"):
                opt_gc.set_sampled_rows(p_c.z, pids_c)
            constraint_geometry_backward(tot_c, opt_gc, (gl_c,))
            _assert_grads_finite_and_nonzero(g_c)
            opt_gc.step()

    _assert_params_finite(g_c)
    _assert_params_finite(d_c)

    # 3. Wide BiGAN joint_g_loss (x: 65_536, z: 4) — test both 2-arg D(x, z) and concat D([x, z])
    d_bigan = 65_536
    z_dim = 4
    for two_arg in (True, False):
        recipe_b = get_recipe(batch_size=b_n, z_dim=z_dim, num_particles=16)
        gan_b = recipe_b.make_loss()
        g_b = _init_small_deterministic(_WideUncondGen(z_dim, d_bigan, hidden=4), seed=271)
        e_b = _init_small_deterministic(_WideBiGANEncoder(d_bigan, z_dim, hidden=4), seed=272)
        d_b: nn.Module = (
            _init_small_deterministic(_WideBiGANCritic(d_bigan, z_dim, hidden=4), seed=273)
            if two_arg
            else _init_small_deterministic(_WideUncondCritic(d_bigan + z_dim, hidden=4), seed=273)
        )
        p_b = recipe_b.make_prior()
        opt_gb, opt_db = recipe_b.make_optimizers(g_b, d_b, p_b, encoder=e_b, ema_critic=copy.deepcopy(d_b))
        spread_b = recipe_b.make_prior_regularizer(prior=p_b)
        pen_b = recipe_b.make_critic_penalty(opt_db)
        bind_formulation_records(recipe_b, opt_db, gan_b, spread_b, generator=g_b)

        with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
            real_x = torch.randn((b_n, d_bigan), generator=rng)
            z_b, pids_b = p_b.sample(b_n, generator=rng)
            fake_x = g_b(z_b)
            enc_z = e_b(real_x)

            opt_db.zero_grad(set_to_none=True)
            if two_arg:
                dl_b = gan_b.d_loss(d_b(real_x, enc_z.detach()), d_b(fake_x.detach(), z_b.detach()))
                dl_b = dl_b + pen_b(d_b, real_x, fake_x.detach(), enc_z.detach())
            else:
                jr_det = torch.cat((real_x, enc_z.detach()), dim=-1)
                jf_det = torch.cat((fake_x.detach(), z_b.detach()), dim=-1)
                dl_b = gan_b.d_loss(d_b(jr_det), d_b(jf_det)) + pen_b(d_b, jr_det, jf_det)
            assert torch.isfinite(dl_b)
            dl_b.backward()
            _assert_grads_finite_and_nonzero(d_b)
            opt_db.step()

            with critic_g_step_mode(d_b):
                opt_gb.zero_grad(set_to_none=True)
                if two_arg:
                    gl_b = gan_b.joint_g_loss(d_b(fake_x, z_b), d_b(real_x, enc_z))
                else:
                    gl_b = gan_b.joint_g_loss(
                        d_b(torch.cat((fake_x, z_b), dim=-1)),
                        d_b(torch.cat((real_x, enc_z), dim=-1)),
                    )
                tot_b = gl_b + spread_b(p_b.z[pids_b.unique()])
                assert torch.isfinite(tot_b)
                if hasattr(opt_gb, "set_sampled_rows"):
                    opt_gb.set_sampled_rows(p_b.z, pids_b)
                constraint_geometry_backward(tot_b, opt_gb, (gl_b,))
                _assert_grads_finite_and_nonzero(g_b)
                _assert_grads_finite_and_nonzero(e_b)
                opt_gb.step()

        _assert_params_finite(g_b)
        _assert_params_finite(e_b)
        _assert_params_finite(d_b)


@pytest.mark.parametrize(("proj_mode", "t_dx", "t_dc"), [("wide", 119_808, 16), ("compact", 16, 8)])
def test_default_recipe_wide_explicit_transport_inputs_wide_and_compact(
    proj_mode: str,
    t_dx: int,
    t_dc: int,
) -> None:
    """Explicit transport_inputs with both wide (119_808, 16) and compact (16, 8) projections stay <= 64 MiB."""
    b_n, d_full, c_critic = 2, 119_808, 239_648
    recipe = get_recipe(batch_size=b_n, z_dim=4, num_particles=16)
    gan = recipe.make_loss()

    gen_m = _init_small_deterministic(
        _DistillationGenWithProj(recipe.z_dim, t_dc, d_full, 16 if proj_mode == "compact" else 4, hidden=4),
        seed=281,
    )
    disc_m = _init_small_deterministic(_WidePairedCritic(d_full, c_critic, hidden=4), seed=282)
    prior = recipe.make_prior()
    opt_g, opt_d = recipe.make_optimizers(gen_m, disc_m, prior, ema_critic=copy.deepcopy(disc_m))
    spread = recipe.make_prior_regularizer(prior=prior)
    penalty = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=gen_m)

    rng = torch.Generator().manual_seed(283)
    with _AllocationBudgetGuard(max_bytes=_ALLOC_BUDGET_BYTES, max_eye_dim=1024):
        real_full = torch.randn((b_n, d_full), generator=rng)
        critic_ctx = torch.randn((b_n, c_critic), generator=rng)
        prompt_ctx = torch.randn((b_n, t_dc), generator=rng)
        z, pids = prior.sample(b_n, generator=rng)
        fake_full = gen_m(z, prompt_ctx)

        opt_d.zero_grad(set_to_none=True)
        d_loss = gan.d_loss(disc_m(real_full, critic_ctx), disc_m(fake_full.detach(), critic_ctx))
        d_loss = d_loss + penalty(disc_m, real_full, fake_full.detach(), critic_ctx)
        assert torch.isfinite(d_loss)
        d_loss.backward()
        _assert_grads_finite_and_nonzero(disc_m)
        opt_d.step()

        with critic_g_step_mode(disc_m):
            opt_g.zero_grad(set_to_none=True)
            if proj_mode == "wide":
                bundle: Any = (fake_full, real_full.detach(), prompt_ctx)
            else:
                bundle = ConditionalTransportInputs(
                    gen_m.project(fake_full),
                    gen_m.project(real_full.detach()),
                    prompt_ctx,
                )
            g_loss = gan.g_loss(
                disc_m(fake_full, critic_ctx),
                disc_m(real_full, critic_ctx).detach(),
                transport_inputs=bundle,
            )
            tot_g = g_loss + spread(prior.z[pids.unique()])
            assert torch.isfinite(tot_g)
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            _assert_grads_finite_and_nonzero(gen_m)
            opt_g.step()

    _assert_params_finite(gen_m)
    _assert_params_finite(disc_m)
    bank = opt_d.record.cond_fiber_bank
    if proj_mode == "wide":
        assert bank.strata == {}
        assert bank.d_x is None
    else:
        assert bank.d_x == t_dx
        assert bank.d_c == t_dc
        assert (0,) in bank.strata


# ---------------------------------------------------------------------------
# 3. Bank _MAX_BANK_DX = 256 Boundary & Bit-Exactness Parity
# ---------------------------------------------------------------------------


def test_v17_bank_max_dx_256_boundary_and_packet_validation() -> None:
    """UnifiedV17CondFiberBank accepts d_x<=256, skips d_x=257, and validates packets fail-closed."""
    assert _MAX_BANK_DX == 256
    assert _MAX_BANK_DC == 32
    rng = torch.Generator().manual_seed(301)
    c_2 = torch.randn((16, 2), dtype=torch.float64, generator=rng)

    # Accepts d_x = 128 in update_stratum and round-trip packet validation:
    bank_128 = UnifiedV17CondFiberBank()
    x_128 = torch.randn((16, 128), dtype=torch.float64, generator=rng)
    y_128 = torch.randn((16, 128), dtype=torch.float64, generator=rng)
    bank_128.update_stratum((0,), c_2, x_128, y_128)
    assert bank_128.d_x == 128 and bank_128.d_c == 2
    assert (0,) in bank_128.strata
    pkt_128 = bank_128.to_packet()
    validate_v17_bank_packet(pkt_128)
    bank_128_reloaded = UnifiedV17CondFiberBank()
    bank_128_reloaded.load_packet(pkt_128)
    _assert_bank_packets_bit_equal(pkt_128, bank_128_reloaded.to_packet())

    # Accepts d_x = 256 (exact boundary) in update_stratum and packet validation:
    bank_256 = UnifiedV17CondFiberBank()
    x_256 = torch.randn((16, 256), dtype=torch.float64, generator=rng)
    y_256 = torch.randn((16, 256), dtype=torch.float64, generator=rng)
    bank_256.update_stratum((0,), c_2, x_256, y_256)
    assert bank_256.d_x == 256 and bank_256.d_c == 2
    pkt_256 = bank_256.to_packet()
    validate_v17_bank_packet(pkt_256)
    bank_256_reloaded = UnifiedV17CondFiberBank()
    bank_256_reloaded.load_packet(pkt_256)
    _assert_bank_packets_bit_equal(pkt_256, bank_256_reloaded.to_packet())

    # Skips d_x = 257 in both update_stratum and query_stratum:
    bank_257 = UnifiedV17CondFiberBank()
    x_257 = torch.randn((16, 257), dtype=torch.float64, generator=rng)
    y_257 = torch.randn((16, 257), dtype=torch.float64, generator=rng)
    bank_257.update_stratum((0,), c_2, x_257, y_257)
    assert bank_257.d_x is None
    assert bank_257.d_c is None
    assert bank_257.strata == {}
    assert bank_257.query_stratum((0,), c_2, x_257, y_257) is None
    assert bank_128.query_stratum((0,), c_2, x_257, y_257) is None

    # validate_v17_bank_packet rejects d_x = 257 (and d_c = 33) fail-closed:
    bad_pkt_dx = copy.deepcopy(pkt_256)
    bad_pkt_dx["d_x"] = 257
    with pytest.raises(ValueError, match="invalid unified_v17 bank dimensions"):
        validate_v17_bank_packet(bad_pkt_dx)

    bad_pkt_dc = copy.deepcopy(pkt_256)
    bad_pkt_dc["d_c"] = 33
    with pytest.raises(ValueError, match="invalid unified_v17 bank dimensions"):
        validate_v17_bank_packet(bad_pkt_dc)


def test_v17_conditional_loss_lazy_allocation_bit_exact_parity() -> None:
    """Lazy operator allocation matches eager reference bit-for-bit across cold, active, and mixed strata."""
    rng = torch.Generator().manual_seed(311)
    b_n, d_x, d_c = 16, 4, 2

    def _check_parity(
        fake_in: torch.Tensor,
        real_in: torch.Tensor,
        ctx_in: torch.Tensor,
        cond_disc: Optional[torch.Tensor],
        init_rec: UnifiedV17StepRecord,
    ) -> UnifiedV17StepRecord:
        # Run 1: production lazy-allocated implementation
        rec_prod_1 = copy.deepcopy(init_rec)
        f_prod_1 = fake_in.detach().clone().requires_grad_(True)
        l_prod_1 = unified_v17_conditional_loss(f_prod_1, real_in, ctx_in, cond_disc=cond_disc, record=rec_prod_1)
        l_prod_1.backward()

        # Run 2: second identical fresh run for determinism
        rec_prod_2 = copy.deepcopy(init_rec)
        f_prod_2 = fake_in.detach().clone().requires_grad_(True)
        l_prod_2 = unified_v17_conditional_loss(f_prod_2, real_in, ctx_in, cond_disc=cond_disc, record=rec_prod_2)
        l_prod_2.backward()

        # Reference: pre-lazy eager-allocated implementation
        rec_ref = copy.deepcopy(init_rec)
        f_ref = fake_in.detach().clone().requires_grad_(True)
        l_ref = _eager_reference_v17_conditional_loss(f_ref, real_in, ctx_in, cond_disc=cond_disc, record=rec_ref)
        l_ref.backward()

        assert torch.isfinite(l_prod_1)
        assert f_prod_1.grad is not None and f_prod_2.grad is not None and f_ref.grad is not None
        assert torch.isfinite(f_prod_1.grad).all()
        assert float(f_prod_1.grad.abs().sum().item()) > 0.0

        # Bit-exact parity against eager reference:
        assert torch.equal(l_prod_1.detach(), l_ref.detach())
        assert torch.equal(f_prod_1.grad, f_ref.grad)
        assert rec_prod_1.t1c_cond_initialized == rec_ref.t1c_cond_initialized
        assert rec_prod_1.t1c_cond_ema == rec_ref.t1c_cond_ema
        assert rec_prod_1._step_scale == rec_ref._step_scale
        _assert_bank_packets_bit_equal(rec_prod_1.cond_fiber_bank.to_packet(), rec_ref.cond_fiber_bank.to_packet())

        # Bit-exact determinism across fresh runs:
        assert torch.equal(l_prod_1.detach(), l_prod_2.detach())
        assert torch.equal(f_prod_1.grad, f_prod_2.grad)
        _assert_bank_packets_bit_equal(
            rec_prod_1.cond_fiber_bank.to_packet(),
            rec_prod_2.cond_fiber_bank.to_packet(),
        )
        return rec_prod_1

    # 1. Cold start (inactive bank, step 1):
    f1 = torch.randn((b_n, d_x), generator=rng)
    r1 = torch.randn((b_n, d_x), generator=rng)
    c1 = torch.randn((b_n, d_c), generator=rng)
    rec_after_cold = _check_parity(f1, r1, c1, None, UnifiedV17StepRecord())
    assert (0,) in rec_after_cold.cond_fiber_bank.strata
    assert rec_after_cold.cond_fiber_bank.strata[(0,)]["n_eff"] == float(b_n)

    # 2. Active bank (warmed up so q is not None for all rows):
    f2 = torch.randn((b_n, d_x), generator=rng)
    r2 = torch.randn((b_n, d_x), generator=rng)
    c2 = torch.randn((b_n, d_c), generator=rng)
    q_check = rec_after_cold.cond_fiber_bank.query_stratum((0,), c2.double(), f2.double(), r2.double())
    assert q_check is not None, "expected active bank after 16-sample warmup"
    _check_parity(f2, r2, c2, None, rec_after_cold)

    # 3. Mixed-stratum batch (stratum 0 warm -> q is not None, stratum 1 cold -> q is None):
    disc_mixed = torch.cat((torch.zeros(b_n // 2, dtype=torch.int64), torch.ones(b_n // 2, dtype=torch.int64)))
    f3 = torch.randn((b_n, d_x), generator=rng)
    r3 = torch.randn((b_n, d_x), generator=rng)
    c3 = torch.randn((b_n, d_c), generator=rng)
    assert rec_after_cold.cond_fiber_bank.query_stratum((0,), c3[:8].double(), f3[:8].double(), r3[:8].double()) is not None
    assert rec_after_cold.cond_fiber_bank.query_stratum((1,), c3[8:].double(), f3[8:].double(), r3[8:].double()) is None
    rec_mixed = _check_parity(f3, r3, c3, disc_mixed, rec_after_cold)
    assert (0,) in rec_mixed.cond_fiber_bank.strata and (1,) in rec_mixed.cond_fiber_bank.strata

    # 4. Reverse mixed-stratum batch (stratum 0 cold -> q is None, stratum 1 warm -> q is not None),
    # exercising lazy allocation triggered on a non-first stratum:
    rec_warm_1 = UnifiedV17StepRecord()
    disc_only_1 = torch.ones(b_n, dtype=torch.int64)
    _ = unified_v17_conditional_loss(f1.clone().requires_grad_(True), r1, c1, cond_disc=disc_only_1, record=rec_warm_1)
    assert rec_warm_1.cond_fiber_bank.query_stratum((0,), c3[:8].double(), f3[:8].double(), r3[:8].double()) is None
    assert rec_warm_1.cond_fiber_bank.query_stratum((1,), c3[8:].double(), f3[8:].double(), r3[8:].double()) is not None
    _check_parity(f3, r3, c3, disc_mixed, rec_warm_1)


# ---------------------------------------------------------------------------
# 4. Issue #717 Semantic, Isolation, Activation, Resume & Fail-Loud Controls
# ---------------------------------------------------------------------------


def test_transport_inputs_distillation_teacher_isolation_and_grad_routing() -> None:
    """Explicit transport_inputs isolates teacher ref from cond_ot and routes grads strictly via fake."""
    b_n, d_full, d_neutral, d_teacher, d_proj, d_prompt = 8, 512, 256, 256, 16, 8
    rng = torch.Generator().manual_seed(401)
    gen_m = _init_small_deterministic(
        _DistillationGenWithProj(4, d_prompt, d_full, d_proj, hidden=8), seed=402
    )
    disc_m = _init_small_deterministic(_WidePairedCritic(d_full, d_neutral + d_teacher, hidden=8), seed=403)
    rec_base = UnifiedV17StepRecord()
    _attach_unified_v17_critic_hook(disc_m, rec_base)

    z = torch.randn((b_n, 4), generator=rng)
    real_full = torch.randn((b_n, d_full), generator=rng)
    neutral = torch.randn((b_n, d_neutral), generator=rng)
    teacher_a = torch.randn((b_n, d_teacher), generator=rng)
    teacher_b = teacher_a + 3.5 * torch.randn((b_n, d_teacher), generator=rng)
    prompt_a = torch.randn((b_n, d_prompt), generator=rng)
    prompt_b = prompt_a + 2.5 * torch.randn((b_n, d_prompt), generator=rng)
    cond_disc = torch.arange(b_n, dtype=torch.int64) % 2

    # Build a companion critic with zeroed teacher weights so fake_logits / real_logits stay
    # bit-identical while the critic hook still captures the full concat(neutral, teacher):
    disc_fixed_logits = copy.deepcopy(disc_m)
    with torch.no_grad():
        disc_fixed_logits.fc.weight[:, d_neutral:].zero_()

    def _cond_ot_eval(
        critic_mod: nn.Module,
        teacher_t: torch.Tensor,
        prompt_t: torch.Tensor,
        bundle_kind: str,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        ctx_d = torch.cat((neutral, teacher_t), dim=-1)
        gen_m.zero_grad(set_to_none=True)
        fake_full = gen_m(z, prompt_a)
        rec_on = UnifiedV17StepRecord()
        rec_off = UnifiedV17StepRecord()
        _attach_unified_v17_critic_hook(critic_mod, rec_on)
        f_log_on = critic_mod(fake_full, ctx_d)
        r_log_on = critic_mod(real_full.detach(), ctx_d).detach()

        _attach_unified_v17_critic_hook(critic_mod, rec_off)
        f_log_off = critic_mod(fake_full.detach(), ctx_d)
        r_log_off = critic_mod(real_full.detach(), ctx_d).detach()

        gan_on = UnifiedV17GANLoss(cond_ot_weight=1.5, record=rec_on)
        gan_off = UnifiedV17GANLoss(cond_ot_weight=0.0, record=rec_off)

        fp = gen_m.project(fake_full)
        rp = gen_m.project(real_full.detach())
        if bundle_kind == "none":
            bundle: Any = None
        elif bundle_kind == "tuple3":
            bundle = (fp, rp, prompt_t)
        elif bundle_kind == "dataclass":
            bundle = ConditionalTransportInputs(fp, rp, prompt_t)
        elif bundle_kind == "tuple4":
            bundle = (fp, rp, prompt_t, cond_disc)
        else:
            raise AssertionError(bundle_kind)

        loss_on = gan_on.g_loss(f_log_on, r_log_on, transport_inputs=bundle)
        loss_off = gan_off.g_loss(f_log_off, r_log_off, transport_inputs=bundle)
        loss_on.backward()
        proj_grad = None if gen_m.proj.weight.grad is None else gen_m.proj.weight.grad.detach().clone()
        return (loss_on - loss_off).detach(), proj_grad, rec_on.cond_fiber_bank.to_packet()

    # 1a. Fixed-logit teacher perturbation: exact 0.0 change in cond_ot, proj grad, and bank packet
    #     across all explicit bundle forms, while prompt_context perturbation gives a clear non-zero delta:
    for kind in ("tuple3", "dataclass", "tuple4"):
        ot_ta_pa, g_ta_pa, pkt_ta_pa = _cond_ot_eval(disc_fixed_logits, teacher_a, prompt_a, kind)
        ot_tb_pa, g_tb_pa, pkt_tb_pa = _cond_ot_eval(disc_fixed_logits, teacher_b, prompt_a, kind)
        ot_ta_pb, g_ta_pb, _ = _cond_ot_eval(disc_fixed_logits, teacher_a, prompt_b, kind)
        assert float((ot_ta_pa - ot_tb_pa).abs().item()) == 0.0, f"{kind}: teacher leaked into cond_ot"
        assert g_ta_pa is not None and g_tb_pa is not None and torch.equal(g_ta_pa, g_tb_pa)
        _assert_bank_packets_bit_equal(pkt_ta_pa, pkt_tb_pa)
        assert float((ot_ta_pa - ot_ta_pb).abs().item()) > 1e-4, f"{kind}: prompt_context had no effect"
        assert g_ta_pb is not None and float((g_ta_pa - g_ta_pb).abs().max().item()) > 1e-4

        # 1b. Live teacher-sensitive critic: cond_ot scalar matches within 1-ULP FP32 addition rounding,
        #     while proj grad (which depends strictly on cond_ot) and bank packet remain bit-for-bit exact:
        ot_live_a, g_live_a, pkt_live_a = _cond_ot_eval(disc_m, teacher_a, prompt_a, kind)
        ot_live_b, g_live_b, pkt_live_b = _cond_ot_eval(disc_m, teacher_b, prompt_a, kind)
        assert torch.allclose(ot_live_a, ot_live_b, atol=1e-6, rtol=0.0)
        assert g_live_a is not None and g_live_b is not None and torch.equal(g_live_a, g_live_b)
        _assert_bank_packets_bit_equal(pkt_live_a, pkt_live_b)

    # Positive semantic control: critic-captured path (transport_inputs=None) DOES depend on teacher
    # even when logits themselves are held fixed:
    ot_cap_ta, _, _ = _cond_ot_eval(disc_fixed_logits, teacher_a, prompt_a, "none")
    ot_cap_tb, _, _ = _cond_ot_eval(disc_fixed_logits, teacher_b, prompt_a, "none")
    assert float((ot_cap_ta - ot_cap_tb).abs().item()) > 1e-4

    # 2. Gradient routing: grads flow into BOTH proj and G via fake_proj (even with detached logits),
    #    while real_proj and prompt_context receive None grad even when requires_grad=True:
    for kind in ("tuple3", "dataclass", "tuple4"):
        gen_m.zero_grad(set_to_none=True)
        rec = UnifiedV17StepRecord()
        _attach_unified_v17_critic_hook(disc_m, rec)
        gan = UnifiedV17GANLoss(cond_ot_weight=1.5, record=rec)
        ctx_d = torch.cat((neutral, teacher_a), dim=-1)
        fake_full = gen_m(z, prompt_a)
        # Detach fake_logits so the ONLY gradient path to gen_m and gen_m.proj is through transport_inputs.fake:
        fake_logits = disc_m(fake_full, ctx_d).detach()
        real_logits = disc_m(real_full.detach(), ctx_d).detach()

        fake_proj = gen_m.project(fake_full)
        real_proj = gen_m.project(real_full.detach()).detach().requires_grad_(True)
        prompt_rg = prompt_a.clone().requires_grad_(True)
        if kind == "tuple3":
            bundle_g: Any = (fake_proj, real_proj, prompt_rg)
        elif kind == "dataclass":
            bundle_g = ConditionalTransportInputs(fake_proj, real_proj, prompt_rg)
        else:
            bundle_g = (fake_proj, real_proj, prompt_rg, cond_disc)

        loss = gan.g_loss(fake_logits, real_logits, transport_inputs=bundle_g)
        loss.backward()

        assert gen_m.proj.weight.grad is not None
        assert torch.isfinite(gen_m.proj.weight.grad).all()
        assert float(gen_m.proj.weight.grad.abs().sum().item()) > 0.0
        assert gen_m.out.weight.grad is not None
        assert torch.isfinite(gen_m.out.weight.grad).all()
        assert float(gen_m.out.weight.grad.abs().sum().item()) > 0.0
        assert real_proj.grad is None, f"{kind}: real_proj must not receive gradients"
        assert prompt_rg.grad is None, f"{kind}: prompt_context must not receive gradients"


@pytest.mark.parametrize(
    ("with_disc", "warm_bank", "thermal_scale", "hook_scaled"),
    [
        (False, False, 1.0, False),
        (False, True, 1.0, False),
        (True, True, 1.0, False),
        (False, True, 0.5, True),
        (True, True, 0.5, False),
    ],
)
def test_transport_inputs_bit_exact_parity_with_critic_capture(
    with_disc: bool,
    warm_bank: bool,
    thermal_scale: float,
    hook_scaled: bool,
) -> None:
    """Passing identical tensors via transport_inputs matches critic-captured g_loss bit-for-bit."""
    b_n, d_x, d_c = 16, 4, 2
    rng = torch.Generator().manual_seed(411)
    critic: nn.Module = (
        _init_small_deterministic(_MultiArgDiscCritic(d_x, d_c, 2, hidden=8), seed=412)
        if with_disc
        else _init_small_deterministic(_WidePairedCritic(d_x, d_c, hidden=8), seed=412)
    )
    disc_t = torch.arange(b_n, dtype=torch.int64) % 2 if with_disc else None

    init_rec = UnifiedV17StepRecord()
    if warm_bank:
        # Warm up both strata (if discrete) so query_stratum returns active operators:
        for _ in range(2):
            fw = torch.randn((b_n, d_x), generator=rng).requires_grad_(True)
            rw = torch.randn((b_n, d_x), generator=rng)
            cw = torch.randn((b_n, d_c), generator=rng)
            unified_v17_conditional_loss(fw, rw, cw, cond_disc=disc_t, record=init_rec)

    fake_base = torch.randn((b_n, d_x), generator=rng)
    real = torch.randn((b_n, d_x), generator=rng)
    ctx = torch.randn((b_n, d_c), generator=rng)

    def _eval(mode: str, s_th: float) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        rec = copy.deepcopy(init_rec)
        rec._thermal_scale = s_th if hook_scaled else 1.0
        c_copy = copy.deepcopy(critic)
        _attach_unified_v17_critic_hook(c_copy, rec)
        gan = UnifiedV17GANLoss(record=rec)

        fake = fake_base.clone().requires_grad_(True)
        if with_disc:
            assert disc_t is not None
            f_log = c_copy(fake, ctx, disc_t)
            r_log = c_copy(real, ctx, disc_t).detach()
        else:
            f_log = c_copy(fake, ctx)
            r_log = c_copy(real, ctx).detach()

        if not hook_scaled:
            rec._thermal_scale = s_th

        if mode == "captured":
            loss = gan.g_loss(f_log, r_log)
        elif mode == "tuple":
            bundle: Any = (fake, real, ctx, disc_t) if with_disc else (fake, real, ctx)
            loss = gan.g_loss(f_log, r_log, transport_inputs=bundle)
        else:
            loss = gan.g_loss(
                f_log,
                r_log,
                transport_inputs=ConditionalTransportInputs(fake, real, ctx, cond_disc=disc_t),
            )
        loss.backward()
        assert fake.grad is not None
        return loss.detach(), fake.grad.detach(), rec.cond_fiber_bank.to_packet()

    loss_cap, grad_cap, pkt_cap = _eval("captured", thermal_scale)
    loss_tup, grad_tup, pkt_tup = _eval("tuple", thermal_scale)
    loss_dc, grad_dc, pkt_dc = _eval("dataclass", thermal_scale)

    assert torch.equal(loss_cap, loss_tup)
    assert torch.equal(grad_cap, grad_tup)
    _assert_bank_packets_bit_equal(pkt_cap, pkt_tup)

    assert torch.equal(loss_cap, loss_dc)
    assert torch.equal(grad_cap, grad_dc)
    _assert_bank_packets_bit_equal(pkt_cap, pkt_dc)

    if thermal_scale < 1.0:
        # Semantic control: verify thermal scaling actually scaled the backward gradient!
        _, grad_unscaled, _ = _eval("tuple", 1.0)
        assert torch.allclose(grad_tup, grad_unscaled * thermal_scale, atol=1e-6, rtol=1e-5)


def test_transport_inputs_critic_capture_and_mask_heuristic_isolation() -> None:
    """Explicit transport_inputs works without critic hooks, ignores critic cond_f, and bypasses mask heuristics."""
    b_n, d_x, d_c = 8, 6, 4
    rng = torch.Generator().manual_seed(421)
    fake_proj_base = torch.randn((b_n, d_x), generator=rng)
    real_proj = torch.randn((b_n, d_x), generator=rng)
    prompt_ctx = torch.randn((b_n, d_c), generator=rng)

    # 1. Works with NO critic capture hook attached (uses self.record):
    rec_unhooked = UnifiedV17StepRecord()
    gan_unhooked = UnifiedV17GANLoss(record=rec_unhooked)
    raw_f_logits = torch.randn((b_n,), generator=rng, requires_grad=True)
    raw_r_logits = torch.randn((b_n,), generator=rng)
    fp_unhooked = fake_proj_base.clone().requires_grad_(True)
    loss_unhooked = gan_unhooked.g_loss(
        raw_f_logits,
        raw_r_logits,
        transport_inputs=(fp_unhooked, real_proj, prompt_ctx),
    )
    loss_unhooked.backward()
    assert torch.isfinite(loss_unhooked)
    assert fp_unhooked.grad is not None and float(fp_unhooked.grad.abs().sum().item()) > 0.0
    assert rec_unhooked.t1c_cond_initialized is True
    assert rec_unhooked.cond_fiber_bank.d_x == d_x and rec_unhooked.cond_fiber_bank.d_c == d_c
    assert list(rec_unhooked.cond_fiber_bank.strata.keys()) == [(0,)]

    # 2. Does NOT leak critic discrete args cond_f into 3-tuple transport_inputs:
    disc_critic = _init_small_deterministic(_MultiArgDiscCritic(10, 4, 2, hidden=8), seed=422)
    rec_disc = UnifiedV17StepRecord()
    _attach_unified_v17_critic_hook(disc_critic, rec_disc)
    gan_disc = UnifiedV17GANLoss(record=rec_disc)
    x_crit_f = torch.randn((b_n, 10), generator=rng, requires_grad=True)
    x_crit_r = torch.randn((b_n, 10), generator=rng)
    c_crit = torch.randn((b_n, 4), generator=rng)
    labels_crit = torch.arange(b_n, dtype=torch.int64) % 2
    f_log_disc = disc_critic(x_crit_f, c_crit, labels_crit)
    r_log_disc = disc_critic(x_crit_r, c_crit, labels_crit).detach()
    assert getattr(f_log_disc, "_t1c_cond", None) is not None

    fp_disc = fake_proj_base.clone().requires_grad_(True)
    loss_disc = gan_disc.g_loss(
        f_log_disc,
        r_log_disc,
        transport_inputs=(fp_disc, real_proj, prompt_ctx),
    )
    loss_disc.backward()
    assert list(rec_disc.cond_fiber_bank.strata.keys()) == [(0,)]
    assert fp_disc.grad is not None and torch.equal(fp_disc.grad, fp_unhooked.grad)
    _assert_bank_packets_bit_equal(
        rec_disc.cond_fiber_bank.to_packet(),
        rec_unhooked.cond_fiber_bank.to_packet(),
    )

    # 3. Bypasses both masked-pair heuristics (extract_masked_pair & extract_complete_mask_conditioned_pair):
    mask_pat = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
        * 2,
        dtype=torch.float32,
    )
    x_vals_f = (torch.randn((b_n, 4), generator=rng) + 2.5).requires_grad_(True)
    x_vals_r = torch.randn((b_n, 4), generator=rng) + 2.5
    # Case 3a: zero-imputed partial observation [x_obs, mask]
    xf_zero_imp = torch.cat((x_vals_f * mask_pat, mask_pat), dim=-1)
    xr_zero_imp = torch.cat((x_vals_r * mask_pat, mask_pat), dim=-1)
    assert extract_masked_pair(xf_zero_imp, None, xr_zero_imp, None) is not None
    # Case 3b: complete mask-conditioned observation [x_complete, mask]
    xf_complete = torch.cat((x_vals_f, mask_pat), dim=-1)
    xr_complete = torch.cat((x_vals_r, mask_pat), dim=-1)
    assert extract_complete_mask_conditioned_pair(xf_complete, None, xr_complete, None) is not None

    mask_critic = _init_small_deterministic(_WideUncondCritic(8, hidden=8), seed=423)
    for xf_m, xr_m in ((xf_zero_imp, xr_zero_imp), (xf_complete, xr_complete)):
        rec_m = UnifiedV17StepRecord()
        _attach_unified_v17_critic_hook(mask_critic, rec_m)
        gan_m = UnifiedV17GANLoss(record=rec_m)
        fl_m = mask_critic(xf_m)
        rl_m = mask_critic(xr_m).detach()
        fp_m = fake_proj_base.clone().requires_grad_(True)
        loss_m = gan_m.g_loss(fl_m, rl_m, transport_inputs=(fp_m, real_proj, prompt_ctx))
        loss_m.backward()
        assert torch.isfinite(loss_m)
        assert rec_m.t1c_cond_initialized is True
        assert fp_m.grad is not None and torch.equal(fp_m.grad, fp_unhooked.grad)
        _assert_bank_packets_bit_equal(
            rec_m.cond_fiber_bank.to_packet(),
            rec_unhooked.cond_fiber_bank.to_packet(),
        )


def test_transport_inputs_bank_activation_and_exact_checkpoint_resume() -> None:
    """Compact projected transport_inputs activates CondFiberBank and resumes bit-for-bit across checkpoints."""
    b_n, d_full, d_neutral, d_teacher, d_proj, d_prompt = 16, 512, 256, 256, 16, 8

    def _build_stack():
        recipe = get_recipe(batch_size=b_n, z_dim=4, num_particles=32)
        gan = recipe.make_loss()
        gen_m = _init_small_deterministic(
            _DistillationGenWithProj(recipe.z_dim, d_prompt, d_full, d_proj, hidden=8), seed=431
        )
        disc_m = _init_small_deterministic(_WidePairedCritic(d_full, d_neutral + d_teacher, hidden=8), seed=432)
        prior = recipe.make_prior()
        opt_g, opt_d = recipe.make_optimizers(gen_m, disc_m, prior, ema_critic=copy.deepcopy(disc_m))
        spread = recipe.make_prior_regularizer(prior=prior)
        penalty = recipe.make_critic_penalty(opt_d)
        bind_formulation_records(recipe, opt_d, gan, spread, generator=gen_m)
        return recipe, gan, gen_m, disc_m, prior, opt_g, opt_d, spread, penalty

    def _one_step(
        gan: UnifiedV17GANLoss,
        gen_m: _DistillationGenWithProj,
        disc_m: nn.Module,
        prior: Any,
        opt_g: Any,
        opt_d: Any,
        spread: Any,
        penalty: Any,
        rng: torch.Generator,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        real_full = torch.randn((b_n, d_full), generator=rng)
        neutral = torch.randn((b_n, d_neutral), generator=rng)
        teacher = torch.randn((b_n, d_teacher), generator=rng)
        critic_ctx = torch.cat((neutral, teacher), dim=-1)
        prompt_ctx = torch.randn((b_n, d_prompt), generator=rng)
        z, pids = prior.sample(b_n, generator=rng)
        fake_full = gen_m(z, prompt_ctx)

        opt_d.zero_grad(set_to_none=True)
        d_loss = gan.d_loss(disc_m(real_full, critic_ctx), disc_m(fake_full.detach(), critic_ctx))
        d_loss = d_loss + penalty(disc_m, real_full, fake_full.detach(), critic_ctx)
        d_loss.backward()
        opt_d.step()

        with critic_g_step_mode(disc_m):
            opt_g.zero_grad(set_to_none=True)
            g_loss = gan.g_loss(
                disc_m(fake_full, critic_ctx),
                disc_m(real_full, critic_ctx).detach(),
                transport_inputs=ConditionalTransportInputs(
                    gen_m.project(fake_full),
                    gen_m.project(real_full.detach()),
                    prompt_ctx,
                ),
            )
            tot_g = g_loss + spread(prior.z[pids.unique()])
            if hasattr(opt_g, "set_sampled_rows"):
                opt_g.set_sampled_rows(prior.z, pids)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()
        return d_loss.detach(), g_loss.detach()

    # Uninterrupted 4-step run:
    _, gan_a, gen_a, disc_a, prior_a, opt_ga, opt_da, spread_a, pen_a = _build_stack()
    rng_a = torch.Generator().manual_seed(433)
    losses_a: List[Tuple[torch.Tensor, torch.Tensor]] = []
    ckpt: Dict[str, Any] = {}
    for step in range(4):
        losses_a.append(_one_step(gan_a, gen_a, disc_a, prior_a, opt_ga, opt_da, spread_a, pen_a, rng_a))
        if step == 1:
            # Verify compact bank activated (for d_c=8 -> p=10 -> threshold=12, after step 1 n_eff=16 -> active on step 2):
            bank_a = opt_da.record.cond_fiber_bank
            assert bank_a.d_c == d_prompt and bank_a.d_x == d_proj
            assert (0,) in bank_a.strata
            assert bank_a.strata[(0,)]["n_eff"] > 12.0
            assert opt_da.record.t1c_cond_initialized is True
            ckpt = {
                "gen": copy.deepcopy(gen_a.state_dict()),
                "disc": copy.deepcopy(disc_a.state_dict()),
                "prior": copy.deepcopy(prior_a.state_dict()),
                "opt_g": copy.deepcopy(opt_ga.state_dict()),
                "opt_d": copy.deepcopy(opt_da.state_dict()),
                "rng": rng_a.get_state().clone(),
            }

    # Resumed fresh trainer/optimizers from step 2 checkpoint:
    _, gan_b, gen_b, disc_b, prior_b, opt_gb, opt_db, spread_b, pen_b = _build_stack()
    gen_b.load_state_dict(ckpt["gen"])
    disc_b.load_state_dict(ckpt["disc"])
    prior_b.load_state_dict(ckpt["prior"])
    opt_gb.load_state_dict(ckpt["opt_g"])
    opt_db.load_state_dict(ckpt["opt_d"])
    rng_b = torch.Generator()
    rng_b.set_state(ckpt["rng"])

    losses_b: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(2):
        losses_b.append(_one_step(gan_b, gen_b, disc_b, prior_b, opt_gb, opt_db, spread_b, pen_b, rng_b))

    for (dl_a, gl_a), (dl_b, gl_b) in zip(losses_a[2:], losses_b):
        assert torch.equal(dl_a, dl_b)
        assert torch.equal(gl_a, gl_b)
    for pa, pb in zip(gen_a.parameters(), gen_b.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(disc_a.parameters(), disc_b.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(prior_a.parameters(), prior_b.parameters()):
        assert torch.equal(pa, pb)
    _assert_bank_packets_bit_equal(
        opt_da.record.cond_fiber_bank.to_packet(),
        opt_db.record.cond_fiber_bank.to_packet(),
    )


def test_transport_inputs_cond_ot_weight_zero_ablation_control(monkeypatch: pytest.MonkeyPatch) -> None:
    """cond_ot_weight == 0.0 still validates transport_inputs, skips conditional loss, and leaves bank untouched."""
    b_n = 4
    rec = UnifiedV17StepRecord()
    gan = UnifiedV17GANLoss(weight=2.0, cond_ot_weight=0.0, record=rec)

    def _forbid_cond_loss(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise AssertionError("unified_v17_conditional_loss must not be called when cond_ot_weight == 0.0")

    monkeypatch.setattr("particlegan._unified_v17.loss.unified_v17_conditional_loss", _forbid_cond_loss)

    rng = torch.Generator().manual_seed(441)
    f_log = torch.randn((b_n, 2), generator=rng, requires_grad=True)
    r_log = torch.randn((b_n, 2), generator=rng)
    fake_p = torch.randn((b_n, 4), generator=rng, requires_grad=True)
    real_p = torch.randn((b_n, 4), generator=rng)
    ctx_p = torch.randn((b_n, 3), generator=rng)

    # Validation still fails loud on bad bundles:
    with pytest.raises(ValueError, match="shapes must match"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake_p, torch.randn((b_n, 5)), ctx_p))
    with pytest.raises(TypeError, match="ConditionalTransportInputs or a 3-/4-tuple"):
        gan.g_loss(f_log, r_log, transport_inputs=[fake_p, real_p, ctx_p])  # type: ignore[arg-type]

    # Valid bundle returns exact t1c.weight * rel_term without mutating bank or record:
    loss = gan.g_loss(f_log, r_log, transport_inputs=(fake_p, real_p, ctx_p))
    expected_rel = F.softplus(r_log.detach().mean(dim=1) - f_log.mean(dim=1)).mean()
    expected = gan.t1c.weight * expected_rel
    assert torch.equal(loss.detach(), expected.detach())
    loss.backward()
    assert fake_p.grad is None
    assert rec.cond_fiber_bank.strata == {}
    assert rec.t1c_cond_initialized is False


def test_transport_inputs_fail_loud_validation_controls() -> None:
    """Invalid transport_inputs callers, modes, containers, shapes, dtypes, and devices fail loud."""
    b_n = 4
    f_log = torch.randn(b_n, requires_grad=True)
    r_log = torch.randn(b_n)
    fake = torch.randn((b_n, 4), requires_grad=True)
    real = torch.randn((b_n, 4))
    ctx = torch.randn((b_n, 3))
    disc = torch.arange(b_n, dtype=torch.int64) % 2
    valid_bundle = (fake, real, ctx)

    # Base GANLoss rejects transport_inputs:
    for loss_kind in ("relativistic", "non_saturating"):
        with pytest.raises(ValueError, match="does not support explicit transport_inputs"):
            GANLoss(loss_kind).g_loss(f_log, r_log, transport_inputs=valid_bundle)

    gan = UnifiedV17GANLoss()

    # Incompatible UnifiedV17GANLoss arguments / modes:
    with pytest.raises(ValueError, match="requires real_logits"):
        gan.g_loss(f_log, None, transport_inputs=valid_bundle)
    with pytest.raises(ValueError, match="requires t1c_weight > 0"):
        UnifiedV17GANLoss(weight=0.0).g_loss(f_log, r_log, transport_inputs=valid_bundle)
    with pytest.raises(ValueError, match="requires conditional_fibre='slack'"):
        UnifiedV17GANLoss(conditional_fibre="calibrated").g_loss(f_log, r_log, transport_inputs=valid_bundle)
    with pytest.raises(ValueError, match="requires conditional_fibre='slack'"):
        UnifiedV17GANLoss(conditional_fibre="joint").g_loss(f_log, r_log, transport_inputs=valid_bundle)

    # Batch size & shape mismatches:
    with pytest.raises(ValueError, match="fake_logits batch size"):
        gan.g_loss(f_log, torch.randn(b_n + 1), transport_inputs=valid_bundle)
    with pytest.raises(ValueError, match="transport_inputs batch size"):
        gan.g_loss(f_log, r_log, transport_inputs=(torch.randn(b_n + 1, 4), torch.randn(b_n + 1, 4), torch.randn(b_n + 1, 3)))
    with pytest.raises(ValueError, match="context batch size"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, torch.randn(b_n + 1, 3)))
    with pytest.raises(ValueError, match="fake and real shapes must match"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, torch.randn(b_n, 5), ctx))

    # Dtype validation:
    with pytest.raises(ValueError, match="floating-point"):
        gan.g_loss(f_log, r_log, transport_inputs=(torch.ones(b_n, 4, dtype=torch.int64), real, ctx))
    with pytest.raises(ValueError, match="floating-point"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, torch.ones(b_n, 4, dtype=torch.int64), ctx))
    with pytest.raises(ValueError, match="floating-point"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, torch.ones(b_n, 3, dtype=torch.int64)))
    with pytest.raises(ValueError, match="integer or bool"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, torch.randn(b_n)))
    with pytest.raises(ValueError, match="integer or bool"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, torch.zeros(b_n, dtype=torch.complex64)))

    # Container type / arity / field type validation:
    with pytest.raises(TypeError, match="ConditionalTransportInputs or a 3-/4-tuple"):
        gan.g_loss(f_log, r_log, transport_inputs=[fake, real, ctx])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length 3 or 4"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real))
    with pytest.raises(ValueError, match="length 3 or 4"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, disc, disc))
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, "bad_ctx"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cond_disc must be a torch.Tensor or None"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, "bad_disc"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cond_disc must have"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, torch.zeros(b_n + 1, dtype=torch.int64)))

    # Empty / 0-D tensors:
    with pytest.raises(ValueError, match="numel\\(\\) > 0"):
        gan.g_loss(f_log, r_log, transport_inputs=(torch.empty((b_n, 0)), torch.empty((b_n, 0)), ctx))
    with pytest.raises(ValueError, match="ndim >= 1"):
        gan.g_loss(f_log, r_log, transport_inputs=(torch.tensor(1.0), torch.tensor(1.0), ctx))
    with pytest.raises(ValueError, match="non-empty with ndim >= 1"):
        gan.g_loss(torch.tensor(1.0, requires_grad=True), torch.tensor(1.0), transport_inputs=valid_bundle)
    with pytest.raises(ValueError, match="non-empty with ndim >= 1"):
        gan.g_loss(torch.empty((b_n, 0), requires_grad=True), torch.empty((b_n, 0)), transport_inputs=valid_bundle)

    # Device mismatches (CPU vs meta — works strictly on CPU-only machines):
    meta_fake = torch.empty((b_n, 4), device="meta")
    meta_real = torch.empty((b_n, 4), device="meta")
    meta_ctx = torch.empty((b_n, 3), device="meta")
    meta_disc = torch.empty((b_n,), dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="must share a device"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, meta_real, ctx))
    with pytest.raises(ValueError, match="must share a device"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, meta_ctx))
    with pytest.raises(ValueError, match="cond_disc device"):
        gan.g_loss(f_log, r_log, transport_inputs=(fake, real, ctx, meta_disc))
    with pytest.raises(ValueError, match="transport_inputs device"):
        gan.g_loss(f_log, r_log, transport_inputs=(meta_fake, meta_real, meta_ctx))
    with pytest.raises(ValueError, match="real_logits device"):
        gan.g_loss(f_log, torch.empty((b_n,), device="meta"), transport_inputs=valid_bundle)


def test_default_transport_inputs_none_zero_regression_and_public_export() -> None:
    """ConditionalTransportInputs is exported in particlegan.__all__ and omitting transport_inputs is unchanged."""
    assert "ConditionalTransportInputs" in particlegan.__all__
    assert particlegan.ConditionalTransportInputs is ConditionalTransportInputs

    b_n, d_x, d_c = 8, 4, 2
    rng = torch.Generator().manual_seed(451)
    critic = _init_small_deterministic(_WidePairedCritic(d_x, d_c, hidden=8), seed=452)
    fake_base = torch.randn((b_n, d_x), generator=rng)
    real = torch.randn((b_n, d_x), generator=rng)
    ctx = torch.randn((b_n, d_c), generator=rng)

    def _run(pass_explicit_none: bool) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        rec = UnifiedV17StepRecord()
        c_copy = copy.deepcopy(critic)
        _attach_unified_v17_critic_hook(c_copy, rec)
        gan = UnifiedV17GANLoss(record=rec)
        fake = fake_base.clone().requires_grad_(True)
        fl = c_copy(fake, ctx)
        rl = c_copy(real, ctx).detach()
        loss = gan.g_loss(fl, rl, transport_inputs=None) if pass_explicit_none else gan.g_loss(fl, rl)
        loss.backward()
        assert fake.grad is not None
        return loss.detach(), fake.grad.detach(), rec.cond_fiber_bank.to_packet()

    l_omit, g_omit, p_omit = _run(False)
    l_none, g_none, p_none = _run(True)
    assert torch.equal(l_omit, l_none)
    assert torch.equal(g_omit, g_none)
    _assert_bank_packets_bit_equal(p_omit, p_none)


@pytest.mark.parametrize("loss_kind", GANLoss.LOSSES)
def test_joint_g_loss_uncaptured_fallback_matches_base_gan_loss(loss_kind: str) -> None:
    """Uncaptured UnifiedV17GANLoss.joint_g_loss falls back cleanly to base GANLoss without re-entering g_loss."""
    rng = torch.Generator().manual_seed(461)
    f_base = torch.randn((4,), generator=rng)
    r_base = torch.randn((4,), generator=rng)

    f_v17 = f_base.clone().requires_grad_(True)
    r_v17 = r_base.clone().requires_grad_(True)
    l_v17 = UnifiedV17GANLoss(loss=loss_kind).joint_g_loss(f_v17, r_v17)
    l_v17.backward()

    f_ref = f_base.clone().requires_grad_(True)
    r_ref = r_base.clone().requires_grad_(True)
    l_ref = GANLoss(loss_kind).joint_g_loss(f_ref, r_ref)
    l_ref.backward()

    assert torch.equal(l_v17.detach(), l_ref.detach())
    assert f_v17.grad is not None and f_ref.grad is not None and torch.equal(f_v17.grad, f_ref.grad)
    assert r_v17.grad is not None and r_ref.grad is not None and torch.equal(r_v17.grad, r_ref.grad)
