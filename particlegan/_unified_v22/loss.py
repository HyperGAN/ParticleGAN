"""Unified-v22 4-Law + Zero-`eigh` CondFiber GANLoss & Coupling Primitive.

Self-contained Law 3 coupling and loss module importing directly from
``particlegan._unified_v22.atomic`` and ``particlegan._unified_v22.charts``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import weakref

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._bispf.thermal import _publish_thermal
from .._rhbi.loss import _split_shared_conditional_parts
from .._t1_coupling.critic import _lookup_t1c_capture_parts
from .._t3_dynamics.metric import born_infeld_aligned, discrete_pair_mask, sinkhorn_slack
from .._unified.loss import _zero_shrinkage_pooled_mean
from .bank import (
    _MAX_BANK_DC,
    _MAX_BANK_DX,
    _MAX_STRATA,
    UnifiedV22CondFiberBank,
    sym_eigensplit_zero_eigh,
)
from ..gan_loss import ConditionalTransportInputs, GANLoss, unpack_conditional_transport_inputs
from .atomic import (
    _compute_discrete_atomic_b12,
    compute_discrete_atomic_gate,
    match_inverse_atomic_targets,
    split_joint_table_pair,
    update_atomic_ledger,
)
from .charts import (
    _one_hot_f32,
    _quantile_1d_fast,
    _quantile_1d_sorted,
    compute_chart_valley_gate,
    deconflicted_chart_routing,
    deterministic_spatial_pool2d,
    project_chart_features,
    project_transport_features,
    simplicial_debiased_vertex_ot,
    update_streaming_charts,
)
from .fibers import (
    compute_eb_cond_fiber_loss,
    continuous_bigan_fiber_loss,
    discrete_cond_fiber_energy_loss,
    unmasked_marginal_energy_loss,
    evaluate_eb_cond_fiber_stratum,
    same_class_ell_quantile,
    split_embedded_discrete_strata,
)
from .obs_metric import (
    compute_spatial_contrast_confidence,
    estimate_intrinsic_subspace,
    extract_masked_or_complete_pair,
    mask_conditioned_fiber_transport_loss,
    masked_observation_transport_loss,
    singular_submanifold_normal_bi_if_singular,
    subspace_split_transport_loss,
)


_PHI1 = 0.6180339887498949
_PHI2 = 0.7548776662466927
_SINGULAR_NORMAL_BI_BASE = 0.75
_SINGULAR_NORMAL_BI_CONN_GAIN = 1.75
_SINGULAR_DISC_Q90_SCALE = 0.36


@torch.no_grad()
def _principal_axis_power(gram: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Deterministic zero-RNG power-iteration top eigenvector on symmetric PSD ``[D, D]`` (`0` `eigh`/`svd`)."""
    d = int(gram.shape[0])
    idx = torch.arange(1, d + 1, device=gram.device, dtype=gram.dtype)
    v = torch.remainder(idx * _PHI1 + 0.25, 1.0) - 0.5
    v = v / v.norm().clamp_min(1e-12)
    for _ in range(iters):
        gv = gram @ v
        nrm = gv.norm()
        v = torch.where(nrm > 1e-20, gv / nrm.clamp_min(1e-20), v)
    nz = v.abs() > 1e-6
    if bool(nz.any()):
        first = v[torch.nonzero(nz, as_tuple=False)[0, 0]]
        v = torch.where(first < 0, -v, v)
    return v


def _rayleigh_spec_sq(z_cf: torch.Tensor, iters: int = 6) -> torch.Tensor:
    """Differentiable top squared singular value ``||z_cf||_2^2`` via detached power iteration + Rayleigh quotient (`0` SVD)."""
    if z_cf.shape[1] == 2:
        g00 = (z_cf[:, 0] * z_cf[:, 0]).sum()
        g01 = (z_cf[:, 0] * z_cf[:, 1]).sum()
        g11 = (z_cf[:, 1] * z_cf[:, 1]).sum()
        tr = g00 + g11
        disc = torch.sqrt((g00 - g11).square() + 4.0 * g01.square() + 1e-20)
        return 0.5 * (tr + disc)
    with torch.no_grad():
        zd = z_cf.detach()
        gram = zd.T @ zd
        v_top = _principal_axis_power(gram, iters=iters)
    return (z_cf @ v_top).square().sum()


# ---------------------------------------------------------------------------
# O(B_r^2) Exact MST Persistence & Smooth Born-Infeld Horizon Helpers
# ---------------------------------------------------------------------------

HORIZON_K_MODES: Tuple[str, ...] = ("smooth_1nn", "fixed_1nn", "smooth_knn", "legacy")


def validate_horizon_k_controls(
    horizon_k_mode: str = "smooth_1nn",
    horizon_k_ref: int = 256,
    horizon_k: Optional[int] = None,
) -> None:
    """Validate Born-Infeld horizon neighbor controls."""
    if type(horizon_k_mode) is not str or horizon_k_mode not in HORIZON_K_MODES:
        raise ValueError(
            f"horizon_k_mode must be one of {HORIZON_K_MODES}, got {horizon_k_mode!r}"
        )
    if type(horizon_k_ref) is not int or horizon_k_ref < 2:
        raise ValueError(f"horizon_k_ref must be an integer >= 2, got {horizon_k_ref!r}")
    if horizon_k is not None and (type(horizon_k) is not int or horizon_k < 1):
        raise ValueError(f"horizon_k must be None or a positive integer, got {horizon_k!r}")


@torch.no_grad()
def _prim_mst_max_cpu(d_yy: torch.Tensor) -> torch.Tensor:
    """Exact ``O(n^2)`` Prim MST maximum edge weight on CPU (0 RNG, bit-exact across dtypes)."""
    n = int(d_yy.shape[0])
    if n <= 1:
        return d_yy.new_zeros(())
    src = d_yy.detach()
    if src.dtype in (torch.bfloat16, torch.float16):
        arr = src.float().numpy()
    else:
        arr = src.numpy()
    # Exact identity on symmetric inputs; resolves 1-ULP GEMM cdist asymmetry cleanly.
    arr = np.minimum(arr, arr.T)
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    min_edge = arr[0].copy()
    min_edge[0] = np.inf
    max_w = 0.0
    for _ in range(n - 1):
        nxt = int(np.argmin(min_edge))
        w = float(min_edge[nxt])
        if not math.isfinite(w):
            return d_yy.new_tensor(w)
        if w > max_w:
            max_w = w
        in_tree[nxt] = True
        np.minimum(min_edge, arr[nxt], out=min_edge)
        min_edge[in_tree] = np.inf
    return d_yy.new_tensor(max_w)


@torch.no_grad()
def _untiled_minimax_max(d_sym: torch.Tensor) -> torch.Tensor:
    """Exact zero-sync untiled min-max closure for small graphs (``n <= 128``, peak <= 8 MiB)."""
    n = int(d_sym.shape[0])
    if n <= 1:
        return d_sym.new_zeros(())
    m_path = d_sym.clone()
    m_path.fill_diagonal_(0.0)
    n_steps = max(1, (n - 1).bit_length())
    for _ in range(n_steps):
        m_path = torch.minimum(
            m_path, torch.maximum(m_path.unsqueeze(2), m_path.unsqueeze(0)).amin(dim=1)
        )
    return m_path.amax()


@torch.no_grad()
def _boruvka_contracting_mst_max(
    d_sym: torch.Tensor,
    *,
    finish_sq_n: int = 128,
) -> torch.Tensor:
    """Exact ``O(n^2)`` worst-case Contracting Boruvka MST max edge weight on GPU/accelerators.

    Every round picks each supernode's cheapest incident edge, merges components via 2-pass
    Shiloach-Vishkin hooking using deterministic 1D ``scatter_reduce_('amin')`` + pointer
    jumping (strictly guaranteeing ``c <= m // 2`` and acyclic ``nxt[i] <= i``), and contracts
    the distance matrix ``[m, m] -> [c, c]`` via deterministic 2D ``scatter_reduce_('amin')``.
    Total work is ``<= sum_r (n / 2^r)^2 <= (4/3) n^2 = O(n^2)`` with ``O(n^2)`` peak memory,
    finishing via zero-sync untiled closure once contracted ``m <= finish_sq_n``.
    """
    n = int(d_sym.shape[0])
    if n <= 1:
        return d_sym.new_zeros(())
    if n <= finish_sq_n:
        return _untiled_minimax_max(d_sym)
    dev = d_sym.device
    inf = float("inf")
    cur_d = d_sym.clone()
    cur_d.fill_diagonal_(inf)
    max_w = d_sym.new_zeros(())
    m = n
    while m > 1:
        if m <= finish_sq_n:
            return torch.maximum(max_w, _untiled_minimax_max(cur_d))
        v_w, v_nb = cur_d.min(dim=1)
        valid = torch.isfinite(v_w)
        if not bool(valid.all()):
            if bool(torch.isnan(v_w).any()):
                return d_sym.new_tensor(float("nan"))
            return d_sym.new_tensor(inf)
        max_w = torch.maximum(max_w, v_w.amax())
        idx = torch.arange(m, device=dev, dtype=torch.long)
        # 2-pass deterministic Shiloach-Vishkin hooking ensures every supernode joins a
        # component of size >= 2 (c <= m // 2) while keeping nxt[i] <= i (strictly acyclic).
        hi = torch.maximum(idx, v_nb)
        lo = torch.minimum(idx, v_nb)
        nxt = idx.clone()
        nxt.scatter_reduce_(0, hi, lo, reduce="amin", include_self=True)
        pa2 = nxt
        pb2 = nxt[v_nb]
        hi2 = torch.maximum(pa2, pb2)
        lo2 = torch.minimum(pa2, pb2)
        nxt.scatter_reduce_(0, hi2, lo2, reduce="amin", include_self=True)
        steps = max(1, (m - 1).bit_length())
        for _ in range(steps):
            nxt = nxt[nxt]
        is_root = nxt == idx
        new_id_of_root = torch.cumsum(is_root.to(torch.long), dim=0) - 1
        c = int(new_id_of_root[-1].item()) + 1
        if c <= 1:
            break
        comp_id = new_id_of_root[nxt]
        row_idx = comp_id.unsqueeze(1).expand(m, m)
        d_cm = cur_d.new_full((c, m), inf)
        d_cm.scatter_reduce_(0, row_idx, cur_d, reduce="amin", include_self=True)
        col_idx = comp_id.unsqueeze(0).expand(c, m)
        d_cc = cur_d.new_full((c, c), inf)
        d_cc.scatter_reduce_(1, col_idx, d_cm, reduce="amin", include_self=True)
        d_cc.fill_diagonal_(inf)
        cur_d = d_cc
        m = c
    return max_w


@torch.no_grad()
def minimax_persistence_max(d_yy: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """Exact Vietoris-Rips ``H_0`` minimax persistence diameter (= MST max edge weight).

    Mathematically equals ``max_{u, v} min_{P: u -> v} max_{e in P} d_yy(e)`` for every
    symmetric non-negative distance matrix (cycle/cut property of MSTs), running in strictly
    ``O(n^2)`` worst-case time & memory instead of ``O(n^3 log n)`` min-max squaring.
    """
    del steps
    n = int(d_yy.shape[0])
    if n <= 1:
        return d_yy.new_zeros(())
    if d_yy.device.type == "cpu":
        return _prim_mst_max_cpu(d_yy)
    d_det = d_yy.detach()
    d_sym = torch.minimum(d_det, d_det.T)
    if n <= 128:
        return _untiled_minimax_max(d_sym)
    return _boruvka_contracting_mst_max(d_sym, finish_sq_n=128)


@torch.no_grad()
def batch_ell_quantile_tensor(
    y_real: torch.Tensor,
    nn_quantile: float = 0.25,
    *,
    akt_horizon: bool = True,
    akt_mode: str = "weibull",
    max_spatial: int = 8,
    horizon_k_mode: str = "smooth_1nn",
    horizon_k_ref: int = 256,
    horizon_k: Optional[int] = None,
    _precomputed_d_yy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync scale-equivariant nearest-neighbor Born-Infeld horizon quantile on device.

    Replaces the legacy ``k_nn = max(1, B_r // 200)`` floor-step discontinuity at ``B_r = 400``
    with smooth ``d``-dimensional density-compensated 1-NN (``horizon_k_mode="smooth_1nn"``):
    bit-for-bit identical to legacy for all ``B_r <= horizon_k_ref`` (default ``256``), sharp
    1-NN contraction on large discrete/high-D batches, smooth continuity across ``B_r = 64..2048``,
    and exact batch-size invariance on large low-D continuous batches (e.g. ``grid100``).
    """
    validate_horizon_k_controls(horizon_k_mode, horizon_k_ref, horizon_k)
    b_y = int(y_real.shape[0])
    if b_y <= 1:
        return y_real.new_tensor(1.0, dtype=torch.float32)
    y_flat = project_transport_features(y_real.detach(), max_spatial=max_spatial).float()
    dim = max(1, int(y_flat.shape[-1]))
    akt_exp = max(0.0, (1.0 / float(dim)) - 0.5)
    if akt_horizon and akt_exp > 0.0:
        if akt_mode == "weibull":
            q_rate = max(1e-6, -math.log(max(1e-6, 1.0 - float(nn_quantile))))
            akt_factor = ((2.0 * math.e * float(b_y)) / q_rate) ** akt_exp
        else:
            akt_factor = float(b_y) ** akt_exp
    else:
        akt_factor = 1.0
    scale = y_flat.abs().amax().clamp_min(1.0)
    y_unit = y_flat / scale
    if _precomputed_d_yy is not None and int(_precomputed_d_yy.shape[0]) == b_y:
        dist_unit = _precomputed_d_yy.detach().float() / scale
        dist_unit.fill_diagonal_(0.0)
    else:
        dist_unit = torch.cdist(y_unit, y_unit, p=2.0)
    d_max = dist_unit.amax()
    thresh = 1e-5 * d_max

    dist_unit.fill_diagonal_(float("inf"))
    p_q = float(nn_quantile) * float(max(0, b_y - 1))
    lo_q = int(math.floor(p_q))
    hi_q = min(b_y - 1, lo_q + 1)

    def _quantile_1d(v: torch.Tensor) -> torch.Tensor:
        s = v.reshape(-1).sort().values
        return s[lo_q] if lo_q == hi_q else (s[lo_q] + (p_q - lo_q) * (s[hi_q] - s[lo_q]))

    exact_pos_min: Optional[torch.Tensor] = None
    batch_scale = 1.0
    if horizon_k is not None:
        k_nn = min(b_y - 1, int(horizon_k))
        if k_nn == 1:
            if b_y > horizon_k_ref:
                _, nn_idx = dist_unit.min(dim=-1)
                nn_exact = torch.linalg.vector_norm(y_unit - y_unit[nn_idx], ord=2, dim=-1)
                q_raw = _quantile_1d(nn_exact)
                exact_pos_min = nn_exact.masked_fill(nn_exact <= thresh, float("inf")).amin()
            else:
                q_raw = _quantile_1d(dist_unit.amin(dim=-1))
        else:
            q_raw = _quantile_1d(torch.topk(dist_unit, k=k_nn, dim=-1, largest=False).values[:, -1])
    elif horizon_k_mode == "smooth_1nn":
        if b_y > horizon_k_ref:
            _, nn_idx = dist_unit.min(dim=-1)
            nn_exact = torch.linalg.vector_norm(y_unit - y_unit[nn_idx], ord=2, dim=-1)
            q_raw = _quantile_1d(nn_exact)
            exact_pos_min = nn_exact.masked_fill(nn_exact <= thresh, float("inf")).amin()
            if dim >= 2:
                batch_scale = (float(b_y - 1) / float(horizon_k_ref - 1)) ** (1.0 / float(dim))
        else:
            q_raw = _quantile_1d(dist_unit.amin(dim=-1))
    elif horizon_k_mode == "fixed_1nn":
        if b_y > horizon_k_ref:
            _, nn_idx = dist_unit.min(dim=-1)
            nn_exact = torch.linalg.vector_norm(y_unit - y_unit[nn_idx], ord=2, dim=-1)
            q_raw = _quantile_1d(nn_exact)
            exact_pos_min = nn_exact.masked_fill(nn_exact <= thresh, float("inf")).amin()
        else:
            q_raw = _quantile_1d(dist_unit.amin(dim=-1))
    elif horizon_k_mode == "smooth_knn":
        if b_y <= horizon_k_ref or dim < 2:
            q_raw = _quantile_1d(dist_unit.amin(dim=-1))
        else:
            k_f = min(float(b_y - 1), float(b_y) / float(horizon_k_ref))
            k_lo = max(1, int(math.floor(k_f)))
            k_hi = min(b_y - 1, k_lo + 1)
            alpha = k_f - float(k_lo)
            if k_hi == 1:
                q_raw = _quantile_1d(dist_unit.amin(dim=-1))
            elif k_lo == k_hi or alpha <= 0.0:
                q_raw = _quantile_1d(torch.topk(dist_unit, k=k_lo, dim=-1, largest=False).values[:, -1])
            else:
                top_v = torch.topk(dist_unit, k=k_hi, dim=-1, largest=False).values
                q_lo = _quantile_1d(top_v[:, k_lo - 1])
                q_hi = _quantile_1d(top_v[:, k_hi - 1])
                q_interp = (1.0 - alpha) * q_lo + alpha * q_hi
                # Keep discrete duplicate ties on tie_base rather than spiking into q_hi.
                q_raw = torch.where(q_lo <= thresh, q_lo, q_interp)
    else:  # "legacy"
        k_nn = min(b_y - 1, max(1, b_y // 200))
        if k_nn == 1:
            q_raw = _quantile_1d(dist_unit.amin(dim=-1))
        else:
            q_raw = _quantile_1d(torch.topk(dist_unit, k=k_nn, dim=-1, largest=False).values[:, -1])

    dist_unit.masked_fill_(dist_unit <= thresh, float("inf"))
    pos_min = dist_unit.amin()
    if exact_pos_min is not None:
        pos_min = torch.where(torch.isfinite(exact_pos_min), exact_pos_min, pos_min)
    rms_unit = y_unit.square().mean().sqrt()

    tie_base = torch.where(torch.isfinite(pos_min), 0.15 * pos_min, 0.05 * d_max)
    scaled_q = q_raw if batch_scale == 1.0 else (batch_scale * q_raw)
    raw_unit = torch.where(q_raw <= thresh, tie_base, scaled_q)
    nonzero_val = scale * akt_factor * raw_unit + 1e-6
    dirac_val = 0.05 * torch.clamp_min(scale * rms_unit, 1.0) + 1e-6
    return torch.where(d_max == 0.0, dirac_val, nonzero_val)


class _UnifiedV22CouplingBase(nn.Module):
    """Deconflicted piecewise Born-Infeld coupling with persistent Laguerre chart commitment.

    Combines:
    1. Pure-FP32 overflow-safe debiased Born-Infeld local transport (with energy-preserving
       8x8 spatial projection on >8x8 images for EMPF-class throughput).
    2. Persistent multi-batch streaming chart atlas ``(K_max >= 128)`` breaking the
       ``B_r < M`` horizon (e.g. ``grid100`` at ``B=64 < M=100``) paired with balanced
       Laguerre hard Monge chart commitment and a C^1 intra-mode halo dead-zone
       (eliminating 0.5-ghost barycentric averaging and false minibatch-absence kicks).
    3. Position-symmetric gap-guarded conformal multi-scale horizon ``ell(u, v) =
       sqrt(ell_tilde(u) * ell_tilde(v))`` (eliminating narrow-vs-wide mode conflation
       on ``vector_unequal_width`` while preserving exact zero Feydy self-coupling bias).
    4. Exchangeable midpoint ridge drift deconfliction on continuous conditioned fibers
       (eliminating off-diagonal context drift saturation on ``model_ddgan_gaussian_chain``).
    """

    def __init__(
        self,
        weight: float = 1.0,
        rho: float = 3.0,
        tau: float = 2.0,
        eps: float = 0.05,
        iters: int = 8,
        c_max: float = 20.0,
        beta_ell: float = 0.1,
        nn_quantile: float = 0.25,
        *,
        rapidity_screening: bool = True,
        self_coupling: str = "feydy_discrete",
        relativistic_weight: float = 0.5,
        scale_log_odds: bool = True,
        akt_horizon: bool = True,
        akt_mode: str = "weibull",
        slack_gain: float = 2.5,
        thermal_tau: float = 0.0,
        thermal_shock_mu: float = 0.15,
        cvx_mu_gain: float = 0.80,
        tail_spill_gain: float = 1.20,
        simplex_macro_settle: bool = True,
        simplex_curve_settle: bool = True,
        support_completion: bool = True,
        chart_capacity: int = 256,
        chart_weight: float = 0.0,
        halo_mult: float = 2.1,
        multiscale_horizon: bool = False,
        cond_drift_deconflict: bool = False,
        max_spatial: int = 16,
        # persistence / horizon controls
        horizon_k_mode: str = "smooth_1nn",
        horizon_k_ref: int = 256,
        horizon_k: Optional[int] = None,
    ) -> None:
        super().__init__()
        for name, val, positive in (
            ("weight", weight, False),
            ("rho", rho, True),
            ("tau", tau, False),
            ("eps", eps, True),
            ("c_max", c_max, True),
            ("beta_ell", beta_ell, True),
            ("relativistic_weight", relativistic_weight, False),
            ("slack_gain", slack_gain, False),
            ("thermal_tau", thermal_tau, False),
            ("thermal_shock_mu", thermal_shock_mu, False),
            ("cvx_mu_gain", cvx_mu_gain, True),
            ("tail_spill_gain", tail_spill_gain, False),
            ("chart_weight", chart_weight, False),
            ("halo_mult", halo_mult, True),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or (
                val <= 0.0 if positive else val < 0.0
            ):
                raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
        if beta_ell > 1.0:
            raise ValueError("beta_ell must be in (0, 1]")
        if isinstance(nn_quantile, bool) or not isinstance(nn_quantile, (int, float)) or not (0.0 < nn_quantile < 1.0):
            raise ValueError("nn_quantile must be in (0, 1)")
        if type(iters) is not int or iters < 1:
            raise ValueError("iters must be a positive integer")
        if type(chart_capacity) is not int or chart_capacity < 2:
            raise ValueError("chart_capacity must be an integer >= 2")
        if type(max_spatial) is not int or max_spatial < 2:
            raise ValueError("max_spatial must be an integer >= 2")
        for bname, bval in (
            ("rapidity_screening", rapidity_screening),
            ("scale_log_odds", scale_log_odds),
            ("akt_horizon", akt_horizon),
            ("simplex_macro_settle", simplex_macro_settle),
            ("simplex_curve_settle", simplex_curve_settle),
            ("support_completion", support_completion),
            ("multiscale_horizon", multiscale_horizon),
            ("cond_drift_deconflict", cond_drift_deconflict),
        ):
            if type(bval) is not bool:
                raise ValueError(f"{bname} must be a boolean")
        if type(akt_mode) is not str or akt_mode not in ("sqrt", "weibull"):
            raise ValueError("akt_mode must be 'sqrt' or 'weibull'")
        if type(self_coupling) is not str or self_coupling not in (
            "hollow",
            "feydy",
            "feydy_unique",
            "feydy_discrete",
            "feydy_atomic",
            "feydy_atomic_v15",
            "feydy_atomic_v21", "feydy_atomic_v22",
        ):
            raise ValueError(
                "self_coupling must be 'hollow', 'feydy', 'feydy_unique', 'feydy_discrete', 'feydy_atomic', 'feydy_atomic_v15', 'feydy_atomic_v21', or 'feydy_atomic_v22'"
            )

        validate_horizon_k_controls(horizon_k_mode, horizon_k_ref, horizon_k)

        self.weight = float(weight)
        self.rho = float(rho)
        self.tau = float(tau)
        self.eps = float(eps)
        self.iters = int(iters)
        self.c_max = float(c_max)
        self.beta_ell = float(beta_ell)
        self.nn_quantile = float(nn_quantile)
        self.rapidity_screening = rapidity_screening
        self.self_coupling = self_coupling
        self.relativistic_weight = float(relativistic_weight)
        self.scale_log_odds = scale_log_odds
        self.akt_horizon = akt_horizon
        self.akt_mode = akt_mode
        self.slack_gain = float(slack_gain)
        self.thermal_tau = float(thermal_tau)
        self.thermal_shock_mu = float(thermal_shock_mu)
        self.cvx_mu_gain = float(cvx_mu_gain)
        self.tail_spill_gain = float(tail_spill_gain)
        self.simplex_macro_settle = simplex_macro_settle
        self.simplex_curve_settle = simplex_curve_settle
        self.support_completion = support_completion
        self.chart_capacity = int(chart_capacity)
        self.chart_weight = float(chart_weight)
        self.halo_mult = float(halo_mult)
        self.multiscale_horizon = multiscale_horizon
        self.cond_drift_deconflict = cond_drift_deconflict
        self.max_spatial = int(max_spatial)
        self.horizon_k_mode = horizon_k_mode
        self.horizon_k_ref = int(horizon_k_ref)
        self.horizon_k = None if horizon_k is None else int(horizon_k)

        self.register_buffer("ell_ema", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ell_initialized", torch.tensor(False, dtype=torch.bool))
        self._ell_init_py: bool = False
        self.last_p_xy_slack: Optional[torch.Tensor] = None
        self._discrete_prior_step: bool = False
        self._simplicial_active_step: bool = False

    def bind_discrete_prior_step(self, active: bool, *, simplicial_active: bool = False) -> None:
        if type(simplicial_active) is not bool:
            raise ValueError("simplicial_active must be a boolean")
        self._discrete_prior_step = bool(active)
        self._simplicial_active_step = bool(active and simplicial_active)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._ell_init_py = bool(self.ell_initialized.item())

    @staticmethod
    def _born_infeld_pair_fp32(
        x: torch.Tensor,
        y: torch.Tensor,
        ell: torch.Tensor,
        *,
        return_dist: bool = False,
    ) -> Any:
        """Pure-FP32 scale-normalized overflow-safe C^infinity Born-Infeld pairwise costs.

        Normalizes ``(x, y, ell)`` by detached ``max(|x|, |y|, ell, 1)`` so inputs up to
        ``FLT_MAX`` never overflow FP32 GEMMs while preserving exact analytical gradients
        ``(x_i - y_j) / sqrt(ell^2 + ||x_i - y_j||_2^2)`` everywhere, including ``x_i == y_j``.
        """
        x_flat = x.reshape(x.shape[0], -1)
        work_dt = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
        is_work_dt = x_flat.dtype == work_dt
        dim = max(1, x_flat.shape[-1])
        ell_f = ell.detach() if ell.dtype == work_dt else ell.detach().to(dtype=work_dt)
        ell_f = ell_f.clamp_min(1e-6)
        same_xy = x is y

        if same_xy:
            # P3G-4: Fast x is y path skips duplicate y_flat, amax, division, and row-norm sum (-26 ops, bit-exact!).
            with torch.no_grad():
                x_det_f = x_flat.detach() if is_work_dt else x_flat.detach().to(dtype=work_dt)
                scale = torch.maximum(x_det_f.abs().amax(), ell_f.amax()).clamp_min(1.0)
            x_s = (x_flat if is_work_dt else x_flat.to(dtype=work_dt)) / scale
            ell_s = (ell_f / scale).clamp_min(1e-20)
            x_sq = x_s.square().sum(dim=-1)
            sq_s = x_sq.unsqueeze(1) + x_sq.unsqueeze(0) - 2.0 * (x_s @ x_s.T)
        else:
            y_flat = y.reshape(y.shape[0], -1)
            y_is_work_dt = y_flat.dtype == work_dt
            with torch.no_grad():
                x_det_f = x_flat.detach() if is_work_dt else x_flat.detach().to(dtype=work_dt)
                y_det_f = y_flat.detach() if y_is_work_dt else y_flat.detach().to(dtype=work_dt)
                scale = torch.maximum(
                    torch.maximum(x_det_f.abs().amax(), y_det_f.abs().amax()),
                    ell_f.amax(),
                ).clamp_min(1.0)
            x_s = (x_flat if is_work_dt else x_flat.to(dtype=work_dt)) / scale
            y_s = (y_flat if y_is_work_dt else y_flat.to(dtype=work_dt)) / scale
            ell_s = (ell_f / scale).clamp_min(1e-20)
            sq_s = (
                x_s.square().sum(dim=-1, keepdim=True)
                + y_s.square().sum(dim=-1).unsqueeze(0)
                - 2.0 * (x_s @ y_s.T)
            )
        sq_det = sq_s.detach()
        sq_clamped = sq_det.clamp_min(0.0)
        sq_s = sq_s + (sq_clamped - sq_det)
        rad_s = torch.sqrt(ell_s.square() + sq_s)
        diff_s = rad_s - ell_s
        with torch.no_grad():
            val_s = sq_clamped / (rad_s.detach() + ell_s).clamp_min(1e-30)
            c_corr = val_s - diff_s.detach()
            val_hat = val_s / ell_s
            ratio_max = torch.finfo(torch.float32).max * (0.25 / math.sqrt(float(dim) + 1.0))
            c_hat_f = val_hat.clamp_max(ratio_max)
            c_hat = c_hat_f if is_work_dt else c_hat_f.to(x_flat.dtype)
            d_xy = (torch.sqrt(sq_clamped) * scale).float() if return_dist else None
        c_s = diff_s + c_corr

        fmax = min(torch.finfo(x_flat.dtype).max, torch.finfo(work_dt).max) * (
            0.25 / math.sqrt(float(dim) + 1.0)
        )
        c_phys_f = (c_s * scale).clamp_max(fmax)
        c_phys = c_phys_f if is_work_dt else c_phys_f.to(x_flat.dtype)

        if return_dist:
            assert d_xy is not None
            return c_phys, c_hat, d_xy
        return c_phys, c_hat

    @staticmethod
    @torch.no_grad()
    def _born_infeld_c_hat_detached(
        x: torch.Tensor,
        y: torch.Tensor,
        ell: torch.Tensor,
        *,
        max_spatial: int = 8,
        return_dist: bool = False,
    ) -> Any:
        """Fast pure-FP32 overflow-safe detached dimensionless cost ``c_hat`` (optional physical ``d_xy``)."""
        x_flat = project_transport_features(x.detach(), max_spatial=max_spatial).float()
        y_flat = project_transport_features(y.detach(), max_spatial=max_spatial).float()
        dim = max(1, x_flat.shape[-1])
        ell_f = ell.detach().float().clamp_min(1e-6)
        scale = torch.maximum(
            torch.maximum(x_flat.abs().amax(), y_flat.abs().amax()),
            ell_f.amax(),
        ).clamp_min(1.0)
        dist_scaled = torch.cdist(x_flat / scale, y_flat / scale, p=2.0)
        inv_u = (ell_f / scale).clamp_min(1e-20)
        rad = torch.sqrt(inv_u.square() + dist_scaled.square())
        val_hat = dist_scaled.square() / ((rad + inv_u) * inv_u).clamp_min(1e-38)
        ratio_max = torch.finfo(torch.float32).max * (0.25 / math.sqrt(float(dim) + 1.0))
        c_hat = val_hat.clamp_max(ratio_max).to(x.dtype)
        if return_dist:
            return c_hat, dist_scaled * scale
        return c_hat

    @staticmethod
    def _born_infeld_aligned_fp32(x: torch.Tensor, y: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        """Row-wise aligned pure-FP32 (or FP64 when inputs are FP64) physical Born-Infeld distance ``[N]``."""
        x_flat = x.reshape(x.shape[0], -1)
        y_flat = y.reshape(y.shape[0], -1)
        work_dt = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
        dim = max(1, x_flat.shape[-1])
        ell_f = ell.detach().to(dtype=work_dt).clamp_min(1e-6)
        with torch.no_grad():
            scale = torch.maximum(
                torch.maximum(
                    x_flat.detach().to(dtype=work_dt).abs().amax(),
                    y_flat.detach().to(dtype=work_dt).abs().amax(),
                ),
                ell_f.amax(),
            ).clamp_min(1.0)
        diff_s = (x_flat.to(dtype=work_dt) - y_flat.to(dtype=work_dt)) / scale
        ell_s = (ell_f / scale).clamp_min(1e-20)
        sq_s = diff_s.square().sum(dim=-1)
        rad_s = torch.sqrt(ell_s.square() + sq_s)
        val_s = sq_s / (rad_s + ell_s).clamp_min(1e-30)
        c_s = (rad_s - ell_s) + (val_s - (rad_s - ell_s)).detach()
        fmax = min(torch.finfo(x_flat.dtype).max, torch.finfo(work_dt).max) * (
            0.25 / math.sqrt(float(dim) + 1.0)
        )
        return (c_s * scale).clamp_max(fmax).to(x_flat.dtype)

    @staticmethod
    @torch.no_grad()
    def _batch_ell_quantile_tensor(
        y_real: torch.Tensor,
        nn_quantile: float = 0.25,
        *,
        akt_horizon: bool = True,
        akt_mode: str = "weibull",
        max_spatial: int = 8,
        horizon_k_mode: str = "smooth_1nn",
        horizon_k_ref: int = 256,
        horizon_k: Optional[int] = None,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-sync scale-equivariant nearest-neighbor horizon quantile on device."""
        return batch_ell_quantile_tensor(
            y_real,
            nn_quantile,
            akt_horizon=akt_horizon,
            akt_mode=akt_mode,
            max_spatial=max_spatial,
            horizon_k_mode=horizon_k_mode,
            horizon_k_ref=horizon_k_ref,
            horizon_k=horizon_k,
            _precomputed_d_yy=_precomputed_d_yy,
        )

    def _get_ell_tensor(self, device: torch.device, record: Any = None) -> Tuple[torch.Tensor, bool]:
        if record is not None and hasattr(record, "t1c_ell_initialized"):
            init_cur = bool(record.t1c_ell_initialized)
            ell_t = getattr(record, "_t1c_ell_t", None)
            if ell_t is not None and ell_t.device == device:
                return ell_t, init_cur
            val = float(record._t1c_ell_scalar) if hasattr(record, "_t1c_ell_scalar") else float(record.t1c_ell_ema)
            t = torch.tensor(val, dtype=torch.float32, device=device)
            if hasattr(record, "_t1c_ell_t"):
                record._t1c_ell_t = t
            return t, init_cur
        return self.ell_ema.to(device=device, dtype=torch.float32), self._ell_init_py

    def _set_ell_tensor(self, ell_f32: torch.Tensor, record: Any = None) -> None:
        if self.ell_ema.device != ell_f32.device:
            self.ell_ema = ell_f32.detach().clone()
            self.ell_initialized = torch.tensor(True, dtype=torch.bool, device=ell_f32.device)
        else:
            self.ell_ema.copy_(ell_f32.detach())
            if not self._ell_init_py:
                self.ell_initialized.fill_(True)
        self._ell_init_py = True
        if record is not None and hasattr(record, "t1c_ell_initialized"):
            record.t1c_ell_initialized = True
            if hasattr(record, "_t1c_ell_t"):
                record._t1c_ell_t = ell_f32.detach()
            else:
                record.t1c_ell_ema = float(ell_f32.item())

    @torch.no_grad()
    def _update_ell(
        self,
        y_real: torch.Tensor,
        *,
        record: Any = None,
        allow_update: bool = True,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b_y = y_real.shape[0]
        ell_cur_f32, init_cur = self._get_ell_tensor(y_real.device, record)
        if not allow_update:
            out = ell_cur_f32.clamp_min(1e-6) if init_cur else y_real.new_tensor(1.0, dtype=torch.float32)
            return out.to(dtype=y_real.dtype)
        if b_y <= 1:
            out = ell_cur_f32.clamp_min(1.0) if init_cur else y_real.new_tensor(1.0, dtype=torch.float32)
            return out.to(dtype=y_real.dtype)

        q_f32 = self._batch_ell_quantile_tensor(
            y_real,
            self.nn_quantile,
            akt_horizon=self.akt_horizon,
            akt_mode=self.akt_mode,
            max_spatial=self.max_spatial,
            horizon_k_mode=self.horizon_k_mode,
            horizon_k_ref=self.horizon_k_ref,
            horizon_k=self.horizon_k,
            _precomputed_d_yy=_precomputed_d_yy,
        )
        new_ell_f32 = q_f32 if not init_cur else ((1.0 - self.beta_ell) * ell_cur_f32 + self.beta_ell * q_f32)
        self._set_ell_tensor(new_ell_f32, record)
        return new_ell_f32.clamp_min(1e-6).to(dtype=y_real.dtype)

    @torch.no_grad()
    def _conformal_local_horizons(
        self,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        ell_global: torch.Tensor,
        *,
        return_active: bool = False,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
    ) -> Any:
        """Position-symmetric gap-guarded conformal local horizons ``(ell_x, ell_y, d_yy)``.

        Evaluates the exact same detached target-scale field ``ell_tilde(.)`` on both
        ``x_t`` and ``y_t``, guaranteeing ``ell_conf(X, X) == ell_conf(X, Y)`` bit-for-bit
        at ``X == Y`` (exact zero Feydy self-coupling bias) while scaling local screening
        horizons linearly across narrow and wide modes (e.g. ``vector_unequal_width``).
        """
        xf = x_t.detach().float()
        yf = y_t.detach().float()
        b_f = xf.shape[0]
        b_r = yf.shape[0]
        ell_g = ell_global.detach().float().clamp_min(1e-6)
        scale: Optional[torch.Tensor] = None
        if _precomputed_d_yy is not None and int(_precomputed_d_yy.shape[0]) == b_r:
            d_yy = _precomputed_d_yy.detach().float()
        else:
            scale = torch.maximum(torch.maximum(xf.abs().amax(), yf.abs().amax()), ell_g).clamp_min(1.0)
            y_u = yf / scale
            d_yy = torch.cdist(y_u, y_u, p=2.0) * scale
        # P3G-4: Single topk(d_yy, k=k_patch) extracts BOTH (d1, d2, d3) at cols 1..3 AND patch neighbors (0 clone, 1 topk!).
        k_loc = min(3, b_r - 1)
        k_patch = min(max(8, k_loc + 1), b_r)
        p_dists, p_idx = torch.topk(d_yy, k=k_patch, dim=1, largest=False)
        d1 = p_dists[:, 1].clamp_min(1e-6)
        d2 = p_dists[:, min(2, k_patch - 1)].clamp_min(1e-6)
        d3 = p_dists[:, min(3, k_patch - 1)].clamp_min(1e-6)
        # Gap-guard: wide continuous modes satisfy d2 <= 2.8*d1 and d3 <= 2.8*d2,
        # whereas 1-or-2 point rare clusters jump across valleys and stay at d1/ell_g.
        smooth_mode = (d2 <= 2.8 * d1) & (d3 <= 2.8 * d2)
        r_pt = torch.where(smooth_mode, d2, d1)

        # Patch-smooth within each mode (k_patch <= 8 intra-mode neighbors within 3.2*d2)
        # so single-Gaussian Weibull tail variance averages out and homogeneous-width
        # targets (two_pole, ring16, grid100, ae_gan_hold) stay strictly at ell_g!
        if k_patch > 8:
            p_dists = p_dists[:, :8]
            p_idx = p_idx[:, :8]
        in_mode = (p_dists <= (3.2 * d2).unsqueeze(1)).to(dtype=torch.float32)
        in_mode[:, 0] = 1.0
        r_patch = (r_pt[p_idx] * in_mode).sum(dim=1) / in_mode.sum(dim=1).clamp_min(1.0)

        r_patch_s = r_patch.reshape(-1).sort().values
        n_rp = int(r_patch_s.numel())
        n_rpm1 = float(max(0, n_rp - 1))
        p15 = 0.15 * n_rpm1
        lo15 = int(math.floor(p15))
        hi15 = min(n_rp - 1, lo15 + 1)
        q15 = (
            r_patch_s[lo15]
            if lo15 == hi15
            else (r_patch_s[lo15] + (p15 - lo15) * (r_patch_s[hi15] - r_patch_s[lo15]))
        ).clamp_min(1e-6)
        p85 = 0.85 * n_rpm1
        lo85 = int(math.floor(p85))
        hi85 = min(n_rp - 1, lo85 + 1)
        q85 = (
            r_patch_s[lo85]
            if lo85 == hi85
            else (r_patch_s[lo85] + (p85 - lo85) * (r_patch_s[hi85] - r_patch_s[lo85]))
        )
        kappa_width = float((q85 / q15).item())
        u_width = min(1.0, max(0.0, (kappa_width - 2.85) / 0.85))
        g_width = u_width * u_width * (3.0 - 2.0 * u_width)
        if g_width <= 1e-4:
            ex, ey = ell_g.expand(b_f), ell_g.expand(b_r)
            return (ex, ey, d_yy, False) if return_active else (ex, ey, d_yy)

        if scale is None:
            scale = torch.maximum(torch.maximum(xf.abs().amax(), yf.abs().amax()), ell_g).clamp_min(1.0)
            y_u = yf / scale
        x_u = xf / scale
        q_ref = _quantile_1d_sorted(r_patch_s, self.nn_quantile).clamp_min(1e-6)
        s_target = (ell_g * (r_patch / q_ref)).clamp(0.70 * ell_g, 4.50 * ell_g)
        s_raw = (1.0 - g_width) * ell_g + g_width * s_target

        bw_u = (2.4 * s_raw / scale).clamp_min(1e-5)
        two_bw_sq = 2.0 * bw_u.unsqueeze(0).square()

        d2_yy_u = (d_yy / scale).square()
        w_yy = torch.softmax(-d2_yy_u / two_bw_sq, dim=1)
        ell_y = (w_yy @ s_raw).clamp_min(1e-6)

        d2_xy_u = torch.cdist(x_u, y_u, p=2.0).square()
        w_xy = torch.softmax(-d2_xy_u / two_bw_sq, dim=1)
        ell_x = (w_xy @ s_raw).clamp_min(1e-6)
        return (ell_x, ell_y, d_yy, True) if return_active else (ell_x, ell_y, d_yy)

    @torch.no_grad()
    def _screening_energy(self, c_hat: torch.Tensor) -> torch.Tensor:
        c_f = c_hat.float().clamp_min(0.0)
        if self.rapidity_screening:
            two_rho = 2.0 * self.rho
            return two_rho * torch.log1p(c_f / two_rho)
        return c_f.clamp_max(1e6)

    @torch.no_grad()
    def _sinkhorn_slack(
        self,
        c_hat: torch.Tensor,
        d_row: torch.Tensor,
        d_col: torch.Tensor,
        hollow: bool = False,
        pair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b_r, b_c = c_hat.shape
        energy = self._screening_energy(c_hat)
        L = c_hat.new_zeros((b_r + 1, b_c + 1), dtype=torch.float32)
        active = -energy / self.eps
        if pair_mask is not None:
            active = active.masked_fill(~pair_mask, float("-inf"))
        if hollow and b_r == b_c:
            active.fill_diagonal_(float("-inf"))
        L[:b_r, :b_c] = active
        L[:b_r, b_c] = (-0.5 * self.rho + 0.5 * self.tau * d_row.float()) / self.eps
        L[b_r, :b_c] = (-0.5 * self.rho - 0.5 * self.tau * d_col.float()) / self.eps

        log_row = L.new_full((b_r + 1,), -math.log(max(1, b_r)))
        log_row[b_r] = math.log(2.0)
        log_col = L.new_full((b_c + 1,), -math.log(max(1, b_c)))
        log_col[b_c] = math.log(2.0)

        u = torch.zeros_like(log_row)
        v = torch.zeros_like(log_col)
        for _ in range(self.iters):
            v = log_col - torch.logsumexp(L + u.unsqueeze(1), dim=0)
            u = log_row - torch.logsumexp(L + v.unsqueeze(0), dim=1)
        return torch.exp(L + u.unsqueeze(1) + v.unsqueeze(0)).to(c_hat.dtype)

    @staticmethod
    def _discrete_pair_mask(
        cond_row: Optional[torch.Tensor],
        cond_col: Optional[torch.Tensor],
        b_r: int,
        b_c: int,
    ) -> Optional[torch.Tensor]:
        if cond_row is None or cond_col is None:
            return None
        if cond_row.shape[0] != b_r or cond_col.shape[0] != b_c:
            return None
        r_flat = cond_row.detach().reshape(b_r, -1)
        c_flat = cond_col.detach().reshape(b_c, -1)
        if r_flat.shape[1] != c_flat.shape[1]:
            return None
        return (r_flat.unsqueeze(1) == c_flat.unsqueeze(0)).all(dim=-1)

    def _centered_log_odds(
        self,
        d_fake: torch.Tensor,
        d_real: torch.Tensor,
        *,
        ell: Optional[torch.Tensor] = None,
        detach_real: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b_f = d_fake.shape[0]
        b_r = d_real.shape[0]
        f_flat = d_fake.reshape(b_f, -1).mean(dim=1) if d_fake.ndim > 1 else d_fake.reshape(b_f)
        r_src = d_real.detach() if detach_real else d_real
        r_flat = r_src.reshape(b_r, -1).mean(dim=1) if r_src.ndim > 1 else r_src.reshape(b_r)
        # Scalar log-odds mean in double avoids cancellation on huge constant critic shifts (+1000).
        d_bar = 0.5 * (f_flat.detach().double().mean() + r_flat.detach().double().mean())
        if self.scale_log_odds and ell is not None:
            inv_ell = 1.0 / ell.detach().double().clamp_min(1e-6)
            f_centered = ((f_flat.double() - d_bar) * inv_ell).to(f_flat.dtype)
            r_centered = ((r_flat.double() - d_bar) * inv_ell).to(r_flat.dtype)
        else:
            f_centered = (f_flat.double() - d_bar).to(f_flat.dtype)
            r_centered = (r_flat.double() - d_bar).to(r_flat.dtype)
        return self.c_max * torch.tanh(f_centered / self.c_max), self.c_max * torch.tanh(r_centered / self.c_max)

    def critic_slack_loss(
        self,
        x_fake: torch.Tensor,
        y_real: torch.Tensor,
        d_fake: torch.Tensor,
        d_real: torch.Tensor,
        *,
        critic_weight: float = 0.0,
        record: Any = None,
        cond_fake: Optional[torch.Tensor] = None,
        cond_real: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if critic_weight == 0.0:
            return d_real.new_zeros(())
        b_f = x_fake.shape[0]
        b_r = y_real.shape[0]
        ell = self._update_ell(y_real, record=record, allow_update=False)
        c_hat_xy = self._born_infeld_c_hat_detached(
            x_fake, y_real, ell, max_spatial=self.max_spatial
        )
        d_fake_tilde, d_real_tilde = self._centered_log_odds(
            d_fake, d_real, ell=ell, detach_real=False
        )
        mask_xy = self._discrete_pair_mask(cond_fake, cond_real, b_f, b_r)
        P_xy = self._sinkhorn_slack(
            c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), hollow=False, pair_mask=mask_xy
        )
        p_row_slack = P_xy[:b_f, b_r]
        p_col_slack = P_xy[b_f, :b_r]
        slack_scale = ell.detach() if self.scale_log_odds else 1.0
        return float(critic_weight) * slack_scale * (
            -(p_col_slack * (0.5 * self.tau * d_real_tilde)).sum()
            + (p_row_slack * (0.5 * self.tau * d_fake_tilde)).sum()
        )

    @staticmethod
    @torch.no_grad()
    def _blocked_floyd_warshall_sym(g_mat: torch.Tensor, block_size: Optional[int] = None) -> torch.Tensor:
        """Exact symmetric all-pairs shortest paths via untiled (n<=128) or <=64 MiB blocked Floyd-Warshall (0 syncs)."""
        n = int(g_mat.shape[0])
        if n <= 1:
            return g_mat.clone()
        if n <= 128 and block_size is None:
            # 3E-P2: Untiled exact min-plus squaring for n<=128 (<=8 MiB, ~31 disps vs >150 blocked).
            d = g_mat.clone()
            n_steps = max(1, (n - 1).bit_length())
            for _ in range(n_steps):
                d = torch.minimum(d, (d.unsqueeze(2) + d.unsqueeze(0)).amin(dim=1))
            return d
        d = g_mat.clone()
        # 3E-P2: Adaptive <=64 MiB block size (at N=320: blk=163 -> 2 blocks, ~88 disps vs 337 at blk=16!).
        blk = (
            max(1, int(block_size))
            if block_size is not None
            else min(n, max(32, (64 * 1024 * 1024) // max(1, 4 * n * n)))
        )
        for s in range(0, n, blk):
            e = min(n, s + blk)
            bs = e - s
            # Phase 1: exact APSP on diagonal [bs, bs] block via ceil(log2(bs)) squarings
            d_ss = d[s:e, s:e]
            n_sub = max(1, (bs - 1).bit_length()) if bs > 1 else 0
            for _ in range(n_sub):
                d_ss = torch.minimum(d_ss, (d_ss.unsqueeze(2) + d_ss.unsqueeze(0)).amin(dim=1))
            d[s:e, s:e] = d_ss
            # Phase 2: symmetric pivot row [bs, n] (col is transpose)
            row = d[s:e, :]
            row = torch.minimum(row, (d_ss.unsqueeze(2) + row.unsqueeze(0)).amin(dim=1))
            d[s:e, :] = row
            d[:, s:e] = row.T
            # Phase 3: outer min-plus update [n, bs, n] -> [n, n] (<=64 MiB peak)
            cand = (row.T.unsqueeze(2) + row.unsqueeze(0)).amin(dim=1)
            torch.minimum(d, cand, out=d)
        return d

    @staticmethod
    @torch.no_grad()
    def _minimax_persistence_max(d_yy: torch.Tensor, steps: int = 8) -> torch.Tensor:
        """Exact bottleneck MST max edge weight in ``O(n^2)`` (CPU Prim / CUDA Contracting Boruvka)."""
        return minimax_persistence_max(d_yy, steps=steps)

    @staticmethod
    def _weyl_strided_indices(n: int, cap: int, phi: float, device: torch.device) -> torch.Tensor:
        offset = int(float(phi) * float(n)) % n
        return ((torch.arange(cap, device=device, dtype=torch.long) * n) // cap + offset) % n

    @staticmethod
    @torch.no_grad()
    def _compute_manifold_gates(
        y_flat: torch.Tensor,
        *,
        return_d_yy: bool = False,
    ) -> Any:
        b_r = y_flat.shape[0]
        y_scale = y_flat.float().abs().amax().clamp_min(1.0)
        if b_r < 4:
            if return_d_yy:
                return 0.0, 0.0, 0.1, y_scale, float(y_scale.item()), None
            return 0.0, 0.0, 0.1, y_scale, float(y_scale.item())
        y_u = y_flat.float() / y_scale
        d_yy = torch.cdist(y_u, y_u, p=2.0)
        off_y = ~torch.eye(b_r, dtype=torch.bool, device=y_u.device)
        nn_y = d_yy.masked_fill(~off_y, float("inf")).amin(dim=-1)
        q90_t = _quantile_1d_fast(nn_y, 0.90).clamp_min(1e-8)
        span_y = _quantile_1d_fast(d_yy[off_y], 0.90) / q90_t
        kappa_h0 = _UnifiedV22CouplingBase._minimax_persistence_max(d_yy, steps=8) / q90_t
        u_conn = ((10.0 - kappa_h0) / 3.0).clamp(0.0, 1.0)
        u_span = ((span_y - 1.15) / 0.25).clamp(0.0, 1.0)
        u_macro = ((span_y - 3.80) / 1.00).clamp(0.0, 1.0)
        s_conn = u_conn * u_conn * (3.0 - 2.0 * u_conn)
        s_span = u_span * u_span * (3.0 - 2.0 * u_span)
        s_macro = u_macro * u_macro * (3.0 - 2.0 * u_macro)
        g_conn_t = s_conn * s_span
        g_conn_v, g_macro_v, q90_y_u_v, y_scale_v = torch.stack(
            (g_conn_t, g_conn_t * s_macro, q90_t.clamp_min(1e-4), y_scale)
        ).tolist()
        if return_d_yy:
            return float(g_conn_v), float(g_macro_v), float(q90_y_u_v), y_scale, float(y_scale_v), d_yy * y_scale
        return float(g_conn_v), float(g_macro_v), float(q90_y_u_v), y_scale, float(y_scale_v)

    @staticmethod
    @torch.no_grad()
    def _record_prev_charts(record: Any) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if record is None or not bool(getattr(record, "chart_initialized", False)):
            return None, None
        csum = getattr(record, "chart_sum", None)
        ccnt = getattr(record, "chart_count", None)
        csq = getattr(record, "chart_sq_dev", None)
        if csum is None or ccnt is None or csq is None or csum.shape[0] == 0:
            return None, None
        denom = ccnt.detach().float().clamp_min(1e-8)
        charts = csum.detach().float() / denom.unsqueeze(1)
        radii = (csq.detach().float() / denom).clamp_min(1e-12).sqrt()
        return charts, radii

    @torch.no_grad()
    def _cached_discrete_atomic_gate(
        self,
        y_flat: torch.Tensor,
        *,
        record: Any = None,
        _y_cache_key: Optional[torch.Tensor] = None,
    ) -> float:
        key_t = _y_cache_key
        key_ver = int(getattr(key_t, "_version", 0)) if key_t is not None else -1
        key_shape = tuple(key_t.shape) if key_t is not None else ()
        ms_key = int(self.max_spatial)
        b12_cached: Optional[Tuple[float, float]] = None
        if record is not None and key_t is not None:
            cached_a = getattr(record, "_v22_y_atomic_b12_cache", None)
            if cached_a is not None:
                ref_a, a_ver, a_shape, a_ms, a_vals = cached_a
                if ref_a() is key_t and a_ver == key_ver and a_shape == key_shape and a_ms == ms_key:
                    b12_cached = a_vals
        if b12_cached is None:
            g_b12, _, y_sc_val = _compute_discrete_atomic_b12(y_flat)
            b12_cached = (g_b12, y_sc_val)
            if record is not None and key_t is not None:
                try:
                    ref_a_new = weakref.ref(key_t)
                except TypeError:
                    record._v22_y_atomic_b12_cache = None
                else:
                    record._v22_y_atomic_b12_cache = (ref_a_new, key_ver, key_shape, ms_key, b12_cached)
        prev_c, prev_r = self._record_prev_charts(record)
        return compute_discrete_atomic_gate(y_flat, charts=prev_c, radii=prev_r, _precomputed_b12=b12_cached)

    @torch.no_grad()
    def _compute_manifold_gates_eff(
        self,
        y_flat: torch.Tensor,
        *,
        record: Any = None,
        g_atom_precomputed: Optional[float] = None,
        return_atom: bool = False,
        return_d_yy: bool = False,
        _y_cache_key: Optional[torch.Tensor] = None,
    ) -> Any:
        key_t = _y_cache_key
        key_ver = int(getattr(key_t, "_version", 0)) if key_t is not None else -1
        key_shape = tuple(key_t.shape) if key_t is not None else ()
        ms_key = int(self.max_spatial)

        hit_m = False
        g_conn = 0.0
        g_macro = 0.0
        q90_y_u = 0.1
        y_scale_f = 1.0
        d_yy_out: Optional[torch.Tensor] = None
        if record is not None and key_t is not None:
            cached_m = getattr(record, "_v22_y_manifold_cache", None)
            if cached_m is not None:
                ref_m, c_ver, c_shape, c_ms, vals_m = cached_m
                if ref_m() is key_t and c_ver == key_ver and c_shape == key_shape and c_ms == ms_key:
                    g_conn, g_macro, q90_y_u, y_scale_f = vals_m
                    y_scale = y_flat.new_full((), y_scale_f, dtype=torch.float32)
                    hit_m = True
        if not hit_m:
            if return_d_yy:
                g_conn, g_macro, q90_y_u, y_scale, y_scale_f, d_yy_out = self._compute_manifold_gates(
                    y_flat, return_d_yy=True
                )
            else:
                g_conn, g_macro, q90_y_u, y_scale, y_scale_f = self._compute_manifold_gates(y_flat)
            if record is not None and key_t is not None:
                try:
                    ref_new = weakref.ref(key_t)
                except TypeError:
                    record._v22_y_manifold_cache = None
                else:
                    record._v22_y_manifold_cache = (
                        ref_new,
                        key_ver,
                        key_shape,
                        ms_key,
                        (g_conn, g_macro, q90_y_u, y_scale_f),
                    )

        g_atom_out: Optional[float] = g_atom_precomputed
        if self.self_coupling in ("feydy_atomic", "feydy_atomic_v15", "feydy_atomic_v21", "feydy_atomic_v22") and (g_conn > 0.0 or g_macro > 0.0):
            if g_atom_out is None:
                g_atom_out = self._cached_discrete_atomic_gate(
                    y_flat, record=record, _y_cache_key=key_t
                )
            if g_atom_out > 0.0:
                scale_a = 1.0 - float(g_atom_out)
                g_conn = float(g_conn * scale_a)
                g_macro = float(g_macro * scale_a)
        if return_atom and return_d_yy:
            return g_conn, g_macro, q90_y_u, y_scale, g_atom_out, d_yy_out
        if return_atom:
            return g_conn, g_macro, q90_y_u, y_scale, g_atom_out
        if return_d_yy:
            return g_conn, g_macro, q90_y_u, y_scale, d_yy_out
        return g_conn, g_macro, q90_y_u, y_scale

    @staticmethod
    @torch.no_grad()
    def _compute_curve_gate(y_flat: torch.Tensor, g_conn: float) -> float:
        """Compute local 1D-curve intrinsic dimension gate via batched power iteration + deflation (`0` `eigvalsh`)."""
        b_r = y_flat.shape[0]
        if g_conn <= 1e-4 or b_r < 12:
            return 0.0
        y_scale = y_flat.float().abs().amax().clamp_min(1.0)
        y_u = y_flat.float() / y_scale
        d_yy = torch.cdist(y_u, y_u, p=2.0)
        k_loc = min(9, b_r)
        if k_loc < 2:
            return float(g_conn)
        idx_k = torch.topk(d_yy, k=k_loc, dim=-1, largest=False).indices
        patches = y_u[idx_k]
        centered = patches - patches.mean(dim=1, keepdim=True)
        gram = torch.bmm(centered, centered.transpose(1, 2))  # [B, k_loc, k_loc]

        ks = torch.arange(1, k_loc + 1, device=gram.device, dtype=torch.float32)
        v1 = (torch.remainder(ks * _PHI1 + 0.13, 1.0) - 0.5).view(1, k_loc, 1).expand(b_r, k_loc, 1).clone()
        v1 = v1 / v1.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for _ in range(6):
            gv = torch.bmm(gram, v1)
            nrm = gv.norm(dim=1, keepdim=True)
            v1 = torch.where(nrm > 1e-18, gv / nrm.clamp_min(1e-18), v1)
        lam1 = (v1 * torch.bmm(gram, v1)).sum(dim=(1, 2)).clamp_min(0.0)

        gram_def = gram - lam1.view(b_r, 1, 1) * torch.bmm(v1, v1.transpose(1, 2))
        v2 = (torch.remainder(ks * _PHI2 + 0.37, 1.0) - 0.5).view(1, k_loc, 1).expand(b_r, k_loc, 1).clone()
        v2 = v2 - (v2 * v1).sum(dim=1, keepdim=True) * v1
        v2 = v2 / v2.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for _ in range(6):
            gv2 = torch.bmm(gram_def, v2)
            gv2 = gv2 - (gv2 * v1).sum(dim=1, keepdim=True) * v1
            nrm2 = gv2.norm(dim=1, keepdim=True)
            v2 = torch.where(nrm2 > 1e-18, gv2 / nrm2.clamp_min(1e-18), v2)
        lam2 = (v2 * torch.bmm(gram_def, v2)).sum(dim=(1, 2)).clamp_min(0.0)

        ratio_21 = torch.median(lam2 / lam1.clamp_min(1e-12))
        u_1d = ((0.11 - ratio_21) / 0.06).clamp(0.0, 1.0)
        s_1d = u_1d * u_1d * (3.0 - 2.0 * u_1d)
        return float((float(g_conn) * s_1d).item())

    @staticmethod
    @torch.no_grad()
    def _compute_valley_gate(
        y_flat: torch.Tensor,
        ell: torch.Tensor,
        rho: float,
        *,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
        return_tensor: bool = False,
    ) -> Any:
        b_r = y_flat.shape[0]
        if b_r < 8:
            return y_flat.new_zeros((), dtype=torch.float32) if return_tensor else 0.0
        yf = y_flat.float()
        ell_f = ell.detach().float()
        scale = torch.maximum(yf.abs().amax(), ell_f).clamp_min(1.0)
        yr = yf / scale
        if _precomputed_d_yy is not None and int(_precomputed_d_yy.shape[0]) == b_r:
            d_yy_nn = _precomputed_d_yy.detach().float().clone()
            d_yy_nn.fill_diagonal_(float("inf"))
            yy_q75 = _quantile_1d_fast(d_yy_nn.amin(dim=1), 0.75)
        else:
            d_yy = torch.cdist(yr, yr, p=2.0)
            d_yy.fill_diagonal_(float("inf"))
            yy_q75 = _quantile_1d_fast(d_yy.amin(dim=1), 0.75) * scale
        y_mid = 0.5 * (yr + torch.roll(yr, shifts=1, dims=0))
        d_my = torch.cdist(y_mid, yr, p=2.0)
        idx = torch.arange(b_r, device=yr.device)
        d_my[idx, idx] = float("inf")
        d_my[idx, (idx - 1) % b_r] = float("inf")
        mid_q75 = _quantile_1d_fast(d_my.amin(dim=1), 0.75) * scale
        denom_h = torch.maximum(yy_q75, ell_f).clamp_min(1e-8)
        nu_val = mid_q75 / denom_h
        u_val = ((nu_val - float(rho)) / 2.0).clamp(0.0, 1.0)
        w_t = u_val * u_val * (3.0 - 2.0 * u_val)
        return w_t if return_tensor else float(w_t.item())

    @staticmethod
    @torch.no_grad()
    def _split_two_sample_residuals(
        x_flat: torch.Tensor,
        y_flat: torch.Tensor,
        ell: Optional[torch.Tensor] = None,
        *,
        cvx_mu_gain: float = 0.80,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
        _precomputed_d_xy: Optional[torch.Tensor] = None,
        _precomputed_d_xx: Optional[torch.Tensor] = None,
        wv_tail_gain: float = 0.0,
        return_tail: bool = False,
    ) -> Any:
        xf = x_flat.detach() if x_flat.dtype == torch.float32 else x_flat.detach().float()
        yf = y_flat.detach() if y_flat.dtype == torch.float32 else y_flat.detach().float()
        bx, by = int(xf.shape[0]), int(yf.shape[0])
        dim_r = int(xf.shape[1]) if xf.ndim == 2 else 0
        # P3G-4: Low-D L1-resident NumPy FP32 fast path replaces 155 ATen ops with 1 tiny <=32 KB D2H transfer
        # (replaces the mandatory .tolist() sync 1-for-1 -> 0 extra CUDA syncs, <5e-7 exact FP32 match!).
        if 1 <= bx <= 256 and 1 <= by <= 256 and 1 <= dim_r <= 16 and yf.ndim == 2 and int(yf.shape[1]) == dim_r:
            if ell is not None:
                ell_row = ell.detach().to(device=xf.device, dtype=torch.float32).reshape(1, 1).expand(1, dim_r)
                packed_xy = torch.cat((xf, yf, ell_row), dim=0).cpu().numpy()
                xf_np = packed_xy[:bx]
                yf_np = packed_xy[bx : bx + by]
                ell_np_val: Optional[float] = float(packed_xy[bx + by, 0])
            else:
                packed_xy = torch.cat((xf, yf), dim=0).cpu().numpy()
                xf_np = packed_xy[:bx]
                yf_np = packed_xy[bx:]
                ell_np_val = None
            if (
                np.isfinite(xf_np).all()
                and np.isfinite(yf_np).all()
                and (ell_np_val is None or math.isfinite(ell_np_val))
            ):
                max_abs_np = max(float(np.max(np.abs(xf_np))), float(np.max(np.abs(yf_np))))
                if max_abs_np == 0.0 or (1e-15 <= max_abs_np <= 1e15):
                    scale_np = max(max_abs_np, 1.0)
                    inv_sc_np = np.float32(1.0 / scale_np)
                    xu_np = xf_np * inv_sc_np
                    yu_np = yf_np * inv_sc_np
                    x_sq_np = np.sum(xu_np * xu_np, axis=1)
                    y_sq_np = np.sum(yu_np * yu_np, axis=1)
                    d_xy_np = np.sqrt(
                        np.maximum(np.float32(0.0), x_sq_np[:, None] + y_sq_np[None, :] - np.float32(2.0) * (xu_np @ yu_np.T))
                    )
                    d_xx_np = np.sqrt(
                        np.maximum(np.float32(0.0), x_sq_np[:, None] + x_sq_np[None, :] - np.float32(2.0) * (xu_np @ xu_np.T))
                    )
                    np.fill_diagonal(d_xx_np, np.float32(0.0))
                    d_yy_np = np.sqrt(
                        np.maximum(np.float32(0.0), y_sq_np[:, None] + y_sq_np[None, :] - np.float32(2.0) * (yu_np @ yu_np.T))
                    )
                    np.fill_diagonal(d_yy_np, np.float32(0.0))

                    d_xy_f = float(d_xy_np.mean())
                    d_xx_f = float(d_xx_np.sum()) / max(1, bx * (bx - 1))
                    d_yy_f = float(d_yy_np.sum()) / max(1, by * (by - 1))
                    denom_ed_f = max(0.5 * (d_xy_f + 0.5 * (d_xx_f + d_yy_f)), 1e-8)
                    r_ed_f = (2.0 * d_xy_f - d_xx_f - d_yy_f) / denom_ed_f

                    mu_diff_np = xu_np.mean(axis=0) - yu_np.mean(axis=0)
                    mu_diff_sq_f = float(np.sum(mu_diff_np * mu_diff_np))
                    var_x_f = float(xu_np.var(axis=0, ddof=1).sum()) if bx > 1 else 0.0
                    var_y_f = float(yu_np.var(axis=0, ddof=1).sum()) if by > 1 else 0.0
                    r_mu_sq_raw_f = (mu_diff_sq_f - var_x_f / max(1, bx) - var_y_f / max(1, by)) / (denom_ed_f * denom_ed_f)
                    r_spread_f = (d_xx_f - d_yy_f) / denom_ed_f

                    def _q_np(s_arr: np.ndarray, q_f: float) -> float:
                        n_s = int(s_arr.shape[0])
                        pos = q_f * float(n_s - 1)
                        lo = int(math.floor(pos))
                        hi = min(n_s - 1, lo + 1)
                        return float(s_arr[lo] + (pos - lo) * (s_arr[hi] - s_arr[lo]))

                    b_min_np = min(bx, by)
                    yy_loo_full_np: Optional[np.ndarray] = None
                    tail_xy_np: Optional[np.ndarray] = None
                    if b_min_np >= 4:
                        want_tail_np = bool(return_tail and wv_tail_gain > 0.0 and bx == by and b_min_np >= 8)
                        d_xy_full_nn_np = d_xy_np.min(axis=1) if want_tail_np else None
                        xy_sub_np = d_xy_np[:b_min_np, :b_min_np] if bx == by else d_xy_np[:b_min_np, :b_min_np].copy()
                        yy_sub_np = d_yy_np[:b_min_np, :b_min_np] if bx == by else d_yy_np[:b_min_np, :b_min_np].copy()
                        np.fill_diagonal(xy_sub_np, np.inf)
                        np.fill_diagonal(yy_sub_np, np.inf)
                        xy_row_nn_np = xy_sub_np.min(axis=1)
                        xy_col_nn_np = xy_sub_np.min(axis=0)
                        yy_loo_nn_np = yy_sub_np.min(axis=1)
                        xy_row_s_np = np.sort(xy_row_nn_np)
                        xy_col_s_np = np.sort(xy_col_nn_np)
                        yy_loo_s_np = np.sort(yy_loo_nn_np)
                        if b_min_np == by:
                            yy_loo_full_np = yy_loo_s_np
                        if want_tail_np and d_xy_full_nn_np is not None:
                            tail_xy_np = np.sort(d_xy_full_nn_np)

                        ell_ref_f = (
                            max(ell_np_val / scale_np, 1e-8)
                            if ell_np_val is not None
                            else max(_q_np(yy_loo_s_np, 0.25), 1e-8)
                        )
                        psi_base_f = min(0.40, max(0.15, 0.15 + 5.5 * (ell_ref_f / denom_ed_f)))
                        r_mu_base_f = (psi_base_f * psi_base_f) * r_mu_sq_raw_f
                        if cvx_mu_gain != 0.40 and by >= 4:
                            if b_min_np == by:
                                nn_y_mean_f = float(yy_loo_nn_np.mean())
                            else:
                                d_yy_full_np = d_yy_np.copy()
                                np.fill_diagonal(d_yy_full_np, np.inf)
                                nn_y_full_np = d_yy_full_np.min(axis=1)
                                nn_y_mean_f = float(nn_y_full_np.mean())
                                if return_tail and wv_tail_gain > 0.0:
                                    yy_loo_full_np = np.sort(nn_y_full_np)
                            if nn_y_mean_f > 1e-8:
                                y_mid_np = np.float32(0.5) * (yu_np + np.roll(yu_np, 1, axis=0))
                                ym_sq_np = np.sum(y_mid_np * y_mid_np, axis=1)
                                d_my_np = np.sqrt(
                                    np.maximum(
                                        np.float32(0.0),
                                        ym_sq_np[:, None] + y_sq_np[None, :] - np.float32(2.0) * (y_mid_np @ yu_np.T),
                                    )
                                )
                                idx_np = np.arange(by)
                                d_my_np[idx_np, idx_np] = np.inf
                                d_my_np[idx_np, (idx_np + 1) % by] = np.inf
                                rho_cvx_f = float(d_my_np.min(axis=1).mean()) / max(nn_y_mean_f, 1e-8)
                                u_cvx_f = min(1.0, max(0.0, (1.15 - rho_cvx_f) / 0.20))
                                w_cvx_f = u_cvx_f * u_cvx_f * (3.0 - 2.0 * u_cvx_f)
                                psi_hi_f = 0.40 + w_cvx_f * (float(cvx_mu_gain) - 0.40)
                                psi_cvx_f = min(max(0.15 + 5.5 * (ell_ref_f / denom_ed_f), 0.15), psi_hi_f)
                                r_mu_cvx_f = (psi_cvx_f * psi_cvx_f) * r_mu_sq_raw_f
                                r_mu_sq_f = (
                                    max(r_mu_base_f, min(r_mu_cvx_f, 0.045))
                                    if r_mu_sq_raw_f >= 0.0
                                    else r_mu_cvx_f
                                )
                            else:
                                r_mu_sq_f = r_mu_base_f
                        else:
                            r_mu_sq_f = r_mu_base_f
                        prec_q75_f = _q_np(xy_row_s_np, 0.75) - _q_np(yy_loo_s_np, 0.75)
                        r_q90_f = 10.2 * prec_q75_f / denom_ed_f
                        cov90_f = _q_np(xy_col_s_np, 0.90) - _q_np(yy_loo_s_np, 0.90)
                        r_hmax_f = cov90_f / denom_ed_f
                    else:
                        r_mu_sq_f = 0.16 * r_mu_sq_raw_f
                        r_q90_f = r_ed_f
                        r_hmax_f = r_ed_f

                    if return_tail:
                        if wv_tail_gain > 0.0 and bx >= 8 and by >= 8:
                            if yy_loo_full_np is None:
                                d_yy_tail_np = d_yy_np.copy()
                                np.fill_diagonal(d_yy_tail_np, np.inf)
                                yy_loo_full_np = np.sort(d_yy_tail_np.min(axis=1))
                            xy_q96_f = (
                                _q_np(tail_xy_np, 0.96)
                                if tail_xy_np is not None
                                else _q_np(np.sort(d_xy_np.min(axis=1)), 0.96)
                            )
                            prec_tail_f = xy_q96_f - _q_np(yy_loo_full_np, 0.96)
                            r_tail_f = float(wv_tail_gain) * prec_tail_f / max(d_yy_f, 1e-6)
                        else:
                            r_tail_f = 0.0
                        return r_ed_f, r_mu_sq_f, r_spread_f, r_q90_f, r_hmax_f, r_tail_f
                    return r_ed_f, r_mu_sq_f, r_spread_f, r_q90_f, r_hmax_f

        scale = torch.maximum(xf.abs().amax(), yf.abs().amax()).clamp_min(1.0)
        xu = xf / scale
        yu = yf / scale
        inv_scale = 1.0 / scale
        if (
            bx == by
            and _precomputed_d_xy is not None
            and _precomputed_d_xx is not None
            and _precomputed_d_yy is not None
            and int(_precomputed_d_xy.shape[0]) == bx
            and int(_precomputed_d_xy.shape[1]) == by
            and int(_precomputed_d_xx.shape[0]) == bx
            and int(_precomputed_d_yy.shape[0]) == by
        ):
            # P3G-4: Single stacked [3, B, B] scale + sum across precomputed (d_xy, d_xx, d_yy)!
            d3 = torch.stack(
                (
                    _precomputed_d_xy.detach() if _precomputed_d_xy.dtype == torch.float32 else _precomputed_d_xy.detach().float(),
                    _precomputed_d_xx.detach() if _precomputed_d_xx.dtype == torch.float32 else _precomputed_d_xx.detach().float(),
                    _precomputed_d_yy.detach() if _precomputed_d_yy.dtype == torch.float32 else _precomputed_d_yy.detach().float(),
                ),
                dim=0,
            ) * inv_scale
            d3[1].fill_diagonal_(0.0)
            sums3 = d3.sum(dim=(1, 2))
            d_xy = sums3[0] / float(max(1, bx * by))
            d_xx = sums3[1] / float(max(1, bx * (bx - 1)))
            d_yy = sums3[2] / float(max(1, by * (by - 1)))
            d_xy_mat = d3[0]
            d_yy_mat = d3[2]
        else:
            if _precomputed_d_xy is not None and int(_precomputed_d_xy.shape[0]) == bx and int(_precomputed_d_xy.shape[1]) == by:
                d_xy_mat = _precomputed_d_xy.detach().float() * inv_scale
            else:
                d_xy_mat = torch.cdist(xu, yu, p=2)
            if _precomputed_d_xx is not None and int(_precomputed_d_xx.shape[0]) == bx:
                d_xx_mat = _precomputed_d_xx.detach().float() * inv_scale
                d_xx_mat.fill_diagonal_(0.0)
            else:
                d_xx_mat = torch.cdist(xu, xu, p=2)
            if _precomputed_d_yy is not None and int(_precomputed_d_yy.shape[0]) == by:
                d_yy_mat = _precomputed_d_yy.detach().float() * inv_scale
            else:
                d_yy_mat = torch.cdist(yu, yu, p=2)
            d_xy = d_xy_mat.mean()
            d_xx = d_xx_mat.sum() / max(1, bx * (bx - 1))
            d_yy = d_yy_mat.sum() / max(1, by * (by - 1))
        denom_ed = (0.5 * (d_xy + 0.5 * (d_xx + d_yy))).clamp_min(1e-8)
        r_ed_t = (2.0 * d_xy - d_xx - d_yy) / denom_ed

        if bx == by and bx > 1:
            xyu = torch.stack((xu, yu), dim=0)
            mu2 = xyu.mean(dim=1)
            mu_diff_sq = (mu2[0] - mu2[1]).square().sum()
            var2 = xyu.var(dim=1, unbiased=True).sum(dim=1)
            r_mu_sq_raw = (mu_diff_sq - (var2[0] + var2[1]) / float(bx)) / denom_ed.square()
        else:
            mu_diff_sq = (xu.mean(dim=0) - yu.mean(dim=0)).square().sum()
            var_x = xu.var(dim=0, unbiased=True).sum() if bx > 1 else mu_diff_sq.new_zeros(())
            var_y = yu.var(dim=0, unbiased=True).sum() if by > 1 else mu_diff_sq.new_zeros(())
            r_mu_sq_raw = (mu_diff_sq - var_x / max(1, bx) - var_y / max(1, by)) / denom_ed.square()
        r_spread_t = (d_xx - d_yy) / denom_ed

        b_min = min(bx, by)
        yy_loo_full_s: Optional[torch.Tensor] = None
        if b_min >= 4:
            want_tail_in_sort = bool(return_tail and wv_tail_gain > 0.0 and bx == by and b_min >= 8)
            d_xy_full_nn: Optional[torch.Tensor] = d_xy_mat.amin(dim=1) if want_tail_in_sort else None
            if bx == by:
                # P3G-4: d_xy_mat and d_yy_mat are fresh tensors here -> mask diagonals in-place (0 [B, B] clones!).
                d_xy_mat.fill_diagonal_(float("inf"))
                d_yy_mat.fill_diagonal_(float("inf"))
                xy_sub = d_xy_mat
                yy_sub = d_yy_mat
            else:
                xy_sub = d_xy_mat[:b_min, :b_min].clone()
                yy_sub = d_yy_mat[:b_min, :b_min].clone()
                xy_sub.fill_diagonal_(float("inf"))
                yy_sub.fill_diagonal_(float("inf"))
            xy_row_nn = xy_sub.amin(dim=1)
            xy_col_nn = xy_sub.amin(dim=0)
            yy_loo_nn = yy_sub.amin(dim=1)
            # P3G-4: Single batched [3 or 4, b_min] sort across (xy_row_nn, xy_col_nn, yy_loo_nn[, d_xy_full_nn])!
            if want_tail_in_sort and d_xy_full_nn is not None:
                nn_s = torch.stack((xy_row_nn, xy_col_nn, yy_loo_nn, d_xy_full_nn), dim=0).sort(dim=1).values
                tail_xy_s: Optional[torch.Tensor] = nn_s[3]
            else:
                nn_s = torch.stack((xy_row_nn, xy_col_nn, yy_loo_nn), dim=0).sort(dim=1).values
                tail_xy_s = None
            yy_loo_s = nn_s[2]
            if b_min == by:
                yy_loo_full_s = yy_loo_s

            ell_ref = (
                (ell.detach().float() / scale).clamp_min(1e-8)
                if ell is not None
                else _quantile_1d_sorted(yy_loo_s, 0.25).clamp_min(1e-8)
            )
            psi_base = (0.15 + 5.5 * (ell_ref / denom_ed)).clamp(0.15, 0.40)
            r_mu_base = psi_base.square() * r_mu_sq_raw
            if cvx_mu_gain != 0.40 and by >= 4:
                if b_min == by:
                    nn_y_mean = yy_loo_nn.mean()
                else:
                    d_yy_full = d_yy_mat.clone()
                    d_yy_full.fill_diagonal_(float("inf"))
                    nn_y_full = d_yy_full.amin(dim=1)
                    nn_y_mean = nn_y_full.mean()
                    if return_tail and wv_tail_gain > 0.0:
                        yy_loo_full_s = nn_y_full.reshape(-1).sort().values
                has_nn = nn_y_mean > 1e-8
                y_mid = 0.5 * (yu + yu.roll(1, dims=0))
                d_my = torch.cdist(y_mid, yu, p=2)
                idx = torch.arange(by, device=yu.device)
                d_my[idx, idx] = float("inf")
                d_my[idx, (idx + 1) % by] = float("inf")
                rho_cvx = d_my.amin(dim=1).mean() / nn_y_mean.clamp_min(1e-8)
                u_cvx = ((1.15 - rho_cvx) / 0.20).clamp(0.0, 1.0)
                w_cvx = u_cvx * u_cvx * (3.0 - 2.0 * u_cvx)
                psi_hi = 0.40 + w_cvx * (float(cvx_mu_gain) - 0.40)
                psi_cvx = torch.minimum(torch.maximum(0.15 + 5.5 * (ell_ref / denom_ed), psi_base.new_full((), 0.15)), psi_hi)
                r_mu_cvx = psi_cvx.square() * r_mu_sq_raw
                r_mu_cand = torch.where(
                    r_mu_sq_raw >= 0.0,
                    torch.maximum(r_mu_base, r_mu_cvx.clamp_max(0.045)),
                    r_mu_cvx,
                )
                r_mu_sq_t = torch.where(has_nn, r_mu_cand, r_mu_base)
            else:
                r_mu_sq_t = r_mu_base

            # P3G-4: Vectorized linear quantile interp across rows of nn_s (eliminates 4..6 _quantile_1d_sorted calls!).
            n_m1 = float(b_min - 1)
            p75 = 0.75 * n_m1
            lo75 = int(math.floor(p75))
            hi75 = min(b_min - 1, lo75 + 1)
            w75 = p75 - lo75
            q75_v = nn_s[:, lo75] if lo75 == hi75 else (nn_s[:, lo75] + w75 * (nn_s[:, hi75] - nn_s[:, lo75]))
            p90 = 0.90 * n_m1
            lo90 = int(math.floor(p90))
            hi90 = min(b_min - 1, lo90 + 1)
            w90 = p90 - lo90
            q90_v = nn_s[:, lo90] if lo90 == hi90 else (nn_s[:, lo90] + w90 * (nn_s[:, hi90] - nn_s[:, lo90]))
            prec_q75 = q75_v[0] - q75_v[2]
            r_q90_t = 10.2 * prec_q75 / denom_ed
            cov90 = q90_v[1] - q90_v[2]
            r_hmax_t = cov90 / denom_ed
        else:
            nn_s = None
            tail_xy_s = None
            r_mu_sq_t = 0.16 * r_mu_sq_raw
            r_q90_t = r_ed_t
            r_hmax_t = r_ed_t

        if return_tail:
            if wv_tail_gain > 0.0 and bx >= 8 and by >= 8:
                if tail_xy_s is not None and nn_s is not None and b_min == by:
                    p96 = 0.96 * float(b_min - 1)
                    lo96 = int(math.floor(p96))
                    hi96 = min(b_min - 1, lo96 + 1)
                    w96 = p96 - lo96
                    q96_v = nn_s[:, lo96] if lo96 == hi96 else (nn_s[:, lo96] + w96 * (nn_s[:, hi96] - nn_s[:, lo96]))
                    prec_tail = q96_v[3] - q96_v[2]
                else:
                    if yy_loo_full_s is None:
                        d_yy_tail = d_yy_mat.clone()
                        d_yy_tail.fill_diagonal_(float("inf"))
                        yy_loo_full_s = d_yy_tail.amin(dim=1).reshape(-1).sort().values
                    xy_q96 = (
                        _quantile_1d_sorted(tail_xy_s, 0.96)
                        if tail_xy_s is not None
                        else _quantile_1d_fast(d_xy_mat.amin(dim=1), 0.96)
                    )
                    prec_tail = xy_q96 - _quantile_1d_sorted(yy_loo_full_s, 0.96)
                r_tail_t = float(wv_tail_gain) * prec_tail / d_yy.clamp_min(1e-6)
                vals = torch.stack((r_ed_t, r_mu_sq_t, r_spread_t, r_q90_t, r_hmax_t, r_tail_t)).tolist()
                return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4]), float(vals[5])
            vals = torch.stack((r_ed_t, r_mu_sq_t, r_spread_t, r_q90_t, r_hmax_t)).tolist()
            return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4]), 0.0

        vals = torch.stack((r_ed_t, r_mu_sq_t, r_spread_t, r_q90_t, r_hmax_t)).tolist()
        return float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]), float(vals[4])

    def forward(
        self,
        x_fake: torch.Tensor,
        y_real: torch.Tensor,
        d_fake: torch.Tensor,
        d_real: torch.Tensor,
        feat_fake: Optional[torch.Tensor] = None,
        feat_real: Optional[torch.Tensor] = None,
        *,
        record: Any = None,
        symmetric: bool = False,
        allow_ell_update: bool = True,
        cond_fake: Optional[torch.Tensor] = None,
        cond_real: Optional[torch.Tensor] = None,
        return_metrics: bool = True,
        _precomputed_y_gates: Optional[Tuple[float, float, Optional[float]]] = None,
        _macro_xy_cache: Optional[Dict[str, torch.Tensor]] = None,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        discrete_step = bool(self._discrete_prior_step)
        simplicial_step = bool(self._simplicial_active_step)
        self._discrete_prior_step = False
        self._simplicial_active_step = False

        if self.weight == 0.0:
            zero = torch.zeros((), device=x_fake.device, dtype=x_fake.dtype)
            if not return_metrics:
                return zero, {}
            ell_cur = (
                float(record.t1c_ell_ema)
                if record is not None and hasattr(record, "t1c_ell_initialized")
                else float(self.ell_ema.item())
            )
            return zero, {"t1c_active_rate": 0.0, "t1c_ell": ell_cur}

        b_f = x_fake.shape[0]
        b_r = y_real.shape[0]
        is_dn_spatial = (
            not symmetric
            and x_fake.ndim >= 4
            and (int(x_fake.shape[-2]) > 8 or int(x_fake.shape[-1]) > 8)
        )
        full_df: Optional[torch.Tensor] = None
        full_dr: Optional[torch.Tensor] = None
        idx_f_sub: Optional[torch.Tensor] = None
        if is_dn_spatial and (b_f > 64 or b_r > 64):
            full_df, full_dr = d_fake, d_real
            phi_s = float(getattr(record, "t1c_chord_phase", 0.0)) if record is not None else 0.0
            if b_f > 64:
                idx_f_sub = ((torch.arange(64, device=x_fake.device) * b_f) // 64 + int(phi_s * b_f)) % b_f
                x_fake = x_fake[idx_f_sub]
                d_fake = d_fake[idx_f_sub]
                if feat_fake is not None:
                    feat_fake = feat_fake[idx_f_sub]
                if cond_fake is not None:
                    cond_fake = cond_fake[idx_f_sub]
                b_f = 64
            if b_r > 64:
                idx_r_sub = ((torch.arange(64, device=y_real.device) * b_r) // 64 + int(phi_s * b_r)) % b_r
                y_real = y_real[idx_r_sub]
                d_real = d_real[idx_r_sub]
                if feat_real is not None:
                    feat_real = feat_real[idx_r_sub]
                if cond_real is not None:
                    cond_real = cond_real[idx_r_sub]
                b_r = 64
        grad_enabled = torch.is_grad_enabled()
        in_probe = bool(getattr(record, "_in_protected_probe", False)) if record is not None else False
        can_mutate = bool(allow_ell_update and grad_enabled and not in_probe)

        if (not symmetric) and allow_ell_update and cond_fake is not None and cond_real is not None:
            q_cls = same_class_ell_quantile(
                y_real,
                cond_real,
                self.nn_quantile,
                akt_horizon=self.akt_horizon,
                akt_mode=self.akt_mode,
                max_spatial=self.max_spatial,
            )
            if q_cls is not None:
                ell_cur_f32, init_cur = self._get_ell_tensor(y_real.device, record)
                new_ell_f32 = q_cls if not init_cur else ((1.0 - self.beta_ell) * ell_cur_f32 + self.beta_ell * q_cls)
                self._set_ell_tensor(new_ell_f32, record)
                ell = new_ell_f32.clamp_min(1e-6).to(dtype=y_real.dtype)
            else:
                ell = self._update_ell(
                    y_real,
                    record=record,
                    allow_update=allow_ell_update,
                    _precomputed_d_yy=(_precomputed_d_yy if not is_dn_spatial else None),
                )
        else:
            ell = self._update_ell(
                y_real,
                record=record,
                allow_update=allow_ell_update,
                _precomputed_d_yy=(_precomputed_d_yy if not is_dn_spatial else None),
            )

        y_target = y_real if symmetric else y_real.detach()
        x_proj = project_transport_features(x_fake, max_spatial=self.max_spatial)
        y_proj = project_transport_features(y_target, max_spatial=self.max_spatial)
        same_proj_chart = (not is_dn_spatial) and (
            y_real.ndim < 4 or (int(y_real.shape[-2]) <= self.max_spatial and int(y_real.shape[-1]) <= self.max_spatial)
        )
        cached_g_conn: Optional[float] = None
        cached_g_macro: Optional[float] = None
        cached_g_atom: Optional[float] = None
        if _precomputed_y_gates is not None and same_proj_chart and (not symmetric):
            cached_g_conn, cached_g_macro, cached_g_atom = _precomputed_y_gates

        defer_thermal = False
        if (
            simplicial_step
            and self.simplex_macro_settle
            and allow_ell_update
            and cond_fake is None
            and cond_real is None
            and b_r >= 4
        ):
            if cached_g_macro is not None:
                g_macro_fwd = cached_g_macro
            else:
                g_c_tmp, g_macro_fwd, _, _, g_a_tmp = self._compute_manifold_gates_eff(
                    y_proj.detach(), record=record, return_atom=True, _y_cache_key=(None if is_dn_spatial else y_real)
                )
                if same_proj_chart:
                    cached_g_conn, cached_g_macro, cached_g_atom = g_c_tmp, g_macro_fwd, g_a_tmp
            if g_macro_fwd > 1e-4:
                defer_thermal = True

        if feat_fake is not None and feat_real is not None:
            f_real = feat_real if symmetric else feat_real.detach()
            x_aug = torch.cat([x_proj, feat_fake.reshape(b_f, -1) * ell], dim=-1)
            y_aug = torch.cat([y_proj, f_real.reshape(b_r, -1) * ell], dim=-1)
        else:
            x_aug = x_proj
            y_aug = y_proj

        uncond_pair = (not symmetric) and (cond_fake is None) and (cond_real is None)

        # 1. Persistent Multi-Batch Chart Update & Deconflicted Laguerre Routing
        absent_shield: Optional[torch.Tensor] = None
        chart_route_weight: Optional[torch.Tensor] = None
        chart_targets: Optional[torch.Tensor] = None
        chart_halos: Optional[torch.Tensor] = None
        w_valley_chart = 0.0
        atomic_active_fwd = False
        r_atomic_fwd = 0.0

        g_conn_fwd = 0.0
        g_atom_fwd = 0.0
        if self.chart_weight > 0.0 and uncond_pair and b_f >= 4 and b_r >= 4:
            # Compute spatial area ratio between transport coordinates and raw chart features.
            if y_real.ndim >= 4 and (y_real.shape[-2] > self.max_spatial or y_real.shape[-1] > self.max_spatial):
                h_c = min(self.max_spatial, int(y_real.shape[-2]))
                w_c = min(self.max_spatial, int(y_real.shape[-1]))
                area_ratio = math.sqrt(float(y_real.shape[-2] * y_real.shape[-1]) / float(max(1, h_c * w_c)))
            else:
                area_ratio = 1.0
            ell_chart = ell.detach().float() / area_ratio

            rec_csum = getattr(record, "chart_sum", None) if record is not None else None
            rec_ccnt = getattr(record, "chart_count", None) if record is not None else None
            rec_csq = getattr(record, "chart_sq_dev", None) if record is not None else None
            rec_cfm = getattr(record, "chart_fake_mass", None) if record is not None else None
            rec_phase = float(getattr(record, "revival_phase", 0.0)) if record is not None else 0.0
            rec_revs = int(getattr(record, "revivals", 0)) if record is not None else 0

            g_atom_fwd = 0.0
            if self.self_coupling in ("feydy_atomic", "feydy_atomic_v15", "feydy_atomic_v21", "feydy_atomic_v22"):
                if cached_g_atom is not None:
                    g_atom_fwd = float(cached_g_atom)
                else:
                    y_cf_pre = project_chart_features(y_real.detach(), max_spatial=self.max_spatial)
                    g_atom_fwd = self._cached_discrete_atomic_gate(
                        y_cf_pre, record=record, _y_cache_key=(y_real if same_proj_chart else None)
                    )
                    cached_g_atom = g_atom_fwd

            d_scale_packed: List[float] = []
            if can_mutate or rec_csum is None or rec_ccnt is None or rec_csq is None or rec_cfm is None:
                (
                    charts_c,
                    w_real_c,
                    radii_c,
                    batch_real_cnt,
                    next_sum,
                    next_cnt,
                    next_sq,
                    cur_fm,
                    next_phase,
                    next_revs,
                ) = update_streaming_charts(
                    y_real,
                    rec_csum,
                    rec_ccnt,
                    rec_csq,
                    rec_cfm,
                    rec_phase,
                    rec_revs,
                    max_charts=self.chart_capacity,
                    max_spatial=self.max_spatial,
                    allow_dead_revival=(g_atom_fwd <= 0.5),
                    _out_d_scale=(d_scale_packed if can_mutate else None),
                )
            else:
                y_cf_tmp = project_chart_features(y_real.detach(), max_spatial=self.max_spatial)
                charts_c = rec_csum.to(device=y_real.device, dtype=torch.float32) / rec_ccnt.to(
                    device=y_real.device, dtype=torch.float32
                ).clamp_min(1e-8).unsqueeze(1)
                w_real_c = rec_ccnt.to(device=y_real.device, dtype=torch.float32)
                w_real_c = w_real_c / w_real_c.sum().clamp_min(1e-8)
                radii_c = (
                    rec_csq.to(device=y_real.device, dtype=torch.float32)
                    / rec_ccnt.to(device=y_real.device, dtype=torch.float32).clamp_min(1e-8)
                ).clamp_min(1e-12).sqrt()
                sc_tmp = torch.maximum(y_cf_tmp.abs().amax(), charts_c.abs().amax()).clamp_min(1.0)
                asg_tmp = torch.cdist(y_cf_tmp / sc_tmp, charts_c / sc_tmp, p=2.0).argmin(dim=1)
                batch_real_cnt = _one_hot_f32(asg_tmp, int(charts_c.shape[0])).sum(dim=0)
                next_sum, next_cnt, next_sq = rec_csum, rec_ccnt, rec_csq
                cur_fm = rec_cfm.to(device=y_real.device, dtype=torch.float32)
                next_phase, next_revs = rec_phase, rec_revs

            y_cf_det = project_chart_features(y_real.detach(), max_spatial=self.max_spatial)
            x_cf_det = project_chart_features(x_fake.detach(), max_spatial=self.max_spatial)
            if cached_g_conn is not None:
                g_conn_fwd = float(cached_g_conn)
            else:
                g_conn_fwd, _, _, _ = self._compute_manifold_gates_eff(
                    y_cf_det,
                    record=record,
                    g_atom_precomputed=cached_g_atom,
                    _y_cache_key=(y_real if same_proj_chart else None),
                )
            w_valley_raw = compute_chart_valley_gate(y_cf_det, charts_c, ell_chart, self.rho)
            # Connected curved manifolds (e.g. circular arcs / saddle sheets) have g_conn -> 1
            # even when Euclidean chords cut across ambient space; gate strictly by (1 - g_conn).
            w_valley_chart = float(w_valley_raw * (1.0 - g_conn_fwd))
            if g_atom_fwd > 0.5:
                w_valley_chart = max(w_valley_chart, float(g_atom_fwd))
            if can_mutate and record is not None:
                record._t1c_disc_gate = float(w_valley_chart) if charts_c.shape[0] >= 3 else 0.0
            s_th_cur = float(getattr(record, "_thermal_scale", 1.0)) if record is not None else 1.0

            prior_table_act = getattr(record, "_active_prior_table", None) if record is not None else None
            batch_rows_act = getattr(record, "_active_batch_rows", None) if record is not None else None
            if (
                idx_f_sub is not None
                and batch_rows_act is not None
                and isinstance(batch_rows_act, torch.Tensor)
                and batch_rows_act.ndim == 1
                and full_df is not None
                and int(batch_rows_act.shape[0]) == int(full_df.shape[0])
            ):
                batch_rows_act = batch_rows_act[idx_f_sub.to(batch_rows_act.device)]
            use_atomic_ledger = (
                self.self_coupling in ("feydy_atomic", "feydy_atomic_v15", "feydy_atomic_v21", "feydy_atomic_v22")
                and g_atom_fwd > 0.5
                and charts_c.shape[0] >= 3
                and prior_table_act is not None
                and batch_rows_act is not None
                and isinstance(prior_table_act, torch.Tensor)
                and isinstance(batch_rows_act, torch.Tensor)
                and prior_table_act.ndim == 2
                and batch_rows_act.ndim == 1
                and int(batch_rows_act.shape[0]) == b_f
            )
            if use_atomic_ledger:
                assert prior_table_act is not None and batch_rows_act is not None and record is not None
                (
                    atomic_tgt_idx,
                    _nn_cc_a,
                    next_rc,
                    next_rd,
                    next_rt,
                    r_atomic_fwd,
                ) = update_atomic_ledger(
                    x_cf_det,
                    batch_rows_act,
                    int(prior_table_act.shape[0]),
                    charts_c,
                    w_real_c,
                    getattr(record, "atomic_row_chart", None),
                    getattr(record, "atomic_row_dist", None),
                    getattr(record, "atomic_row_target", None),
                    allow_update=can_mutate,
                )
                if can_mutate and hasattr(record, "update_atomic_ledger_state"):
                    record.update_atomic_ledger_state(next_rc, next_rd, next_rt)
                chart_targets = charts_c[atomic_tgt_idx]
                chart_halos = torch.zeros(b_f, device=x_cf_det.device, dtype=torch.float32)
                chart_route_weight = torch.full(
                    (b_f,), float(g_atom_fwd), device=x_cf_det.device, dtype=torch.float32
                )
                absent_shield = (
                    (batch_real_cnt <= 0.0).to(dtype=torch.float32)[atomic_tgt_idx] * float(g_atom_fwd)
                )
                k_a = int(charts_c.shape[0])
                batch_fk_a = _one_hot_f32(atomic_tgt_idx, k_a).sum(dim=0) / float(
                    max(1, b_f)
                )
                next_fm = (0.90 * cur_fm.float() + 0.10 * batch_fk_a) if can_mutate else cur_fm.float()
                atomic_active_fwd = True
            else:
                (
                    chart_targets,
                    chart_halos,
                    chart_route_weight,
                    absent_shield,
                    next_fm,
                ) = deconflicted_chart_routing(
                    x_cf_det,
                    charts_c,
                    w_real_c,
                    radii_c,
                    batch_real_cnt,
                    cur_fm,
                    ell_chart,
                    w_valley=w_valley_chart,
                    halo_mult=self.halo_mult,
                    s_thermal=s_th_cur,
                    allow_update=can_mutate,
                )
            if can_mutate and record is not None and hasattr(record, "update_charts"):
                d_scale = (
                    d_scale_packed[0]
                    if d_scale_packed
                    else float(y_cf_det.abs().amax().clamp_min(1e-6).item())
                )
                record.update_charts(
                    next_sum, next_cnt, next_sq, next_fm, next_phase, next_revs, d_scale
                )

        # 2. Position-Symmetric Conformal Multi-Scale Horizon & Scale-Invariant Support Completion
        ell_xy = ell
        ell_xx = ell
        ell_y_loc = ell
        g_width_active = False
        g_het = 0.0
        nn1_y_sup: Optional[torch.Tensor] = None
        s_near_sup: Optional[torch.Tensor] = None
        d_yy_cached: Optional[torch.Tensor] = (
            _precomputed_d_yy.detach().float()
            if (
                _precomputed_d_yy is not None
                and same_proj_chart
                and (not symmetric)
                and feat_fake is None
                and feat_real is None
                and int(_precomputed_d_yy.shape[0]) == b_r
            )
            else None
        )

        if self.multiscale_horizon and (cond_fake is None) and (cond_real is None) and b_f >= 12 and b_r >= 12:
            ell_x_ms, ell_y_ms, d_yy_cached, g_width_active = self._conformal_local_horizons(
                x_aug,
                y_aug,
                ell,
                return_active=True,
                _precomputed_d_yy=(d_yy_cached if (feat_fake is None and feat_real is None) else None),
            )
            if g_width_active:
                ell_xy = torch.sqrt(ell_x_ms.unsqueeze(1) * ell_y_ms.unsqueeze(0)).to(ell.dtype)
                ell_xx = torch.sqrt(ell_x_ms.unsqueeze(1) * ell_x_ms.unsqueeze(0)).to(ell.dtype)
                ell_y_loc = ell_y_ms.to(ell.dtype)

        use_support = self.support_completion and uncond_pair and b_f >= 8 and b_r >= 8
        wv_sup_cached: Optional[float] = None
        if use_support:
            with torch.no_grad():
                yf_sup = y_proj.detach().float()
                xf_sup = x_proj.detach().float()
                if d_yy_cached is not None:
                    d_yy_sup = d_yy_cached.clone()
                else:
                    sc_sup = yf_sup.abs().amax().clamp_min(1.0)
                    d_yy_sup = torch.cdist(yf_sup / sc_sup, yf_sup / sc_sup, p=2.0) * sc_sup
                    d_yy_cached = d_yy_sup.clone()
                d_yy_sup.fill_diagonal_(0.0)
                ell_f_base = ell.detach().float().clamp_min(1e-6)
                wv_pt_t = self._compute_valley_gate(
                    yf_sup, ell, self.rho, _precomputed_d_yy=d_yy_cached, return_tensor=True
                )
                pos_vals = d_yy_sup[d_yy_sup > 0.0]
                med_d = (
                    _quantile_1d_fast(pos_vals, 0.25).clamp_min(1e-5)
                    if pos_vals.numel() > 0
                    else ell_f_base
                )
                if g_width_active and ell_y_loc.ndim == 1:
                    bw_kde = (1.15 * med_d * (ell_y_loc.detach().float() / ell_f_base)).clamp_min(1e-5)
                    denom_kde = (2.0 * bw_kde.unsqueeze(1).square()).clamp_min(1e-10)
                else:
                    denom_kde = (2.0 * (1.15 * med_d).square()).clamp_min(1e-10)
                rho_kde = torch.exp(-d_yy_sup.square() / denom_kde).sum(dim=1)
                rho_kde_s = rho_kde.reshape(-1).sort().values
                eta_kde_t = _quantile_1d_sorted(rho_kde_s, 0.85) / _quantile_1d_sorted(rho_kde_s, 0.03).clamp_min(1.0)
                # P3F-3: Pack wv_pt_t and eta_kde_t into 1 CUDA sync (-1 sync/step, bit-exact)!
                wv_pt_raw, eta_kde = torch.stack((wv_pt_t, eta_kde_t)).tolist()
                wv_pt = float(wv_pt_raw) * (1.0 - g_conn_fwd)
                wv_sup = max(w_valley_chart, wv_pt)
                wv_sup_cached = wv_sup
                eta_kde = float(eta_kde)
                eta_cap = min(20.0, max(0.0, wv_sup * eta_kde))
                if record is not None and hasattr(record, "t1c_het_initialized"):
                    if can_mutate:
                        if not record.t1c_het_initialized:
                            record.t1c_het_ema = min(eta_cap, 3.0)
                            record.t1c_het_initialized = True
                        else:
                            record.t1c_het_ema = 0.92 * float(record.t1c_het_ema) + 0.08 * eta_cap
                    het_val = float(record.t1c_het_ema) if record.t1c_het_initialized else min(eta_cap, 3.0)
                else:
                    het_val = eta_cap
                u_het = min(1.0, max(0.0, (het_val - 3.4) / 1.0))
                g_het = u_het * u_het * (3.0 - 2.0 * u_het)
                if g_het > 1e-4:
                    d_yy_sup.fill_diagonal_(float("inf"))
                    nn1_y_sup = d_yy_sup.amin(dim=1)
                    nn2_y_sup = torch.topk(
                        d_yy_sup, k=min(2, b_r - 1), dim=1, largest=False
                    ).values[:, -1]
                    u_sp = ((nn2_y_sup / ell_f_base - 2.8) / 1.4).clamp(0.0, 1.0)
                    s_sp = float(g_het) * (u_sp * u_sp * (3.0 - 2.0 * u_sp))
                    if bool((s_sp > 1e-4).any()):
                        base_y = ell_y_loc.detach().float() if ell_y_loc.ndim == 1 else ell_f_base.expand(b_r)
                        ell_y_f = torch.maximum(
                            base_y,
                            ell_f_base + s_sp * (0.64 * nn2_y_sup - ell_f_base).clamp(min=0.0, max=3.4 * ell_f_base),
                        )
                        ell_y_loc = ell_y_f.to(ell.dtype)
                        sc_xy_s = torch.maximum(xf_sup.abs().amax(), yf_sup.abs().amax()).clamp_min(1.0)
                        d_xy_sup = torch.cdist(xf_sup / sc_xy_s, yf_sup / sc_xy_s, p=2.0) * sc_xy_s
                        near_d, near_y_idx = d_xy_sup.min(dim=1)
                        near_ell = ell_y_f[near_y_idx]
                        near_s_sp = s_sp[near_y_idx]
                        u_near = ((2.8 * near_ell - near_d) / (1.2 * near_ell)).clamp(0.0, 1.0)
                        s_near = near_s_sp * (u_near * u_near * (3.0 - 2.0 * u_near))
                        s_near_sup = s_near
                        base_x = (
                            ell_x_ms
                            if (self.multiscale_horizon and b_f >= 12 and b_r >= 12)
                            else ell_f_base.expand(b_f)
                        )
                        ell_x_loc = torch.maximum(
                            base_x,
                            ell_f_base + s_near * (near_ell - ell_f_base),
                        ).to(ell.dtype)
                        ell_xy = torch.sqrt(ell_x_loc.unsqueeze(1) * ell_y_loc.unsqueeze(0))
                        ell_xx = torch.sqrt(ell_x_loc.unsqueeze(1) * ell_x_loc.unsqueeze(0))

        use_np_split = bool(b_f <= 256 and b_r <= 256 and x_proj.ndim == 2 and 1 <= int(x_proj.shape[1]) <= 16)
        want_res_dists = bool(
            (not use_np_split)
            and feat_fake is None
            and feat_real is None
            and self.thermal_tau > 0.0
            and record is not None
            and can_mutate
            and (not defer_thermal)
            and cond_fake is None
            and cond_real is None
            and b_r >= 4
            and b_f >= 4
            and hasattr(record, "observe_t1c_thermal")
        )
        want_xy_dist = bool(
            (feat_fake is None and feat_real is None and (not is_dn_spatial) and _macro_xy_cache is not None)
            or want_res_dists
        )
        d_xy_det: Optional[torch.Tensor] = None
        d_xx_det: Optional[torch.Tensor] = None
        if want_xy_dist:
            c_phys_xy, c_hat_xy, d_xy_det = self._born_infeld_pair_fp32(
                x_aug, y_aug, ell_xy, return_dist=True
            )
            if _macro_xy_cache is not None and feat_fake is None and feat_real is None and (not is_dn_spatial):
                _macro_xy_cache["d_xy"] = d_xy_det
                _macro_xy_cache["ell"] = ell
                if ell_xy is ell:
                    _macro_xy_cache["c_hat"] = c_hat_xy
        else:
            c_phys_xy, c_hat_xy = self._born_infeld_pair_fp32(x_aug, y_aug, ell_xy)
        if want_res_dists:
            c_phys_xx, c_hat_xx, d_xx_det = self._born_infeld_pair_fp32(x_aug, x_aug, ell_xx, return_dist=True)
        else:
            c_phys_xx, c_hat_xx = self._born_infeld_pair_fp32(x_aug, x_aug, ell_xx)

        d_fake_tilde, d_real_tilde = self._centered_log_odds(
            d_fake, d_real, ell=ell, detach_real=not symmetric
        )

        mask_xy = self._discrete_pair_mask(cond_fake, cond_real, b_f, b_r)
        mask_xx = self._discrete_pair_mask(cond_fake, cond_fake, b_f, b_f)
        use_hollow = self.self_coupling == "hollow" or (
            x_fake.ndim >= 2
            and not _has_spatial_dims(x_fake)
            and int(x_fake[0].numel()) >= 256
            and g_atom_fwd <= 0.1
        )
        dedup_xx = self.self_coupling == "feydy_unique" or (
            self.self_coupling in ("feydy_discrete", "feydy_atomic", "feydy_atomic_v15", "feydy_atomic_v21", "feydy_atomic_v22") and discrete_step
        )
        eff_mask_xx = mask_xx
        if dedup_xx and b_f > 1:
            diag_f = torch.eye(b_f, dtype=torch.bool, device=x_fake.device)
            unique_xx = (c_hat_xx > 1e-12) | diag_f
            eff_mask_xx = unique_xx if mask_xx is None else (mask_xx & unique_xx)
        zeros_f = d_fake_tilde.new_zeros(b_f)
        if (
            b_f == b_r
            and mask_xy is None
            and eff_mask_xx is None
            and not use_hollow
            and hasattr(self, "_sinkhorn_slack_pair")
        ):
            P_xy, P_xx = self._sinkhorn_slack_pair(
                c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), c_hat_xx
            )
        else:
            # Discrete strata (any dim, continuous prior) dump up to ~98% of P_xx onto the diagonal
            # c_hat_xx[i,i]=0 when hollow=False, so fill_diagonal_(0.0) deletes fake-fake repulsion and
            # causes ~0.49x amplitude collapse on small strata (n_c = 2..20); hollow=True preserves exact
            # P_xx_act.sum == P_xy_act.sum (singleton rows route safely to slack, matching has_peer_f=0 on
            # transport_xy; unconditional and discrete_step paths remain bit-identical to unified_v21).
            use_hollow_xx = bool(use_hollow or (mask_xx is not None and not discrete_step))
            P_xy = self._sinkhorn_slack(
                c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), hollow=False, pair_mask=mask_xy
            )
            P_xx = self._sinkhorn_slack(
                c_hat_xx, zeros_f, zeros_f, hollow=use_hollow_xx, pair_mask=eff_mask_xx
            )

        P_xy_act = P_xy[:b_f, :b_r]
        P_xy_slack = P_xy[:b_f, b_r]
        self.last_p_xy_slack = P_xy_slack.detach()
        P_xx_act = P_xx[:b_f, :b_f].clone()
        P_xx_act.fill_diagonal_(0.0)

        a_f = (float(b_f) * P_xy_act.sum(dim=1)).clamp(0.0, 1.0)
        if s_near_sup is not None:
            a_f = (a_f + 0.50 * s_near_sup.to(a_f.dtype)).clamp(0.0, 1.0)
        P_xx_eff = P_xx_act * torch.sqrt(a_f.unsqueeze(1) * a_f.unsqueeze(0))

        slack_scale = ell.detach() if self.scale_log_odds else 1.0
        if mask_xx is not None and b_f > 0:
            off_xx_peer = mask_xx & (~torch.eye(b_f, dtype=torch.bool, device=mask_xx.device))
            has_peer_f = off_xx_peer.any(dim=1).to(dtype=P_xy_act.dtype)
            transport_xy = ((P_xy_act * has_peer_f.unsqueeze(1)) * c_phys_xy).sum()
        else:
            transport_xy = (P_xy_act * c_phys_xy).sum()
        s_f = (float(b_f) * P_xy_slack).clamp(0.0, 1.0)
        p_slack_eff = (
            P_xy_slack * (1.0 + self.slack_gain * s_f) if self.slack_gain > 0.0 else P_xy_slack
        )
        if absent_shield is not None:
            p_slack_eff = p_slack_eff * (1.0 - absent_shield.to(p_slack_eff.dtype))

        # P3F-5: Fused singular-manifold detection + normal Born-Infeld loss in ONE GPU->CPU transfer (-1 sync, -35 ops).
        singular_manifold = False
        sing_bi_loss: Optional[torch.Tensor] = None
        y_elem_dim = int(y_real[0].numel()) if (y_real.ndim >= 2 and int(y_real.shape[0]) > 0) else 0
        if (
            uncond_pair
            and not is_dn_spatial
            and (not _is_2d_image_spatial(y_real))
            and (3 <= y_elem_dim <= 64)
        ):
            w_norm = _SINGULAR_NORMAL_BI_BASE + _SINGULAR_NORMAL_BI_CONN_GAIN * float(g_conn_fwd)
            xf_sing = x_fake.reshape(b_f, y_elem_dim) if x_fake.ndim > 2 else x_fake
            yr_sing = y_real.reshape(b_r, y_elem_dim) if y_real.ndim > 2 else y_real
            singular_manifold, sing_bi_loss = singular_submanifold_normal_bi_if_singular(
                xf_sing, yr_sing, weight=w_norm, record=record
            )
        if self.relativistic_weight > 0.0:
            active_rel = (
                P_xy_act * F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1))
            ).sum()
            slack_rel = (p_slack_eff * F.softplus(-d_fake_tilde)).sum()
            local_critic_slack = self.relativistic_weight * slack_scale * (active_rel + slack_rel)
        elif self.tau > 0.0:
            active_rel = (
                P_xy_act * (F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1)) - math.log(2.0))
            ).sum()
            if cond_fake is not None:
                slack_term = (p_slack_eff * (self.tau * slack_scale * F.softplus(-d_fake_tilde))).sum()
                local_critic_slack = slack_term + slack_scale * active_rel
            else:
                slack_term = -(p_slack_eff * (0.5 * self.tau * slack_scale * d_fake_tilde)).sum()
                local_critic_slack = slack_term + (0.03 * self.tau * slack_scale) * active_rel
        else:
            local_critic_slack = d_fake_tilde.new_zeros(())
        debias_xx = -0.5 * (P_xx_eff * c_phys_xx).sum()

        coord_total = transport_xy + debias_xx
        if sing_bi_loss is not None:
            coord_total = coord_total + sing_bi_loss

        # Differentiable C^1 halo-screened single-chart Laguerre commitment
        # P3F-3: Host-known routing eligibility avoids a GPU->CPU .any() sync (0 * bi_halo == 0 identically).
        if (
            self.chart_weight > 0.0
            and chart_targets is not None
            and chart_halos is not None
            and chart_route_weight is not None
            and (atomic_active_fwd or (w_valley_chart > 1e-4 and int(charts_c.shape[0]) >= 3))
        ):
            x_cf_live, area_ratio_x = deterministic_spatial_pool2d(x_fake, max_spatial=self.max_spatial)
            work_dt = x_cf_live.dtype
            ell_cf = (ell.detach().to(dtype=work_dt) / area_ratio_x).clamp_min(1e-6)
            diff_cf = x_cf_live - chart_targets.detach().to(dtype=work_dt)
            sc_cf = torch.maximum(diff_cf.detach().abs().amax(), ell_cf).clamp_min(1.0)
            dist_cf = torch.sqrt((diff_cf / sc_cf).square().sum(dim=-1) + 1e-12) * sc_cf
            u_halo = F.relu(dist_cf - chart_halos.detach().to(dtype=work_dt))
            rad_halo = torch.sqrt(ell_cf.square() + u_halo.square())
            bi_halo = (u_halo.square() / (rad_halo + ell_cf).clamp_min(1e-30)) * area_ratio_x
            coord_total = coord_total + self.chart_weight * (
                (chart_route_weight.to(coord_total.dtype) / float(b_f)) * bi_halo.to(coord_total.dtype)
            ).sum()

        if use_support and g_het > 1e-4 and nn1_y_sup is not None:
            with torch.no_grad():
                act_rate_sup = float(P_xy_act.detach().float().sum().item())
                u_bulk = min(1.0, max(0.0, (act_rate_sup - 0.72) / 0.12))
                g_bulk = u_bulk * u_bulk * (3.0 - 2.0 * u_bulk)
                w_orph: Optional[torch.Tensor] = None
                if g_bulk > 1e-4:
                    ell_yy_f = ell_y_loc.detach().float().clamp_min(1e-6)
                    c_hat_yy_nn = (torch.sqrt(ell_yy_f.square() + nn1_y_sup.square()) - ell_yy_f) / ell_yy_f
                    q98_yy = _quantile_1d_fast(c_hat_yy_nn, 0.98)
                    tau_gap = torch.maximum(q98_yy.new_tensor(4.2 * self.rho), 2.10 * q98_yy)
                    c_hat_xy_f = c_hat_xy.detach().float()
                    row_nn = c_hat_xy_f.amin(dim=1)
                    u_row = ((row_nn - tau_gap) / (0.40 * tau_gap)).clamp(0.0, 1.0)
                    c_valley = torch.sigmoid((-d_fake_tilde.detach().float() - 0.35) / 0.20)
                    sf_f = s_f.detach().float()
                    sf_gate = sf_f * sf_f * sf_f * sf_f
                    o_row = (
                        float(g_het * g_bulk)
                        * (u_row * u_row * (3.0 - 2.0 * u_row))
                        * c_valley
                        * sf_gate
                    )
                    if bool((o_row > 1e-4).any()):
                        w_orph = torch.softmax(
                            -(c_hat_xy_f - row_nn.unsqueeze(1)) / 0.25, dim=1
                        ).to(c_phys_xy.dtype)
            if w_orph is not None:
                coord_total = coord_total + 2.2 * (
                    (o_row.to(c_phys_xy.dtype) / float(b_f)).unsqueeze(1) * w_orph * c_phys_xy
                ).sum()

        critic_total = local_critic_slack
        if full_df is not None and full_dr is not None and full_df.shape[0] == full_dr.shape[0]:
            ff_all, rf_all = self._centered_log_odds(full_df, full_dr, ell=ell, detach_real=True)
            rel_scale = (self.relativistic_weight if self.relativistic_weight > 0.0 else 0.03 * self.tau) * slack_scale
            critic_total = critic_total + 0.5 * rel_scale * (F.softplus(rf_all - ff_all).mean() - math.log(2.0))
        if symmetric:
            ell_yy_sym = (
                torch.sqrt(ell_y_loc.unsqueeze(1) * ell_y_loc.unsqueeze(0))
                if ell_y_loc.ndim == 1
                else ell
            )
            c_phys_yy, c_hat_yy = self._born_infeld_pair_fp32(y_aug, y_aug, ell_yy_sym)
            mask_yy = self._discrete_pair_mask(cond_real, cond_real, b_r, b_r)
            eff_mask_yy = mask_yy
            if self.self_coupling == "feydy_unique" and b_r > 1:
                diag_r = torch.eye(b_r, dtype=torch.bool, device=y_target.device)
                unique_yy = (c_hat_yy > 1e-12) | diag_r
                eff_mask_yy = unique_yy if mask_yy is None else (mask_yy & unique_yy)
            zeros_r = d_real_tilde.new_zeros(b_r)
            P_yy = self._sinkhorn_slack(
                c_hat_yy, zeros_r, zeros_r, hollow=use_hollow, pair_mask=eff_mask_yy
            )
            P_yy_act = P_yy[:b_r, :b_r].clone()
            P_yy_act.fill_diagonal_(0.0)
            a_r = (float(b_r) * P_xy_act.sum(dim=0)).clamp(0.0, 1.0)
            P_yy_eff = P_yy_act * torch.sqrt(a_r.unsqueeze(1) * a_r.unsqueeze(0))
            P_xy_col_slack = P_xy[b_f, :b_r]
            s_r = (float(b_r) * P_xy_col_slack).clamp(0.0, 1.0)
            p_col_slack_eff = (
                P_xy_col_slack * (1.0 + self.slack_gain * s_r)
                if self.slack_gain > 0.0
                else P_xy_col_slack
            )
            if self.relativistic_weight > 0.0:
                local_real_slack = self.relativistic_weight * slack_scale * (
                    p_col_slack_eff * F.softplus(d_real_tilde)
                ).sum()
            else:
                local_real_slack = (p_col_slack_eff * (0.5 * self.tau * slack_scale * d_real_tilde)).sum()
            debias_yy = -0.5 * (P_yy_eff * c_phys_yy).sum()
            coord_total = coord_total + debias_yy
            critic_total = critic_total + local_real_slack

        disc_thermal_observed = False
        if (not symmetric) and cond_fake is not None and cond_real is not None:
            disc_e_loss, disc_res = discrete_cond_fiber_energy_loss(
                x_fake, y_real, cond_fake, cond_real, weight=0.45
            )
            coord_total = coord_total + disc_e_loss
            if (
                can_mutate
                and self.thermal_tau > 0.0
                and disc_res is not None
                and record is not None
                and hasattr(record, "observe_t1c_thermal")
            ):
                dim_dc = int(x_fake[0].numel()) if (x_fake.ndim >= 2 and int(x_fake.shape[0]) > 0) else 0
                r_tail_dc = _discrete_cond_margin_tail_guard(record) if dim_dc > 64 else 0.0
                s_obs_c = record.observe_t1c_thermal(
                    disc_res[0],
                    disc_res[1],
                    disc_res[2],
                    disc_res[3],
                    disc_res[4],
                    self.thermal_tau,
                    shock_mu_ratio=self.thermal_shock_mu,
                    r_tail=r_tail_dc,
                )
                _publish_thermal(record, x_fake.device, s_obs_c)
                disc_thermal_observed = True

        total = coord_total + critic_total
        if self.thermal_tau > 0.0 and record is not None:
            is_uncond_thermal = cond_fake is None and cond_real is None
            is_disc_thermal_fallback = (
                (not is_uncond_thermal)
                and (not disc_thermal_observed)
                and cond_fake is not None
                and cond_real is not None
                and cond_fake.shape == cond_real.shape
                and torch.equal(cond_fake, cond_real)
            )
            if (
                can_mutate
                and not defer_thermal
                and (is_uncond_thermal or is_disc_thermal_fallback)
                and b_r >= 4
                and b_f >= 4
                and hasattr(record, "observe_t1c_thermal")
            ):
                wv_tail_gain = 0.0
                if (
                    is_uncond_thermal
                    and not discrete_step
                    and not symmetric
                    and self.tail_spill_gain > 0.0
                    and b_f >= 8
                    and b_r >= 8
                ):
                    wv_tail = (
                        wv_sup_cached
                        if wv_sup_cached is not None
                        else max(
                            w_valley_chart,
                            self._compute_valley_gate(
                                y_proj.detach(), ell, self.rho, _precomputed_d_yy=d_yy_cached
                            )
                            * (1.0 - g_conn_fwd),
                        )
                    )
                    if wv_tail > 0.0:
                        wv_tail_gain = float(wv_tail) * float(self.tail_spill_gain)
                # P3F-3 + P3G-4: Reuse d_yy_cached, d_xy_det, d_xx_det & pack r_tail into single sync!
                r_ed, r_mu_sq, r_spread, r_q90, r_hmax, r_tail = self._split_two_sample_residuals(
                    x_proj,
                    y_proj,
                    ell=ell,
                    cvx_mu_gain=self.cvx_mu_gain,
                    _precomputed_d_yy=d_yy_cached,
                    _precomputed_d_xy=d_xy_det,
                    _precomputed_d_xx=d_xx_det,
                    wv_tail_gain=wv_tail_gain,
                    return_tail=True,
                )
                if atomic_active_fwd:
                    r_tail = max(r_tail, float(r_atomic_fwd))
                if is_disc_thermal_fallback:
                    r_tail = max(r_tail, _discrete_cond_margin_tail_guard(record))
                r_q90_obs = (_SINGULAR_DISC_Q90_SCALE * r_q90) if (singular_manifold and g_conn_fwd <= 0.5) else r_q90
                s_obs = record.observe_t1c_thermal(
                    r_ed,
                    r_mu_sq,
                    r_spread,
                    r_q90_obs,
                    r_hmax,
                    self.thermal_tau,
                    shock_mu_ratio=self.thermal_shock_mu,
                    r_tail=r_tail,
                )
                _publish_thermal(record, x_fake.device, s_obs)
            s_therm = float(getattr(record, "_thermal_scale", 1.0))
            if s_therm < 1.0 and total.requires_grad:
                if getattr(d_fake, "_t1c_thermally_scaled", False):
                    coord_scaled = coord_total * s_therm + coord_total.detach() * (1.0 - s_therm)
                    total = coord_scaled + critic_total
                else:
                    total = total * s_therm + total.detach() * (1.0 - s_therm)

        loss = self.weight * total
        if not return_metrics:
            return loss, {}

        with torch.no_grad():
            m_vals = torch.stack([
                P_xy_act.float().sum(),
                (P_xy_act * (c_hat_xy > self.rho).to(P_xy_act.dtype)).float().sum(),
                ell.float(),
            ]).tolist()
        active_rate = float(m_vals[0])
        return loss, {
            "t1c_active_rate": active_rate,
            "t1c_slack_rate": 1.0 - active_rate,
            "t1c_tunnel_flux": float(m_vals[1]),
            "t1c_ell": float(m_vals[2]),
        }

    def joint_relativistic_loss(
        self,
        x_fake: torch.Tensor,
        y_real: torch.Tensor,
        d_fake: torch.Tensor,
        d_real: torch.Tensor,
        *,
        record: Any = None,
        allow_ell_update: bool = True,
        cond_fake: Optional[torch.Tensor] = None,
        cond_real: Optional[torch.Tensor] = None,
        return_metrics: bool = True,
        _precomputed_y_gates: Optional[Tuple[float, float, Optional[float]]] = None,
        _macro_xy_cache: Optional[Dict[str, torch.Tensor]] = None,
        _precomputed_d_yy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Slack-screened relativistic joint BiGAN loss on ``(G(z), z)`` vs ``(x, E(x))``."""
        if self.weight == 0.0:
            zero = torch.zeros((), device=d_fake.device, dtype=d_fake.dtype)
            if not return_metrics:
                return zero, {}
            ell_cur = (
                float(record.t1c_ell_ema)
                if record is not None and hasattr(record, "t1c_ell_initialized")
                else float(self.ell_ema.item())
            )
            return zero, {"t1c_active_rate": 0.0, "t1c_ell": ell_cur}

        b_f = d_fake.shape[0]
        b_r = d_real.shape[0]
        ell = self._update_ell(y_real, record=record, allow_update=allow_ell_update)

        with torch.no_grad():
            c_hat_xy = self._born_infeld_c_hat_detached(
                x_fake, y_real, ell, max_spatial=self.max_spatial
            )
            df_sg, dr_sg = self._centered_log_odds(
                d_fake.detach(), d_real.detach(), ell=ell, detach_real=True
            )
            mask_xy = self._discrete_pair_mask(cond_fake, cond_real, b_f, b_r)
            P_xy = self._sinkhorn_slack(c_hat_xy, df_sg, dr_sg, hollow=False, pair_mask=mask_xy)
            P_xy_act = P_xy[:b_f, :b_r]
            P_xy_row_slack = P_xy[:b_f, b_r]
            P_xy_col_slack = P_xy[b_f, :b_r]
            self.last_p_xy_slack = P_xy_row_slack

        f_flat = d_fake.reshape(b_f, -1).mean(dim=1) if d_fake.ndim > 1 else d_fake.reshape(b_f)
        r_flat = d_real.reshape(b_r, -1).mean(dim=1) if d_real.ndim > 1 else d_real.reshape(b_r)
        d_bar = 0.5 * (f_flat.detach().mean() + r_flat.detach().mean())

        active_rel = (P_xy_act * F.softplus(r_flat.unsqueeze(0) - f_flat.unsqueeze(1))).sum()
        slack_fake = (P_xy_row_slack * F.softplus(d_bar - f_flat)).sum()
        slack_real = (P_xy_col_slack * F.softplus(r_flat - d_bar)).sum()
        loss = self.weight * (active_rel + slack_fake + slack_real)

        if self.self_coupling in ("feydy_atomic", "feydy_atomic_v15", "feydy_atomic_v21", "feydy_atomic_v22") and record is not None and cond_fake is None and cond_real is None:
            grad_enabled_j = torch.is_grad_enabled()
            in_probe_j = bool(getattr(record, "_in_protected_probe", False))
            can_mutate_j = bool(allow_ell_update and grad_enabled_j and not in_probe_j)
            prior_table_j = getattr(record, "_active_prior_table", None)
            batch_rows_j = getattr(record, "_active_batch_rows", None)
            split = split_joint_table_pair(x_fake, y_real, prior_table_j, batch_rows_j)
            if split is not None:
                fake_x, _fake_z, real_x, real_z = split
                prev_c_j, prev_r_j = self._record_prev_charts(record)
                g_atom_j = compute_discrete_atomic_gate(real_x.detach(), charts=prev_c_j, radii=prev_r_j)
                if g_atom_j > 0.5:
                    rec_csum = getattr(record, "chart_sum", None)
                    rec_ccnt = getattr(record, "chart_count", None)
                    rec_csq = getattr(record, "chart_sq_dev", None)
                    rec_cfm = getattr(record, "chart_fake_mass", None)
                    rec_phase = float(getattr(record, "revival_phase", 0.0))
                    rec_revs = int(getattr(record, "revivals", 0))
                    d_scale_j_packed: List[float] = []
                    if can_mutate_j or rec_csum is None or rec_ccnt is None or rec_csq is None or rec_cfm is None:
                        (
                            charts_j,
                            w_real_j,
                            _radii_j,
                            _b_cnt_j,
                            next_sum_j,
                            next_cnt_j,
                            next_sq_j,
                            cur_fm_j,
                            next_phase_j,
                            next_revs_j,
                        ) = update_streaming_charts(
                            real_x.detach(),
                            rec_csum,
                            rec_ccnt,
                            rec_csq,
                            rec_cfm,
                            rec_phase,
                            rec_revs,
                            max_charts=self.chart_capacity,
                            max_spatial=self.max_spatial,
                            allow_dead_revival=False,
                            _out_d_scale=(d_scale_j_packed if can_mutate_j else None),
                        )
                    else:
                        charts_j = rec_csum.to(device=real_x.device, dtype=torch.float32) / rec_ccnt.to(
                            device=real_x.device, dtype=torch.float32
                        ).clamp_min(1e-8).unsqueeze(1)
                        w_real_j = rec_ccnt.to(device=real_x.device, dtype=torch.float32)
                        w_real_j = w_real_j / w_real_j.sum().clamp_min(1e-8)
                        next_sum_j, next_cnt_j, next_sq_j = rec_csum, rec_ccnt, rec_csq
                        cur_fm_j = rec_cfm.to(device=real_x.device, dtype=torch.float32)
                        next_phase_j, next_revs_j = rec_phase, rec_revs

                    if charts_j.shape[0] >= 3:
                        assert prior_table_j is not None and batch_rows_j is not None
                        (
                            tgt_k_j,
                            nn_cc_j,
                            next_rc_j,
                            next_rd_j,
                            next_rt_j,
                            r_fwd_j,
                        ) = update_atomic_ledger(
                            fake_x.detach(),
                            batch_rows_j,
                            int(prior_table_j.shape[0]),
                            charts_j,
                            w_real_j,
                            getattr(record, "atomic_row_chart", None),
                            getattr(record, "atomic_row_dist", None),
                            getattr(record, "atomic_row_target", None),
                            allow_update=can_mutate_j,
                        )
                        if can_mutate_j:
                            if hasattr(record, "update_atomic_ledger_state"):
                                record.update_atomic_ledger_state(next_rc_j, next_rd_j, next_rt_j)
                            if hasattr(record, "update_charts"):
                                k_j = int(charts_j.shape[0])
                                bfk_j = _one_hot_f32(tgt_k_j, k_j).sum(dim=0) / float(
                                    max(1, b_f)
                                )
                                next_fm_j = 0.90 * cur_fm_j.float() + 0.10 * bfk_j
                                d_scale_j = (
                                    d_scale_j_packed[0]
                                    if d_scale_j_packed
                                    else float(real_x.detach().abs().amax().clamp_min(1e-6).item())
                                )
                                record.update_charts(
                                    next_sum_j, next_cnt_j, next_sq_j, next_fm_j, next_phase_j, next_revs_j, d_scale_j
                                )

                        ell_x_j = (0.15 * torch.median(nn_cc_j)).clamp_min(1e-4).to(dtype=fake_x.dtype)
                        c_tgt_j = charts_j[tgt_k_j].detach().to(dtype=fake_x.dtype)
                        l_fwd_j = self._born_infeld_aligned_fp32(fake_x, c_tgt_j, ell_x_j).mean()

                        inv_z_tgt, has_inv, ell_z_j, inv_margin = match_inverse_atomic_targets(
                            real_x.detach(),
                            real_z.detach(),
                            charts_j,
                            next_rt_j,
                            prior_table_j.detach(),
                        )
                        if bool(has_inv.any()):
                            bi_inv = self._born_infeld_aligned_fp32(
                                real_z, inv_z_tgt.to(dtype=real_z.dtype), ell_z_j.to(dtype=real_z.dtype)
                            )
                            w_inv_m = has_inv.to(dtype=bi_inv.dtype)
                            l_inv_j = (w_inv_m * bi_inv).sum() / w_inv_m.sum().clamp_min(1.0)
                            with torch.no_grad():
                                inv_d = (real_z.detach().float() - inv_z_tgt.detach().float()).norm(dim=-1)
                                inv_rel = (inv_d / inv_margin.clamp_min(1e-4)).clamp_max(10.0)
                                r_inv_crisp = 1.6 * float(inv_rel[has_inv].mean().item())
                                inv_unsettled = bool((inv_rel[has_inv] > 0.12).any().item()) or (
                                    not bool(has_inv.all().item())
                                )
                                r_inv_cov = 0.20 if inv_unsettled else 0.0
                        else:
                            l_inv_j = real_z.new_zeros(())
                            r_inv_crisp = 0.0
                            r_inv_cov = 0.25

                        if can_mutate_j and self.thermal_tau > 0.0 and hasattr(record, "observe_t1c_thermal"):
                            r_joint = max(float(r_fwd_j), r_inv_crisp, r_inv_cov)
                            s_obs_j = record.observe_t1c_thermal(
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                self.thermal_tau,
                                shock_mu_ratio=self.thermal_shock_mu,
                                r_tail=r_joint,
                            )
                            _publish_thermal(record, x_fake.device, s_obs_j)

                        w_cb = max(float(self.chart_weight), 1.0)
                        cb_loss = self.weight * w_cb * (l_fwd_j + l_inv_j)
                        s_therm_j = float(getattr(record, "_thermal_scale", 1.0))
                        if s_therm_j < 1.0 and cb_loss.requires_grad:
                            cb_loss = cb_loss * s_therm_j + cb_loss.detach() * (1.0 - s_therm_j)
                        if s_therm_j < 1.0 and loss.requires_grad and not getattr(d_fake, "_t1c_thermally_scaled", False):
                            loss = loss * s_therm_j + loss.detach() * (1.0 - s_therm_j)
                        loss = loss + cb_loss

        if cond_fake is None and cond_real is None and self.weight > 0.0:
            can_mutate_b = bool(
                allow_ell_update
                and torch.is_grad_enabled()
                and not (record is not None and getattr(record, "_in_protected_probe", False))
            )
            cont_bigan_loss = continuous_bigan_fiber_loss(
                x_fake,
                y_real,
                record=record,
                allow_state_update=can_mutate_b,
            )
            loss = loss + self.weight * cont_bigan_loss

        if not return_metrics:
            return loss, {}

        with torch.no_grad():
            m_vals = torch.stack([
                P_xy_act.float().sum(),
                (P_xy_act * (c_hat_xy > self.rho).to(P_xy_act.dtype)).float().sum(),
                ell.float(),
            ]).tolist()
        active_rate = float(m_vals[0])
        return loss, {
            "t1c_active_rate": active_rate,
            "t1c_slack_rate": 1.0 - active_rate,
            "t1c_tunnel_flux": float(m_vals[1]),
            "t1c_ell": float(m_vals[2]),
        }

    def conditional_fiber_transport_loss(
        self,
        x_fake: torch.Tensor,
        y_real: torch.Tensor,
        c_cont: torch.Tensor,
        *,
        cond_disc: Optional[torch.Tensor] = None,
        mode: str = "diag_imq_cmmd",
        record: Any = None,
    ) -> torch.Tensor:
        """Unbiased hollow context-screened conditional Born-Infeld discrepancy on ``(x | c)``.

        When ``self.cond_drift_deconflict`` is True, subtracts the exchangeable within-fiber
        midpoint ridge regression ``B_hat_t c_i`` fit on ``M = 0.5 * (X_det + Y_det)``.
        Because ``M_m`` is invariant under pair-swaps ``(X_m, Y_m) <-> (Y_m, X_m)`` at
        ``q_theta == p(. | c)``, ``B_hat_t`` is strictly swap-invariant, guaranteeing exact
        zero finite-sample bias for every ``B >= 2`` while preventing cross-context mean
        drift ``B_t (c_i - c_k)`` from saturating the concave Born-Infeld / IMQ kernel.
        """
        b_n = x_fake.shape[0]
        if b_n <= 1 or y_real.shape[0] != b_n or c_cont.shape[0] != b_n:
            return x_fake[:0].sum()

        x_flat = x_fake.reshape(b_n, -1)
        y_flat = y_real.detach().reshape(b_n, -1)
        dim = max(1, x_flat.shape[-1])
        fmax = torch.finfo(x_flat.dtype).max * (0.25 / math.sqrt(float(dim) + 1.0))

        with torch.no_grad():
            same_t = self._discrete_pair_mask(cond_disc, cond_disc, b_n, b_n)
            if same_t is None:
                same_t = torch.ones((b_n, b_n), dtype=torch.bool, device=x_fake.device)
            m_hollow = same_t.clone()
            m_hollow.fill_diagonal_(False)
            valid_row = m_hollow.any(dim=1)
            m_valid = m_hollow & valid_row.unsqueeze(1) & valid_row.unsqueeze(0)

            c_f32 = c_cont.detach().reshape(b_n, -1).float()
            d_ctx = c_f32.shape[1]

            drift_offset: Optional[torch.Tensor] = None
            if self.cond_drift_deconflict and 1 <= d_ctx <= 32 and b_n >= 6:
                x_det_f = x_flat.detach().float()
                y_det_f = y_flat.float()
                mid_f = 0.5 * (x_det_f + y_det_f)
                drift_buf = torch.zeros_like(y_det_f)
                eye_c = torch.eye(d_ctx, device=x_fake.device, dtype=torch.float32)

                min_drift_n = max(6, d_ctx + 2)
                if cond_disc is None:
                    fiber_masks = [valid_row]
                else:
                    disc_flat = cond_disc.detach().reshape(b_n, -1)
                    same_d_v = (
                        (disc_flat.unsqueeze(1) == disc_flat.unsqueeze(0)).all(dim=-1)
                        & valid_row.unsqueeze(0)
                        & valid_row.unsqueeze(1)
                    )
                    qual_row = same_d_v.sum(dim=1) >= min_drift_n
                    if bool(qual_row.any()):
                        uniq_disc = torch.unique(disc_flat[qual_row], dim=0)
                        fiber_masks = [
                            (disc_flat == uniq_disc[u_i].unsqueeze(0)).all(dim=-1) & valid_row
                            for u_i in range(int(uniq_disc.shape[0]))
                        ]
                    else:
                        fiber_masks = []
                for f_mask in fiber_masks:
                    n_f = int(f_mask.sum().item())
                    if n_f < min_drift_n:
                        continue
                    c_sub = c_f32[f_mask]
                    m_sub = mid_f[f_mask]
                    c_cen = c_sub - c_sub.mean(dim=0, keepdim=True)
                    m_cen = m_sub - m_sub.mean(dim=0, keepdim=True)
                    gram_c = (c_cen.mT @ c_cen) / float(n_f)
                    mean_var = torch.diagonal(gram_c).mean()
                    if float(mean_var.item()) <= 1e-10 or not bool(torch.isfinite(mean_var)):
                        continue
                    reg_mat = gram_c + (0.10 * mean_var) * eye_c
                    rhs_mat = (c_cen.mT @ m_cen) / float(n_f)
                    b_hat = torch.linalg.solve(reg_mat, rhs_mat)
                    if bool(torch.isfinite(b_hat).all()):
                        drift_buf[f_mask] = c_cen @ b_hat
                drift_offset = drift_buf.to(dtype=x_flat.dtype)

        if drift_offset is not None:
            x_eff = x_flat - drift_offset
            y_eff = y_flat - drift_offset
        else:
            x_eff = x_flat
            y_eff = y_flat

        with torch.no_grad():
            c_scale = c_f32.abs().amax().clamp_min(1.0)
            c_unit = c_f32 / c_scale
            d_c = torch.cdist(c_unit, c_unit, p=2.0)
            d_c_max = d_c.amax()
            d_c_masked = d_c.masked_fill(~m_valid, float("inf"))
            d_sorted, sort_idx = torch.sort(d_c_masked, dim=1)
            nn_idx = sort_idx[:, 0]

            n_i = m_valid.sum(dim=1)
            k_idx = torch.minimum(torch.full_like(n_i, 2), n_i.clamp_min(1)) - 1
            sigma_raw = d_sorted.gather(1, k_idx.unsqueeze(1)).squeeze(1)
            sigma_floor = 1e-3 * d_c_max + 1e-6
            sigma_i = torch.where(
                valid_row,
                torch.where(torch.isfinite(sigma_raw), sigma_raw, torch.zeros_like(sigma_raw)).clamp_min(0.0)
                + sigma_floor,
                torch.ones_like(sigma_raw),
            )

            y_f32 = y_eff.detach().float()
            y_scale = y_f32.abs().amax().clamp_min(1.0)
            y_unit = y_f32 / y_scale
            delta_nn = torch.linalg.vector_norm(y_unit - y_unit[nn_idx], ord=2, dim=-1) * (
                y_scale / math.sqrt(2.0)
            )
            same_valid = same_t & valid_row.unsqueeze(0) & valid_row.unsqueeze(1)
            fiber_cnt = same_valid.float().sum(dim=1).clamp_min(1.0)
            ell_fiber = ((same_valid.float() @ delta_nn) / fiber_cnt).clamp_min(1e-5)
            ell_fiber = torch.where(valid_row, ell_fiber, torch.ones_like(ell_fiber))

        if mode == "diag_imq_cmmd":
            with torch.no_grad():
                innov_d = (y_unit - y_unit[nn_idx]) * (y_scale / math.sqrt(2.0))
                f_mask_f = same_valid.float()
                f_cnt_f = f_mask_f.sum(dim=1).clamp_min(1.0).unsqueeze(1)
                ell_d_sq_raw = (f_mask_f @ innov_d.square()) / f_cnt_f
                ell_iso_sq = ell_d_sq_raw.mean(dim=-1, keepdim=True)
                ell_d_sq = 0.50 * ell_iso_sq + 0.50 * ell_d_sq_raw
                ell_d_floor = (1e-2 * y_scale / math.sqrt(float(dim))) + 1e-5
                ell_d = torch.where(
                    valid_row.unsqueeze(1),
                    ell_d_sq.sqrt().clamp_min(ell_d_floor),
                    torch.ones_like(ell_d_sq),
                )
                ell_rms = ell_d.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
                w_coord = ell_rms / ell_d
                w_coord = w_coord / w_coord.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                ell_d_tot = ell_rms * math.sqrt(float(dim))

                denom_2s = (2.0 * sigma_i.unsqueeze(1) * sigma_i.unsqueeze(0)).clamp_min(1e-12)
                k_c = torch.where(m_valid, torch.exp(-d_c.square() / denom_2s), 0.0)
                deg_c = 1.0 + k_c.sum(dim=1)
                inv_sqrt_deg = torch.rsqrt(deg_c)
                w_imq = (k_c * inv_sqrt_deg.unsqueeze(1) * inv_sqrt_deg.unsqueeze(0)) / float(b_n)
                w_imq_sym = 0.5 * (w_imq + w_imq.T)
                w_imq_dt = w_imq_sym.to(x_flat.dtype)

                sc_w = torch.maximum(
                    torch.maximum(
                        (x_eff.detach().float() * w_coord).abs().amax(),
                        (y_eff.detach().float() * w_coord).abs().amax(),
                    ),
                    ell_d_tot.amax(),
                ).clamp_min(1.0)

            xw = (x_eff.float() * w_coord) / sc_w
            yw = (y_eff.float() * w_coord) / sc_w
            ell_u = (ell_d_tot / sc_w).clamp_min(1e-20)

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
            for s_mult in (0.25, 1.0, 4.0):
                ell_s = ell_u * s_mult
                ell_s2 = ell_s.square()
                rad_s_xy = torch.sqrt(ell_s2 + sq_w_xy)
                psi_xy = psi_xy + (ell_s * sq_w_xy) / (rad_s_xy * (ell_s + rad_s_xy)).clamp_min(1e-30)
                rad_s_xx = torch.sqrt(ell_s2 + sq_w_xx)
                psi_xx = psi_xx + (ell_s * sq_w_xx) / (rad_s_xx * (ell_s + rad_s_xx)).clamp_min(1e-30)
            psi_xy_t = ((psi_xy * (1.0 / 3.0)) * sc_w).clamp_max(fmax).to(x_flat.dtype)
            psi_xx_t = ((psi_xx * (1.0 / 3.0)) * sc_w).clamp_max(fmax).to(x_flat.dtype)

            if (
                record is not None
                and hasattr(record, "t1c_cond_initialized")
                and torch.is_grad_enabled()
                and not getattr(record, "_in_protected_probe", False)
            ):
                with torch.no_grad():
                    yw_det = yw.detach()
                    sq_w_yy = (
                        yw_det.square().sum(dim=-1, keepdim=True)
                        + yw_det.square().sum(dim=-1).unsqueeze(0)
                        - 2.0 * (yw_det @ yw_det.T)
                    ).clamp_min(0.0)
                    psi_yy = torch.zeros_like(sq_w_yy)
                    for s_mult in (0.25, 1.0, 4.0):
                        ell_s = ell_u * s_mult
                        ell_s2 = ell_s.square()
                        rad_s_yy = torch.sqrt(ell_s2 + sq_w_yy)
                        psi_yy = psi_yy + (ell_s * sq_w_yy) / (rad_s_yy * (ell_s + rad_s_yy)).clamp_min(1e-30)
                    psi_yy = psi_yy * (1.0 / 3.0)
                    psi_xy_d = psi_xy.detach() * (1.0 / 3.0)
                    psi_xx_d = psi_xx.detach() * (1.0 / 3.0)
                    num_c = (w_imq_sym * (2.0 * psi_xy_d - psi_xx_d - psi_yy)).sum()
                    den_c = (w_imq_sym * psi_yy).sum().clamp_min(1e-8)
                    r_cond = max(-0.5, min(0.5, float((num_c / den_c).item())))
                    if not record.t1c_cond_initialized:
                        record.t1c_cond_ema = max(0.18, r_cond)
                        record.t1c_cond_initialized = True
                    else:
                        record.t1c_cond_ema = 0.98 * float(record.t1c_cond_ema) + 0.02 * r_cond

            return (w_imq_dt * psi_xy_t).sum() - 0.5 * (w_imq_dt * psi_xx_t).sum()

        c_xy, _ = self._born_infeld_pair_fp32(x_eff, y_eff, ell_fiber.unsqueeze(1))
        c_xx, _ = self._born_infeld_pair_fp32(x_eff, x_eff, ell_fiber.unsqueeze(1))
        with torch.no_grad():
            denom_2s = (2.0 * sigma_i.unsqueeze(1) * sigma_i.unsqueeze(0)).clamp_min(1e-12)
            k_c = torch.where(m_valid, torch.exp(-d_c.square() / denom_2s), 0.0)
            deg_c = 1.0 + k_c.sum(dim=1)
            inv_sqrt_deg = torch.rsqrt(deg_c)
            w_imq = (k_c * inv_sqrt_deg.unsqueeze(1) * inv_sqrt_deg.unsqueeze(0)) / float(b_n)
            w_dt = (0.5 * (w_imq + w_imq.T)).to(x_flat.dtype)
        return (w_dt * c_xy).sum() - 0.5 * (w_dt * c_xx).sum()

    def simplicial_manifold_loss(
        self,
        z_table: torch.Tensor,
        gen_fn: Any,
        y_real: torch.Tensor,
        *,
        record: Any = None,
        iso_weight: float = 0.45,
        chart_weight: float = 0.0,
        macro_settle: Optional[bool] = None,
        curve_settle: Optional[bool] = None,
    ) -> torch.Tensor:
        """Local k-NN 1-simplex and 2-simplex manifold chart regularizer for discrete ParticlePriors."""
        if (
            isinstance(chart_weight, bool)
            or not isinstance(chart_weight, (int, float))
            or not math.isfinite(chart_weight)
            or chart_weight < 0.0
        ):
            raise ValueError("chart_weight must be finite and nonnegative")
        use_macro = self.simplex_macro_settle if macro_settle is None else macro_settle
        if type(use_macro) is not bool:
            raise ValueError("macro_settle must be a boolean or None")
        use_curve = self.simplex_curve_settle if curve_settle is None else curve_settle
        if type(use_curve) is not bool:
            raise ValueError("curve_settle must be a boolean or None")
        m_p = z_table.shape[0]
        b_r = y_real.shape[0]
        if self.weight == 0.0 or m_p < 2 or b_r < 1:
            return y_real[:0].sum()

        phi = float(getattr(record, "t1c_chord_phase", 0.0)) if record is not None else 0.0
        if m_p > 512:
            idx_p = self._weyl_strided_indices(m_p, 128, phi, z_table.device)
            z_table = z_table[idx_p]
            m_p = 128

        y_flat = project_transport_features(y_real.detach(), max_spatial=self.max_spatial)
        g_macro = 0.0
        g_conn = 0.0
        q90_y_u = 0.1
        if b_r >= 4:
            g_conn_m, g_macro_m, q90_m, y_scale = self._compute_manifold_gates_eff(
                y_flat, record=record, _y_cache_key=y_real
            )
            if g_conn_m <= 1e-4:
                # Theory 1 disconnected-target screen: when Vietoris-Rips H_0
                # persistence indicates disconnected target components (or an
                # unspanned bulk), do not force continuous latent-chord
                # interpolation across valleys and skip extra generator passes.
                return y_real[:0].sum()
            q90_y_u = q90_m
            if chart_weight > 0.0:
                g_conn = g_conn_m
                if use_macro:
                    g_macro = g_macro_m
        else:
            y_scale = y_flat.float().abs().amax().clamp_min(1.0)

        with torch.no_grad():
            z_det = z_table.detach()
            ell = self._update_ell(y_real, record=record, allow_update=False)
            z_f = z_det.float()
            z_sc = z_f.abs().amax().clamp_min(1.0)
            d_zz = torch.cdist(z_f / z_sc, z_f / z_sc, p=2.0)
            d_zz = d_zz + 1e-7 * torch.arange(m_p, device=z_det.device, dtype=torch.float32).unsqueeze(0)
            d_zz.fill_diagonal_(float("inf"))
            k_nn = min(4, m_p - 1)
            nbrs = d_zz.topk(k_nn, dim=-1, largest=False).indices
            y_u = y_flat.float() / y_scale

            g_curve = self._compute_curve_gate(y_flat, g_conn) if (use_curve and chart_weight > 0.0) else 0.0
            n_q = max(4, b_r if b_r <= 512 else 128)
            n_edge_base = (n_q // 2) if (m_p >= 3 and k_nn >= 2 and n_q >= 4) else n_q
            n_tri = int(round((1.0 - g_curve) * float(n_q - n_edge_base)))
            n_edge = n_q - n_tri

            k_edge = min(3, k_nn)
            r_e = torch.arange(n_edge, device=z_det.device)
            if g_curve > 0.5:
                n_dir = max(1, m_p * k_edge)
                pair_idx = (r_e + int(phi * float(n_dir))) % n_dir
                v0_e = pair_idx // k_edge
                v1_e = nbrs[v0_e, pair_idx % k_edge]
                q_idx = r_e // n_dir
                n_layers = max(1, (n_edge + n_dir - 1) // n_dir)
                u_e = (((q_idx.float() + 0.5) / float(n_layers)) + phi) % 1.0
            else:
                v0_e = (r_e + int(phi * m_p)) % m_p
                v1_e = nbrs[v0_e, r_e % k_edge]
                u_e = (((r_e.float() + 0.5) / float(max(1, n_edge))) + phi) % 1.0
            t_e = (0.20 + 0.60 * u_e).to(dtype=z_det.dtype)
            z_edge = (1.0 - t_e.unsqueeze(1)) * z_det[v0_e] + t_e.unsqueeze(1) * z_det[v1_e]

            if n_tri > 0:
                r_t = torch.arange(n_tri, device=z_det.device)
                phi_t = (phi * 0.7548776662466927) % 1.0
                v0_t = (r_t + int(phi_t * m_p)) % m_p
                c1_t = r_t % k_nn
                c2_t = (c1_t + 1 + ((r_t // k_nn) % max(1, k_nn - 1))) % k_nn
                v1_t = nbrs[v0_t, c1_t]
                v2_t = nbrs[v0_t, c2_t]
                u_t = (((r_t.float() + 0.5) / float(max(1, n_tri))) + phi_t) % 1.0
                ang = 2.0 * math.pi * u_t
                is_ring = (r_t % 2 == 1).to(dtype=z_det.dtype)
                rad_w = 0.12 * is_ring
                w0 = (1.0 / 3.0 + rad_w * torch.cos(ang).to(dtype=z_det.dtype)).unsqueeze(1)
                w1 = (1.0 / 3.0 + rad_w * torch.cos(ang + (2.0 * math.pi / 3.0)).to(dtype=z_det.dtype)).unsqueeze(1)
                w2 = 1.0 - w0 - w1
                z_tri = w0 * z_det[v0_t] + w1 * z_det[v1_t] + w2 * z_det[v2_t]
                z_simp = torch.cat([z_edge, z_tri], dim=0)
            else:
                z_simp = z_edge

        if g_conn > 1e-4 and chart_weight > 0.0:
            x_verts_live = project_transport_features(gen_fn(z_table), max_spatial=self.max_spatial)
            x_verts = x_verts_live.detach()
        else:
            x_verts_live = None
            with torch.no_grad():
                x_verts = project_transport_features(gen_fn(z_det).detach(), max_spatial=self.max_spatial)

        x_simp = project_transport_features(gen_fn(z_simp), max_spatial=self.max_spatial)

        if (
            g_macro > 1e-4
            and self.thermal_tau > 0.0
            and record is not None
            and torch.is_grad_enabled()
            and not getattr(record, "_in_protected_probe", False)
            and b_r >= 4
            and hasattr(record, "observe_t1c_thermal")
        ):
            with torch.no_grad():
                x_man = torch.cat([x_verts, x_simp.detach()], dim=0)
                r_ed, r_mu_sq, r_spread, r_q90, r_hmax = self._split_two_sample_residuals(
                    x_man, y_flat, ell=ell, cvx_mu_gain=self.cvx_mu_gain
                )
                r_q90_eff = (1.0 - 0.50 * g_curve) * r_q90 if g_curve > 1e-4 else r_q90
                s_obs = record.observe_t1c_thermal(
                    r_ed,
                    r_mu_sq,
                    r_spread,
                    r_q90_eff,
                    r_hmax,
                    self.thermal_tau * (1.0 + 0.25 * g_macro + 0.60 * g_curve),
                    shock_mu_ratio=self.thermal_shock_mu + 0.55 * g_curve,
                    shock_ed_floor=0.30 + 0.50 * g_curve,
                    lock_hysteresis=0.22 * g_curve,
                    r_tail=0.0,
                )
                _publish_thermal(record, y_real.device, s_obs)

        c_phys_sr, c_hat_sr = self._born_infeld_pair_fp32(x_simp, y_flat, ell)
        w_sr = torch.softmax(-c_hat_sr.float() / self.eps, dim=1).to(c_phys_sr.dtype)
        proj_loss = (w_sr * c_phys_sr).sum(dim=1).mean()

        eff_iso = ((1.0 - g_macro) * float(iso_weight) + g_macro * 0.25) if g_macro > 1e-4 else float(iso_weight)
        iso_loss = proj_loss.new_zeros(())
        if eff_iso > 0.0:
            x_e = x_simp[:n_edge]
            d0_e = self._born_infeld_aligned_fp32(x_e, x_verts[v0_e], ell)
            d1_e = self._born_infeld_aligned_fp32(x_e, x_verts[v1_e], ell)
            iso_edge = ((1.0 - t_e.to(d0_e.dtype)) * d0_e - t_e.to(d0_e.dtype) * d1_e).abs().mean()
            if n_tri > 0:
                x_t = x_simp[n_edge:]
                d0_t = self._born_infeld_aligned_fp32(x_t, x_verts[v0_t], ell)
                d1_t = self._born_infeld_aligned_fp32(x_t, x_verts[v1_t], ell)
                d2_t = self._born_infeld_aligned_fp32(x_t, x_verts[v2_t], ell)
                with torch.no_grad():
                    if g_conn > 1e-4 and chart_weight > 0.0:
                        vx0 = x_verts[v0_t].float()
                        vx1 = x_verts[v1_t].float()
                        vx2 = x_verts[v2_t].float()
                        ea = torch.linalg.vector_norm(vx0 - vx1, ord=2, dim=-1)
                        eb = torch.linalg.vector_norm(vx1 - vx2, ord=2, dim=-1)
                        ec = torch.linalg.vector_norm(vx2 - vx0, ord=2, dim=-1)
                        s_p = 0.5 * (ea + eb + ec)
                        area_sq = (
                            s_p
                            * (s_p - ea).clamp_min(0.0)
                            * (s_p - eb).clamp_min(0.0)
                            * (s_p - ec).clamp_min(0.0)
                        ).clamp_min(0.0)
                        r_in = torch.sqrt(area_sq) / s_p.clamp_min(1e-8)
                        ell_f = ell.detach().clamp_min(1e-6).float()
                        margin_raw = 0.70 * (torch.sqrt(ell_f.square() + r_in.square()) - ell_f)
                        if g_macro > 1e-4:
                            zv0 = z_det[v0_t].float()
                            zv1 = z_det[v1_t].float()
                            zv2 = z_det[v2_t].float()
                            zt_f = z_tri.detach().float()
                            z_diam = torch.maximum(
                                torch.maximum(
                                    torch.linalg.vector_norm(zv0 - zv1, ord=2, dim=-1),
                                    torch.linalg.vector_norm(zv1 - zv2, ord=2, dim=-1),
                                ),
                                torch.linalg.vector_norm(zv2 - zv0, ord=2, dim=-1),
                            ).clamp_min(1e-8)
                            z_min_d = torch.minimum(
                                torch.minimum(
                                    torch.linalg.vector_norm(zt_f - zv0, ord=2, dim=-1),
                                    torch.linalg.vector_norm(zt_f - zv1, ord=2, dim=-1),
                                ),
                                torch.linalg.vector_norm(zt_f - zv2, ord=2, dim=-1),
                            )
                            u_fat = ((z_min_d / z_diam - 0.12) / 0.10).clamp(0.0, 1.0)
                            eta_fat = u_fat * u_fat * (3.0 - 2.0 * u_fat)
                            margin = ((1.0 - g_macro + g_macro * eta_fat) * margin_raw).to(d0_t.dtype)
                        else:
                            margin = margin_raw.to(d0_t.dtype)
                    else:
                        e01 = self._born_infeld_aligned_fp32(x_verts[v0_t], x_verts[v1_t], ell)
                        e12 = self._born_infeld_aligned_fp32(x_verts[v1_t], x_verts[v2_t], ell)
                        e20 = self._born_infeld_aligned_fp32(x_verts[v2_t], x_verts[v0_t], ell)
                        margin = 0.20 * torch.minimum(torch.minimum(e01, e12), e20)
                iso_tri = (
                    F.relu(margin - d0_t) + F.relu(margin - d1_t) + F.relu(margin - d2_t)
                ).mean() / 3.0
                iso_loss = 0.5 * (iso_edge + iso_tri)
            else:
                iso_loss = iso_edge

        total = proj_loss + eff_iso * iso_loss

        z_chart_total = total.new_zeros(())
        if g_conn > 1e-4 and chart_weight > 0.0:
            if x_verts_live is not None:
                c_phys_vy, _ = self._born_infeld_pair_fp32(x_verts_live, y_flat, ell)
                c_phys_vv, _ = self._born_infeld_pair_fp32(x_verts_live, x_verts_live, ell)
                with torch.no_grad():
                    c_phys_yy, _ = self._born_infeld_pair_fp32(y_flat, y_flat, ell)
                vert_ot_loss, P_vy = simplicial_debiased_vertex_ot(
                    c_phys_vy, c_phys_vv, m_p, b_r, c_phys_yy=c_phys_yy
                )
                if g_curve > 1e-4:
                    with torch.no_grad():
                        d_yy_m = torch.cdist(y_u, y_u, p=2.0)
                        medoid_idx = torch.matmul(P_vy.float(), d_yy_m).argmin(dim=1)
                        y_medoids = y_flat[medoid_idx]
                    vert_medoid_loss = self._born_infeld_aligned_fp32(
                        x_verts_live, y_medoids, 0.50 * ell
                    ).mean()
                    total = total + g_conn * (
                        1.10 * vert_ot_loss + 0.65 * g_curve * vert_medoid_loss
                    )
                else:
                    total = total + (1.10 * g_conn) * vert_ot_loss

            if z_table.requires_grad:
                with torch.no_grad():
                    y_chart = (
                        y_u
                        if (m_p + b_r) <= 512
                        else y_u[self._weyl_strided_indices(b_r, min(b_r, 128), phi, y_u.device)]
                    )
                    v_cloud = torch.cat([x_verts.float() / y_scale, y_chart], dim=0)
                    d_v = torch.cdist(v_cloud, v_cloud, p=2.0)
                    h_step = max(1e-4, 1.35 * q90_y_u)
                    g_mat = d_v * (1.0 + (d_v / h_step).square())
                    g_mat = self._blocked_floyd_warshall_sym(g_mat)
                    g_vv = g_mat[:m_p, :m_p].float()
                    off_mask = ~torch.eye(m_p, dtype=torch.bool, device=z_table.device)
                    g_rms = torch.sqrt(g_vv[off_mask].square().mean().clamp_min(1e-12))
                    g_hat = g_vv / g_rms
                    w_loc = torch.where(off_mask, (0.20 + g_hat.square()).pow(-2.0), 0.0)
                    w_loc = w_loc / w_loc.sum().clamp_min(1e-12)
                    if g_curve > 1e-4:
                        w_glob = torch.where(off_mask, 1.0 + 2.0 * g_hat.square(), 0.0)
                        w_glob = w_glob / w_glob.sum().clamp_min(1e-12)
                        w_chart = (1.0 - g_curve) * w_loc + g_curve * w_glob
                    else:
                        w_chart = w_loc
                    z_sc_c = z_table.detach().float().abs().amax().clamp_min(1.0)
                z_u_live = z_table.float() / z_sc_c
                dz_sq = (
                    z_u_live.square().sum(dim=-1, keepdim=True)
                    + z_u_live.square().sum(dim=-1).unsqueeze(0)
                    - 2.0 * (z_u_live @ z_u_live.T)
                )
                dz_sq = dz_sq + (dz_sq.detach().clamp_min(0.0) - dz_sq.detach())
                dz_rms = torch.sqrt(dz_sq[off_mask].mean().clamp_min(1e-12))
                dz_hat = torch.sqrt(dz_sq + 1e-12) / dz_rms
                chart_stress = (w_chart * (dz_hat - g_hat).square()).sum().to(total.dtype)
                chart_mult = float(chart_weight) * (1.0 + 18.0 * g_curve)
                z_chart_total = z_chart_total + (
                    g_conn * chart_mult
                ) * ell.detach().to(total.dtype) * chart_stress
                if g_curve > 1e-4 and z_table.shape[1] >= 2:
                    z_cf = z_table.float() - z_table.float().mean(dim=0, keepdim=True)
                    frob_sq = z_cf.square().sum().clamp_min(1e-12)
                    spec_sq = _rayleigh_spec_sq(z_cf, iters=6)
                    collinear_loss = ((frob_sq - spec_sq).clamp_min(0.0) / frob_sq).to(total.dtype)
                    z_chart_total = z_chart_total + (
                        3.2 * g_conn * g_curve * float(chart_weight)
                    ) * ell.detach().to(total.dtype) * collinear_loss

        total = total + z_chart_total
        s_therm = float(getattr(record, "_thermal_scale", 1.0)) if record is not None else 1.0
        if s_therm < 1.0 and total.requires_grad:
            total = total * s_therm + total.detach() * (1.0 - s_therm)
        return self.weight * total


class _UnifiedV22CouplingV4Base(_UnifiedV22CouplingBase):
    """Zero-`eigvalsh` / zero-`svdvals` subclass of `T1CouplingLoss`."""

    def simplicial_manifold_loss(
        self,
        z_table: torch.Tensor,
        gen_fn: Any,
        y_real: torch.Tensor,
        *,
        record: Any = None,
        iso_weight: float = 0.45,
        chart_weight: float = 0.0,
        macro_settle: Optional[bool] = None,
        curve_settle: Optional[bool] = None,
    ) -> torch.Tensor:
        """Zero-SVD / zero-`eigvalsh` simplicial manifold chart regularizer for discrete `ParticlePrior`s."""
        if (
            isinstance(chart_weight, bool)
            or not isinstance(chart_weight, (int, float))
            or not math.isfinite(chart_weight)
            or chart_weight < 0.0
        ):
            raise ValueError("chart_weight must be finite and nonnegative")
        use_macro = self.simplex_macro_settle if macro_settle is None else macro_settle
        if type(use_macro) is not bool:
            raise ValueError("macro_settle must be a boolean or None")
        use_curve = self.simplex_curve_settle if curve_settle is None else curve_settle
        if type(use_curve) is not bool:
            raise ValueError("curve_settle must be a boolean or None")
        m_p = z_table.shape[0]
        b_r = y_real.shape[0]
        if self.weight == 0.0 or m_p < 2 or b_r < 1:
            return y_real[:0].sum()

        phi = float(getattr(record, "t1c_chord_phase", 0.0)) if record is not None else 0.0
        if m_p > 512:
            idx_p = self._weyl_strided_indices(m_p, 128, phi, z_table.device)
            z_table = z_table[idx_p]
            m_p = 128

        y_flat = project_transport_features(y_real.detach(), max_spatial=self.max_spatial)
        g_macro = 0.0
        g_conn = 0.0
        q90_y_u = 0.1
        if b_r >= 4:
            g_conn_m, g_macro_m, q90_m, y_scale = self._compute_manifold_gates_eff(
                y_flat, record=record, _y_cache_key=y_real
            )
            if g_conn_m <= 1e-4:
                return y_real[:0].sum()
            q90_y_u = q90_m
            if chart_weight > 0.0:
                g_conn = g_conn_m
                if use_macro:
                    g_macro = g_macro_m
        else:
            y_scale = y_flat.float().abs().amax().clamp_min(1.0)

        with torch.no_grad():
            z_det = z_table.detach()
            ell = self._update_ell(y_real, record=record, allow_update=False)
            z_f = z_det.float()
            z_sc = z_f.abs().amax().clamp_min(1.0)
            d_zz = torch.cdist(z_f / z_sc, z_f / z_sc, p=2.0)
            d_zz = d_zz + 1e-7 * torch.arange(m_p, device=z_det.device, dtype=torch.float32).unsqueeze(0)
            d_zz.fill_diagonal_(float("inf"))
            k_nn = min(4, m_p - 1)
            nbrs = d_zz.topk(k_nn, dim=-1, largest=False).indices
            y_u = y_flat.float() / y_scale

            g_curve = self._compute_curve_gate(y_flat, g_conn) if (use_curve and chart_weight > 0.0) else 0.0
            n_q = max(4, b_r if b_r <= 512 else 128)
            n_edge_base = (n_q // 2) if (m_p >= 3 and k_nn >= 2 and n_q >= 4) else n_q
            n_tri = int(round((1.0 - g_curve) * float(n_q - n_edge_base)))
            n_edge = n_q - n_tri

            k_edge = min(3, k_nn)
            r_e = torch.arange(n_edge, device=z_det.device)
            if g_curve > 0.5:
                n_dir = max(1, m_p * k_edge)
                pair_idx = (r_e + int(phi * float(n_dir))) % n_dir
                v0_e = pair_idx // k_edge
                v1_e = nbrs[v0_e, pair_idx % k_edge]
                q_idx = r_e // n_dir
                n_layers = max(1, (n_edge + n_dir - 1) // n_dir)
                u_e = (((q_idx.float() + 0.5) / float(n_layers)) + phi) % 1.0
            else:
                v0_e = (r_e + int(phi * m_p)) % m_p
                v1_e = nbrs[v0_e, r_e % k_edge]
                u_e = (((r_e.float() + 0.5) / float(max(1, n_edge))) + phi) % 1.0
            t_e = (0.20 + 0.60 * u_e).to(dtype=z_det.dtype)
            z_edge = (1.0 - t_e.unsqueeze(1)) * z_det[v0_e] + t_e.unsqueeze(1) * z_det[v1_e]

            if n_tri > 0:
                r_t = torch.arange(n_tri, device=z_det.device)
                phi_t = (phi * _PHI2) % 1.0
                v0_t = (r_t + int(phi_t * m_p)) % m_p
                c1_t = r_t % k_nn
                c2_t = (c1_t + 1 + ((r_t // k_nn) % max(1, k_nn - 1))) % k_nn
                v1_t = nbrs[v0_t, c1_t]
                v2_t = nbrs[v0_t, c2_t]
                u_t = (((r_t.float() + 0.5) / float(max(1, n_tri))) + phi_t) % 1.0
                ang = 2.0 * math.pi * u_t
                is_ring = (r_t % 2 == 1).to(dtype=z_det.dtype)
                rad_w = 0.12 * is_ring
                w0 = (1.0 / 3.0 + rad_w * torch.cos(ang).to(dtype=z_det.dtype)).unsqueeze(1)
                w1 = (1.0 / 3.0 + rad_w * torch.cos(ang + (2.0 * math.pi / 3.0)).to(dtype=z_det.dtype)).unsqueeze(1)
                w2 = 1.0 - w0 - w1
                z_tri = w0 * z_det[v0_t] + w1 * z_det[v1_t] + w2 * z_det[v2_t]
                z_simp = torch.cat([z_edge, z_tri], dim=0)
            else:
                z_simp = z_edge

        if g_conn > 1e-4 and chart_weight > 0.0:
            x_verts_live = project_transport_features(gen_fn(z_table), max_spatial=self.max_spatial)
            x_verts = x_verts_live.detach()
        else:
            x_verts_live = None
            with torch.no_grad():
                x_verts = project_transport_features(gen_fn(z_det).detach(), max_spatial=self.max_spatial)

        x_simp = project_transport_features(gen_fn(z_simp), max_spatial=self.max_spatial)

        if (
            g_macro > 1e-4
            and self.thermal_tau > 0.0
            and record is not None
            and torch.is_grad_enabled()
            and not getattr(record, "_in_protected_probe", False)
            and b_r >= 4
            and hasattr(record, "observe_t1c_thermal")
        ):
            with torch.no_grad():
                x_man = torch.cat([x_verts, x_simp.detach()], dim=0)
                r_ed, r_mu_sq, r_spread, r_q90, r_hmax = self._split_two_sample_residuals(
                    x_man, y_flat, ell=ell, cvx_mu_gain=self.cvx_mu_gain
                )
                r_q90_eff = (1.0 - 0.50 * g_curve) * r_q90 if g_curve > 1e-4 else r_q90
                s_obs = record.observe_t1c_thermal(
                    r_ed,
                    r_mu_sq,
                    r_spread,
                    r_q90_eff,
                    r_hmax,
                    self.thermal_tau * (1.0 + 0.25 * g_macro + 0.60 * g_curve),
                    shock_mu_ratio=self.thermal_shock_mu + 0.55 * g_curve,
                    shock_ed_floor=0.30 + 0.50 * g_curve,
                    lock_hysteresis=0.22 * g_curve,
                    r_tail=0.0,
                )
                _publish_thermal(record, y_real.device, s_obs)

        c_phys_sr, c_hat_sr = self._born_infeld_pair_fp32(x_simp, y_flat, ell)
        w_sr = torch.softmax(-c_hat_sr.float() / self.eps, dim=1).to(c_phys_sr.dtype)
        proj_loss = (w_sr * c_phys_sr).sum(dim=1).mean()

        eff_iso = ((1.0 - g_macro) * float(iso_weight) + g_macro * 0.25) if g_macro > 1e-4 else float(iso_weight)
        iso_loss = proj_loss.new_zeros(())
        if eff_iso > 0.0:
            x_e = x_simp[:n_edge]
            d0_e = self._born_infeld_aligned_fp32(x_e, x_verts[v0_e], ell)
            d1_e = self._born_infeld_aligned_fp32(x_e, x_verts[v1_e], ell)
            iso_edge = ((1.0 - t_e.to(d0_e.dtype)) * d0_e - t_e.to(d0_e.dtype) * d1_e).abs().mean()
            if n_tri > 0:
                x_t = x_simp[n_edge:]
                d0_t = self._born_infeld_aligned_fp32(x_t, x_verts[v0_t], ell)
                d1_t = self._born_infeld_aligned_fp32(x_t, x_verts[v1_t], ell)
                d2_t = self._born_infeld_aligned_fp32(x_t, x_verts[v2_t], ell)
                with torch.no_grad():
                    if g_conn > 1e-4 and chart_weight > 0.0:
                        vx0 = x_verts[v0_t].float()
                        vx1 = x_verts[v1_t].float()
                        vx2 = x_verts[v2_t].float()
                        ea = torch.linalg.vector_norm(vx0 - vx1, ord=2, dim=-1)
                        eb = torch.linalg.vector_norm(vx1 - vx2, ord=2, dim=-1)
                        ec = torch.linalg.vector_norm(vx2 - vx0, ord=2, dim=-1)
                        s_p = 0.5 * (ea + eb + ec)
                        area_sq = (
                            s_p
                            * (s_p - ea).clamp_min(0.0)
                            * (s_p - eb).clamp_min(0.0)
                            * (s_p - ec).clamp_min(0.0)
                        ).clamp_min(0.0)
                        r_in = torch.sqrt(area_sq) / s_p.clamp_min(1e-8)
                        ell_f = ell.detach().clamp_min(1e-6).float()
                        margin_raw = 0.70 * (torch.sqrt(ell_f.square() + r_in.square()) - ell_f)
                        if g_macro > 1e-4:
                            zv0 = z_det[v0_t].float()
                            zv1 = z_det[v1_t].float()
                            zv2 = z_det[v2_t].float()
                            zt_f = z_tri.detach().float()
                            z_diam = torch.maximum(
                                torch.maximum(
                                    torch.linalg.vector_norm(zv0 - zv1, ord=2, dim=-1),
                                    torch.linalg.vector_norm(zv1 - zv2, ord=2, dim=-1),
                                ),
                                torch.linalg.vector_norm(zv2 - zv0, ord=2, dim=-1),
                            ).clamp_min(1e-8)
                            z_min_d = torch.minimum(
                                torch.minimum(
                                    torch.linalg.vector_norm(zt_f - zv0, ord=2, dim=-1),
                                    torch.linalg.vector_norm(zt_f - zv1, ord=2, dim=-1),
                                ),
                                torch.linalg.vector_norm(zt_f - zv2, ord=2, dim=-1),
                            )
                            u_fat = ((z_min_d / z_diam - 0.12) / 0.10).clamp(0.0, 1.0)
                            eta_fat = u_fat * u_fat * (3.0 - 2.0 * u_fat)
                            margin = ((1.0 - g_macro + g_macro * eta_fat) * margin_raw).to(d0_t.dtype)
                        else:
                            margin = margin_raw.to(d0_t.dtype)
                    else:
                        e01 = self._born_infeld_aligned_fp32(x_verts[v0_t], x_verts[v1_t], ell)
                        e12 = self._born_infeld_aligned_fp32(x_verts[v1_t], x_verts[v2_t], ell)
                        e20 = self._born_infeld_aligned_fp32(x_verts[v2_t], x_verts[v0_t], ell)
                        margin = 0.20 * torch.minimum(torch.minimum(e01, e12), e20)
                iso_tri = (
                    F.relu(margin - d0_t) + F.relu(margin - d1_t) + F.relu(margin - d2_t)
                ).mean() / 3.0
                iso_loss = 0.5 * (iso_edge + iso_tri)
            else:
                iso_loss = iso_edge

        total = proj_loss + eff_iso * iso_loss

        z_chart_total = total.new_zeros(())
        if g_conn > 1e-4 and chart_weight > 0.0:
            if x_verts_live is not None:
                c_phys_vy, _ = self._born_infeld_pair_fp32(x_verts_live, y_flat, ell)
                c_phys_vv, _ = self._born_infeld_pair_fp32(x_verts_live, x_verts_live, ell)
                with torch.no_grad():
                    c_phys_yy, _ = self._born_infeld_pair_fp32(y_flat, y_flat, ell)
                vert_ot_loss, P_vy = simplicial_debiased_vertex_ot(
                    c_phys_vy, c_phys_vv, m_p, b_r, c_phys_yy=c_phys_yy
                )
                if g_curve > 1e-4:
                    with torch.no_grad():
                        d_yy_m = torch.cdist(y_u, y_u, p=2.0)
                        medoid_idx = torch.matmul(P_vy.float(), d_yy_m).argmin(dim=1)
                        y_medoids = y_flat[medoid_idx]
                    vert_medoid_loss = self._born_infeld_aligned_fp32(
                        x_verts_live, y_medoids, 0.50 * ell
                    ).mean()
                    total = total + g_conn * (
                        1.10 * vert_ot_loss + 0.65 * g_curve * vert_medoid_loss
                    )
                else:
                    total = total + (1.10 * g_conn) * vert_ot_loss

            if z_table.requires_grad:
                with torch.no_grad():
                    y_chart = (
                        y_u
                        if (m_p + b_r) <= 512
                        else y_u[self._weyl_strided_indices(b_r, min(b_r, 128), phi, y_u.device)]
                    )
                    v_cloud = torch.cat([x_verts.float() / y_scale, y_chart], dim=0)
                    d_v = torch.cdist(v_cloud, v_cloud, p=2.0)
                    h_step = max(1e-4, 1.35 * q90_y_u)
                    g_mat = d_v * (1.0 + (d_v / h_step).square())
                    g_mat = self._blocked_floyd_warshall_sym(g_mat)
                    g_vv = g_mat[:m_p, :m_p].float()
                    off_mask = ~torch.eye(m_p, dtype=torch.bool, device=z_table.device)
                    g_rms = torch.sqrt(g_vv[off_mask].square().mean().clamp_min(1e-12))
                    g_hat = g_vv / g_rms
                    w_loc = torch.where(off_mask, (0.20 + g_hat.square()).pow(-2.0), 0.0)
                    w_loc = w_loc / w_loc.sum().clamp_min(1e-12)
                    if g_curve > 1e-4:
                        w_glob = torch.where(off_mask, 1.0 + 2.0 * g_hat.square(), 0.0)
                        w_glob = w_glob / w_glob.sum().clamp_min(1e-12)
                        w_chart = (1.0 - g_curve) * w_loc + g_curve * w_glob
                    else:
                        w_chart = w_loc
                    z_sc_c = z_table.detach().float().abs().amax().clamp_min(1.0)
                z_u_live = z_table.float() / z_sc_c
                dz_sq = (
                    z_u_live.square().sum(dim=-1, keepdim=True)
                    + z_u_live.square().sum(dim=-1).unsqueeze(0)
                    - 2.0 * (z_u_live @ z_u_live.T)
                )
                dz_sq = dz_sq + (dz_sq.detach().clamp_min(0.0) - dz_sq.detach())
                dz_rms = torch.sqrt(dz_sq[off_mask].mean().clamp_min(1e-12))
                dz_hat = torch.sqrt(dz_sq + 1e-12) / dz_rms
                chart_stress = (w_chart * (dz_hat - g_hat).square()).sum().to(total.dtype)
                chart_mult = float(chart_weight) * (1.0 + 18.0 * g_curve)
                z_chart_total = z_chart_total + (
                    g_conn * chart_mult
                ) * ell.detach().to(total.dtype) * chart_stress
                if g_curve > 1e-4 and z_table.shape[1] >= 2:
                    z_cf = z_table.float() - z_table.float().mean(dim=0, keepdim=True)
                    frob_sq = z_cf.square().sum().clamp_min(1e-12)
                    spec_sq = _rayleigh_spec_sq(z_cf, iters=6)
                    collinear_loss = ((frob_sq - spec_sq).clamp_min(0.0) / frob_sq).to(total.dtype)
                    z_chart_total = z_chart_total + (
                        3.2 * g_conn * g_curve * float(chart_weight)
                    ) * ell.detach().to(total.dtype) * collinear_loss

        total = total + z_chart_total
        s_therm = float(getattr(record, "_thermal_scale", 1.0)) if record is not None else 1.0
        if s_therm < 1.0 and total.requires_grad:
            total = total * s_therm + total.detach() * (1.0 - s_therm)
        return self.weight * total


_POWER_INIT_CACHE: Dict[Tuple[int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_power_init_helpers(d: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (d, device, dtype)
    cached = _POWER_INIT_CACHE.get(key)
    if cached is None:
        idx = torch.arange(1, d + 1, device=device, dtype=dtype)
        v0 = torch.remainder(idx * _PHI1 + 0.25, 1.0) - 0.5
        v0 = (v0 / v0.norm().clamp_min(1e-12)).unsqueeze(1)
        idx0 = torch.arange(d, device=device)
        cached = (v0, idx0)
        if len(_POWER_INIT_CACHE) < 64:
            _POWER_INIT_CACHE[key] = cached
    return cached


@torch.no_grad()
def _principal_axis_power_zerosync(
    gram: torch.Tensor,
    iters: int = 6,
    *,
    canonicalize_sign: bool = True,
) -> torch.Tensor:
    """Zero-sync deterministic power-iteration top eigenvector on symmetric PSD ``[D, D]``."""
    d = int(gram.shape[0])
    v0_col, idx0 = _get_power_init_helpers(d, gram.device, gram.dtype)
    if iters <= 0:
        v = v0_col.squeeze(1)
    else:
        # For any symmetric G, ||G v_t|| is monotonically non-decreasing in t (Cauchy-Schwarz),
        # so checking ||G v_0|| > 1e-20 once is mathematically equivalent to per-iteration checks.
        gv = torch.mm(gram, v0_col)
        nrm0 = gv.norm()
        active = nrm0 > 1e-20
        v_col = gv / nrm0.clamp_min(1e-20)
        for _ in range(iters - 1):
            gv = torch.mm(gram, v_col)
            v_col = gv / gv.norm().clamp_min(1e-20)
        v = torch.where(active, v_col, v0_col).squeeze(1)
    if not canonicalize_sign:
        return v
    nz = v.abs() > 1e-6
    pos = torch.where(nz, idx0, d)
    first = v.index_select(0, pos.argmin().unsqueeze(0)).squeeze(0)
    return torch.where(nz.any() & (first < 0), -v, v)


class UnifiedV22CouplingLoss(_UnifiedV22CouplingV4Base):
    """Zero-`eigvalsh` / zero-`svdvals` coupling primitive for Unified-v22."""

    @torch.no_grad()
    def _sinkhorn_slack(
        self,
        c_hat: torch.Tensor,
        d_row: torch.Tensor,
        d_col: torch.Tensor,
        hollow: bool = False,
        pair_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bit-exact 1-buffer in-place Sinkhorn-slack fastpath (eliminates 2*iters logsumexp allocations)."""
        if hollow or pair_mask is not None or self.iters < 1:
            return super()._sinkhorn_slack(c_hat, d_row, d_col, hollow=hollow, pair_mask=pair_mask)
        b_r, b_c = c_hat.shape
        energy = self._screening_energy(c_hat)
        L = c_hat.new_zeros((b_r + 1, b_c + 1), dtype=torch.float32)
        L[:b_r, :b_c] = -energy / self.eps
        L[:b_r, b_c] = (-0.5 * self.rho + 0.5 * self.tau * d_row.float()) / self.eps
        L[b_r, :b_c] = (-0.5 * self.rho - 0.5 * self.tau * d_col.float()) / self.eps

        log_row = L.new_full((b_r + 1,), -math.log(max(1, b_r)))
        log_row[b_r] = math.log(2.0)
        log_col = L.new_full((b_c + 1,), -math.log(max(1, b_c)))
        log_col[b_c] = math.log(2.0)

        v = log_col - torch.logsumexp(L, dim=0)
        u = log_row - torch.logsumexp(L + v.unsqueeze(0), dim=1)
        for _ in range(self.iters - 1):
            v = log_col - torch.logsumexp(L + u.unsqueeze(1), dim=0)
            u = log_row - torch.logsumexp(L + v.unsqueeze(0), dim=1)
        buf = (L + u.unsqueeze(1) + v.unsqueeze(0)).exp_()
        return buf.to(c_hat.dtype)

    @torch.no_grad()
    def _sinkhorn_slack_pair(
        self,
        c_hat_xy: torch.Tensor,
        d_row_xy: torch.Tensor,
        d_col_xy: torch.Tensor,
        c_hat_xx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact batched 2-matrix Sinkhorn-slack solve for matched ``[B, B]`` ``(P_xy, P_xx)``."""
        if self.iters < 1:
            zeros = d_row_xy.new_zeros(c_hat_xx.shape[0])
            return (
                super()._sinkhorn_slack(c_hat_xy, d_row_xy, d_col_xy, hollow=False, pair_mask=None),
                super()._sinkhorn_slack(c_hat_xx, zeros, zeros, hollow=False, pair_mask=None),
            )
        b_n = int(c_hat_xy.shape[0])
        c_pair = torch.stack((c_hat_xy, c_hat_xx), dim=0)
        energy = self._screening_energy(c_pair)
        L = c_hat_xy.new_zeros((2, b_n + 1, b_n + 1), dtype=torch.float32)
        L[:, :b_n, :b_n] = -energy / self.eps
        neg_half_rho = (-0.5 * self.rho) / self.eps
        L[0, :b_n, b_n] = (-0.5 * self.rho + 0.5 * self.tau * d_row_xy.float()) / self.eps
        L[0, b_n, :b_n] = (-0.5 * self.rho - 0.5 * self.tau * d_col_xy.float()) / self.eps
        L[1, :b_n, b_n] = neg_half_rho
        L[1, b_n, :b_n] = neg_half_rho

        log_m = L.new_full((1, b_n + 1), -math.log(max(1, b_n)))
        log_m[0, b_n] = math.log(2.0)

        v = log_m - torch.logsumexp(L, dim=1)
        u = log_m - torch.logsumexp(L + v.unsqueeze(1), dim=2)
        for _ in range(self.iters - 1):
            v = log_m - torch.logsumexp(L + u.unsqueeze(2), dim=1)
            u = log_m - torch.logsumexp(L + v.unsqueeze(1), dim=2)
        buf = (L + u.unsqueeze(2) + v.unsqueeze(1)).exp_()
        return buf[0].to(c_hat_xy.dtype), buf[1].to(c_hat_xx.dtype)


def v22_zero_eigh_bipartite_deficit_macro_loss(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    c_hat_xy: torch.Tensor,
    p_row_slack: Optional[torch.Tensor],
    p_col_slack: Optional[torch.Tensor],
    *,
    rho: float = 3.0,
    g_conn: float = 0.0,
    p_slack_fn: Optional[Any] = None,
    _d_xy: Optional[torch.Tensor] = None,
    _d_yy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scale-invariant local-NN & Poisson-deficit-gated zero-`eigh` bipartite Monge macro-transport.

    Combines Born-Infeld proximity screening with the scale-invariant local-NN orphan ratio
    ``r_loc(y_j) = min_i ||x_i - y_j|| / NN_4(y_j; Y_real)`` so covered broad clusters next to
    narrow cores (``t3_iso_scale_mass_8x``, ``r_loc <= 1.0``) stay strictly zero while genuinely
    orphaned/shifted modes (``t3_iso_horizon_saddle_shift``, ``r_loc >> 3``) trigger full Monge rescue.
    """
    b_f = x_fake.shape[0]
    b_r = y_real.shape[0]
    zero = x_fake[:0].sum()
    if b_f < 2 or b_r < 2 or g_conn > 0.05:
        return zero

    with torch.no_grad():
        c_f = c_hat_xy.detach().float()
        col_min_c = c_f.amin(dim=0)
        # D-08: align proximity onset directly with Sinkhorn slack screening crossover (1.65*rho,
        # full at 3.00*rho) so no screening dead zone exists between local OT screening and macro
        # orphan rescue while arriving modes settle cleanly; broad covered modes (r_loc <= 1.0)
        # remain strictly gated off by g_loc below.
        u_orph = ((col_min_c - 1.65 * float(rho)) / max(1.35 * float(rho), 1e-6)).clamp(0.0, 1.0)
        g_prox = u_orph * u_orph * (3.0 - 2.0 * u_orph)
        s_col: Optional[torch.Tensor] = None
        if p_col_slack is not None:
            s_col = (float(b_r) * p_col_slack.detach().float()).clamp(0.0, 1.0)
            if float((s_col * g_prox).mean().item()) <= 1e-4:
                return zero
        elif not (_d_xy is not None and _d_yy is not None and b_r >= 8 and b_f >= 8):
            # P3G-4: When _d_xy/_d_yy are precomputed, skip redundant pre-g_loc sync and exit right after g_prox*g_loc (-1 sync, -66 ops!).
            if float(g_prox.mean().item()) <= 1e-4:
                return zero

        yf: Optional[torch.Tensor] = None
        yu: Optional[torch.Tensor] = None
        scale_t: Optional[torch.Tensor] = None
        if _d_xy is not None:
            d_xy = _d_xy.detach().float()
        else:
            xf = x_fake.detach().reshape(b_f, -1).float()
            yf = y_real.detach().reshape(b_r, -1).float()
            scale_t = torch.maximum(xf.abs().amax(), yf.abs().amax()).clamp_min(1.0)
            d_xy = torch.cdist(xf / scale_t, yf / scale_t, p=2.0) * scale_t

        g_orph = g_prox
        if b_r >= 8 and b_f >= 8:
            if _d_yy is not None:
                d_yy = _d_yy.detach().float()
            else:
                if yf is None:
                    yf = y_real.detach().reshape(b_r, -1).float()
                if scale_t is None:
                    scale_t = yf.abs().amax().clamp_min(1.0)
                yu = yf / scale_t
                d_yy = torch.cdist(yu, yu, p=2.0) * scale_t
            # Scale-invariant k-NN density-ratio orphan gate (k=4): zero on covered broad clusters
            # of arbitrary bandwidth (r_loc ~= 1.0), active on under-populated shifted modes until mass arrives:
            k_loc = min(4, b_r - 1, b_f)
            top_yy = torch.topk(d_yy, k=k_loc + 1, dim=1, largest=False).values[:, 1:]
            nn_loc = top_yy[:, -1].clamp_min(1e-6)
            d_xy_k = torch.topk(d_xy, k=k_loc, dim=0, largest=False).values[-1]
            r_loc = d_xy_k / nn_loc
            u_loc = ((r_loc - 3.52) / 1.30).clamp(0.0, 1.0)
            g_loc = u_loc * u_loc * (3.0 - 2.0 * u_loc)
            g_prox = g_prox * g_loc
            if s_col is not None or _d_xy is None or _d_yy is None:
                # P3G-4: When s_col is None and _d_xy/_d_yy are precomputed, fuse with g_orph.mean() check (-1 CUDA sync!).
                if float(((s_col * g_prox) if s_col is not None else g_prox).mean().item()) <= 1e-4:
                    return zero

            if yf is None:
                yf = y_real.detach().reshape(b_r, -1).float()
            if scale_t is None:
                scale_t = yf.abs().amax().clamp_min(1.0)
            if yu is None:
                yu = yf / scale_t
            k_far_m = min(b_r - 1, 2)
            j_far_m = torch.topk(d_yy, k=k_far_m, dim=-1, largest=True).indices[:, -1]
            y_mid = 0.5 * (yu + yu[j_far_m])
            d_my = torch.cdist(y_mid, yu, p=2.0) * scale_t
            idx_r = torch.arange(b_r, device=yf.device)
            d_my[idx_r, idx_r] = float("inf")
            d_my[idx_r, j_far_m] = float("inf")
            # P3G-4: Single batched [2, b_r] sort + direct linear interp for med_d1 (0.50) & valley_q85 (0.85)!
            mv_s = torch.stack((top_yy[:, 0], d_my.amin(dim=1)), dim=0).sort(dim=1).values
            p50 = 0.50 * float(b_r - 1)
            lo50 = int(math.floor(p50))
            hi50 = min(b_r - 1, lo50 + 1)
            med_d1 = (
                mv_s[0, lo50] if lo50 == hi50 else (mv_s[0, lo50] + (p50 - lo50) * (mv_s[0, hi50] - mv_s[0, lo50]))
            ).clamp_min(1e-6)
            p85 = 0.85 * float(b_r - 1)
            lo85 = int(math.floor(p85))
            hi85 = min(b_r - 1, lo85 + 1)
            valley_q85 = (
                mv_s[1, lo85] if lo85 == hi85 else (mv_s[1, lo85] + (p85 - lo85) * (mv_s[1, hi85] - mv_s[1, lo85]))
            )
            u_val = ((valley_q85 / med_d1 - 3.20) / 1.80).clamp(0.0, 1.0)
            # 3D-P2: keep w_val_t on device (eliminates 1 CUDA sync/step while keeping bit-exact gating):
            w_val_t = u_val * u_val * (3.0 - 2.0 * u_val)
            w_eff = torch.where(w_val_t > 1e-4, w_val_t, w_val_t.new_zeros(()))
            h_bas = (0.38 * valley_q85).clamp_min(1e-4)
            if b_f == b_r:
                a_both = torch.exp(-0.5 * (torch.stack((d_yy, d_xy), dim=0) / h_bas).square())
                pi_y = a_both[0].mean(dim=1).clamp(1e-4, 1.0)
                pi_x = a_both[1].mean(dim=0)
            else:
                a_yy = torch.exp(-0.5 * (d_yy / h_bas).square())
                pi_y = a_yy.mean(dim=1).clamp(1e-4, 1.0)
                a_xy = torch.exp(-0.5 * (d_xy / h_bas).square())
                pi_x = a_xy.mean(dim=0)
            u_zds = torch.stack(
                ((float(b_f) * pi_y - 4.2) / 2.3, (0.45 - pi_x / pi_y) / 0.20), dim=0
            ).clamp(0.0, 1.0)
            s_zds = u_zds * u_zds * (3.0 - 2.0 * u_zds)
            g_orph = g_prox * ((1.0 - w_eff) + w_eff * s_zds[0] * s_zds[1])

        if s_col is None:
            if float(g_orph.mean().item()) <= 1e-4:
                return zero
            assert p_slack_fn is not None
            p_row_slack, p_col_slack = p_slack_fn()
            s_col = (float(b_r) * p_col_slack.detach().float()).clamp(0.0, 1.0)
        assert p_row_slack is not None
        q_raw = s_col * g_orph
        m_orph_val = float(q_raw.mean().item())
        if m_orph_val <= 1e-4:
            return zero

        s_row = (float(b_f) * p_row_slack.detach().float()).clamp(0.0, 1.0)
        med_d = _quantile_1d_fast(d_xy.reshape(-1), 0.50).clamp_min(1e-4)
        ell_macro = (0.25 * med_d).clamp_min(1e-5)

        idx_f = torch.arange(b_f, device=x_fake.device, dtype=torch.float32)
        det_tie = 1e-4 * torch.remainder((idx_f + 0.5) * _PHI1, 1.0)

        if m_orph_val >= 0.85:
            k_exp = b_f
            exp_idx = torch.arange(b_f, device=x_fake.device, dtype=torch.long)
        else:
            k_exp = min(b_f - 1, int(round(float(b_f) * m_orph_val)))
            if k_exp < 1:
                return zero
            orph_active = (g_orph > 0.05).float()
            has_orph = (orph_active > 0.0).any()
            d_orph_min = torch.where(
                has_orph,
                (d_xy + (1.0 - orph_active).unsqueeze(0) * (1e6 * med_d)).amin(dim=1),
                d_xy.amin(dim=1),
            )
            score = 1.50 * s_row - 0.65 * (d_orph_min / med_d).clamp_max(4.0) + det_tie
            exp_idx = torch.sort(torch.topk(score, k=k_exp, largest=True).indices).values

        p_marg = torch.full((k_exp,), 1.0 / float(k_exp), device=x_fake.device, dtype=torch.float32)
        q_marg = q_raw + 1e-7
        q_marg = q_marg / q_marg.sum().clamp_min(1e-12)

        if yf.shape[1] >= 2 and b_r >= 2:
            y_mean_c = (q_marg.unsqueeze(1) * yf).sum(dim=0, keepdim=True)
            yc_c = (yf - y_mean_c) * q_marg.sqrt().unsqueeze(1)
            gram_c = (yc_c.T @ yc_c).double()
            axis_c = _principal_axis_power_zerosync(gram_c, iters=6).float()
            col_order = torch.argsort(yf @ axis_c)
        else:
            col_order = torch.argsort(yf[:, 0])
        q_ord = q_marg[col_order]

        cost_norm = d_xy[exp_idx][:, col_order] / med_d
        L_mac = -cost_norm / 0.03
        log_p = p_marg.log()
        log_q = q_ord.clamp_min(1e-12).log()
        u = torch.zeros_like(log_p)
        v = torch.zeros_like(log_q)
        for _ in range(10):
            v = log_q - torch.logsumexp(L_mac + u.unsqueeze(1), dim=0)
            u = log_p - torch.logsumexp(L_mac + v.unsqueeze(0), dim=1)
        pi_mac = torch.exp(L_mac + u.unsqueeze(1) + v.unsqueeze(0))

        row_cond = pi_mac / pi_mac.sum(dim=1, keepdim=True).clamp_min(1e-12)
        cdf = torch.cumsum(row_cond, dim=1)
        cdf[:, -1] = 1.0
        idx_e_long = torch.arange(k_exp, device=x_fake.device, dtype=torch.long)
        half = (k_exp + 1) // 2
        slot = torch.where(idx_e_long % 2 == 0, idx_e_long // 2, half + (idx_e_long // 2))
        q_u = ((slot.float() + 0.5) / float(k_exp)).clamp(1e-6, 1.0 - 1e-6).unsqueeze(1)
        j_ord = torch.searchsorted(cdf, q_u).squeeze(1).clamp(0, b_r - 1)
        y_matched = y_real.detach().reshape(b_r, -1)[col_order[j_ord]]

    chord_cost = born_infeld_aligned(x_fake.reshape(b_f, -1)[exp_idx], y_matched, ell_macro)
    return chord_cost.sum() / float(b_f)


def _odd_radial_saturate(v: torch.Tensor, tau: float) -> torch.Tensor:
    norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (tau * torch.tanh(norm / tau)) / norm
    return v * scale


def _odd_frob_saturate(mat: torch.Tensor, tau: float) -> torch.Tensor:
    norm = mat.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    scale = (tau * torch.tanh(norm / tau)) / norm
    return mat * scale


def _group_strata_cpu(
    b_n: int,
    cond_disc: Optional[torch.Tensor],
) -> List[Tuple[Tuple[int, ...], torch.Tensor]]:
    cpu = torch.device("cpu")
    if cond_disc is None:
        return [((0,), torch.arange(b_n, dtype=torch.long, device=cpu))]
    cd_cpu = cond_disc.detach().reshape(b_n, -1).to(device=cpu, dtype=torch.int64)
    buckets: Dict[Tuple[int, ...], List[int]] = {}
    rows = cd_cpu.tolist()
    for i, row in enumerate(rows):
        key = tuple(int(v) for v in row)
        if key not in buckets:
            buckets[key] = [i]
        else:
            buckets[key].append(i)
    return [(key, torch.tensor(buckets[key], dtype=torch.long, device=cpu)) for key in sorted(buckets)]


@torch.no_grad()
def _zero_shrinkage_pooled_mean_v22(
    c_f32: torch.Tensor,
    z_pool32: torch.Tensor,
    cond_disc: Optional[torch.Tensor],
    same_t: torch.Tensor,
) -> torch.Tensor:
    """GPU-vectorized small-stratum fallback + exact affine/RBF Cholesky for strata with ``n_g >= max(4, d_c + 2)``."""
    if cond_disc is None:
        return _zero_shrinkage_pooled_mean(c_f32, z_pool32, None)
    same_f = same_t.float()
    stratum_cnt = same_f.sum(dim=1)
    m_hat = (same_f @ z_pool32) / stratum_cnt.unsqueeze(1).clamp_min(1.0)
    min_fit_n = max(4, int(c_f32.shape[1]) + 2)
    large_mask = stratum_cnt >= float(min_fit_n)
    if bool(large_mask.any()):
        idx_large = torch.nonzero(large_mask, as_tuple=False).squeeze(-1)
        m_hat[idx_large] = _zero_shrinkage_pooled_mean(
            c_f32[idx_large], z_pool32[idx_large], cond_disc[idx_large]
        )
    return m_hat


def unified_v22_conditional_loss(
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
    real_logits: Optional[torch.Tensor] = None,
    fake_logits: Optional[torch.Tensor] = None,
    t1c: Optional[UnifiedV22CouplingLoss] = None,
    dual_multimodal_guard: bool = True,
    primal_bank_device: str = "auto",
) -> torch.Tensor:
    """Zero-`eigh` cross-batch paired-ring + sufficient-statistics conditional fiber discrepancy."""
    b_n = x_fake.shape[0]
    if b_n <= 1 or y_real.shape[0] != b_n or c_cont.shape[0] != b_n:
        return x_fake[:0].sum()

    is_spatial_x = _has_spatial_dims(x_fake)
    x_flat = x_fake.reshape(b_n, -1)
    y_flat = y_real.detach().reshape(b_n, -1)
    orig_dev = x_flat.device
    dim = max(1, x_flat.shape[-1])
    fmax = torch.finfo(x_flat.dtype).max * (0.25 / math.sqrt(float(dim) + 1.0))

    bank: Optional[UnifiedV22CondFiberBank] = (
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
        high_card_disc = False
        if disc_eff is not None:
            # Exact unique stratum count in batch via sum_i (1 / n_{c(i)}) in FP64 + round (0 FP32 boundary flicker at K==64).
            n_strata_batch = int(
                round(float(same_t.sum(dim=1).to(dtype=torch.float64).clamp_min(1.0).reciprocal().sum().item()))
            )
            high_card_disc = n_strata_batch > _MAX_STRATA
        primal_eligible = (
            bank is not None
            and (not high_card_disc)
            and d_c <= _MAX_BANK_DC
            and dim <= _MAX_BANK_DX
        )
        # Dual high-D bank applies to all vector fibers and spatially aligned fibers (c.shape == x.shape),
        # intentionally skipping unaligned low-D-cond -> high-D-pixel spatial images (e.g. 16D -> 32x32x3).
        spatial_aligned = (not is_spatial_x) or (tuple(c_cont.shape) == tuple(x_fake.shape))
        dual_eligible = (
            bank is not None
            and (not high_card_disc)
            and (not primal_eligible)
            and spatial_aligned
            and bank.uses_dual_mode(d_c, dim)
        )
        bank_eligible = primal_eligible or dual_eligible
        use_psd_imq = bool(dual_eligible or b_n < 8)

        has_op_row: Optional[torch.Tensor] = None
        op_w_mat: Optional[torch.Tensor] = None
        op_dm_w: Optional[torch.Tensor] = None
        op_mx: Optional[torch.Tensor] = None
        op_ecov_w: Optional[torch.Tensor] = None
        op_row_w: Optional[torch.Tensor] = None
        m_pool_cpu: Optional[torch.Tensor] = None
        m_pool_gate: Optional[torch.Tensor] = None

        has_dual_row: Optional[torch.Tensor] = None
        dual_frames: List[Dict[str, Any]] = []
        dual_m_pool: Optional[torch.Tensor] = None
        dual_m_gate: Optional[torch.Tensor] = None

        c_bank64: Optional[torch.Tensor] = None
        x_bank64: Optional[torch.Tensor] = None
        y_bank64: Optional[torch.Tensor] = None
        pending_updates: List[Tuple[Tuple[int, ...], torch.Tensor, float]] = []
        r_op_worst = 0.0
        r_cond_mu_sq_avg = 0.0
        r_var_worst = 0.0
        r_ring_worst = 0.0
        eb_frames: List[Dict[str, Any]] = []
        eb_mhat_dev: Optional[torch.Tensor] = None
        eb_g_row: Optional[torch.Tensor] = None
        eb_g_mass = 0.0

        if primal_eligible:
            if primal_bank_device not in ("auto", "cpu", "device"):
                raise ValueError("primal_bank_device must be 'auto', 'cpu', or 'device'")
            use_orig_dev = (primal_bank_device == "device") or (
                primal_bank_device == "auto" and orig_dev.type == "cuda" and dim > 16
            )
            bank_dev = orig_dev if use_orig_dev else torch.device("cpu")
            strata_groups = _group_strata_cpu(b_n, disc_eff)
            cxy_bank64 = torch.cat((c_f32, x_det32, y_det32), dim=1).to(device=bank_dev, dtype=torch.float64)
            c_bank64 = cxy_bank64[:, :d_c]
            x_bank64 = cxy_bank64[:, d_c : d_c + dim]
            y_bank64 = cxy_bank64[:, d_c + dim :]
            has_op_row = torch.zeros(b_n, dtype=torch.bool, device=bank_dev)

            for key, idx_cpu in strata_groups:
                n_g = int(idx_cpu.shape[0])
                if n_g == 0:
                    continue
                if key not in bank.strata and len(bank.strata) >= _MAX_STRATA:
                    continue
                idx_b = idx_cpu.to(device=bank_dev) if bank_dev.type != "cpu" else idx_cpu
                c_g = c_bank64[idx_b]
                x_g = x_bank64[idx_b]
                y_g = y_bank64[idx_b]
                q = bank.query_stratum(key, c_g, x_g, y_g, return_whitened_cov=True)
                z_innov = 0.0
                if q is not None:
                    if op_w_mat is None:
                        op_w_mat = (
                            torch.eye(dim, dtype=torch.float32, device=bank_dev)
                            .unsqueeze(0)
                            .expand(b_n, dim, dim)
                            .clone()
                        )
                        op_dm_w = torch.zeros((b_n, dim), dtype=torch.float32, device=bank_dev)
                        op_mx = torch.zeros((b_n, dim), dtype=torch.float32, device=bank_dev)
                        op_ecov_w = torch.zeros((b_n, dim, dim), dtype=torch.float32, device=bank_dev)
                        op_row_w = torch.zeros(b_n, dtype=torch.float32, device=bank_dev)
                        m_pool_cpu = torch.zeros((b_n, dim), dtype=torch.float32, device=bank_dev)
                        m_pool_gate = torch.zeros((b_n, 1), dtype=torch.float32, device=bank_dev)

                    ring_len = float(q["ring_len"])
                    w_mat_gate = ring_len / (ring_len + 32.0)
                    m_pool_cpu[idx_b] = q["m_pool"].float()
                    m_pool_gate[idx_b] = float(w_mat_gate)

                    w_mat = q["w_mat"]
                    dm_blend = (1.0 - bank_mean_blend) * q["delta_m_loo"] + bank_mean_blend * q["delta_m_bank"]
                    dm_w = _odd_radial_saturate(dm_blend @ w_mat, tau=3.0).float()

                    w_mat32 = w_mat.float()
                    ecov_w = q["delta_cov_w"]
                    ecov_w = _odd_frob_saturate(0.5 * (ecov_w + ecov_w.transpose(-1, -2)), tau=1.5)

                    omega_g = q["omega"].float()
                    omega_norm = omega_g / omega_g.mean().clamp_min(1e-6)

                    has_op_row[idx_b] = True
                    op_w_mat[idx_b] = w_mat32.unsqueeze(0)
                    op_dm_w[idx_b] = dm_w
                    op_mx[idx_b] = q["m_x"].float()
                    op_ecov_w[idx_b] = ecov_w
                    op_row_w[idx_b] = float(w_mat_gate) * omega_norm
                    z_innov = float(q["z_innov"])

                    r_stratum = float(q["mean_err_sq"])
                    if r_stratum > r_op_worst:
                        r_op_worst = r_stratum
                    r_cond_mu_sq_avg += (float(n_g) / float(b_n)) * float(q.get("cond_mu_sq", 0.0))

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
                pending_updates.append((key, idx_b, z_innov))
        elif dual_eligible:
            strata_groups = _group_strata_cpu(b_n, disc_eff)
            has_dual_row = torch.zeros(b_n, dtype=torch.bool, device=orig_dev)

            for key, idx_cpu in strata_groups:
                n_g = int(idx_cpu.shape[0])
                if n_g == 0:
                    continue
                if key not in bank.strata and len(bank.strata) >= _MAX_STRATA:
                    continue
                idx_d = idx_cpu.to(device=orig_dev)
                c_g = c_f32[idx_d]
                x_g = x_det32[idx_d]
                y_g = y_det32[idx_d]
                q = bank.query_stratum(key, c_g, x_g, y_g, multimodal_guard=dual_multimodal_guard)
                z_innov = 0.0
                if q is not None:
                    if dual_m_pool is None:
                        dual_m_pool = torch.zeros((b_n, dim), dtype=torch.float32, device=orig_dev)
                        dual_m_gate = torch.zeros((b_n, 1), dtype=torch.float32, device=orig_dev)

                    ring_len = float(q["ring_len"])
                    w_mat_gate = ring_len / (ring_len + 32.0)
                    omega_g = q["omega"].float()
                    omega_norm = omega_g / omega_g.mean().clamp_min(1e-6)

                    has_dual_row[idx_d] = True
                    dual_m_pool[idx_d] = q["m_pool"].float()
                    dual_m_gate[idx_d] = float(w_mat_gate)
                    dual_frames.append({
                        "idx_d": idx_d,
                        "m_x": q["m_x"].float(),
                        "m_y": q["m_y"].float(),
                        "ey_stat_r": q["ey_stat_r"].float(),
                        "alpha_q": q["alpha_q"].float(),
                        "w_qq": q["w_qq"].float(),
                        "w_qq_cov": q["w_qq_cov"].float(),
                        "sc_ed": float(q["sc_ed"]),
                        "sc_cov2": float(q["sc_cov2"]),
                        "cov_fib_gate": float(q["cov_fib_gate"]),
                        "det_soft": float(q["det_soft"]),
                        "inv_lev2_bar": float(q["inv_lev2_bar"]),
                        "row_w": float(w_mat_gate) * omega_norm,
                        "s_mass": float(n_g) / float(b_n),
                        "u_drift": float(q["u_drift"]),
                        "mm_guard": float(q.get("mm_guard", 0.0)),
                        "pair_gate": float(q["pair_gate"]),
                        "seed_gate": float(q["seed_gate"]),
                        "loc_conf": float(q["loc_conf"]),
                    })
                    z_innov = float(q["z_innov"])

                    r_stratum = float(q["mean_err_sq"])
                    if r_stratum > r_op_worst:
                        r_op_worst = r_stratum
                    r_cond_mu_sq_avg += (float(n_g) / float(b_n)) * float(q.get("cond_mu_sq", 0.0))
                    r_var_stratum = float(q.get("var_err_sq", 0.0))
                    if r_var_stratum > r_var_worst:
                        r_var_worst = r_var_stratum
                pending_updates.append((key, idx_d, z_innov))

        has_any_primal = op_w_mat is not None and has_op_row is not None and bool(has_op_row.any())
        has_any_dual = bool(dual_frames) and has_dual_row is not None and bool(has_dual_row.any())

        if has_any_primal and bool(has_op_row.all()):
            m_hat32 = m_pool_cpu.to(device=orig_dev)
        elif has_any_dual and bool(has_dual_row.all()):
            m_hat32 = dual_m_pool
        else:
            z_pool32 = 0.5 * (x_det32 + y_det32)
            # Gauge-invariant identity carrier shift during pre-warmup steps when d_c == dim (single-stratum only).
            alpha_fb = 0.0
            if d_c == dim and spatial_aligned and b_n >= 2 and disc_eff is None:
                c_fb_cen = c_f32 - c_f32.mean(dim=0, keepdim=True)
                y_fb_cen = y_det32 - y_det32.mean(dim=0, keepdim=True)
                c_fb_n2 = float(c_fb_cen.square().sum().item())
                if c_fb_n2 > 1e-12:
                    alpha_fb = max(-2.0, min(2.0, float((y_fb_cen * c_fb_cen).sum().item() / c_fb_n2)))
            if alpha_fb != 0.0:
                m_hat_fallback32 = (
                    _zero_shrinkage_pooled_mean_v22(c_f32, z_pool32 - alpha_fb * c_f32, disc_eff, same_t)
                    + alpha_fb * c_f32
                )
            else:
                m_hat_fallback32 = _zero_shrinkage_pooled_mean_v22(c_f32, z_pool32, disc_eff, same_t)
            if has_any_primal:
                gate_dev = m_pool_gate.to(device=orig_dev)
                m_hat32 = gate_dev * m_pool_cpu.to(device=orig_dev) + (1.0 - gate_dev) * m_hat_fallback32
            elif has_any_dual:
                m_hat32 = dual_m_gate * dual_m_pool + (1.0 - dual_m_gate) * m_hat_fallback32
            else:
                m_hat32 = m_hat_fallback32
        if eb_frames:
            m_hat32 = eb_g_row * eb_mhat_dev + (1.0 - eb_g_row) * m_hat32

        if bank_eligible and allow_state_update and pending_updates:
            if primal_eligible:
                for key, idx_b, z_innov in pending_updates:
                    bank.update_stratum(
                        key,
                        c_bank64[idx_b],
                        x_bank64[idx_b],
                        y_bank64[idx_b],
                        z_innov=z_innov,
                    )
            else:
                for key, idx_d, z_innov in pending_updates:
                    bank.update_stratum(
                        key,
                        c_f32[idx_d],
                        x_det32[idx_d],
                        y_det32[idx_d],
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
        ell_d_sq = ell_iso_sq if b_n < 8 else (0.50 * ell_iso_sq + 0.50 * ell_d_sq_raw)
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
        if has_any_dual and use_psd_imq:
            u_avg_kc = sum(float(fr["s_mass"]) * float(fr["u_drift"]) for fr in dual_frames)
            if u_avg_kc > 0.0:
                loc_avg = sum(float(fr["s_mass"]) * float(fr["loc_conf"]) for fr in dual_frames)
                k_c = k_c * ((1.0 - u_avg_kc) + u_avg_kc * loc_avg * loc_avg)
        deg_c = 1.0 + k_c.sum(dim=1)
        inv_sqrt_deg = torch.rsqrt(deg_c)
        w_imq = (k_c * inv_sqrt_deg.unsqueeze(1) * inv_sqrt_deg.unsqueeze(0)) / float(b_n)
        w_imq_sym = 0.5 * (w_imq + w_imq.T)
        if use_psd_imq:
            # Strictly PSD full kernel (including K_c[i, i] = 1.0 for valid rows) for small-B or
            # well-determined/deterministic dual fibers; smoothly hollow (psd_diag_w -> 0) under the
            # high-dim multimodal guard so diagonal K_c[i,i]=1 attraction with zero psi_xx[i,i]
            # repulsion cannot collapse multimodal branches toward E[Y|c] at Nash equilibrium.
            mm_avg = (
                sum(float(fr["s_mass"]) * float(fr["mm_guard"]) for fr in dual_frames)
                if (has_any_dual and b_n >= 8)
                else 0.0
            )
            psd_diag_w = 1.0 if b_n < 8 else max(0.0, 1.0 - mm_avg)
            if psd_diag_w > 0.0:
                diag_w = torch.where(
                    valid_row,
                    (inv_sqrt_deg * inv_sqrt_deg) * (psd_diag_w / float(b_n)),
                    torch.zeros_like(inv_sqrt_deg),
                )
                w_imq_loss_sym = w_imq_sym + torch.diag(diag_w)
            else:
                w_imq_loss_sym = w_imq_sym
        else:
            w_imq_loss_sym = w_imq_sym
        w_imq_dt = w_imq_loss_sym.to(x_flat.dtype)

        use_bank_op = has_any_primal and (not eb_frames or eb_g_mass < 0.9999)
        use_bank_cov_op = use_bank_op and cov_op_weight > 0.0
        work_dtype = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
        if has_any_primal:
            if use_bank_cov_op:
                op_ecov_dev = op_ecov_w.to(device=orig_dev)
                op_epos_dev, op_eneg_dev = sym_eigensplit_zero_eigh(op_ecov_dev)
                if work_dtype == torch.float64:
                    op_epos_dev = op_epos_dev.to(dtype=work_dtype)
                    op_eneg_dev = op_eneg_dev.to(dtype=work_dtype)
            op_w_mat_dev = op_w_mat.to(device=orig_dev, dtype=work_dtype)
            op_dm_w_dev = op_dm_w.to(device=orig_dev, dtype=work_dtype)
            op_mx_dev = op_mx.to(device=orig_dev, dtype=work_dtype)
            op_row_w_dev = op_row_w.to(device=orig_dev, dtype=work_dtype)
            op_bank_row_w_dev = (
                op_row_w_dev * (1.0 - eb_g_row.squeeze(1).to(dtype=work_dtype))
                if eb_frames
                else op_row_w_dev
            )

    x_f32 = x_flat if work_dtype == torch.float64 else x_flat.float()
    if work_dtype == torch.float64:
        m_hat_w = m_hat32.to(dtype=work_dtype)
        y_det_w = y_det32.to(dtype=work_dtype)
        w_coord_w = w_coord.to(dtype=work_dtype)
        ell_f_w = ell_f.to(dtype=work_dtype)
    else:
        m_hat_w = m_hat32
        y_det_w = y_det32
        w_coord_w = w_coord
        ell_f_w = ell_f
    xw = (x_f32 - m_hat_w) * w_coord_w
    yw = (y_det_w - m_hat_w) * w_coord_w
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
        ell_s = ell_f_w * s_mult
        ell_s2 = ell_s.square()
        rad_s_xy = torch.sqrt(ell_s2 + sq_w_xy)
        psi_xy = psi_xy + (ell_s * sq_w_xy) / (rad_s_xy * (ell_s + rad_s_xy))
        rad_s_xx = torch.sqrt(ell_s2 + sq_w_xx)
        psi_xx = psi_xx + (ell_s * sq_w_xx) / (rad_s_xx * (ell_s + rad_s_xx))
    fmax_psi = min(fmax, torch.finfo(psi_xy.dtype).max * (0.25 / math.sqrt(float(dim) + 1.0)))
    psi_xy_t = (psi_xy * (1.0 / 3.0)).clamp_max(fmax_psi).to(x_flat.dtype)
    psi_xx_t = (psi_xx * (1.0 / 3.0)).clamp_max(fmax_psi).to(x_flat.dtype)
    loss_imq = (w_imq_dt * psi_xy_t).sum() - 0.5 * (w_imq_dt * psi_xx_t).sum()

    loss_op = x_flat.new_zeros(())
    r_pair_worst = 0.0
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
    elif has_any_dual and (mean_op_weight > 0.0 or cov_op_weight > 0.0):
        # Zero-lag stationary-Y isometric Conditional Fiber Energy Distance with per-row balanced
        # semi-detached repulsion, zero-matmul Dual-Gram 2nd-moment covariance matching, and
        # LOO-R^2-gated unsaturating paired ED when high-D drift is underdetermined (R < d_c).
        loss_dual_ed = x_f32.new_zeros(())
        loss_dual_pair = x_f32.new_zeros(())
        loss_dual_cov = x_f32.new_zeros(())
        has_pair_gate = False
        for fr in dual_frames:
            idx_d = fr["idx_d"]
            n_g = int(idx_d.shape[0])
            if n_g == 0:
                continue
            sc_ed = float(fr["sc_ed"])
            inv_sc = 1.0 / sc_ed
            inv_sc2 = inv_sc * inv_sc
            u_dr = float(fr["u_drift"])
            mm_g = float(fr["mm_guard"]) if n_g >= 8 else 0.0
            eps2 = (1e-3 * sc_ed) ** 2
            pair_gate = float(fr["pair_gate"])
            fr_row_w = fr["row_w"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["row_w"]
            fr_m_x = fr["m_x"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["m_x"]
            fr_m_y = fr["m_y"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["m_y"]
            fr_ey_r = fr["ey_stat_r"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["ey_stat_r"]
            fr_alpha_q = fr["alpha_q"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["alpha_q"]
            fr_w_qq = fr["w_qq"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["w_qq"]
            fr_w_qq_cov = fr["w_qq_cov"].to(dtype=work_dtype) if work_dtype == torch.float64 else fr["w_qq_cov"]
            if pair_gate > 0.0:
                has_pair_gate = True
                diff_xy = x_f32[idx_d] - y_det_w[idx_d]
                d_pair = torch.sqrt(diff_xy.square().sum(dim=-1) + eps2) * inv_sc
                loss_dual_pair = loss_dual_pair + float(fr["s_mass"]) * pair_gate * (fr_row_w * d_pair).mean()
            ex_center = (1.0 - u_dr) * fr_m_y + u_dr * fr_m_x
            ex_q = x_f32[idx_d] - ex_center
            ey_r = fr_ey_r
            ex_sq = ex_q.square().sum(dim=-1, keepdim=True)
            ex_q_det = ex_q.detach()
            if n_g >= 2:
                gram_xx = ex_q @ ex_q_det.T
                sq_xx_d = ex_sq + ex_q_det.square().sum(dim=-1).unsqueeze(0) - 2.0 * gram_xx
                sq_xx_d = sq_xx_d + (sq_xx_d.detach().clamp_min(0.0) - sq_xx_d.detach())
            else:
                sq_xx_d = None

            ed_gate = (1.0 - u_dr) * (1.0 - u_dr)
            ey_q_det: Optional[torch.Tensor] = None
            sc_oos = sc_ed
            inv_sc_oos = inv_sc
            if mm_g > 0.0:
                ey_q_det = y_det_w[idx_d] - fr_m_y
                ey_q_sq = ey_q_det.square().sum(dim=-1).unsqueeze(0)
                y_cur_e = float(y_det_w[idx_d].square().sum(dim=-1).mean().item())
                tr_ey_q = float(ey_q_sq.mean().item())
                sc_oos = math.sqrt(max(tr_ey_q, 0.10 * y_cur_e, 1e-6))
                inv_sc_oos = 1.0 / sc_oos
                eps2_oos = (1e-3 * sc_oos) ** 2
                sq_xy_oos = ex_sq + ey_q_sq - 2.0 * (ex_q @ ey_q_det.T)
                sq_xy_oos = sq_xy_oos + (sq_xy_oos.detach().clamp_min(0.0) - sq_xy_oos.detach())
                # Strictly hollow out-of-sample conditional ED: exact zero radial collapse bias at Nash!
                ed_attr_oos = (fr_w_qq * torch.sqrt(sq_xy_oos + eps2_oos)).sum(dim=-1)
                assert sq_xx_d is not None
                ed_rep_oos = (fr_w_qq * torch.sqrt(sq_xx_d + eps2_oos)).sum(dim=-1)
                ed_oos_row = (ed_attr_oos - ed_rep_oos) * inv_sc_oos
            else:
                ed_oos_row = None

            if mm_g < 1.0 - 1e-6:
                ey_sq = ey_r.square().sum(dim=-1).unsqueeze(0)
                gram_xy = ex_q @ ey_r.T
                sq_xy_d = ex_sq + ey_sq - 2.0 * gram_xy
                sq_xy_d = sq_xy_d + (sq_xy_d.detach().clamp_min(0.0) - sq_xy_d.detach())
                d_xy_d = torch.sqrt(sq_xy_d + eps2)
                ed_attr = (fr_alpha_q * d_xy_d).sum(dim=-1)
                if n_g >= 2:
                    assert sq_xx_d is not None
                    d_xx_d = torch.sqrt(sq_xx_d + eps2)
                    rep_scale = (float(n_g - 1) / float(n_g)) if n_g < 8 else 1.0
                    ed_rep = rep_scale * (fr_w_qq * d_xx_d).sum(dim=-1)
                else:
                    ed_rep = ex_q.new_zeros((n_g,))
                ed_ring_row = (ed_attr - ed_rep) * inv_sc
                ed_row = ed_ring_row if ed_oos_row is None else ((1.0 - mm_g) * ed_ring_row + mm_g * ed_oos_row)
            else:
                assert ed_oos_row is not None
                ed_row = ed_oos_row

            seed_w = 0.65 * float(fr["seed_gate"]) * (1.0 - mm_g)
            if seed_w > 0.0:
                ey_s_det = (y_det_w[idx_d] - fr_m_y) if ey_q_det is None else ey_q_det
                ey_q_norm = torch.rsqrt(1.0 + (ey_s_det.square().sum(dim=-1) * inv_sc2) / 9.0)
                align_seed = -(ex_q * ey_s_det).sum(dim=-1) * inv_sc2 * ey_q_norm
                ed_eff = ed_row + seed_w * align_seed
            else:
                ed_eff = ed_row
            loss_dual_ed = loss_dual_ed + float(fr["s_mass"]) * ed_gate * (fr_row_w * ed_eff).mean()

            if cov_op_weight > 0.0 and n_g >= 4 and ed_gate > 0.0:
                tau2 = 9.0
                d_s = float(fr["det_soft"])
                s_st = (1.0 - d_s) * float(fr["cov_fib_gate"])
                w_cov_mult = 3.5 * s_st + 8.0 * d_s
                if w_cov_mult > 0.0:
                    cov_oos_term: Optional[torch.Tensor] = None
                    if mm_g > 0.0:
                        assert ey_q_det is not None
                        s_ey_o = torch.rsqrt(1.0 + (ey_q_det * inv_sc_oos).square().sum(dim=-1).unsqueeze(0) / tau2)
                        s_ex_o = torch.rsqrt(1.0 + (ex_q_det * inv_sc_oos).square().sum(dim=-1, keepdim=True) / tau2)
                        ex_no = ex_q * (s_ex_o * inv_sc_oos)
                        ey_no = ey_q_det * (s_ey_o.T * inv_sc_oos)
                        g_xx_no = ex_no @ ex_no.detach().T
                        g_xy_no = ex_no @ ey_no.T
                        cov_pos_o = (fr_w_qq_cov * g_xx_no.square()).sum(dim=-1)
                        cov_neg_o = (fr_w_qq_cov * g_xy_no.square()).sum(dim=-1)
                        cov_oos_term = w_cov_mult * (fr_row_w * (0.5 * (cov_pos_o - cov_neg_o))).mean()
                        if s_st > 0.0:
                            vy_o = (fr_w_qq_cov * ey_no.square().sum(dim=-1).unsqueeze(0)).sum(dim=-1)
                            vx_o = ex_no.square().sum(dim=-1)
                            delta_tr_o = (fr_row_w * (vx_o - vy_o)).mean()
                            cov_oos_term = cov_oos_term + (2.5 * s_st) * (
                                torch.sqrt(1.0 + delta_tr_o.square()) - 1.0
                            )
                    if mm_g < 1.0 - 1e-6:
                        inv_cov2 = (
                            inv_sc2
                            if d_s >= 1.0 - 1e-6
                            else (1.0 - d_s) / float(fr["sc_cov2"]) + d_s * inv_sc2
                        )
                        inv_cov = math.sqrt(inv_cov2)
                        w_cov_eff = (
                            fr_w_qq_cov
                            if d_s >= 1.0 - 1e-6
                            else (1.0 - d_s) * fr_w_qq + d_s * fr_w_qq_cov
                        )
                        ec_q = x_f32[idx_d] - fr_m_x
                        ec_n_raw_sq = (ec_q.detach() * inv_cov).square().sum(dim=-1, keepdim=True)
                        ey_n_raw_sq = (ey_r * inv_cov).square().sum(dim=-1).unsqueeze(0)
                        s_ey = torch.rsqrt(1.0 + ey_n_raw_sq / tau2)
                        s_ec_q = torch.rsqrt(1.0 + ec_n_raw_sq / tau2)
                        ec_n = ec_q * (s_ec_q * inv_cov)
                        ey_n = ey_r * (s_ey.T * inv_cov)
                        g_xx_n = ec_n @ ec_n.detach().T
                        g_xy_n = ec_n @ ey_n.T
                        inv_lev2_bar = float(fr["inv_lev2_bar"])
                        cov_pos = (w_cov_eff * g_xx_n.square()).sum(dim=-1) * (
                            (1.0 - d_s) * inv_lev2_bar + d_s
                        )
                        cov_neg = (fr_alpha_q * g_xy_n.square()).sum(dim=-1)
                        cov_row = 0.5 * (cov_pos - cov_neg)
                        cov_ring_term = w_cov_mult * (fr_row_w * cov_row).mean()
                        if s_st > 0.0:
                            vy_q = (fr_alpha_q * ey_n.square().sum(dim=-1).unsqueeze(0)).sum(dim=-1)
                            ec_tr = ec_n.square().sum(dim=-1) * inv_lev2_bar
                            delta_tr = (fr_row_w * (ec_tr - vy_q)).mean()
                            cov_ring_term = cov_ring_term + (2.5 * s_st) * (
                                torch.sqrt(1.0 + delta_tr.square()) - 1.0
                            )
                        cov_term = (
                            cov_ring_term
                            if cov_oos_term is None
                            else ((1.0 - mm_g) * cov_ring_term + mm_g * cov_oos_term)
                        )
                    else:
                        assert cov_oos_term is not None
                        cov_term = cov_oos_term
                    loss_dual_cov = loss_dual_cov + float(fr["s_mass"]) * ed_gate * cov_term
        dual_w = float(mean_op_weight) + float(cov_op_weight)
        loss_op = loss_op + (
            dual_w * (loss_dual_ed + 1.5 * loss_dual_pair) + float(cov_op_weight) * loss_dual_cov
        ).to(dtype=x_flat.dtype)
        if has_pair_gate:
            r_pair_worst = float(loss_dual_pair.detach().item())

    if eb_frames:
        loss_eb = compute_eb_cond_fiber_loss(x_f32.float(), eb_frames).to(dtype=x_flat.dtype)
        loss_op = loss_op + loss_eb

    s_pair = 0.0
    if real_logits is not None and fake_logits is not None and disc_eff is None:
        with torch.no_grad():
            rl_d = real_logits.detach().float().reshape(-1)
            fl_d = fake_logits.detach().float().reshape(-1)
            if rl_d.numel() == b_n and fl_d.numel() == b_n:
                s_pair = float(torch.tanh(0.5 * (rl_d - fl_d)).mean().item())

    r_bank_term = min(
        0.5,
        0.11 * max(0.0, float(r_op_worst) - 0.10)
        + 0.25 * max(0.0, float(r_var_worst) - 0.12)
        + 0.25 * max(0.0, float(r_pair_worst) - 0.10),
    )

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
            r_eb_term = min(0.5, 0.12 * float(r_ring_worst))
            if has_any_dual:
                det_mass = min(
                    1.0,
                    max(0.0, sum(float(fr["s_mass"]) * float(fr["det_soft"]) for fr in dual_frames)),
                )
                r_imq_eff = (0.35 + 0.65 * det_mass) * r_imq
            else:
                r_imq_eff = r_imq
            r_cond = r_imq_eff + (1.0 - g_eb) * r_bank_term + g_eb * r_eb_term + 0.5 * s_pair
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
            if hasattr(record, "_t1c_cond_seed_gate"):
                sg_mass = (
                    sum(float(fr["s_mass"]) * float(fr["seed_gate"]) for fr in dual_frames)
                    if has_any_dual
                    else 0.0
                )
                record._t1c_cond_seed_gate = float(min(1.0, max(0.0, sg_mass)))

    if (
        t1c is not None
        and float(getattr(t1c, "thermal_tau", 0.0)) > 0.0
        and record is not None
        and hasattr(record, "observe_t1c_thermal")
        and allow_state_update
        and b_n >= 8
        and disc_eff is None
        and not is_spatial_x
        and dim <= _MAX_BANK_DX
    ):
        with torch.no_grad():
            x_res_th = x_det32 - m_hat32
            y_res_th = y_det32 - m_hat32
            ell_res = t1c._batch_ell_quantile_tensor(
                y_res_th,
                nn_quantile=t1c.nn_quantile,
                akt_horizon=t1c.akt_horizon,
                akt_mode=t1c.akt_mode,
                max_spatial=t1c.max_spatial,
            )
            r_ed_c, r_mu_sq_c, r_spread_c, r_q90_c, r_hmax_c = t1c._split_two_sample_residuals(
                x_res_th,
                y_res_th,
                ell=ell_res,
                cvx_mu_gain=t1c.cvx_mu_gain,
            )
            r_mu_sq_eff = float(r_mu_sq_c) + 0.5 * float(r_cond_mu_sq_avg)
            r_tail_c = float(r_var_worst) + 0.5 * float(s_pair)
            s_obs_c = record.observe_t1c_thermal(
                r_ed_c,
                r_mu_sq_eff,
                r_spread_c,
                r_q90_c,
                r_hmax_c,
                float(t1c.thermal_tau),
                shock_mu_ratio=float(t1c.thermal_shock_mu),
                r_tail=r_tail_c,
            )
            _publish_thermal(record, orig_dev, s_obs_c)

    if has_any_dual and (mean_op_weight > 0.0 or cov_op_weight > 0.0):
        base_imq_scale = min(float(imq_active_scale), 0.10)
    elif has_any_primal and (mean_op_weight > 0.0 or cov_op_weight > 0.0):
        base_imq_scale = float(imq_active_scale)
    else:
        base_imq_scale = 1.0
    g_eb_s = min(1.0, max(0.0, float(eb_g_mass))) if eb_frames else 0.0
    imq_scale = (1.0 - g_eb_s) * base_imq_scale + g_eb_s * 0.70
    return (imq_scale * loss_imq + loss_op).clamp(-fmax, fmax).to(x_flat.dtype)


def _is_2d_image_spatial(x: torch.Tensor) -> bool:
    """Return True iff ``x`` is a 4D+ image/volume tensor with non-singleton spatial dims beyond ``(B, C)``."""
    return x.ndim >= 4 and any(int(s) > 1 for s in x.shape[2:])


_has_spatial_dims = _is_2d_image_spatial


@torch.no_grad()
def _has_discrete_stratum_replicates(
    cond_f: Optional[torch.Tensor],
    cond_r: Optional[torch.Tensor],
) -> bool:
    """True iff within-batch discrete strata have >=1 off-diagonal fake-fake peer for >=50% of rows.

    When every context in a batch is unique (e.g. high-cardinality multi-token ``context_ids``),
    off-diagonal ``P_xx`` vanishes identically and two-sample debiased OT degenerates into 1-to-1
    paired regression ``fake[i] -> real[i]``; this exact structural check identifies non-degenerate
    discrete strata (such as low-K class cGANs) vs singleton-stratum conditioning.
    """
    del cond_r
    if cond_f is None or cond_f.ndim < 1:
        return False
    b_f = int(cond_f.shape[0])
    if b_f < 2:
        return False
    mask_ff = _UnifiedV22CouplingBase._discrete_pair_mask(cond_f, cond_f, b_f, b_f)
    if mask_ff is None:
        return True
    off_ff = mask_ff & (~torch.eye(b_f, dtype=torch.bool, device=mask_ff.device))
    peer_cov = (off_ff.sum(dim=1) >= 1).float().mean()
    return bool((peer_cov >= 0.50).item())


def _discrete_cond_margin_tail_guard(record: Any) -> float:
    """Conditional critic-equilibrium guard preventing premature marginal thermal cooling.

    Returns ``0.0`` when ``|ema_margin| <= 0.05`` (conditional Nash equilibrium reached) and ramps
    smoothly to ``0.50`` over ``|ema_margin| in [0.05, 0.50]`` (or ``0.50`` before initialization)
    so marginal distribution matching cannot freeze training while ``D(x, c)`` still separates ``c``.
    """
    if record is None or not bool(getattr(record, "margin_initialized", False)):
        return 0.50
    m_val = float(getattr(record, "ema_margin", 0.0))
    if not math.isfinite(m_val):
        return 0.50
    u = min(1.0, max(0.0, (abs(m_val) - 0.05) / 0.45))
    return float(0.50 * u * u * (3.0 - 2.0 * u))


@torch.no_grad()
def _observe_discrete_cond_thermal_fallback(
    t1c: UnifiedV22CouplingLoss,
    x_f: torch.Tensor,
    x_r: torch.Tensor,
    record: Any,
    *,
    allow_state_update: bool,
) -> None:
    """Observe thermal convergence on paired discrete-conditioned batches when per-stratum fiber ED is skipped."""
    if (
        (not allow_state_update)
        or float(getattr(t1c, "thermal_tau", 0.0)) <= 0.0
        or record is None
        or not hasattr(record, "observe_t1c_thermal")
    ):
        return
    b_f, b_r = int(x_f.shape[0]), int(x_r.shape[0])
    if b_f < 8 or b_r < 8:
        return
    dim = int(x_r[0].numel()) if (x_r.ndim >= 2 and b_r > 0) else 0
    if dim <= 0 or dim > 4096:
        return
    x_proj = project_transport_features(x_f.detach(), max_spatial=t1c.max_spatial)
    y_proj = project_transport_features(x_r.detach(), max_spatial=t1c.max_spatial)
    ell = t1c._batch_ell_quantile_tensor(
        y_proj,
        nn_quantile=t1c.nn_quantile,
        akt_horizon=t1c.akt_horizon,
        akt_mode=t1c.akt_mode,
        max_spatial=t1c.max_spatial,
    )
    r_ed, r_mu_sq, r_spread, r_q90, r_hmax = t1c._split_two_sample_residuals(
        x_proj,
        y_proj,
        ell=ell,
        cvx_mu_gain=t1c.cvx_mu_gain,
    )
    r_tail_guard = _discrete_cond_margin_tail_guard(record)
    # On multi-class discrete-conditioned marginals, between-class variance can mask within-class
    # contraction in global r_spread; feed the already-smoothed negative local-NN residual
    # (zero Jensen bias, 0.0 at equilibrium) into r_tail so thermal cooling waits for within-class spread.
    if bool(getattr(record, "t1c_thermal_initialized", False)):
        prev_q90 = float(getattr(record, "t1c_ema_q90", 0.0))
        if prev_q90 < 0.0:
            r_tail_guard = max(r_tail_guard, 0.78 * (-prev_q90))
    s_obs = record.observe_t1c_thermal(
        r_ed,
        r_mu_sq,
        r_spread,
        r_q90,
        r_hmax,
        float(t1c.thermal_tau),
        shock_mu_ratio=float(t1c.thermal_shock_mu),
        lock_hysteresis=0.20,
        r_tail=r_tail_guard,
    )
    _publish_thermal(record, x_f.device, s_obs)


class UnifiedV22GANLoss(GANLoss):
    """Unified-v22 4-Law + Zero-`eigh` CondFiber GANLoss."""

    def __init__(
        self,
        loss: str = "non_saturating",
        *,
        labels: Tuple[float, float, float] = (0.0, 1.0, 1.0),
        weight: float = 1.0,
        rho: float = 3.0,
        tau: float = 2.0,
        eps: float = 0.1,
        iters: int = 8,
        c_max: float = 20.0,
        beta_ell: float = 0.1,
        nn_quantile: float = 0.25,
        critic_weight: float = 0.0,
        self_coupling: str = "feydy_discrete",
        relativistic_weight: float = 0.0,
        rapidity_screening: bool = False,
        scale_log_odds: bool = False,
        conditional_fibre: str = "slack",
        akt_horizon: bool = True,
        akt_mode: str = "weibull",
        slack_gain: float = 0.35,
        thermal_tau: float = 0.084,
        thermal_shock_mu: float = 0.35,
        fibre_rel_blend: float = 0.50,
        cond_ot_weight: float = 1.5,
        cond_ot_mode: str = "diag_imq_cmmd",
        cvx_mu_gain: float = 0.58,
        tail_spill_gain: float = 0.95,
        simplex_macro_settle: bool = True,
        simplex_curve_settle: bool = True,
        support_completion: bool = True,
        chart_capacity: int = 256,
        chart_weight: float = 1.4,
        halo_mult: float = 2.1,
        multiscale_horizon: bool = True,
        cond_drift_deconflict: bool = True,
        macro_slack_weight: float = 1.0,
        mean_op_weight: float = 0.36,
        cov_op_weight: float = 0.30,
        imq_active_scale: float = 0.40,
        bank_mean_blend: float = 0.85,
        # persistence / horizon controls
        horizon_k_mode: str = "smooth_1nn",
        horizon_k_ref: int = 256,
        horizon_k: Optional[int] = None,
        # conditional / bank controls
        cond_discrete_weight: float = 0.0,
        cond_discrete_subspace_split: bool = True,
        dual_multimodal_guard: bool = True,
        primal_bank_device: str = "auto",
        record: Any = None,
    ) -> None:
        super().__init__(loss, labels=labels)
        for name, val in (
            ("critic_weight", critic_weight),
            ("cond_ot_weight", cond_ot_weight),
            ("cond_discrete_weight", cond_discrete_weight),
            ("macro_slack_weight", macro_slack_weight),
            ("mean_op_weight", mean_op_weight),
            ("cov_op_weight", cov_op_weight),
            ("imq_active_scale", imq_active_scale),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, val in (("fibre_rel_blend", fibre_rel_blend), ("bank_mean_blend", bank_mean_blend)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if type(cond_ot_mode) is not str or cond_ot_mode not in ("imq_cmmd", "diag_imq_cmmd"):
            raise ValueError("cond_ot_mode must be 'imq_cmmd' or 'diag_imq_cmmd'")
        if type(conditional_fibre) is not str or conditional_fibre not in ("joint", "slack", "calibrated"):
            raise ValueError("conditional_fibre must be 'joint', 'slack', or 'calibrated'")
        if type(cond_discrete_subspace_split) is not bool:
            raise ValueError("cond_discrete_subspace_split must be a boolean")
        if type(dual_multimodal_guard) is not bool:
            raise ValueError("dual_multimodal_guard must be a boolean")
        if type(primal_bank_device) is not str or primal_bank_device not in ("auto", "cpu", "device"):
            raise ValueError("primal_bank_device must be 'auto', 'cpu', or 'device'")

        self.critic_weight = float(critic_weight)
        self.conditional_fibre = conditional_fibre
        self.fibre_rel_blend = float(fibre_rel_blend)
        self.cond_ot_weight = float(cond_ot_weight)
        self.cond_ot_mode = cond_ot_mode
        self.cond_discrete_weight = float(cond_discrete_weight)
        self.cond_discrete_subspace_split = bool(cond_discrete_subspace_split)
        self.dual_multimodal_guard = bool(dual_multimodal_guard)
        self.primal_bank_device = primal_bank_device
        self.macro_slack_weight = float(macro_slack_weight)
        self.mean_op_weight = float(mean_op_weight)
        self.cov_op_weight = float(cov_op_weight)
        self.imq_active_scale = float(imq_active_scale)
        self.bank_mean_blend = float(bank_mean_blend)
        self.record = record
        self.t1c = UnifiedV22CouplingLoss(
            weight=weight,
            rho=rho,
            tau=tau,
            eps=eps,
            iters=iters,
            c_max=c_max,
            beta_ell=beta_ell,
            nn_quantile=nn_quantile,
            rapidity_screening=rapidity_screening,
            self_coupling=self_coupling,
            relativistic_weight=relativistic_weight,
            scale_log_odds=scale_log_odds,
            akt_horizon=akt_horizon,
            akt_mode=akt_mode,
            slack_gain=slack_gain,
            thermal_tau=thermal_tau,
            thermal_shock_mu=thermal_shock_mu,
            cvx_mu_gain=cvx_mu_gain,
            tail_spill_gain=tail_spill_gain,
            simplex_macro_settle=simplex_macro_settle,
            simplex_curve_settle=simplex_curve_settle,
            support_completion=support_completion,
            chart_capacity=chart_capacity,
            chart_weight=chart_weight,
            halo_mult=halo_mult,
            multiscale_horizon=multiscale_horizon,
            cond_drift_deconflict=cond_drift_deconflict,
            # persistence / horizon controls
            horizon_k_mode=horizon_k_mode,
            horizon_k_ref=horizon_k_ref,
            horizon_k=horizon_k,
        )
        self.last_metrics: Dict[str, float] = {}

    @staticmethod
    def _exceeds_transport_dim(x_r: torch.Tensor) -> bool:
        if x_r.ndim < 2 or x_r.shape[0] <= 0:
            return False
        dim = int(x_r[0].numel())
        return dim > (4096 if _has_spatial_dims(x_r) else 1024)

    def _resolve_pair_parts(
        self,
        fake_logits: torch.Tensor,
        real_logits: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Any,
        Any,
        Any,
        bool,
        Optional[Tuple[torch.Tensor, ...]],
        Optional[Tuple[torch.Tensor, ...]],
        bool,
    ]:
        x_f, cond_f, rec_f, cc_f, parts_f = _lookup_t1c_capture_parts(fake_logits, self.record)
        x_r, cond_r, rec_r, cc_r, parts_r = _lookup_t1c_capture_parts(
            real_logits, rec_f if rec_f is not None else self.record
        )
        rec = rec_f if rec_f is not None else (rec_r if rec_r is not None else self.record)
        has_cont_cond = bool(cc_f or cc_r)
        captured = x_f is not None and x_r is not None
        if not captured:
            x_f = fake_logits.reshape(fake_logits.shape[0], -1)
            x_r = real_logits.reshape(real_logits.shape[0], -1)
            cond_f = None
            cond_r = None
            has_cont_cond = False
            parts_f = None
            parts_r = None
        return x_f, x_r, cond_f, cond_r, rec, has_cont_cond, parts_f, parts_r, captured

    @staticmethod
    def _scalar_pair_relativistic(
        pos_logits: torch.Tensor,
        neg_logits: torch.Tensor,
        *,
        detach_neg: bool = False,
    ) -> Optional[torch.Tensor]:
        b_p, b_n = int(pos_logits.shape[0]), int(neg_logits.shape[0])
        if b_p != b_n or b_p < 1:
            return None
        p_flat = pos_logits.reshape(b_p, -1).mean(dim=1) if pos_logits.ndim > 1 else pos_logits.reshape(b_p)
        n_src = neg_logits.detach() if detach_neg else neg_logits
        n_flat = n_src.reshape(b_n, -1).mean(dim=1) if n_src.ndim > 1 else n_src.reshape(b_n)
        return F.softplus(n_flat - p_flat).mean()

    @staticmethod
    @torch.no_grad()
    def _cached_spatial_contrast(x_r: torch.Tensor, *, max_spatial: int, record: Any = None) -> float:
        ver = int(getattr(x_r, "_version", 0))
        shape = tuple(x_r.shape)
        ms = int(max_spatial)
        if record is not None:
            cached = getattr(record, "_v22_y_contrast_cache", None)
            if cached is not None:
                ref, c_ver, c_shape, c_ms, c_val = cached
                if ref() is x_r and c_ver == ver and c_shape == shape and c_ms == ms:
                    return float(c_val)
        feat = project_transport_features(x_r.detach(), max_spatial=ms)
        if record is not None and hasattr(record, "observe_spatial_contrast_features"):
            feat = record.observe_spatial_contrast_features(feat)
        val = float(compute_spatial_contrast_confidence(feat))
        if record is not None:
            try:
                ref_new = weakref.ref(x_r)
            except TypeError:
                record._v22_y_contrast_cache = None
            else:
                record._v22_y_contrast_cache = (ref_new, ver, shape, ms, val)
        return val

    def d_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        base = super().d_loss(real_logits, fake_logits)
        x_f, x_r, cond_f, cond_r, rec, has_cont_cond, parts_f, parts_r, captured = self._resolve_pair_parts(
            fake_logits, real_logits
        )
        masked_pair, complete_mask_pair = (
            extract_masked_or_complete_pair(
                x_f,
                parts_f,
                x_r,
                parts_r,
                allow_complete=(not has_cont_cond and cond_f is None and cond_r is None),
                record=rec,
            )
            if captured
            else (None, None)
        )
        eff_cont_cond = has_cont_cond and masked_pair is None
        use_cond_ot = (
            eff_cont_cond
            and self.conditional_fibre == "slack"
            and self.cond_ot_weight > 0.0
        )
        is_multistratum_cond_ot = bool(use_cond_ot and (cond_f is not None or cond_r is not None))
        is_disc_only_cond = bool(captured and (not eff_cont_cond) and (cond_f is not None or cond_r is not None))
        has_disc_replicates = (
            _has_discrete_stratum_replicates(cond_f, cond_r) if is_disc_only_cond else False
        )
        if rec is not None and hasattr(rec, "observe_margin_and_scale"):
            if is_multistratum_cond_ot:
                if (
                    torch.is_grad_enabled()
                    and not getattr(rec, "_step_scale_observed", False)
                    and not (
                        getattr(rec, "_in_penalty", False)
                        or getattr(rec, "_in_probe", False)
                        or getattr(rec, "_in_protected_probe", False)
                    )
                ):
                    b_obs = int(real_logits.shape[0]) if real_logits.ndim >= 1 else 0
                    if b_obs > 0 and hasattr(rec, "_ema_batch_size"):
                        prev_b = float(getattr(rec, "_ema_batch_size", 0.0))
                        rec._ema_batch_size = float(b_obs) if prev_b <= 0.0 else (0.75 * prev_b + 0.25 * float(b_obs))
                    if hasattr(rec, "_step_scale_observed"):
                        rec._step_scale_observed = True
            elif masked_pair is not None:
                rec.observe_margin_and_scale(real_logits, fake_logits, masked_pair[2], masked_pair[0])
            elif complete_mask_pair is not None:
                rec.observe_margin_and_scale(real_logits, fake_logits, complete_mask_pair[1], complete_mask_pair[0])
            elif eff_cont_cond and captured:
                x_sf, x_sr, c_cont = _split_shared_conditional_parts(parts_f, parts_r)
                if x_sr is not None and x_sf is not None:
                    rec.observe_margin_and_scale(real_logits, fake_logits, x_sr, x_sf, c_cond=c_cont)
                else:
                    rec.observe_margin_and_scale(real_logits, fake_logits)
            elif captured:
                disc_pr_floor = 0.0
                if is_disc_only_cond and (not _is_2d_image_spatial(x_r)):
                    if not has_disc_replicates:
                        disc_pr_floor = 1.0
                    else:
                        dim_d_obs = int(x_r[0].numel()) if (x_r.ndim >= 2 and int(x_r.shape[0]) > 0) else 0
                        if dim_d_obs > 64 and bool(getattr(rec, "t1c_thermal_initialized", False)):
                            ed_c = float(getattr(rec, "t1c_ema_ed", 0.0))
                            if math.isfinite(ed_c) and ed_c > 0.0:
                                disc_pr_floor = ed_c
                rec.observe_margin_and_scale(real_logits, fake_logits, x_r, x_f, pr_floor=disc_pr_floor)
            else:
                rec.observe_margin_and_scale(real_logits, fake_logits)
        if self.critic_weight == 0.0 and self.fibre_rel_blend == 0.0:
            return base
        if not captured:
            if self.loss == "non_saturating" and self.t1c.weight > 0.0 and self.fibre_rel_blend > 0.0:
                pair_d = self._scalar_pair_relativistic(real_logits, fake_logits)
                if pair_d is not None:
                    return (1.0 - self.fibre_rel_blend) * base + self.fibre_rel_blend * pair_d
            return base
        disc_paired_slack = bool(
            is_disc_only_cond
            and (
                self.cond_ot_weight <= 0.0
                or not has_disc_replicates
            )
        )
        if self.conditional_fibre == "slack" and (eff_cont_cond or disc_paired_slack):
            if self.fibre_rel_blend > 0.0:
                b_r = real_logits.shape[0]
                b_f = fake_logits.shape[0]
                same_disc_d = (
                    eff_cont_cond
                    or (
                        cond_f is not None
                        and cond_r is not None
                        and cond_f.shape == cond_r.shape
                        and torch.equal(cond_f, cond_r)
                    )
                )
                if b_r == b_f and same_disc_d:
                    r_flat = (
                        real_logits.reshape(b_r, -1).mean(dim=1)
                        if real_logits.ndim > 1
                        else real_logits.reshape(b_r)
                    )
                    f_flat = (
                        fake_logits.reshape(b_f, -1).mean(dim=1)
                        if fake_logits.ndim > 1
                        else fake_logits.reshape(b_f)
                    )
                    pair_d = F.softplus(f_flat - r_flat).mean()
                    return (1.0 - self.fibre_rel_blend) * base + self.fibre_rel_blend * pair_d
                pair_d = self._scalar_pair_relativistic(real_logits, fake_logits)
                if pair_d is not None:
                    return (1.0 - self.fibre_rel_blend) * base + self.fibre_rel_blend * pair_d
            return base
        if self.conditional_fibre == "calibrated" and eff_cont_cond:
            return base
        low_contrast_spatial = (
            not eff_cont_cond
            and masked_pair is None
            and _has_spatial_dims(x_r)
            and int(x_r[0].numel()) > 256
            and self._cached_spatial_contrast(x_r, max_spatial=self.t1c.max_spatial, record=rec) < 0.05
        )
        if not eff_cont_cond and (self._exceeds_transport_dim(x_r) or low_contrast_spatial):
            if self.loss == "non_saturating" and self.t1c.weight > 0.0 and self.fibre_rel_blend > 0.0:
                pair_d = self._scalar_pair_relativistic(real_logits, fake_logits)
                if pair_d is not None:
                    return (1.0 - self.fibre_rel_blend) * base + self.fibre_rel_blend * pair_d
            return base
        if self.critic_weight == 0.0:
            return base
        slack_reg = self.t1c.critic_slack_loss(
            x_f,
            x_r,
            fake_logits,
            real_logits,
            critic_weight=self.critic_weight,
            record=rec,
            cond_fake=cond_f,
            cond_real=cond_r,
        )
        return base + slack_reg

    def _conditional_discrete_transport_loss(
        self,
        x_sf: torch.Tensor,
        x_sr: torch.Tensor,
        fake_logits: torch.Tensor,
        real_logits: torch.Tensor,
        *,
        rec: Any,
        allow_ell: bool,
    ) -> torch.Tensor:
        """Opt-in discrete/manifold transport engine on extracted conditional sample pair ``(x_sf, x_sr)``.

        Runs Born-Infeld transport, Persistent Laguerre Chart Atlas (``g_atom=1.0``),
        ``feydy_atomic_v22`` atomic ledger, optional Law 3.2 subspace-split (strictly when
        ``g_atom <= 0.5`` so discrete atomic codebooks are never diverted away from Laguerre
        charts), and macro orphan rescue. Critic logits are detached inside ``t1c`` so the
        outer conditional relativistic term owns 100% of ``D(x, c)`` adversarial gradients.
        """
        if self.cond_discrete_weight <= 0.0 or self.t1c.weight <= 0.0:
            return x_sf[:0].sum()
        b_f = int(x_sf.shape[0])
        b_r = int(x_sr.shape[0])
        if b_f < 2 or b_r < 2:
            return x_sf[:0].sum()
        dim = max(1, int(x_sr[0].numel())) if x_sr.ndim >= 2 else 1
        has_spatial = _is_2d_image_spatial(x_sr)
        low_contrast_spatial = (
            has_spatial
            and dim > 256
            and self._cached_spatial_contrast(x_sr, max_spatial=self.t1c.max_spatial, record=rec) < 0.05
        )
        if self._exceeds_transport_dim(x_sr) or low_contrast_spatial:
            self.t1c._discrete_prior_step = False
            self.t1c._simplicial_active_step = False
            return x_sf[:0].sum()

        f_det = fake_logits.detach()
        r_det = real_logits.detach()
        is_flat_vec = x_sf.ndim >= 2 and not _is_2d_image_spatial(x_sf) and not has_spatial
        is_discrete = bool(self.t1c._discrete_prior_step)
        is_simplicial = bool(self.t1c._simplicial_active_step)

        g_conn_fwd = 0.0
        g_atom_pre: Optional[float] = None
        precomputed_y_gates: Optional[Tuple[float, float, Optional[float]]] = None
        d_yy_fwd: Optional[torch.Tensor] = None
        if b_r >= 4:
            y_feat = project_transport_features(x_sr.detach(), max_spatial=self.t1c.max_spatial)
            g_conn_fwd, g_macro_pre, _, _, g_atom_pre, d_yy_fwd = self.t1c._compute_manifold_gates_eff(
                y_feat, record=rec, return_atom=True, return_d_yy=True, _y_cache_key=x_sr
            )
            if g_atom_pre is None:
                g_atom_pre = self.t1c._cached_discrete_atomic_gate(
                    y_feat, record=rec, _y_cache_key=x_sr
                )
            precomputed_y_gates = (g_conn_fwd, g_macro_pre, g_atom_pre)

        if (
            self.cond_discrete_subspace_split
            and is_flat_vec
            and not is_simplicial
            and (g_atom_pre is None or float(g_atom_pre) <= 0.5)
            and 12 <= dim <= 256
            and b_f >= 16
            and b_r >= 16
        ):
            subspace = estimate_intrinsic_subspace(x_sr.detach().reshape(b_r, -1))
            if subspace is not None and subspace.g_sub > 0.5:
                self.t1c._discrete_prior_step = False
                self.t1c._simplicial_active_step = False
                return subspace_split_transport_loss(
                    self.t1c,
                    x_sf,
                    x_sr,
                    f_det,
                    r_det,
                    subspace=subspace,
                    record=rec,
                    allow_ell_update=allow_ell,
                    discrete_step=is_discrete,
                    macro_slack_weight=self.macro_slack_weight,
                    macro_loss_fn=v22_zero_eigh_bipartite_deficit_macro_loss,
                    publish_thermal_fn=_publish_thermal,
                )

        saved_cw = self.t1c.chart_weight
        if is_simplicial and saved_cw > 0.0:
            self.t1c.chart_weight = saved_cw * max(0.0, 1.0 - float(g_conn_fwd))

        want_macro_block = bool(
            self.macro_slack_weight > 0.0
            and not is_simplicial
            and is_flat_vec
            and 2 <= dim <= 256
            and g_conn_fwd <= 0.05
            and b_f >= 4
            and b_r >= 4
        )
        macro_xy_cache: Optional[Dict[str, torch.Tensor]] = {} if want_macro_block else None

        try:
            loss_val, _ = self.t1c(
                x_sf,
                x_sr,
                f_det,
                r_det,
                record=rec,
                symmetric=False,
                allow_ell_update=allow_ell,
                cond_fake=None,
                cond_real=None,
                return_metrics=False,
                _precomputed_y_gates=precomputed_y_gates,
                _macro_xy_cache=macro_xy_cache,
                _precomputed_d_yy=d_yy_fwd,
            )
            if is_simplicial and rec is not None and hasattr(rec, "_t1c_disc_gate"):
                rec._t1c_disc_gate = 0.0
        finally:
            self.t1c.chart_weight = saved_cw

        if want_macro_block:
            x_f_m = x_sf.reshape(b_f, -1) if x_sf.ndim > 2 else x_sf
            x_r_m = x_sr.reshape(b_r, -1) if x_sr.ndim > 2 else x_sr
            with torch.no_grad():
                if macro_xy_cache is not None and "c_hat" in macro_xy_cache and "d_xy" in macro_xy_cache:
                    c_hat_m = macro_xy_cache["c_hat"]
                    d_xy_m = macro_xy_cache["d_xy"]
                elif macro_xy_cache is not None and "d_xy" in macro_xy_cache and "ell" in macro_xy_cache:
                    d_xy_m = macro_xy_cache["d_xy"]
                    ell_f = macro_xy_cache["ell"].detach().float().clamp_min(1e-6)
                    sc_m = torch.maximum(d_xy_m.amax(), ell_f.amax()).clamp_min(1.0)
                    du_m = d_xy_m / sc_m
                    eu_m = (ell_f / sc_m).clamp_min(1e-20)
                    rad_m = torch.sqrt(eu_m.square() + du_m.square())
                    ratio_max = torch.finfo(torch.float32).max * (0.25 / math.sqrt(float(max(1, dim)) + 1.0))
                    c_hat_m = (du_m.square() / ((rad_m + eu_m) * eu_m).clamp_min(1e-38)).clamp_max(ratio_max).to(x_f_m.dtype)
                else:
                    ell_m = self.t1c._update_ell(x_r_m, record=rec, allow_update=False)
                    c_hat_m, d_xy_m = self.t1c._born_infeld_c_hat_detached(
                        x_f_m, x_r_m, ell_m, max_spatial=self.t1c.max_spatial, return_dist=True
                    )

            def _compute_cond_macro_slack() -> Tuple[torch.Tensor, torch.Tensor]:
                with torch.no_grad():
                    f_1d = f_det.reshape(b_f, -1).mean(dim=1)
                    r_1d = r_det.reshape(b_r, -1).mean(dim=1)
                    c_mid = 0.5 * (f_1d.mean() + r_1d.mean())
                    d_f_tilde = (f_1d - c_mid).clamp(-12.0, 12.0)
                    d_r_tilde = (r_1d - c_mid).clamp(-12.0, 12.0)
                    P_m = sinkhorn_slack(
                        c_hat_m,
                        d_f_tilde,
                        d_r_tilde,
                        rho=self.t1c.rho,
                        tau=self.t1c.tau,
                        eps=self.t1c.eps,
                        iters=self.t1c.iters,
                    )
                    return P_m[:b_f, b_r], P_m[b_f, :b_r]

            macro_loss = v22_zero_eigh_bipartite_deficit_macro_loss(
                x_f_m,
                x_r_m,
                c_hat_m,
                None,
                None,
                rho=self.t1c.rho,
                g_conn=g_conn_fwd,
                p_slack_fn=_compute_cond_macro_slack,
                _d_xy=d_xy_m,
                _d_yy=d_yy_fwd,
            )
            s_th = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
            if s_th < 1.0 and macro_loss.requires_grad:
                macro_loss = macro_loss * s_th + macro_loss.detach() * (1.0 - s_th)
            loss_val = loss_val + (self.t1c.weight * self.macro_slack_weight) * macro_loss

        return loss_val

    def g_loss(
        self,
        fake_logits: torch.Tensor,
        real_logits: torch.Tensor | None = None,
        *,
        transport_inputs: ConditionalTransportInputs | Tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        if transport_inputs is not None:
            if real_logits is None:
                raise ValueError("UnifiedV22GANLoss requires real_logits in g_loss when transport_inputs is provided")
            if self.t1c.weight <= 0.0:
                raise ValueError("UnifiedV22GANLoss requires t1c_weight > 0 when transport_inputs is provided")
            if self.conditional_fibre != "slack":
                raise ValueError(
                    "UnifiedV22GANLoss explicit transport_inputs requires conditional_fibre='slack', "
                    f"got {self.conditional_fibre!r}"
                )
            x_sf, x_sr, c_cont, cond_d = unpack_conditional_transport_inputs(transport_inputs)
            if (
                fake_logits.ndim < 1
                or real_logits.ndim < 1
                or fake_logits.numel() <= 0
                or real_logits.numel() <= 0
            ):
                raise ValueError(
                    "fake_logits and real_logits must be non-empty with ndim >= 1 when transport_inputs is provided, "
                    f"got {tuple(fake_logits.shape)} and {tuple(real_logits.shape)}"
                )
            b_f = int(fake_logits.shape[0])
            b_r = int(real_logits.shape[0])
            if b_f != b_r:
                raise ValueError(
                    f"fake_logits batch size ({b_f}) must match real_logits batch size ({b_r}) with transport_inputs"
                )
            if int(x_sf.shape[0]) != b_f:
                raise ValueError(
                    f"transport_inputs batch size ({int(x_sf.shape[0])}) must match logits batch size ({b_f})"
                )
            if real_logits.device != fake_logits.device:
                raise ValueError(
                    f"real_logits device ({real_logits.device}) must match fake_logits device ({fake_logits.device})"
                )
            if x_sf.device != fake_logits.device:
                raise ValueError(
                    f"transport_inputs device ({x_sf.device}) must match fake_logits device ({fake_logits.device})"
                )

            _, _, rec_f, _, _ = _lookup_t1c_capture_parts(fake_logits, self.record)
            _, _, rec_r, _, _ = _lookup_t1c_capture_parts(
                real_logits, rec_f if rec_f is not None else self.record
            )
            rec = rec_f if rec_f is not None else (rec_r if rec_r is not None else self.record)
            allow_ell_ti = torch.is_grad_enabled() and not getattr(rec, "_in_protected_probe", False)

            f_flat = fake_logits.reshape(b_f, -1).mean(dim=1) if fake_logits.ndim > 1 else fake_logits.reshape(b_f)
            r_flat = (
                real_logits.detach().reshape(b_r, -1).mean(dim=1)
                if real_logits.ndim > 1
                else real_logits.detach().reshape(b_r)
            )
            rel_term = F.softplus(r_flat - f_flat).mean()
            if self.cond_ot_weight == 0.0 and self.cond_discrete_weight == 0.0:
                return self.t1c.weight * rel_term
            cond_ot = (
                unified_v22_conditional_loss(
                    x_sf,
                    x_sr,
                    c_cont,
                    cond_disc=cond_d,
                    record=rec,
                    mean_op_weight=self.mean_op_weight,
                    cov_op_weight=self.cov_op_weight,
                    imq_active_scale=self.imq_active_scale,
                    bank_mean_blend=self.bank_mean_blend,
                    real_logits=r_flat,
                    fake_logits=f_flat,
                    t1c=(None if self.cond_discrete_weight > 0.0 else self.t1c),
                    dual_multimodal_guard=self.dual_multimodal_guard,
                    primal_bank_device=self.primal_bank_device,
                )
                if self.cond_ot_weight > 0.0
                else None
            )
            disc_loss = (
                self._conditional_discrete_transport_loss(
                    x_sf,
                    x_sr,
                    fake_logits,
                    real_logits,
                    rec=rec,
                    allow_ell=allow_ell_ti,
                )
                if self.cond_discrete_weight > 0.0
                else None
            )
            if rec is not None and hasattr(rec, "_simplicial_step"):
                rec._simplicial_step = False
            s_th = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
            total_cond = rel_term if cond_ot is None else (rel_term + self.cond_ot_weight * cond_ot)
            if s_th < 1.0 and total_cond.requires_grad:
                if getattr(fake_logits, "_t1c_thermally_scaled", False):
                    if cond_ot is not None:
                        cond_scaled = cond_ot * s_th + cond_ot.detach() * (1.0 - s_th)
                        total_cond = rel_term + self.cond_ot_weight * cond_scaled
                else:
                    total_cond = total_cond * s_th + total_cond.detach() * (1.0 - s_th)
            out_ti = self.t1c.weight * total_cond
            if disc_loss is not None:
                out_ti = out_ti + self.cond_discrete_weight * disc_loss
            return out_ti

        if real_logits is None:
            if self.t1c.weight == 0.0:
                return super().g_loss(fake_logits, None)
            raise ValueError("UnifiedV22GANLoss requires real_logits in g_loss when t1c_weight > 0")
        if self.t1c.weight == 0.0:
            return super().g_loss(fake_logits, real_logits)

        x_f, x_r, cond_f, cond_r, rec, has_cont_cond, parts_f, parts_r, captured = self._resolve_pair_parts(
            fake_logits, real_logits
        )
        if not captured:
            base_g = super().g_loss(fake_logits, real_logits)
            if self.loss == "non_saturating" and self.fibre_rel_blend > 0.0:
                pair_g = self._scalar_pair_relativistic(fake_logits, real_logits, detach_neg=True)
                if pair_g is not None:
                    return self.t1c.weight * ((1.0 - self.fibre_rel_blend) * base_g + self.fibre_rel_blend * pair_g)
            return self.t1c.weight * base_g

        b_f = fake_logits.shape[0]
        b_r = real_logits.shape[0]
        allow_ell = torch.is_grad_enabled() and not getattr(rec, "_in_protected_probe", False)

        # 0. Law 3.1 partial/masked observation & complete mask-conditioned transport (single-sync joint check):
        masked_pair, complete_mask_pair = extract_masked_or_complete_pair(
            x_f,
            parts_f,
            x_r,
            parts_r,
            allow_complete=(not has_cont_cond and cond_f is None and cond_r is None),
            record=rec,
        )
        if masked_pair is not None:
            self.t1c._discrete_prior_step = False
            self.t1c._simplicial_active_step = False
            if rec is not None and hasattr(rec, "_simplicial_step"):
                rec._simplicial_step = False
            return masked_observation_transport_loss(
                self.t1c,
                masked_pair[0],
                masked_pair[1],
                masked_pair[2],
                masked_pair[3],
                fake_logits,
                real_logits,
                record=rec,
                allow_ell_update=allow_ell,
            )

        # 0b. Law 3.1 / 3.3a complete mask-conditioned imputation transport ([x_complete, m]):
        if complete_mask_pair is not None:
            self.t1c._discrete_prior_step = False
            self.t1c._simplicial_active_step = False
            if rec is not None and hasattr(rec, "_simplicial_step"):
                rec._simplicial_step = False
            return mask_conditioned_fiber_transport_loss(
                self.t1c,
                complete_mask_pair[0],
                complete_mask_pair[1],
                complete_mask_pair[2],
                complete_mask_pair[3],
                fake_logits,
                real_logits,
                record=rec,
                allow_ell_update=allow_ell,
                macro_slack_weight=self.macro_slack_weight,
            )

        # 1. Continuous-conditioned fibers (DDGAN / AE-DDGAN / residual_student / opt-in conditional-discrete):
        if self.conditional_fibre == "calibrated" and has_cont_cond:
            return self.t1c.weight * super().g_loss(fake_logits, real_logits)
        if self.conditional_fibre == "slack" and has_cont_cond:
            if b_f == b_r:
                f_flat = fake_logits.reshape(b_f, -1).mean(dim=1) if fake_logits.ndim > 1 else fake_logits.reshape(b_f)
                r_flat = (
                    real_logits.detach().reshape(b_r, -1).mean(dim=1)
                    if real_logits.ndim > 1
                    else real_logits.detach().reshape(b_r)
                )
                rel_term = F.softplus(r_flat - f_flat).mean()
                if self.cond_ot_weight > 0.0 or self.cond_discrete_weight > 0.0:
                    same_disc = (cond_f is None and cond_r is None) or (
                        cond_f is not None
                        and cond_r is not None
                        and cond_f.shape == cond_r.shape
                        and torch.equal(cond_f, cond_r)
                    )
                    if same_disc:
                        x_sf, x_sr, c_cont = _split_shared_conditional_parts(parts_f, parts_r)
                        if x_sf is not None and x_sr is not None and c_cont is not None:
                            cond_ot = (
                                unified_v22_conditional_loss(
                                    x_sf,
                                    x_sr,
                                    c_cont,
                                    cond_disc=cond_f,
                                    record=rec,
                                    mean_op_weight=self.mean_op_weight,
                                    cov_op_weight=self.cov_op_weight,
                                    imq_active_scale=self.imq_active_scale,
                                    bank_mean_blend=self.bank_mean_blend,
                                    real_logits=r_flat,
                                    fake_logits=f_flat,
                                    t1c=(None if self.cond_discrete_weight > 0.0 else self.t1c),
                                    dual_multimodal_guard=self.dual_multimodal_guard,
                                    primal_bank_device=self.primal_bank_device,
                                )
                                if self.cond_ot_weight > 0.0
                                else None
                            )
                            disc_loss = (
                                self._conditional_discrete_transport_loss(
                                    x_sf,
                                    x_sr,
                                    fake_logits,
                                    real_logits,
                                    rec=rec,
                                    allow_ell=allow_ell,
                                )
                                if self.cond_discrete_weight > 0.0
                                else None
                            )
                            if rec is not None and hasattr(rec, "_simplicial_step"):
                                rec._simplicial_step = False
                            s_th = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
                            total_cond = rel_term if cond_ot is None else (rel_term + self.cond_ot_weight * cond_ot)
                            if s_th < 1.0 and total_cond.requires_grad:
                                if getattr(fake_logits, "_t1c_thermally_scaled", False):
                                    if cond_ot is not None:
                                        cond_scaled = cond_ot * s_th + cond_ot.detach() * (1.0 - s_th)
                                        total_cond = rel_term + self.cond_ot_weight * cond_scaled
                                else:
                                    total_cond = total_cond * s_th + total_cond.detach() * (1.0 - s_th)
                            out_c = self.t1c.weight * total_cond
                            if disc_loss is not None:
                                out_c = out_c + self.cond_discrete_weight * disc_loss
                            return out_c
                return self.t1c.weight * rel_term
            return self.t1c.weight * super().g_loss(fake_logits, real_logits)

        # 1b. Discrete-only conditioning with cond_ot_weight <= 0 or singleton/high-cardinality strata
        # (e.g. multi-token context_ids where mask_xx_offdiag == 0 would hijack t1c into 1-to-1 regression):
        is_disc_only_cond = (not has_cont_cond) and (cond_f is not None or cond_r is not None)
        disc_paired_slack = bool(
            is_disc_only_cond
            and (
                self.cond_ot_weight <= 0.0
                or not _has_discrete_stratum_replicates(cond_f, cond_r)
            )
        )
        if self.conditional_fibre == "slack" and disc_paired_slack:
            self.t1c._discrete_prior_step = False
            self.t1c._simplicial_active_step = False
            if rec is not None and hasattr(rec, "_t1c_disc_gate"):
                rec._t1c_disc_gate = 0.0
            if rec is not None and hasattr(rec, "_simplicial_step"):
                rec._simplicial_step = False
            same_disc_g = (
                cond_f is not None
                and cond_r is not None
                and cond_f.shape == cond_r.shape
                and torch.equal(cond_f, cond_r)
            )
            if same_disc_g:
                _observe_discrete_cond_thermal_fallback(
                    self.t1c, x_f, x_r, rec, allow_state_update=allow_ell
                )
            if b_f == b_r and same_disc_g:
                f_flat = fake_logits.reshape(b_f, -1).mean(dim=1) if fake_logits.ndim > 1 else fake_logits.reshape(b_f)
                r_flat = (
                    real_logits.detach().reshape(b_r, -1).mean(dim=1)
                    if real_logits.ndim > 1
                    else real_logits.detach().reshape(b_r)
                )
                rel_term = F.softplus(r_flat - f_flat).mean()
                s_th = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
                if self.cond_ot_weight > 0.0:
                    marg_e = unmasked_marginal_energy_loss(
                        x_f, x_r, weight=0.25 * float(self.cond_ot_weight)
                    )
                    total_disc = rel_term + marg_e
                    if s_th < 1.0 and total_disc.requires_grad:
                        if getattr(fake_logits, "_t1c_thermally_scaled", False):
                            marg_scaled = marg_e * s_th + marg_e.detach() * (1.0 - s_th)
                            total_disc = rel_term + marg_scaled
                        else:
                            total_disc = total_disc * s_th + total_disc.detach() * (1.0 - s_th)
                    return self.t1c.weight * total_disc
                if s_th < 1.0 and rel_term.requires_grad and not getattr(fake_logits, "_t1c_thermally_scaled", False):
                    rel_term = rel_term * s_th + rel_term.detach() * (1.0 - s_th)
                return self.t1c.weight * rel_term
            base_g = super().g_loss(fake_logits, real_logits)
            if self.loss == "non_saturating" and self.fibre_rel_blend > 0.0:
                pair_g = self._scalar_pair_relativistic(fake_logits, real_logits, detach_neg=True)
                if pair_g is not None:
                    return self.t1c.weight * ((1.0 - self.fibre_rel_blend) * base_g + self.fibre_rel_blend * pair_g)
            return self.t1c.weight * base_g

        # 2. High-dimensional / low-contrast spatial domains:
        dim = max(1, x_r[0].numel()) if b_r > 0 else 0
        has_spatial = _is_2d_image_spatial(x_r)
        low_contrast_spatial = (
            has_spatial
            and dim > 256
            and self._cached_spatial_contrast(x_r, max_spatial=self.t1c.max_spatial, record=rec) < 0.05
        )
        if self._exceeds_transport_dim(x_r) or low_contrast_spatial:
            self.t1c._discrete_prior_step = False
            self.t1c._simplicial_active_step = False
            if rec is not None and hasattr(rec, "_t1c_disc_gate"):
                rec._t1c_disc_gate = 0.0
            if rec is not None and hasattr(rec, "_simplicial_step"):
                rec._simplicial_step = False
            if (
                is_disc_only_cond
                and cond_f is not None
                and cond_r is not None
                and cond_f.shape == cond_r.shape
                and torch.equal(cond_f, cond_r)
            ):
                _observe_discrete_cond_thermal_fallback(
                    self.t1c, x_f, x_r, rec, allow_state_update=allow_ell
                )
            base_g = super().g_loss(fake_logits, real_logits)
            if self.loss == "non_saturating" and self.fibre_rel_blend > 0.0:
                pair_g = self._scalar_pair_relativistic(fake_logits, real_logits, detach_neg=True)
                if pair_g is not None:
                    return self.t1c.weight * ((1.0 - self.fibre_rel_blend) * base_g + self.fibre_rel_blend * pair_g)
            return self.t1c.weight * base_g

        is_flat_vec = x_f.ndim >= 2 and not _is_2d_image_spatial(x_f) and not has_spatial

        # 3. H_0-connectedness-gated chart coupling + intrinsic-subspace & zero-eigh orphan macro-transport:
        is_discrete = bool(self.t1c._discrete_prior_step)
        is_simplicial = bool(self.t1c._simplicial_active_step)
        if rec is not None and hasattr(rec, "_simplicial_step"):
            rec._simplicial_step = is_simplicial

        # 3a. Law 3.2 rotation-invariant intrinsic-subspace split for high-D low-intrinsic-rank vectors:
        if (
            is_flat_vec
            and not is_simplicial
            and cond_f is None
            and cond_r is None
            and 12 <= dim <= 256
            and b_f >= 16
            and b_r >= 16
        ):
            subspace = estimate_intrinsic_subspace(x_r.detach().reshape(b_r, -1))
            if subspace is not None and subspace.g_sub > 0.5:
                self.t1c._discrete_prior_step = False
                self.t1c._simplicial_active_step = False
                return subspace_split_transport_loss(
                    self.t1c,
                    x_f,
                    x_r,
                    fake_logits,
                    real_logits,
                    subspace=subspace,
                    record=rec,
                    allow_ell_update=allow_ell,
                    discrete_step=is_discrete,
                    macro_slack_weight=self.macro_slack_weight,
                    macro_loss_fn=v22_zero_eigh_bipartite_deficit_macro_loss,
                    publish_thermal_fn=_publish_thermal,
                )

        saved_cw = self.t1c.chart_weight

        g_conn_fwd = 0.0
        precomputed_y_gates: Optional[Tuple[float, float, Optional[float]]] = None
        d_yy_fwd: Optional[torch.Tensor] = None
        if (is_simplicial and saved_cw > 0.0) or (
            self.macro_slack_weight > 0.0
            and not is_simplicial
            and cond_f is None
            and cond_r is None
            and is_flat_vec
            and 2 <= dim <= 256
        ):
            if b_r >= 4:
                y_feat = project_transport_features(x_r.detach(), max_spatial=self.t1c.max_spatial)
                g_conn_fwd, g_macro_pre, _, _, g_atom_pre, d_yy_fwd = self.t1c._compute_manifold_gates_eff(
                    y_feat, record=rec, return_atom=True, return_d_yy=True, _y_cache_key=x_r
                )
                precomputed_y_gates = (g_conn_fwd, g_macro_pre, g_atom_pre)

        if is_simplicial and saved_cw > 0.0:
            self.t1c.chart_weight = saved_cw * max(0.0, 1.0 - float(g_conn_fwd))

        want_macro_block = bool(
            self.macro_slack_weight > 0.0
            and not is_simplicial
            and cond_f is None
            and cond_r is None
            and is_flat_vec
            and 2 <= dim <= 256
            and g_conn_fwd <= 0.05
            and b_f >= 4
            and b_r >= 4
        )
        macro_xy_cache: Optional[Dict[str, torch.Tensor]] = {} if want_macro_block else None

        try:
            loss_val, _ = self.t1c(
                x_f,
                x_r,
                fake_logits,
                real_logits,
                record=rec,
                symmetric=False,
                allow_ell_update=allow_ell,
                cond_fake=cond_f,
                cond_real=cond_r,
                return_metrics=False,
                _precomputed_y_gates=precomputed_y_gates,
                _macro_xy_cache=macro_xy_cache,
                _precomputed_d_yy=d_yy_fwd,
            )
            if is_simplicial and rec is not None and hasattr(rec, "_t1c_disc_gate"):
                rec._t1c_disc_gate = 0.0
        finally:
            self.t1c.chart_weight = saved_cw

        if want_macro_block:
            x_f_m = x_f.reshape(b_f, -1) if x_f.ndim > 2 else x_f
            x_r_m = x_r.reshape(b_r, -1) if x_r.ndim > 2 else x_r
            with torch.no_grad():
                if macro_xy_cache is not None and "c_hat" in macro_xy_cache and "d_xy" in macro_xy_cache:
                    # 3E-P2: Reuse c_hat_xy & d_xy computed inside self.t1c (0 duplicate _born_infeld_c_hat_detached!).
                    c_hat_m = macro_xy_cache["c_hat"]
                    d_xy_m = macro_xy_cache["d_xy"]
                elif macro_xy_cache is not None and "d_xy" in macro_xy_cache and "ell" in macro_xy_cache:
                    d_xy_m = macro_xy_cache["d_xy"]
                    ell_f = macro_xy_cache["ell"].detach().float().clamp_min(1e-6)
                    sc_m = torch.maximum(d_xy_m.amax(), ell_f.amax()).clamp_min(1.0)
                    du_m = d_xy_m / sc_m
                    eu_m = (ell_f / sc_m).clamp_min(1e-20)
                    rad_m = torch.sqrt(eu_m.square() + du_m.square())
                    ratio_max = torch.finfo(torch.float32).max * (0.25 / math.sqrt(float(max(1, dim)) + 1.0))
                    c_hat_m = (du_m.square() / ((rad_m + eu_m) * eu_m).clamp_min(1e-38)).clamp_max(ratio_max).to(x_f_m.dtype)
                else:
                    ell_m = self.t1c._update_ell(x_r_m, record=rec, allow_update=False)
                    c_hat_m, d_xy_m = self.t1c._born_infeld_c_hat_detached(
                        x_f_m, x_r_m, ell_m, max_spatial=self.t1c.max_spatial, return_dist=True
                    )

            def _compute_macro_slack() -> Tuple[torch.Tensor, torch.Tensor]:
                with torch.no_grad():
                    f_1d = fake_logits.detach().reshape(b_f, -1).mean(dim=1)
                    r_1d = real_logits.detach().reshape(b_r, -1).mean(dim=1)
                    c_mid = 0.5 * (f_1d.mean() + r_1d.mean())
                    d_f_tilde = (f_1d - c_mid).clamp(-12.0, 12.0)
                    d_r_tilde = (r_1d - c_mid).clamp(-12.0, 12.0)
                    P_m = sinkhorn_slack(
                        c_hat_m,
                        d_f_tilde,
                        d_r_tilde,
                        rho=self.t1c.rho,
                        tau=self.t1c.tau,
                        eps=self.t1c.eps,
                        iters=self.t1c.iters,
                    )
                    return P_m[:b_f, b_r], P_m[b_f, :b_r]

            macro_loss = v22_zero_eigh_bipartite_deficit_macro_loss(
                x_f_m,
                x_r_m,
                c_hat_m,
                None,
                None,
                rho=self.t1c.rho,
                g_conn=g_conn_fwd,
                p_slack_fn=_compute_macro_slack,
                _d_xy=d_xy_m,
                _d_yy=d_yy_fwd,
            )
            s_th = float(getattr(rec, "_thermal_scale", 1.0)) if rec is not None else 1.0
            if s_th < 1.0 and macro_loss.requires_grad:
                macro_loss = macro_loss * s_th + macro_loss.detach() * (1.0 - s_th)
            loss_val = loss_val + (self.t1c.weight * self.macro_slack_weight) * macro_loss

        return loss_val

    def joint_g_loss(self, fake_logits: torch.Tensor, real_logits: torch.Tensor) -> torch.Tensor:
        if not fake_logits.requires_grad or not real_logits.requires_grad:
            raise ValueError("joint_g_loss requires gradients on both generator and encoder streams")
        if self.t1c.weight == 0.0:
            return super().joint_g_loss(fake_logits, real_logits)
        x_f, x_r, cond_f, cond_r, rec, _, _, _, captured = self._resolve_pair_parts(fake_logits, real_logits)
        if not captured:
            return super().joint_g_loss(fake_logits, real_logits)
        allow_ell = torch.is_grad_enabled() and not getattr(rec, "_in_protected_probe", False)
        loss_val, _ = self.t1c.joint_relativistic_loss(
            x_f,
            x_r,
            fake_logits,
            real_logits,
            record=rec,
            allow_ell_update=allow_ell,
            cond_fake=cond_f,
            cond_real=cond_r,
            return_metrics=False,
        )
        return loss_val


__all__ = [
    "HORIZON_K_MODES",
    "UnifiedV22CouplingLoss",
    "UnifiedV22GANLoss",
    "batch_ell_quantile_tensor",
    "minimax_persistence_max",
    "unified_v22_conditional_loss",
    "validate_horizon_k_controls",
]
