"""Unified-v22 Law 3.1 & Law 3.2 observation-channel and intrinsic-metric transport.

Stateless, clock-free, CUDA-deterministic, zero-`eigh`/`svd`/`pinv`/`autograd.grad`
helpers covering:
- Law 3.1: Unbiased co-observed Born-Infeld transport for zero-imputed partial/masked
  observations under independent masks ``M_1 _|_ M_2`` (eliminating ``p * E[Y]`` shrinkage).
- Law 3.1 / 3.3a: Mask-stratified fiber-conditioned transport and within-fiber
  beyond-horizon orphan rescue for complete imputed observations paired with binary
  sensor masks ``[x_complete, m]``.
- Law 3.2: Rotation-invariant (``O(d)``-equivariant) zero-`eigh` intrinsic-subspace
  decomposition via orthogonal subspace iteration + deflated Rayleigh extraction,
  paired with mode-conditioned unbiased orthogonal-residual energy transport and
  distance-contrast confidence for high-D spatial tensors.
"""
from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple, Optional, Tuple
import weakref

import numpy as np
import torch
import torch.nn.functional as F

_PHI1 = 0.6180339887498949
_PHI2 = 0.7548776662466927
_F32 = torch.float32
_F64 = torch.float64
_BOOL = torch.bool
_LONG = torch.long
_INF = float("inf")


def _smoothstep01(x: torch.Tensor | float) -> torch.Tensor | float:
    if isinstance(x, torch.Tensor):
        u = x.clamp(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)
    u_f = min(1.0, max(0.0, float(x)))
    return u_f * u_f * (3.0 - 2.0 * u_f)


def _max_scale(*tensors: torch.Tensor) -> torch.Tensor:
    peak = tensors[0].detach().abs().amax()
    for t in tensors[1:]:
        peak = torch.maximum(peak, t.detach().abs().amax())
    return torch.where(peak > 0.0, peak.clamp_min(1e-30), peak.new_ones(()))


@torch.no_grad()
def _safe_cdist(a: torch.Tensor, b: Optional[torch.Tensor] = None, *, diag_inf: bool = False) -> torch.Tensor:
    af = a.reshape(a.shape[0], -1).float()
    bf = af if b is None else b.reshape(b.shape[0], -1).float()
    if af.shape[0] == 0 or bf.shape[0] == 0:
        return af.new_empty((af.shape[0], bf.shape[0]), dtype=_F32)
    scale = _max_scale(af, bf)
    use_mm = af.shape[1] >= 16
    mode = "use_mm_for_euclid_dist_if_necessary" if use_mm else "donot_use_mm_for_euclid_dist"
    dist = torch.cdist(af / scale, bf / scale, p=2.0, compute_mode=mode) * scale
    if diag_inf and b is None:
        dist.fill_diagonal_(_INF)
    return dist


# ---------------------------------------------------------------------------
# Law 3.1: Partial / Masked Observation Detection & Co-Observed Transport
# ---------------------------------------------------------------------------


def is_strict_binary_mask(x_obs: torch.Tensor, mask: torch.Tensor) -> bool:
    """Stateless Law 3.1 predicate: binary mixed sensor mask with zero-imputation and non-binary data."""
    if (
        x_obs.shape != mask.shape
        or x_obs.ndim != 2
        or x_obs.shape[0] < 2
        or x_obs.shape[1] < 2
        or not mask.is_floating_point()
        or not x_obs.is_floating_point()
    ):
        return False
    m_det = mask.detach()
    x_det = x_obs.detach()
    is_bin = ((m_det == 0.0) | (m_det == 1.0)).all()
    m_sum = m_det.sum()
    has_mix = (m_sum > 0.5) & (m_sum < float(m_det.numel()) - 0.5)
    non_bin_x = ((x_det != 0.0) & (x_det != 1.0)).any()
    zero_ok = ((1.0 - m_det) * x_det).abs().amax() <= 1e-6
    return bool((is_bin & has_mix & non_bin_x & zero_ok).item())


def extract_masked_observation(
    x_in: torch.Tensor,
    parts: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract ``(x_obs, mask)`` for zero-imputed partial observations; return ``(None, None)`` otherwise."""
    if parts is not None and len(parts) == 2:
        x_p, m_p = parts[0], parts[1]
        if is_strict_binary_mask(x_p, m_p):
            return x_p, m_p
        return None, None
    if (parts is None or len(parts) == 1) and isinstance(x_in, torch.Tensor) and x_in.ndim == 2:
        dim = int(x_in.shape[1])
        if dim >= 4 and (dim % 2) == 0:
            half = dim // 2
            x_p, m_p = x_in[:, :half], x_in[:, half:]
            if is_strict_binary_mask(x_p, m_p):
                return x_p, m_p
    return None, None


def extract_masked_pair(
    x_f: torch.Tensor,
    parts_f: Optional[Tuple[torch.Tensor, ...]],
    x_r: torch.Tensor,
    parts_r: Optional[Tuple[torch.Tensor, ...]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Detect a matched Law 3.1 zero-imputed masked observation pair ``(xf, mf, xr, mr)``."""
    xf_obs, mf = extract_masked_observation(x_f, parts_f)
    if xf_obs is None or mf is None:
        return None
    xr_obs, mr = extract_masked_observation(x_r, parts_r)
    if xr_obs is None or mr is None or xf_obs.shape[1:] != xr_obs.shape[1:]:
        return None
    return xf_obs, mf, xr_obs, mr


def extract_complete_mask_conditioned_pair(
    x_f: torch.Tensor,
    parts_f: Optional[Tuple[torch.Tensor, ...]],
    x_r: torch.Tensor,
    parts_r: Optional[Tuple[torch.Tensor, ...]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Detect a complete data pair concatenated with discrete binary sensor masks ``[x_complete, m]``.

    Distinct from zero-imputed observations: ``x_data`` has non-zero entries on ``(1 - m)``
    (imputed/complete vectors), ``m`` is a mixed binary sensor mask, and fake/real batches
    share discrete mask patterns so conditional matching ``P(X_mis | X_obs, M=m)`` is well-posed.
    """
    if (parts_f is not None and len(parts_f) != 1) or (parts_r is not None and len(parts_r) != 1):
        return None
    if (
        not isinstance(x_f, torch.Tensor)
        or not isinstance(x_r, torch.Tensor)
        or x_f.ndim != 2
        or x_r.ndim != 2
        or x_f.shape[1] != x_r.shape[1]
        or x_f.shape[0] < 4
        or x_r.shape[0] < 4
    ):
        return None
    dim = int(x_f.shape[1])
    if dim < 4 or (dim % 2) != 0:
        return None
    half = dim // 2
    xf_d, mf = x_f[:, :half], x_f[:, half:]
    xr_d, mr = x_r[:, :half], x_r[:, half:]
    if not (mf.is_floating_point() and mr.is_floating_point() and xf_d.is_floating_point() and xr_d.is_floating_point()):
        return None
    with torch.no_grad():
        mf_det = mf.detach()
        mr_det = mr.detach()
        xf_det = xf_d.detach()
        xr_det = xr_d.detach()
        bin_f = ((mf_det == 0.0) | (mf_det == 1.0)).all()
        bin_r = ((mr_det == 0.0) | (mr_det == 1.0)).all()
        mf_sum = mf_det.sum()
        mr_sum = mr_det.sum()
        mix_f = (mf_sum > 0.5) & (mf_sum < float(mf_det.numel()) - 0.5)
        mix_r = (mr_sum > 0.5) & (mr_sum < float(mr_det.numel()) - 0.5)
        non_bin_f = ((xf_det != 0.0) & (xf_det != 1.0)).any()
        non_bin_r = ((xr_det != 0.0) & (xr_det != 1.0)).any()
        # Must NOT be zero-imputed (those belong to extract_masked_pair).
        complete_f = ((1.0 - mf_det) * xf_det).abs().amax() > 1e-4
        complete_r = ((1.0 - mr_det) * xr_det).abs().amax() > 1e-4
        if not bool((bin_f & bin_r & mix_f & mix_r & non_bin_f & non_bin_r & complete_f & complete_r).item()):
            return None
        same_pat = (mf_det.unsqueeze(1) == mr_det.unsqueeze(0)).all(dim=-1)
        overlap_ok = same_pat.any(dim=1).float().mean() >= 0.50
        if not bool(overlap_ok.item()):
            return None
    return xf_d, xr_d, mf.detach(), mr.detach()


def extract_masked_or_complete_pair(
    x_f: torch.Tensor,
    parts_f: Optional[Tuple[torch.Tensor, ...]],
    x_r: torch.Tensor,
    parts_r: Optional[Tuple[torch.Tensor, ...]],
    *,
    allow_complete: bool = True,
    record: Any = None,
) -> Tuple[
    Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
]:
    """Single-sync joint detection of Law 3.1 zero-imputed masked vs complete mask-conditioned pairs."""
    if (
        (parts_f is None or len(parts_f) == 1)
        and (parts_r is None or len(parts_r) == 1)
        and isinstance(x_f, torch.Tensor)
        and isinstance(x_r, torch.Tensor)
        and x_f.ndim == 2
        and x_r.ndim == 2
        and x_f.shape[1] == x_r.shape[1]
        and x_f.shape[1] >= 4
        and (int(x_f.shape[1]) % 2) == 0
        and x_f.shape[0] >= 2
        and x_r.shape[0] >= 2
        and x_f.is_floating_point()
        and x_r.is_floating_point()
    ):
        half = int(x_f.shape[1]) // 2
        xf_d, mf = x_f[:, :half], x_f[:, half:]
        xr_d, mr = x_r[:, :half], x_r[:, half:]
        with torch.no_grad():
            mr_det = mr.detach()
            is_bin_r: Optional[bool] = None
            ver_r = int(getattr(x_r, "_version", 0))
            shape_r = tuple(x_r.shape)
            if record is not None:
                cached = getattr(record, "_v22_y_mask_bin_cache", None)
                if cached is not None:
                    ref_r, c_ver, c_shape, c_bin = cached
                    if ref_r() is x_r and c_ver == ver_r and c_shape == shape_r:
                        is_bin_r = bool(c_bin)
            if is_bin_r is None:
                is_bin_r = bool(((mr_det == 0.0) | (mr_det == 1.0)).all().item())
                if record is not None:
                    try:
                        ref_new = weakref.ref(x_r)
                    except TypeError:
                        record._v22_y_mask_bin_cache = None
                    else:
                        record._v22_y_mask_bin_cache = (ref_new, ver_r, shape_r, is_bin_r)
            if not is_bin_r:
                return None, None
            mf_det = mf.detach()
            xf_det, xr_det = xf_d.detach(), xr_d.detach()
            bin_f = ((mf_det == 0.0) | (mf_det == 1.0)).all()
            mf_sum = mf_det.sum()
            mr_sum = mr_det.sum()
            mix_f = (mf_sum > 0.5) & (mf_sum < float(mf_det.numel()) - 0.5)
            mix_r = (mr_sum > 0.5) & (mr_sum < float(mr_det.numel()) - 0.5)
            non_bin_f = ((xf_det != 0.0) & (xf_det != 1.0)).any()
            non_bin_r = ((xr_det != 0.0) & (xr_det != 1.0)).any()
            base_ok = bin_f & mix_f & mix_r & non_bin_f & non_bin_r
            res_f = ((1.0 - mf_det) * xf_det).abs().amax()
            res_r = ((1.0 - mr_det) * xr_det).abs().amax()
            masked_ok = base_ok & (res_f <= 1e-6) & (res_r <= 1e-6)
            can_complete = bool(allow_complete and x_f.shape[0] >= 4 and x_r.shape[0] >= 4)
            complete_ok = base_ok & (res_f > 1e-4) & (res_r > 1e-4) if can_complete else masked_ok.new_zeros(())
            m_flag, c_flag = torch.stack((masked_ok.to(dtype=torch.int8), complete_ok.to(dtype=torch.int8))).tolist()
            if m_flag:
                return (xf_d, mf, xr_d, mr), None
            if c_flag:
                same_pat = (mf_det.unsqueeze(1) == mr_det.unsqueeze(0)).all(dim=-1)
                if bool((same_pat.any(dim=1).float().mean() >= 0.50).item()):
                    return None, (xf_d, xr_d, mf_det, mr_det)
        return None, None

    masked = extract_masked_pair(x_f, parts_f, x_r, parts_r)
    if masked is not None:
        return masked, None
    complete = extract_complete_mask_conditioned_pair(x_f, parts_f, x_r, parts_r) if allow_complete else None
    return None, complete


def co_observed_sq_dist(
    x_a: torch.Tensor,
    m_a: torch.Tensor,
    x_b: torch.Tensor,
    m_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unbiased co-observed intersection squared distance under independent masks ``M_1 _|_ M_2``."""
    xa_f = x_a.reshape(x_a.shape[0], -1).float()
    xb_f = x_b.reshape(x_b.shape[0], -1).float()
    ma = (m_a.reshape(x_a.shape[0], -1).detach() > 0.5).to(_F32)
    mb = (m_b.reshape(x_b.shape[0], -1).detach() > 0.5).to(_F32)
    dim = max(1, int(xa_f.shape[1]))
    xa_c = torch.where(ma > 0.5, xa_f, 0.0)
    xb_c = torch.where(mb > 0.5, xb_f, 0.0)
    scale = _max_scale(xa_c, xb_c)
    xu = (xa_c / scale).double()
    yu = (xb_c / scale).double()
    ma64 = ma.double()
    mb64 = mb.double()
    counts = (ma64 @ mb64.T).float()
    raw = ((xu.square() @ mb64.T) + (ma64 @ yu.square().T) - 2.0 * (xu @ yu.T)).float()
    sq_u = raw + (raw.detach().clamp_min(0.0) - raw.detach())
    valid = counts >= 0.5
    inv_frac = float(dim) / counts.clamp_min(1.0)
    return sq_u * inv_frac, scale, valid


def co_observed_cdist(
    x_a: torch.Tensor,
    m_a: torch.Tensor,
    x_b: Optional[torch.Tensor] = None,
    m_b: Optional[torch.Tensor] = None,
    *,
    diag_inf: bool = False,
) -> torch.Tensor:
    """Unbiased pairwise Euclidean distance on co-observed sensor coordinates."""
    same = x_b is None
    xb = x_a if same else x_b
    mb = m_a if same else m_b
    assert xb is not None and mb is not None
    sq_u, scale, valid = co_observed_sq_dist(x_a, m_a, xb, mb)
    sq_safe = torch.where(valid, sq_u.clamp_min(1e-30 if sq_u.requires_grad else 0.0), 1.0)
    dist = torch.where(valid, torch.sqrt(sq_safe) * scale, _INF)
    if diag_inf and same:
        eye = torch.eye(dist.shape[0], device=dist.device, dtype=_BOOL)
        return dist.masked_fill(eye, _INF) if dist.requires_grad else dist.fill_diagonal_(_INF)
    return dist


def co_observed_born_infeld_cost(
    x_f: torch.Tensor,
    m_f: torch.Tensor,
    x_r: torch.Tensor,
    m_r: torch.Tensor,
    ell: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cancellation-free Born-Infeld cost on co-observed intersection coordinates."""
    sq_u, scale, valid = co_observed_sq_dist(x_f, m_f, x_r, m_r)
    ell_raw = (
        ell.detach().to(x_f.device, _F32)
        if isinstance(ell, torch.Tensor)
        else x_f.new_full((), float(ell), dtype=_F32)
    )
    ell_t = torch.where(ell_raw.isfinite() & (ell_raw > 0.0), ell_raw, 1e-3)
    scale_all = torch.maximum(scale, ell_t).clamp_min(1e-30)
    ratio = scale / scale_all
    sq_safe = torch.where(valid, sq_u * (ratio * ratio), 0.0)
    eu = (ell_t / scale_all).clamp(1e-7, 1.0)
    rad = torch.sqrt(eu.square() + sq_safe)
    cost_u = (rad - eu) + (sq_safe / (rad + eu).clamp_min(1e-30) - (rad - eu)).detach()
    cost = torch.where(valid, cost_u * scale_all, 0.0).to(x_f.dtype)
    c_hat = torch.where(valid, cost_u.detach() / eu.clamp_min(1e-30), 1e6).to(_F32)
    return cost, c_hat, valid


@torch.no_grad()
def _masked_scale_norm(
    xf: torch.Tensor,
    mf: torch.Tensor,
    yr: torch.Tensor,
    mr: torch.Tensor,
    ell: torch.Tensor,
) -> torch.Tensor:
    mr_sum = mr.sum(0).clamp_min(1.0)
    y_mean = (yr.float() * mr).sum(0) / mr_sum
    rad_y = (((yr.float() - y_mean) * mr).square().sum() / mr.sum().clamp_min(1.0) * float(yr.shape[1])).sqrt()
    mf_sum = mf.sum(0).clamp_min(1.0)
    x_mean = (xf.detach().float() * mf).sum(0) / mf_sum
    rad_x = (((xf.detach().float() - x_mean) * mf).square().sum() / mf.sum().clamp_min(1.0) * float(xf.shape[1])).sqrt()
    scale = rad_y.maximum(0.25 * rad_x).maximum((x_mean - y_mean).norm()).maximum(ell.float())
    return torch.where(scale.isfinite() & (scale > 0.0), scale.clamp_min(1e-30), scale.new_ones(())).to(xf.dtype)


@torch.no_grad()
def _high_overlap_thresholds(
    mf: torch.Tensor,
    mr: torch.Tensor,
    *,
    min_frac: float = 0.18,
    min_nbrs: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric high-overlap stratification thresholds ``(k_f, k_r, c_xy, c_xx, c_rr)``.

    For each row, selects the highest sensor-overlap count retaining at least
    ``max(min_nbrs, round(min_frac * B_r))`` neighbors. Automatically recovers exact
    within-stratum matching on repeated discrete masks and strictly over-determined
    high-overlap co-observed pairs on combinatorial independent masks, while keeping
    ``P_xy`` and ``P_xx`` graph-symmetric at equilibrium ``q = p``.
    """
    b_r = int(mr.shape[0])
    c_xy = mf @ mr.T
    c_xx = mf @ mf.T
    c_rr = mr @ mr.T
    k_nbr = min(b_r, max(int(min_nbrs), int(round(float(min_frac) * float(b_r)))))
    k_f = torch.topk(c_xy, k=k_nbr, dim=1, largest=True).values[:, -1].clamp_min(1.0)
    k_r = torch.topk(c_rr, k=k_nbr, dim=1, largest=True).values[:, -1].clamp_min(1.0)
    return k_f, k_r, c_xy, c_xx, c_rr


@torch.no_grad()
def _update_masked_ell(
    t1c: Any,
    yr: torch.Tensor,
    mr: torch.Tensor,
    *,
    record: Any = None,
    allow_update: bool = True,
    pair_rr: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Update EMA horizon ``ell`` using reliable high-overlap co-observed real NN distances."""
    b_r = yr.shape[0]
    ell_cur_f32, init_cur = t1c._get_ell_tensor(yr.device, record)
    if b_r <= 1:
        return ell_cur_f32.clamp_min(1e-6).to(dtype=yr.dtype)
    d_yy = co_observed_cdist(yr, mr, yr, mr, diag_inf=True)
    if pair_rr is not None:
        eye_r = torch.eye(b_r, device=yr.device, dtype=_BOOL)
        rel_rr = pair_rr & (~eye_r) & torch.isfinite(d_yy)
        d_use = d_yy.masked_fill(~rel_rr, _INF) if bool(rel_rr.any(dim=1).float().mean() >= 0.5) else d_yy
    else:
        counts = (mr @ mr.T).fill_diagonal_(0.0)
        d_use = d_yy.masked_fill(counts < 1.5, _INF) if bool((counts >= 1.5).any(dim=1).float().mean() >= 0.5) else d_yy
    nn_d = d_use.amin(dim=1)
    fin = torch.isfinite(nn_d)
    if not bool(fin.any()):
        nn_d = d_yy.amin(dim=1)
        fin = torch.isfinite(nn_d)
        d_use = d_yy
    if not bool(fin.any()):
        return ell_cur_f32.clamp_min(1e-6).to(dtype=yr.dtype)
    nn_fin = nn_d[fin]
    d_fin = d_use[torch.isfinite(d_use)]
    d_max = d_fin.amax() if d_fin.numel() > 0 else nn_fin.amax()
    med_all = torch.median(d_fin) if d_fin.numel() > 0 else d_max
    thresh = 1e-5 * d_max
    q_raw = torch.quantile(nn_fin, t1c.nn_quantile)
    pos_mask = torch.isfinite(d_use) & (d_use > thresh)
    pos_min = torch.where(pos_mask, d_use, _INF).amin()
    tie_base = torch.where(torch.isfinite(pos_min), 0.15 * pos_min, 0.05 * d_max)
    q_f32 = torch.where(q_raw <= thresh, tie_base, q_raw)
    # Scale-invariant floor preventing low-overlap masked coincidences from collapsing ell.
    q_f32 = torch.maximum(q_f32, 0.05 * med_all).clamp_min(1e-6)
    if not allow_update:
        return (ell_cur_f32 if init_cur else q_f32).clamp_min(1e-6).to(dtype=yr.dtype)
    new_ell = q_f32 if not init_cur else ((1.0 - t1c.beta_ell) * ell_cur_f32 + t1c.beta_ell * q_f32)
    t1c._set_ell_tensor(new_ell, record)
    return new_ell.clamp_min(1e-6).to(dtype=yr.dtype)


def _co_observed_mean_cov(
    x: torch.Tensor,
    m: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unbiased per-coordinate mean and pairwise co-observed covariance ``(mu, cov, n1, n2)``."""
    xf = torch.where(m > 0.5, x.float(), 0.0)
    n1 = m.sum(dim=0)
    mu = xf.sum(dim=0) / n1.clamp_min(1.0)
    xc = torch.where(m > 0.5, xf - mu.unsqueeze(0), 0.0)
    n2 = m.T @ m
    cov = (xc.T @ xc) / (n2 - 1.0).clamp_min(1.0)
    return mu, cov, n1, n2


def _co_observed_moment_ustat_loss(
    xf: torch.Tensor,
    mf: torch.Tensor,
    yr: torch.Tensor,
    mr: torch.Tensor,
    med_r: torch.Tensor,
) -> torch.Tensor:
    """Split-half unbiased U-statistic co-observed mean & covariance discrepancy in physical units.

    Uses detached Charbonnier norm denominators so the expected gradient vanishes identically
    at ``(mu_x, Sigma_x) = (mu_y, Sigma_y)`` (zero finite-sample or independent-mask shrinkage
    bias) while maintaining an O(1) physical-distance restoring stiffness on off-plane residuals
    all the way down to small off-plane RMS.
    """
    b_f = int(xf.shape[0])
    dim = int(xf.shape[1])
    if b_f < 8 or dim > 256:
        return xf[:0].sum()
    half = b_f // 2
    x1, m1 = xf[:half], mf[:half]
    x2, m2 = xf[half : 2 * half], mf[half : 2 * half]
    mu1, cov1, n1_1, n2_1 = _co_observed_mean_cov(x1, m1)
    mu2, cov2, n1_2, n2_2 = _co_observed_mean_cov(x2, m2)
    with torch.no_grad():
        mu_y, cov_y, n1_y, n2_y = _co_observed_mean_cov(yr, mr)
        val_1 = (n1_1 >= 2.0) & (n1_2 >= 2.0) & (n1_y >= 2.0)
        val_2 = (n2_1 >= 3.0) & (n2_2 >= 3.0) & (n2_y >= 3.0)
        v1_f = val_1.float()
        v2_f = val_2.float()
        tr_y = (
            torch.where(val_1, cov_y.diagonal().clamp_min(0.0), cov_y.new_zeros(())).sum()
            .maximum(med_r.detach().float().square() * 0.25)
            .clamp_min(1e-6)
        )
        rms_y = tr_y.sqrt()
        # Smooth, noise-immune scale normalization: quadratic near 0 (zero equilibrium jitter),
        # linear for large initial errors (prevents early off-plane explosion without overfitting noise).
        denom_mu = (torch.hypot((0.5 * (mu1.detach() + mu2.detach()) - mu_y).norm(), 0.35 * rms_y)).clamp_min(1e-6)
        denom_cov = (torch.hypot((0.5 * (cov1.detach() + cov2.detach()) - cov_y).norm(), 0.35 * tr_y) * rms_y).clamp_min(1e-6)

    loss_m = xf[:0].sum().float()
    if bool(val_1.any()):
        dm1 = v1_f * (mu1 - mu_y)
        dm2 = v1_f * (mu2 - mu_y)
        loss_m = loss_m + (dm1 * dm2).sum() / denom_mu
    if bool(val_2.any()):
        dc1 = v2_f * (cov1 - cov_y)
        dc2 = v2_f * (cov2 - cov_y)
        loss_m = loss_m + (dc1 * dc2).sum() / denom_cov
    return loss_m.to(xf.dtype)


@torch.no_grad()
def _sinkhorn_slack_weighted(
    t1c: Any,
    c_hat: torch.Tensor,
    d_row: torch.Tensor,
    d_col: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    *,
    pair_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stratum-balanced Sinkhorn-slack with un-attenuated Born-Infeld barrier for sparse mask strata."""
    b_r, b_c = c_hat.shape
    eps = max(float(t1c.eps), 1e-6)
    c_clamp = c_hat.float().clamp(0.0, float(t1c.c_max))
    L = c_hat.new_zeros((b_r + 1, b_c + 1), dtype=_F32)
    active = -c_clamp / eps
    if pair_mask is not None:
        active = active.masked_fill(~pair_mask, -1e9)
    L[:b_r, :b_c] = active
    L[:b_r, b_c] = (-float(t1c.rho) + float(t1c.tau) * d_row.float()) / eps
    L[b_r, :b_c] = (-float(t1c.rho) - float(t1c.tau) * d_col.float()) / eps

    log_row = torch.cat([log_a.float(), L.new_zeros((1,))])
    log_col = torch.cat([log_b.float(), L.new_zeros((1,))])

    u = torch.zeros_like(log_row)
    v = torch.zeros_like(log_col)
    for _ in range(int(t1c.iters)):
        v = log_col - torch.logsumexp(L + u.unsqueeze(1), dim=0)
        u = log_row - torch.logsumexp(L + v.unsqueeze(0), dim=1)
    return torch.exp(L + u.unsqueeze(1) + v.unsqueeze(0)).to(c_hat.dtype)


def masked_observation_transport_loss(
    t1c: Any,
    xf_obs: torch.Tensor,
    mf: torch.Tensor,
    xr_obs: torch.Tensor,
    mr: torch.Tensor,
    d_fake: torch.Tensor,
    d_real: torch.Tensor,
    *,
    record: Any = None,
    allow_ell_update: bool = True,
) -> torch.Tensor:
    """Law 3.1 exact-stratum / high-overlap co-observed Born-Infeld OT + unbiased moments + full critic.

    When discrete/repeated sensor masks provide exact-mask strata (preserving full overdetermined
    observation geometry on every pair), matches within each mask stratum using stratum-balanced
    column marginals so finite-batch stratum count fluctuations ``n_f(s) != n_r(s)`` introduce
    zero artificial slack and preserve exact Feydy zero-bias equilibrium. On combinatorial
    independent masks without repeated strata, seamlessly falls back to symmetric high-overlap
    filtering ``c_ij >= max(k_i, k_j)``. Pairs this with split-half unbiased co-observed
    mean/covariance U-statistics, a vanishing ``s_f^2``-gated macro stranded pull, and full
    relativistic critic slack coupling.
    """
    if t1c.weight == 0.0:
        return xf_obs[:0].sum()
    b_f = int(xf_obs.shape[0])
    b_r = int(xr_obs.shape[0])
    grad_enabled = torch.is_grad_enabled()
    in_probe = bool(getattr(record, "_in_protected_probe", False)) if record is not None else False
    can_mutate = bool(allow_ell_update and grad_enabled and not in_probe)

    xf = xf_obs.reshape(b_f, -1)
    mf_f = (mf.detach().reshape(b_f, -1) > 0.5).to(_F32)
    yr = xr_obs.detach().reshape(b_r, -1)
    mr_f = (mr.detach().reshape(b_r, -1) > 0.5).to(_F32)

    with torch.no_grad():
        c_xy = mf_f @ mr_f.T
        c_xx = mf_f @ mf_f.T
        c_rr = mr_f @ mr_f.T
        val_xy = c_xy >= 0.5
        val_xx = c_xx >= 0.5
        val_rr = c_rr >= 0.5
        eye_f = torch.eye(b_f, dtype=_BOOL, device=xf.device)
        eye_r = torch.eye(b_r, dtype=_BOOL, device=xf.device)
        sf = mf_f.sum(dim=1, keepdim=True)
        sr = mr_f.sum(dim=1, keepdim=True)
        exact_xy = (c_xy >= (sf - 0.5)) & (c_xy >= (sr.T - 0.5)) & val_xy
        exact_xx = (c_xx >= (sf - 0.5)) & (c_xx >= (sf.T - 0.5)) & val_xx
        exact_rr = (c_rr >= (sr - 0.5)) & (c_rr >= (sr.T - 0.5)) & val_rr
        use_exact = bool((exact_xy.sum(dim=1) >= 2).float().mean().item() >= 0.50)
        if use_exact:
            pair_xy = exact_xy
            pair_xx = exact_xx
            pair_rr = exact_rr
            no_xy = ~pair_xy.any(dim=1)
            if bool(no_xy.any()):
                max_ov = c_xy.amax(dim=1, keepdim=True).clamp_min(1.0)
                pair_xy = torch.where(no_xy.unsqueeze(1), (c_xy >= (max_ov - 0.5)) & val_xy, pair_xy)
            no_xx = ~(pair_xx & (~eye_f)).any(dim=1)
            if bool(no_xx.any()):
                max_ov_xx = c_xx.masked_fill(eye_f, 0.0).amax(dim=1, keepdim=True).clamp_min(1.0)
                fb_xx = (c_xx >= (max_ov_xx - 0.5)) & val_xx
                pair_xx = torch.where(no_xx.unsqueeze(1) | no_xx.unsqueeze(0), fb_xx, pair_xx)
            pair_xx = pair_xx | eye_f
            # Stratum-matched column marginals so n_f(s) != n_r(s) causes zero artificial slack.
            a_w = xf.new_full((b_f,), 1.0 / float(b_f), dtype=_F32)
            row_deg = pair_xy.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            b_w = ((a_w.unsqueeze(1) / row_deg) * pair_xy.float()).sum(dim=0).clamp_min(1e-12)
            b_w = b_w / b_w.sum().clamp_min(1e-12)
            log_a = torch.log(a_w.clamp_min(1e-12))
            log_b = torch.log(b_w)
        else:
            k_f, k_r, c_xy, c_xx, c_rr = _high_overlap_thresholds(mf_f, mr_f)
            pair_xy = (c_xy >= (torch.maximum(k_f.unsqueeze(1), k_r.unsqueeze(0)) - 0.5)) & val_xy
            pair_xx = (c_xx >= (torch.maximum(k_f.unsqueeze(1), k_f.unsqueeze(0)) - 0.5)) & val_xx
            pair_rr = (c_rr >= (torch.maximum(k_r.unsqueeze(1), k_r.unsqueeze(0)) - 0.5)) & val_rr
            no_xy = ~pair_xy.any(dim=1)
            if bool(no_xy.any()):
                pair_xy = torch.where(no_xy.unsqueeze(1), val_xy, pair_xy)
            no_xx = ~(pair_xx & (~eye_f)).any(dim=1)
            if bool(no_xx.any()):
                pair_xx = torch.where(no_xx.unsqueeze(1) | no_xx.unsqueeze(0), val_xx, pair_xx)
            pair_xx = pair_xx | eye_f
            log_a = xf.new_full((b_f,), -math.log(float(b_f)), dtype=_F32)
            log_b = xf.new_full((b_r,), -math.log(float(b_r)), dtype=_F32)

    ell = _update_masked_ell(t1c, yr, mr_f, record=record, allow_update=can_mutate, pair_rr=pair_rr)
    d_fake_tilde, d_real_tilde = t1c._centered_log_odds(d_fake, d_real, ell=ell, detach_real=True)

    # Decoupled transport-vs-force Born-Infeld horizon: Sinkhorn matching uses ell so whole
    # modes stay coupled across sparse co-observed neighbors, while the differentiable force
    # uses 0.35 * ell so restoring stiffness remains linear down to small off-plane residuals.
    _, c_hat_xy, _ = co_observed_born_infeld_cost(xf.detach(), mf_f, yr, mr_f, ell)
    _, c_hat_xx, _ = co_observed_born_infeld_cost(xf.detach(), mf_f, xf.detach(), mf_f, ell)
    ell_cost = (0.35 * ell).clamp_min(1e-5)
    cost_xy, _, _ = co_observed_born_infeld_cost(xf, mf_f, yr, mr_f, ell_cost)
    cost_xx, _, _ = co_observed_born_infeld_cost(xf, mf_f, xf, mf_f, ell_cost)
    with torch.no_grad():
        if use_exact:
            P_xy = _sinkhorn_slack_weighted(
                t1c, c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), log_a, log_b, pair_mask=pair_xy
            )
        else:
            P_xy = t1c._sinkhorn_slack(
                c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), hollow=False, pair_mask=pair_xy
            )
        zeros_f = d_fake_tilde.new_zeros(b_f)
        P_xx = t1c._sinkhorn_slack(c_hat_xx, zeros_f, zeros_f, hollow=False, pair_mask=pair_xx)
        P_xy_act = P_xy[:b_f, :b_r]
        P_xy_rslack = P_xy[:b_f, b_r]
        t1c.last_p_xy_slack = P_xy_rslack.detach()
        P_xx_act = P_xx[:b_f, :b_f].clone()
        P_xx_act.fill_diagonal_(0.0)
        a_f = (float(b_f) * P_xy_act.sum(dim=1)).clamp(0.0, 1.0)
        P_xx_eff = P_xx_act * torch.sqrt(a_f.unsqueeze(1) * a_f.unsqueeze(0))
        s_f = (float(b_f) * P_xy_rslack).clamp(0.0, 1.0)
        p_slack_eff = P_xy_rslack * (1.0 + t1c.slack_gain * s_f) if t1c.slack_gain > 0.0 else P_xy_rslack

        d_rr_co = co_observed_cdist(yr, mr_f, yr, mr_f, diag_inf=True)
        d_rr_rel = d_rr_co.masked_fill(~(pair_rr & (~eye_r)), _INF)
        fin_rr = torch.isfinite(d_rr_rel)
        if not bool(fin_rr.any()):
            fin_rr = torch.isfinite(d_rr_co)
            d_rr_rel = d_rr_co
        med_r = (
            torch.median(d_rr_rel[fin_rr]).clamp_min(ell.detach().float().clamp_min(1e-4))
            if bool(fin_rr.any())
            else _masked_scale_norm(xf, mf_f, yr, mr_f, ell).float().clamp_min(1e-4)
        )

    coord = (P_xy_act * cost_xy).sum() - 0.5 * (P_xx_eff * cost_xx).sum()
    c_mom = _co_observed_moment_ustat_loss(xf, mf_f, yr, mr_f, med_r)

    # Vanishing s_f^2-gated balanced stratum/high-overlap macro pull for stranded particles beyond horizon.
    c_strand = xf[:0].sum()
    if float(s_f.mean().item()) > 0.05 and bool(pair_xy.any(dim=1).all().item()):
        ell_m = (0.25 * med_r).clamp_min(1e-4)
        cost_m, c_hat_m, _ = co_observed_born_infeld_cost(xf, mf_f, yr, mr_f, ell_m)
        with torch.no_grad():
            log_k = (-c_hat_m / 0.25).masked_fill(~pair_xy, -1e9)
            plan_m = _log_sinkhorn_balanced(log_k, log_a, log_b, iters=8)
            w_s = (s_f * s_f).unsqueeze(1).to(cost_m.dtype)
        c_strand = (w_s * plan_m.to(cost_m.dtype) * cost_m).sum()

    # Keep the unbiased full-spark masked critic ALWAYS active at full strength (never
    # suppressed to 0.03*tau when P_xy activates), regularized by scale-invariant high-overlap
    # co-observed Born-Infeld OT and smooth unbiased split-half co-observed moments.
    med_scale = med_r.detach().clamp_min(1e-4).to(xf.dtype)
    if b_f == b_r:
        rel_pair = F.softplus(d_real_tilde - d_fake_tilde).mean()
    else:
        rel_pair = F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1)).mean()
    ns_fake = F.softplus(-d_fake_tilde).mean()
    c_ot = 0.5 * ns_fake + 0.5 * rel_pair
    if t1c.tau > 0.0:
        c_ot = c_ot + (0.25 * t1c.tau) * (-(p_slack_eff * d_fake_tilde).sum())

    c_trans = (1.25 * (coord + c_strand) + 0.45 * c_mom) / med_scale
    total = c_trans + c_ot
    if record is not None:
        s_therm = float(getattr(record, "_thermal_scale", 1.0))
        if s_therm < 1.0 and total.requires_grad:
            if getattr(d_fake, "_t1c_thermally_scaled", False):
                total = (c_trans * s_therm + c_trans.detach() * (1.0 - s_therm)) + c_ot
            else:
                total = total * s_therm + total.detach() * (1.0 - s_therm)
    return t1c.weight * total


# ---------------------------------------------------------------------------
# Law 3.1 / 3.3a: Mask-Stratified Fiber-Conditioned Imputer Transport
# ---------------------------------------------------------------------------


@torch.no_grad()
def _log_sinkhorn_balanced(
    log_k: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    iters: int = 10,
) -> torch.Tensor:
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    for _ in range(max(1, int(iters))):
        lse_c = torch.logsumexp(log_k + u.unsqueeze(1), dim=0)
        v = log_b - torch.where(torch.isfinite(lse_c), lse_c, -60.0)
        lse_r = torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
        u = log_a - torch.where(torch.isfinite(lse_r), lse_r, -60.0)
    return torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))


def _born_infeld_sq_cost(
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    ell: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Born-Infeld pairwise cost on flat ``[B, D]`` tensors."""
    xa = x_a.float()
    xb = x_b.float()
    ell_f = ell.detach().float().clamp_min(1e-6)
    sc = _max_scale(xa, xb, ell_f)
    xu = xa / sc
    yu = xb / sc
    eu = (ell_f / sc).clamp(1e-7, 1.0)
    raw = xu.square().sum(dim=-1, keepdim=True) + yu.square().sum(dim=-1).unsqueeze(0) - 2.0 * (xu @ yu.T)
    sq = raw + (raw.detach().clamp_min(0.0) - raw.detach())
    rad = torch.sqrt(eu.square() + sq)
    cost_u = (rad - eu) + (sq / (rad + eu).clamp_min(1e-30) - (rad - eu)).detach()
    return (cost_u * sc).to(x_a.dtype), (cost_u.detach() / eu.clamp_min(1e-30)).to(_F32)


def _born_infeld_aligned_cost(x_a: torch.Tensor, x_b: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    xa = x_a.float()
    xb = x_b.float()
    ell_f = ell.detach().float().clamp_min(1e-6)
    sc = _max_scale(xa, xb, ell_f)
    eu = (ell_f / sc).clamp(1e-7, 1.0)
    sq = ((xa - xb) / sc).square().sum(dim=-1)
    rad = torch.sqrt(eu.square() + sq)
    cost_u = (rad - eu) + (sq / (rad + eu).clamp_min(1e-30) - (rad - eu)).detach()
    return (cost_u * sc).to(x_a.dtype)


def mask_conditioned_fiber_transport_loss(
    t1c: Any,
    xf_data: torch.Tensor,
    xr_data: torch.Tensor,
    mf: torch.Tensor,
    mr: torch.Tensor,
    d_fake: torch.Tensor,
    d_real: torch.Tensor,
    *,
    record: Any = None,
    allow_ell_update: bool = True,
    macro_slack_weight: float = 1.0,
) -> torch.Tensor:
    """Mask-stratified fiber-conditioned Born-Infeld OT + within-fiber orphan rescue.

    Given complete vectors paired with discrete binary sensor masks ``(x, m)``, matches the
    conditional law ``P(X_mis | X_obs = m * x, M = m)`` by restricting transport to matching
    mask strata ``m_i == m_j``, weighting observed-fiber alignment ``m * (x_i - y_j)`` tightly
    in both ``P_xy`` and ``P_xx``, and rescuing beyond-horizon orphaned branches strictly
    within the same ``(m, x_obs)`` fiber.
    """
    if t1c.weight == 0.0:
        return xf_data[:0].sum()
    b_f = int(xf_data.shape[0])
    b_r = int(xr_data.shape[0])
    grad_enabled = torch.is_grad_enabled()
    in_probe = bool(getattr(record, "_in_protected_probe", False)) if record is not None else False
    can_mutate = bool(allow_ell_update and grad_enabled and not in_probe)

    xf = xf_data.reshape(b_f, -1)
    yr = xr_data.detach().reshape(b_r, -1)
    mf_f = (mf.detach().reshape(b_f, -1) > 0.5).to(_F32)
    mr_f = (mr.detach().reshape(b_r, -1) > 0.5).to(_F32)

    ell = t1c._update_ell(yr, record=record, allow_update=can_mutate)
    d_fake_tilde, d_real_tilde = t1c._centered_log_odds(d_fake, d_real, ell=ell, detach_real=True)

    with torch.no_grad():
        same_m_xy = (mf_f.unsqueeze(1) == mr_f.unsqueeze(0)).all(dim=-1)
        same_m_xx = (mf_f.unsqueeze(1) == mf_f.unsqueeze(0)).all(dim=-1)
        obs_f = xf.detach().float() * mf_f
        obs_r = yr.float() * mr_f
        mis_f = xf.detach().float() * (1.0 - mf_f)
        mis_r = yr.float() * (1.0 - mr_f)
        d_obs_xy = _safe_cdist(obs_f, obs_r)
        d_obs_xx = _safe_cdist(obs_f, obs_f)
        d_mis_xy = _safe_cdist(mis_f, mis_r)
        d_mis_xx = _safe_cdist(mis_f, mis_f)
        ell_f = ell.detach().float().clamp_min(1e-4)
        # Observed coordinates define the conditioning fiber (m, x_obs): tighten observed scale
        # so cross-fiber pairs (different x_obs) never couple, while missing coordinates use ell.
        ell_obs = (0.65 * ell_f).clamp_min(1e-4)
        c_obs_xy = (torch.sqrt(ell_obs.square() + d_obs_xy.square()) - ell_obs) / ell_obs
        c_obs_xx = (torch.sqrt(ell_obs.square() + d_obs_xx.square()) - ell_obs) / ell_obs
        c_mis_xy = (torch.sqrt(ell_f.square() + d_mis_xy.square()) - ell_f) / ell_f
        c_mis_xx = (torch.sqrt(ell_f.square() + d_mis_xx.square()) - ell_f) / ell_f
        c_hat_xy = (2.5 * c_obs_xy + c_mis_xy).to(_F32)
        c_hat_xx = (2.5 * c_obs_xx + c_mis_xx).to(_F32)

        P_xy = t1c._sinkhorn_slack(
            c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), hollow=False, pair_mask=same_m_xy
        )
        zeros_f = d_fake_tilde.new_zeros(b_f)
        P_xx = t1c._sinkhorn_slack(c_hat_xx, zeros_f, zeros_f, hollow=False, pair_mask=same_m_xx)
        P_xy_act = P_xy[:b_f, :b_r]
        P_xy_rslack = P_xy[:b_f, b_r]
        P_xy_cslack = P_xy[b_f, :b_r]
        t1c.last_p_xy_slack = P_xy_rslack.detach()
        P_xx_act = P_xx[:b_f, :b_f].clone()
        P_xx_act.fill_diagonal_(0.0)
        a_f = (float(b_f) * P_xy_act.sum(dim=1)).clamp(0.0, 1.0)
        P_xx_eff = P_xx_act * torch.sqrt(a_f.unsqueeze(1) * a_f.unsqueeze(0))
        s_f = (float(b_f) * P_xy_rslack).clamp(0.0, 1.0)
        p_slack_eff = P_xy_rslack * (1.0 + t1c.slack_gain * s_f) if t1c.slack_gain > 0.0 else P_xy_rslack

    cost_xy, _ = _born_infeld_sq_cost(xf, yr, ell)
    cost_xx, _ = _born_infeld_sq_cost(xf, xf, ell)
    coord = (P_xy_act * cost_xy).sum() - 0.5 * (P_xx_eff * cost_xx).sum()

    # Within-stratum, same-observed-fiber beyond-horizon orphan rescue (e.g. bimodal ambiguous
    # imputation branches separated beyond rho * ell on identical (m, x_obs) fibers).
    macro_total = xf[:0].sum()
    if macro_slack_weight > 0.0 and b_f >= 8 and b_r >= 8:
        with torch.no_grad():
            uniq_m = torch.unique(mr_f, dim=0)
            s_row_all = (float(b_f) * P_xy_rslack.float()).clamp(0.0, 1.0)
            s_col_all = (float(b_r) * P_xy_cslack.float()).clamp(0.0, 1.0)
        for u_i in range(int(uniq_m.shape[0])):
            pat = uniq_m[u_i]
            f_idx = torch.nonzero((mf_f == pat.unsqueeze(0)).all(dim=-1), as_tuple=False).squeeze(-1)
            r_idx = torch.nonzero((mr_f == pat.unsqueeze(0)).all(dim=-1), as_tuple=False).squeeze(-1)
            n_fc = int(f_idx.numel())
            n_rc = int(r_idx.numel())
            if n_fc < 4 or n_rc < 4:
                continue
            with torch.no_grad():
                d_obs_c = d_obs_xy[f_idx][:, r_idx]
                d_mis_c = d_mis_xy[f_idx][:, r_idx]
                c_hat_c = c_hat_xy[f_idx][:, r_idx]
                s_row_c = s_row_all[f_idx]
                s_col_c = s_col_all[r_idx]

                # Only rescue real columns that are genuinely beyond horizon AND have
                # fake candidates on the SAME observed fiber (d_obs <= 3.5 * ell_obs).
                obs_compat = d_obs_c <= (3.5 * ell_obs)
                has_fiber_fake = obs_compat.any(dim=0)
                col_min_c = c_hat_c.masked_fill(~obs_compat, _INF).amin(dim=0)
                u_orph = ((col_min_c - 1.65 * float(t1c.rho)) / max(1.35 * float(t1c.rho), 1e-6)).clamp(0.0, 1.0)
                g_orph = (u_orph * u_orph * (3.0 - 2.0 * u_orph)) * has_fiber_fake.float()
                q_raw = s_col_c * g_orph
                m_orph = float(q_raw.mean().item())
                if m_orph <= 1e-4:
                    continue
                k_exp = n_fc if m_orph >= 0.85 else min(n_fc - 1, int(round(float(n_fc) * m_orph)))
                if k_exp < 1:
                    continue
                # Score fake rows by row slack AND observed-fiber match to orphaned real columns!
                orph_cols = q_raw > 1e-3
                if not bool(orph_cols.any()):
                    continue
                d_obs_to_orph = d_obs_c[:, orph_cols].amin(dim=1)
                on_orph_fiber = (d_obs_to_orph <= (3.5 * ell_obs)).float()
                if float(on_orph_fiber.sum().item()) < 0.5:
                    continue
                k_exp = min(k_exp, int(on_orph_fiber.sum().item()))
                med_mis = torch.quantile(d_mis_c.reshape(-1), 0.50).clamp_min(1e-4)
                tie = 1e-4 * torch.remainder((torch.arange(n_fc, device=xf.device, dtype=_F32) + 0.5) * _PHI1, 1.0)
                score = 2.0 * on_orph_fiber + 1.5 * s_row_c - 0.5 * (d_obs_to_orph / ell_obs).clamp_max(6.0) + tie
                sel_local = torch.sort(torch.topk(score, k=k_exp, largest=True).indices).values

                # Match selected fake rows to orphaned real columns with strong observed-fiber penalty.
                cost_mat = d_mis_c[sel_local] / med_mis + 8.0 * (d_obs_c[sel_local] / ell_obs).clamp_max(20.0)
                q_prob = (q_raw + 1e-7) / (q_raw + 1e-7).sum().clamp_min(1e-12)
                log_u = cost_mat.new_full((k_exp,), -math.log(float(k_exp)))
                log_q = q_prob.clamp_min(1e-12).log()
                plan = _log_sinkhorn_balanced(-cost_mat / 0.05, log_u, log_q, iters=10)
                row_p = plan / plan.sum(dim=1, keepdim=True).clamp_min(1e-12)
                cdf = row_p.cumsum(dim=1)
                cdf[:, -1] = 1.0
                j = torch.arange(k_exp, device=xf.device)
                u_q = (((j // 2 + (j % 2) * ((k_exp + 1) // 2)).float() + 0.5) / float(k_exp)).clamp(1e-6, 1.0 - 1e-6)
                tgt_local = torch.searchsorted(cdf, u_q.unsqueeze(1)).squeeze(1).clamp(0, n_rc - 1)
                f_sel = f_idx[sel_local]
                r_tgt = r_idx[tgt_local]
                ell_m = (0.25 * med_mis).clamp_min(1e-4)
            # Only pull missing coordinates (or full x; m*x has zero grad on imputed data anyway).
            pull = _born_infeld_aligned_cost(xf[f_sel], yr[r_tgt], ell_m).sum() / float(b_f)
            macro_total = macro_total + pull

    active_rel = (P_xy_act * (F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1)) - math.log(2.0))).sum()
    c_ot = -(p_slack_eff * (0.5 * t1c.tau * d_fake_tilde)).sum() + (0.03 * t1c.tau) * active_rel
    total = coord + float(macro_slack_weight) * macro_total + c_ot
    if record is not None:
        s_therm = float(getattr(record, "_thermal_scale", 1.0))
        if s_therm < 1.0 and total.requires_grad:
            if getattr(d_fake, "_t1c_thermally_scaled", False):
                c_part = coord + float(macro_slack_weight) * macro_total
                total = (c_part * s_therm + c_part.detach() * (1.0 - s_therm)) + c_ot
            else:
                total = total * s_therm + total.detach() * (1.0 - s_therm)
    return t1c.weight * total


# ---------------------------------------------------------------------------
# Law 3.2: Rotation-Invariant Zero-eigh Intrinsic Subspace & Spatial Contrast
# ---------------------------------------------------------------------------


class IntrinsicSubspace(NamedTuple):
    mu: torch.Tensor
    U_par: torch.Tensor
    rank: int
    gap_ratio: float
    g_sub: float


@torch.no_grad()
def _orthonormalize_columns(mat: torch.Tensor, *, check_fallback: bool = True) -> torch.Tensor:
    """Zero-`svd`/`eigh`/`qr` FP64 column orthonormalization via Cholesky with MGS fallback."""
    k = int(mat.shape[1])
    gram = mat.T @ mat
    gram = 0.5 * (gram + gram.T)
    diag_mean = gram.diagonal().mean().clamp_min(1e-30)
    eye = torch.eye(k, device=mat.device, dtype=_F64)
    chol, info = torch.linalg.cholesky_ex(gram + (1e-13 * diag_mean) * eye, check_errors=False)
    if not check_fallback:
        return torch.linalg.solve_triangular(chol, mat.T, upper=False).T
    if int(info.item()) == 0:
        q = torch.linalg.solve_triangular(chol, mat.T, upper=False).T
        if bool(torch.isfinite(q).all()):
            return q
    # Modified Gram-Schmidt fallback (strictly zero-svd/eigh, always finite).
    cols = []
    for j in range(k):
        v = mat[:, j].clone()
        for prev in cols:
            v = v - torch.dot(prev, v) * prev
        nrm = v.norm()
        if float(nrm.item()) > 1e-15:
            cols.append(v / nrm)
        else:
            # Deterministic orthogonal completion from Weyl basis.
            d = int(mat.shape[0])
            idx = torch.arange(1, d + 1, device=mat.device, dtype=_F64)
            w = torch.remainder(idx * _PHI1 + float(j + 1) * _PHI2, 1.0) - 0.5
            for prev in cols:
                w = w - torch.dot(prev, w) * prev
            cols.append(w / w.norm().clamp_min(1e-15))
    return torch.stack(cols, dim=1)


@torch.no_grad()
def estimate_intrinsic_subspace(
    y_flat: torch.Tensor,
    *,
    max_rank: int = 8,
    min_dim: int = 12,
    max_dim: int = 256,
    gap_lo: float = 4.0,
    gap_hi: float = 8.0,
) -> Optional[IntrinsicSubspace]:
    """O(d)-equivariant zero-`eigh` intrinsic signal subspace via block iteration + Rayleigh deflation.

    Returns ``None`` whenever ``d < min_dim``, ``d > max_dim``, or there is no significant
    spectral gap above the isotropic bulk (leaving low-D and full-rank clouds untouched).
    Uses a single packed D2H transfer for ``(trace, ray)`` and zero per-iteration host syncs.
    """
    if y_flat.ndim != 2:
        return None
    b_r, dim = int(y_flat.shape[0]), int(y_flat.shape[1])
    if b_r < 16 or dim < min_dim or dim > max_dim:
        return None

    y_f = y_flat.detach().float()
    mu = y_f.mean(dim=0, keepdim=True)
    yc = y_f - mu
    sc = yc.abs().amax().clamp_min(1e-30)
    yu = (yc / sc).double()
    cov = (yu.T @ yu) / float(b_r)
    cov = 0.5 * (cov + cov.T)

    r_cap = min(int(max_rank), dim - 2, max(1, b_r // 4))
    k_blk = min(r_cap + 2, dim - 1)
    idx_d = torch.arange(1, dim + 1, device=y_flat.device, dtype=_F64).unsqueeze(1)
    idx_k = torch.arange(1, k_blk + 1, device=y_flat.device, dtype=_F64).unsqueeze(0)
    q_init = torch.remainder(idx_d * _PHI1 + idx_k * _PHI2, 1.0) - 0.5
    q = _orthonormalize_columns(q_init, check_fallback=False)
    for _ in range(10):
        q = _orthonormalize_columns(cov @ q, check_fallback=False)

    # Single packed D2H transfer of trace + tiny k_blk x k_blk Rayleigh matrix (<= 101 FP64 scalars).
    ray = q.T @ (cov @ q)
    ray = 0.5 * (ray + ray.T)
    ray_pack_cpu = torch.cat((cov.diagonal().sum().reshape(1), ray.reshape(-1))).cpu()
    tr = float(ray_pack_cpu[0])
    if tr <= 1e-24 or not math.isfinite(tr):
        return None
    ray_cpu = ray_pack_cpu[1:].reshape(k_blk, k_blk)
    if not bool(torch.isfinite(ray_cpu).all()):
        q = _orthonormalize_columns(q_init, check_fallback=True)
        for _ in range(10):
            q = _orthonormalize_columns(cov @ q, check_fallback=True)
        ray = q.T @ (cov @ q)
        ray = 0.5 * (ray + ray.T)
        ray_cpu = ray.cpu()
        if not bool(torch.isfinite(ray_cpu).all()):
            return None

    # Extract sorted top-r_cap eigenpairs of tiny k_blk x k_blk Rayleigh matrix on CPU (0 GPU syncs, 0 .item()).
    work = ray_cpu.clone()
    lam_tensors = []
    vecs_small = []
    idx_s = torch.arange(1, k_blk + 1, dtype=_F64)
    for j in range(r_cap):
        v = torch.remainder(idx_s * _PHI1 + float(j + 0.5) * _PHI2, 1.0) - 0.5
        for prev in vecs_small:
            v = v - torch.dot(prev, v) * prev
        v = v / v.norm().clamp_min(1e-15)
        for _ in range(10):
            wv = work @ v
            for prev in vecs_small:
                wv = wv - torch.dot(prev, wv) * prev
            nrm = wv.norm()
            v = torch.where(nrm > 1e-20, wv / nrm.clamp_min(1e-20), v)
        lam_t = torch.dot(v, ray_cpu @ v).clamp_min(0.0)
        lam_tensors.append(lam_t)
        vecs_small.append(v)
        work = work - lam_t * torch.outer(v, v)
    lams = [float(x) for x in torch.stack(lam_tensors).tolist()]

    # Identify signal rank r where lam_j > gap_lo * mean_bulk_remaining(j).
    eff_dim = min(dim, max(2, b_r - 1))
    best_r = 0
    best_ratio = 0.0
    cum_lam = 0.0
    for j in range(r_cap):
        cum_lam += lams[j]
        rem_tr = max(0.0, tr - cum_lam)
        rem_d = max(1, eff_dim - (j + 1))
        bulk_mean = rem_tr / float(rem_d)
        ratio_j = lams[j] / max(bulk_mean, 1e-30)
        if ratio_j > gap_lo:
            best_r = j + 1
            best_ratio = ratio_j
        else:
            break

    if best_r <= 0 or best_r >= dim - 2:
        return None
    g_sub = float(_smoothstep01((best_ratio - gap_lo) / max(gap_hi - gap_lo, 1e-6)))
    if g_sub <= 1e-4:
        return None
    w_mat = torch.stack(vecs_small[:best_r], dim=1).to(device=y_flat.device)  # [k_blk, r]
    u_par = (q @ w_mat).float()
    return IntrinsicSubspace(mu=mu, U_par=u_par, rank=best_r, gap_ratio=best_ratio, g_sub=g_sub)


@torch.no_grad()
def compute_spatial_contrast_confidence(y_feat: torch.Tensor, *, max_b: int = 64) -> float:
    """Continuous distance-contrast confidence ``kappa_struct(Y)`` in ``[0, 1]`` for high-D spatial inputs."""
    z = y_feat.reshape(y_feat.shape[0], -1).float()
    b_n = int(z.shape[0])
    if b_n < 4:
        return 0.0
    if b_n > max_b:
        if b_n % max_b == 0:
            z = z[:: b_n // max_b]
        else:
            z = z.index_select(0, (torch.arange(max_b, device=z.device) * b_n) // max_b)
        b_n = max_b
    dist = _safe_cdist(z)
    flat = dist.reshape(-1)
    d_max = flat.amax()
    if float(d_max.item()) <= 1e-24:
        return 1.0
    n_off = b_n * (b_n - 1)
    k_lo = b_n + (n_off - 1) // 2 + 1
    k_hi = b_n + n_off // 2 + 1
    v_lo = flat.kthvalue(k_lo).values
    med_all = (v_lo if ((n_off // 2) & 1) else 0.5 * (v_lo + flat.kthvalue(k_hi).values)).clamp_min(1e-30)
    sorted_nn = dist.fill_diagonal_(_INF).amin(dim=1).sort().values
    med_nn = 0.5 * (sorted_nn[(b_n - 1) // 2] + sorted_nn[b_n // 2])
    k_bulk = _smoothstep01((0.50 - med_nn / med_all) / 0.30)
    if b_n >= 8:
        q_lo = sorted_nn[max(2, b_n // 12)]
        k_bulk = torch.maximum(k_bulk, _smoothstep01((0.25 - q_lo / med_nn.clamp_min(1e-30)) / 0.20))
    return float(k_bulk.item())


def _mode_conditioned_orthogonal_energy_loss(
    x_perp: torch.Tensor,
    y_perp: torch.Tensor,
    z_f_det: torch.Tensor,
    z_r_det: torch.Tensor,
    ell_par: torch.Tensor,
    ell_y_loc: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Unbiased mode-conditioned energy distance on the orthogonal residual subspace ``P_perp``.

    Matches ``P(X_perp | Z_par)`` to ``P(Y_perp | Z_par)`` with exact zero equilibrium bias
    using semi-detached row-stochastic intrinsic affinities, preserving both isotropic high-D
    nuisance RMS (``nuisance_rms_ratio -> 1.0``) and per-mode multi-scale variances.
    """
    b_f = int(x_perp.shape[0])
    b_r = int(y_perp.shape[0])
    with torch.no_grad():
        d_z_xy = _safe_cdist(z_f_det, z_r_det)
        d_z_xx = _safe_cdist(z_f_det, z_f_det)
        ell_f = ell_par.detach().float().clamp_min(1e-5)
        if ell_y_loc.ndim == 1 and ell_y_loc.shape[0] == b_r:
            h_y = (2.2 * ell_y_loc.detach().float()).clamp_min(1.5 * ell_f)
            near_y = d_z_xy.argmin(dim=1)
            h_x = h_y[near_y]
            bw_xy = (2.0 * h_x.unsqueeze(1) * h_y.unsqueeze(0)).clamp_min(1e-10)
            bw_xx = (2.0 * h_x.unsqueeze(1) * h_x.unsqueeze(0)).clamp_min(1e-10)
        else:
            h_g = (2.2 * ell_f).clamp_min(1e-5)
            bw_xy = (2.0 * h_g.square()).clamp_min(1e-10)
            bw_xx = bw_xy
        log_k_xy = -d_z_xy.square() / bw_xy
        log_k_xx = -d_z_xx.square() / bw_xx
        eye_f = torch.eye(b_f, dtype=_BOOL, device=x_perp.device)
        log_k_xx = log_k_xx.masked_fill(eye_f, -1e9)
        # Check if fake point has real/fake neighbors within the mode; fall back smoothly to uniform
        # for particles in transit across a valley so orthogonal RMS stays well-behaved globally.
        max_xy = log_k_xy.amax(dim=1, keepdim=True)
        max_xx = log_k_xx.amax(dim=1, keepdim=True)
        w_xy_loc = torch.softmax(log_k_xy - max_xy, dim=1)
        w_xx_loc = torch.softmax(log_k_xx - max_xx, dim=1)
        w_xx_loc = w_xx_loc.masked_fill(eye_f, 0.0)
        w_xx_loc = w_xx_loc / w_xx_loc.sum(dim=1, keepdim=True).clamp_min(1e-12)
        unif_r = w_xy_loc.new_full((b_f, b_r), 1.0 / float(max(1, b_r)))
        unif_f = (~eye_f).float() / float(max(1, b_f - 1))
        in_xy = (max_xy > -6.0).float()
        in_xx = (max_xx > -6.0).float()
        w_xy = in_xy * w_xy_loc + (1.0 - in_xy) * unif_r
        w_xx = in_xx * w_xx_loc + (1.0 - in_xx) * unif_f

        y_p_f = y_perp.detach().float()
        x_p_det = x_perp.detach().float()
        rms_y = y_p_f.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
        rms_x = x_p_det.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
        rms_par = z_r_det.detach().float().square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
        nuis_ratio = rms_y / rms_par.clamp_min(1e-6)
        u_nuis = ((nuis_ratio - 0.01) * (1.0 / 0.05)).clamp(0.0, 1.0)
        w_nuis = u_nuis * u_nuis * (3.0 - 2.0 * u_nuis)
        r_rel_nuis = torch.abs(rms_x - rms_y) / rms_y.clamp_min(1e-6)
        r_quad_leak = (rms_x - rms_y).square() / (rms_par.square() + rms_y.square()).clamp_min(1e-12)
        r_perp_rms = float((w_nuis * r_rel_nuis + (1.0 - w_nuis) * r_quad_leak).item())
        eps_sq = (0.05 * rms_y).clamp_min(1e-6).square()

    xp = x_perp.float()
    yp = y_perp.detach().float()
    xp_sg = x_perp.detach().float()
    sc = _max_scale(xp, yp, rms_y)
    xu = xp / sc
    yu = yp / sc
    xsg = xp_sg / sc
    eps_u_sq = (eps_sq / sc.square()).clamp_min(1e-12)

    raw_xy = xu.square().sum(dim=-1, keepdim=True) + yu.square().sum(dim=-1).unsqueeze(0) - 2.0 * (xu @ yu.T)
    sq_xy = raw_xy + (raw_xy.detach().clamp_min(0.0) - raw_xy.detach())
    d_xy = torch.sqrt(sq_xy + eps_u_sq) * sc

    raw_xx = xu.square().sum(dim=-1, keepdim=True) + xsg.square().sum(dim=-1).unsqueeze(0) - 2.0 * (xu @ xsg.T)
    sq_xx = raw_xx + (raw_xx.detach().clamp_min(0.0) - raw_xx.detach())
    d_xx = torch.sqrt(sq_xx + eps_u_sq) * sc

    loss_perp = ((w_xy * d_xy).sum(dim=1) - (w_xx * d_xx).sum(dim=1)).mean().to(x_perp.dtype)
    return loss_perp, r_perp_rms


def subspace_split_transport_loss(
    t1c: Any,
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    d_fake: torch.Tensor,
    d_real: torch.Tensor,
    *,
    subspace: IntrinsicSubspace,
    record: Any = None,
    allow_ell_update: bool = True,
    discrete_step: bool = False,
    macro_slack_weight: float = 1.0,
    macro_loss_fn: Optional[Callable[..., torch.Tensor]] = None,
    publish_thermal_fn: Optional[Callable[..., None]] = None,
) -> torch.Tensor:
    """Law 3.2 split intrinsic-subspace OT + orphan rescue + mode-conditioned orthogonal energy."""
    if t1c.weight == 0.0:
        return x_fake[:0].sum()
    b_f = int(x_fake.shape[0])
    b_r = int(y_real.shape[0])
    grad_enabled = torch.is_grad_enabled()
    in_probe = bool(getattr(record, "_in_protected_probe", False)) if record is not None else False
    can_mutate = bool(allow_ell_update and grad_enabled and not in_probe)

    xf_flat = x_fake.reshape(b_f, -1)
    yr_flat = y_real.detach().reshape(b_r, -1)
    mu = subspace.mu.to(device=xf_flat.device, dtype=xf_flat.dtype)
    u_par = subspace.U_par.to(device=xf_flat.device, dtype=xf_flat.dtype)

    x_c = xf_flat - mu
    y_c = yr_flat - mu
    z_f = x_c @ u_par
    z_r = y_c @ u_par
    x_perp = x_c - z_f @ u_par.T
    y_perp = y_c - z_r @ u_par.T

    ell = t1c._update_ell(z_r, record=record, allow_update=can_mutate)
    g_conn_par, _, _, _ = t1c._compute_manifold_gates_eff(z_r.detach(), record=record)

    # Position-symmetric conformal multi-scale horizons in the unpolluted intrinsic subspace.
    ell_xy: torch.Tensor = ell
    ell_xx: torch.Tensor = ell
    ell_y_loc: torch.Tensor = ell
    g_width_active = False
    g_het = 0.0
    nn1_y_sup: Optional[torch.Tensor] = None
    s_near_sup: Optional[torch.Tensor] = None
    d_yy_cached: Optional[torch.Tensor] = None

    if t1c.multiscale_horizon and b_f >= 12 and b_r >= 12:
        ell_x_ms, ell_y_ms, d_yy_cached = t1c._conformal_local_horizons(z_f, z_r, ell)
        if not bool(torch.allclose(ell_y_ms, ell.detach().float().clamp_min(1e-6).expand_as(ell_y_ms))):
            g_width_active = True
            ell_xy = torch.sqrt(ell_x_ms.unsqueeze(1) * ell_y_ms.unsqueeze(0)).to(ell.dtype)
            ell_xx = torch.sqrt(ell_x_ms.unsqueeze(1) * ell_x_ms.unsqueeze(0)).to(ell.dtype)
            ell_y_loc = ell_y_ms.to(ell.dtype)

    if t1c.support_completion and b_f >= 8 and b_r >= 8:
        with torch.no_grad():
            yf_sup = z_r.detach().float()
            xf_sup = z_f.detach().float()
            d_yy_sup = d_yy_cached.clone() if d_yy_cached is not None else _safe_cdist(yf_sup)
            d_yy_sup.fill_diagonal_(0.0)
            ell_f_base = ell.detach().float().clamp_min(1e-6)
            wv_sup = t1c._compute_valley_gate(yf_sup, ell, t1c.rho) * (1.0 - g_conn_par)
            pos_mask = d_yy_sup > 0.0
            med_d = (
                torch.quantile(d_yy_sup[pos_mask], 0.25).clamp_min(1e-5) if bool(pos_mask.any()) else ell_f_base
            )
            if g_width_active and ell_y_loc.ndim == 1:
                bw_kde = (1.15 * med_d * (ell_y_loc.detach().float() / ell_f_base)).clamp_min(1e-5)
                denom_kde = (2.0 * bw_kde.unsqueeze(1).square()).clamp_min(1e-10)
            else:
                denom_kde = (2.0 * (1.15 * med_d).square()).clamp_min(1e-10)
            rho_kde = torch.exp(-d_yy_sup.square() / denom_kde).sum(dim=1)
            eta_kde = float((torch.quantile(rho_kde, 0.85) / torch.quantile(rho_kde, 0.03).clamp_min(1.0)).item())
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
            g_het = float(_smoothstep01((het_val - 3.4) / 1.0))
            if g_het > 1e-4:
                d_yy_sup.fill_diagonal_(_INF)
                nn1_y_sup = d_yy_sup.amin(dim=1)
                nn2_y_sup = torch.topk(d_yy_sup, k=min(2, b_r - 1), dim=1, largest=False).values[:, -1]
                s_sp = float(g_het) * _smoothstep01((nn2_y_sup / ell_f_base - 2.8) / 1.4)
                if bool((s_sp > 1e-4).any()):
                    base_y = ell_y_loc.detach().float() if ell_y_loc.ndim == 1 else ell_f_base.expand(b_r)
                    ell_y_f = torch.maximum(
                        base_y,
                        ell_f_base + s_sp * (0.64 * nn2_y_sup - ell_f_base).clamp(min=0.0, max=3.4 * ell_f_base),
                    )
                    ell_y_loc = ell_y_f.to(ell.dtype)
                    d_xy_sup = _safe_cdist(xf_sup, yf_sup)
                    near_d, near_y_idx = d_xy_sup.min(dim=1)
                    near_ell = ell_y_f[near_y_idx]
                    near_s_sp = s_sp[near_y_idx]
                    s_near = near_s_sp * _smoothstep01((2.8 * near_ell - near_d) / (1.2 * near_ell))
                    s_near_sup = s_near
                    base_x = ell_x_ms if (t1c.multiscale_horizon and b_f >= 12 and b_r >= 12) else ell_f_base.expand(b_f)
                    ell_x_loc = torch.maximum(base_x, ell_f_base + s_near * (near_ell - ell_f_base)).to(ell.dtype)
                    ell_xy = torch.sqrt(ell_x_loc.unsqueeze(1) * ell_y_loc.unsqueeze(0))
                    ell_xx = torch.sqrt(ell_x_loc.unsqueeze(1) * ell_x_loc.unsqueeze(0))

    c_phys_xy, c_hat_xy = t1c._born_infeld_pair_fp32(z_f, z_r, ell_xy)
    c_phys_xx, c_hat_xx = t1c._born_infeld_pair_fp32(z_f, z_f, ell_xx)
    d_fake_tilde, d_real_tilde = t1c._centered_log_odds(d_fake, d_real, ell=ell, detach_real=True)

    P_xy = t1c._sinkhorn_slack(c_hat_xy, d_fake_tilde.detach(), d_real_tilde.detach(), hollow=False, pair_mask=None)
    zeros_f = d_fake_tilde.new_zeros(b_f)
    eff_mask_xx = None
    if discrete_step and b_f > 1:
        diag_f = torch.eye(b_f, dtype=_BOOL, device=z_f.device)
        eff_mask_xx = (c_hat_xx > 1e-12) | diag_f
    use_hollow_sub = bool((not discrete_step) and b_f > 1 and int(x_fake[0].numel()) > 64)
    P_xx = t1c._sinkhorn_slack(c_hat_xx, zeros_f, zeros_f, hollow=use_hollow_sub, pair_mask=eff_mask_xx)

    P_xy_act = P_xy[:b_f, :b_r]
    P_xy_rslack = P_xy[:b_f, b_r]
    P_xy_cslack = P_xy[b_f, :b_r]
    t1c.last_p_xy_slack = P_xy_rslack.detach()
    P_xx_act = P_xx[:b_f, :b_f].clone()
    P_xx_act.fill_diagonal_(0.0)

    a_f = (float(b_f) * P_xy_act.sum(dim=1)).clamp(0.0, 1.0)
    if s_near_sup is not None:
        a_f = (a_f + 0.50 * s_near_sup.to(a_f.dtype)).clamp(0.0, 1.0)
    P_xx_eff = P_xx_act * torch.sqrt(a_f.unsqueeze(1) * a_f.unsqueeze(0))

    coord_par = (P_xy_act * c_phys_xy).sum() - 0.5 * (P_xx_eff * c_phys_xx).sum()
    s_f = (float(b_f) * P_xy_rslack).clamp(0.0, 1.0)
    p_slack_eff = P_xy_rslack * (1.0 + t1c.slack_gain * s_f) if t1c.slack_gain > 0.0 else P_xy_rslack

    if g_het > 1e-4 and nn1_y_sup is not None:
        with torch.no_grad():
            act_rate_sup = float(P_xy_act.detach().float().sum().item())
            g_bulk = float(_smoothstep01((act_rate_sup - 0.72) / 0.12))
            w_orph: Optional[torch.Tensor] = None
            if g_bulk > 1e-4:
                ell_yy_f = ell_y_loc.detach().float().clamp_min(1e-6)
                c_hat_yy_nn = (torch.sqrt(ell_yy_f.square() + nn1_y_sup.square()) - ell_yy_f) / ell_yy_f
                q98_yy = torch.quantile(c_hat_yy_nn, 0.98)
                tau_gap = torch.maximum(q98_yy.new_tensor(4.2 * t1c.rho), 2.10 * q98_yy)
                c_hat_xy_f = c_hat_xy.detach().float()
                row_nn = c_hat_xy_f.amin(dim=1)
                c_valley = torch.sigmoid((-d_fake_tilde.detach().float() - 0.35) / 0.20)
                sf_f = s_f.detach().float()
                o_row = float(g_het * g_bulk) * _smoothstep01((row_nn - tau_gap) / (0.40 * tau_gap)) * c_valley * (sf_f ** 4)
                if bool((o_row > 1e-4).any()):
                    w_orph = torch.softmax(-(c_hat_xy_f - row_nn.unsqueeze(1)) / 0.25, dim=1).to(c_phys_xy.dtype)
        if w_orph is not None:
            coord_par = coord_par + 2.2 * ((o_row.to(c_phys_xy.dtype) / float(b_f)).unsqueeze(1) * w_orph * c_phys_xy).sum()

    # Beyond-horizon macro orphan rescue in the intrinsic subspace (unconditional on prior sigma!).
    if macro_slack_weight > 0.0 and macro_loss_fn is not None and g_conn_par <= 0.05:
        macro_loss = macro_loss_fn(
            z_f,
            z_r,
            c_hat_xy,
            P_xy_rslack,
            P_xy_cslack,
            rho=t1c.rho,
            g_conn=g_conn_par,
        )
        coord_par = coord_par + float(macro_slack_weight) * macro_loss

    # Mode-conditioned unbiased orthogonal residual energy transport.
    loss_perp, r_perp_rms = _mode_conditioned_orthogonal_energy_loss(
        x_perp, y_perp, z_f.detach(), z_r.detach(), ell, ell_y_loc
    )

    slack_scale = ell.detach() if t1c.scale_log_odds else 1.0
    if t1c.relativistic_weight > 0.0:
        active_rel = (P_xy_act * F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1))).sum()
        slack_rel = (p_slack_eff * F.softplus(-d_fake_tilde)).sum()
        critic_total = t1c.relativistic_weight * slack_scale * (active_rel + slack_rel)
    elif t1c.tau > 0.0:
        active_rel = (P_xy_act * (F.softplus(d_real_tilde.unsqueeze(0) - d_fake_tilde.unsqueeze(1)) - math.log(2.0))).sum()
        critic_total = (
            -(p_slack_eff * (0.5 * t1c.tau * slack_scale * d_fake_tilde)).sum()
            + (0.03 * t1c.tau * slack_scale) * active_rel
        )
    else:
        critic_total = d_fake_tilde.new_zeros(())

    coord_total = coord_par + loss_perp
    total = coord_total + critic_total

    # Joint intrinsic + orthogonal thermal observation (never prematurely locks on high-D nuisance).
    if t1c.thermal_tau > 0.0 and record is not None:
        if can_mutate and b_r >= 4 and b_f >= 4 and hasattr(record, "observe_t1c_thermal"):
            r_ed, r_mu_sq, r_spread, r_q90, r_hmax = t1c._split_two_sample_residuals(
                z_f, z_r, ell=ell, cvx_mu_gain=t1c.cvx_mu_gain
            )
            r_tail = max(0.0, 1.5 * r_perp_rms)
            if not discrete_step and t1c.tail_spill_gain > 0.0 and b_f >= 8 and b_r >= 8:
                wv_tail = t1c._compute_valley_gate(z_r.detach(), ell, t1c.rho) * (1.0 - g_conn_par)
                if wv_tail > 0.0:
                    with torch.no_grad():
                        d_xy_t = _safe_cdist(z_f.detach(), z_r.detach())
                        d_yy_t = _safe_cdist(z_r.detach(), z_r.detach())
                        off_yy = ~torch.eye(b_r, dtype=_BOOL, device=z_r.device)
                        denom_ed = d_yy_t[off_yy].mean().clamp_min(1e-6)
                        prec_tail = torch.quantile(d_xy_t.amin(dim=1), 0.96) - torch.quantile(
                            d_yy_t.masked_fill(~off_yy, _INF).amin(dim=1), 0.96
                        )
                        r_tail = max(r_tail, float((wv_tail * float(t1c.tail_spill_gain) * prec_tail / denom_ed).item()))
            s_obs = record.observe_t1c_thermal(
                r_ed,
                r_mu_sq,
                r_spread,
                r_q90,
                r_hmax,
                t1c.thermal_tau,
                shock_mu_ratio=t1c.thermal_shock_mu,
                r_tail=r_tail,
            )
            if publish_thermal_fn is not None:
                publish_thermal_fn(record, x_fake.device, s_obs)
        s_therm = float(getattr(record, "_thermal_scale", 1.0))
        if s_therm < 1.0 and total.requires_grad:
            if getattr(d_fake, "_t1c_thermally_scaled", False):
                coord_scaled = coord_total * s_therm + coord_total.detach() * (1.0 - s_therm)
                total = coord_scaled + critic_total
            else:
                total = total * s_therm + total.detach() * (1.0 - s_therm)

    return t1c.weight * total


@torch.no_grad()
def local_manifold_det_ratio(real: torch.Tensor) -> float:
    """Float64-centered local tangent determinant ratio ``median(det(Sigma_loc / (tr/d))^(1/d))``.

    Strictly invariant to orthogonal rotations ``Q @ x``, uniform scaling ``s * x``,
    translations ``x + c``, and singleton spatial reshaping ``(B, D) <-> (B, D, 1, 1)``,
    using only ``cdist`` + ``bmm`` + ``cholesky_ex`` (0 ``eigh``/``svd``/``pinv``, 0 RNG).
    Returns ``1.0`` outside vector-like ``3 <= d <= 64`` continuous batches (including
    collapsed point masses and discrete atomic codebooks) and ``~1e-8..1e-6`` on
    codimension-positive zero-thickness submanifolds.
    """
    is_vec = real.ndim in (2, 3) or (real.ndim >= 4 and all(int(s) == 1 for s in real.shape[2:]))
    if not is_vec:
        return 1.0
    n = int(real.shape[0])
    d = int(real[0].numel()) if n > 0 else 0
    if not (3 <= d <= 64) or n < d + 4:
        return 1.0
    xf_src = real.detach().reshape(n, d)
    if n > 128:
        idx = (torch.arange(128, device=xf_src.device, dtype=_LONG) * n) // 128
        xf_src = xf_src.index_select(0, idx)
        n = 128
    # Single small D2H transfer (<= 32 KiB) so float64 cdist/bmm/cholesky_ex runs in ~0.25 ms on CPU
    # with zero GPU FP64 cuSOLVER overhead and only 1 sync instead of 5.
    xf = xf_src.to(device="cpu", dtype=_F64)
    xc = xf - xf.mean(dim=0, keepdim=True)
    rms = xc.square().mean().sqrt()
    if not bool(torch.isfinite(rms).item()) or float(rms.item()) <= 1e-30:
        return 1.0
    xn = xc / rms
    k = min(max(d + 2, 8), n - 1)
    m = min(16, n)
    c_idx = (torch.arange(m, dtype=_LONG) * n) // m
    centers = xn.index_select(0, c_idx)
    dist = torch.cdist(centers, xn, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    row_arange = torch.arange(m, dtype=_LONG)
    dist[row_arange, c_idx] = _INF
    _, nn_idx = torch.topk(dist, k=k, dim=1, largest=False)
    nbrs = xn.index_select(0, nn_idx.reshape(-1)).reshape(m, k, d)
    nbrs_c = nbrs - nbrs.mean(dim=1, keepdim=True)
    cov = torch.bmm(nbrs_c.transpose(1, 2), nbrs_c) / float(k)
    tr = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    valid_tr = torch.isfinite(tr) & (tr > 1e-18)
    if int(valid_tr.sum().item()) < max(1, m // 2):
        return 1.0
    cov_v = cov[valid_tr]
    scale_v = (tr[valid_tr] / float(d)).unsqueeze(-1).unsqueeze(-1)
    cov_n = cov_v / scale_v
    eye = torch.eye(d, dtype=_F64).unsqueeze(0)
    chol, info = torch.linalg.cholesky_ex(cov_n + 1e-12 * eye)
    ok = info == 0
    if not bool(ok.any().item()):
        return 0.0
    diag = chol[ok].diagonal(dim1=-2, dim2=-1).clamp_min(1e-12)
    ratios = (2.0 * diag.log().mean(dim=-1)).exp()
    return float(ratios.median().item())


def _cdist_fp64_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact FP64 Euclidean pairwise distance matrix on CPU (pure NumPy, 0 ATen ops)."""
    na, nb, d = int(a.shape[0]), int(b.shape[0]), int(a.shape[1])
    if na * nb * d <= 2_000_000:
        diff = a[:, None, :] - b[None, :, :]
        return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    sq = (a * a).sum(axis=1, keepdims=True) + (b * b).sum(axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(0.0, sq))


def _cholesky_batch_fp64_np(mats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Batched FP64 Cholesky with per-slice fail-soft fallback matching ``torch.linalg.cholesky_ex`` (0 eigh/svd/pinv)."""
    b = int(mats.shape[0])
    try:
        return np.linalg.cholesky(mats), np.ones(b, dtype=bool)
    except np.linalg.LinAlgError:
        d = int(mats.shape[1])
        out = np.zeros_like(mats)
        ok = np.zeros(b, dtype=bool)
        for i in range(b):
            try:
                out[i] = np.linalg.cholesky(mats[i])
                ok[i] = True
            except np.linalg.LinAlgError:
                out[i] = np.eye(d, dtype=np.float64)
        return out, ok


def _det_ratio_from_yf_np(yf_np: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, float, bool]:
    """P3G-3 pure-NumPy FP64 local tangent determinant ratio (<1e-14 match to PyTorch CPU, 0 ATen ops)."""
    b_r, d = int(yf_np.shape[0]), int(yf_np.shape[1])
    if b_r > 128:
        n_det = 128
        idx_det = (np.arange(128, dtype=np.int64) * b_r) // 128
        y_det = yf_np[idx_det]
        same_y_det = False
    else:
        n_det = b_r
        y_det = yf_np
        same_y_det = True
    mu_det = y_det.mean(axis=0, keepdims=True)
    yc_det = y_det - mu_det
    rms_det = float(np.sqrt(np.mean(yc_det * yc_det)))
    det_ratio = 1.0
    if math.isfinite(rms_det) and rms_det > 1e-30:
        xn = yc_det / rms_det
        k_det = min(max(d + 2, 8), n_det - 1)
        m_det = min(16, n_det)
        c_idx = (np.arange(m_det, dtype=np.int64) * n_det) // m_det
        centers = xn[c_idx]
        dist_d = _cdist_fp64_np(centers, xn)
        dist_d[np.arange(m_det), c_idx] = _INF
        nn_idx = np.argpartition(dist_d, k_det - 1, axis=1)[:, :k_det]
        nbrs = xn[nn_idx]
        nbrs_c = nbrs - nbrs.mean(axis=1, keepdims=True)
        cov_d = np.einsum("mki,mkj->mij", nbrs_c, nbrs_c) / float(k_det)
        tr_d = np.einsum("mii->m", cov_d)
        valid_tr = np.isfinite(tr_d) & (tr_d > 1e-18)
        if int(valid_tr.sum()) >= max(1, m_det // 2):
            cov_v = cov_d[valid_tr]
            scale_v = (tr_d[valid_tr] / float(d))[:, None, None]
            cov_n = cov_v / scale_v
            eye_d = np.eye(d, dtype=np.float64)[None, :, :]
            chol_d, ok_d = _cholesky_batch_fp64_np(cov_n + 1e-12 * eye_d)
            if not bool(ok_d.any()):
                det_ratio = 0.0
            else:
                diag_d = np.maximum(np.diagonal(chol_d[ok_d], axis1=-2, axis2=-1), 1e-12)
                ratios = np.sort(np.exp(2.0 * np.log(diag_d).mean(axis=-1)))
                det_ratio = float(ratios[(ratios.size - 1) // 2])
    return det_ratio, mu_det, yc_det, rms_det, same_y_det


def is_singular_local_manifold_batch(
    real: torch.Tensor, *, threshold: float = 1e-3, record: Any = None
) -> bool:
    """True when a ``3 <= d <= 64`` continuous batch lies on a codimension-positive singular submanifold."""
    th = float(threshold)
    ver = int(getattr(real, "_version", 0))
    shape = tuple(real.shape)
    if record is not None:
        cached = getattr(record, "_singular_manifold_cache", None)
        if cached is not None:
            ref, c_ver, c_shape, c_th, c_res = cached[:5]
            if ref() is real and c_ver == ver and c_shape == shape and c_th == th:
                return bool(c_res)
    is_vec = real.ndim in (2, 3) or (real.ndim >= 4 and all(int(s) == 1 for s in real.shape[2:]))
    b_r = int(real.shape[0]) if is_vec else 0
    d = int(real[0].numel()) if (is_vec and real.ndim >= 2 and b_r > 0) else 0
    if not is_vec or not (3 <= d <= 64) or b_r < d + 4:
        res = False
        yf_cache: Any = None
    else:
        with torch.no_grad():
            yf_np = real.detach().reshape(b_r, d).to(device="cpu", dtype=_F64).numpy()
            det_ratio, mu_det, yc_det, rms_det, same_y_det = _det_ratio_from_yf_np(yf_np)
            res = det_ratio < th
            # P3G-3: Stash tiny detached NumPy FP64 arrays (4 KB) so singular_submanifold_normal_bi_if_singular skips re-transfer!
            yf_cache = (yf_np, mu_det, yc_det, rms_det, same_y_det) if res else None
    if record is not None:
        try:
            ref_new = weakref.ref(real)
        except TypeError:
            record._singular_manifold_cache = None
        else:
            record._singular_manifold_cache = (ref_new, ver, shape, th, res, yf_cache)
    return res


def singular_submanifold_normal_bi_loss(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    *,
    weight: float = 2.0,
    reg_rel: float = 1e-4,
    ell_frac: float = 0.05,
) -> torch.Tensor:
    """Scale-equivariant, shift- and ``O(d)``-invariant zero-``eigh`` local-tangent normal Born-Infeld loss.

    Projects ``x_i - y_{nn(i)}`` onto the detached local normal complement
    ``P_perp = lam * (Sigma_loc + lam * I)^{-1}`` estimated from the ``k`` nearest real neighbors of
    ``x_i`` (computed via tiny ``d x d`` float64 Cholesky solve on CPU; ``0`` ``eigh``/``svd``/``pinv``,
    ``0`` RNG, ``0`` state) and applies an overflow-safe ``C^inf`` Born-Infeld cost. Eliminates
    sub-horizon normal errors off zero-thickness singular submanifolds without inward tangent bias.
    """
    b_f = int(x_fake.shape[0])
    b_r = int(y_real.shape[0])
    xf = x_fake.reshape(b_f, -1)
    yf = y_real.detach().reshape(b_r, -1)
    d = int(yf.shape[1])
    if b_f < 1 or b_r < d + 4 or not (3 <= d <= 64) or float(weight) <= 0.0:
        return xf[:0].sum()
    with torch.no_grad():
        both_cpu = torch.cat((xf.detach(), yf), dim=0).to(device="cpu", dtype=_F64)
        xf_cpu = both_cpu[:b_f]
        yf_cpu = both_cpu[b_f:]
        mu_g = yf_cpu.mean(dim=0, keepdim=True)
        yc = yf_cpu - mu_g
        xc = xf_cpu - mu_g
        sc = yc.square().mean().sqrt()
        if not bool(torch.isfinite(sc).item()):
            return xf[:0].sum()
        sc_f = float(sc.item())
        if sc_f <= 1e-30:
            return xf[:0].sum()
        yu = yc / sc_f
        xu = xc / sc_f
        k = min(max(d + 2, 10), b_r - 1)
        dist = torch.cdist(xu, yu, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        idx = torch.topk(dist, k=k, dim=1, largest=False).indices
        nb_u = yu.index_select(0, idx.reshape(-1)).reshape(b_f, k, d)
        y0_u = nb_u[:, 0, :]
        delta = nb_u - y0_u.unsqueeze(1)
        cov = torch.bmm(delta.transpose(1, 2), delta) / float(k)
        tr = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        valid = torch.isfinite(tr) & (tr > 1e-18)
        lam = (float(reg_rel) * tr.clamp_min(1e-18) / float(d)).view(b_f, 1, 1)
        eye = torch.eye(d, dtype=_F64).unsqueeze(0).expand(b_f, d, d)
        chol, info = torch.linalg.cholesky_ex(cov + lam * eye)
        ok = valid & (info == 0)
        inv_reg = torch.cholesky_solve(eye, chol)
        p_perp_cpu = torch.where(ok.view(b_f, 1, 1), lam * inv_reg, torch.zeros_like(inv_reg))
        y0_cpu = yf_cpu.index_select(0, idx[:, 0])
        work_dt = torch.float64 if xf.dtype == torch.float64 else torch.float32
        packed_dev = torch.cat((p_perp_cpu.reshape(b_f, d * d), y0_cpu), dim=1).to(
            device=xf.device, dtype=work_dt
        )
        p_perp_dev = packed_dev[:, : d * d].reshape(b_f, d, d)
        y0_dev = packed_dev[:, d * d :]
    inv_sc = 1.0 / sc_f
    ell_u = float(ell_frac)
    diff_u = (xf.to(dtype=work_dt) - y0_dev) * inv_sc
    v_perp_u = torch.bmm(p_perp_dev, diff_u.unsqueeze(-1)).squeeze(-1)
    sq_u = v_perp_u.square().sum(dim=-1)
    rad_u = torch.sqrt(ell_u * ell_u + sq_u)
    bi_u = sq_u / (rad_u + ell_u).clamp_min(1e-30)
    fmax = min(torch.finfo(xf.dtype).max, torch.finfo(work_dt).max) * (
        0.25 / math.sqrt(float(d) + 1.0)
    )
    bi = (bi_u * sc_f).clamp_max(fmax).to(dtype=xf.dtype)
    return float(weight) * bi.mean()


def singular_submanifold_normal_bi_if_singular(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    *,
    weight: float = 2.0,
    threshold: float = 1e-3,
    record: Any = None,
    reg_rel: float = 1e-4,
    ell_frac: float = 0.05,
) -> Tuple[bool, Optional[torch.Tensor]]:
    """P3F-5 fused singular-manifold detector + normal Born-Infeld loss in ONE GPU->CPU FP64 transfer (bit-exact)."""
    is_vec = y_real.ndim in (2, 3) or (y_real.ndim >= 4 and all(int(s) == 1 for s in y_real.shape[2:]))
    if not is_vec:
        return False, None
    b_r = int(y_real.shape[0])
    d = int(y_real[0].numel()) if b_r > 0 else 0
    if not (3 <= d <= 64) or b_r < d + 4:
        return False, None

    th = float(threshold)
    ver = int(getattr(y_real, "_version", 0))
    shape = tuple(y_real.shape)
    b_f = int(x_fake.shape[0])
    want_loss = bool(x_fake.requires_grad and float(weight) > 0.0 and b_f >= 1)

    xf = x_fake.reshape(b_f, -1)
    yf = y_real.detach().reshape(b_r, d)
    cached_y_tuple: Any = None
    if record is not None:
        cached = getattr(record, "_singular_manifold_cache", None)
        if cached is not None:
            ref, c_ver, c_shape, c_th, c_res = cached[:5]
            if ref() is y_real and c_ver == ver and c_shape == shape and c_th == th:
                is_sing = bool(c_res)
                if (not is_sing) or (not want_loss):
                    return is_sing, None
                cached_y_tuple = cached[5] if len(cached) > 5 else None
                if cached_y_tuple is None:
                    return True, singular_submanifold_normal_bi_loss(
                        x_fake, y_real, weight=weight, reg_rel=reg_rel, ell_frac=ell_frac
                    )

    with torch.no_grad():
        if cached_y_tuple is not None:
            # P3G-3: Prior step already computed NumPy FP64 (yf_np, mu_det, yc_det, rms_det) -> transfer ONLY x_fake!
            yf_np, mu_det, yc_det, rms_det, same_y_det = cached_y_tuple
            xf_np: Optional[np.ndarray] = xf.detach().to(device="cpu", dtype=_F64).numpy()
            is_sing = True
        else:
            if want_loss:
                both_np = torch.cat((xf.detach(), yf), dim=0).to(device="cpu", dtype=_F64).numpy()
                xf_np = both_np[:b_f]
                yf_np = both_np[b_f:]
            else:
                xf_np = None
                yf_np = yf.to(device="cpu", dtype=_F64).numpy()
            det_ratio, mu_det, yc_det, rms_det, same_y_det = _det_ratio_from_yf_np(yf_np)
            is_sing = det_ratio < th
            if record is not None:
                try:
                    ref_new = weakref.ref(y_real)
                except TypeError:
                    record._singular_manifold_cache = None
                else:
                    yf_c = (yf_np, mu_det, yc_det, rms_det, same_y_det) if is_sing else None
                    record._singular_manifold_cache = (ref_new, ver, shape, th, is_sing, yf_c)

        if (not is_sing) or (not want_loss) or xf_np is None:
            return is_sing, None

        # P3G-3: Pure-NumPy FP64 Cholesky solve for P_perp = lam * (Sigma_loc + lam*I)^{-1} (0 CPU ATen ops, <1e-14 match)!
        if same_y_det:
            mu_g, yc, sc_f = mu_det, yc_det, rms_det
        else:
            mu_g = yf_np.mean(axis=0, keepdims=True)
            yc = yf_np - mu_g
            sc_f = float(np.sqrt(np.mean(yc * yc)))
        if (not math.isfinite(sc_f)) or sc_f <= 1e-30:
            return True, xf[:0].sum()
        yu = yc / sc_f
        xu = (xf_np - mu_g) / sc_f
        k = min(max(d + 2, 10), b_r - 1)
        dist = _cdist_fp64_np(xu, yu)
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        y0_idx = dist.argmin(axis=1)
        nb_u = yu[idx]
        y0_u = yu[y0_idx]
        delta = nb_u - y0_u[:, None, :]
        cov = np.einsum("bki,bkj->bij", delta, delta) / float(k)
        tr = np.einsum("bii->b", cov)
        valid = np.isfinite(tr) & (tr > 1e-18)
        lam = (float(reg_rel) * np.maximum(tr, 1e-18) / float(d))[:, None, None]
        eye = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (b_f, d, d))
        chol, ok_chol = _cholesky_batch_fp64_np(cov + lam * eye)
        ok = valid & ok_chol
        # Solve (L L^T) X = I via two triangular-equivalent batched solves (pure LAPACK dpotrf + dgesv, 0 eigh/svd/pinv)
        inv_reg = np.linalg.solve(chol.transpose(0, 2, 1), np.linalg.solve(chol, eye))
        p_perp_np = np.where(ok[:, None, None], lam * inv_reg, 0.0)
        y0_np = yf_np[y0_idx]
        work_dt = torch.float64 if xf.dtype == torch.float64 else torch.float32
        packed_np = np.concatenate((p_perp_np.reshape(b_f, d * d), y0_np), axis=1).astype(
            np.float64 if work_dt == torch.float64 else np.float32, copy=False
        )
        packed_dev = torch.from_numpy(packed_np).to(device=xf.device, dtype=work_dt)
        p_perp_dev = packed_dev[:, : d * d].reshape(b_f, d, d)
        y0_dev = packed_dev[:, d * d :]

    inv_sc = 1.0 / sc_f
    ell_u = float(ell_frac)
    diff_u = (xf.to(dtype=work_dt) - y0_dev) * inv_sc
    v_perp_u = torch.bmm(p_perp_dev, diff_u.unsqueeze(-1)).squeeze(-1)
    sq_u = v_perp_u.square().sum(dim=-1)
    rad_u = torch.sqrt(ell_u * ell_u + sq_u)
    bi_u = sq_u / (rad_u + ell_u).clamp_min(1e-30)
    fmax = min(torch.finfo(xf.dtype).max, torch.finfo(work_dt).max) * (
        0.25 / math.sqrt(float(d) + 1.0)
    )
    bi = (bi_u * sc_f).clamp_max(fmax).to(dtype=xf.dtype)
    return True, float(weight) * bi.mean()


__all__ = [
    "IntrinsicSubspace",
    "co_observed_born_infeld_cost",
    "co_observed_cdist",
    "co_observed_sq_dist",
    "compute_spatial_contrast_confidence",
    "estimate_intrinsic_subspace",
    "extract_complete_mask_conditioned_pair",
    "extract_masked_observation",
    "extract_masked_or_complete_pair",
    "extract_masked_pair",
    "is_singular_local_manifold_batch",
    "is_strict_binary_mask",
    "local_manifold_det_ratio",
    "mask_conditioned_fiber_transport_loss",
    "masked_observation_transport_loss",
    "singular_submanifold_normal_bi_if_singular",
    "singular_submanifold_normal_bi_loss",
    "subspace_split_transport_loss",
]
