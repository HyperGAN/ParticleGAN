"""WFR-Core L0 stateless math primitives (zero svd/eigh/pinv/torch.compile)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

PHI1: float = 0.6180339887498949
_F32, _F64 = torch.float32, torch.float64
_QUINTIC = (
    (4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012),
)
def check_scalar(val, name: str, lo: float | None = None, hi: float | None = None, *, strict_lo=False, strict_hi=False):
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"invalid {name}")
    out = float(val)
    if lo is not None and (out <= lo if strict_lo else out < lo):
        raise ValueError(f"{name} below lower bound")
    if hi is not None and (out >= hi if strict_hi else out > hi):
        raise ValueError(f"{name} above upper bound")
    return out
@torch.no_grad()
def weyl_rademacher(shape: tuple[int, ...], *, phase: float = 0.0, salt: int = 0, device=None, dtype=_F32) -> Tensor:
    dims = tuple(int(s) for s in shape)
    total = math.prod(dims) if dims else 1
    if total == 0:
        return torch.empty(dims, device=device, dtype=dtype)
    seed = (int(math.floor((float(phase) % 1.0) * 1_073_741_824.0)) + int(salt) * 7919) & 0x7FFFFFFF
    idx = torch.arange(total, device=device, dtype=torch.int64)
    val = (idx * 2654435761 + seed * 2246822519) & 0xFFFFFFFF
    val = ((val ^ (val >> 15)) * 2246822519) & 0xFFFFFFFF
    return torch.where(((val ^ (val >> 16)) & 1) == 0, 1.0, -1.0).to(dtype).reshape(dims)
def safe_sq_cdist(a: Tensor, b: Tensor | None = None) -> Tensor:
    af = a if a.dtype == _F32 else a.float()
    bf = af if b is None else (b if b.dtype == _F32 else b.float())
    peak = af.detach().abs().amax() if b is None else torch.maximum(af.detach().abs().amax(), bf.detach().abs().amax())
    scale = torch.where(peak > 0.0, peak.clamp_min(1e-30), af.new_ones(()))
    as_, bs_ = af / scale, bf / scale
    a2 = as_.square().sum(dim=-1, keepdim=True)
    b2 = a2.transpose(-2, -1) if b is None else bs_.square().sum(dim=-1).unsqueeze(-2)
    sq = (a2 + b2 - 2.0 * torch.matmul(as_, bs_.transpose(-2, -1))).clamp_min(0.0)
    if b is None and sq.ndim == 2 and sq.shape[0] == sq.shape[1]:
        sq = sq.clone()
        sq.diagonal().zero_()
    return sq * (scale * scale)
def co_observed_sq_dist(xa: Tensor, ma: Tensor, xb: Tensor, mb: Tensor) -> tuple[Tensor, Tensor]:
    xf, mf, yf, my = xa.float(), ma.float().detach(), xb.float(), mb.float().detach()
    x_obs, y_obs = xf * mf, yf * my
    co_cnt = torch.matmul(mf, my.transpose(-2, -1))
    valid = co_cnt > 0.5
    sq_sum = (
        torch.matmul(x_obs.square(), my.transpose(-2, -1))
        + torch.matmul(mf, y_obs.square().transpose(-2, -1))
        - 2.0 * torch.matmul(x_obs, y_obs.transpose(-2, -1))
    ).clamp_min(0.0)
    return sq_sum * torch.where(valid, float(xf.shape[-1]) / co_cnt.clamp_min(1.0), co_cnt.new_zeros(())), valid
@torch.no_grad()
def fit_cholesky_whitener(x_ref: Tensor, *, reg_frac: float = 1e-4) -> tuple[Tensor, Tensor]:
    xr = x_ref.detach().float()
    n_pts, dim = xr.shape
    mu = xr.mean(dim=0)
    if n_pts < 2 or dim == 0:
        return mu, torch.eye(dim, device=xr.device, dtype=_F32)
    centered = xr - mu
    cov = torch.matmul(centered.T, centered).to(_F64) / float(n_pts - 1)
    cov = 0.5 * (cov + cov.T)
    diag = cov.diagonal()
    reg = diag.mean().clamp_min(1e-24) * float(reg_frac)
    if dim == 2:
        c00, c01, c11 = cov[0, 0] + reg, cov[0, 1], cov[1, 1] + reg
        l00 = c00.clamp_min(1e-24).sqrt()
        l10 = c01 / l00
        l11 = (c11 - l10 * l10).clamp_min(reg).sqrt()
        inv_l = torch.stack((torch.stack((1.0 / l00, l00.new_zeros(()))), torch.stack((-l10 / (l00 * l11), 1.0 / l11))))
        return mu, inv_l.to(_F32)
    eye64 = torch.eye(dim, device=xr.device, dtype=_F64)
    chol, info = torch.linalg.cholesky_ex(cov + reg * eye64, check_errors=False)
    inv_l = torch.linalg.solve_triangular(chol, eye64, upper=False)
    bad = (info != 0) | (~torch.isfinite(inv_l).all())
    return mu, torch.where(bad, torch.diag(diag.clamp_min(reg).rsqrt()), inv_l).to(_F32)
def apply_whitener(x: Tensor, mu: Tensor, inv_l: Tensor) -> Tensor:
    return torch.matmul(x.float() - mu, inv_l.T)
@torch.no_grad()
def fp32_quintic_polar_2d(mat: Tensor, *, rel_smooth: float = 0.05) -> Tensor:
    orig_dtype = mat.dtype
    x = mat.float().T if mat.shape[0] > mat.shape[1] else mat.float()
    frob = x.norm()
    if not bool(torch.isfinite(frob)) or float(frob) <= 1e-30:
        return mat.clone()
    rms_in = frob / math.sqrt(float(mat.numel()))
    y = x / torch.hypot(frob, frob * float(rel_smooth)).clamp_min(1e-30)
    for a_c, b_c, c_c in _QUINTIC:
        gram = torch.matmul(y, y.T)
        y = a_c * y + torch.matmul(b_c * gram + c_c * torch.matmul(gram, gram), y)
    y = y.T if mat.shape[0] > mat.shape[1] else y
    rms_out = (y.norm() / math.sqrt(float(mat.numel()))).clamp_min(1e-30)
    return (y * (rms_in / rms_out)).to(orig_dtype)
@torch.no_grad()
def me_log2_rms(grad: Tensor) -> tuple[Tensor, Tensor]:
    gf = grad if grad.dtype == _F32 else grad.float()
    if gf.numel() == 0:
        return gf.new_zeros((), dtype=_F64), gf.new_zeros((), dtype=torch.bool)
    finite = torch.isfinite(gf).all()
    safe = torch.where(finite, gf, gf.new_zeros(()))
    peak = safe.abs().amax()
    active = finite & (peak > 0.0)
    _, exp = torch.frexp(torch.where(active, peak, peak.new_ones(())))
    neg_e = -exp
    half = neg_e // 2
    rms = torch.ldexp(torch.ldexp(safe, half), neg_e - half).square().mean().sqrt()
    valid = active & (rms > 0.0) & torch.isfinite(rms)
    log2_rms = exp.to(_F64) + torch.log2(rms.clamp_min(1e-30).to(_F64))
    return torch.where(valid, log2_rms, log2_rms.new_zeros(())), valid
def _best_2d_multipliers(g00: float, g01: float, g11: float, d0: float, d1: float) -> tuple[float, float]:
    det = g00 * g11 - g01 * g01
    cands = []
    if g00 > 1e-24 and d0 > 0.0:
        cands.append((d0 / g00, 0.0))
    if g11 > 1e-24 and d1 > 0.0:
        cands.append((0.0, d1 / g11))
    if det > 1e-24 * max(1.0, g00 * g11):
        l0, l1 = (g11 * d0 - g01 * d1) / det, (g00 * d1 - g01 * d0) / det
        if l0 >= -1e-12 and l1 >= -1e-12:
            cands.append((max(0.0, l0), max(0.0, l1)))
    tol = 1e-10 * max(1.0, abs(d0), abs(d1))
    best_obj, best = float("inf"), (0.0, 0.0)
    for l0, l1 in cands:
        if (d0 - g00 * l0 - g01 * l1) <= tol and (d1 - g01 * l0 - g11 * l1) <= tol:
            obj = g00 * l0 * l0 + 2.0 * g01 * l0 * l1 + g11 * l1 * l1
            if obj < best_obj:
                best_obj, best = obj, (l0, l1)
    return best
@torch.no_grad()
def solve_nonascent_multipliers(gram: Tensor, dots: Tensor) -> Tensor:
    count = int(dots.shape[0])
    out = dots.new_zeros((count,), dtype=_F64)
    if count == 0 or bool((dots <= 0.0).all()):
        return out
    if count == 1:
        denom = float(gram[0, 0])
        out[0] = max(0.0, float(dots[0]) / denom) if denom > 1e-24 else 0.0
        return out
    l0, l1 = _best_2d_multipliers(
        float(gram[0, 0]), float(gram[0, 1]), float(gram[1, 1]), float(dots[0]), float(dots[1])
    )
    out[0], out[1] = l0, l1
    return out

__all__ = [
    "PHI1", "apply_whitener", "check_scalar", "co_observed_sq_dist", "fit_cholesky_whitener",
    "fp32_quintic_polar_2d", "me_log2_rms", "safe_sq_cdist", "solve_nonascent_multipliers", "weyl_rademacher",
]
