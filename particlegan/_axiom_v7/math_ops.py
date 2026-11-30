"""Axiom v7 L0 stateless math primitives (Laws 1-5; zero eigh/svd/pinv/autograd.grad)."""

from __future__ import annotations

import math

import torch

PHI1: float = 0.6180339887498949
PHI2: float = 0.7548776662466927
_F32, _F64, _BOOL, _LONG = torch.float32, torch.float64, torch.bool, torch.long
_QUINTIC = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def _sym_square(mat, dtype):
    if mat.ndim < 2 or mat.shape[-1] != mat.shape[-2] or mat.shape[-1] < 1:
        raise ValueError("expected square")
    out = mat.to(dtype)
    return 0.5 * (out + out.transpose(-1, -2))


def _max_scale(*tensors):
    peak = tensors[0].detach().abs().amax()
    for tensor in tensors[1:]:
        peak = torch.maximum(peak, tensor.detach().abs().amax())
    return torch.where(peak > 0.0, peak.clamp_min(1e-30), 1.0)


def _unit_vec(vec, fallback, dim, eps):
    norm = vec.norm(dim=dim, keepdim=True)
    return torch.where(norm > eps, vec / norm.clamp_min(eps), fallback)


def _batch_norm(batch):
    return batch.flatten(1).norm(dim=1).view(-1, 1, 1)


def smoothstep01(x):
    """C1 cubic smoothstep on [0, 1]."""
    u = x.clamp(0.0, 1.0) if isinstance(x, torch.Tensor) else min(1.0, max(0.0, float(x)))
    return u * u * (3.0 - 2.0 * u)


@torch.no_grad()
def me_unit_rows(x: torch.Tensor, *, need_log2: bool = True):
    """Scale-free IEEE-754 mantissa-exponent row normalization (Law 4.2)."""
    if x.ndim != 2:
        raise ValueError("expected 2D")
    rows, cols = x.shape
    if rows == 0 or cols == 0:
        return (
            x.new_zeros((rows, cols), dtype=_F32),
            x.new_zeros((rows, 1), dtype=_F32) if need_log2 else None,
            x.new_zeros((rows, 1), dtype=_BOOL),
        )
    xf = x if x.dtype == _F32 else x.float()
    finite = torch.isfinite(xf).all(dim=1, keepdim=True)
    safe = torch.where(finite, xf, 0.0)
    peak = safe.abs().amax(dim=1, keepdim=True)
    active = finite & (peak > 0.0)
    _, exp = torch.frexp(torch.where(active, peak, 1.0))
    neg_exp = -exp
    half = neg_exp // 2
    mant = torch.ldexp(torch.ldexp(safe, half), neg_exp - half)
    norm = mant.norm(dim=1, keepdim=True)
    valid = active & (norm > 0.0) & torch.isfinite(norm)
    clamped = norm.clamp_min(1e-30)
    log2_norm = torch.where(valid, exp.float() + torch.log2(clamped), 0.0) if need_log2 else None
    return torch.where(valid, mant / clamped, 0.0), log2_norm, valid


@torch.no_grad()
def mantissa_exponent_normalize(grad: torch.Tensor):
    """Return ``(unit, log2_norm, valid)`` without underflow or overflow."""
    if grad.numel() == 0:
        return grad.float().clone(), grad.new_zeros((), dtype=_F32), grad.new_zeros((), dtype=_BOOL)
    unit, log2_norm, valid = me_unit_rows(grad.float().reshape(1, -1))
    return unit.reshape_as(grad), log2_norm.reshape(()), valid.reshape(())


@torch.no_grad()
def weyl_rademacher(shape, *, phase=0.0, salt=0, device=None, dtype=_F32):
    """Deterministic +/-1 Rademacher probe tensor with zero RNG mutation."""
    dims = tuple(int(s) for s in shape)
    total = math.prod(dims) if dims else 1
    if total == 0:
        return torch.empty(dims, device=device, dtype=dtype)
    seed = (int(math.floor((float(phase) % 1.0) * 1073741824.0)) + int(salt) * 7919) & 0xFFFFFFFF
    val = (
        torch.arange(total, device=device, dtype=torch.int64) * 2654435761 + seed * 3266489917 + 374761393
    ) & 0xFFFFFFFF
    val = ((val ^ (val >> 15)) * 2246822519) & 0xFFFFFFFF
    val = ((val ^ (val >> 13)) * 3266489917) & 0xFFFFFFFF
    return torch.where(((val ^ (val >> 16)) & 1) == 0, 1.0, -1.0).to(dtype).reshape(dims)


def _weyl_unit(dim, seed, dev, dtype):
    if dim == 1:
        return torch.ones((1,), device=dev, dtype=dtype)
    raw = torch.remainder(torch.arange(1, dim + 1, device=dev, dtype=dtype) * PHI1 + (seed + 0.5) * PHI2, 1.0) - 0.5
    return raw / raw.norm()


@torch.no_grad()
def power_principal_axis(mat: torch.Tensor, *, iters=6, seed=0):
    """Deterministic power iteration returning ``(lambda_1, u_1)``."""
    dtype = _F64 if mat.dtype == _F64 else _F32
    sym = _sym_square(mat, dtype)
    scale = sym.abs().amax(dim=(-2, -1), keepdim=True)
    active = scale > 0.0
    scaled = torch.where(active, sym / scale.clamp_min(1e-300 if dtype == _F64 else 1e-38), 0.0)
    vec = _weyl_unit(mat.shape[-1], seed, mat.device, dtype).expand(*sym.shape[:-1]).clone()
    for _ in range(max(1, int(iters))):
        vec = _unit_vec(torch.matmul(scaled, vec.unsqueeze(-1)).squeeze(-1), vec, -1, 1e-12)
    vec = torch.where(torch.gather(vec, -1, vec.abs().argmax(dim=-1, keepdim=True)) < 0.0, -vec, vec)
    lam = (vec * torch.matmul(scaled, vec.unsqueeze(-1)).squeeze(-1)).sum(dim=-1) * scale.squeeze(-1).squeeze(-1)
    return torch.where(active.squeeze(-1).squeeze(-1), lam, 0.0).to(mat.dtype), vec.to(mat.dtype)


def _init_pow_vec(init_v, batch_n, cols, unbatched, dev):
    fallback = _weyl_unit(cols, 0, dev, _F32)
    if init_v is None:
        return fallback.unsqueeze(0).expand(batch_n, cols).clone()
    vec = init_v.detach().to(dev, _F32)
    return _unit_vec(
        (vec.unsqueeze(0) if unbatched and vec.ndim == 1 else vec).reshape(batch_n, cols), fallback, 1, 1e-12
    )


def _stable_rank_2d(mat, iters, init_v, return_v, pre_normalized, frob_norm):
    rows, cols = mat.shape
    if frob_norm is not None:
        unit, valid, inv_f2 = (mat if mat.dtype == _F32 else mat.float()), None, 1.0 / (float(frob_norm) ** 2)
    elif pre_normalized:
        unit, valid, inv_f2 = (mat if mat.dtype == _F32 else mat.float()), None, 1.0
    else:
        unit_flat, _, valid_f = me_unit_rows(mat.reshape(1, rows * cols), need_log2=False)
        unit, valid, inv_f2 = unit_flat.view(rows, cols), valid_f.reshape(()), 1.0
    wide = unit.T if rows > cols else unit
    short_d, long_d = wide.shape
    if init_v is None:
        vec = _weyl_unit(long_d, 0, wide.device, _F32)
    else:
        fallback = _weyl_unit(long_d, 0, wide.device, _F32)
        vec = _unit_vec(init_v.detach().to(wide.device, _F32).reshape(long_d), fallback, 0, 1e-12)
    for _ in range(max(1, int(iters))):
        left = torch.mv(wide, vec)
        left = left / left.norm().clamp_min(1e-20)
        vec = torch.mv(wide.T, left)
        vec = vec / vec.norm().clamp_min(1e-20)
    s1_sq = torch.mv(wide, vec).square().sum() * inv_f2
    raw_rank = (1.0 / s1_sq.clamp_min(1e-30)).clamp(1.0, float(short_d))
    rank = raw_rank if valid is None else torch.where(valid, raw_rank, float(short_d))
    return (rank, vec) if return_v else rank


@torch.no_grad()
def stable_rank_power(mat: torch.Tensor, *, iters=2, init_v=None, return_v=False, pre_normalized=False, frob_norm=None):
    """Estimate matrix stable rank via cached power iteration (Law 4.2 witness)."""
    if mat.ndim not in (2, 3):
        raise ValueError("expected 2D/3D")
    unbatched = mat.ndim == 2
    if mat.numel() == 0:
        rows, cols = mat.shape[-2], mat.shape[-1]
        empty = mat.new_zeros(() if unbatched else (mat.shape[0],), dtype=_F32)
        if not return_v:
            return empty
        return empty, mat.new_zeros((max(rows, cols),) if unbatched else (mat.shape[0], max(rows, cols)), dtype=_F32)
    if unbatched:
        return _stable_rank_2d(mat, iters, init_v, return_v, pre_normalized, frob_norm)
    batch_n, rows, cols = mat.shape
    if pre_normalized:
        unit, valid = (mat if mat.dtype == _F32 else mat.float()), None
    else:
        unit_flat, _, valid_f = me_unit_rows(mat.reshape(batch_n, rows * cols), need_log2=False)
        unit, valid = unit_flat.view(batch_n, rows, cols), valid_f.squeeze(1)
    wide = unit.transpose(1, 2) if rows > cols else unit
    short_d, long_d = wide.shape[1], wide.shape[2]
    vec = _init_pow_vec(init_v, batch_n, long_d, False, wide.device)
    for _ in range(max(1, int(iters))):
        left = torch.bmm(wide, vec.unsqueeze(-1)).squeeze(-1)
        left = left / left.norm(dim=1, keepdim=True).clamp_min(1e-20)
        vec = torch.bmm(wide.transpose(1, 2), left.unsqueeze(-1)).squeeze(-1)
        vec = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-20)
    s1_sq = torch.bmm(wide, vec.unsqueeze(-1)).squeeze(-1).square().sum(dim=1)
    raw_rank = (1.0 / s1_sq.clamp_min(1e-30)).clamp(1.0, float(short_d))
    rank = raw_rank if valid is None else torch.where(valid, raw_rank, float(short_d))
    return (rank, vec) if return_v else rank


@torch.no_grad()
def sym_eigensplit_halley(mat: torch.Tensor, *, steps=6):
    """Split symmetric matrix into PSD/NSD parts via device-native FP64 Pade-(1,1) Halley."""
    sym = _sym_square(mat, _F64)
    dim = sym.shape[-1]
    eye = torch.eye(dim, dtype=_F64, device=sym.device)
    rms = (sym.square().sum(dim=(-2, -1), keepdim=True) / dim).sqrt()
    sign = torch.where(rms > 0.0, sym / rms.clamp_min(1e-300), 0.0)
    for _ in range(max(1, int(steps))):
        sq = torch.matmul(sign, sign)
        chol, _ = torch.linalg.cholesky_ex(eye + 3.0 * sq, check_errors=False)
        sign = torch.cholesky_solve(torch.matmul(sign, 3.0 * eye + sq), chol)
        sign = 0.5 * (sign + sign.transpose(-1, -2))
    abs_sym = 0.5 * (torch.matmul(sign, sym) + torch.matmul(sym, sign))
    return (0.5 * (sym + abs_sym)).to(mat.dtype), (0.5 * (sym - abs_sym)).to(mat.dtype)


@torch.no_grad()
def sym_inv_sqrt_ns(cov: torch.Tensor, *, eps=0.0, steps=16):
    """Compute symmetric ``(cov + eps I)^{-1/2}`` via device-native FP64 coupled NS."""
    sym = _sym_square(cov, _F64)
    if eps < 0.0 or not math.isfinite(eps):
        raise ValueError("invalid eps")
    eye = torch.eye(sym.shape[-1], dtype=_F64, device=sym.device)
    if eps > 0.0:
        sym = sym + eps * eye
    scale = sym.abs().amax(dim=(-2, -1), keepdim=True)
    active = scale > 0.0
    normed = torch.where(active, sym / scale.clamp_min(1e-300), eye)
    spec = torch.matmul(normed, normed).square().sum(dim=(-2, -1), keepdim=True).pow(0.25) * 0.60
    y_mat, z_mat = normed / spec.clamp_min(1e-300), eye.expand_as(sym).clone()
    for _ in range(max(1, int(steps))):
        step_m = 0.5 * (3.0 * eye - torch.matmul(z_mat, y_mat))
        y_mat, z_mat = torch.matmul(y_mat, step_m), torch.matmul(step_m, z_mat)
    out = 0.5 * (z_mat + z_mat.transpose(-1, -2)) * torch.rsqrt((spec * scale).clamp_min(1e-300))
    return torch.where(active, out, 0.0).to(cov.dtype)


@torch.no_grad()
def solve_spd_cholesky(gram: torch.Tensor, rhs: torch.Tensor, *, ridge=0.0, return_inv=False):
    """Solve ``(gram + ridge) X = rhs`` via Cholesky with Halley PSD fallback."""
    mat = _sym_square(gram, _F64)
    dim = mat.shape[-1]
    eye = torch.eye(dim, dtype=_F64, device=mat.device)
    if isinstance(ridge, torch.Tensor):
        ridge_t = ridge.to(mat.device, _F64)
        mat = mat + (torch.diag_embed(ridge_t) if ridge_t.ndim >= 1 else ridge_t * eye)
    elif ridge != 0.0:
        mat = mat + float(ridge) * eye
    chol, info = torch.linalg.cholesky_ex(mat, check_errors=False)
    if bool((info != 0).any()):
        pos, _ = sym_eigensplit_halley(mat)
        diag_sc = pos.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        fb_chol, _ = torch.linalg.cholesky_ex(pos + (1e-6 * diag_sc) * eye, check_errors=False)
        chol = torch.where((info != 0).unsqueeze(-1).unsqueeze(-1), fb_chol, chol)
    rhs64 = rhs.to(mat.device, _F64)
    is_vec = rhs64.ndim == mat.ndim - 1
    sol = torch.cholesky_solve(rhs64.unsqueeze(-1) if is_vec else rhs64, chol)
    out = (sol.squeeze(-1) if is_vec else sol).to(rhs.dtype)
    if not return_inv:
        return out, None
    inv = torch.cholesky_solve(eye.expand_as(mat), chol)
    return out, (0.5 * (inv + inv.transpose(-1, -2))).to(gram.dtype)


def _ns_scale_1d(unit, rel_smooth):
    if isinstance(rel_smooth, torch.Tensor):
        sm = rel_smooth.to(unit.device, _F32).reshape(unit.shape[0], 1, 1).clamp_min(0.0)
        return unit * torch.rsqrt(1.0 + sm.square())
    if isinstance(rel_smooth, (list, tuple)):
        inv = [1.0 / math.hypot(1.0, max(0.0, float(v))) for v in rel_smooth]
        return torch.stack([unit[j] * sc for j, sc in enumerate(inv)])
    val = max(0.0, float(rel_smooth))
    return unit if val <= 0.0 else unit / math.hypot(1.0, val)


def _ns_augment_seq(wide, smooths, dtype):
    batch_n, short_d, cols = wide.shape
    vals = [max(0.0, float(v)) for v in smooths]
    if max(vals) <= 0.0:
        scaled = wide / 1.02
        return (scaled if scaled.dtype == dtype else scaled.to(dtype)), None
    if short_d > 512:
        post = wide.new_empty((batch_n, 1, 1), dtype=_F32)
        for j, val in enumerate(vals):
            post[j].fill_(1.0 / math.hypot(1.0, val))
        return (wide / 1.02).to(dtype), post
    out = wide.new_zeros((batch_n, short_d, cols + short_d), dtype=dtype)
    diag = out.diagonal(offset=cols, dim1=1, dim2=2)
    inv_sqrt_m = 1.0 / math.sqrt(short_d)
    for j, val in enumerate(vals):
        inv_a = 1.0 / (math.hypot(1.0, val) * 1.02)
        scaled = wide[j] * inv_a
        out[j, :, :cols] = scaled if scaled.dtype == dtype else scaled.to(dtype)
        if val > 0.0:
            diag[j].fill_(val * inv_sqrt_m * inv_a)
    return out, None


def _ns_augment(wide, rel_smooth):
    batch_n, short_d, cols = wide.shape
    dtype = _F32
    if isinstance(rel_smooth, (list, tuple)):
        return _ns_augment_seq(wide, rel_smooth, dtype)
    if not isinstance(rel_smooth, torch.Tensor):
        val = max(0.0, float(rel_smooth))
        if val <= 0.0:
            return wide / 1.02, None
        if short_d > 512:
            return wide / 1.02, wide.new_full((batch_n, 1, 1), 1.0 / math.hypot(1.0, val), dtype=_F32)
        inv_a = 1.0 / (math.hypot(1.0, val) * 1.02)
        out = wide.new_zeros((batch_n, short_d, cols + short_d), dtype=dtype)
        out[:, :, :cols] = wide * inv_a
        out.diagonal(offset=cols, dim1=1, dim2=2).fill_((val / math.sqrt(short_d)) * inv_a)
        return out, None
    smooth = rel_smooth.to(wide.device, _F32).reshape(batch_n, 1, 1).clamp_min(0.0)
    if short_d > 512:
        return wide / 1.02, torch.rsqrt(1.0 + smooth.square())
    inv_a = 1.0 / (torch.sqrt(1.0 + smooth.square()).clamp_min(1e-30) * 1.02)
    out = wide.new_zeros((batch_n, short_d, cols + short_d), dtype=dtype)
    out[:, :, :cols] = wide * inv_a
    ridge = ((smooth / math.sqrt(short_d)) * inv_a).squeeze(2).expand(batch_n, short_d)
    out.diagonal(offset=cols, dim1=1, dim2=2).copy_(ridge)
    return out, None


@torch.no_grad()
def fp32_tikhonov_ns_batched(mats: torch.Tensor, steps=5, *, rel_smooth=0.0, pre_normalized=False):
    """Strictly FP32 batched quintic Tikhonov Newton-Schulz polar orthogonalization (Law 4.2)."""
    if mats.ndim != 3:
        raise ValueError("expected 3D")
    batch_n, rows, cols = mats.shape
    orig_dt = mats.dtype
    if mats.numel() == 0:
        return torch.zeros_like(mats)
    if pre_normalized:
        unit, valid = (mats if mats.dtype == _F32 else mats.float()), None
    else:
        unit_flat, _, valid_f = me_unit_rows(mats.reshape(batch_n, rows * cols), need_log2=False)
        unit, valid = unit_flat.view(batch_n, rows, cols), valid_f.view(batch_n, 1, 1)
    if min(rows, cols) == 1:
        scaled = _ns_scale_1d(unit, rel_smooth)
        res = scaled if valid is None else torch.where(valid, scaled, 0.0)
        return res if res.dtype == orig_dt else res.to(orig_dt)
    trans = rows > cols
    wide = unit.transpose(1, 2) if trans else unit
    short_d, long_d = wide.shape[1], wide.shape[2]
    z_mat, post_sc = _ns_augment(wide, rel_smooth)
    for idx in range(max(0, int(steps))):
        ca, cb, cc = _QUINTIC[min(idx, len(_QUINTIC) - 1)]
        gram = torch.bmm(z_mat, z_mat.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=cb, alpha=cc)
        z_mat = torch.baddbmm(z_mat, poly, z_mat, beta=ca, alpha=1.0)
    gain = (math.sqrt(short_d) / _batch_norm(z_mat).clamp_min(1e-8)).clamp_max(1.15)
    out = z_mat[:, :, :long_d] * (gain if post_sc is None else gain * post_sc)
    out = out.transpose(1, 2) if trans else out
    fin = torch.isfinite(out).all(dim=(1, 2), keepdim=True)
    res = torch.where(fin if valid is None else valid & fin, out, 0.0)
    return res if res.dtype == orig_dt else res.to(orig_dt)


@torch.no_grad()
def fp32_tikhonov_ns_2d(mat: torch.Tensor, steps=5, *, rel_smooth=0.0):
    """Single-matrix FP32 quintic Tikhonov Newton-Schulz polar orthogonalization."""
    if mat.ndim != 2:
        raise ValueError("expected 2D")
    sm = rel_smooth.reshape(1) if isinstance(rel_smooth, torch.Tensor) else rel_smooth
    return fp32_tikhonov_ns_batched(mat.unsqueeze(0), steps=steps, rel_smooth=sm).squeeze(0)


def _rate_scale(rates, weights, batch_n):
    if isinstance(rates, torch.Tensor):
        return rates.to(weights.device, _F32).reshape(batch_n, 1, 1)
    if isinstance(rates, (list, tuple)):
        vals = [float(r) for r in rates]
        if min(vals) == max(vals):
            return vals[0]
        rate_v = weights.new_empty((batch_n, 1, 1), dtype=_F32)
        for j, val in enumerate(vals):
            rate_v[j].fill_(val)
        return rate_v
    return float(rates)


@torch.no_grad()
def schatten6_decay_batched(weights: torch.Tensor, rates, *, lam=0.25, tau=2.0):
    """Exact-deadband FP32 Schatten-6 spectral ceiling decay above ``tau`` (Law 4.2)."""
    if weights.ndim != 3:
        raise ValueError("expected 3D")
    batch_n, rows, cols = weights.shape
    if weights.numel() == 0:
        return torch.zeros_like(weights, dtype=_F32)
    trans = rows > cols
    wide = weights.transpose(1, 2) if trans else weights
    scaled_w = (wide if wide.dtype == _F32 else wide.float()) / tau
    gram1 = torch.bmm(scaled_w, scaled_w.transpose(1, 2))
    gram2 = torch.bmm(gram1, gram1)
    peak = gram2.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30)
    gram2_u = gram2 / peak
    gram4 = torch.bmm(gram2_u, gram2_u)
    ratio = _batch_norm(gram4) / _batch_norm(gram2_u).clamp_min(1e-12)
    gate = smoothstep01(((ratio * peak).clamp_min(0.0).pow(0.25) - 1.0) / 0.25)
    pow5 = torch.bmm(gram2, scaled_w)
    norm_r = (_batch_norm(pow5) / _batch_norm(scaled_w).clamp_min(1e-12)).clamp_min(1e-6)
    rate_v = _rate_scale(rates, weights, batch_n)
    eff = torch.minimum(gate * ((lam / tau) * rate_v), 0.25 / norm_r)
    out = -pow5 * (eff * tau)
    valid = torch.isfinite(out).all(dim=(1, 2), keepdim=True) & torch.isfinite(eff) & (gate > 0.0)
    out = torch.where(valid, out, 0.0)
    return out.transpose(1, 2) if trans else out


def _solve_2d_kkt(c0, c1, rho, d2):
    tol = 1e-10 * max(1.0, math.sqrt(max(0.0, d2)))
    best_d, best = d2, None
    for ck, oth, pair in ((c0, c1 - c0 * rho, (c0, 0.0)), (c1, c0 - c1 * rho, (0.0, c1))):
        if ck >= -tol and oth <= tol and ck * ck < best_d:
            best, best_d = (max(0.0, pair[0]), max(0.0, pair[1])), ck * ck
    det = 1.0 - rho * rho
    if det > 1e-14:
        m0, m1 = (c0 - rho * c1) / det, (c1 - rho * c0) / det
        dist = m0 * m0 + m1 * m1 + 2.0 * m0 * m1 * rho
        ok = m0 >= -tol and m1 >= -tol and (c0 - m0 - m1 * rho) <= tol and (c1 - m0 * rho - m1) <= tol
        if ok and dist < best_d:
            best = (max(0.0, m0), max(0.0, m1))
    return best


def _pareto_bisector_weights(len0, len1, rho, d2):
    """Scale-balanced Pareto non-ascent bisector for near-antiparallel conflict (Law 4.3)."""
    bis_sq = 2.0 * max(0.0, 1.0 + rho)
    if bis_sq <= 1e-8 or d2 <= 0.0:
        return None
    step_mag = 0.25 * math.sqrt(d2) * math.sqrt(bis_sq)
    inv_norm = step_mag / math.sqrt(bis_sq)
    return (inv_norm / len0, inv_norm / len1)


def solve_nonascent_multipliers(ad, a_norm_sq, d_norm_sq, a01=0.0):
    """Exact zero-pinv KKT multipliers for <=2 non-ascent constraints (Law 4.3)."""
    n_cons = len(ad)
    if n_cons != len(a_norm_sq) or n_cons > 2:
        raise ValueError("at most two constraints")
    if n_cons == 0:
        return (), False, False
    d2 = max(0.0, float(d_norm_sq))
    active = [(i, math.sqrt(float(n2)), float(v)) for i, (n2, v) in enumerate(zip(a_norm_sq, ad)) if float(n2) > 0.0]
    zeros = (0.0,) * n_cons
    if not active:
        return zeros, False, False
    if len(active) == 1:
        idx, length, dot = active[0]
        proj = dot / length
        if proj <= 0.0:
            return zeros, False, False
        if proj * proj >= d2:
            return zeros, True, True
        alphas = [0.0] * n_cons
        alphas[idx] = proj / length
        return tuple(alphas), False, True
    (_, len0, ad0), (_, len1, ad1) = active
    c0, c1 = ad0 / len0, ad1 / len1
    if c0 <= 0.0 and c1 <= 0.0:
        return (0.0, 0.0), False, False
    rho = max(-1.0, min(1.0, float(a01) / (len0 * len1)))
    sol = _solve_2d_kkt(c0, c1, rho, d2)
    return ((0.0, 0.0), True, True) if sol is None else ((sol[0] / len0, sol[1] / len1), False, True)


def tensor_dot(x, y):
    dtype = _F64 if (x.dtype == _F64 or y.dtype == _F64) else _F32
    xf = x if x.dtype == dtype else x.to(dtype)
    yf = y if y.dtype == dtype else y.to(dtype)
    return torch.dot(xf.reshape(-1), yf.reshape(-1)).double()


def stream_dot(xs, ys, zero):
    acc = zero
    for xp, yp in zip(xs, ys):
        if xp is not None and yp is not None and xp.numel() > 0:
            acc = acc + tensor_dot(xp, yp)
    return acc


def _solve_kkt_ex(d2, n0, a0, n1=None, a1=None, a01=None):
    if n1 is None:
        v = torch.stack((n0, a0, d2)).tolist()
        return (*solve_nonascent_multipliers((v[1],), (v[0],), v[2]), None)
    v = torch.stack((n0, n1, a0, a1, a01, d2)).tolist()
    alphas, is_zero, proj = solve_nonascent_multipliers((v[2], v[3]), (v[0], v[1]), v[5], v[4])
    bis = None
    if is_zero and v[0] > 0.0 and v[1] > 0.0:
        len0, len1 = math.sqrt(v[0]), math.sqrt(v[1])
        rho = max(-1.0, min(1.0, v[4] / (len0 * len1)))
        if rho < -0.95:
            bis = _pareto_bisector_weights(len0, len1, rho, max(0.0, v[5]))
    return alphas, is_zero, proj, bis


def _proj_dense(disp, normals):
    n_cons = normals.shape[0]
    if n_cons > 2:
        raise ValueError("at most two constraints")
    if n_cons == 0:
        return disp.clone()
    d64, a64 = disp.double(), normals.double()
    an2, ad, d2 = (a64 * a64).sum(dim=1), a64 @ d64, (d64 * d64).sum()
    alphas, is_zero, proj, bis = (
        _solve_kkt_ex(d2, an2[0], ad[0])
        if n_cons == 1
        else _solve_kkt_ex(d2, an2[0], ad[0], an2[1], ad[1], (a64[0] * a64[1]).sum())
    )
    if not proj:
        return disp.clone()
    if is_zero:
        if bis is not None:
            return (-(bis[0] * a64[0] + bis[1] * a64[1])).to(disp)
        return torch.zeros_like(disp)
    out = d64 - alphas[0] * a64[0]
    if n_cons == 2 and alphas[1] != 0.0:
        out = out - alphas[1] * a64[1]
    return out.to(disp)


def apply_stream_projection(disps, normals, alphas, *, replace_zero=False):
    active = [(alpha, grp) for alpha, grp in zip(alphas, normals) if alpha != 0.0]
    out = []
    for idx, disp in enumerate(disps):
        dtype = _F64 if disp.dtype == _F64 else _F32
        acc = torch.zeros_like(disp, dtype=dtype) if replace_zero else disp.to(dtype).clone()
        for alpha, grp in active:
            if (normal := grp[idx]) is not None:
                acc.add_(normal if normal.dtype == dtype else normal.to(dtype), alpha=-alpha)
        out.append(acc.to(disp.dtype))
    return out


def _proj_stream(disps, normals):
    n_cons = len(normals)
    if n_cons > 2:
        raise ValueError("at most two constraints")
    if n_cons == 0 or not disps:
        return [d.clone() for d in disps]
    zero = torch.zeros((), dtype=_F64, device=disps[0].device)
    d2, n0, a0 = (
        stream_dot(disps, disps, zero),
        stream_dot(normals[0], normals[0], zero),
        stream_dot(normals[0], disps, zero),
    )
    if n_cons == 1:
        alphas, is_zero, proj, bis = _solve_kkt_ex(d2, n0, a0)
    else:
        alphas, is_zero, proj, bis = _solve_kkt_ex(
            d2,
            n0,
            a0,
            stream_dot(normals[1], normals[1], zero),
            stream_dot(normals[1], disps, zero),
            stream_dot(normals[0], normals[1], zero),
        )
    if not proj:
        return [d.clone() for d in disps]
    if is_zero:
        if bis is not None:
            return apply_stream_projection(disps, normals, bis, replace_zero=True)
        return [torch.zeros_like(d) for d in disps]
    return apply_stream_projection(disps, normals, alphas)


@torch.no_grad()
def zero_pinv_project_nonascent(displacement, normals):
    """Project dense or parameter-list displacement onto the Pareto non-ascent cone (Law 4.3)."""
    if isinstance(displacement, torch.Tensor):
        if not isinstance(normals, torch.Tensor):
            raise TypeError("tensor normals required")
        return _proj_dense(displacement, normals)
    return _proj_stream(displacement, normals)


def safe_cdist(a: torch.Tensor, b=None, *, diag_inf=False):
    """Scale-invariant pairwise Euclidean distance with Tensor-Core GEMM unlock (Law 5.1)."""
    rows_a = a.shape[0]
    af = a.reshape(rows_a, -1).float()
    bf = af if b is None else b.reshape(b.shape[0], -1).float()
    if rows_a == 0 or bf.shape[0] == 0:
        return af.new_empty((rows_a, bf.shape[0]), dtype=_F32)
    scale = _max_scale(af, bf)
    needs_grad = af.requires_grad or (b is not None and bf.requires_grad)
    use_mm = af.shape[1] >= 16 and not needs_grad
    mode = "use_mm_for_euclid_dist_if_necessary" if use_mm else "donot_use_mm_for_euclid_dist"
    dist = torch.cdist(af / scale, bf / scale, p=2.0, compute_mode=mode) * scale
    if diag_inf and b is None:
        return (
            dist.masked_fill(torch.eye(rows_a, device=dist.device, dtype=_BOOL), float("inf"))
            if dist.requires_grad
            else dist.fill_diagonal_(float("inf"))
        )
    return dist


def co_observed_sq_dist(x_a: torch.Tensor, m_a: torch.Tensor, x_b: torch.Tensor, m_b: torch.Tensor):
    """Unbiased co-observed intersection squared distance under independent masks (Law 3.1)."""
    xa_f, xb_f = x_a.reshape(x_a.shape[0], -1).float(), x_b.reshape(x_b.shape[0], -1).float()
    ma = (m_a.reshape(x_a.shape[0], -1).detach() > 0.5).to(_F32)
    mb = (m_b.reshape(x_b.shape[0], -1).detach() > 0.5).to(_F32)
    dim = max(1, xa_f.shape[1])
    xa_c = torch.where(ma > 0.5, xa_f, 0.0)
    xb_c = torch.where(mb > 0.5, xb_f, 0.0)
    scale = _max_scale(xa_c, xb_c)
    xu, yu = xa_c / scale, xb_c / scale
    counts = ma @ mb.T
    raw = (xu.square() @ mb.T) + (ma @ yu.square().T) - 2.0 * (xu @ yu.T)
    sq_u = raw + (raw.detach().clamp_min(0.0) - raw.detach())
    valid = counts >= 0.5
    inv_frac = float(dim) / counts.clamp_min(1.0)
    return sq_u * inv_frac, scale, valid


def co_observed_cdist(
    x_a: torch.Tensor, m_a: torch.Tensor, x_b: torch.Tensor | None = None, m_b=None, *, diag_inf=False
):
    """Unbiased pairwise Euclidean distance on co-observed sensor coordinates (Law 3.1)."""
    same = x_b is None
    xb, mb = (x_a, m_a) if same else (x_b, m_b)
    sq_u, scale, valid = co_observed_sq_dist(x_a, m_a, xb, mb)
    sq_safe = torch.where(valid, sq_u.clamp_min(1e-30 if sq_u.requires_grad else 0.0), 1.0)
    dist = torch.where(valid, torch.sqrt(sq_safe) * scale, float("inf"))
    if diag_inf and same:
        eye = torch.eye(dist.shape[0], device=dist.device, dtype=_BOOL)
        return dist.masked_fill(eye, float("inf")) if dist.requires_grad else dist.fill_diagonal_(float("inf"))
    return dist


def co_observed_born_infeld_cost(x_f: torch.Tensor, m_f: torch.Tensor, x_r: torch.Tensor, m_r: torch.Tensor, ell):
    """Cancellation-free Born-Infeld cost on co-observed intersection coordinates (Law 3.1)."""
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


def born_infeld_cost(x: torch.Tensor, y: torch.Tensor, ell, *, aligned=False, fp64=False, precomputed_dist=None):
    """Cancellation-free Born-Infeld cost ``sqrt(ell^2 + ||x-y||^2) - ell``."""
    dtype = _F64 if fp64 else _F32
    xf, yf = x.reshape(x.shape[0], -1).to(dtype), y.reshape(y.shape[0], -1).to(dtype)
    ell_t = (
        ell.detach().to(xf.device, dtype) if isinstance(ell, torch.Tensor) else xf.new_full((), float(ell), dtype=dtype)
    )
    scale = _max_scale(xf, yf, ell_t)
    xu, yu, eu = xf / scale, yf / scale, (ell_t / scale).clamp_min(1e-12 if fp64 else 1e-7)
    if aligned:
        sq = (xu - yu).square().sum(dim=-1)
    elif precomputed_dist is not None and not xf.requires_grad and not yf.requires_grad:
        sq = (precomputed_dist.to(dtype) / scale).square()
    else:
        raw = xu.square().sum(dim=-1, keepdim=True) + yu.square().sum(dim=-1).unsqueeze(0) - 2.0 * (xu @ yu.T)
        sq = raw + (raw.detach().clamp_min(0.0) - raw.detach())
    rad = torch.sqrt(eu.square() + sq)
    cost = (rad - eu) + (sq / (rad + eu).clamp_min(1e-30) - (rad - eu)).detach()
    return (cost * scale).to(x.dtype), (cost.detach() / eu.clamp_min(1e-30)).to(_F32)


_LOG_MIN: float = math.log(1e-30)


def _lse_dual(log_k, dual, dim, target, buf):
    torch.add(log_k, dual.unsqueeze(1 - dim), out=buf)
    lse = torch.logsumexp(buf, dim=dim)
    return target - torch.where(torch.isfinite(lse), lse, _LOG_MIN)


@torch.no_grad()
def log_sinkhorn(log_kernel: torch.Tensor, log_a: torch.Tensor, log_b: torch.Tensor, *, iters=6):
    """Zero-sync stabilized log-domain Sinkhorn scaling (Law 5.1)."""
    buf, u_dual, v_dual = torch.empty_like(log_kernel), torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(max(1, int(iters))):
        v_dual = _lse_dual(log_kernel, u_dual, 0, log_b, buf)
        u_dual = _lse_dual(log_kernel, v_dual, 1, log_a, buf)
    return torch.add(log_kernel, u_dual.unsqueeze(1), out=buf).add_(v_dual.unsqueeze(0))


@torch.no_grad()
def sinkhorn_with_slack(c_hat, d_row, d_col, *, rho, tau, eps, iters=6, mask=None):
    """Unbalanced Sinkhorn plan with row/column slack channels."""
    rows, cols = c_hat.shape[0], c_hat.shape[1]
    log_k = c_hat.new_zeros((rows + 1, cols + 1), dtype=_F32)
    act = -c_hat.float().clamp(0.0, 1e6) / eps
    log_k[:rows, :cols] = act.masked_fill(~mask, float("-inf")) if mask is not None else act
    log_k[:rows, cols] = (-0.5 * rho + 0.5 * tau * d_row.float()) / eps
    log_k[rows, :cols] = (-0.5 * rho - 0.5 * tau * d_col.float()) / eps
    log_r = log_k.new_full((rows + 1,), -math.log(max(1, rows)))
    log_c = log_k.new_full((cols + 1,), -math.log(max(1, cols)))
    log_r[rows] = log_c[cols] = math.log(2.0)
    return log_sinkhorn(log_k, log_r, log_c, iters=iters).exp_().to(c_hat.dtype)


def _norm_weyl(weights):
    count, dev = weights.numel(), weights.device
    prob = weights.detach().double().clamp_min(0.0)
    total = prob.sum()
    prob = torch.where(total > 1e-12, prob / total.clamp_min(1e-12), 1.0 / count)
    weyl = torch.remainder((torch.arange(count, device=dev, dtype=_F64) + 0.5) * PHI1, 1.0)
    return prob, torch.argsort(weyl, descending=True, stable=True)


def _rank_by(order, key):
    return order[torch.argsort(key[order], descending=True, stable=True)]


def _add_rem(quotas, order, total):
    rem = int(total) - quotas.sum()
    return quotas.scatter_add_(
        0, order, (torch.arange(quotas.numel(), device=quotas.device, dtype=_LONG) < rem.clamp_min(0)).to(_LONG)
    )


@torch.no_grad()
def hamilton_quotas(total: int, weights: torch.Tensor, *, active_scores=None, min_one_when_feasible=True):
    """GPU-vectorized largest-remainder Hamilton integer quotas."""
    count, dev = weights.numel(), weights.device
    if count == 0 or total <= 0:
        return torch.zeros(count, dtype=_LONG, device=dev)
    prob, order = _norm_weyl(weights)
    if min_one_when_feasible and total >= count:
        rem = int(total) - count
        if rem == 0:
            return torch.ones(count, dtype=_LONG, device=dev)
        excess = (prob * total - 1.0).clamp_min(0.0)
        ex_sum = excess.sum()
        scaled = torch.where(ex_sum > 1e-12, excess * (rem / ex_sum.clamp_min(1e-12)), prob * rem)
        quotas, frac = (
            torch.ones(count, dtype=_LONG, device=dev) + torch.floor(scaled).long(),
            scaled - torch.floor(scaled),
        )
    else:
        raw = prob * total
        quotas, frac = torch.floor(raw).long(), raw - torch.floor(raw)
    if active_scores is not None:
        order = _rank_by(order, active_scores.detach().to(dev, _F64).reshape(count))
    return _add_rem(quotas, _rank_by(order, frac), total)


@torch.no_grad()
def allocate_deficit_quotas(proto_w: torch.Tensor, w_fake_ema: torch.Tensor, n_slots: int):
    """Allocate slots prioritizing starved prototypes by mass deficit."""
    count, dev = proto_w.numel(), proto_w.device
    if count == 0 or n_slots <= 0:
        return torch.zeros(count, device=dev, dtype=_LONG)
    prob, order = _norm_weyl(proto_w)
    deficit = (proto_w.detach() - w_fake_ema.detach()).double()
    if n_slots < count:
        order = _rank_by(_rank_by(order, prob), deficit)
        return torch.zeros(count, device=dev, dtype=_LONG).scatter_(
            0, order, (torch.arange(count, device=dev, dtype=_LONG) < n_slots).to(_LONG)
        )
    expected = prob * n_slots
    quotas = torch.floor(expected).to(_LONG)
    return _add_rem(quotas, _rank_by(_rank_by(order, deficit), expected - quotas.double()), n_slots)


__all__ = [
    "PHI1",
    "PHI2",
    "allocate_deficit_quotas",
    "born_infeld_cost",
    "co_observed_born_infeld_cost",
    "co_observed_cdist",
    "co_observed_sq_dist",
    "fp32_tikhonov_ns_2d",
    "fp32_tikhonov_ns_batched",
    "hamilton_quotas",
    "log_sinkhorn",
    "mantissa_exponent_normalize",
    "me_unit_rows",
    "power_principal_axis",
    "safe_cdist",
    "schatten6_decay_batched",
    "sinkhorn_with_slack",
    "smoothstep01",
    "solve_nonascent_multipliers",
    "solve_spd_cholesky",
    "stable_rank_power",
    "sym_eigensplit_halley",
    "sym_inv_sqrt_ns",
    "weyl_rademacher",
    "zero_pinv_project_nonascent",
]
