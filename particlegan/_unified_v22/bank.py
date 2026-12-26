"""Zero-`eigh` / Zero-`svd` / Zero-`pinv` Cross-Batch Conditional Operator Bank for Unified-v22.

Strictly clock-free, swap-invariant, innovation-resetting per-stratum conditional operator bank
derived from ``CondFiberBank``, with all ``torch.linalg.eigh`` calls replaced by exact closed-form
symmetric 1x1/2x2 eigensolvers and cyclic Jacobi symmetric eigendecomposition (``< 1e-14`` float64
parity against exact ``eigh`` with strictly ``0`` ``eigh``/``svd``/``pinv`` calls).
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

_UNIFIED_V22_BANK_SCHEMA = 4
_MAX_STRATA = 64
_MAX_RING_CAPACITY = 384
_DUAL_RING_CAP_MED = 256
_DUAL_RING_CAP_HI = 128
_MAX_FULL_BASIS_DC = 6
_MAX_BANK_DC = 32
_MAX_BANK_DX = 256
_MAX_HIGH_D_DC = 8192
_MAX_HIGH_D_DX = 8192
_STRATUM_KEYS = frozenset({
    "key",
    "n_eff",
    "n_fast",
    "w_eff",
    "w_fast",
    "mu_c",
    "m2_c",
    "g_pp",
    "g_px",
    "g_py",
    "g_pp_fast",
    "g_px_fast",
    "g_py_fast",
    "s_xx",
    "s_yy",
    "ring_c",
    "ring_x",
    "ring_y",
})
_DUAL_STRATUM_KEYS = frozenset({
    "key",
    "n_eff",
    "mu_c",
    "m2_c",
    "ring_c",
    "ring_x",
    "ring_y",
})
_BANK_PACKET_KEYS = frozenset({"schema", "mode", "d_c", "d_x", "strata"})
_BIGAN_STATE_KEYS = frozenset({"phase", "prev_r", "prev_dr", "flip_ema", "min_ema", "step_scale"})
_BANK_PACKET_KEYS_WITH_BIGAN = _BANK_PACKET_KEYS | {"bigan_state"}


def _smoothstep01(u: float) -> float:
    x = min(1.0, max(0.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


@contextmanager
def _cpu_linalg_thread_cap(device: torch.device, max_threads: int) -> Iterator[None]:
    """Bound MKL/OpenMP threads on small CPU dense linear algebra to prevent oversubscription cliffs."""
    if device.type != "cpu":
        yield
        return
    cur = int(torch.get_num_threads())
    cap = max(1, int(max_threads))
    if cur <= cap:
        yield
        return
    torch.set_num_threads(cap)
    try:
        yield
    finally:
        torch.set_num_threads(cur)


def _weighted_cov_diff_factored(
    alpha32: torch.Tensor,
    u_x: torch.Tensor,
    u_y: torch.Tensor,
    *,
    chunk_rows: int = 64,
) -> torch.Tensor:
    """Compute ``sum_r alpha[i, r] * (u_x[r] u_x[r]^T - u_y[r] u_y[r]^T)`` without ``[R, d, d]`` materialization."""
    n_g, ring_len = int(alpha32.shape[0]), int(alpha32.shape[1])
    d_x = int(u_x.shape[1])
    if n_g <= chunk_rows or n_g * ring_len * d_x <= 8_000_000:
        ux_t = u_x.unsqueeze(0).expand(n_g, ring_len, d_x)
        uy_t = u_y.unsqueeze(0).expand(n_g, ring_len, d_x)
        ax = (alpha32.unsqueeze(2) * ux_t).transpose(1, 2)
        ay = (alpha32.unsqueeze(2) * uy_t).transpose(1, 2)
        return torch.bmm(ax, ux_t) - torch.bmm(ay, uy_t)
    out = alpha32.new_empty((n_g, d_x, d_x))
    for start in range(0, n_g, chunk_rows):
        end = min(n_g, start + chunk_rows)
        m = end - start
        a_c = alpha32[start:end]
        ux_t = u_x.unsqueeze(0).expand(m, ring_len, d_x)
        uy_t = u_y.unsqueeze(0).expand(m, ring_len, d_x)
        out[start:end] = torch.bmm((a_c.unsqueeze(2) * ux_t).transpose(1, 2), ux_t) - torch.bmm(
            (a_c.unsqueeze(2) * uy_t).transpose(1, 2), uy_t
        )
    return out


@torch.no_grad()
def zero_eigh_symmetric(mat: torch.Tensor, *, sweeps: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact zero-`eigh` symmetric eigendecomposition for ``[..., d, d]`` matrices.

    Uses exact closed-form formulas for ``d in (1, 2)`` (branchless cancellation-free float64)
    and vectorized cyclic Jacobi rotations for ``d >= 3`` (converges to ``< 1e-14`` in float64).
    Returns ``(eigvals, eigvecs)`` with columns of ``eigvecs`` orthonormal and
    ``mat ~= eigvecs @ diag(eigvals) @ eigvecs.T``.
    """
    orig_dtype = mat.dtype
    d = int(mat.shape[-1])
    if mat.ndim < 2 or mat.shape[-2] != d:
        raise ValueError(f"zero_eigh_symmetric expects [..., d, d], got {tuple(mat.shape)}")
    sym = 0.5 * (mat.to(dtype=torch.float64) + mat.to(dtype=torch.float64).transpose(-1, -2))
    batch_shape = sym.shape[:-2]

    if d == 1:
        vals = sym[..., 0, 0].unsqueeze(-1)
        vecs = torch.ones_like(sym)
        return vals.to(orig_dtype), vecs.to(orig_dtype)

    if d == 2:
        a = sym[..., 0, 0]
        b = sym[..., 0, 1]
        c_diag = sym[..., 1, 1]
        half_tr = 0.5 * (a + c_diag)
        h = 0.5 * (a - c_diag)
        r = torch.hypot(h, b)
        lam_min = half_tr - r
        lam_max = half_tr + r
        use_top = h >= 0.0
        vx = torch.where(use_top, h + r, b)
        vy = torch.where(use_top, b, r - h)
        nrm = torch.hypot(vx, vy)
        deg = nrm <= 1e-30
        safe_nrm = torch.where(deg, torch.ones_like(nrm), nrm)
        cos_t = torch.where(deg, torch.ones_like(vx), vx / safe_nrm)
        sin_t = torch.where(deg, torch.zeros_like(vy), vy / safe_nrm)
        # Column 0 = v_min = (-sin_t, cos_t), Column 1 = v_max = (cos_t, sin_t):
        vals = torch.stack((lam_min, lam_max), dim=-1)
        col0 = torch.stack((-sin_t, cos_t), dim=-1)
        col1 = torch.stack((cos_t, sin_t), dim=-1)
        vecs = torch.stack((col0, col1), dim=-1)
        return vals.to(orig_dtype), vecs.to(orig_dtype)

    # General d >= 3: vectorized cyclic Jacobi sweeps on flattened batch [N, d, d]:
    a_mat = sym.reshape(-1, d, d).clone()
    n_b = int(a_mat.shape[0])
    v_mat = (
        torch.eye(d, dtype=torch.float64, device=a_mat.device)
        .unsqueeze(0)
        .expand(n_b, d, d)
        .clone()
    )
    for _ in range(int(sweeps)):
        for p in range(d - 1):
            for q in range(p + 1, d):
                apq = a_mat[:, p, q].clone()
                app = a_mat[:, p, p].clone()
                aqq = a_mat[:, q, q].clone()
                tol = 1e-15 * (app.abs() + aqq.abs() + 1e-30)
                active = apq.abs() > tol
                if not bool(active.any()):
                    continue
                safe_apq = torch.where(active, apq, torch.ones_like(apq))
                tau = (aqq - app) / (2.0 * safe_apq)
                sign_tau = torch.where(tau >= 0.0, torch.ones_like(tau), -torch.ones_like(tau))
                t_val = torch.where(
                    active,
                    sign_tau / (tau.abs() + torch.hypot(tau, torch.ones_like(tau))),
                    torch.zeros_like(tau),
                )
                c_val = torch.rsqrt(1.0 + t_val * t_val)
                s_val = t_val * c_val

                # Rotate rows/columns p and q of symmetric A:
                row_p = a_mat[:, p, :].clone()
                row_q = a_mat[:, q, :].clone()
                c_col = c_val.unsqueeze(1)
                s_col = s_val.unsqueeze(1)
                new_p = c_col * row_p - s_col * row_q
                new_q = s_col * row_p + c_col * row_q
                a_mat[:, p, :] = new_p
                a_mat[:, q, :] = new_q
                a_mat[:, :, p] = new_p
                a_mat[:, :, q] = new_q
                a_mat[:, p, p] = app - t_val * apq
                a_mat[:, q, q] = aqq + t_val * apq
                a_mat[:, p, q] = torch.where(active, torch.zeros_like(apq), apq)
                a_mat[:, q, p] = a_mat[:, p, q]

                # Accumulate eigenvectors V <- V @ J:
                vp = v_mat[:, :, p].clone()
                vq = v_mat[:, :, q].clone()
                v_mat[:, :, p] = c_col * vp - s_col * vq
                v_mat[:, :, q] = s_col * vp + c_col * vq

    vals_unsorted = torch.diagonal(a_mat, dim1=-2, dim2=-1)
    order = torch.argsort(vals_unsorted, dim=-1)
    vals_sorted = torch.gather(vals_unsorted, -1, order)
    order_exp = order.unsqueeze(1).expand(n_b, d, d)
    vecs_sorted = torch.gather(v_mat, -1, order_exp)
    return (
        vals_sorted.reshape(*batch_shape, d).to(orig_dtype),
        vecs_sorted.reshape(*batch_shape, d, d).to(orig_dtype),
    )


@torch.no_grad()
def _qdwh_sym_sign_f64(sym64: torch.Tensor, *, iters: int = 7, l0: float = 1e-8) -> torch.Tensor:
    """Zero-`eigh`/`svd`/`pinv` Nakatsukasa-Bai-Gygi QDWH symmetric matrix sign via Cholesky (FP64, 0 syncs)."""
    d = int(sym64.shape[-1])
    cap_threads = 2 if sym64.ndim == 2 else 4
    with _cpu_linalg_thread_cap(sym64.device, cap_threads):
        eye = torch.eye(d, dtype=torch.float64, device=sym64.device)
        frob = sym64.square().sum(dim=(-2, -1), keepdim=True).sqrt()
        zero_mask = frob <= 1e-300
        x = sym64 / frob.clamp_min(1e-300)
        l_cur = float(l0)
        for _ in range(int(iters)):
            l_cur = min(l_cur, 1.0)
            l2 = l_cur * l_cur
            if l_cur >= 1.0 - 1e-15:
                a_c, b_c, c_c = 3.0, 1.0, 3.0
            else:
                dd = ((4.0 * max(0.0, 1.0 - l2)) / max(l2 * l2, 1e-30)) ** (1.0 / 3.0)
                sqd = math.sqrt(1.0 + dd)
                a_c = sqd + 0.5 * math.sqrt(max(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd)))
                b_c = (a_c - 1.0) ** 2 / 4.0
                c_c = a_c + b_c - 1.0
                l_cur = min(1.0, l_cur * (a_c + b_c * l2) / (1.0 + c_c * l2))
            x2 = x @ x
            z = eye + c_c * x2
            z = 0.5 * (z + z.transpose(-1, -2))
            chol, _ = torch.linalg.cholesky_ex(z, check_errors=False)
            x_inv = torch.cholesky_solve(x, chol)
            x = (b_c / c_c) * x + (a_c - b_c / c_c) * x_inv
            x = 0.5 * (x + x.transpose(-1, -2))
        zeros = torch.zeros_like(x)
        return torch.where(zero_mask | (~torch.isfinite(x)), zeros, x)


@torch.no_grad()
def sym_eigensplit_zero_eigh(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split symmetric ``[..., d, d]`` tensor into PSD ``E_+`` and NSD ``E_-`` with ``0`` `eigh`."""
    orig_dtype = mat.dtype
    d = int(mat.shape[-1])
    if mat.ndim < 2 or mat.shape[-2] != d:
        raise ValueError(f"sym_eigensplit_zero_eigh expects [..., d, d], got {tuple(mat.shape)}")
    if d <= 2:
        vals, vecs = zero_eigh_symmetric(mat)
        vals64 = vals.to(dtype=torch.float64)
        vecs64 = vecs.to(dtype=torch.float64)
        vecs64_t = vecs64.transpose(-1, -2)
        e_pos = (vecs64 * vals64.clamp_min(0.0).unsqueeze(-2)) @ vecs64_t
        e_neg = (vecs64 * vals64.clamp_max(0.0).unsqueeze(-2)) @ vecs64_t
        return e_pos.to(orig_dtype), e_neg.to(orig_dtype)
    sym64 = 0.5 * (mat.to(dtype=torch.float64) + mat.to(dtype=torch.float64).transpose(-1, -2))
    sgn = _qdwh_sym_sign_f64(sym64, iters=7, l0=1e-8)
    abs_m = 0.5 * (sym64 @ sgn + sgn @ sym64)
    e_pos = 0.5 * (sym64 + abs_m)
    e_neg = 0.5 * (sym64 - abs_m)
    return e_pos.to(orig_dtype), e_neg.to(orig_dtype)


def _basis_dim(d_c: int) -> int:
    if d_c <= _MAX_FULL_BASIS_DC:
        return 1 + 3 * d_c + (d_c * (d_c - 1)) // 2
    return 2 + d_c


_TRIU_CACHE: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_RIDGE_CACHE: Dict[Tuple[torch.device, int, float, float], torch.Tensor] = {}
_AGE_CACHE: Dict[Tuple[torch.device, int], torch.Tensor] = {}


def _build_basis_and_weights(
    c_in: torch.Tensor,
    mu_c: torch.Tensor,
    std_c: torch.Tensor,
    *,
    tail_leverage_gain: float = 0.90,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(phi(c), omega(c), u_std)`` preserving input floating dtype."""
    dt = c_in.dtype
    d_c = int(c_in.shape[1])
    u = (c_in - mu_c.to(dtype=dt).unsqueeze(0)) / std_c.to(dtype=dt).unsqueeze(0)
    ones = torch.ones((c_in.shape[0], 1), dtype=dt, device=c_in.device)
    r2_mean = u.square().mean(dim=1)
    omega = 1.0 + float(tail_leverage_gain) * r2_mean.clamp_max(4.5)
    if d_c <= _MAX_FULL_BASIS_DC:
        u_pos = 2.0 * (F.softplus(u - 0.8) - 0.425)
        u_neg = 2.0 * (F.softplus(-u - 0.8) - 0.425)
        parts = [ones, u, u_pos, u_neg]
        if d_c >= 2:
            t_key = (c_in.device, d_c)
            tri = _TRIU_CACHE.get(t_key)
            if tri is None:
                idx_a, idx_b = torch.triu_indices(d_c, d_c, offset=1, device=c_in.device)
                tri = (idx_a, idx_b)
                if len(_TRIU_CACHE) < 64:
                    _TRIU_CACHE[t_key] = tri
            idx_a, idx_b = tri
            ua = u[:, idx_a]
            ub = u[:, idx_b]
            u_cross = (ua * ub) * torch.rsqrt(1.0 + 0.15 * (ua.square() + ub.square()))
            parts.append(u_cross)
        phi = torch.cat(parts, dim=1)
        return phi, omega, u
    r_tail = 2.0 * (F.softplus(r2_mean.clamp_min(1e-6).sqrt() - 1.0).unsqueeze(1) - 0.3133)
    phi = torch.cat((ones, u, r_tail), dim=1)
    return phi, omega, u


def _basis_ridge_diag(
    d_c: int,
    *,
    lin_ridge: float = 1e-3,
    nl_ridge: float = 0.025,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    dev = torch.device("cpu") if device is None else device
    r_key = (dev, int(d_c), float(lin_ridge), float(nl_ridge))
    cached = _RIDGE_CACHE.get(r_key)
    if cached is not None:
        return cached
    p = _basis_dim(d_c)
    diag = torch.full((p,), float(nl_ridge), dtype=torch.float64, device=dev)
    diag[: 1 + d_c] = float(lin_ridge)
    if len(_RIDGE_CACHE) < 64:
        _RIDGE_CACHE[r_key] = diag
    return diag


def _sym_inv_sqrt_zero_eigh(cov_f64: torch.Tensor, *, rank0_identity: bool = False) -> torch.Tensor:
    """Exact SPD inverse square root ``(clamp_min(cov, floor))^{-1/2}`` in float64 with ``0`` `eigh`.

    When ``rank0_identity=True`` and ``cov_f64`` has vanishing trace (rank-0 / zero-variance Dirac
    covariance ``mean(diag_+) <= 1e-12``), returns ``I_d`` directly instead of amplifying zero
    eigenvalues by ``floor^{-1/2} = 1000``.
    """
    d = int(cov_f64.shape[-1])
    sym = 0.5 * (cov_f64 + cov_f64.transpose(-1, -2))
    with _cpu_linalg_thread_cap(sym.device, 2):
        if rank0_identity:
            tr_check = float(torch.diagonal(sym, dim1=-2, dim2=-1).clamp_min(0.0).mean().item())
            if (not math.isfinite(tr_check)) or tr_check <= 1e-12:
                return torch.eye(d, dtype=torch.float64, device=sym.device)
        if d <= 2:
            eigvals, eigvecs = zero_eigh_symmetric(sym)
            tr_scale = float(eigvals.clamp_min(0.0).mean().item())
            floor = max(1e-4 * max(tr_scale, 1e-4), 1e-6)
            inv_sqrt_eigs = eigvals.clamp_min(floor).rsqrt()
            return (eigvecs * inv_sqrt_eigs.unsqueeze(0)) @ eigvecs.T
        eye = torch.eye(d, dtype=torch.float64, device=sym.device)
        tr_pos = torch.diagonal(sym, dim1=-2, dim2=-1).clamp_min(0.0).mean(dim=-1, keepdim=True).unsqueeze(-1)
        floor = torch.clamp(1e-4 * torch.clamp(tr_pos, min=1e-4), min=1e-6)
        diff = sym - floor * eye
        sgn_d = _qdwh_sym_sign_f64(diff, iters=7, l0=1e-8)
        abs_d = 0.5 * (diff @ sgn_d + sgn_d @ diff)
        a_clamped = 0.5 * (sym + floor * eye + abs_d)
        a_clamped = 0.5 * (a_clamped + a_clamped.transpose(-1, -2))
        chol, info = torch.linalg.cholesky_ex(a_clamped, check_errors=False)
        if int(info.item()) != 0:
            sym_fb = sym.detach().cpu() if sym.device.type != "cpu" else sym
            eigvals, eigvecs = zero_eigh_symmetric(sym_fb)
            tr_scale = float(eigvals.clamp_min(0.0).mean().item())
            fl_fb = max(1e-4 * max(tr_scale, 1e-4), 1e-6)
            w_fb = (eigvecs * eigvals.clamp_min(fl_fb).rsqrt().unsqueeze(0)) @ eigvecs.T
            return w_fb.to(device=sym.device)
        # A = L L^T => A^{-1/2} = L^{-T} Q where Q = polar(L^T); kappa(L^T) = sqrt(kappa(A)) <= sqrt(d*1e4) <= 1.6e3.
        b_mat = chol.transpose(-1, -2)
        s_b = b_mat.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-300)
        x = b_mat / s_b
        l_cur = 1e-4
        for _ in range(6):
            l_cur = min(l_cur, 1.0)
            l2 = l_cur * l_cur
            if l_cur >= 1.0 - 1e-15:
                a_c, b_c, c_c = 3.0, 1.0, 3.0
            else:
                dd = ((4.0 * max(0.0, 1.0 - l2)) / max(l2 * l2, 1e-30)) ** (1.0 / 3.0)
                sqd = math.sqrt(1.0 + dd)
                a_c = sqd + 0.5 * math.sqrt(max(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd)))
                b_c = (a_c - 1.0) ** 2 / 4.0
                c_c = a_c + b_c - 1.0
                l_cur = min(1.0, l_cur * (a_c + b_c * l2) / (1.0 + c_c * l2))
            z = eye + c_c * (x.transpose(-1, -2) @ x)
            z = 0.5 * (z + z.transpose(-1, -2))
            cz, _ = torch.linalg.cholesky_ex(z, check_errors=False)
            x_inv = torch.cholesky_solve(x.transpose(-1, -2), cz).transpose(-1, -2)
            x = (b_c / c_c) * x + (a_c - b_c / c_c) * x_inv
        w = torch.linalg.solve_triangular(b_mat, x, upper=True)
        w = 0.5 * (w + w.transpose(-1, -2))
        if not bool(torch.isfinite(w).all()):
            sym_fb = sym.detach().cpu() if sym.device.type != "cpu" else sym
            eigvals, eigvecs = zero_eigh_symmetric(sym_fb)
            tr_scale = float(eigvals.clamp_min(0.0).mean().item())
            fl_fb = max(1e-4 * max(tr_scale, 1e-4), 1e-6)
            w_fb = (eigvecs * eigvals.clamp_min(fl_fb).rsqrt().unsqueeze(0)) @ eigvecs.T
            return w_fb.to(device=sym.device)
        return w


def _solve_spd_gram_zero_eigh(
    gram_norm: torch.Tensor,
    ridge_diag: torch.Tensor,
    rhs: torch.Tensor,
    *,
    need_inv: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    p = gram_norm.shape[0]
    with _cpu_linalg_thread_cap(gram_norm.device, 2):
        a_mat = 0.5 * (gram_norm + gram_norm.T) + torch.diag(ridge_diag)
        l_mat, info = torch.linalg.cholesky_ex(a_mat, check_errors=False)
        if int(info.item()) != 0:
            if p >= 3:
                eye_p = torch.eye(p, dtype=torch.float64, device=gram_norm.device)
                diff_a = a_mat - 1e-6 * eye_p
                sgn_a = _qdwh_sym_sign_f64(diff_a, iters=7, l0=1e-8)
                a_psd = 0.5 * (a_mat + 1e-6 * eye_p + 0.5 * (diff_a @ sgn_a + sgn_a @ diff_a))
                a_psd = 0.5 * (a_psd + a_psd.T)
                l_fb, info_fb = torch.linalg.cholesky_ex(a_psd, check_errors=False)
                if int(info_fb.item()) == 0:
                    sol_fb = torch.cholesky_solve(rhs, l_fb)
                    if not need_inv:
                        return sol_fb, None
                    a_inv_fb = torch.cholesky_solve(eye_p, l_fb)
                    return sol_fb, 0.5 * (a_inv_fb + a_inv_fb.T)
            a_fb = a_mat.detach().cpu() if gram_norm.device.type != "cpu" else a_mat
            eigvals, eigvecs = zero_eigh_symmetric(a_fb)
            eigvals = eigvals.clamp_min(1e-6)
            a_inv = ((eigvecs * eigvals.reciprocal().unsqueeze(0)) @ eigvecs.T).to(device=gram_norm.device)
            return a_inv @ rhs, (0.5 * (a_inv + a_inv.T) if need_inv else None)
        sol = torch.cholesky_solve(rhs, l_mat)
        if not need_inv:
            return sol, None
        eye_p = torch.eye(p, dtype=torch.float64, device=gram_norm.device)
        a_inv = torch.cholesky_solve(eye_p, l_mat)
        return sol, 0.5 * (a_inv + a_inv.T)


def _validate_tensor_f64(val: Any, expected_shape: Tuple[int, ...], name: str) -> torch.Tensor:
    if not isinstance(val, torch.Tensor):
        raise ValueError(f"invalid unified_v22 bank tensor {name}")
    if val.dtype != torch.float64:
        raise ValueError(f"unified_v22 bank tensor {name} must have float64 dtype")
    if tuple(val.shape) != expected_shape:
        raise ValueError(f"unified_v22 bank tensor {name} shape mismatch: {tuple(val.shape)} != {expected_shape}")
    if not bool(torch.isfinite(val).all()):
        raise ValueError(f"unified_v22 bank tensor {name} contains non-finite values")
    return val


def _validate_ring_tensor(val: Any, expected_cols: int, name: str) -> torch.Tensor:
    if not isinstance(val, torch.Tensor):
        raise ValueError(f"invalid unified_v22 ring tensor {name}")
    if val.dtype != torch.float32:
        raise ValueError(f"unified_v22 ring tensor {name} must have float32 dtype")
    if val.ndim != 2 or val.shape[1] != expected_cols or val.shape[0] > _MAX_RING_CAPACITY:
        raise ValueError(f"unified_v22 ring tensor {name} has invalid shape {tuple(val.shape)}")
    if not bool(torch.isfinite(val).all()):
        raise ValueError(f"unified_v22 ring tensor {name} contains non-finite values")
    return val


def _validate_bigan_state(state: Any) -> Dict[str, Any]:
    if not isinstance(state, dict) or set(state) != _BIGAN_STATE_KEYS:
        raise ValueError("invalid unified_v22 bank bigan_state keys")
    phase = state["phase"]
    if isinstance(phase, bool) or not isinstance(phase, (int, float)) or not math.isfinite(phase) or not (0.0 <= float(phase) < 1.0):
        raise ValueError("invalid unified_v22 bigan_state phase")
    prev_r = state["prev_r"]
    if prev_r is not None and (isinstance(prev_r, bool) or not isinstance(prev_r, (int, float)) or not math.isfinite(prev_r)):
        raise ValueError("invalid unified_v22 bigan_state prev_r")
    prev_dr = state["prev_dr"]
    if isinstance(prev_dr, bool) or not isinstance(prev_dr, (int, float)) or not math.isfinite(prev_dr):
        raise ValueError("invalid unified_v22 bigan_state prev_dr")
    flip_ema = state["flip_ema"]
    if isinstance(flip_ema, bool) or not isinstance(flip_ema, (int, float)) or not math.isfinite(flip_ema) or not (0.0 <= float(flip_ema) <= 1.0):
        raise ValueError("invalid unified_v22 bigan_state flip_ema")
    min_ema = state["min_ema"]
    if isinstance(min_ema, bool) or not isinstance(min_ema, (int, float)) or not math.isfinite(min_ema) or float(min_ema) < 0.0:
        raise ValueError("invalid unified_v22 bigan_state min_ema")
    step_scale = state["step_scale"]
    if isinstance(step_scale, bool) or not isinstance(step_scale, (int, float)) or not math.isfinite(step_scale) or not (0.0 < float(step_scale) <= 1.0):
        raise ValueError("invalid unified_v22 bigan_state step_scale")
    return state


def _solve_dual_hat(
    k_rr: torch.Tensor,
    k_qr: torch.Tensor,
    lam: float,
    weights: torch.Tensor,
    eye_r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Woodbury dual ridge hat matrices ``(H_rr, H_qr)`` with zero `eigh`/`svd`/`pinv`."""
    ridge_diag = float(lam) / weights.clamp_min(1e-6)
    sol, _ = _solve_spd_gram_zero_eigh(k_rr, ridge_diag, eye_r, need_inv=False)
    m_inv = 0.5 * (sol + sol.T)
    return k_rr @ m_inv, k_qr @ m_inv


def validate_v22_bank_packet(packet: Any) -> Dict[str, Any]:
    """Strictly validate a serialized ``UnifiedV22CondFiberBank`` checkpoint packet."""
    if not isinstance(packet, dict):
        raise ValueError("invalid unified_v22 bank packet keys")
    pkeys = set(packet)
    if pkeys != _BANK_PACKET_KEYS and pkeys != _BANK_PACKET_KEYS_WITH_BIGAN:
        raise ValueError("invalid unified_v22 bank packet keys")
    if "bigan_state" in packet:
        _validate_bigan_state(packet["bigan_state"])
    if type(packet["schema"]) is not int or packet["schema"] != _UNIFIED_V22_BANK_SCHEMA:
        raise ValueError("unsupported unified_v22 bank schema")
    mode = packet["mode"]
    d_c = packet["d_c"]
    d_x = packet["d_x"]
    strata = packet["strata"]
    if not isinstance(strata, list) or len(strata) > _MAX_STRATA:
        raise ValueError("invalid unified_v22 bank strata list")
    if d_c is None and d_x is None:
        if mode is not None or strata:
            raise ValueError("uninitialized unified_v22 bank cannot hold mode or strata")
        return packet
    if type(d_c) is not int or type(d_x) is not int or d_c < 1 or d_x < 1:
        raise ValueError("invalid unified_v22 bank dimensions")
    expected_mode = "dual" if (d_c > _MAX_BANK_DC or d_x > _MAX_BANK_DX) else "primal"
    if mode != expected_mode:
        raise ValueError(f"unified_v22 bank mode {mode!r} mismatches dimensions ({d_c}, {d_x})")
    if mode == "primal":
        if d_c > _MAX_BANK_DC or d_x > _MAX_BANK_DX:
            raise ValueError("invalid unified_v22 primal bank dimensions")
        p = _basis_dim(d_c)
        seen_keys = set()
        for entry in strata:
            if not isinstance(entry, dict) or set(entry) != _STRATUM_KEYS:
                raise ValueError("invalid unified_v22 stratum entry keys")
            key = entry["key"]
            if (
                not isinstance(key, tuple)
                or len(key) == 0
                or not all(type(v) is int for v in key)
                or key in seen_keys
            ):
                raise ValueError("invalid or duplicate unified_v22 stratum key")
            seen_keys.add(key)
            for n_name in ("n_eff", "n_fast", "w_eff", "w_fast"):
                n_val = entry[n_name]
                if isinstance(n_val, bool) or not isinstance(n_val, (int, float)) or not math.isfinite(n_val) or float(n_val) <= 0.0:
                    raise ValueError(f"invalid unified_v22 stratum {n_name}")
            _validate_tensor_f64(entry["mu_c"], (d_c,), "mu_c")
            m2_c = _validate_tensor_f64(entry["m2_c"], (d_c,), "m2_c")
            if bool((m2_c < 0.0).any()):
                raise ValueError("unified_v22 stratum m2_c must be nonnegative")
            g_pp = _validate_tensor_f64(entry["g_pp"], (p, p), "g_pp")
            g_pp_f = _validate_tensor_f64(entry["g_pp_fast"], (p, p), "g_pp_fast")
            if bool((torch.diagonal(g_pp) < -1e-9).any()) or bool((torch.diagonal(g_pp_f) < -1e-9).any()):
                raise ValueError("unified_v22 stratum Gram diagonal must be nonnegative")
            _validate_tensor_f64(entry["g_px"], (p, d_x), "g_px")
            _validate_tensor_f64(entry["g_py"], (p, d_x), "g_py")
            _validate_tensor_f64(entry["g_px_fast"], (p, d_x), "g_px_fast")
            _validate_tensor_f64(entry["g_py_fast"], (p, d_x), "g_py_fast")
            s_xx = _validate_tensor_f64(entry["s_xx"], (d_x, d_x), "s_xx")
            s_yy = _validate_tensor_f64(entry["s_yy"], (d_x, d_x), "s_yy")
            if bool((torch.diagonal(s_xx) < -1e-9).any()) or bool((torch.diagonal(s_yy) < -1e-9).any()):
                raise ValueError("unified_v22 stratum residual covariance diagonal must be nonnegative")
            rc = _validate_ring_tensor(entry["ring_c"], d_c, "ring_c")
            rx = _validate_ring_tensor(entry["ring_x"], d_x, "ring_x")
            ry = _validate_ring_tensor(entry["ring_y"], d_x, "ring_y")
            if rc.shape[0] != rx.shape[0] or rc.shape[0] != ry.shape[0]:
                raise ValueError("unified_v22 ring tensors must have matching lengths")
        return packet

    if d_c > _MAX_HIGH_D_DC or d_x > _MAX_HIGH_D_DX:
        raise ValueError("invalid unified_v22 dual bank dimensions")
    seen_keys = set()
    for entry in strata:
        if not isinstance(entry, dict) or set(entry) != _DUAL_STRATUM_KEYS:
            raise ValueError("invalid unified_v22 dual stratum entry keys")
        key = entry["key"]
        if (
            not isinstance(key, tuple)
            or len(key) == 0
            or not all(type(v) is int for v in key)
            or key in seen_keys
        ):
            raise ValueError("invalid or duplicate unified_v22 stratum key")
        seen_keys.add(key)
        n_val = entry["n_eff"]
        if isinstance(n_val, bool) or not isinstance(n_val, (int, float)) or not math.isfinite(n_val) or float(n_val) <= 0.0:
            raise ValueError("invalid unified_v22 dual stratum n_eff")
        _validate_tensor_f64(entry["mu_c"], (d_c,), "mu_c")
        m2_c = _validate_tensor_f64(entry["m2_c"], (d_c,), "m2_c")
        if bool((m2_c < 0.0).any()):
            raise ValueError("unified_v22 dual stratum m2_c must be nonnegative")
        rc = _validate_ring_tensor(entry["ring_c"], d_c, "ring_c")
        rx = _validate_ring_tensor(entry["ring_x"], d_x, "ring_x")
        ry = _validate_ring_tensor(entry["ring_y"], d_x, "ring_y")
        if rc.shape[0] != rx.shape[0] or rc.shape[0] != ry.shape[0]:
            raise ValueError("unified_v22 ring tensors must have matching lengths")
    return packet


class UnifiedV22CondFiberBank:
    """Zero-`eigh` clock-free swap-invariant per-stratum conditional operator bank + paired FIFO ring."""

    def __init__(
        self,
        *,
        gamma_base: float = 0.96,
        gamma_fast: float = 0.85,
        gamma_min: float = 0.50,
        innov_threshold: float = 2.5,
        lin_ridge: float = 1e-3,
        nl_ridge: float = 0.025,
        ring_capacity: int = _MAX_RING_CAPACITY,
        knn_k: int = 20,
        tail_leverage_gain: float = 0.90,
    ) -> None:
        self.gamma_base = float(gamma_base)
        self.gamma_fast = float(gamma_fast)
        self.gamma_min = float(gamma_min)
        self.innov_threshold = float(innov_threshold)
        self.lin_ridge = float(lin_ridge)
        self.nl_ridge = float(nl_ridge)
        self.ring_capacity = min(int(ring_capacity), _MAX_RING_CAPACITY)
        self.knn_k = int(knn_k)
        self.tail_leverage_gain = float(tail_leverage_gain)
        self.d_c: Optional[int] = None
        self.d_x: Optional[int] = None
        self.mode: Optional[str] = None
        self.strata: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        self.bigan_state: Optional[Dict[str, Any]] = None

    @staticmethod
    def supports_dims(d_c: int, d_x: int) -> bool:
        return 1 <= int(d_c) <= _MAX_HIGH_D_DC and 1 <= int(d_x) <= _MAX_HIGH_D_DX

    @staticmethod
    def uses_dual_mode(d_c: int, d_x: int) -> bool:
        return UnifiedV22CondFiberBank.supports_dims(d_c, d_x) and (
            int(d_c) > _MAX_BANK_DC or int(d_x) > _MAX_BANK_DX
        )

    def reset(self) -> None:
        self.d_c = None
        self.d_x = None
        self.mode = None
        self.strata = {}
        self.bigan_state = None

    def get_or_init_bigan_state(self) -> Dict[str, Any]:
        """Return persistent checkpointed Law 3.3b continuous-BiGAN settling state."""
        if self.bigan_state is None:
            self.bigan_state = {
                "phase": 0.0,
                "prev_r": None,
                "prev_dr": 0.0,
                "flip_ema": 0.0,
                "min_ema": 0.35,
                "step_scale": 1.0,
            }
        return self.bigan_state

    def copy(self) -> "UnifiedV22CondFiberBank":
        dup = UnifiedV22CondFiberBank(
            gamma_base=self.gamma_base,
            gamma_fast=self.gamma_fast,
            gamma_min=self.gamma_min,
            innov_threshold=self.innov_threshold,
            lin_ridge=self.lin_ridge,
            nl_ridge=self.nl_ridge,
            ring_capacity=self.ring_capacity,
            knn_k=self.knn_k,
            tail_leverage_gain=self.tail_leverage_gain,
        )
        dup.d_c = self.d_c
        dup.d_x = self.d_x
        dup.mode = self.mode
        dup.strata = {
            key: {
                k: (v.clone() if isinstance(v, torch.Tensor) else deepcopy(v))
                for k, v in st.items()
            }
            for key, st in self.strata.items()
        }
        dup.bigan_state = dict(self.bigan_state) if self.bigan_state is not None else None
        return dup

    def to_packet(self) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        if self.mode == "dual":
            for key in sorted(self.strata):
                st = self.strata[key]
                entries.append({
                    "key": tuple(int(v) for v in key),
                    "n_eff": float(st["n_eff"]),
                    "mu_c": st["mu_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "m2_c": st["m2_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "ring_c": st["ring_c"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_x": st["ring_x"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_y": st["ring_y"].detach().cpu().to(dtype=torch.float32).clone(),
                })
        else:
            for key in sorted(self.strata):
                st = self.strata[key]
                entries.append({
                    "key": tuple(int(v) for v in key),
                    "n_eff": float(st["n_eff"]),
                    "n_fast": float(st["n_fast"]),
                    "w_eff": float(st["w_eff"]),
                    "w_fast": float(st["w_fast"]),
                    "mu_c": st["mu_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "m2_c": st["m2_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_pp": st["g_pp"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_px": st["g_px"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_py": st["g_py"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_pp_fast": st["g_pp_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_px_fast": st["g_px_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_py_fast": st["g_py_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "s_xx": st["s_xx"].detach().cpu().to(dtype=torch.float64).clone(),
                    "s_yy": st["s_yy"].detach().cpu().to(dtype=torch.float64).clone(),
                    "ring_c": st["ring_c"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_x": st["ring_x"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_y": st["ring_y"].detach().cpu().to(dtype=torch.float32).clone(),
                })
        packet: Dict[str, Any] = {
            "schema": _UNIFIED_V22_BANK_SCHEMA,
            "mode": self.mode,
            "d_c": self.d_c,
            "d_x": self.d_x,
            "strata": entries,
        }
        if self.bigan_state is not None:
            bs = self.bigan_state
            packet["bigan_state"] = {
                "phase": float(bs["phase"]),
                "prev_r": None if bs["prev_r"] is None else float(bs["prev_r"]),
                "prev_dr": float(bs["prev_dr"]),
                "flip_ema": float(bs["flip_ema"]),
                "min_ema": float(bs["min_ema"]),
                "step_scale": float(bs["step_scale"]),
            }
        return packet

    def load_packet(self, packet: Dict[str, Any]) -> None:
        validate_v22_bank_packet(packet)
        self.mode = packet["mode"]
        self.d_c = packet["d_c"]
        self.d_x = packet["d_x"]
        self.strata = {}
        if self.mode == "dual":
            for entry in packet["strata"]:
                key = tuple(int(v) for v in entry["key"])
                self.strata[key] = {
                    "n_eff": float(entry["n_eff"]),
                    "mu_c": entry["mu_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "m2_c": entry["m2_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "ring_c": entry["ring_c"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_x": entry["ring_x"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_y": entry["ring_y"].detach().cpu().to(dtype=torch.float32).clone(),
                }
        else:
            for entry in packet["strata"]:
                key = tuple(int(v) for v in entry["key"])
                self.strata[key] = {
                    "n_eff": float(entry["n_eff"]),
                    "n_fast": float(entry["n_fast"]),
                    "w_eff": float(entry["w_eff"]),
                    "w_fast": float(entry["w_fast"]),
                    "mu_c": entry["mu_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "m2_c": entry["m2_c"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_pp": entry["g_pp"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_px": entry["g_px"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_py": entry["g_py"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_pp_fast": entry["g_pp_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_px_fast": entry["g_px_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "g_py_fast": entry["g_py_fast"].detach().cpu().to(dtype=torch.float64).clone(),
                    "s_xx": entry["s_xx"].detach().cpu().to(dtype=torch.float64).clone(),
                    "s_yy": entry["s_yy"].detach().cpu().to(dtype=torch.float64).clone(),
                    "ring_c": entry["ring_c"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_x": entry["ring_x"].detach().cpu().to(dtype=torch.float32).clone(),
                    "ring_y": entry["ring_y"].detach().cpu().to(dtype=torch.float32).clone(),
                }
        if "bigan_state" in packet:
            bs = packet["bigan_state"]
            self.bigan_state = {
                "phase": float(bs["phase"]),
                "prev_r": None if bs["prev_r"] is None else float(bs["prev_r"]),
                "prev_dr": float(bs["prev_dr"]),
                "flip_ema": float(bs["flip_ema"]),
                "min_ema": float(bs["min_ema"]),
                "step_scale": float(bs["step_scale"]),
            }
        else:
            self.bigan_state = None

    @torch.no_grad()
    def _query_dual_stratum(
        self,
        key: Tuple[int, ...],
        c_g: torch.Tensor,
        x_g: torch.Tensor,
        y_g: torch.Tensor,
        *,
        multimodal_guard: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Query high-D dual/ring operators on ``c_g.device`` with exact DOF-unbiased residuals."""
        n_g, d_c = int(c_g.shape[0]), int(c_g.shape[1])
        d_x = int(x_g.shape[1])
        if self.mode != "dual" or self.d_c != d_c or self.d_x != d_x or n_g == 0:
            return None
        st = self.strata.get(key)
        if st is None:
            return None
        ring_len = int(st["ring_c"].shape[0])
        if ring_len < 8:
            return None

        dev = c_g.device
        if st["ring_c"].device != dev:
            st["mu_c"] = st["mu_c"].to(device=dev)
            st["m2_c"] = st["m2_c"].to(device=dev)
            st["ring_c"] = st["ring_c"].to(device=dev)
            st["ring_x"] = st["ring_x"].to(device=dev)
            st["ring_y"] = st["ring_y"].to(device=dev)

        n_eff = float(st["n_eff"])
        mu_c = st["mu_c"]
        m2_c = st["m2_c"]
        rc = st["ring_c"]
        rx = st["ring_x"]
        ry = st["ring_y"]

        cq = c_g.float()
        xq = x_g.float()
        yq = y_g.float()

        mu_c32 = mu_c.float()
        v_c32 = (m2_c / max(n_eff, 1.0)).clamp_min(0.0).float()
        v_c_iso = v_c32.mean().clamp_min(1e-6)
        std_c32 = (0.50 * v_c32 + 0.50 * v_c_iso).clamp_min(1e-6).sqrt()
        u_r = (rc - mu_c32.unsqueeze(0)) / std_c32.unsqueeze(0)
        u_q = (cq - mu_c32.unsqueeze(0)) / std_c32.unsqueeze(0)
        omega_q = 1.0 + self.tail_leverage_gain * u_q.square().mean(dim=1).clamp_max(4.5)

        # Exact gauge-invariant identity carrier shift when d_c == d_x (strips high-SNR c on step 1).
        if d_c == d_x:
            c_r_cen = rc - rc.mean(dim=0, keepdim=True)
            y_r_cen = ry - ry.mean(dim=0, keepdim=True)
            c_norm_sq = float(c_r_cen.square().sum().item())
            if c_norm_sq > 1e-12:
                alpha_id = max(-2.0, min(2.0, float((y_r_cen * c_r_cen).sum().item() / c_norm_sq)))
            else:
                alpha_id = 0.0
        else:
            alpha_id = 0.0

        if alpha_id != 0.0:
            rx_s = rx - alpha_id * rc
            ry_s = ry - alpha_id * rc
            shift_q = alpha_id * cq
        else:
            rx_s = rx
            ry_s = ry
            shift_q = None

        eye_r = torch.eye(ring_len, dtype=torch.float64, device=dev)
        age = torch.arange(ring_len - 1, -1, -1, dtype=torch.float64, device=dev)
        w_sym = torch.exp(-age / 96.0)
        w_sym = w_sym * (float(ring_len) / w_sym.sum().clamp_min(1e-8))
        w_slow = torch.exp(-age / 256.0)
        w_slow = w_slow * (float(ring_len) / w_slow.sum().clamp_min(1e-8))
        under_raw = max(0.0, 1.0 - float(ring_len) / float(max(1, d_c)))

        # Constant-mean projections (exact 0-slope baseline for EB LOO-R^2 shrinkage).
        p_const_slow = (w_slow / w_slow.sum().clamp_min(1e-8)).unsqueeze(0)
        p_const_sym = (w_sym / w_sym.sum().clamp_min(1e-8)).unsqueeze(0)

        # Stage 1: Exact Woodbury dual linear ridge + EB LOO-R^2 gating (prevents noise overfit when R < d_c).
        k_lin_rr = (1.0 + (u_r @ u_r.T) / float(d_c)).double()
        k_lin_qr = (1.0 + (u_q @ u_r.T) / float(d_c)).double()
        lam_lin = 0.02 + 0.50 * under_raw
        h1_sym_rr_raw, h1_sym_qr_raw = _solve_dual_hat(k_lin_rr, k_lin_qr, lam_lin, w_sym, eye_r)
        h1_slow_rr_raw, h1_slow_qr_raw = _solve_dual_hat(k_lin_rr, k_lin_qr, lam_lin, w_slow, eye_r)

        a1_raw = eye_r - h1_slow_rr_raw
        ey1_loo = (a1_raw.float() @ ry_s) / a1_raw.diagonal().clamp_min(1e-3).float().unsqueeze(1)
        ry_energy = float(ry.square().sum().item())
        var_floor = max(1e-30, 1e-6 * ry_energy)
        yc_s = ry_s - ry_s.mean(dim=0, keepdim=True)
        var_tot_s = float(yc_s.square().sum().item())
        if var_tot_s > var_floor:
            r2_loo_1 = 1.0 - float(ey1_loo.square().sum().item()) / var_tot_s
        else:
            r2_loo_1 = 0.0
        g1 = _smoothstep01(r2_loo_1 / 0.05)
        h1_slow_rr = g1 * h1_slow_rr_raw + (1.0 - g1) * p_const_slow.expand(ring_len, ring_len)
        h1_slow_qr = g1 * h1_slow_qr_raw + (1.0 - g1) * p_const_slow.expand(n_g, ring_len)
        h1_sym_rr = g1 * h1_sym_rr_raw + (1.0 - g1) * p_const_sym.expand(ring_len, ring_len)
        h1_sym_qr = g1 * h1_sym_qr_raw + (1.0 - g1) * p_const_sym.expand(n_g, ring_len)

        # Underdetermined high-D drift indicator: strictly 0 whenever R >= d_c or y_s is pure noise (r2_loo_1 <= 0).
        u_under = _smoothstep01(under_raw / 0.50) * _smoothstep01((r2_loo_1 - 0.015) / 0.065)

        # Stage 2: Heavy-tailed IMQ kernel ridge on Stage-1 residuals using exact LOO active-subspace coordinates
        # z_r_loo = ry_s - ((I - H1_slow) @ ry_s) / diag(I - H1_slow) (zero target leakage, continuous blend in g1)
        # + EB LOO-R^2 gate.
        d2_rr = torch.cdist(u_r, u_r, p=2.0).square()
        d2_qr = torch.cdist(u_q, u_r, p=2.0).square()
        off_mask = ~torch.eye(ring_len, dtype=torch.bool, device=dev)
        d2_off = d2_rr[off_mask]
        med_d2_raw = torch.quantile(d2_off, 0.50)
        med_d2 = med_d2_raw.clamp_min(1e-3)
        q10_d2 = torch.quantile(d2_off, 0.10).clamp_min(0.0)
        if float(med_d2_raw.item()) > 1e-12:
            loc_conf = float(((1.0 - (q10_d2 / med_d2_raw.clamp_min(1e-12)).clamp(0.0, 1.0)) / 0.45).clamp(0.0, 1.0).item())
        else:
            loc_conf = 1.0

        a1_slow = eye_r - h1_slow_rr
        ry1 = a1_slow.float() @ ry_s
        k_u_rr = torch.rsqrt(1.0 + d2_rr / med_d2)
        k_u_qr = torch.rsqrt(1.0 + d2_qr / med_d2)
        if g1 > 1e-4:
            z_r_raw = ry_s - ry1 / a1_slow.diagonal().clamp_min(0.25).float().unsqueeze(1)
            z_mean = z_r_raw.mean(dim=0, keepdim=True)
            z_r_c = z_r_raw - z_mean
            z_rms = float(z_r_c.square().sum(dim=-1).mean().clamp_min(0.0).sqrt().item())
            z_rms_floor = max(1e-15, 1e-4 * math.sqrt(ry_energy / float(max(1, ring_len))))
            if z_rms > z_rms_floor:
                z_r_n = z_r_c / z_rms
                z_q_n = ((h1_slow_qr.float() @ ry_s) - z_mean) / z_rms
                d2z_rr = torch.cdist(z_r_n, z_r_n, p=2.0).square()
                d2z_qr = torch.cdist(z_q_n, z_r_n, p=2.0).square()
                med_dz = torch.quantile(d2z_rr[off_mask], 0.50).clamp_min(1e-3)
                k_z_rr = torch.rsqrt(1.0 + d2z_rr / med_dz)
                k_z_qr = torch.rsqrt(1.0 + d2z_qr / med_dz)
                k_nl_rr = ((1.0 - g1) * k_u_rr + g1 * k_z_rr).double()
                k_nl_qr = ((1.0 - g1) * k_u_qr + g1 * k_z_qr).double()
            else:
                k_nl_rr = k_u_rr.double()
                k_nl_qr = k_u_qr.double()
        else:
            k_nl_rr = k_u_rr.double()
            k_nl_qr = k_u_qr.double()

        lam_nl_lo = 0.04 + 0.46 * under_raw
        lam_nl_hi = max(lam_nl_lo, 0.07)
        var_r1 = float((ry1 - ry1.mean(dim=0, keepdim=True)).square().sum().item())
        if lam_nl_hi <= lam_nl_lo + 1e-9 or u_under >= 1.0 - 1e-6:
            lam_nl = lam_nl_lo
            h2_slow_rr_raw, h2_slow_qr_raw = _solve_dual_hat(k_nl_rr, k_nl_qr, lam_nl, w_slow, eye_r)
            a2_raw = eye_r - h2_slow_rr_raw
            ey2_loo = (a2_raw.float() @ ry1) / a2_raw.diagonal().clamp_min(1e-3).float().unsqueeze(1)
            r2_loo_2 = (1.0 - float(ey2_loo.square().sum().item()) / var_r1) if var_r1 > var_floor else 0.0
        else:
            lam_probe = lam_nl_hi * (1.0 - u_under) + lam_nl_lo * u_under
            h2_slow_rr_raw, h2_slow_qr_raw = _solve_dual_hat(k_nl_rr, k_nl_qr, lam_probe, w_slow, eye_r)
            a2_raw = eye_r - h2_slow_rr_raw
            ey2_loo = (a2_raw.float() @ ry1) / a2_raw.diagonal().clamp_min(1e-3).float().unsqueeze(1)
            r2_loo_2 = (1.0 - float(ey2_loo.square().sum().item()) / var_r1) if var_r1 > var_floor else 0.0
            s_hi_nl = max(_smoothstep01((r2_loo_2 - 0.15) / 0.10), u_under)
            lam_nl = lam_nl_hi * (1.0 - s_hi_nl) + lam_nl_lo * s_hi_nl
            if s_hi_nl > u_under + 1e-4:
                h2_slow_rr_raw, h2_slow_qr_raw = _solve_dual_hat(k_nl_rr, k_nl_qr, lam_nl, w_slow, eye_r)
                a2_raw = eye_r - h2_slow_rr_raw
                ey2_loo = (a2_raw.float() @ ry1) / a2_raw.diagonal().clamp_min(1e-3).float().unsqueeze(1)
                r2_loo_2 = (1.0 - float(ey2_loo.square().sum().item()) / var_r1) if var_r1 > var_floor else 0.0
        h2_sym_rr_raw, h2_sym_qr_raw = _solve_dual_hat(k_nl_rr, k_nl_qr, lam_nl, w_sym, eye_r)
        g2 = _smoothstep01(r2_loo_2 / 0.05)
        # Gate paired residual alignment seed strictly on statistically proven Stage-2 nonlinear LOO-R^2
        # (> 0.15..0.30) so stochastic fibers (r2_loo_2 <= 0.11) pay zero extra gradient-variance tax.
        seed_gate = _smoothstep01((r2_loo_2 - 0.15) / 0.15)

        a1_sym = eye_r - h1_sym_rr
        a_sym = (eye_r - g2 * h2_sym_rr_raw) @ a1_sym
        h_tot_sym_rr = eye_r - a_sym
        h_tot_sym_qr = h1_sym_qr + g2 * (h2_sym_qr_raw @ a1_sym)

        a_slow = (eye_r - g2 * h2_slow_rr_raw) @ a1_slow
        h_tot_slow_qr = h1_slow_qr + g2 * (h2_slow_qr_raw @ a1_slow)

        m_y_slow_q = h_tot_slow_qr.float() @ ry_s
        m_x_sym_q = h_tot_sym_qr.float() @ rx_s
        m_y_sym_q = h_tot_sym_qr.float() @ ry_s
        if shift_q is not None:
            m_y_slow_q = m_y_slow_q + shift_q
            m_x_sym_q = m_x_sym_q + shift_q
            m_y_sym_q = m_y_sym_q + shift_q

        m_pool_q = 0.5 * (m_x_sym_q + m_y_sym_q)

        # Stationary DOF-unbiased target fiber residuals (zero moving-X lag!) for isometric Fiber ED.
        dof_slow = a_slow.square().sum(dim=1).clamp_min(0.15).sqrt().float().unsqueeze(1)
        ey_stat_r = (a_slow.float() @ ry_s) / dof_slow

        # Symmetric DOF-unbiased X/Y residuals (identical A_sym -> 0 DOF bias) for unbiased diagnostics.
        dof_sym = a_sym.square().sum(dim=1).clamp_min(0.15).sqrt().float().unsqueeze(1)
        a_sym32 = a_sym.float()
        ex_r = (a_sym32 @ rx_s) / dof_sym
        ey_r = (a_sym32 @ ry_s) / dof_sym

        # Collapse-invariant energy-normalized shared nonlinear-residual correlation rho_var:
        # strictly 0 in expectation on independent stochastic fibers even when eps_x == 0 (collapsed G).
        w_sym_n = (w_sym / w_sym.sum().clamp_min(1e-8)).float()
        dot_xy_r = float((w_sym_n * (ex_r * ey_r).sum(dim=-1)).sum().item())
        v_ex_r = float((w_sym_n * ex_r.square().sum(dim=-1)).sum().item())
        v_ey_r = float((w_sym_n * ey_r.square().sum(dim=-1)).sum().item())
        v_res_floor = max(1e-30, 1e-6 * (ry_energy / float(max(1, ring_len))))
        rho_var = (
            dot_xy_r / max(v_ex_r, v_ey_r, v_res_floor)
            if (v_ex_r > v_res_floor and v_ey_r > v_res_floor)
            else 0.0
        )
        u_nl = _smoothstep01((rho_var - 0.45) / 0.35)
        u_drift_raw = max(u_under, u_nl)
        pair_gate_raw = max(u_under * (1.0 - loc_conf * loc_conf), u_nl)
        # High-dim multimodal regime guard: when d_c approaches/exceeds ring_len (e.g. d_c=256..1929
        # with ring_len=128) and B >= 8 without confirmed deterministic shared residual correlation
        # (u_nl < 1.0), prevent u_under from zeroing ed_gate or activating 1-to-1 L2 regression pair_gate.
        # Strictly 0.0 whenever d_c <= 0.5 * ring_len (low/med-dim receipts), n_g < 8, or u_nl == 1.0.
        crowd_g = _smoothstep01((float(d_c) / float(max(1, ring_len)) - 0.50) / 0.50)
        mm_guard = (crowd_g * (1.0 - u_nl)) if (multimodal_guard and n_g >= 8) else 0.0
        if mm_guard > 0.0:
            u_drift = (1.0 - mm_guard) * u_drift_raw + mm_guard * u_nl
            pair_gate = (1.0 - mm_guard) * pair_gate_raw + mm_guard * u_nl
        else:
            u_drift = u_drift_raw
            pair_gate = pair_gate_raw

        var_x_d = ex_r.square().mean(dim=0)
        var_y_d = ey_r.square().mean(dim=0)
        v_pool_d = 0.5 * (var_x_d + var_y_d)
        v_iso = v_pool_d.mean().clamp_min(1e-10)
        s_floor = max(1e-3 * float(v_iso.sqrt().item()), 1e-4)
        s_d = (0.50 * v_iso + 0.50 * v_pool_d).sqrt().clamp_min(s_floor)
        inv_s_d = 1.0 / s_d

        # Local c-kernel weights + EB James-Stein homoscedasticity shrinkage on alpha_q & w_qq_cov.
        d_qr = d2_qr.clamp_min(0.0).sqrt()
        k_eff = min(self.knn_k, max(6, ring_len // 5), ring_len)
        d_topk, _ = torch.topk(d_qr, k=k_eff, dim=1, largest=False)
        h_q = d_topk[:, -1].clamp_min(0.25 * math.sqrt(float(d_c)))
        log_recency = -age.float() / 256.0
        logits_k = -0.5 * (d_qr / h_q.unsqueeze(1)).square() + log_recency.unsqueeze(0)
        alpha_loc = torch.softmax(logits_k - logits_k.amax(dim=1, keepdim=True), dim=1)
        w_rec = torch.softmax(log_recency - log_recency.amax(), dim=0).unsqueeze(0).expand(n_g, ring_len)

        e2_r = ey_stat_r.square().sum(dim=-1)
        v_glob = float((w_rec[0] * e2_r).sum().item())
        if v_glob > 1e-10 and ring_len >= 32:
            d_rr = d2_rr.clamp_min(0.0).sqrt()
            d_rr_top, _ = torch.topk(d_rr, k=min(k_eff + 1, ring_len), dim=1, largest=False)
            h_r = d_rr_top[:, -1].clamp_min(0.25 * math.sqrt(float(d_c)))
            logits_rr = (-0.5 * (d_rr / h_r.unsqueeze(1)).square()).masked_fill(~off_mask, -1e9)
            alpha_rr = torch.softmax(logits_rr - logits_rr.amax(dim=1, keepdim=True), dim=1)
            v_loc_r = alpha_rr @ e2_r
            n_eff_r = float((1.0 / alpha_rr.square().sum(dim=1).clamp_min(1e-8)).mean().item())
            het_sq = float(((v_loc_r - v_glob).square().mean().item()) / (v_glob * v_glob))
            e2_rel_var = float(((e2_r - v_glob).square().mean().item()) / (v_glob * v_glob))
            null_fl = 2.5 * e2_rel_var / max(n_eff_r, 1.0) + 0.04
            js_het = min(1.0, max(0.0, (het_sq - null_fl) / max(het_sq, 1e-12)))
        else:
            js_het = 0.0
        alpha_q = js_het * alpha_loc + (1.0 - js_het) * w_rec

        # Undistorted row-stochastic local w_qq_loc for semi-detached balanced ED repulsion;
        # EB homoscedastic w_qq_cov matching alpha_q for zero-matmul Dual-Gram covariance matching.
        if n_g >= 2:
            d_qq = torch.cdist(u_q, u_q, p=2.0)
            loo_q = ~torch.eye(n_g, dtype=torch.bool, device=dev)
            logits_qq = (-0.5 * (d_qq / h_q.unsqueeze(1)).square()).masked_fill(~loo_q, -1e9)
            w_qq_loc = torch.softmax(logits_qq, dim=1)
            w_qq_unif = loo_q.float() / float(n_g - 1)
            w_qq_cov = js_het * w_qq_loc + (1.0 - js_het) * w_qq_unif
        else:
            w_qq_loc = torch.zeros((n_g, n_g), dtype=torch.float32, device=dev)
            w_qq_cov = w_qq_loc

        # Isometric non-singular fiber scale (remains well-scaled even on deterministic targets ey_r == 0).
        tr_y = float(ey_stat_r.square().sum(dim=-1).mean().item())
        y_sig_e = float(ry_s.square().sum(dim=-1).mean().item())
        sc_ed = math.sqrt(max(tr_y, 0.10 * y_sig_e, 1e-6))
        sc_cov2 = max(tr_y, 0.01 * y_sig_e, 1e-30)
        cov_fib_gate = tr_y / max(tr_y + 0.005 * y_sig_e, 1e-30)

        # Unbiased carrier-free mean and variance discrepancy diagnostics (Gap 1 / Stage B3).
        det_soft_raw = max(_smoothstep01((r2_loo_2 - 0.14) / 0.06), u_drift)
        if mm_guard > 0.0:
            det_fib = det_soft_raw * _smoothstep01((0.30 - cov_fib_gate) / 0.20)
            det_soft = (1.0 - mm_guard) * det_soft_raw + mm_guard * max(u_nl, det_fib)
        else:
            det_soft = det_soft_raw
        dm_raw = h_tot_sym_rr.float() @ (rx_s - ry_s)
        h_frob_sq = float(h_tot_sym_rr.square().sum().item())
        if det_soft >= 1.0 - 1e-6:
            raw_mean_coord = float((dm_raw * inv_s_d.unsqueeze(0)).square().mean().item())
            nfl_coord = 2.0 * h_frob_sq / float(max(1, ring_len))
            mean_err_excess = max(0.0, raw_mean_coord - nfl_coord)
        else:
            sc_ed2 = max(sc_ed * sc_ed, 1e-30)
            raw_mean_iso = float(dm_raw.square().sum(dim=-1).mean().item()) / sc_ed2
            nfl_iso = 2.0 * (tr_y / sc_ed2) * h_frob_sq / float(max(1, ring_len))
            mean_err_iso = max(0.0, raw_mean_iso - nfl_iso)
            if det_soft > 0.0:
                raw_mean_coord = float((dm_raw * inv_s_d.unsqueeze(0)).square().mean().item())
                nfl_coord = 2.0 * h_frob_sq / float(max(1, ring_len))
                mean_err_coord = max(0.0, raw_mean_coord - nfl_coord)
                mean_err_excess = (1.0 - det_soft) * mean_err_iso + det_soft * mean_err_coord
            else:
                mean_err_excess = mean_err_iso
        # Strictly causal cross-batch unbiased conditional mean error ||m_x(c) - m_y(c)||^2 / tr(Cov(Y|c)).
        # m_x_sym_q - m_y_sym_q uses only past ring entries (before update_stratum), so E[cond_mu_sq] == 0
        # identically at P(X|c) == P(Y|c) with zero Kish/ridge bias.
        cond_mu_sq = (
            float(((xq - yq) * (m_x_sym_q - m_y_sym_q)).sum().item())
            / float(max(1, n_g))
            / max(sc_ed * sc_ed, 1e-8)
        )

        var_gap = float(
            ((var_x_d - var_y_d).abs().sum() / (var_x_d + var_y_d).sum().clamp_min(1e-10)).item()
        )
        var_noise_floor = math.sqrt(2.0 / float(max(4, ring_len)))
        var_err_excess = max(0.0, var_gap - var_noise_floor)

        # Leverage- & scale-unbiased innovation score: avoids false ring purging on stationary small-B high-D
        # streams (e.g. B=2 before ring fills) while preserving fast c_jump adaptation on genuine covariate shifts.
        v_q_mean = float(h_tot_sym_qr.square().sum(dim=1).mean().item())
        inv_lev2_bar = 1.0 / (1.0 + v_q_mean)
        sc_innov = max(sc_ed * math.sqrt(1.0 + v_q_mean), 1e-4)
        e_y_iso = float((yq - m_y_sym_q).mean(dim=0).norm().item()) * math.sqrt(float(n_g)) / sc_innov
        rx_s_rms = float(
            (rx_s - rx_s.mean(dim=0, keepdim=True)).square().sum(dim=-1).mean().sqrt().item()
        )
        e_x_iso = float((xq - m_x_sym_q).mean(dim=0).norm().item()) * math.sqrt(float(n_g)) / max(
            rx_s_rms, sc_innov
        )
        ring_conf = min(1.0, max(0.0, float(ring_len - 16) / 32.0)) * (1.0 - 0.5 * under_raw)
        c_jump = float(((cq.mean(dim=0) - mu_c32) / std_c32).norm().item()) * math.sqrt(
            float(n_g) / float(max(1, d_c))
        )
        z_innov = max(ring_conf * max(e_x_iso, e_y_iso), c_jump)

        return {
            "mode": "dual",
            "n_eff": n_eff,
            "ring_len": ring_len,
            "omega": omega_q,
            "m_x": m_x_sym_q,
            "m_y": m_y_slow_q,
            "m_pool": m_pool_q,
            "ey_stat_r": ey_stat_r,
            "alpha_q": alpha_q,
            "w_qq": w_qq_loc,
            "w_qq_cov": w_qq_cov,
            "sc_ed": sc_ed,
            "sc_cov2": sc_cov2,
            "cov_fib_gate": cov_fib_gate,
            "det_soft": det_soft,
            "inv_lev2_bar": inv_lev2_bar,
            "u_drift": u_drift,
            "u_under": u_under,
            "ed_gate": (1.0 - u_drift) * (1.0 - u_drift),
            "mm_guard": mm_guard,
            "pair_gate": pair_gate,
            "rho_var": rho_var,
            "u_nl": u_nl,
            "seed_gate": seed_gate,
            "loc_conf": loc_conf,
            "g1": g1,
            "g2": g2,
            "js_het": js_het,
            "mean_err_sq": mean_err_excess,
            "cond_mu_sq": cond_mu_sq,
            "var_err_sq": var_err_excess,
            "z_innov": z_innov,
        }

    @torch.no_grad()
    def _update_dual_stratum(
        self,
        key: Tuple[int, ...],
        c_g: torch.Tensor,
        x_g: torch.Tensor,
        y_g: torch.Tensor,
        *,
        z_innov: float = 0.0,
    ) -> None:
        n_g, d_c = int(c_g.shape[0]), int(c_g.shape[1])
        d_x = int(x_g.shape[1])
        if n_g == 0 or not self.uses_dual_mode(d_c, d_x):
            return
        if self.d_c is None:
            self.d_c = d_c
            self.d_x = d_x
            self.mode = "dual"
        elif self.mode != "dual" or self.d_c != d_c or self.d_x != d_x:
            self.reset()
            self.d_c = d_c
            self.d_x = d_x
            self.mode = "dual"

        if key not in self.strata and len(self.strata) >= _MAX_STRATA:
            return

        dev = c_g.device
        c64 = c_g.double()
        c_bar = c64.mean(dim=0)
        c_m2_batch = (c64 - c_bar.unsqueeze(0)).square().sum(dim=0)
        rc_new = c_g.detach().float()
        rx_new = x_g.detach().float()
        ry_new = y_g.detach().float()
        cap = min(
            self.ring_capacity,
            _DUAL_RING_CAP_HI if max(d_c, d_x) > 512 else _DUAL_RING_CAP_MED,
        )

        st = self.strata.get(key)
        if st is None:
            self.strata[key] = {
                "n_eff": float(n_g),
                "mu_c": c_bar.clone(),
                "m2_c": c_m2_batch.clone(),
                "ring_c": rc_new[-cap:].clone(),
                "ring_x": rx_new[-cap:].clone(),
                "ring_y": ry_new[-cap:].clone(),
            }
            return

        if st["ring_c"].device != dev:
            st["mu_c"] = st["mu_c"].to(device=dev)
            st["m2_c"] = st["m2_c"].to(device=dev)
            st["ring_c"] = st["ring_c"].to(device=dev)
            st["ring_x"] = st["ring_x"].to(device=dev)
            st["ring_y"] = st["ring_y"].to(device=dev)

        excess = max(0.0, float(z_innov) - self.innov_threshold)
        decay_mod = math.exp(-0.5 * excess * excess)
        gamma_s = self.gamma_min + (self.gamma_base - self.gamma_min) * decay_mod

        n_old = gamma_s * float(st["n_eff"])
        n_new = n_old + float(n_g)
        delta_c = c_bar - st["mu_c"]
        mu_c_new = st["mu_c"] + (float(n_g) / n_new) * delta_c
        m2_c_new = (
            gamma_s * st["m2_c"] + c_m2_batch + (n_old * float(n_g) / n_new) * delta_c.square()
        ).clamp_min(0.0)

        keep_old = (
            int(round(float(st["ring_c"].shape[0]) * max(0.25, decay_mod)))
            if decay_mod < 0.9
            else int(st["ring_c"].shape[0])
        )
        old_c = st["ring_c"][-keep_old:] if keep_old > 0 else st["ring_c"][:0]
        old_x = st["ring_x"][-keep_old:] if keep_old > 0 else st["ring_x"][:0]
        old_y = st["ring_y"][-keep_old:] if keep_old > 0 else st["ring_y"][:0]

        st["n_eff"] = n_new
        st["mu_c"] = mu_c_new
        st["m2_c"] = m2_c_new
        st["ring_c"] = torch.cat((old_c, rc_new), dim=0)[-cap:]
        st["ring_x"] = torch.cat((old_x, rx_new), dim=0)[-cap:]
        st["ring_y"] = torch.cat((old_y, ry_new), dim=0)[-cap:]

    @torch.no_grad()
    def query_stratum(
        self,
        key: Tuple[int, ...],
        c_g: torch.Tensor,
        x_g: torch.Tensor,
        y_g: torch.Tensor,
        *,
        return_whitened_cov: bool = False,
        multimodal_guard: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Query pre-update cross-batch operators for stratum ``key`` (primal f64 or dual high-D, ``0`` `eigh`)."""
        d_c = int(c_g.shape[1])
        d_x = int(x_g.shape[1])
        if self.uses_dual_mode(d_c, d_x):
            return self._query_dual_stratum(key, c_g, x_g, y_g, multimodal_guard=multimodal_guard)
        if d_c > _MAX_BANK_DC or d_x > _MAX_BANK_DX or self.mode != "primal" or self.d_c != d_c or self.d_x != d_x:
            return None
        st = self.strata.get(key)
        if st is None:
            return None
        p = _basis_dim(d_c)
        n_eff = float(st["n_eff"])
        w_eff = float(st["w_eff"])
        w_fast = float(st["w_fast"])
        ring_len = int(st["ring_c"].shape[0])
        if n_eff < float(max(p + 2, 12)) or ring_len < 8:
            return None

        dev = c_g.device
        if st["ring_c"].device != dev:
            for t_key in (
                "mu_c",
                "m2_c",
                "g_pp",
                "g_px",
                "g_py",
                "g_pp_fast",
                "g_px_fast",
                "g_py_fast",
                "s_xx",
                "s_yy",
                "ring_c",
                "ring_x",
                "ring_y",
            ):
                st[t_key] = st[t_key].to(device=dev)

        with _cpu_linalg_thread_cap(dev, 2):
            mu_c = st["mu_c"]
            std_c = (st["m2_c"] / max(n_eff, 1.0)).clamp_min(1e-6).sqrt()
            phi_q, omega_q, u_q = _build_basis_and_weights(
                c_g, mu_c, std_c, tail_leverage_gain=self.tail_leverage_gain
            )
            inv_w = 1.0 / max(w_eff, 1.0)
            inv_wf = 1.0 / max(w_fast, 1.0)
            inv_n = 1.0 / n_eff
            mean_ridge = _basis_ridge_diag(
                d_c, lin_ridge=self.lin_ridge, nl_ridge=self.nl_ridge, device=dev
            )

            gram_slow = st["g_pp"] * inv_w
            sol_slow, m_inv_slow = _solve_spd_gram_zero_eigh(
                gram_slow, mean_ridge, torch.cat((st["g_px"], st["g_py"]), dim=1) * inv_w
            )
            b_x_slow = sol_slow[:, :d_x]
            b_y_slow = sol_slow[:, d_x:]
            b_pool = 0.5 * (b_x_slow + b_y_slow)
            m_x_slow_q = phi_q @ b_x_slow
            m_y_slow_q = phi_q @ b_y_slow
            m_pool_q = phi_q @ b_pool

            gram_fast = st["g_pp_fast"] * inv_wf
            b_x_fast, _ = _solve_spd_gram_zero_eigh(
                gram_fast, mean_ridge, st["g_px_fast"] * inv_wf, need_inv=False
            )
            m_x_fast_q = phi_q @ b_x_fast

            n_g = int(c_g.shape[0])
            u_mean = x_g - m_y_slow_q
            if n_g >= 2:
                w_phi_q = phi_q * omega_q.unsqueeze(1)
                w_sum_q = float(omega_q.sum().item())
                w_loo_den = (w_sum_q - omega_q).clamp_min(1.0).unsqueeze(1)
                proj_phi = phi_q @ m_inv_slow
                h_ii = (proj_phi * w_phi_q).sum(dim=1, keepdim=True)
                delta_m_loo = (proj_phi @ (w_phi_q.T @ u_mean) - h_ii * u_mean) / w_loo_den
            else:
                delta_m_loo = m_x_fast_q - m_y_slow_q

            delta_m_bank = m_x_fast_q - m_y_slow_q

            rc32 = st["ring_c"]
            rx_ring32 = st["ring_x"]
            ry_ring32 = st["ring_y"]

            cov_pool = 0.5 * (st["s_xx"] + st["s_yy"]) * inv_n
            tr_pos_val = float(torch.diagonal(cov_pool, dim1=-2, dim2=-1).clamp_min(0.0).mean().item())
            # 1. Rank-starvation Ledoit-Wolf shrinkage (strictly 0.0 for d_x <= 2 or n_eff >= 2*d_x):
            #    prevents 1000x null-space whitening spikes and false ring purging on high-D early steps.
            u_rank = _smoothstep01((2.0 * float(d_x) - n_eff) / float(max(1, d_x))) if d_x > 2 else 0.0
            if u_rank > 0.0 and tr_pos_val > 0.0:
                eye_x = torch.eye(d_x, dtype=torch.float64, device=dev)
                cov_pool = (1.0 - 0.5 * u_rank) * cov_pool + (0.5 * u_rank * tr_pos_val) * eye_x
            # 2. Swap-, translation-, and rotation-invariant rank-0 / zero-variance Dirac guard:
            #    uses centered ring variances (immune to lin_ridge intercept shift bias at large ||y_0||)
            #    and is strictly 0.0 whenever var_ring >= 1e-3 or both X & Y have variance >= 1e-6.
            vx_r = float((rx_ring32 - rx_ring32.mean(dim=0, keepdim=True)).square().mean().item())
            vy_r = float((ry_ring32 - ry_ring32.mean(dim=0, keepdim=True)).square().mean().item())
            var_ring = 0.5 * (vx_r + vy_r)
            var_min = min(vx_r, vy_r)
            if var_ring < 1e-3 and (var_min < 1e-6 or var_ring < 1e-10):
                u_vanish = _smoothstep01((1e-3 - var_ring) / (1e-3 - 1e-5))
                u_one_zero = _smoothstep01((1e-6 - var_min) / 1e-6)
                u_both_zero = _smoothstep01((1e-10 - var_ring) / 1e-10)
                g_dirac = u_vanish * max(u_both_zero, u_one_zero)
                if g_dirac > 0.0:
                    eye_x = torch.eye(d_x, dtype=torch.float64, device=dev)
                    cov_pool = (1.0 - g_dirac) * cov_pool + g_dirac * eye_x
            w_mat = _sym_inv_sqrt_zero_eigh(cov_pool, rank0_identity=True)

            phi_r32, _, u_r32 = _build_basis_and_weights(
                rc32, mu_c, std_c, tail_leverage_gain=self.tail_leverage_gain
            )
            m_pool_r32 = phi_r32 @ b_pool.float()

            d_qr32 = torch.cdist(u_q.float(), u_r32, p=2.0)
            k_eff = min(self.knn_k, max(6, ring_len // 5), ring_len)
            d_topk, _ = torch.topk(d_qr32, k=k_eff, dim=1, largest=False)
            h_q = d_topk[:, -1].clamp_min(0.25 * math.sqrt(float(d_c)))
            a_key = (u_q.device, ring_len)
            log_recency = _AGE_CACHE.get(a_key)
            if log_recency is None:
                log_recency = -torch.arange(ring_len - 1, -1, -1, dtype=torch.float32, device=u_q.device) / 128.0
                if len(_AGE_CACHE) < 128:
                    _AGE_CACHE[a_key] = log_recency
            logits_k = -0.5 * (d_qr32 / h_q.unsqueeze(1)).square() + log_recency.unsqueeze(0)
            logits_k = logits_k - logits_k.amax(dim=1, keepdim=True)
            alpha32 = torch.softmax(logits_k, dim=1)

            res_x_r = rx_ring32 - m_pool_r32
            res_y_r = ry_ring32 - m_pool_r32
            if return_whitened_cov:
                w_mat32 = w_mat.float()
                res_x_w = res_x_r @ w_mat32
                res_y_w = res_y_r @ w_mat32
                delta_cov_w: Optional[torch.Tensor] = _weighted_cov_diff_factored(
                    alpha32, res_x_w, res_y_w
                )
                delta_cov_loc: Optional[torch.Tensor] = None
            else:
                delta_cov_w = None
                delta_cov_loc = _weighted_cov_diff_factored(alpha32, res_x_r, res_y_r).double()

            m_x_loc_q = m_pool_q + 0.5 * (alpha32 @ (rx_ring32 - ry_ring32)).double()

            db_w = (b_x_slow - b_y_slow) @ w_mat
            raw_param_sq = float(db_w.square().sum().item()) / float(max(1, d_x))
            param_noise_floor = 2.0 * float(p) / max(n_eff, 1.0)
            mean_err_excess = max(0.0, raw_param_sq - param_noise_floor)
            # Strictly causal cross-batch unbiased conditional mean error (uses past b_x_slow - b_y_slow
            # before update_stratum -> E[cond_mu_sq] == 0 identically at P(X|c) == P(Y|c)).
            dm_w_q = (m_x_slow_q - m_y_slow_q) @ w_mat
            xy_w_q = (x_g - y_g) @ w_mat
            cond_mu_sq = float((xy_w_q * dm_w_q).sum().item()) / float(max(1, n_g * d_x))

            e_x = float((((x_g - m_x_slow_q).mean(dim=0)) @ w_mat).norm().item())
            e_y = float((((y_g - m_y_slow_q).mean(dim=0)) @ w_mat).norm().item())
            z_innov = math.sqrt(float(n_g) / float(max(1, d_x))) * max(e_x, e_y)
            c_jump = float(((c_g.mean(dim=0) - mu_c) / std_c).norm().item()) * math.sqrt(
                float(n_g) / float(max(1, d_c))
            )
            z_innov = max(z_innov, c_jump)

        out: Dict[str, Any] = {
            "mode": "primal",
            "n_eff": n_eff,
            "ring_len": ring_len,
            "omega": omega_q,
            "m_x": m_x_loc_q,
            "m_pool": m_pool_q,
            "w_mat": w_mat,
            "delta_m_bank": delta_m_bank,
            "delta_m_loo": delta_m_loo,
            "mean_err_sq": mean_err_excess,
            "cond_mu_sq": cond_mu_sq,
            "var_err_sq": 0.0,
            "z_innov": z_innov,
        }
        if return_whitened_cov:
            out["delta_cov_w"] = delta_cov_w
        else:
            out["delta_cov_loc"] = delta_cov_loc
        return out

    @torch.no_grad()
    def update_stratum(
        self,
        key: Tuple[int, ...],
        c_g: torch.Tensor,
        x_g: torch.Tensor,
        y_g: torch.Tensor,
        *,
        z_innov: float = 0.0,
    ) -> None:
        """Update stratum ``key`` sufficient statistics and FIFO paired ring (swap-invariant & clock-free)."""
        n_g, d_c = int(c_g.shape[0]), int(c_g.shape[1])
        d_x = int(x_g.shape[1])
        if n_g == 0:
            return
        if self.uses_dual_mode(d_c, d_x):
            self._update_dual_stratum(key, c_g, x_g, y_g, z_innov=z_innov)
            return
        if d_c > _MAX_BANK_DC or d_x > _MAX_BANK_DX:
            return
        if self.d_c is None:
            self.d_c = d_c
            self.d_x = d_x
            self.mode = "primal"
        elif self.mode != "primal" or self.d_c != d_c or self.d_x != d_x:
            self.reset()
            self.d_c = d_c
            self.d_x = d_x
            self.mode = "primal"

        if key not in self.strata and len(self.strata) >= _MAX_STRATA:
            return

        dev = c_g.device
        with _cpu_linalg_thread_cap(dev, 2):
            c_bar = c_g.mean(dim=0)
            c_dev = c_g - c_bar.unsqueeze(0)
            c_m2_batch = c_dev.square().sum(dim=0)
            rc_new = c_g.float()
            rx_new = x_g.float()
            ry_new = y_g.float()

            st = self.strata.get(key)
            if st is None:
                n_new = float(n_g)
                mu_c = c_bar.clone()
                m2_c = c_m2_batch.clone()
                std_c = (m2_c / max(n_new, 1.0)).clamp_min(1e-6).sqrt()
                phi, omega, _ = _build_basis_and_weights(
                    c_g, mu_c, std_c, tail_leverage_gain=self.tail_leverage_gain
                )
                w_batch = float(omega.sum().item())
                w_phi = phi * omega.unsqueeze(1)
                g_pp = w_phi.T @ phi
                g_px = w_phi.T @ x_g
                g_py = w_phi.T @ y_g

                ridge = _basis_ridge_diag(
                    d_c, lin_ridge=self.lin_ridge, nl_ridge=self.nl_ridge, device=dev
                )
                sol, _ = _solve_spd_gram_zero_eigh(
                    g_pp / max(w_batch, 1.0),
                    ridge,
                    torch.cat((g_px, g_py), dim=1) / max(w_batch, 1.0),
                    need_inv=False,
                )
                rx = x_g - phi @ sol[:, :d_x]
                ry = y_g - phi @ sol[:, d_x:]
                s_xx = rx.T @ rx
                s_yy = ry.T @ ry

                cap = self.ring_capacity
                self.strata[key] = {
                    "n_eff": n_new,
                    "n_fast": n_new,
                    "w_eff": w_batch,
                    "w_fast": w_batch,
                    "mu_c": mu_c,
                    "m2_c": m2_c,
                    "g_pp": g_pp,
                    "g_px": g_px,
                    "g_py": g_py,
                    "g_pp_fast": g_pp.clone(),
                    "g_px_fast": g_px.clone(),
                    "g_py_fast": g_py.clone(),
                    "s_xx": s_xx,
                    "s_yy": s_yy,
                    "ring_c": rc_new[-cap:].clone(),
                    "ring_x": rx_new[-cap:].clone(),
                    "ring_y": ry_new[-cap:].clone(),
                }
                return

            if st["ring_c"].device != dev:
                for t_key in (
                    "mu_c",
                    "m2_c",
                    "g_pp",
                    "g_px",
                    "g_py",
                    "g_pp_fast",
                    "g_px_fast",
                    "g_py_fast",
                    "s_xx",
                    "s_yy",
                    "ring_c",
                    "ring_x",
                    "ring_y",
                ):
                    st[t_key] = st[t_key].to(device=dev)

            excess = max(0.0, float(z_innov) - self.innov_threshold)
            decay_mod = math.exp(-0.5 * excess * excess)
            gamma_s = self.gamma_min + (self.gamma_base - self.gamma_min) * decay_mod
            gamma_f = self.gamma_min + (self.gamma_fast - self.gamma_min) * decay_mod

            n_old = gamma_s * float(st["n_eff"])
            n_new = n_old + float(n_g)
            n_fast_new = gamma_f * float(st["n_fast"]) + float(n_g)

            delta_c = c_bar - st["mu_c"]
            mu_c_new = st["mu_c"] + (float(n_g) / n_new) * delta_c
            m2_c_new = (gamma_s * st["m2_c"] + c_m2_batch + (n_old * float(n_g) / n_new) * delta_c.square()).clamp_min(0.0)
            std_c_new = (m2_c_new / max(n_new, 1.0)).clamp_min(1e-6).sqrt()

            phi, omega, _ = _build_basis_and_weights(
                c_g, mu_c_new, std_c_new, tail_leverage_gain=self.tail_leverage_gain
            )
            w_batch = float(omega.sum().item())
            w_eff_new = gamma_s * float(st["w_eff"]) + w_batch
            w_fast_new = gamma_f * float(st["w_fast"]) + w_batch

            w_phi = phi * omega.unsqueeze(1)
            phi_t_phi = w_phi.T @ phi
            phi_t_x = w_phi.T @ x_g
            phi_t_y = w_phi.T @ y_g

            g_pp_new = gamma_s * st["g_pp"] + phi_t_phi
            g_px_new = gamma_s * st["g_px"] + phi_t_x
            g_py_new = gamma_s * st["g_py"] + phi_t_y

            g_pp_fast_new = gamma_f * st["g_pp_fast"] + phi_t_phi
            g_px_fast_new = gamma_f * st["g_px_fast"] + phi_t_x
            g_py_fast_new = gamma_f * st["g_py_fast"] + phi_t_y

            ridge = _basis_ridge_diag(
                d_c, lin_ridge=self.lin_ridge, nl_ridge=self.nl_ridge, device=dev
            )
            sol, _ = _solve_spd_gram_zero_eigh(
                g_pp_new / max(w_eff_new, 1.0),
                ridge,
                torch.cat((g_px_new, g_py_new), dim=1) / max(w_eff_new, 1.0),
                need_inv=False,
            )
            rx = x_g - phi @ sol[:, :d_x]
            ry = y_g - phi @ sol[:, d_x:]
            s_xx_new = gamma_s * st["s_xx"] + (rx.T @ rx)
            s_yy_new = gamma_s * st["s_yy"] + (ry.T @ ry)

            keep_old = int(round(float(st["ring_c"].shape[0]) * max(0.25, decay_mod))) if decay_mod < 0.9 else int(st["ring_c"].shape[0])
            old_c = st["ring_c"][-keep_old:] if keep_old > 0 else st["ring_c"][:0]
            old_x = st["ring_x"][-keep_old:] if keep_old > 0 else st["ring_x"][:0]
            old_y = st["ring_y"][-keep_old:] if keep_old > 0 else st["ring_y"][:0]

            cap = self.ring_capacity
            ring_c = torch.cat((old_c, rc_new), dim=0)[-cap:]
            ring_x = torch.cat((old_x, rx_new), dim=0)[-cap:]
            ring_y = torch.cat((old_y, ry_new), dim=0)[-cap:]

            st["n_eff"] = n_new
            st["n_fast"] = n_fast_new
            st["w_eff"] = w_eff_new
            st["w_fast"] = w_fast_new
            st["mu_c"] = mu_c_new
            st["m2_c"] = m2_c_new
            st["g_pp"] = g_pp_new
            st["g_px"] = g_px_new
            st["g_py"] = g_py_new
            st["g_pp_fast"] = g_pp_fast_new
            st["g_px_fast"] = g_px_fast_new
            st["g_py_fast"] = g_py_fast_new
            st["s_xx"] = s_xx_new
            st["s_yy"] = s_yy_new
            st["ring_c"] = ring_c
            st["ring_x"] = ring_x
            st["ring_y"] = ring_y


__all__ = [
    "_MAX_BANK_DC",
    "_MAX_BANK_DX",
    "_MAX_HIGH_D_DC",
    "_MAX_HIGH_D_DX",
    "_MAX_STRATA",
    "UnifiedV22CondFiberBank",
    "sym_eigensplit_zero_eigh",
    "validate_v22_bank_packet",
    "zero_eigh_symmetric",
]
