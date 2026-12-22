"""Law 3.3a (Conditional Fiber & Outer Tails) and Law 3.3b (Continuous BiGAN Inversion) for Unified-v22.

Strictly zero-`eigh` / zero-`svd` / zero-`pinv` / zero-`autograd.grad`, strictly clock-free,
dimensionless and representation-invariant fiber-deconfounding primitives:

1. **Law 3.3a — Continuous Conditional Fiber Deconfounding (Cap 12):**
   - ``split_embedded_discrete_strata``: representation-invariant factoring of exact float one-hot
     partition-of-unity stratum blocks out of concatenated continuous contexts (leaving pure
     continuous contexts and multi-one binary observation masks untouched).
   - ``fit_eb_pt_frame``: Empirical-Bayes global-linear + James-Stein local-residual parallel-
     transport frame fit strictly on pre-update real FIFO rings (zero in-sample leverage bias).
   - Dimensionless base-drift dominance & homoscedasticity gate ``g_drift = g_homo * smoothstep((R^2_lin - 0.65) / 0.20)``
     activating bounded-leverage radial-bend slope orthogonality (``bounded_radial_slope_ortho``)
     and strictly out-of-sample real-ring Bessel covariance matching (``ring_ref_cov_match``) on
     high-drift homoscedastic conditional fibers while leaving low-drift or strongly
     heteroscedastic/bimodal fibers strictly on the local bank + unbiased IMQ-CMMD path.
2. **Law 3.3a — Discrete-Conditioned Overlapping-Class Fibers (Cap 12):**
   - ``same_class_ell_quantile``: within-class nearest-neighbor scale quantile preventing
     cross-class spacing from inflating intra-class transport horizons.
   - ``discrete_cond_fiber_energy_loss``: pooled within-class Cholesky-whitened multi-scale
     unscreened unbiased energy discrepancy + pooled within-class thermal residuals.
3. **Law 3.3b — Bidirectional Continuous BiGAN Inversion (Cap 13):**
   - ``continuous_bigan_fiber_loss``: continuous-support-gated (``1 - compute_discrete_atomic_gate``)
     pooled Cholesky-whitened symmetric debiased Sinkhorn + Weyl-Rademacher Sliced-$W_2$ coupling
     with clock-free hysteretic period-2 bounce & lower-envelope settling stored in
     ``UnifiedV22CondFiberBank.bigan_state``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from .atomic import compute_discrete_atomic_gate
from .charts import project_transport_features
from .obs_metric import estimate_intrinsic_subspace

_PHI1 = 0.6180339887498949
_PHI2 = 0.7548776662466927


def _smoothstep(u: float) -> float:
    x = min(1.0, max(0.0, float(u)))
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# Shared Zero-eigh / Zero-svd / Zero-pinv Geometry & OT Primitives
# ---------------------------------------------------------------------------

def safe_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Gradient-preserving non-negative pairwise squared Euclidean distances ``[Na, Nb]``."""
    a2 = a.square().sum(dim=1, keepdim=True)
    b2 = b.square().sum(dim=1, keepdim=True)
    d2 = a2 + b2.T - 2.0 * torch.matmul(a, b.T)
    return d2 + (d2.detach().clamp_min(0.0) - d2.detach())


@torch.no_grad()
def cholesky_whitener(x_ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale-safe Cholesky whitener (0 `svd`/`eigh`/`pinv`) returning ``(mu [D], inv_l [D, D])``."""
    xf = x_ref.detach().float()
    d = int(xf.shape[1])
    if xf.shape[0] == 0:
        return xf.new_zeros((d,)), torch.eye(d, device=xf.device, dtype=torch.float32)
    mu = xf.mean(dim=0)
    if xf.shape[0] < 2:
        return mu, torch.eye(d, device=xf.device, dtype=torch.float32)
    xc = xf - mu.unsqueeze(0)
    scale = xc.abs().amax().clamp_min(1e-12)
    xu = (xc / scale).double()
    cov = (xu.T @ xu) / float(max(1, int(xu.shape[0])))
    cov = 0.5 * (cov + cov.T)
    diag = cov.diagonal()
    tr_mean = diag.mean().clamp_min(1e-12)
    reg = (1e-3 * tr_mean) * torch.eye(d, device=xf.device, dtype=torch.float64)
    chol, info = torch.linalg.cholesky_ex(cov + reg, check_errors=False)
    eye_d = torch.eye(d, device=xf.device, dtype=torch.float64)
    if int(info.item()) == 0:
        inv_l_u = torch.linalg.solve_triangular(chol, eye_d, upper=False)
        if bool(torch.isfinite(inv_l_u).all()):
            return mu, (inv_l_u / scale.double()).float()
    inv_diag = (diag.clamp_min(1e-12).rsqrt() / scale.double()).float()
    return mu, torch.diag(inv_diag)


@torch.no_grad()
def batched_spd_solve(g_cc: torch.Tensor, g_cy: torch.Tensor, *, ridge_rel: float = 1e-2) -> torch.Tensor:
    """Solve ``(G + reg*I) X = B`` for ``[N, d, d]`` SPD ``G`` (closed-form ``d<=2``, Cholesky ``d>=3``)."""
    nq, dc = int(g_cc.shape[0]), int(g_cc.shape[1])
    sym = 0.5 * (g_cc + g_cc.transpose(-2, -1))
    tr = sym.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    reg_s = float(ridge_rel) * tr
    if dc == 1:
        return (g_cy / (sym + reg_s).clamp_min(1e-12)).float()
    if dc == 2:
        a = sym[:, 0, 0] + reg_s[:, 0, 0]
        b = sym[:, 0, 1]
        c = sym[:, 1, 1] + reg_s[:, 0, 0]
        det = a * c - b * b
        good = det > (1e-12 * a * c).clamp_min(1e-24)
        inv_det = torch.where(good, det.reciprocal(), torch.zeros_like(det)).unsqueeze(-1)
        y0, y1 = g_cy[:, 0, :], g_cy[:, 1, :]
        x0 = (c.unsqueeze(-1) * y0 - b.unsqueeze(-1) * y1) * inv_det
        x1 = (-b.unsqueeze(-1) * y0 + a.unsqueeze(-1) * y1) * inv_det
        fb0 = y0 / a.clamp_min(1e-12).unsqueeze(-1)
        fb1 = y1 / c.clamp_min(1e-12).unsqueeze(-1)
        g_m = good.unsqueeze(-1)
        return torch.stack((torch.where(g_m, x0, fb0), torch.where(g_m, x1, fb1)), dim=1).float()
    eye = torch.eye(dc, device=g_cc.device, dtype=torch.float64).unsqueeze(0)
    reg = sym + reg_s * eye
    chol, info = torch.linalg.cholesky_ex(reg, check_errors=False)
    b_c = torch.cholesky_solve(g_cy, chol, upper=False)
    b_d = g_cy / reg.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).unsqueeze(-1)
    bad = (info != 0) | (~torch.isfinite(b_c).all(dim=(-2, -1)))
    return torch.where(bad.view(nq, 1, 1), b_d, b_c).float()


@torch.no_grad()
def batched_inv_cholesky(
    cov_r: torch.Tensor,
    cov_global: torch.Tensor,
    n_eff_q: torch.Tensor,
) -> torch.Tensor:
    """Scale-safe batched ``L^{-1}`` with ``N_eff`` shrinkage toward ``cov_global`` (closed-form ``d<=2``)."""
    nq, dx = int(cov_r.shape[0]), int(cov_r.shape[1])
    cov = 0.5 * (cov_r + cov_r.transpose(-2, -1))
    cg = 0.5 * (cov_global + cov_global.T).unsqueeze(0)
    lam = ((n_eff_q - float(dx + 2)) / 16.0).clamp(0.0, 1.0).view(nq, 1, 1)
    cs = lam * cov + (1.0 - lam) * cg
    tr_g = cg.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    diag = cs.diagonal(dim1=-2, dim2=-1)
    tr_loc = diag.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    reg = torch.maximum(1e-2 * tr_loc, 0.05 * tr_g)
    if dx == 1:
        return (cs + reg).clamp_min(1e-12).rsqrt().float()
    if dx == 2:
        a = (cs[:, 0, 0] + reg[:, 0, 0]).clamp_min(1e-12)
        b = cs[:, 0, 1]
        c = (cs[:, 1, 1] + reg[:, 0, 0]).clamp_min(1e-12)
        l00 = a.sqrt()
        l10 = b / l00
        l11 = (c - l10 * l10).clamp_min(1e-12).sqrt()
        inv00 = l00.reciprocal()
        inv11 = l11.reciprocal()
        inv10 = -l10 * inv00 * inv11
        z0 = torch.zeros_like(inv00)
        row0 = torch.stack((inv00, z0), dim=-1)
        row1 = torch.stack((inv10, inv11), dim=-1)
        return torch.stack((row0, row1), dim=-2).float()
    eye = torch.eye(dx, device=cov.device, dtype=torch.float64).unsqueeze(0)
    chol, info = torch.linalg.cholesky_ex(cs + reg * eye, check_errors=False)
    inv_l = torch.linalg.solve_triangular(chol, eye.expand(nq, dx, dx), upper=False)
    fb = torch.diag_embed(diag.clamp_min(float(0.05 * tr_g.item())).rsqrt())
    bad = (info != 0) | (~torch.isfinite(inv_l).all(dim=(-2, -1)))
    return torch.where(bad.view(nq, 1, 1), fb, inv_l).float()


def weyl_unit_directions(n_dirs: int, dim: int, phase: float, device: torch.device) -> torch.Tensor:
    """Deterministic quasi-random unit vectors on ``S^{dim-1}`` (0 RNG)."""
    if dim == 2:
        ang = (torch.arange(n_dirs, device=device, dtype=torch.float32) + float(phase)) * (math.pi / float(n_dirs))
        return torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    idx = torch.arange(n_dirs * dim, device=device, dtype=torch.float64).reshape(n_dirs, dim)
    u1 = torch.remainder(idx * _PHI1 + float(phase) + 0.17, 1.0)
    u2 = torch.remainder(idx * _PHI2 + float(phase) * 1.31 + 0.43, 1.0)
    raw = (torch.where(u1 >= 0.5, 1.0, -1.0) + 0.5 * torch.where(u2 >= 0.5, 1.0, -1.0)).float()
    return raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-12)


def sliced_w2_loss(u_fake: torch.Tensor, u_real: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Exact 1D quantile-matched Sliced-$W_2^2$ along deterministic directions ``dirs``."""
    pf = torch.sort(torch.matmul(u_fake, dirs.T), dim=0).values
    pr = torch.sort(torch.matmul(u_real, dirs.T), dim=0).values
    nf, nr = int(pf.shape[0]), int(pr.shape[0])
    if nr != nf:
        pos = torch.linspace(0.0, float(nr - 1), nf, device=pr.device)
        lo = pos.floor().long()
        hi = pos.ceil().long().clamp_max(nr - 1)
        frac = (pos - lo.float()).unsqueeze(1)
        pr = pr[lo] * (1.0 - frac) + pr[hi] * frac
    return (pf - pr).square().mean()


@torch.no_grad()
def _sinkhorn_sym_stage(
    c_ab: torch.Tensor,
    u: torch.Tensor,
    eps: torch.Tensor,
    n_lse: int,
    n_mv: int,
    ln_a: float,
) -> torch.Tensor:
    log_k = -c_ab / eps
    for _ in range(n_lse):
        u = 0.5 * (u + ln_a - torch.logsumexp(u.unsqueeze(0) + log_k, dim=1))
    k_ab = (log_k + u.unsqueeze(1) + u.unsqueeze(0) - ln_a).clamp_max(20.0).exp()
    a = c_ab.new_ones(c_ab.shape[0])
    for _ in range(n_mv):
        a = (a / (k_ab @ a).clamp_min(1e-20)).sqrt().clamp(1e-8, 1e8)
    return u + a.log()


@torch.no_grad()
def _sinkhorn_potentials(
    c_ab: torch.Tensor,
    eps_hi: torch.Tensor,
    eps_lo: torch.Tensor,
    *,
    sym: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    na, nb = int(c_ab.shape[0]), int(c_ab.shape[1])
    ln_a, ln_b = math.log(float(na)), math.log(float(nb))
    if sym:
        u = _sinkhorn_sym_stage(c_ab, c_ab.new_zeros(na), eps_hi, 1, 7, ln_a) * (eps_hi / eps_lo)
        u = _sinkhorn_sym_stage(c_ab, u, eps_lo, 2, 4, ln_a)
        return u, u
    u, v = c_ab.new_zeros(na), c_ab.new_zeros(nb)
    for idx, (eps, n_it) in enumerate(((eps_hi, 8), (eps_lo, 6))):
        if idx:
            sc = eps_hi / eps_lo
            u, v = u * sc, v * sc
        k_ab = -c_ab / eps
        k_t = k_ab.T.contiguous()
        for _ in range(n_it):
            u = ln_b - torch.logsumexp(v.unsqueeze(0) + k_ab, dim=1)
            v = ln_a - torch.logsumexp(u.unsqueeze(0) + k_t, dim=1)
    return u, v


def _sinkhorn_side(
    d_ab: torch.Tensor,
    d_aa: torch.Tensor,
    c_ab: torch.Tensor,
    c_aa: torch.Tensor,
    pot_b: torch.Tensor,
    pot_a: torch.Tensor,
    eps: torch.Tensor,
    grad_sc: float,
) -> torch.Tensor:
    pi_ab = torch.softmax(pot_b.unsqueeze(0) - c_ab / eps, dim=1)
    pi_aa = torch.softmax(pot_a.unsqueeze(0) - c_aa / eps, dim=1)
    return ((pi_ab * d_ab).sum(1) - (pi_aa * d_aa).sum(1)).mean() * grad_sc


def debiased_sinkhorn_symmetric(
    u_f: torch.Tensor,
    u_r: torch.Tensor,
    *,
    diag_med: bool = True,
    max_pts: int = 256,
) -> torch.Tensor:
    """Symmetric Feydy debiased Sinkhorn divergence with gradients into both ``u_f`` and ``u_r``."""
    u_f = u_f[:max_pts]
    u_r = u_r[:max_pts]
    nf, nr, dim = int(u_f.shape[0]), int(u_r.shape[0]), int(u_f.shape[1])
    if nf < 2 or nr < 2:
        return u_f.new_zeros(())
    inv_2d = 0.5 / float(dim)
    grad_sc = 0.5 / math.sqrt(float(dim))

    uf_d = u_f.detach()
    ur_d = u_r.detach()
    d_fr = safe_sq_dist(u_f, ur_d)
    d_ff = safe_sq_dist(u_f, uf_d)
    with torch.no_grad():
        c_fr = d_fr.detach() * inv_2d
        c_ff = d_ff.detach() * inv_2d
        c_rr = safe_sq_dist(ur_d, ur_d) * inv_2d
        c_rr_pos = torch.where(c_rr > 1e-6, c_rr, c_rr.new_tensor(1e6))
        med_nn = torch.median(torch.topk(c_rr_pos, min(3, nr - 1), dim=1, largest=False).values[:, -1])
        med_c = torch.where(med_nn < 1e5, med_nn, c_rr.mean().clamp_min(1e-4))
        c_ff_s = c_ff.clone() if diag_med else c_ff
        if diag_med:
            c_ff_s.diagonal().add_(med_c)
        eps_lo = (0.15 * med_c).clamp(1e-4, 0.05)
        eps_hi = (4.0 * eps_lo).clamp_min(0.05)
        f_pot, g_pot = _sinkhorn_potentials(c_fr, eps_hi, eps_lo, sym=False)
        fs_pot, _ = _sinkhorn_potentials(c_ff_s, eps_hi, eps_lo, sym=True)
        if u_r.requires_grad:
            c_rr_s = c_rr.clone() if diag_med else c_rr
            if diag_med:
                c_rr_s.diagonal().add_(med_c)
            gs_pot, _ = _sinkhorn_potentials(c_rr_s, eps_hi, eps_lo, sym=True)
        else:
            c_rr_s = None
            gs_pot = None

    out = _sinkhorn_side(d_fr, d_ff, c_fr, c_ff_s, g_pot, fs_pot, eps_lo, grad_sc)
    if gs_pot is None or c_rr_s is None:
        return out
    d_rf = safe_sq_dist(u_r, uf_d)
    d_rr = safe_sq_dist(u_r, ur_d)
    return 0.5 * (out + _sinkhorn_side(d_rf, d_rr, c_fr.T, c_rr_s, f_pot, gs_pot, eps_lo, grad_sc))


@torch.no_grad()
def unbiased_energy_discrepancy(u_f: torch.Tensor, u_r: torch.Tensor) -> float:
    """Exact zero-expectation normalized U-statistic energy discrepancy (``E == 0`` at equilibrium)."""
    nf, nr = int(u_f.shape[0]), int(u_r.shape[0])
    if nf < 2 or nr < 2:
        return 0.5
    uf = u_f.detach().float()
    ur = u_r.detach().float()
    d_fr = safe_sq_dist(uf, ur).clamp_min(0.0).sqrt()
    d_ff = safe_sq_dist(uf, uf).clamp_min(0.0).sqrt()
    d_rr = safe_sq_dist(ur, ur).clamp_min(0.0).sqrt()
    d_ff.fill_diagonal_(0.0)
    d_rr.fill_diagonal_(0.0)
    m_fr = d_fr.mean()
    m_ff = d_ff.sum() / float(nf * (nf - 1))
    m_rr = d_rr.sum() / float(nr * (nr - 1))
    e_sc = (0.5 * (m_fr + 0.5 * (m_ff + m_rr))).clamp_min(1e-6)
    return float(((2.0 * m_fr - m_ff - m_rr) / e_sc).item())


# ---------------------------------------------------------------------------
# Law 3.3a Part 1: Representation-Invariant Stratum Factoring & EB-PT Tail Frame
# ---------------------------------------------------------------------------

@torch.no_grad()
def split_embedded_discrete_strata(
    c_cont: torch.Tensor,
    cond_disc: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Factor exact float one-hot partition-of-unity stratum blocks out of ``c_cont``.

    Strictly preserves:
    - pure continuous contexts (no binary columns),
    - all-binary tensors (``n_bin >= d_c``), and
    - multi-one binary observation masks (e.g. ``fl_law5a_masked_obs_recovery`` where row sum != 1).
    """
    b_n = int(c_cont.shape[0])
    c_2d = c_cont.reshape(b_n, -1)
    d_c = int(c_2d.shape[1])
    if b_n < 8 or d_c < 2:
        return c_2d, cond_disc

    cf = c_2d.detach().float()
    is_bin = (
        ((cf - cf.round()).abs().amax(dim=0) <= 1e-5)
        & (cf.amin(dim=0) >= -1e-5)
        & (cf.amax(dim=0) <= 1.0 + 1e-5)
    )
    bin_idx = torch.nonzero(is_bin, as_tuple=False).squeeze(-1)
    n_bin = int(bin_idx.numel())
    if n_bin < 2 or n_bin >= d_c:
        return c_2d, cond_disc

    sub = cf[:, bin_idx]
    row_sums = sub.sum(dim=1)
    active_cols = int((sub.amax(dim=0) > 0.5).sum().item())
    blocks: List[torch.Tensor] = []
    used_mask = torch.zeros(d_c, dtype=torch.bool, device=c_cont.device)

    if active_cols >= 2 and float((row_sums - 1.0).abs().amax().item()) <= 1e-5:
        blocks.append(bin_idx)
        used_mask[bin_idx] = True
    else:
        if n_bin > 64:
            return c_2d, cond_disc
        rem = bin_idx.tolist()
        while len(rem) >= 2:
            seed_c = rem[0]
            group = [seed_c]
            acc = cf[:, seed_c].clone()
            for cand in rem[1:]:
                col_v = cf[:, cand]
                if float((acc * col_v).amax().item()) <= 1e-5:
                    group.append(cand)
                    acc = acc + col_v
                    if float((acc - 1.0).abs().amax().item()) <= 1e-5:
                        break
            if len(group) >= 2 and float((acc - 1.0).abs().amax().item()) <= 1e-5:
                grp_t = torch.tensor(group, dtype=torch.long, device=c_cont.device)
                if int((cf[:, grp_t].amax(dim=0) > 0.5).sum().item()) >= 2:
                    blocks.append(grp_t)
                    used_mask[grp_t] = True
                rem = [idx for idx in rem if idx not in set(group)]
            else:
                rem = rem[1:]

    if not blocks or bool(used_mask.all()) or int(used_mask.sum().item()) != n_bin:
        return c_2d, cond_disc

    cont_idx = torch.nonzero(~used_mask, as_tuple=False).squeeze(-1)
    c_pure = c_2d[:, cont_idx]
    disc_parts: List[torch.Tensor] = []
    if cond_disc is not None:
        disc_parts.append(cond_disc.detach().reshape(b_n, -1).to(device=c_cont.device, dtype=torch.int64))
    for blk in blocks:
        sid = cf[:, blk].argmax(dim=1).to(dtype=torch.int64).unsqueeze(1)
        disc_parts.append(sid)
    new_disc = disc_parts[0] if len(disc_parts) == 1 else torch.cat(disc_parts, dim=1)
    return c_pure, new_disc


@torch.no_grad()
def _fit_global_linear_drift(
    uc_p: torch.Tensor,
    y_p: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """Fit float64 global linear drift ``y_lin(u) = [1, u] beta`` on pool ``(uc_p, y_p)``."""
    np_len, dc = int(uc_p.shape[0]), int(uc_p.shape[1])
    ones_p = torch.ones((np_len, 1), device=uc_p.device, dtype=torch.float64)
    des_p = torch.cat((ones_p, uc_p.double()), dim=1)
    g_dd = (des_p.T @ des_p) / float(np_len)
    g_dy = (des_p.T @ y_p.double()) / float(np_len)
    tr_d = g_dd.diagonal().mean().clamp_min(1e-12)
    reg_d = (1e-4 * tr_d) * torch.eye(dc + 1, device=uc_p.device, dtype=torch.float64)
    chol_d, info_d = torch.linalg.cholesky_ex(0.5 * (g_dd + g_dd.T) + reg_d, check_errors=False)
    if int(info_d.item()) == 0:
        beta_g: Optional[torch.Tensor] = torch.cholesky_solve(g_dy, chol_d, upper=False)
        y_lin_p = (des_p @ beta_g).float()
    else:
        beta_g = None
        y_lin_p = y_p.mean(dim=0, keepdim=True).expand_as(y_p)
    res_p = y_p - y_lin_p
    cov_global = (res_p.double().T @ res_p.double()) / float(max(1, np_len))
    yc = y_p.double() - y_p.double().mean(dim=0, keepdim=True)
    tr_y = float((yc.square().sum() / float(max(1, np_len))).item())
    tr_res = float(cov_global.diagonal().sum().item())
    r2_lin = min(1.0, max(0.0, 1.0 - tr_res / max(tr_y, 1e-12)))
    return beta_g, res_p, cov_global, r2_lin


@torch.no_grad()
def fit_eb_pt_frame(
    uc_q: torch.Tensor,
    uc_p: torch.Tensor,
    y_p: torch.Tensor,
    *,
    return_stats: bool = False,
) -> Tuple[Any, ...]:
    """Empirical-Bayes Global-Linear + James-Stein Local Residual PT Frame (0 `eigh`/`svd`/`pinv`)."""
    np_len, dc = int(uc_p.shape[0]), int(uc_p.shape[1])
    dx = int(y_p.shape[1])
    beta_g, res_p, cov_global, r2_lin = _fit_global_linear_drift(uc_p, y_p)
    if beta_g is not None:
        ones_q = torch.ones((uc_q.shape[0], 1), device=uc_q.device, dtype=torch.float64)
        y_lin_q = (torch.cat((ones_q, uc_q.double()), dim=1) @ beta_g).float()
    else:
        y_lin_q = y_p.mean(dim=0, keepdim=True).expand(uc_q.shape[0], dx)

    k = min(48, np_len)
    k_bw = min(k - 1, max(dc + 4, k // 3))
    d_nn, idx = torch.topk(safe_sq_dist(uc_q, uc_p), k, dim=1, largest=False)
    h2_q = d_nn[:, k_bw : k_bw + 1].clamp_min(1e-4)
    w = torch.softmax(-0.5 * d_nn / h2_q, dim=1)
    n_eff_q = 1.0 / w.square().sum(dim=1).clamp_min(1e-8)
    w3 = w.unsqueeze(-1)
    c_nn, r_nn = uc_p[idx], res_p[idx]
    c_bar, r_bar = (w3 * c_nn).sum(dim=1), (w3 * r_nn).sum(dim=1)
    dc_nn, dr_nn = c_nn - c_bar.unsqueeze(1), r_nn - r_bar.unsqueeze(1)
    w_dc = (w3 * dc_nn).transpose(1, 2)
    slope_r = batched_spd_solve(
        torch.matmul(w_dc, dc_nn).double(), torch.matmul(w_dc, dr_nn).double(), ridge_rel=1e-2
    )
    r_loc_q = r_bar + torch.bmm((uc_q - c_bar).unsqueeze(1), slope_r).squeeze(1)
    res_loc_nn = dr_nn - torch.bmm(dc_nn, slope_r)
    cov_r = torch.matmul((w3 * res_loc_nn).transpose(1, 2), res_loc_nn).double()

    tr_g = cov_global.diagonal().sum().clamp_min(1e-12).float()
    r_loc_sq = r_loc_q.square().sum(dim=1)
    noise_fl = 2.0 * (float(dc + 1) / n_eff_q.clamp_min(1.0)) * tr_g
    js_gain = ((r_loc_sq - noise_fl) / r_loc_sq.clamp_min(1e-12)).clamp(0.0, 1.0)
    mu_q = y_lin_q + js_gain.unsqueeze(1) * r_loc_q

    cg_f = cov_global.unsqueeze(0)
    diff_cov_sq = (cov_r - cg_f).square().sum(dim=(-2, -1))
    norm_cg_sq = cg_f.square().sum(dim=(-2, -1)).clamp_min(1e-12)
    cov_fl = 2.5 * (float(dx + 1) / n_eff_q.double().clamp_min(1.0)) * norm_cg_sq
    js_cov = ((diff_cov_sq - cov_fl) / diff_cov_sq.clamp_min(1e-12)).clamp(0.0, 1.0)
    eff_cov = js_cov.view(-1, 1, 1) * cov_r + (1.0 - js_cov.view(-1, 1, 1)) * cg_f
    inv_l = batched_inv_cholesky(eff_cov, cov_global, n_eff_q.double())
    if return_stats:
        return mu_q, inv_l, r2_lin, float(js_gain.mean().item()), float(js_cov.mean().item())
    return mu_q, inv_l


def bounded_radial_slope_ortho(
    zf: torch.Tensor,
    uc_f: torch.Tensor,
    *,
    tail_gain: float = 0.60,
    tau: float = 1.5,
) -> torch.Tensor:
    """Bounded-leverage convex linear + radial-bend orthogonality eliminating outer-tail bending."""
    ng, dx = int(zf.shape[0]), int(zf.shape[1])
    if ng < 6:
        return zf.new_zeros(())
    with torch.no_grad():
        r2 = uc_f.square().mean(dim=1)
        w = 1.0 + float(tail_gain) * r2.clamp_max(4.5)
        a = (w / w.sum().clamp_min(1e-8)).unsqueeze(1)
        r = r2.clamp_min(1e-6).sqrt()
        r_bar = (a.squeeze(1) * r).sum()
        u_lin = uc_f * torch.rsqrt(1.0 + 0.08 * r2).unsqueeze(1)
        u_rad = torch.tanh(0.65 * (r - r_bar)).unsqueeze(1) * u_lin
        phi = torch.cat((torch.ones((ng, 1), device=zf.device, dtype=torch.float32), u_lin, u_rad), dim=1)
        col_rms = (a * phi.square()).sum(dim=0, keepdim=True).clamp_min(1e-6).sqrt()
        phi_n = phi / col_rms
    mom = (a * zf).T @ phi_n
    sq = mom.square().sum() / float(dx)
    t2 = max(1e-6, float(tau) * float(tau))
    return sq * torch.rsqrt(1.0 + sq.detach() / t2)


def _weighted_bessel_cov(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    wn = w.detach().float()
    wn = wn / wn.sum().clamp_min(1e-12)
    mu = (wn.unsqueeze(1) * z).sum(dim=0, keepdim=True)
    zc = z - mu
    den = (1.0 - wn.square().sum()).clamp_min(0.25)
    return ((wn.unsqueeze(1) * zc).T @ zc) / den


def _stein_kl_cov(
    cf: torch.Tensor,
    cr: torch.Tensor,
    n_eff: float,
    *,
    ridge_rel: float = 0.10,
) -> torch.Tensor:
    """Affine-invariant finite-sample-debiased Stein/KL SPD divergence (0 `eigh`/`svd`/`pinv`).

    Uses exact closed-form FP64 algebra for ``dx <= 2`` and Cholesky for ``dx >= 3``. Compared to
    Frobenius ``||C_f - C_r||_F^2`` (cubic ``O(||z||^3)`` gradient spikes on rare outer-tail draws),
    the forward Gaussian KL trace term has linear ``O(||z||)`` outlier tails while Satterthwaite
    Inverse-Wishart debiasing ``alpha_iw = nu / (nu + 0.5 * d)`` prevents small-``n_eff`` tail
    covariance inflation.
    """
    dx = int(cf.shape[0])
    dev = cf.device
    nu = max(2.0, float(n_eff) - 1.0)
    alpha_iw = nu / (nu + 0.5 * float(dx))
    shift = float(dx) * alpha_iw * (1.0 - math.log(alpha_iw))

    cr64 = 0.5 * (cr.detach().double() + cr.detach().double().T)
    tr_r = cr64.diagonal().mean().clamp_min(1e-8)
    reg_s = float(ridge_rel) * tr_r
    if dx == 1:
        ar = (cr64[0, 0] + reg_s).clamp_min(1e-12)
        af = (cf[0, 0].double() + reg_s).clamp_min(1e-12)
        val = 0.5 * (af / ar - alpha_iw * (af.log() - ar.log()) - shift)
        return val.clamp_min(0.0).float()
    if dx == 2:
        ar = cr64[0, 0] + reg_s
        br = cr64[0, 1]
        cr_v = cr64[1, 1] + reg_s
        det_r = (ar * cr_v - br * br).clamp_min(1e-12)
        af = cf[0, 0].double() + reg_s
        bf = 0.5 * (cf[0, 1].double() + cf[1, 0].double())
        cf_v = cf[1, 1].double() + reg_s
        det_f = (af * cf_v - bf * bf).clamp_min(1e-12)
        tr_term = (cr_v * af + ar * cf_v - 2.0 * br * bf) / det_r
        val = 0.5 * (tr_term - alpha_iw * (det_f.log() - det_r.log()) - shift) / 2.0
        return val.clamp_min(0.0).float()

    eye = torch.eye(dx, device=dev, dtype=torch.float64)
    reg_r = reg_s * eye
    cr_reg = cr64 + reg_r
    chol_r, info_r = torch.linalg.cholesky_ex(cr_reg, check_errors=False)
    if int(info_r.item()) != 0:
        return cf.new_zeros(())
    inv_cr = torch.cholesky_inverse(chol_r, upper=False)
    logdet_r = 2.0 * chol_r.diagonal().clamp_min(1e-12).log().sum()

    cf64 = 0.5 * (cf.double() + cf.double().T) + reg_r
    if not bool(torch.isfinite(cf64).all()):
        return cf.new_zeros(())
    chol_f = torch.linalg.cholesky(cf64)
    logdet_f = 2.0 * chol_f.diagonal().clamp_min(1e-12).log().sum()
    tr_term = (inv_cr * cf64).sum()
    val = 0.5 * (tr_term - alpha_iw * (logdet_f - logdet_r) - shift) / float(dx)
    return val.clamp_min(0.0).float()


def ring_ref_cov_match(
    zf: torch.Tensor,
    zr_ref: torch.Tensor,
    uc_f: torch.Tensor,
    uc_r: torch.Tensor,
    *,
    tail_weight: float = 2.2,
    ridge_rel: float = 0.10,
) -> torch.Tensor:
    """Bessel-corrected unweighted + tail-weighted Stein/KL covariance matching vs OOS real-ring reference."""
    nf, nr = int(zf.shape[0]), int(zr_ref.shape[0])
    if nf < 6 or nr < 8:
        return zf.new_zeros(())
    uf = torch.ones(nf, device=zf.device, dtype=torch.float32)
    ur = torch.ones(nr, device=zr_ref.device, dtype=torch.float32)
    wf = 1.0 + float(tail_weight) * uc_f.square().mean(dim=1).clamp_max(5.0)
    wr = 1.0 + float(tail_weight) * uc_r.square().mean(dim=1).clamp_max(5.0)

    cf_u = _weighted_bessel_cov(zf, uf)
    cr_u = _weighted_bessel_cov(zr_ref.detach(), ur).detach()
    cf_w = _weighted_bessel_cov(zf, wf)
    cr_w = _weighted_bessel_cov(zr_ref.detach(), wr).detach()

    wf_n = wf / wf.sum().clamp_min(1e-12)
    neff_w = float((1.0 / wf_n.square().sum().clamp_min(1e-12)).item())
    l_u = _stein_kl_cov(cf_u, cr_u, float(nf), ridge_rel=ridge_rel)
    l_w = _stein_kl_cov(cf_w, cr_w, neff_w, ridge_rel=ridge_rel)
    return 0.40 * l_u + 0.60 * l_w


@torch.no_grad()
def _radial_bend_design(uc: torch.Tensor) -> torch.Tensor:
    """Bounded odd+even basis ``[1, u_lin, (r - 1)_+ * u_lin, q_feat]`` for outer-tail MLP curvature."""
    n, dc = int(uc.shape[0]), int(uc.shape[1])
    u64 = uc.double()
    r2 = u64.square().mean(dim=1, keepdim=True)
    r = r2.clamp_min(1e-8).sqrt()
    u_lin = u64 * torch.rsqrt(1.0 + 0.04 * r2)
    h_r = (r - 1.0).clamp(0.0, 2.5)
    u_bend = h_r * u_lin
    u_q = u64 * torch.rsqrt(1.0 + 0.15 * r2)
    if dc <= 8:
        ii, jj = torch.triu_indices(dc, dc, device=uc.device)
        q_feat = u_q[:, ii] * u_q[:, jj]
    else:
        q_feat = u_q.square()
    return torch.cat((torch.ones((n, 1), device=uc.device, dtype=torch.float64), u_lin, u_bend, q_feat), dim=1)


@torch.no_grad()
def fit_oos_radial_drift_hat(
    uc_rec: torch.Tensor,
    zx_rec: torch.Tensor,
    uc_f: torch.Tensor,
) -> torch.Tensor:
    """Fit recency+tail-weighted James-Stein radial/quadratic drift on recent detached fake ring."""
    dev = uc_rec.device
    n_dr, dx = int(uc_rec.shape[0]), int(zx_rec.shape[1])
    des_r = _radial_bend_design(uc_rec)
    p = int(des_r.shape[1])
    r2 = uc_rec.double().square().mean(dim=1, keepdim=True)
    age = torch.linspace(1.0, 0.0, n_dr, device=dev, dtype=torch.float64).unsqueeze(1)
    w = torch.exp(-1.5 * age) * (1.0 + 2.0 * r2.clamp_max(6.0))
    w = w / w.sum().clamp_min(1e-12)
    wd = w * des_r
    g_dd = wd.T @ des_r
    g_dz = wd.T @ zx_rec.double()
    tr_d = g_dd.diagonal().mean().clamp_min(1e-12)
    reg = (1.5e-2 * tr_d) * torch.eye(p, device=dev, dtype=torch.float64)
    chol, info = torch.linalg.cholesky_ex(0.5 * (g_dd + g_dd.T) + reg, check_errors=False)
    if int(info.item()) != 0:
        return torch.zeros((int(uc_f.shape[0]), dx), device=dev, dtype=torch.float32)
    beta_err = torch.cholesky_solve(g_dz, chol, upper=False)
    n_eff = float((1.0 / w.square().sum().clamp_min(1e-12)).item())
    pred_r = des_r @ beta_err
    sig2 = float((w * pred_r.square()).sum().item())
    noise_fl = 0.50 * float(p * dx) / max(n_eff, 1.0)
    js = max(0.0, (sig2 - noise_fl) / max(sig2, 1e-12))
    des_f = _radial_bend_design(uc_f)
    e_hat = (js * (des_f @ beta_err)).float()
    en2 = e_hat.square().mean(dim=1, keepdim=True)
    return e_hat * torch.rsqrt(1.0 + en2 / (2.2 * 2.2))


@torch.no_grad()
def evaluate_eb_cond_fiber_stratum(
    st_b: Dict[str, Any],
    idx_d: torch.Tensor,
    cf_d: torch.Tensor,
    yf_d: torch.Tensor,
    *,
    b_n: int,
) -> Optional[Dict[str, Any]]:
    """Evaluate dimensionless high-drift homoscedasticity gate and pre-update OOS EB-PT frame for one stratum.

    Requires ``ring_n >= max(224, 4 * d_c + 32)`` so the OOS local heteroscedasticity test has full
    statistical power and returns ``None`` immediately (zero overhead) when ``R^2_lin <= 0.65`` or
    the stratum is nonlinear / heteroscedastic (``g_drift <= 1e-4``), preserving bit-exact local
    bank + unbiased IMQ-CMMD behavior on low-drift and bimodal fibers.
    """
    n_g = int(cf_d.shape[0])
    d_c = int(cf_d.shape[1])
    dim = int(yf_d.shape[1])
    ring_n = int(st_b["ring_c"].shape[0])
    if d_c > 32 or dim > 64 or ring_n < max(224, 4 * d_c + 32):
        return None

    dev = cf_d.device
    rc_p = st_b["ring_c"].to(device=dev, dtype=torch.float32)
    ry_p = st_b["ring_y"].to(device=dev, dtype=torch.float32)
    mu_c, inv_c = cholesky_whitener(rc_p)
    uc_p = (rc_p - mu_c.unsqueeze(0)) @ inv_c.T

    # Cheap O(n * d_c^2) linear R^2 screen first: short-circuits low/moderate-drift strata immediately!
    _, _, _, r2_quick = _fit_global_linear_drift(uc_p, ry_p)
    g_r2 = _smoothstep((r2_quick - 0.65) / 0.20)
    if g_r2 <= 1e-4:
        return None

    n_ref = min(80, ring_n // 3)
    uc_hist, ry_hist = uc_p[:-n_ref], ry_p[:-n_ref]
    uc_r_ring, ry_r_ring = uc_p[-n_ref:], ry_p[-n_ref:]
    # Evaluate James-Stein nonlinearity/heteroscedasticity statistics on the OOS ring slice
    # (up to 80 points against >=144 history points) for high statistical power and zero gate flicker.
    mu_rr, inv_l_rr, _, js_gain_m, js_cov_m = fit_eb_pt_frame(
        uc_r_ring, uc_hist, ry_hist, return_stats=True
    )
    g_homo = _smoothstep((0.12 - js_cov_m) / 0.08) * _smoothstep((0.18 - js_gain_m) / 0.08)
    g_drift = g_homo * g_r2
    if g_drift <= 1e-4:
        return None

    uc_f = (cf_d - mu_c.unsqueeze(0)) @ inv_c.T
    n_dr = min(96, ring_n // 2)
    uc_dr = uc_p[-n_dr:]
    # Both current queries and recent fake ring points are independent of ry_p -> single fused call.
    mu_all, inv_l_all = fit_eb_pt_frame(torch.cat((uc_f, uc_dr), dim=0), uc_p, ry_p)
    mu_eb, inv_l_eb = mu_all[:n_g], inv_l_all[:n_g]
    mu_rec, inv_l_rec = mu_all[n_g:], inv_l_all[n_g:]

    # Strictly OUT-OF-SAMPLE real-ring reference slice + current real batch (zero in-sample leverage bias)
    zr_ring = torch.bmm((ry_r_ring - mu_rr).unsqueeze(1), inv_l_rr.transpose(1, 2)).squeeze(1)
    zr_cur = torch.bmm((yf_d - mu_eb).unsqueeze(1), inv_l_eb.transpose(1, 2)).squeeze(1)
    zr_ref = torch.cat((zr_ring, zr_cur), dim=0)
    uc_r = torch.cat((uc_r_ring, uc_f), dim=0)

    rx_dr = st_b["ring_x"][-n_dr:].to(device=dev, dtype=torch.float32)
    zx_dr = torch.bmm((rx_dr - mu_rec).unsqueeze(1), inv_l_rec.transpose(1, 2)).squeeze(1)
    e_hat_f = fit_oos_radial_drift_hat(uc_dr, zx_dr, uc_f)

    rx_r = rx_dr[-n_ref:]
    zx_ref = torch.bmm((rx_r - mu_rr).unsqueeze(1), inv_l_rr.transpose(1, 2)).squeeze(1)
    r2_r = uc_r_ring.square().mean(dim=1)
    wr_s = 1.0 + 0.6 * r2_r.clamp_max(4.5)
    ar_s = (wr_s / wr_s.sum().clamp_min(1e-8)).unsqueeze(1)
    rr_s = r2_r.clamp_min(1e-6).sqrt()
    ul_r = uc_r_ring * torch.rsqrt(1.0 + 0.08 * r2_r).unsqueeze(1)
    urad_r = torch.tanh(0.65 * (rr_s - (ar_s.squeeze(1) * rr_s).sum())).unsqueeze(1) * ul_r
    phi_r = torch.cat((torch.ones((n_ref, 1), device=dev, dtype=torch.float32), ul_r, urad_r), dim=1)
    phi_r = phi_r / (ar_s * phi_r.square()).sum(dim=0, keepdim=True).clamp_min(1e-6).sqrt()
    m_ring = (ar_s * zx_ref).T @ phi_r
    n_eff_r = float((1.0 / ar_s.square().sum().clamp_min(1e-8)).item())
    r_ring_ex = max(
        0.0,
        float((m_ring.square().sum() / float(dim)).item())
        - 1.5 * float(phi_r.shape[1]) / max(n_eff_r, 1.0),
    )

    return {
        "g_drift": float(g_drift),
        "idx_d": idx_d,
        "uc_f": uc_f,
        "mu_eb": mu_eb,
        "inv_l_eb": inv_l_eb,
        "zr_ref": zr_ref,
        "uc_r": uc_r,
        "e_hat_f": e_hat_f,
        "r_ring_ex": float(r_ring_ex),
        "s_mass": float(n_g) / float(b_n),
    }


def compute_eb_cond_fiber_loss(
    x_f32: torch.Tensor,
    eb_frames: List[Dict[str, Any]],
    *,
    slope_w: float = 0.55,
    drift_w: float = 3.20,
    cov_w: float = 4.00,
    tail_gain: float = 0.60,
    pool_frac: float = 0.35,
) -> torch.Tensor:
    """Differentiable high-drift outer-tail radial slope + OOS radial/quadratic drift + Stein/KL ring covariance."""
    if not eb_frames or (slope_w <= 0.0 and drift_w <= 0.0 and cov_w <= 0.0):
        return x_f32.new_zeros(())
    l_sl = x_f32.new_zeros(())
    l_dr = x_f32.new_zeros(())
    l_cv = x_f32.new_zeros(())
    dx = float(x_f32.shape[1])
    zf_list: List[torch.Tensor] = []
    zr_list: List[torch.Tensor] = []
    ucf_list: List[torch.Tensor] = []
    ucr_list: List[torch.Tensor] = []
    g_pool_w = 0.0
    m_pool_w = 0.0
    for fr in eb_frames:
        idx_d = fr["idx_d"]
        if int(idx_d.shape[0]) < 6:
            continue
        g_d = float(fr["g_drift"])
        s_m = float(fr["s_mass"])
        w_eff = g_d * s_m
        zf = torch.bmm((x_f32[idx_d] - fr["mu_eb"]).unsqueeze(1), fr["inv_l_eb"].transpose(1, 2)).squeeze(1)
        if slope_w > 0.0:
            l_sl = l_sl + w_eff * bounded_radial_slope_ortho(zf, fr["uc_f"], tail_gain=tail_gain)
        if drift_w > 0.0 and "e_hat_f" in fr:
            r2 = fr["uc_f"].square().mean(dim=1)
            w_t = 1.0 + 1.5 * r2.clamp_max(6.0)
            a_t = (w_t / w_t.sum().clamp_min(1e-8)).unsqueeze(1)
            l_dr = l_dr + w_eff * ((a_t * zf * fr["e_hat_f"]).sum() / dx)
        if cov_w > 0.0:
            l_cv = l_cv + w_eff * ring_ref_cov_match(zf, fr["zr_ref"], fr["uc_f"], fr["uc_r"])
        zf_list.append(zf)
        zr_list.append(fr["zr_ref"])
        ucf_list.append(fr["uc_f"])
        ucr_list.append(fr["uc_r"])
        g_pool_w += w_eff
        m_pool_w += s_m

    if cov_w > 0.0 and len(zf_list) > 1 and m_pool_w > 0.0:
        g_avg = g_pool_w / m_pool_w
        l_cv_pool = ring_ref_cov_match(
            torch.cat(zf_list, dim=0),
            torch.cat(zr_list, dim=0),
            torch.cat(ucf_list, dim=0),
            torch.cat(ucr_list, dim=0),
        )
        pf = min(1.0, max(0.0, float(pool_frac)))
        l_cv = (1.0 - pf) * l_cv + pf * g_avg * l_cv_pool
    return float(slope_w) * l_sl + float(drift_w) * l_dr + float(cov_w) * l_cv


# ---------------------------------------------------------------------------
# Law 3.3a Part 2: Discrete-Conditioned Overlapping-Class Fiber Transport
# ---------------------------------------------------------------------------

@torch.no_grad()
def _sorted_finite_quantile(v: torch.Tensor, valid: torch.Tensor, q: float) -> torch.Tensor:
    """Exact linear-interpolation quantile over ``v[valid]`` with 0 ``aten::nonzero`` and 0 D2H syncs."""
    n_tot = int(v.shape[0])
    if n_tot <= 0:
        return v.new_zeros(())
    clean = torch.where(valid, v, v.new_tensor(float("inf")))
    s = torch.sort(clean).values
    n_v = valid.sum()
    pos = float(q) * (n_v.to(dtype=torch.float64) - 1.0).clamp_min(0.0)
    lo = pos.floor().long().clamp(0, n_tot - 1)
    hi = pos.ceil().long().clamp(0, n_tot - 1)
    frac_d = pos - lo.to(dtype=torch.float64)
    v_lo = s.gather(0, lo.view(1)).squeeze(0).to(dtype=torch.float64)
    v_hi = s.gather(0, hi.view(1)).squeeze(0).to(dtype=torch.float64)
    q_val = (v_lo + frac_d * (v_hi - v_lo)).to(dtype=v.dtype)
    return torch.where(n_v > 0, q_val, v.new_zeros(()))


@torch.no_grad()
def same_class_ell_quantile(
    y_real: torch.Tensor,
    cond_real: torch.Tensor,
    nn_quantile: float = 0.25,
    *,
    akt_horizon: bool = True,
    akt_mode: str = "weibull",
    max_spatial: int = 8,
) -> Optional[torch.Tensor]:
    """Within-class nearest-neighbor scale quantile so cross-class overlap/spacing never skews ``ell``."""
    b_y = int(y_real.shape[0])
    if b_y < 4 or int(cond_real.shape[0]) != b_y:
        return None
    cr = cond_real.detach().reshape(b_y, -1)
    m_same = (cr.unsqueeze(1) == cr.unsqueeze(0)).all(dim=-1)
    same_c = m_same.clone()
    same_c.fill_diagonal_(False)
    if not bool(same_c.any()):
        return None

    y_flat = project_transport_features(y_real.detach(), max_spatial=max_spatial).float()
    dim = max(1, int(y_flat.shape[-1]))
    # Center each discrete class via pure FP64 matmul (0 loops, 0 torch.unique, 0 aten::nonzero,
    # 0 per-class GPU->CPU syncs, 100% CUDA-deterministic) to eliminate FP32 catastrophic cancellation
    # when class centers are separated by orders of magnitude beyond within-class spread.
    y_d = y_flat.double()
    m_same_d = m_same.to(dtype=y_d.dtype)
    y_cen = y_d - (m_same_d @ y_d) / m_same_d.sum(dim=1, keepdim=True).clamp_min(1.0)
    scale = y_cen.abs().amax().clamp_min(1.0)
    y_u = y_cen / scale
    d_yy = (torch.cdist(y_u, y_u, p=2.0) * scale).float()
    d_yy_c = d_yy.masked_fill(~same_c, float("inf"))
    nn_c = d_yy_c.amin(dim=-1)
    fin_mask = torch.isfinite(nn_c)
    n_fin = int(fin_mask.sum().item())
    if n_fin < 2:
        return None

    akt_exp = max(0.0, (1.0 / float(dim)) - 0.5)
    if akt_horizon and akt_exp > 0.0:
        if akt_mode == "weibull":
            q_rate = max(1e-6, -math.log(max(1e-6, 1.0 - float(nn_quantile))))
            akt_factor = ((2.0 * math.e * float(b_y)) / q_rate) ** akt_exp
        else:
            akt_factor = float(b_y) ** akt_exp
    else:
        akt_factor = 1.0

    q_raw = _sorted_finite_quantile(nn_c, fin_mask, float(nn_quantile))
    d_max = d_yy.amax()
    thresh = 1e-5 * d_max
    pos_cand = torch.where(torch.isfinite(d_yy_c) & (d_yy_c > thresh), d_yy_c, d_yy_c.new_tensor(float("inf")))
    min_pos = pos_cand.amin()
    tie_base = torch.where(torch.isfinite(min_pos), 0.15 * min_pos, 0.05 * d_max)
    raw_val = torch.where(q_raw <= thresh, tie_base, q_raw)
    return (akt_factor * raw_val + 1e-6).to(dtype=torch.float32)


def discrete_cond_fiber_energy_loss(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    cond_fake: torch.Tensor,
    cond_real: torch.Tensor,
    *,
    weight: float = 0.45,
) -> Tuple[torch.Tensor, Optional[Tuple[float, float, float, float, float]]]:
    """Unscreened unbiased within-class multi-scale energy + thermal residuals (Cholesky ``dim<=64``, isotropic ``<=1024``)."""
    bf = int(x_fake.shape[0])
    br = int(y_real.shape[0])
    if weight <= 0.0 or bf < 4 or br < 4:
        return x_fake.new_zeros(()), None
    xf = x_fake.reshape(bf, -1).float()
    yr = y_real.detach().reshape(br, -1).float()
    dim = int(xf.shape[1])
    if dim <= 0 or dim > 1024 or int(yr.shape[1]) != dim:
        return x_fake.new_zeros(()), None

    with torch.no_grad():
        cf = cond_fake.detach().reshape(bf, -1)
        cr = cond_real.detach().reshape(br, -1)
        if cf.shape[1] != cr.shape[1]:
            return x_fake.new_zeros(()), None
        w_fr = (cf.unsqueeze(1) == cr.unsqueeze(0)).all(dim=-1).float()
        m_ff_full = (cf.unsqueeze(1) == cf.unsqueeze(0)).all(dim=-1).float()
        m_rr_full = (cr.unsqueeze(1) == cr.unsqueeze(0)).all(dim=-1).float()
        w_ff = m_ff_full.clone()
        w_ff.fill_diagonal_(0.0)
        w_rr = m_rr_full.clone()
        w_rr.fill_diagonal_(0.0)
        if float(torch.stack((w_fr.sum(), w_ff.sum(), w_rr.sum())).amin().item()) < 1.0:
            return x_fake.new_zeros(()), None

        w_fr_n = w_fr / w_fr.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_ff_n = w_ff / w_ff.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_rr_n = w_rr / w_rr.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_fr_n = w_fr_n / w_fr_n.sum().clamp_min(1.0)
        w_ff_n = w_ff_n / w_ff_n.sum().clamp_min(1.0)
        w_rr_n = w_rr_n / w_rr_n.sum().clamp_min(1.0)

        # Vectorized per-class centering in FP64 (0 loops, 0 torch.unique, 0 aten::nonzero, 100% CUDA-deterministic;
        # avoids FP32 GEMM summation drift across large batches with distant class centers).
        nr_row = m_rr_full.sum(dim=1)
        m_rr_d = m_rr_full.double()
        yr_d = yr.double()
        yr_centered = (yr_d - (m_rr_d @ yr_d) / nr_row.double().clamp_min(1.0).unsqueeze(1)).float()
        mu_glob = yr.mean(dim=0)
        if dim <= 64:
            _, inv_l = cholesky_whitener(yr_centered)
            inv_iso: Optional[torch.Tensor] = None
        else:
            inv_l = None
            rms_cls = yr_centered.square().mean().clamp_min(1e-12).sqrt()
            inv_iso = 1.0 / rms_cls

    if inv_l is not None:
        uf = (xf - mu_glob.unsqueeze(0)) @ inv_l.T
        ur = (yr - mu_glob.unsqueeze(0)) @ inv_l.T
    else:
        assert inv_iso is not None
        uf = (xf - mu_glob.unsqueeze(0)) * inv_iso
        ur = (yr - mu_glob.unsqueeze(0)) * inv_iso

    d_fr = safe_sq_dist(uf, ur)
    d_ff = safe_sq_dist(uf, uf)
    with torch.no_grad():
        d_rr = safe_sq_dist(ur, ur)
        d_rr_cls = torch.where(w_rr > 0.5, d_rr, d_rr.new_tensor(float("inf")))
        min_cls = d_rr_cls.amin(dim=1)
        fin_min_mask = torch.isfinite(min_cls)
        n_fin_cls = fin_min_mask.sum()
        min_clean = torch.where(fin_min_mask, min_cls.clamp_min(1e-12), min_cls.new_tensor(float("inf")))
        sorted_min = torch.sort(min_clean).values
        med_idx = ((n_fin_cls - 1) // 2).clamp(0, br - 1)
        med_val = sorted_min.gather(0, med_idx.view(1)).squeeze(0).sqrt().clamp_min(1e-3)
        ell = torch.where(n_fin_cls > 0, med_val, d_rr.new_tensor(0.5))

    inv_sd = 1.0 / math.sqrt(float(dim))
    acc = uf.new_zeros(())
    ed_num_t = uf.new_zeros(())
    ed_den_t = uf.new_ones(())
    for mult in (0.25, 1.0, 4.0):
        c2 = (mult * ell).square()
        r_fr = (w_fr_n * torch.sqrt(d_fr + c2)).sum()
        r_ff = (w_ff_n * torch.sqrt(d_ff + c2)).sum()
        acc = acc + (2.0 * r_fr - r_ff) * inv_sd
        if mult == 1.0:
            with torch.no_grad():
                r_rr = (w_rr_n * torch.sqrt(d_rr + c2)).sum()
                ed_num_t = 2.0 * r_fr.detach() - r_ff.detach() - r_rr
                ed_den_t = (0.5 * (r_fr.detach() + 0.5 * (r_ff.detach() + r_rr))).clamp_min(1e-6)

    with torch.no_grad():
        uf_det = uf.detach()
        spread_num_t = (
            (w_ff_n * d_ff.detach().clamp_min(0.0).sqrt()).sum()
            - (w_rr_n * d_rr.clamp_min(0.0).sqrt()).sum()
        )
        # Vectorized per-class mean & unbiased variance diagnostics (0 loops, 0 aten::nonzero, 0 per-class syncs):
        # each real row i belongs to class cr[i] with nr_row[i] real & nf_at_r[i] fake peers; weighting valid
        # rows by 1/nr_row[i] in FP64 gives exact equal-weight averaging over unique classes with n_r>=4 & n_f>=4.
        nf_row_f = m_ff_full.sum(dim=1)
        nf_at_r = w_fr.sum(dim=0)
        mean_ur_row = (m_rr_full @ ur) / nr_row.clamp_min(1.0).unsqueeze(1)
        mean_uf_row = (m_ff_full @ uf_det) / nf_row_f.clamp_min(1.0).unsqueeze(1)
        mean_uf_at_r = (w_fr.T @ uf_det) / nf_at_r.clamp_min(1.0).unsqueeze(1)
        sq_ur_row = (ur - mean_ur_row).square().sum(dim=1)
        sq_uf_row = (uf_det - mean_uf_row).square().sum(dim=1)
        ss_ur_at_r = m_rr_full @ sq_ur_row
        ss_uf_at_r = w_fr.T @ sq_uf_row
        valid_r = (nr_row >= 3.5) & (nf_at_r >= 3.5)
        md_row = (mean_uf_at_r - mean_ur_row).square().sum(dim=1)
        vx_row = ss_uf_at_r / (nf_at_r * (nf_at_r - 1.0)).clamp_min(1.0)
        vy_row = ss_ur_at_r / (nr_row * (nr_row - 1.0)).clamp_min(1.0)
        ed_den_sq_t = (ed_den_t * ed_den_t).clamp_min(1e-12)
        mu_row = torch.where(valid_r, (md_row - vx_row - vy_row) / ed_den_sq_t, md_row.new_zeros(()))
        inv_nr_d = torch.where(
            valid_r, nr_row.double().clamp_min(1.0).reciprocal(), nr_row.new_zeros((), dtype=torch.float64)
        )
        r_mu_sq_t = (0.16 * ((inv_nr_d * mu_row.double()).sum() / inv_nr_d.sum().clamp_min(1.0))).to(dtype=uf_det.dtype)

        d_fr_cls = torch.where(w_fr > 0.5, d_fr.detach().clamp_min(0.0).sqrt(), d_fr.new_tensor(float("inf")))
        d_rr_e = torch.where(w_rr > 0.5, d_rr.clamp_min(0.0).sqrt(), d_rr.new_tensor(float("inf")))
        xy_row = d_fr_cls.amin(dim=1)
        xy_col = d_fr_cls.amin(dim=0)
        yy_loo = d_rr_e.amin(dim=1)
        v_r = torch.isfinite(xy_row)
        v_c = torch.isfinite(xy_col) & torch.isfinite(yy_loo)
        has_vr_vc_t = (v_r.any() & v_c.any()).to(dtype=uf_det.dtype)
        q75_row = _sorted_finite_quantile(xy_row, v_r, 0.75)
        q75_loo = _sorted_finite_quantile(yy_loo, v_c, 0.75)
        q90_col = _sorted_finite_quantile(xy_col, v_c, 0.90)
        q90_loo = _sorted_finite_quantile(yy_loo, v_c, 0.90)
        # Single packed D2H transfer (constant O(1) sync count independent of n_cls).
        packed_res = torch.stack(
            (ed_num_t, ed_den_t, r_mu_sq_t, spread_num_t, q75_row, q75_loo, q90_col, q90_loo, has_vr_vc_t)
        ).tolist()
        ed_den_safe = max(float(packed_res[1]), 1e-6)
        r_ed = float(packed_res[0]) / ed_den_safe
        r_mu_sq = float(packed_res[2])
        r_spread = float(packed_res[3]) / ed_den_safe
        if packed_res[8] > 0.5:
            r_q90 = 10.2 * (float(packed_res[4]) - float(packed_res[5])) / ed_den_safe
            r_hmax = (float(packed_res[6]) - float(packed_res[7])) / ed_den_safe
        else:
            r_q90 = r_ed
            r_hmax = r_ed
        res_tuple = (r_ed, r_mu_sq, r_spread, r_q90, r_hmax)

    return (float(weight) * (acc / 3.0)).to(dtype=x_fake.dtype), res_tuple


def _iso_marginal_energy(xf: torch.Tensor, yr: torch.Tensor) -> torch.Tensor:
    """Scale-, translation-, rotation-, and real-permutation-invariant multi-scale energy distance."""
    bf = int(xf.shape[0])
    br = int(yr.shape[0])
    with torch.no_grad():
        mu_r = yr.mean(dim=0, keepdim=True)
        r_r = (yr - mu_r).square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
        inv_s = 1.0 / r_r
        ur = (yr - mu_r) * inv_s
        d_rr = safe_sq_dist(ur, ur)
        eye_r = torch.eye(br, dtype=torch.bool, device=yr.device)
        min_rr = d_rr.masked_fill(eye_r, float("inf")).amin(dim=1)
        fin_rr = min_rr[torch.isfinite(min_rr)]
        ell = (
            torch.median(fin_rr.clamp_min(1e-12).sqrt()).clamp_min(1e-3)
            if fin_rr.numel() > 0
            else d_rr.new_tensor(0.5)
        )
        off_ff_f = (~torch.eye(bf, dtype=torch.bool, device=xf.device)).float()
        n_off_ff = float(max(1, bf * (bf - 1)))

    uf = (xf - mu_r) * inv_s
    d_fr = safe_sq_dist(uf, ur)
    d_ff = safe_sq_dist(uf, uf)
    acc = uf.new_zeros(())
    for mult in (0.25, 1.0, 4.0):
        c2 = (mult * ell).square()
        r_fr = torch.sqrt(d_fr + c2).mean()
        r_ff = (torch.sqrt(d_ff + c2) * off_ff_f).sum() / n_off_ff
        acc = acc + (2.0 * r_fr - r_ff)
    return acc / 3.0


def unmasked_marginal_energy_loss(
    x_fake: torch.Tensor,
    y_real: torch.Tensor,
    *,
    weight: float = 0.25,
) -> torch.Tensor:
    """Permutation-invariant, unbiased multi-scale marginal energy distance for singleton-stratum conditioning.

    Uses full unmasked ``B x B`` cross-attraction minus hollow ``B x (B - 1)`` fake-fake repulsion normalized
    by real batch radius (with Law 3.2 orthogonal subspace decomposition strictly gated on
    ``subspace.g_sub > 0.5`` so high-rank multi-mode batches are never projected onto a spurious
    low-rank subspace; 0 ``eigh``, exact rotation/translation/scale/2D-3D-layout invariance, and
    strictly invariant to permuting ``y_real`` so zero 1-to-1 paired regression ``fake[i] -> real[i]`` occurs).
    """
    bf = int(x_fake.shape[0])
    br = int(y_real.shape[0])
    if weight <= 0.0 or bf < 4 or br < 4:
        return x_fake.new_zeros(())
    xf = x_fake.reshape(bf, -1).float()
    yr = y_real.detach().reshape(br, -1).float()
    dim = int(xf.shape[1])
    if dim <= 0 or dim > 1024 or int(yr.shape[1]) != dim:
        return x_fake.new_zeros(())

    subspace = estimate_intrinsic_subspace(yr)
    if subspace is not None and subspace.g_sub > 0.5:
        mu_s = subspace.mu.to(device=xf.device, dtype=xf.dtype)
        u_par = subspace.U_par.to(device=xf.device, dtype=xf.dtype)
        xc = xf - mu_s
        yc = yr - mu_s
        zf = xc @ u_par
        zr = yc @ u_par
        xp = xc - zf @ u_par.T
        yp = yc - zr @ u_par.T
        loss_par = _iso_marginal_energy(zf, zr)
        with torch.no_grad():
            r_par = zr.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
            rms_yp = yp.square().sum(dim=-1).mean().clamp_min(1e-12).sqrt()
            inv_p = 1.0 / torch.maximum(r_par, rms_yp)
            eps_p2 = (0.02 * rms_yp * inv_p).clamp_min(1e-4).square()
            off_ff_f = (~torch.eye(bf, dtype=torch.bool, device=xf.device)).float()
            n_off_ff = float(max(1, bf * (bf - 1)))
        up_f = xp * inv_p
        up_r = yp * inv_p
        dp_fr = safe_sq_dist(up_f, up_r)
        dp_ff = safe_sq_dist(up_f, up_f)
        loss_perp = (
            2.0 * torch.sqrt(dp_fr + eps_p2).mean()
            - (torch.sqrt(dp_ff + eps_p2) * off_ff_f).sum() / n_off_ff
        )
        return (float(weight) * (loss_par + loss_perp)).to(dtype=x_fake.dtype)

    return (float(weight) * _iso_marginal_energy(xf, yr)).to(dtype=x_fake.dtype)


# ---------------------------------------------------------------------------
# Law 3.3b: Bidirectional Continuous BiGAN Joint-Fiber Inversion
# ---------------------------------------------------------------------------

def continuous_bigan_fiber_loss(
    joint_fake: torch.Tensor,
    joint_real: torch.Tensor,
    *,
    record: Any = None,
    allow_state_update: bool = True,
    weight: float = 0.35,
    sw2_frac: float = 0.25,
) -> torch.Tensor:
    """Continuous-support-gated pooled Cholesky-whitened Sinkhorn + Weyl-SW2 BiGAN coupling.

    - Strictly ``0.0`` on discrete atomic BiGANs via ``w_cont = 1 - compute_discrete_atomic_gate(jr)``.
    - Differentiates symmetrically into both generator ``(G(z), z)`` and encoder ``(x, E(x))``.
    - Tracks period-2 bounce (lag-1 sign flips) and 2-step lower envelope of unbiased energy
      discrepancy in ``record.cond_fiber_bank.bigan_state`` (strictly checkpointed & clock-free)
      without setting ``record.t1c_cond_initialized``, keeping generator secant probing active.
    """
    bf = int(joint_fake.shape[0])
    br = int(joint_real.shape[0])
    if weight <= 0.0 or bf < 4 or br < 4:
        return joint_fake.new_zeros(())
    jf = joint_fake.reshape(bf, -1).float()
    jr = joint_real.reshape(br, -1).float()
    dim = int(jf.shape[1])
    if dim < 2 or dim > 128 or int(jr.shape[1]) != dim:
        return joint_fake.new_zeros(())

    with torch.no_grad():
        g_atom_r = compute_discrete_atomic_gate(jr.detach())
    w_cont = 1.0 - float(g_atom_r)
    if w_cont <= 1e-4:
        return joint_fake.new_zeros(())

    pooled = torch.cat((jf.detach(), jr.detach()), dim=0)
    mu, inv_l = cholesky_whitener(pooled)
    uf = (jf - mu.unsqueeze(0)) @ inv_l.T
    ur = (jr - mu.unsqueeze(0)) @ inv_l.T

    bank = getattr(record, "cond_fiber_bank", None) if record is not None else None
    can_mutate = bool(
        allow_state_update
        and record is not None
        and bank is not None
        and hasattr(bank, "get_or_init_bigan_state")
        and torch.is_grad_enabled()
        and not getattr(record, "_in_protected_probe", False)
        and not getattr(record, "_in_probe", False)
    )
    if bank is not None and getattr(bank, "bigan_state", None) is not None:
        phase = float(bank.bigan_state["phase"])
    else:
        phase = 0.0

    l_sink = debiased_sinkhorn_symmetric(uf, ur, diag_med=True)
    if sw2_frac > 0.0:
        dirs = weyl_unit_directions(64, dim, phase, uf.device)
        l_sw2 = sliced_w2_loss(uf, ur, dirs)
        total = (1.0 - float(sw2_frac)) * l_sink + float(sw2_frac) * l_sw2
    else:
        total = l_sink

    if can_mutate:
        assert bank is not None and record is not None
        st = bank.get_or_init_bigan_state()
        st["phase"] = float((float(st["phase"]) + _PHI1) % 1.0)
        r_ed = unbiased_energy_discrepancy(uf, ur)
        if st["prev_r"] is not None:
            dr = float(r_ed - float(st["prev_r"]))
            is_flip = 1.0 if (dr * float(st["prev_dr"]) < 0.0 and abs(dr) > 0.05) else 0.0
            st["flip_ema"] = float(0.90 * float(st["flip_ema"]) + 0.10 * is_flip)
            st["prev_dr"] = dr
            r_lo = min(r_ed, float(st["prev_r"]))
            st["min_ema"] = float(0.96 * float(st["min_ema"]) + 0.04 * max(0.0, r_lo))
        st["prev_r"] = float(r_ed)

        sc = float(st["step_scale"])
        if st["flip_ema"] > 0.35:
            sc = max(0.28, sc * 0.94)
        elif st["min_ema"] < 0.08:
            sc = max(0.30, sc * 0.992)
        elif st["min_ema"] > 0.28 and st["flip_ema"] < 0.15:
            sc = min(1.0, sc * 1.03)
        st["step_scale"] = float(sc)
        if hasattr(record, "_step_scale"):
            record._step_scale = float(sc)

    return (float(weight) * w_cont * total).to(dtype=joint_fake.dtype)


__all__ = [
    "batched_inv_cholesky",
    "batched_spd_solve",
    "bounded_radial_slope_ortho",
    "cholesky_whitener",
    "compute_eb_cond_fiber_loss",
    "continuous_bigan_fiber_loss",
    "debiased_sinkhorn_symmetric",
    "discrete_cond_fiber_energy_loss",
    "evaluate_eb_cond_fiber_stratum",
    "fit_eb_pt_frame",
    "fit_oos_radial_drift_hat",
    "ring_ref_cov_match",
    "safe_sq_dist",
    "same_class_ell_quantile",
    "sliced_w2_loss",
    "split_embedded_discrete_strata",
    "unbiased_energy_discrepancy",
    "weyl_unit_directions",
]
