"""WFR-Core L1 Law-1/3 unified transport functional (conformal energy + critic-guided SW2)."""

from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .core_math import (
    apply_whitener, check_scalar, co_observed_sq_dist, fit_cholesky_whitener, safe_sq_cdist, weyl_rademacher,
)
from .state import WFRCoreState, format_logits_2d

_SCALES = (0.25, 1.0, 4.0)
_MAX_DIRECT_DIM = 64
_SW2_PROJS = 64
def _median_knn_scale(d_rr_sq: Tensor) -> Tensor:
    n = d_rr_sq.shape[0]
    if n <= 1:
        return d_rr_sq.new_tensor(1.0)
    k = min(3, n - 1)
    kth = torch.topk(d_rr_sq.detach(), k + 1, dim=1, largest=False).values[:, -1]
    return torch.median(kth.clamp_min(1e-12).sqrt()).clamp_min(1e-3)
def _sinkhorn_sym_stage(c_ab: Tensor, u: Tensor, eps: Tensor, n_lse: int, n_mv: int, ln_a: float) -> Tensor:
    log_k = -c_ab / eps
    for _ in range(n_lse):
        u = 0.5 * (u + ln_a - torch.logsumexp(u.unsqueeze(0) + log_k, dim=1))
    k_ab = (log_k + u.unsqueeze(1) + u.unsqueeze(0) - ln_a).clamp_max(20.0).exp()
    a = c_ab.new_ones(c_ab.shape[0])
    for _ in range(n_mv):
        a = (a / (k_ab @ a).clamp_min(1e-20)).sqrt().clamp(1e-8, 1e8)
    return u + a.log()
def _sinkhorn_potentials(c_ab: Tensor, eps_hi: Tensor, eps_lo: Tensor, *, sym: bool = False) -> tuple[Tensor, Tensor]:
    na, nb = c_ab.shape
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
def _sinkhorn_side(d_ab: Tensor, d_aa: Tensor, c_ab: Tensor, c_aa: Tensor, pot_b: Tensor, pot_a: Tensor,
                   eps: Tensor, grad_sc: float) -> Tensor:
    pi_ab = torch.softmax(pot_b.unsqueeze(0) - c_ab / eps, dim=1)
    pi_aa = torch.softmax(pot_a.unsqueeze(0) - c_aa / eps, dim=1)
    return ((pi_ab * d_ab).sum(1) - (pi_aa * d_aa).sum(1)).mean() * grad_sc
def _debiased_sinkhorn(u_f: Tensor, u_r: Tensor, *, diag_med: bool = True, max_pts: int = 256) -> Tensor:
    u_f, u_r = u_f[:max_pts], u_r[:max_pts]
    nf, nr, dim = u_f.shape[0], u_r.shape[0], u_f.shape[1]
    if nf < 2 or nr < 2:
        return u_f.new_zeros(())
    inv_2d, grad_sc = 0.5 / float(dim), 0.5 / math.sqrt(float(dim))
    f2, ur_d = u_f.square().sum(1, keepdim=True), u_r.detach()
    r2 = ur_d.square().sum(1, keepdim=True)
    d_fr = (f2 + r2.T - 2.0 * torch.matmul(u_f, ur_d.T)).clamp_min(0.0)
    d_ff = (f2 + f2.detach().T - 2.0 * torch.matmul(u_f, u_f.detach().T)).clamp_min(0.0)
    with torch.no_grad():
        c_fr, c_ff = d_fr.detach() * inv_2d, d_ff.detach() * inv_2d
        c_rr = ((r2 + r2.T - 2.0 * torch.matmul(ur_d, ur_d.T)).clamp_min_(0.0) * inv_2d)
        c_rr_pos = torch.where(c_rr > 1e-6, c_rr, c_rr.new_tensor(1e6))
        med_nn = torch.median(torch.topk(c_rr_pos, min(3, nr - 1), dim=1, largest=False).values[:, -1])
        med_c = torch.where(med_nn < 1e5, med_nn, c_rr.mean().clamp_min(1e-4))
        if diag_med:
            c_ff.diagonal().add_(med_c)
        eps_lo = (0.15 * med_c).clamp(1e-4, 0.05)
        eps_hi = (4.0 * eps_lo).clamp_min(0.05)
        f, g = _sinkhorn_potentials(c_fr, eps_hi, eps_lo)
        fs, _ = _sinkhorn_potentials(c_ff, eps_hi, eps_lo, sym=True)
        c_rr_s = c_rr
        if u_r.requires_grad and diag_med:
            c_rr_s = c_rr.clone()
            c_rr_s.diagonal().add_(med_c)
        gs = _sinkhorn_potentials(c_rr_s, eps_hi, eps_lo, sym=True)[0] if u_r.requires_grad else None
    out = _sinkhorn_side(d_fr, d_ff, c_fr, c_ff, g, fs, eps_lo, grad_sc)
    if gs is None:
        return out
    d_rf, d_rr = safe_sq_cdist(u_r, u_f.detach()), safe_sq_cdist(u_r, u_r.detach())
    return 0.5 * (out + _sinkhorn_side(d_rf, d_rr, c_fr.T, c_rr_s, f, gs, eps_lo, grad_sc))
def _pool_step(k: int) -> int:
    for factor in (8, 4, 2):
        if k > 8 and k % factor == 0:
            return factor
    return 1
def _det_spatial_pool4(x: Tensor) -> Tensor:
    h, w = int(x.shape[-2]), int(x.shape[-1])
    pad_h, pad_w = (-h) % 4, (-w) % 4
    xp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x
    kh, kw = (h + pad_h) // 4, (w + pad_w) // 4
    while kh > 8 or kw > 8:
        sh, sw = _pool_step(kh), _pool_step(kw)
        if sh == 1 and sw == 1:
            break
        xp = F.avg_pool2d(xp, (sh, sw), (sh, sw))
        kh, kw = kh // sh, kw // sw
    return F.avg_pool2d(xp, (kh, kw), (kh, kw)).float().reshape(x.shape[0], -1)
def _iso_standardize(x: Tensor, ref: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    mu = ref.mean(dim=0)
    inv_s = (ref - mu).square().mean().clamp_min(1e-24).rsqrt()
    return (x - mu) * inv_s, (ref - mu) * inv_s, inv_s
def _extract_critic_dirs(x_fake: Tensor, fake_logits: Tensor | None, inv_l: Tensor | None,
                         dim: int | None = None) -> Tensor | None:
    d_eff = int(inv_l.shape[0]) if inv_l is not None else int(dim or x_fake[0].numel())
    if d_eff <= 4 or fake_logits is None or not fake_logits.requires_grad or not x_fake.requires_grad:
        return None
    try:
        grad_x = torch.autograd.grad(fake_logits.float().sum(), x_fake, retain_graph=True, allow_unused=True)[0]
    except RuntimeError:
        return None
    if grad_x is None:
        return None
    g_flat = grad_x.detach().float().reshape(x_fake.shape[0], -1)
    if g_flat.shape[1] != d_eff:
        return None
    gu = g_flat if inv_l is None else torch.linalg.solve_triangular(inv_l.T, g_flat.T, upper=True).T
    norms = gu.norm(dim=1, keepdim=True)
    keep = torch.isfinite(norms.squeeze(1)) & (norms.squeeze(1) > 1e-8)
    return (gu[keep] / norms[keep])[: _SW2_PROJS // 2] if bool(keep.any()) else None
def _critic_guided_dirs(x_fake: Tensor, fake_logits: Tensor | None, inv_l: Tensor | None, phase: float,
                        *, dim: int | None = None) -> Tensor:
    d_eff = int(inv_l.shape[0]) if inv_l is not None else int(dim or x_fake[0].numel())
    dev = x_fake.device if inv_l is None else inv_l.device
    if d_eff == 2:
        ang = (torch.arange(32, device=dev, dtype=torch.float32) + phase) * (3.141592653589793 / 32.0)
        return torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    c_dirs = _extract_critic_dirs(x_fake, fake_logits, inv_l, d_eff)
    need = _SW2_PROJS if c_dirs is None else max(0, _SW2_PROJS - c_dirs.shape[0])
    if need == 0:
        return c_dirs
    raw = weyl_rademacher((need, d_eff), phase=phase, salt=73, device=dev, dtype=torch.float32)
    if d_eff > 1:
        raw = raw + 0.5 * weyl_rademacher((need, d_eff), phase=phase, salt=137, device=dev, dtype=torch.float32)
    r_dirs = raw / raw.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return r_dirs if c_dirs is None else torch.cat((c_dirs, r_dirs), dim=0)
def _sliced_w2(u_fake: Tensor, u_real: Tensor, dirs: Tensor) -> Tensor:
    pf = torch.sort(torch.matmul(u_fake, dirs.T), dim=0).values
    pr = torch.sort(torch.matmul(u_real, dirs.T), dim=0).values
    n_f, n_r = pf.shape[0], pr.shape[0]
    if n_r != n_f:
        pos = torch.linspace(0.0, float(n_r - 1), n_f, device=pr.device)
        lo, hi = pos.floor().long(), pos.ceil().long().clamp_max(n_r - 1)
        frac = (pos - lo.float()).unsqueeze(1)
        pr = pr[lo] * (1.0 - frac) + pr[hi] * frac
    return (pf - pr).square().mean()
def _masked_energy_distance(xf: Tensor, mf: Tensor, xr: Tensor, mr: Tensor) -> Tensor:
    d_fr, v_fr = co_observed_sq_dist(xf, mf, xr, mr)
    d_ff, v_ff = co_observed_sq_dist(xf, mf, xf, mf)
    d_rr, v_rr = co_observed_sq_dist(xr, mr, xr, mr)
    v_ff = v_ff & (~torch.eye(xf.shape[0], device=xf.device, dtype=torch.bool))
    v_rr = v_rr & (~torch.eye(xr.shape[0], device=xr.device, dtype=torch.bool))
    if not (bool(v_fr.any()) and bool(v_ff.any()) and bool(v_rr.any())):
        return xf.new_zeros(())
    scale = torch.median(d_rr.detach()[v_rr].clamp_min(1e-12).sqrt()).clamp_min(1e-3)
    acc = xf.new_zeros(())
    for mult in _SCALES:
        c2 = (mult * scale).square()
        r_fr = torch.where(v_fr, (d_fr + c2).sqrt(), d_fr.new_zeros(())).sum() / v_fr.float().sum().clamp_min(1.0)
        r_ff = torch.where(v_ff, (d_ff + c2).sqrt(), d_ff.new_zeros(())).sum() / v_ff.float().sum().clamp_min(1.0)
        r_rr = torch.where(v_rr, (d_rr + c2).sqrt(), d_rr.new_zeros(())).sum() / v_rr.float().sum().clamp_min(1.0)
        acc = acc + (2.0 * r_fr - r_ff - r_rr) / scale
    return (acc / float(len(_SCALES))).clamp_min(0.0)
def _weighted_energy(d_sq: Tensor, w: Tensor, c2: Tensor) -> Tensor:
    denom = w.sum()
    if float(denom.detach()) <= 1e-8:
        return d_sq.new_zeros(())
    return (w * (d_sq + c2).sqrt()).sum() / denom.clamp_min(1e-8)
def _cond_kernel_weights(cf: Tensor, cr: Tensor, *, is_discrete: bool) -> tuple[Tensor, Tensor, Tensor]:
    bf, br = cf.shape[0], cr.shape[0]
    eye_f = 1.0 - torch.eye(bf, device=cf.device, dtype=torch.float32)
    eye_r = 1.0 - torch.eye(br, device=cr.device, dtype=torch.float32)
    if is_discrete:
        w_fr = (cf.unsqueeze(1) == cr.unsqueeze(0)).all(dim=-1).float()
        w_ff = (cf.unsqueeze(1) == cf.unsqueeze(0)).all(dim=-1).float() * eye_f
        w_rr = (cr.unsqueeze(1) == cr.unsqueeze(0)).all(dim=-1).float() * eye_r
    else:
        mu_c, inv_c = fit_cholesky_whitener(cr)
        uc_f, uc_r = apply_whitener(cf, mu_c, inv_c), apply_whitener(cr, mu_c, inv_c)
        dc_rr = safe_sq_cdist(uc_r)
        h2 = (0.5 * _median_knn_scale(dc_rr)).square().clamp_min(1e-4)
        w_fr = torch.exp(-0.5 * safe_sq_cdist(uc_f, uc_r) / h2).detach()
        w_ff = torch.exp(-0.5 * safe_sq_cdist(uc_f) / h2).detach() * eye_f
        w_rr = torch.exp(-0.5 * dc_rr / h2).detach() * eye_r
    if bf == br and bool(torch.equal(cf.detach(), cr.detach())):
        w_fr = w_fr * eye_f
    return w_fr, w_ff, w_rr
def _batched_cholesky_ridge(g_cc: Tensor, g_cy: Tensor) -> Tensor:
    nq, dc = g_cc.shape[0], g_cc.shape[1]
    eye = torch.eye(dc, device=g_cc.device, dtype=torch.float64).unsqueeze(0)
    tr = g_cc.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    reg = 0.5 * (g_cc + g_cc.transpose(-2, -1)) + (1e-2 * tr) * eye
    chol, info = torch.linalg.cholesky_ex(reg, check_errors=False)
    b_c = torch.cholesky_solve(g_cy, chol, upper=False)
    b_d = g_cy / reg.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).unsqueeze(-1)
    bad = (info != 0) | (~torch.isfinite(b_c).all(dim=(-2, -1)))
    return torch.where(bad.view(nq, 1, 1), b_d, b_c).float()
def _batched_inv_cholesky(cov_r: Tensor) -> Tensor:
    nq, dx = cov_r.shape[0], cov_r.shape[1]
    cov = 0.5 * (cov_r + cov_r.transpose(-2, -1))
    diag = cov.diagonal(dim1=-2, dim2=-1)
    reg = diag.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12) * 1e-2
    eye = torch.eye(dx, device=cov.device, dtype=torch.float64).unsqueeze(0)
    chol, info = torch.linalg.cholesky_ex(cov + reg * eye, check_errors=False)
    inv_l = torch.linalg.solve_triangular(chol, eye.expand(nq, dx, dx), upper=False)
    fb = torch.diag_embed(diag.clamp_min(1e-12).rsqrt())
    bad = (info != 0) | (~torch.isfinite(inv_l).all(dim=(-2, -1)))
    return torch.where(bad.view(nq, 1, 1), fb, inv_l).float()
@torch.no_grad()
def _fit_local_pt_frame(uc_q: Tensor, uc_p: Tensor, y_p: Tensor) -> tuple[Tensor, Tensor]:
    k = min(48, int(uc_p.shape[0]))
    d_nn, idx = torch.topk(safe_sq_cdist(uc_q, uc_p), k, dim=1, largest=False)
    h2 = torch.median(d_nn[:, min(k - 1, max(3, k // 4))]).clamp_min(1e-4)
    w3 = torch.softmax(-0.5 * d_nn / h2, dim=1).unsqueeze(-1)
    c_nn, y_nn = uc_p[idx], y_p[idx]
    c_bar, y_bar = (w3 * c_nn).sum(dim=1), (w3 * y_nn).sum(dim=1)
    dc_nn, dy_nn = c_nn - c_bar.unsqueeze(1), y_nn - y_bar.unsqueeze(1)
    w_dc = (w3 * dc_nn).transpose(1, 2)
    slope = _batched_cholesky_ridge(torch.matmul(w_dc, dc_nn).double(), torch.matmul(w_dc, dy_nn).double())
    mu_q = y_bar + torch.bmm((uc_q - c_bar).unsqueeze(1), slope).squeeze(1)
    res_nn = dy_nn - torch.bmm(dc_nn, slope)
    cov_r = torch.matmul((w3 * res_nn).transpose(1, 2), res_nn).double()
    return mu_q, _batched_inv_cholesky(cov_r)
def _pt_resid_transport(xf: Tensor, xr_p: Tensor, cf: Tensor, cr_p: Tensor) -> Tensor:
    mu_c, inv_c = fit_cholesky_whitener(cr_p)
    uc_f, uc_p = apply_whitener(cf, mu_c, inv_c), apply_whitener(cr_p, mu_c, inv_c)
    uc_r, yr_c = uc_p[:256], xr_p[:256]
    mu_f, inv_lf = _fit_local_pt_frame(uc_f, uc_p, xr_p)
    mu_r, inv_lr = _fit_local_pt_frame(uc_r, uc_p, xr_p)
    zf = torch.bmm((xf - mu_f).unsqueeze(1), inv_lf.transpose(1, 2)).squeeze(1)
    zr = torch.bmm((yr_c - mu_r).unsqueeze(1), inv_lr.transpose(1, 2)).squeeze(1)
    return _debiased_sinkhorn(torch.cat((zf, 0.45 * uc_f), dim=1), torch.cat((zr, 0.45 * uc_r), dim=1), diag_med=True)
def _triangle_bary_terms(z_table: Tensor, gx_all: Tensor, nn_idx: Tensor, ell_sq: Tensor):
    n_tri = min(int(z_table.shape[0]), 64)
    ti, tj, tm = torch.arange(n_tri, device=z_table.device), nn_idx[:n_tri, 0], nn_idx[:n_tri, 1]
    e_ij = (gx_all[ti] - gx_all[tj]).square().sum(dim=1)
    e_im = (gx_all[ti] - gx_all[tm]).square().sum(dim=1)
    e_jm = (gx_all[tj] - gx_all[tm]).square().sum(dim=1)
    tri_diam = torch.maximum(torch.maximum(e_ij, e_im), e_jm).detach()
    in_tri = torch.exp(-0.5 * (tri_diam / (6.0 * ell_sq)).clamp_max(20.0))
    z_bar = (z_table[ti] + z_table[tj] + z_table[tm]) / 3.0
    g_lin = (gx_all[ti] + gx_all[tj] + gx_all[tm]) / 3.0
    return z_bar, g_lin, in_tri, tri_diam

class WFRCoreTransport:
    """Unified transport functional for WFR-Core (0.0 on non-spatial d > 64)."""
    def __init__(self, *, weight: float = 0.35, chart_weight: float = 0.25) -> None:
        self.weight = check_scalar(weight, "weight", lo=0.0)
        self.chart_weight = check_scalar(chart_weight, "chart_weight", lo=0.0)
    def _ref_pool(self, xr: Tensor, record: WFRCoreState | None) -> Tensor:
        rx = None if record is None else record.get_reservoir(xr.device)[0]
        return rx if (rx is not None and rx.shape[1] == xr.shape[1]) else xr.detach().float()
    def _cond_pool(self, xr: Tensor, cr: Tensor, record: WFRCoreState | None) -> tuple[Tensor, Tensor]:
        if record is not None:
            rx, rc, _ = record.get_reservoir(xr.device)
            if (rx is not None and rc is not None and rx.shape[1] == xr.shape[1]
                    and rc.shape[1] == cr.shape[1] and rx.shape[0] >= xr.shape[0]):
                return rx, rc
        return xr, cr.float()
    def _spatial_transport(self, x_fake: Tensor, x_real: Tensor, dim: int, record) -> Tensor:
        if dim > _MAX_DIRECT_DIM:
            if x_fake.shape[1] * 16 > _MAX_DIRECT_DIM or x_fake.shape[-2] < 4 or x_fake.shape[-1] < 4:
                return x_fake.new_zeros(())
            pf, pr = _det_spatial_pool4(x_fake), _det_spatial_pool4(x_real.detach())
            u_f, u_r, _ = _iso_standardize(pf, pr)
            return 0.35 * self.weight * _debiased_sinkhorn(u_f, u_r, diag_med=False)
        xf = x_fake.float().reshape(x_fake.shape[0], dim)
        xr = x_real.detach().float().reshape(x_real.shape[0], dim)
        ref = self._ref_pool(xr, record)
        src = ref if ref.shape[0] >= xr.shape[0] else xr
        u_f, u_r, _ = _iso_standardize(xf, src)
        return self.weight * _debiased_sinkhorn(u_f, u_r, diag_med=False)
    def vector_transport(self, x_fake: Tensor, x_real: Tensor, fake_logits: Tensor | None, *, record=None) -> Tensor:
        bf, br, dim = x_fake.shape[0], x_real.shape[0], x_fake[0].numel()
        if self.weight == 0.0 or bf < 2 or br < 2:
            return x_fake.new_zeros(())
        if x_fake.ndim == 4:
            return self._spatial_transport(x_fake, x_real, dim, record)
        if dim > _MAX_DIRECT_DIM:
            return x_fake.new_zeros(())
        xf, xr = x_fake.float().reshape(bf, dim), x_real.detach().float().reshape(br, dim)
        ref = self._ref_pool(xr, record)
        src = ref if ref.shape[0] >= br else xr
        u_f, u_ref, _ = _iso_standardize(xf, src)
        dirs = _critic_guided_dirs(x_fake, fake_logits, None, 0.0 if record is None else record.chord_phase, dim=dim)
        s_loss = _debiased_sinkhorn(u_f, u_ref, diag_med=True)
        return self.weight * (0.75 * s_loss + 0.25 * _sliced_w2(u_f, u_ref, dirs))
    def masked_transport(self, xf_obs: Tensor, mf: Tensor, xr_obs: Tensor, mr: Tensor, *, record=None) -> Tensor:
        if self.weight == 0.0 or xf_obs.shape[0] < 2 or xr_obs.shape[0] < 2:
            return xf_obs.new_zeros(())
        xr_pool, mr_pool = xr_obs.detach(), mr.detach()
        if record is not None:
            rx, _, rm = record.get_reservoir(xf_obs.device)
            if rx is not None and rm is not None and rx.shape[1] == xr_obs.shape[1] and rm.shape[1] == mr.shape[1]:
                xr_pool, mr_pool = rx, rm
        return self.weight * _masked_energy_distance(xf_obs, mf, xr_pool, mr_pool)
    def conditional_transport(self, x_fake, x_real, c_fake, c_real, *, is_discrete: bool, record=None) -> Tensor:
        dim = x_fake[0].numel()
        if self.weight == 0.0 or x_fake.shape[0] < 2 or x_real.shape[0] < 2 or dim > _MAX_DIRECT_DIM:
            return x_fake.new_zeros(())
        xf, xr = x_fake.float().reshape(x_fake.shape[0], dim), x_real.detach().float().reshape(x_real.shape[0], dim)
        cf, cr = c_fake.detach().reshape(xf.shape[0], -1), c_real.detach().reshape(xr.shape[0], -1)
        if not is_discrete:
            xr_p, cr_p = self._cond_pool(xr, cr, record)
            if xr_p.shape[0] >= max(8, cr_p.shape[1] + 3):
                return self.weight * _pt_resid_transport(xf, xr_p, cf.float(), cr_p)
        mu, inv_l = fit_cholesky_whitener(self._ref_pool(xr, record))
        u_f, u_r = apply_whitener(xf, mu, inv_l), apply_whitener(xr, mu, inv_l)
        w_fr, w_ff, w_rr = _cond_kernel_weights(cf, cr, is_discrete=is_discrete)
        d_fr, d_ff, d_rr = safe_sq_cdist(u_f, u_r), safe_sq_cdist(u_f), safe_sq_cdist(u_r)
        ell, inv_sd = _median_knn_scale(d_rr), 1.0 / math.sqrt(float(dim))
        acc = xf.new_zeros(())
        for mult in _SCALES:
            c2 = (mult * ell).square()
            acc = acc + (2.0 * _weighted_energy(d_fr, w_fr, c2)
                         - _weighted_energy(d_ff, w_ff, c2) - _weighted_energy(d_rr, w_rr, c2)) * inv_sd
        return self.weight * (acc / float(len(_SCALES))).clamp_min(0.0)
    def joint_bigan_transport(self, joint_fake, joint_real, fake_logits, *, fake_parts=None, real_parts=None,
                              record=None) -> Tensor:
        del fake_parts, real_parts
        dim = joint_fake[0].numel()
        if self.weight == 0.0 or joint_fake.shape[0] < 2 or joint_real.shape[0] < 2 or dim > _MAX_DIRECT_DIM * 2:
            return joint_fake.new_zeros(())
        jf, jr = joint_fake.float().reshape(-1, dim), joint_real.float().reshape(-1, dim)
        mu, inv_l = fit_cholesky_whitener(torch.cat((jf.detach(), jr.detach()), dim=0))
        uf, ur = apply_whitener(jf, mu, inv_l), apply_whitener(jr, mu, inv_l)
        dirs = _critic_guided_dirs(joint_fake, fake_logits, inv_l, 0.0 if record is None else record.chord_phase)
        return self.weight * (0.75 * _debiased_sinkhorn(uf, ur, diag_med=True) + 0.25 * _sliced_w2(uf, ur, dirs))
    def sparse_chart_loss(self, z_table: Tensor, gen_fn, critic_fn, real_batch: Tensor, d_real_mean: Tensor) -> Tensor:
        n = z_table.shape[0]
        if self.chart_weight == 0.0 or n < 4 or n > 128 or real_batch[0].numel() > _MAX_DIRECT_DIM:
            return z_table.new_zeros(())
        z_det, k = z_table.detach().float(), min(3, n - 1)
        eye = torch.eye(n, device=z_det.device, dtype=torch.bool)
        nn_idx = torch.topk(safe_sq_cdist(z_det).masked_fill(eye, float("inf")), k, dim=1, largest=False).indices
        src, dst = torch.arange(n, device=z_det.device).unsqueeze(1).expand(-1, k).reshape(-1), nn_idx.reshape(-1)
        keep = src < dst
        if not bool(keep.any()):
            return z_table.new_zeros(())
        src, dst = src[keep][:64], dst[keep][:64]
        n_e, gx_all = int(src.shape[0]), gen_fn(z_table).float().reshape(n, -1)
        xr_flat = real_batch.detach().float().reshape(real_batch.shape[0], -1)
        ell_sq = _median_knn_scale(safe_sq_cdist(xr_flat)).square()
        x_var = xr_flat.var(dim=0, unbiased=False).mean().clamp_min(1e-6)
        edge_x_sq = (gx_all[src] - gx_all[dst]).square().sum(dim=1)
        edge_z_sq = (z_table[src] - z_table[dst]).float().square().sum(dim=1).clamp_min(1e-6)
        in_man = torch.exp(-0.5 * (edge_x_sq.detach() / (4.0 * ell_sq)).clamp_max(20.0))
        z_mid = 0.5 * (z_table[src] + z_table[dst])
        z_bar, g_lin, in_tri, tri_diam = _triangle_bary_terms(z_table, gx_all, nn_idx, ell_sq)
        g_cat = gen_fn(torch.cat((z_mid, z_bar), dim=0))
        d_cat = format_logits_2d(critic_fn(g_cat), g_cat.shape[0]).float().mean(dim=1)
        d_ref = d_real_mean.detach().float()
        g_bar = g_cat[n_e:].float().reshape(z_bar.shape[0], -1)
        curv = (in_tri * (g_bar - g_lin).square().sum(dim=1) / (tri_diam.clamp_min(1e-4) + x_var)).mean()
        edge_l = (
            0.25 * (in_man * edge_x_sq / (edge_z_sq * x_var)).mean()
            + (in_man * F.softplus(-(d_cat[:n_e] - d_ref))).mean()
        )
        tri_l = (in_tri * F.softplus(-(d_cat[n_e:] - d_ref))).mean() + 0.15 * curv
        return self.chart_weight * (edge_l + tri_l)

__all__ = ["WFRCoreTransport"]
