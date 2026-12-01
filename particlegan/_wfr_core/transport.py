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
def _sinkhorn_potentials(c_ab: Tensor, eps_hi: Tensor, eps_lo: Tensor, *, sym: bool = False) -> tuple[Tensor, Tensor]:
    na, nb = c_ab.shape
    ln_a, ln_b = math.log(float(na)), math.log(float(nb))
    u, v = c_ab.new_zeros(na), c_ab.new_zeros(nb)
    for idx, (eps, n_it) in enumerate(((eps_hi, 4 if sym else 5), (eps_lo, 3))):
        if idx:
            u, v = u * (eps_hi / eps_lo), v * (eps_hi / eps_lo)
        k_ab = -c_ab / eps
        for _ in range(n_it):
            if sym:
                u = 0.5 * (u + ln_a - torch.logsumexp(u.unsqueeze(0) + k_ab, dim=1))
            else:
                u = ln_b - torch.logsumexp(v.unsqueeze(0) + k_ab, dim=1)
                v = ln_a - torch.logsumexp(u.unsqueeze(1) + k_ab, dim=0)
    return (u, u) if sym else (u, v)
def _sinkhorn_side(d_ab: Tensor, d_aa: Tensor, c_ab: Tensor, c_aa: Tensor, pot_b: Tensor, pot_a: Tensor,
                   eps: Tensor, inv_2d: float) -> Tensor:
    pi_ab = torch.softmax(pot_b.unsqueeze(0) - c_ab / eps, dim=1)
    pi_aa = torch.softmax(pot_a.unsqueeze(0) - c_aa / eps, dim=1)
    return ((pi_ab * d_ab).sum(1) - (pi_aa * d_aa).sum(1)).mean() * inv_2d
def _debiased_sinkhorn(u_f: Tensor, u_r: Tensor, *, max_pts: int = 256) -> Tensor:
    u_f, u_r = u_f[:max_pts], u_r[:max_pts]
    nf, nr, dim = u_f.shape[0], u_r.shape[0], u_f.shape[1]
    if nf < 2 or nr < 2:
        return u_f.new_zeros(())
    inv_2d = 0.5 / float(dim)
    f2, ur_d = u_f.square().sum(1, keepdim=True), u_r.detach()
    r2 = ur_d.square().sum(1, keepdim=True)
    d_fr = (f2 + r2.T - 2.0 * torch.matmul(u_f, ur_d.T)).clamp_min(0.0)
    d_ff = (f2 + f2.detach().T - 2.0 * torch.matmul(u_f, u_f.detach().T)).clamp_min(0.0)
    with torch.no_grad():
        c_fr, c_ff = d_fr.detach() * inv_2d, (d_ff.detach() * inv_2d).clone()
        c_rr = ((r2 + r2.T - 2.0 * torch.matmul(ur_d, ur_d.T)).clamp_min_(0.0) * inv_2d)
        c_ff.fill_diagonal_(1e6)
        c_rr.fill_diagonal_(1e6)
        med_c = torch.median(torch.topk(c_rr, min(3, nr - 1), dim=1, largest=False).values[:, -1])
        eps_lo = (0.2 * med_c).clamp(0.008, 0.05)
        eps_hi = (4.0 * eps_lo).clamp_min(0.05)
        f, g = _sinkhorn_potentials(c_fr, eps_hi, eps_lo)
        fs, _ = _sinkhorn_potentials(c_ff, eps_hi, eps_lo, sym=True)
        gs = _sinkhorn_potentials(c_rr, eps_hi, eps_lo, sym=True)[0] if u_r.requires_grad else None
    out = _sinkhorn_side(d_fr, d_ff, c_fr, c_ff, g, fs, eps_lo, inv_2d)
    if gs is None:
        return out
    d_rf, d_rr = safe_sq_cdist(u_r, u_f.detach()), safe_sq_cdist(u_r, u_r.detach())
    return 0.5 * (out + _sinkhorn_side(d_rf, d_rr, c_fr.T, c_rr, f, gs, eps_lo, inv_2d))
def _extract_critic_dirs(x_fake: Tensor, fake_logits: Tensor | None, inv_l: Tensor) -> Tensor | None:
    if inv_l.shape[0] <= 4 or fake_logits is None or not fake_logits.requires_grad or not x_fake.requires_grad:
        return None
    try:
        grad_x = torch.autograd.grad(fake_logits.float().sum(), x_fake, retain_graph=True, allow_unused=True)[0]
    except RuntimeError:
        return None
    if grad_x is None:
        return None
    g_flat = grad_x.detach().float().reshape(x_fake.shape[0], -1)
    if g_flat.shape[1] != inv_l.shape[0]:
        return None
    gu = torch.linalg.solve_triangular(inv_l.T, g_flat.T, upper=True).T
    norms = gu.norm(dim=1, keepdim=True)
    keep = torch.isfinite(norms.squeeze(1)) & (norms.squeeze(1) > 1e-8)
    return (gu[keep] / norms[keep])[: _SW2_PROJS // 2] if bool(keep.any()) else None
def _critic_guided_dirs(x_fake: Tensor, fake_logits: Tensor | None, inv_l: Tensor, phase: float) -> Tensor:
    dim, dev = inv_l.shape[0], inv_l.device
    if dim == 2:
        ang = (torch.arange(32, device=dev, dtype=torch.float32) + phase) * (3.141592653589793 / 32.0)
        return torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    c_dirs = _extract_critic_dirs(x_fake, fake_logits, inv_l)
    need = _SW2_PROJS if c_dirs is None else max(0, _SW2_PROJS - c_dirs.shape[0])
    if need == 0:
        return c_dirs
    raw = weyl_rademacher((need, dim), phase=phase, salt=73, device=dev, dtype=torch.float32)
    if dim > 1:
        raw = raw + 0.5 * weyl_rademacher((need, dim), phase=phase, salt=137, device=dev, dtype=torch.float32)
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

class WFRCoreTransport:
    """Unified transport functional for WFR-Core (0.0 on unmasked spatial images d > 64)."""
    def __init__(self, *, weight: float = 0.35, chart_weight: float = 0.25) -> None:
        self.weight = check_scalar(weight, "weight", lo=0.0)
        self.chart_weight = check_scalar(chart_weight, "chart_weight", lo=0.0)
    def _ref_pool(self, xr: Tensor, record: WFRCoreState | None) -> Tensor:
        rx = None if record is None else record.get_reservoir(xr.device)[0]
        return rx if (rx is not None and rx.shape[1] == xr.shape[1]) else xr.detach().float()
    def vector_transport(self, x_fake: Tensor, x_real: Tensor, fake_logits: Tensor | None, *, record=None) -> Tensor:
        bf, br, dim = x_fake.shape[0], x_real.shape[0], x_fake[0].numel()
        if self.weight == 0.0 or dim > _MAX_DIRECT_DIM or bf < 2 or br < 2:
            return x_fake.new_zeros(())
        xf, xr = x_fake.float().reshape(bf, dim), x_real.detach().float().reshape(br, dim)
        ref = self._ref_pool(xr, record)
        mu, inv_l = fit_cholesky_whitener(ref)
        u_f = apply_whitener(xf, mu, inv_l)
        u_ref = apply_whitener(ref if ref.shape[0] >= br else xr, mu, inv_l)
        dirs = _critic_guided_dirs(x_fake, fake_logits, inv_l, 0.0 if record is None else record.chord_phase)
        return self.weight * (0.75 * _debiased_sinkhorn(u_f, u_ref) + 0.25 * _sliced_w2(u_f, u_ref, dirs))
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
        return self.weight * (0.75 * _debiased_sinkhorn(uf, ur) + 0.25 * _sliced_w2(uf, ur, dirs))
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
        z_mid, gx_all = 0.5 * (z_table[src] + z_table[dst]), gen_fn(z_table).float().reshape(n, -1)
        xr_flat = real_batch.detach().float().reshape(real_batch.shape[0], -1)
        ell_r = _median_knn_scale(safe_sq_cdist(xr_flat))
        edge_x_sq = (gx_all[src] - gx_all[dst]).square().sum(dim=1)
        edge_z_sq = (z_table[src] - z_table[dst]).float().square().sum(dim=1).clamp_min(1e-6)
        in_man = torch.exp(-0.5 * (edge_x_sq.detach() / (4.0 * ell_r.square())).clamp_max(20.0))
        x_var = xr_flat.var(dim=0, unbiased=False).mean().clamp_min(1e-6)
        d_mid = format_logits_2d(critic_fn(gen_fn(z_mid)), z_mid.shape[0]).float().mean(dim=1)
        return self.chart_weight * (
            0.25 * (in_man * edge_x_sq / (edge_z_sq * x_var)).mean()
            + (in_man * F.softplus(-(d_mid - d_real_mean.detach().float()))).mean()
        )

__all__ = ["WFRCoreTransport"]
