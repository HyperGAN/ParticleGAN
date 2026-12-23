"""Unified-v22 4-Law Anisotropic Covariance Pullback Prior Dynamics.

Upgrades ``_unified_v11/prior.py`` to close D-07 and D-12 while solving anisotropic rotated
ellipses (``fl_law1_aniso_unequal_modes``) and noisy Zipf discrete codebooks
(``fl_law1_noisy_atomic_codebook``) with zero task-specific branching:
1. **Per-Prototype Covariance Tracking & Exact Law of Total Covariance (LTC, D-07):**
   Tracks symmetric PSD ``proto_cov[K, D, D]`` (with ``proto_var == trace(proto_cov) / D``)
   with exact LTC updates on Gersho merges, exact principal-axis LTC splits (retaining
   100% total covariance and exact ``0.84 * v`` isotropic 2D variance instead of ``0.65 * v``),
   and exact ``w_fake_ema`` unit-mass conservation after uncovered-mode teleports.
2. **Directional Anisotropic LTC Coalescence & Whitened Pullback Isometry:**
   Replaces scalar-trace sibling/isolation gates (eliminating the ``kappa* = 8.665``
   anisotropic disconnection cliff and 62%–68% Frobenius covariance collapse) with directional
   covariance gates and exact LTC covariance coalescence, paired with clean-center OT on all
   externally isolated modes (``1 <= |C| <= 4``) and eigenframe-whitened pullback covariance
   matching (zero ``eigh`` / SVD / ``pinv`` / ``autograd.grad`` and zero extra generator passes).
3. **Starvation-Free Zero-Mean Laguerre Dual & Occam Pruning (D-12):**
   Prevents global ``tv_floor`` deadbands from permanently starving minority modes/Zipf atoms,
   enforces zero-mean Laguerre gauge after clamping, and prunes the two proven-redundant
   Round-4 epicycles (4-tangent 4D pullback probe and point-mass forward-AD weighting).
"""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .._bispf.thermal import _read_thermal
from .._stats import knn_excluding_self, pairwise_sq_dist
from .._t4_arch.pullback import _deterministic_box_muller
from ..bispf import BISPFGates, SBNPPriorRegularizer
from ..moment_tether import pooled_reference_moments
from ..optim.constraint_geometry import constraint_geometry_backward
from ..particle_prior import MoGParticlePrior
from ..priors import unwrap_prior
from .atomic import _weyl_tie, compute_atomic_quotas
from .critic import record_unified_v22_generator_probe
from .loss import _principal_axis_power_zerosync
from .obs_metric import is_singular_local_manifold_batch

_PHI1 = 0.6180339887498949

_PRIOR_V22_KEYS = frozenset({
    "schema",
    "quantizer_initialized",
    "proto_c",
    "proto_var",
    "proto_cov",
    "push_cov",
    "proto_w",
    "proto_hits",
    "v_push",
    "psi",
    "w_fake_ema",
    "phase",
    "iso_initialized",
    "iso_ema",
    "res_ema",
    "iso_err_ema",
    "rows_initialized",
    "row_m",
    "row_v",
    "row_n",
    "ledger_initialized",
    "row_pos",
    "row_tgt_pos",
    "row_valid",
})


def _quantile_1d_sorted(s: torch.Tensor, q: float) -> torch.Tensor:
    """Bit-exact 1D linear-interpolation quantile on an already-sorted 1D tensor."""
    n = int(s.numel())
    if n <= 1:
        return s.reshape(()) if n == 1 else s.new_zeros(())
    qf = struct.unpack("f", struct.pack("f", float(q)))[0] if s.dtype == torch.float32 else float(q)
    pos = qf * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return s[lo] if lo == hi else torch.lerp(s[lo], s[hi], pos - float(lo))


def _quantile_1d_fast(x: torch.Tensor, q: float) -> torch.Tensor:
    """Bit-exact 1D linear-interpolation quantile matching ``torch.quantile``."""
    n = int(x.numel())
    if n <= 1:
        return x.reshape(()) if n == 1 else x.new_zeros(())
    return _quantile_1d_sorted(x.reshape(-1).sort().values, q)


@torch.no_grad()
def _sym_eigvals2x2(cov: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trig-free closed-form 2x2 symmetric PSD eigenvalues ``(lam1, lam2)`` (0 eigh, 0 syncs)."""
    a = cov[..., 0, 0]
    b = 0.5 * (cov[..., 0, 1] + cov[..., 1, 0])
    d = cov[..., 1, 1]
    tr = a + d
    diff = a - d
    disc = torch.sqrt((diff * diff + 4.0 * b * b).clamp_min(0.0))
    eps_eig = (1e-10 * tr.clamp_min(0.0)).clamp_min(1e-24)
    return torch.maximum(0.5 * (tr + disc), eps_eig), torch.maximum(0.5 * (tr - disc), eps_eig)


@torch.no_grad()
def _sym_eig2x2_from_entries(
    a: torch.Tensor, b: torch.Tensor, d: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direct scalar-entry 2x2 symmetric PSD eigendecomposition (avoids stack+slice overhead)."""
    tr = a + d
    diff = a - d
    disc = torch.sqrt((diff * diff + 4.0 * b * b).clamp_min(0.0))
    eps_eig = (1e-10 * tr.clamp_min(0.0)).clamp_min(1e-24)
    lam1 = torch.maximum(0.5 * (tr + disc), eps_eig)
    lam2 = torch.maximum(0.5 * (tr - disc), eps_eig)
    theta = 0.5 * torch.atan2(2.0 * b, diff)
    return lam1, lam2, torch.cos(theta), torch.sin(theta)


@torch.no_grad()
def _sym_eig2x2_exact(cov: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form 2x2 symmetric PSD eigendecomposition (0 eigh/svd/pinv, 0 syncs).

    Returns ``(lam1, lam2, cos_th, sin_th)`` with scale-relative positive floor and
    principal unit eigenvector ``q1 = (cos_th, sin_th)``, minor ``q2 = (-sin_th, cos_th)``.
    """
    a = cov[..., 0, 0]
    b = 0.5 * (cov[..., 0, 1] + cov[..., 1, 0])
    d = cov[..., 1, 1]
    return _sym_eig2x2_from_entries(a, b, d)


@torch.no_grad()
def _principal_eigenpair(cov: torch.Tensor, fallback_dir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return top eigenpair ``(lam1, v1)`` of symmetric PSD ``[D, D]`` with zero ``eigh``."""
    dim = int(cov.shape[0])
    if dim == 2:
        lam1, lam2, c_th, s_th = _sym_eig2x2_exact(cov)
        iso_like = (lam1 - lam2) <= (1e-6 * lam1)
        v_eig = torch.stack((c_th, s_th), dim=0)
        v1 = torch.where(iso_like, fallback_dir, v_eig)
        v1 = v1 / v1.norm().clamp_min(1e-8)
        return lam1, v1
    v1 = _principal_axis_power_zerosync(cov.float(), iters=6, canonicalize_sign=False)
    v1_norm = v1.norm()
    v1 = torch.where(v1_norm > 1e-8, v1 / v1_norm.clamp_min(1e-8), fallback_dir)
    lam1 = (v1 * (cov.float() @ v1)).sum().clamp_min(1e-24)
    return lam1, v1


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    u = x.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@torch.no_grad()
def _cov_shrink_mp(cov: torch.Tensor, n_eff: torch.Tensor) -> torch.Tensor:
    """Marchenko-Pastur + Wishart-excess SPD shrinkage toward isotropic variance (zero eigh/svd/pinv)."""
    dim = int(cov.shape[-1])
    sym = 0.5 * (cov.float() + cov.float().transpose(-2, -1))
    iso_var = torch.diagonal(sym, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-24)
    n_cov = (n_eff.float() / 3.0).clamp_min(1.0)
    gam = float(dim) / n_cov
    mix_mp = _smoothstep01((gam - 0.25) / 0.75)
    e_iso = float(dim + 1) / n_cov
    e_obs = ((sym / iso_var.view(-1, 1, 1)).square().sum(dim=(-2, -1)) / float(dim) - 1.0).clamp_min(0.0)
    mix_wish = _smoothstep01((2.2 * e_iso - e_obs) / (1.2 * e_iso).clamp_min(1e-6)) * _smoothstep01((gam - 0.05) / 0.20)
    mix = torch.maximum(mix_mp, mix_wish).clamp(1e-4, 1.0)
    eye_d = torch.eye(dim, device=cov.device, dtype=torch.float32)
    return (1.0 - mix.view(-1, 1, 1)) * sym + (mix * iso_var).view(-1, 1, 1) * eye_d.unsqueeze(0)


@torch.no_grad()
def _weyl_rademacher(
    shape: Tuple[int, ...],
    *,
    phase: float,
    salt: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic clock-free +/-1 Rademacher probe tensor with zero RNG mutation."""
    total = math.prod(shape) if shape else 1
    if total == 0:
        return torch.empty(shape, device=device, dtype=dtype)
    seed = (int(math.floor((float(phase) % 1.0) * 1073741824.0)) + int(salt) * 7919) & 0xFFFFFFFF
    val = (
        torch.arange(total, device=device, dtype=torch.int64) * 2654435761 + seed * 3266489917 + 374761393
    ) & 0xFFFFFFFF
    val = ((val ^ (val >> 15)) * 2246822519) & 0xFFFFFFFF
    val = ((val ^ (val >> 13)) * 3266489917) & 0xFFFFFFFF
    return torch.where(((val ^ (val >> 16)) & 1) == 0, 1.0, -1.0).to(dtype).reshape(shape)


@torch.no_grad()
def _cholesky_spd_safe(cov: torch.Tensor) -> torch.Tensor:
    """Zero-eigh/svd/pinv SPD Cholesky factor with relative scale-invariant regularization."""
    sym = 0.5 * (cov.float() + cov.float().transpose(-2, -1))
    dim = int(sym.shape[-1])
    iso_var = torch.diagonal(sym, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-24).unsqueeze(-1)
    eye_d = torch.eye(dim, device=sym.device, dtype=torch.float32)
    chol, info = torch.linalg.cholesky_ex(sym + (1e-4 * iso_var) * eye_d.unsqueeze(0))
    return torch.where((info != 0).view(-1, 1, 1), iso_var.sqrt() * eye_d.unsqueeze(0), chol)


def _burg_gram_cholesky(whitened: torch.Tensor, eye: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Preserve the 0.001 ridge in the exact pullback if FP32 factorization fails."""
    dim_x, dim_z = whitened.shape[-2:]

    def factor(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if dim_x <= dim_z:
            gram = torch.bmm(w, w.transpose(-2, -1))
        else:
            gram = (float(dim_z) / float(dim_x)) * torch.bmm(w.transpose(-2, -1), w)
        gram = 0.5 * (gram + gram.transpose(-2, -1))
        return gram, torch.linalg.cholesky(gram + 1e-3 * eye.to(w.dtype).unsqueeze(0))

    try:
        return factor(whitened)
    except torch.linalg.LinAlgError:
        # Large, nearly dependent rows can round away the diagonal addition.
        # Rebuild from W, not the rounded Gram. Keep the loss and its gradient
        # on the same formula. A second failure must reach the caller.
        if whitened.device.type not in ("cpu", "cuda") or whitened.dtype != torch.float32:
            raise
        return factor(whitened.double())


def _whitened_burg_pullback_v22(
    gen_fn: Any,
    mu_det: torch.Tensor,
    sigma_z: float,
    target_cov: torch.Tensor,
    row_w: torch.Tensor,
    *,
    phase: float = 0.0,
    eps_g: Optional[torch.Tensor] = None,
    dx_det: Optional[torch.Tensor] = None,
    comp_id: Optional[torch.Tensor] = None,
    num_comp: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """O(d_x)-equivariant Cholesky-whitened Burg Log-Det pullback (Law 1.1b, zero eigh/svd/pinv).

    Uses Born-Infeld-compressed exact Cholesky Burg divergence ``tr(G) - log det(G) - r`` for
    ``d_z <= max(d_x, 16)`` (with ``(d_z / d_x) * W^T W`` total-variance conservation when
    ``d_x > d_z``), and an unbiased 2-probe Weyl-Rademacher U-statistic for larger ``d_z``.
    When matched ``(eps_g, dx_det)`` are provided, applies per-component finite-radius curvature
    compensation ``gamma_c = clamp(E[||J eps||^2] / E[||dx||^2], 1.0, 2.0)`` so high-D concave
    MLP bending at Gaussian radius ``sqrt(d_z) * sigma_z`` does not shrink actual pushforward rank.
    """
    batch_n, dim_z = int(mu_det.shape[0]), int(mu_det.shape[1])
    dim_x = int(target_cov.shape[-1])
    use_exact = dim_z <= max(dim_x, 16)
    sub_n = min(batch_n, max(32, 2048 // max(1, dim_z))) if use_exact else min(batch_n, 256)
    mu_sub = mu_det[:sub_n]

    if use_exact:
        dirs = torch.eye(dim_z, device=mu_sub.device, dtype=mu_sub.dtype).unsqueeze(0).expand(sub_n, dim_z, dim_z)
    else:
        d1 = _weyl_rademacher((sub_n, 1, dim_z), phase=phase, salt=1, device=mu_sub.device, dtype=mu_sub.dtype)
        d2 = _weyl_rademacher((sub_n, 1, dim_z), phase=phase, salt=2, device=mu_sub.device, dtype=mu_sub.dtype)
        dirs = torch.cat((d1, d2), dim=1) * (float(dim_z) ** -0.5)

    num_dirs = int(dirs.shape[1])
    offset = float(sigma_z) * dirs
    mu_exp = mu_sub.unsqueeze(1)
    pts = torch.cat(
        ((mu_exp + offset).reshape(sub_n * num_dirs, dim_z), (mu_exp - offset).reshape(sub_n * num_dirs, dim_z)),
        dim=0,
    )
    out = gen_fn(pts).reshape(2, sub_n, num_dirs, dim_x)
    out = out.float() if out.element_size() < 4 else out
    jac = (0.5 * (out[0] - out[1])).float().transpose(-2, -1)  # [sub_n, dim_x, num_dirs]

    with torch.no_grad():
        chol_tgt = _cholesky_spd_safe(target_cov[:sub_n])
        if use_exact and eps_g is not None and dx_det is not None:
            eps_sub = eps_g[:sub_n].detach().float()
            dx_sub = dx_det[:sub_n].detach().float()
            tang_v = torch.bmm(jac.detach(), eps_sub.unsqueeze(-1)).squeeze(-1).square().mean(dim=-1)
            real_v = dx_sub.square().mean(dim=-1)
            if comp_id is not None and num_comp > 0:
                cid_sub = comp_id[:sub_n]
                sum_c = tang_v.new_zeros((num_comp, 3))
                sum_c.index_add_(
                    0,
                    cid_sub,
                    torch.stack((tang_v.new_ones((sub_n,)), tang_v, real_v), dim=-1),
                )
                cnt_c = sum_c[:, 0]
                gamma_c = torch.where(
                    (cnt_c >= 4.0) & (sum_c[:, 2] > 1e-18),
                    (sum_c[:, 1] / sum_c[:, 2].clamp_min(1e-24)).clamp(1.0, 2.0),
                    cnt_c.new_ones((num_comp,)),
                )
                gamma_sub = gamma_c[cid_sub]
            else:
                sum_r = real_v.sum()
                gamma_s = torch.where(
                    sum_r > 1e-18,
                    (tang_v.sum() / sum_r.clamp_min(1e-24)).clamp(1.0, 2.0),
                    tang_v.new_ones(()),
                )
                gamma_sub = gamma_s.expand(sub_n)
            chol_tgt = chol_tgt * gamma_sub.sqrt().view(sub_n, 1, 1)

    whitened = torch.linalg.solve_triangular(chol_tgt, jac, upper=False)
    w_sub = row_w[:sub_n].float()

    if use_exact:
        rank = min(dim_x, dim_z)
        eye_r = torch.eye(rank, device=whitened.device, dtype=torch.float32)
        gram, chol_g = _burg_gram_cholesky(whitened, eye_r)
        logdet = 2.0 * torch.diagonal(chol_g, dim1=-2, dim2=-1).clamp_min(1e-12).log().sum(dim=-1)
        burg = (torch.diagonal(gram, dim1=-2, dim2=-1).sum(dim=-1) - logdet - float(rank) * (1.0 - math.log(1.001))) / float(rank)
        burg_bi = 4.0 * (torch.sqrt(1.0 + 0.5 * burg.clamp_min(0.0)) - 1.0)
        with torch.no_grad():
            frob_err = (gram.detach() - eye_r.unsqueeze(0)).square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(rank))
            burg_err = (2.0 * burg.detach().clamp_min(0.0)).sqrt()
            err_hd = torch.maximum(frob_err, burg_err)
        return (4.5 * (w_sub * burg_bi).mean()).float(), err_hd.float()

    scale = math.sqrt(float(dim_z))
    vec_a = whitened[:, :, 0] * scale
    vec_b = whitened[:, :, 1] * scale
    u_sq = ((vec_a * vec_b).sum(dim=-1).square() - vec_a.square().sum(dim=-1) - vec_b.square().sum(dim=-1) + float(dim_x)) / float(dim_x)
    null_floor = float(max(0, dim_x - dim_z)) / float(dim_x)
    u_err = u_sq - null_floor
    with torch.no_grad():
        frob_err = u_err.detach().mean().clamp_min(0.0).sqrt().expand(sub_n)
    return 2.25 * (w_sub * u_err).mean(), frob_err


@torch.no_grad()
def _is_masked_observation_pair(real: torch.Tensor) -> bool:
    """Intrinsic detection of concatenated masked observations ``[x * m, m]`` (Law 3.1 handoff)."""
    if real.ndim >= 3 and all(int(s) == 1 for s in real.shape[2:]):
        real = real.reshape(real.shape[0], real.shape[1])
    if real.ndim != 2 or int(real.shape[1]) < 4 or (int(real.shape[1]) % 2) != 0 or len(real) == 0:
        return False
    half = int(real.shape[1]) // 2
    x_obs = real[:, :half].detach().float()
    mask = real[:, half:].detach().float()
    is_bin = ((mask == 0.0) | (mask == 1.0)).all().float()
    has_zero = (mask == 0.0).any().float()
    has_one = (mask == 1.0).any().float()
    masked_err = ((1.0 - mask) * x_obs).abs().amax()
    has_cont = ((x_obs != 0.0) & (x_obs != 1.0)).any().float()
    b_bin, b_z, b_o, m_err, b_c = torch.stack((is_bin, has_zero, has_one, masked_err, has_cont)).tolist()
    return (b_bin > 0.5) and (b_z > 0.5) and (b_o > 0.5) and (m_err <= 1e-6) and (b_c > 0.5)


@torch.no_grad()
def _compute_pythagorean_smoothed_cells_v22(
    proto_c: torch.Tensor,
    proto_cov: torch.Tensor,
    proto_w: torch.Tensor,
    *,
    eye_k: Optional[torch.Tensor] = None,
    proto_hits: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact anisotropic Law-of-Total-Covariance coalescence with directional isolation gates.

    Returns ``(c_bar, cov_bar, sigma_bar, w_mat, iso_coal, multicell_coal)``:
    - ``cov_bar[i] = sum_j w_mat[i, j] * (proto_cov[j] + (c_j - c_bar[i])(c_j - c_bar[i])^T)``
      achieving exact 0% covariance Frobenius error on coalesced anisotropic modes.
    - For ``dim == 2``, preserves bit-exact v15 directional sibling and isolation geometry.
    - For ``dim > 2`` (Law 1.1b high-D covariance conservation), applies Marchenko-Pastur SPD
      shrinkage, 2-pass halo absorption, and dimension-free 1D Fisher inter-component isolation
      (``q_inter = dist / (6.0 * sig_ext_dir)`` alongside ``q_intra``) so high-D full-rank modes
      coalesce cleanly without ``sqrt(d)`` isolation blowup.
    """
    k, dim = proto_c.shape
    if eye_k is None or eye_k.shape != (k, k) or eye_k.device != proto_c.device:
        eye_k = torch.eye(k, device=proto_c.device, dtype=torch.float32)
    proto_var = torch.diagonal(proto_cov, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-24)
    if k < 2:
        zeros_b = torch.zeros(k, device=proto_c.device, dtype=torch.bool)
        return proto_c, proto_cov, proto_var.sqrt(), eye_k, zeros_b, zeros_b

    sqrt_d = math.sqrt(float(dim))
    diff_cc = proto_c.unsqueeze(1) - proto_c.unsqueeze(0)  # [K, K, D]
    d_cc = diff_cc.norm(dim=-1)
    u_cc = diff_cc / d_cc.clamp_min(1e-15).unsqueeze(-1)

    hits = proto_hits.float().clamp_min(1.0) if proto_hits is not None else proto_w.new_ones((k,))
    cov_for_dir = _cov_shrink_mp(proto_cov, hits) if dim > 2 else proto_cov

    # Directional std along inter-centroid vector u_ij (identically sqrt(v_i) when isotropic):
    v_dir_i = (torch.bmm(u_cc, cov_for_dir) * u_cc).sum(dim=-1).clamp_min(1e-24)
    sig_dir_i = v_dir_i.sqrt()
    sig_dir_j = sig_dir_i.transpose(0, 1)
    sig_dir_max = torch.maximum(sig_dir_i, sig_dir_j)

    sig_tr = proto_var.sqrt()
    sig_tr_max = torch.maximum(sig_tr.unsqueeze(1), sig_tr.unsqueeze(0))
    sig_tr_min = torch.minimum(sig_tr.unsqueeze(1), sig_tr.unsqueeze(0)).clamp_min(1e-12)

    in_sibling = (d_cc <= (2.6 * sqrt_d * sig_dir_max)) & (sig_tr_max <= (2.2 * sig_tr_min))
    in_sibling.fill_diagonal_(True)

    adj = in_sibling.float()
    # Exact transitive closure in ceil(log2(k)) squarings (2^n_sq >= k - 1 hops).
    n_sq = max(1, (k - 1).bit_length())
    for _ in range(n_sq):
        adj = ((adj @ adj) > 0).float()
    comp_size = adj.sum(dim=1)
    cand_coalesce = (comp_size >= 1.0) & (comp_size < float(k))

    cand_mask = torch.where(cand_coalesce.unsqueeze(1) & cand_coalesce.unsqueeze(0), adj, eye_k)
    cand_w = cand_mask * proto_w.clamp_min(1e-12).unsqueeze(0)
    cand_w.div_(cand_w.sum(dim=1, keepdim=True).clamp_min(1e-12))
    cand_c = cand_w @ proto_c
    cand_diff = proto_c.unsqueeze(0) - cand_c.unsqueeze(1)  # [K, K, D]
    within_cov = (cand_w @ proto_cov.reshape(k, dim * dim)).reshape(k, dim, dim)
    between_cov = torch.bmm((cand_w.unsqueeze(-1) * cand_diff).transpose(1, 2), cand_diff)
    cand_cov = within_cov + between_cov

    if dim > 2:
        # Pass 2: absorb halo sub-prototypes using pass-1 coalesced directional covariance.
        sig_dir_p1 = (torch.bmm(u_cc, cand_cov) * u_cc).sum(dim=-1).clamp_min(1e-24).sqrt().transpose(0, 1)
        scale_compat = sig_tr_max <= (2.2 * sig_tr_min)
        halo_absorb = (d_cc <= (2.6 * sqrt_d * sig_dir_p1)) & ((comp_size >= 1.5) & cand_coalesce).unsqueeze(0) & scale_compat
        adj = ((adj > 0.5) | halo_absorb | halo_absorb.transpose(0, 1)).float()
        for _ in range(n_sq):
            adj = ((adj @ adj) > 0).float()
        comp_size = adj.sum(dim=1)
        cand_coalesce = (comp_size >= 1.0) & (comp_size < float(k))
        cand_mask = torch.where(cand_coalesce.unsqueeze(1) & cand_coalesce.unsqueeze(0), adj, eye_k)
        cand_w = cand_mask * proto_w.clamp_min(1e-12).unsqueeze(0)
        cand_w.div_(cand_w.sum(dim=1, keepdim=True).clamp_min(1e-12))
        cand_c = cand_w @ proto_c
        cand_diff = proto_c.unsqueeze(0) - cand_c.unsqueeze(1)
        cand_cov = (cand_w @ proto_cov.reshape(k, dim * dim)).reshape(k, dim, dim) + torch.bmm(
            (cand_w.unsqueeze(-1) * cand_diff).transpose(1, 2), cand_diff
        )
        cand_cov = 0.5 * (cand_cov + cand_cov.transpose(-2, -1))

        # Dimension-free 1D Fisher inter-component isolation + intra-component diameter check.
        sig_ext_dir = (torch.bmm(u_cc, cand_cov) * u_cc).sum(dim=-1).clamp_min(1e-24).sqrt()
        q_intra = d_cc / (4.2 * sqrt_d * sig_ext_dir).clamp_min(1e-12)
        q_inter = d_cc / (6.0 * sig_ext_dir).clamp_min(1e-12)
        intra_ok = (adj @ (~((q_intra * adj).amax(dim=1) <= 1.0)).float()) < 0.5
        inter_ok = (adj @ (~(q_inter.masked_fill(adj > 0.5, float("inf")).amin(dim=1) >= 1.0)).float()) < 0.5
        comp_isolated = intra_ok & inter_ok
        iso_coal = cand_coalesce & comp_isolated
        iso_coal = iso_coal & ((proto_w * iso_coal.float()).sum() >= 0.70)
        comp_n_eff = (adj @ hits).clamp_min(1.0)
        cand_cov = _cov_shrink_mp(cand_cov, comp_n_eff)
        cand_var = torch.diagonal(cand_cov, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-24)
    else:
        cand_var = torch.diagonal(cand_cov, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-24)
        # Directional external isolation check (reduces bit-exact to ext_d >= 4.2*sqrt(D)*cand_sig when isotropic):
        sig_ext_dir = (torch.bmm(u_cc, cand_cov) * u_cc).sum(dim=-1).clamp_min(1e-24).sqrt()
        ext_ratio = (d_cc / (4.2 * sqrt_d * sig_ext_dir).clamp_min(1e-12)).masked_fill(adj > 0.5, float("inf")).min(dim=1).values
        node_isolated = ext_ratio >= 1.0
        comp_isolated = (adj @ (~node_isolated).float()) < 0.5

        iso_coal = cand_coalesce & comp_isolated
        # Zero-sync majority isolation guard: prevent tiny isolated fragments from flipping global
        # isolated-mode scheduling while the majority of prototypes cover uncoalesced continuous mass.
        iso_coal = iso_coal & (iso_coal.float().mean() >= 0.5)

    multicell_coal = (comp_size > 1.5) & iso_coal
    w_mat = torch.where(iso_coal.unsqueeze(1), cand_w, eye_k)
    c_bar = torch.where(iso_coal.unsqueeze(1), cand_c, proto_c)
    cov_bar = torch.where(iso_coal.view(k, 1, 1), cand_cov, proto_cov)
    var_bar = torch.where(iso_coal, cand_var, proto_var)
    return c_bar, cov_bar, var_bar.sqrt(), w_mat, iso_coal, multicell_coal


@torch.no_grad()
def _sinkhorn_barycenter_fast(
    L_xp: torch.Tensor,
    log_a: float,
    log_b: torch.Tensor,
    c_bar_all: torch.Tensor,
    b: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """10-iteration log-domain Sinkhorn barycenter using fused ``logsumexp`` kernels."""
    v = log_b - torch.logsumexp(L_xp, dim=0)
    u = log_a - torch.logsumexp(L_xp + v.unsqueeze(0), dim=1)
    for _ in range(9):
        v = log_b - torch.logsumexp(L_xp + u.unsqueeze(1), dim=0)
        u = log_a - torch.logsumexp(L_xp + v.unsqueeze(0), dim=1)
    buf = (L_xp + u.unsqueeze(1) + v.unsqueeze(0)).exp_().mul_(float(b))
    buf.div_(buf.sum(dim=1, keepdim=True).clamp_min_(1e-12))
    return (buf @ c_bar_all).to(out_dtype)


_TRIU_IDX_CACHE: Dict[Tuple[int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_triu_indices(m: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (m, device)
    cached = _TRIU_IDX_CACHE.get(key)
    if cached is None:
        idx = torch.triu_indices(m, m, offset=1, device=device)
        cached = (idx[0], idx[1])
        if len(_TRIU_IDX_CACHE) < 64:
            _TRIU_IDX_CACHE[key] = cached
    return cached


def _knn_sq_and_median_bandwidth_zerosync(z: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync exact k-NN squared distances and off-diagonal median squared bandwidth."""
    sq_dist = pairwise_sq_dist(z)
    with torch.no_grad():
        m = int(sq_dist.shape[0])
        if m < 2:
            r_med_sq = sq_dist.new_full((), 1e-12)
        else:
            iu, ju = _get_triu_indices(m, sq_dist.device)
            r_med_sq = torch.median(sq_dist[iu, ju]).clamp_min(1e-12)
    knn_sq_dist, _ = knn_excluding_self(sq_dist, k)
    return knn_sq_dist, r_med_sq


def _has_positive_prior_sigma(prior: nn.Module) -> bool:
    """Zero-sync intrinsic check matching ``_resolve_v22_prior_kernel(...)[1] > 0.0``."""
    base_prior = unwrap_prior(prior)
    if getattr(base_prior, "code_law", "table") != "table":
        return False
    if not bool(getattr(prior, "transforms_codes", False)):
        return isinstance(base_prior, MoGParticlePrior) and bool(getattr(base_prior, "_noise_enabled", False))
    manips = tuple(getattr(prior, "manipulators", ()))
    return (
        len(manips) == 1
        and type(manips[0]).__name__ == "NormalNoiseManipulator"
        and float(getattr(manips[0], "kappa_radial", 1.0)) == 1.0
        and float(manips[0].sigma) > 0.0
    )


def _resolve_v22_prior_kernel(
    prior: nn.Module,
    latent: torch.Tensor,
    indices: torch.Tensor,
) -> Tuple[torch.Tensor, float, bool, bool]:
    """Zero-sync extraction of ``(mu_g, sigma_z, has_sigma, can_condense_table)``."""
    base_prior = unwrap_prior(prior)
    if getattr(base_prior, "code_law", "table") != "table":
        return latent.detach(), 0.0, False, False
    if not bool(getattr(prior, "transforms_codes", False)):
        if isinstance(base_prior, MoGParticlePrior):
            has_sigma = bool(getattr(base_prior, "_noise_enabled", False))
            sigma_z = base_prior._cached_sigma_float() if has_sigma else 0.0
            return base_prior.means()[indices], sigma_z, sigma_z > 0.0, True
        return base_prior.z[indices], 0.0, False, True
    manips = tuple(getattr(prior, "manipulators", ()))
    if (
        len(manips) == 1
        and type(manips[0]).__name__ == "NormalNoiseManipulator"
        and float(getattr(manips[0], "kappa_radial", 1.0)) == 1.0
    ):
        sig_f = float(manips[0].sigma)
        return base_prior.z[indices], sig_f, sig_f > 0.0, True
    return latent.detach(), 0.0, False, False


def _validate_unified_v22_prior_state(state: Any) -> Dict[str, Any]:
    """Strictly validate schema-5 UnifiedV22PriorRegularizer state (rejecting v11..v20 checkpoints)."""
    if not isinstance(state, dict) or set(state) != _PRIOR_V22_KEYS:
        raise ValueError("invalid UnifiedV22PriorRegularizer checkpoint keys")
    if type(state["schema"]) is not int or state["schema"] != 6:
        raise ValueError("unsupported UnifiedV22PriorRegularizer checkpoint schema")
    for bkey in ("quantizer_initialized", "iso_initialized", "rows_initialized", "ledger_initialized"):
        if type(state[bkey]) is not bool:
            raise ValueError(f"invalid UnifiedV22PriorRegularizer boolean field {bkey}")
    for fkey, low, strict_low in (
        ("phase", 0.0, False),
        ("iso_ema", 0.0, True),
        ("res_ema", 0.0, False),
        ("iso_err_ema", 0.0, False),
    ):
        val = state[fkey]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"invalid UnifiedV22PriorRegularizer scalar field {fkey}")
        if float(val) <= low if strict_low else float(val) < low:
            raise ValueError(f"out-of-range UnifiedV22PriorRegularizer scalar field {fkey}")
    if float(state["phase"]) >= 1.0:
        raise ValueError("UnifiedV22PriorRegularizer phase must lie in [0, 1)")

    q_tensors = ("proto_c", "proto_var", "proto_cov", "push_cov", "proto_w", "proto_hits", "v_push", "psi", "w_fake_ema")
    if not state["quantizer_initialized"]:
        if any(state[k] is not None for k in q_tensors):
            raise ValueError("uninitialized UnifiedV22PriorRegularizer quantizer must store None tensors")
    else:
        for k in q_tensors:
            t = state[k]
            if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or not bool(torch.isfinite(t).all()):
                raise ValueError(f"invalid UnifiedV22PriorRegularizer {k} tensor")
        c = state["proto_c"]
        if c.ndim != 2 or c.shape[0] < 1 or c.shape[1] < 1:
            raise ValueError("invalid UnifiedV22PriorRegularizer proto_c shape")
        k_len, dim = int(c.shape[0]), int(c.shape[1])
        for k in ("proto_var", "proto_w", "proto_hits", "psi", "w_fake_ema"):
            if state[k].ndim != 1 or state[k].shape[0] != k_len:
                raise ValueError(f"incompatible UnifiedV22PriorRegularizer {k} shape")
        if tuple(state["v_push"].shape) != (k_len, dim) or bool((state["v_push"] < 0.0).any()):
            raise ValueError("invalid UnifiedV22PriorRegularizer v_push tensor")
        for ck in ("proto_cov", "push_cov"):
            cov = state[ck]
            if tuple(cov.shape) != (k_len, dim, dim) or bool((torch.diagonal(cov, dim1=-2, dim2=-1) <= 0.0).any()):
                raise ValueError(f"invalid UnifiedV22PriorRegularizer {ck} tensor")
        if bool((state["proto_var"] <= 0.0).any()) or bool((state["proto_hits"] <= 0.0).any()):
            raise ValueError("UnifiedV22PriorRegularizer proto_var and proto_hits must be positive")
        for mass_k in ("proto_w", "w_fake_ema"):
            mt = state[mass_k]
            if bool((mt < 0.0).any()) or not math.isclose(float(mt.sum().item()), 1.0, rel_tol=1e-3, abs_tol=1e-3):
                raise ValueError(f"UnifiedV22PriorRegularizer {mass_k} must be nonnegative and sum to 1")

    r_tensors = ("row_m", "row_v", "row_n")
    if not state["rows_initialized"]:
        if any(state[k] is not None for k in r_tensors):
            raise ValueError("uninitialized UnifiedV22PriorRegularizer row state must store None tensors")
    else:
        rm, rv, rn = state["row_m"], state["row_v"], state["row_n"]
        for name, t in zip(r_tensors, (rm, rv, rn)):
            if not isinstance(t, torch.Tensor) or not t.is_floating_point() or not bool(torch.isfinite(t).all()):
                raise ValueError(f"invalid UnifiedV22PriorRegularizer {name} tensor")
        if rm.ndim != 2 or rm.shape[0] < 1 or rm.shape[1] < 1 or rv.shape != (rm.shape[0], 1) or rn.shape != (rm.shape[0], 1):
            raise ValueError("incompatible UnifiedV22PriorRegularizer row tensor shapes")
        if bool((rv < 0.0).any()) or bool((rn < 0.0).any()):
            raise ValueError("UnifiedV22PriorRegularizer row_v and row_n must be nonnegative")

    l_tensors = ("row_pos", "row_tgt_pos", "row_valid")
    if not state["ledger_initialized"]:
        if any(state[k] is not None for k in l_tensors):
            raise ValueError("uninitialized UnifiedV22PriorRegularizer ledger must store None tensors")
    else:
        rp, rtp, rval = state["row_pos"], state["row_tgt_pos"], state["row_valid"]
        for name, t in (("row_pos", rp), ("row_tgt_pos", rtp)):
            if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.ndim != 2 or not bool(torch.isfinite(t).all()):
                raise ValueError(f"invalid UnifiedV22PriorRegularizer {name} tensor")
        if not isinstance(rval, torch.Tensor) or rval.dtype != torch.bool or rval.shape != (rp.shape[0], 2):
            raise ValueError("invalid UnifiedV22PriorRegularizer row_valid tensor")
        if tuple(rtp.shape) != tuple(rp.shape):
            raise ValueError("incompatible UnifiedV22PriorRegularizer ledger tensor shapes")
    return state


class UnifiedV22PriorRegularizer(nn.Module):
    """Recipe-owned Unified-v22 prior regularizer (``prior_regularizer='unified_v22'``)."""

    def __init__(
        self,
        reference: Any = None,
        *,
        weight: float = 1.0,
        target_std: float = 1.0,
        eps: float = 1e-4,
        max_prototypes: int = 256,
        gates: Any = None,
        bound_device: Optional[torch.device] = None,
        bound_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        if type(max_prototypes) is not int or max_prototypes < 2:
            raise ValueError("max_prototypes must be an integer >= 2")
        self.max_prototypes = int(max_prototypes)
        from dataclasses import replace as _dc_replace

        if gates is None:
            base_gates: Any = BISPFGates(shape_gates=False)
        elif isinstance(gates, BISPFGates):
            base_gates = _dc_replace(gates, shape_gates=False)
        else:
            base_gates = gates
        self._active_iso_enabled = bool(base_gates.active("sbnp_active_iso"))
        self._active_iso_above = int(base_gates.sbnp_active_iso_above)
        self._active_iso_weight = float(base_gates.sbnp_active_iso_weight)
        no_eig_gates = (
            _dc_replace(
                base_gates,
                shape_gates=False,
                sbnp_active_iso_enabled=False,
                sbnp_thermal_full_max_dim=max(int(base_gates.sbnp_thermal_full_max_dim), 1 << 30),
            )
            if isinstance(base_gates, BISPFGates)
            else base_gates
        )
        self.fallback = SBNPPriorRegularizer(
            reference, weight=weight, target_std=target_std, eps=eps, gates=no_eig_gates
        )
        self._bound_device = bound_device
        self._bound_shape = bound_shape
        self.unified_record: Any = None
        self.unified_v22_record: Any = None

        self.quantizer_initialized: bool = False
        self.proto_c: Optional[torch.Tensor] = None
        self.proto_var: Optional[torch.Tensor] = None
        self.proto_cov: Optional[torch.Tensor] = None
        self.push_cov: Optional[torch.Tensor] = None
        self.proto_w: Optional[torch.Tensor] = None
        self.proto_hits: Optional[torch.Tensor] = None
        self.v_push: Optional[torch.Tensor] = None
        self.psi: Optional[torch.Tensor] = None
        self.w_fake_ema: Optional[torch.Tensor] = None
        self.phase: float = 0.0
        self.iso_initialized: bool = False
        self._iso_ema_val: float = 1.0
        self._res_ema_val: float = 1.0
        self._iso_err_ema_val: float = 0.0
        self._iso_ema_t: Optional[torch.Tensor] = None
        self._res_ema_t: Optional[torch.Tensor] = None
        self._iso_err_ema_t: Optional[torch.Tensor] = None
        self._cached_ref_key: Optional[Tuple[Any, ...]] = None
        self._cached_ref_total_n: Optional[int] = None
        self._last_raw_var_cache: Optional[Tuple[int, float]] = None
        self._cache_k_key: Optional[Tuple[int, torch.device]] = None
        self._cache_idx_k: Optional[torch.Tensor] = None
        self._cache_eye_k: Optional[torch.Tensor] = None
        self._cache_eye2_key: Optional[Tuple[torch.device, torch.dtype]] = None
        self._cache_eye2: Optional[torch.Tensor] = None
        self._cache_eye_map: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}
        self.rows_initialized: bool = False
        self.row_m: Optional[torch.Tensor] = None
        self.row_v: Optional[torch.Tensor] = None
        self.row_n: Optional[torch.Tensor] = None
        self.ledger_initialized: bool = False
        self.row_pos: Optional[torch.Tensor] = None
        self.row_tgt_pos: Optional[torch.Tensor] = None
        self.row_valid: Optional[torch.Tensor] = None

    def _get_k_helpers(self, k: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (k, device)
        if self._cache_k_key != key or self._cache_idx_k is None or self._cache_eye_k is None:
            self._cache_idx_k = torch.arange(k, device=device, dtype=torch.long)
            self._cache_eye_k = torch.eye(k, device=device, dtype=torch.float32)
            self._cache_k_key = key
        return self._cache_idx_k, self._cache_eye_k

    def _get_eye2(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        if self._cache_eye2_key != key or self._cache_eye2 is None:
            self._cache_eye2 = torch.eye(2, device=device, dtype=dtype).unsqueeze(0)
            self._cache_eye2_key = key
        return self._cache_eye2

    def _get_eye(self, dim: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        key = (dim, str(device), dtype)
        cached = self._cache_eye_map.get(key)
        if cached is None:
            cached = torch.eye(dim, device=device, dtype=dtype)
            self._cache_eye_map[key] = cached
        return cached

    def _flush_ema_scalars(self) -> None:
        pairs = [
            (name, getattr(self, attr, None))
            for name, attr in (("iso_ema", "_iso_ema_t"), ("res_ema", "_res_ema_t"), ("iso_err_ema", "_iso_err_ema_t"))
            if getattr(self, attr, None) is not None
        ]
        if not pairs:
            return
        vals = torch.stack([t for _, t in pairs]).tolist()
        for (name, _), v in zip(pairs, vals):
            setattr(self, f"_{name}_val", float(v))
            setattr(self, f"_{name}_t", None)

    def _get_ema_t(self, name: str, device: torch.device) -> torch.Tensor:
        t = getattr(self, f"_{name}_t", None)
        if t is not None and t.device == device:
            return t
        if t is not None:
            self._flush_ema_scalars()
        return torch.full((), float(getattr(self, f"_{name}_val")), device=device, dtype=torch.float64)

    @property
    def iso_ema(self) -> float:
        if self._iso_ema_t is not None:
            self._flush_ema_scalars()
        return self._iso_ema_val

    @iso_ema.setter
    def iso_ema(self, val: float) -> None:
        self._iso_ema_val = float(val)
        self._iso_ema_t = None

    @property
    def res_ema(self) -> float:
        if self._res_ema_t is not None:
            self._flush_ema_scalars()
        return self._res_ema_val

    @res_ema.setter
    def res_ema(self, val: float) -> None:
        self._res_ema_val = float(val)
        self._res_ema_t = None

    @property
    def iso_err_ema(self) -> float:
        if self._iso_err_ema_t is not None:
            self._flush_ema_scalars()
        return self._iso_err_ema_val

    @iso_err_ema.setter
    def iso_err_ema(self, val: float) -> None:
        self._iso_err_ema_val = float(val)
        self._iso_err_ema_t = None

    @property
    def thermal_source(self) -> Any:
        return self.fallback.thermal_source

    @thermal_source.setter
    def thermal_source(self, value: Any) -> None:
        self.fallback.thermal_source = value

    @property
    def weight(self) -> float:
        return self.fallback.weight

    def _sbnp_fallback_zerosync_with_cov(self, rows: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        fb = self.fallback
        if rows.ndim != 2 or not rows.shape[1]:
            raise ValueError("particles must have shape [batch, positive latent dimension]")
        if fb.weight == 0.0 or not len(rows):
            return rows[:0].sum(), None
        gates = fb.gates
        n, d = rows.shape
        min_dof = fb._min_dof(d)

        cov: Optional[torch.Tensor] = None
        if fb.references:
            initial_mean, initial_covariance, count_t = pooled_reference_moments(fb.references)
            ref_key = tuple(id(r) for r in fb.references)
            if self._cached_ref_key != ref_key or self._cached_ref_total_n is None:
                self._cached_ref_key = ref_key
                self._cached_ref_total_n = int(count_t.item())
            if self._cached_ref_total_n <= min_dof or n <= min_dof or n < 2:
                return rows[:0].sum(), None
            if d != len(initial_mean):
                raise ValueError("sbnp rows and initial reference dimensions differ")
            mean = rows.mean(0)
            variance_scale = initial_covariance.diagonal().clamp_min(0) + fb.eps
            mean_error = ((mean - initial_mean).square() / variance_scale).mean()
            target_sigma = variance_scale.sqrt() * fb.target_std
            centered = rows - mean
            std = (centered.square().mean(0) + fb.eps).sqrt()
            var_loss = F.relu(target_sigma - std).square().mean()
            if d > 1:
                cov = (centered.T @ centered) / max(n - 1, 1)
                denom = variance_scale.unsqueeze(0) * variance_scale.unsqueeze(1) + 1e-6
                if gates.active("sbnp_full_cov") and d <= gates.sbnp_full_cov_max_dim and n <= gates.sbnp_full_cov_max_rows:
                    cov_loss = ((cov - initial_covariance).square() / denom).sum()
                else:
                    cov_loss = ((cov.square() / denom).sum() - (cov.diagonal().square() / denom.diagonal()).sum()) / float(d * d)
            else:
                cov_loss = rows.new_zeros(())
        else:
            if n <= min_dof or n < 2:
                return rows[:0].sum(), None
            mean = rows.mean(0)
            mean_error = rows.new_zeros(())
            centered = rows - mean
            std = (centered.square().mean(0) + fb.eps).sqrt()
            var_loss = F.relu(fb.target_std - std).square().mean()
            if d > 1:
                cov = (centered.T @ centered) / max(n - 1, 1)
                t_var_s = fb.target_std * fb.target_std + fb.eps
                cov_loss = (cov.square().sum() - cov.diagonal().square().sum()) / ((t_var_s * t_var_s + 1e-6) * float(d * d))
            else:
                cov_loss = rows.new_zeros(())

        m_sub = min(n, fb.repel_max_samples)
        z_sub = rows[(torch.arange(m_sub, device=rows.device) * n) // m_sub] if m_sub < n else rows

        local_iso_loss = rows.new_zeros(())
        if gates.active("sbnp_local_iso") and d == gates.sbnp_local_iso_dim and not fb.references and m_sub > gates.sbnp_local_iso_above:
            with torch.no_grad():
                k_iso = min(max(fb.k_nn, d + 1), m_sub - 1)
                _, iso_knn_idx = knn_excluding_self(pairwise_sq_dist(z_sub), k_iso)
            delta_z = z_sub[iso_knn_idx] - z_sub.unsqueeze(1)
            m_loc = torch.einsum("nkd,nke->nde", delta_z, delta_z) / max(1, k_iso)
            tr_m = torch.diagonal(m_loc, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
            a_loc = m_loc - (tr_m / d) * self._get_eye(d, rows.device, rows.dtype).unsqueeze(0)
            local_iso_loss = (a_loc.pow(2).sum(dim=(-2, -1)) / ((tr_m.squeeze(-1).squeeze(-1) / d) + 1e-6).pow(2)).mean()

        is_small_latent = fb._is_small_latent(n, d)
        if is_small_latent:
            eff_k_nn = min(m_sub - 1, max(fb.k_nn, gates.sbnp_small_latent_min_k_nn))
            eff_repel_weight = fb.repel_weight * gates.sbnp_small_latent_repel_mult
            effective_margin = gates.sbnp_small_latent_margin
        else:
            eff_k_nn = fb.k_nn
            eff_repel_weight = fb.repel_weight
            small_margin = gates.active("sbnp_small_margin") and m_sub <= gates.sbnp_small_margin_max_rows
            effective_margin = gates.sbnp_small_margin if small_margin else fb.repel_margin
        k = min(eff_k_nn, m_sub - 1)
        if k > 0 and eff_repel_weight > 0.0:
            knn_sq_dist, r_med_sq = _knn_sq_and_median_bandwidth_zerosync(z_sub, k)
            repel_loss = F.softplus(-torch.log((knn_sq_dist / (effective_margin * r_med_sq)).clamp_min(1e-12))).mean()
        else:
            repel_loss = rows.new_zeros(())

        global_moments = mean_error + var_loss + cov_loss
        scale_w = fb._applied_weight(is_small_latent)
        s = _read_thermal(fb.thermal_source, rows.device)
        out = scale_w * (global_moments + eff_repel_weight * repel_loss + gates.sbnp_local_iso_weight * local_iso_loss)
        if out.requires_grad and s < 1.0:
            out = out * s + out.detach() * (1.0 - s)
        return out, cov

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        reused_cov: Optional[torch.Tensor] = None
        if type(self.fallback) is SBNPPriorRegularizer:
            out, reused_cov = self._sbnp_fallback_zerosync_with_cov(rows)
        else:
            out = self.fallback(rows)
        if self.weight == 0.0 or rows.ndim != 2 or not len(rows):
            return out
        n, d = rows.shape
        if not self._active_iso_enabled or d < 2:
            return out
        m_sub = min(n, self.fallback.repel_max_samples)
        if m_sub <= self._active_iso_above or n <= self.fallback._min_dof(d):
            return out
        if m_sub == n and reused_cov is not None:
            cov_mat = reused_cov
        else:
            z_sub = rows[(torch.arange(m_sub, device=rows.device) * n) // m_sub] if m_sub < n else rows
            row_c = z_sub - z_sub.mean(dim=0, keepdim=True)
            cov_mat = (row_c.T @ row_c) / float(max(1, m_sub - 1))
        if d == 2:
            c00, c01, c11 = cov_mat[0, 0], cov_mat[0, 1], cov_mat[1, 1]
            active_iso = self._active_iso_weight * ((c00 - c11).square() + 4.0 * c01.square()) / (c00 + c11 + 1e-6).square()
        else:
            with torch.no_grad():
                cdet = cov_mat.detach().float()
                v1 = _principal_axis_power_zerosync(cdet, iters=6, canonicalize_sign=False)
                lam1_d = (v1 * (cdet @ v1)).sum().clamp_min(0.0)
                v2 = _principal_axis_power_zerosync(cdet - lam1_d * torch.outer(v1, v1), iters=6, canonicalize_sign=False)
                v2 = v2 - (v2 @ v1) * v1
                v2 = v2 / v2.norm().clamp_min(1e-12)
            v1_t, v2_t = v1.to(dtype=cov_mat.dtype), v2.to(dtype=cov_mat.dtype)
            l1 = (v1_t * (cov_mat @ v1_t)).sum().clamp_min(0.0)
            l2 = (v2_t * (cov_mat @ v2_t)).sum().clamp_min(0.0)
            active_iso = self._active_iso_weight * (l1 - l2).square() / (l1 + l2 + 1e-6).square()
        scale_w = self.fallback._applied_weight(self.fallback._is_small_latent(n, d))
        s = _read_thermal(self.thermal_source, rows.device)
        term = scale_w * active_iso
        if term.requires_grad and s < 1.0:
            term = term * s + term.detach() * (1.0 - s)
        return out + term

    def state_dict(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        del args, kwargs

        def _cl(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return None if t is None else t.detach().clone()

        return {
            "schema": 6,
            "quantizer_initialized": bool(self.quantizer_initialized),
            "proto_c": _cl(self.proto_c),
            "proto_var": _cl(self.proto_var),
            "proto_cov": _cl(self.proto_cov),
            "push_cov": _cl(self.push_cov),
            "proto_w": _cl(self.proto_w),
            "proto_hits": _cl(self.proto_hits),
            "v_push": _cl(self.v_push),
            "psi": _cl(self.psi),
            "w_fake_ema": _cl(self.w_fake_ema),
            "phase": float(self.phase),
            "iso_initialized": bool(self.iso_initialized),
            "iso_ema": float(self.iso_ema),
            "res_ema": float(self.res_ema),
            "iso_err_ema": float(self.iso_err_ema),
            "rows_initialized": bool(self.rows_initialized),
            "row_m": _cl(self.row_m),
            "row_v": _cl(self.row_v),
            "row_n": _cl(self.row_n),
            "ledger_initialized": bool(self.ledger_initialized),
            "row_pos": _cl(self.row_pos),
            "row_tgt_pos": _cl(self.row_tgt_pos),
            "row_valid": _cl(self.row_valid),
        }

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True) -> None:
        del strict
        validated = _validate_unified_v22_prior_state(state_dict)
        if validated["rows_initialized"] and self._bound_shape is not None:
            if tuple(validated["row_m"].shape) != tuple(self._bound_shape):
                raise ValueError("UnifiedV22PriorRegularizer row_m shape does not match bound prior table")
        if validated["ledger_initialized"] and self._bound_shape is not None:
            if int(validated["row_pos"].shape[0]) != int(self._bound_shape[0]):
                raise ValueError("UnifiedV22PriorRegularizer row_pos count does not match bound prior table")
        if validated["quantizer_initialized"] and validated["proto_c"].shape[0] > self.max_prototypes:
            raise ValueError("UnifiedV22PriorRegularizer proto_c count exceeds configured max_prototypes")

        dev = self._bound_device

        def _mv(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            return t.to(device=dev).detach().clone() if dev is not None else t.detach().clone()

        self.quantizer_initialized = bool(validated["quantizer_initialized"])
        for key in (
            "proto_c", "proto_var", "proto_cov", "push_cov", "proto_w", "proto_hits",
            "v_push", "psi", "w_fake_ema",
            "row_pos", "row_tgt_pos", "row_valid",
        ):
            setattr(self, key, _mv(validated[key]))
        for key in ("row_m", "row_v", "row_n"):
            t_r = validated[key]
            if t_r is None:
                setattr(self, key, None)
            elif dev is not None:
                setattr(self, key, t_r.to(device=dev, dtype=torch.float32).detach().clone())
            else:
                setattr(self, key, t_r.to(dtype=torch.float32).detach().clone())
        self.phase = float(validated["phase"])
        self.iso_initialized = bool(validated["iso_initialized"])
        self.iso_ema = float(validated["iso_ema"])
        self.res_ema = float(validated["res_ema"])
        self.iso_err_ema = float(validated["iso_err_ema"])
        self.rows_initialized = bool(validated["rows_initialized"])
        self.ledger_initialized = bool(validated["ledger_initialized"])

    @torch.no_grad()
    def update_quantizer(
        self,
        yr: torch.Tensor,
        *,
        defer_stage2: bool = False,
        skip_mask_t: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[Any, ...]]]:
        if self._bound_device is None:
            self._bound_device = yr.device
        elif self.proto_c is not None and self.proto_c.device != yr.device:
            dev = yr.device
            for attr in (
                "proto_c", "proto_var", "proto_cov", "push_cov", "proto_w", "proto_hits",
                "v_push", "psi", "w_fake_ema", "row_m", "row_v", "row_n",
                "row_pos", "row_tgt_pos", "row_valid",
            ):
                val = getattr(self, attr, None)
                if isinstance(val, torch.Tensor) and val.device != dev:
                    setattr(self, attr, val.to(device=dev))

        b, dim = yr.shape
        x = yr if yr.dtype == torch.float32 else yr.float()
        eye_d = self._get_eye(dim, x.device, torch.float32)

        if not self.quantizer_initialized or self.proto_c is None or self.proto_c.shape[1] != dim:
            k = min(self.max_prototypes, max(4, (3 * b) // 4)) if b >= 8 else min(self.max_prototypes, b)
            idx_d = torch.arange(1, dim + 1, device=x.device, dtype=x.dtype)
            proj = torch.remainder(idx_d * _PHI1, 1.0) - 0.5
            proj = proj / proj.norm().clamp_min(1e-8)
            order = torch.argsort(x @ proj, stable=True)
            slots = ((torch.arange(k, device=x.device) * b + b // 2) // k).clamp(0, b - 1)
            self.proto_c = x[order[slots]].clone()
            if k >= 2:
                # A GEMM roundoff residue between exact duplicates can become
                # the median positive distance, or erase a real small gap.
                # Use coordinate differences once, on the bounded initial bank.
                d_cc0 = torch.cdist(
                    self.proto_c, self.proto_c, compute_mode="donot_use_mm_for_euclid_dist"
                )
                d_cc0.fill_diagonal_(float("inf"))
                d_nn = d_cc0.min(dim=1).values
                nn_tol = 1e-7 * float(d_nn.amax().clamp_min(1e-30).item())
                pos_nn = d_nn[d_nn > nn_tol]
                if len(pos_nn) > 0:
                    d_med = float(pos_nn.median().item())
                    v0 = 0.25 * (d_med * d_med) / float(dim + 2)
                else:
                    v0 = float(x.var(dim=0, unbiased=False).mean().clamp_min(1e-24).item()) / float(k)
            else:
                v0 = float(x.var(dim=0, unbiased=False).mean().clamp_min(1e-24).item())
            self.proto_var = torch.full((k,), max(v0, 1e-24), device=x.device, dtype=torch.float32)
            self.proto_cov = self.proto_var.view(k, 1, 1) * eye_d.unsqueeze(0)
            self.push_cov = self.proto_cov.clone()
            self.proto_w = torch.full((k,), 1.0 / float(k), device=x.device, dtype=torch.float32)
            self.proto_hits = torch.ones(k, device=x.device, dtype=torch.float32)
            self.w_fake_ema = torch.full((k,), 1.0 / float(k), device=x.device, dtype=torch.float32)
            self.psi = torch.zeros(k, device=x.device, dtype=torch.float32)
            self.quantizer_initialized = True
            self.v_push = self.proto_var.unsqueeze(1).expand_as(self.proto_c).clone()
            return None

        k = len(self.proto_c)
        if self.proto_cov is None or tuple(self.proto_cov.shape) != (k, dim, dim) or self.proto_cov.device != x.device:
            self.proto_cov = self.proto_var.clamp_min(1e-24).view(k, 1, 1) * eye_d.unsqueeze(0)
        if self.push_cov is None or tuple(self.push_cov.shape) != (k, dim, dim) or self.push_cov.device != x.device:
            self.push_cov = self.proto_cov.clone()

        c_prev = self.proto_c
        d2 = torch.cdist(x, c_prev, p=2.0).square()
        d2_min, assign = d2.min(dim=1)

        diff_prev = x - c_prev[assign]
        outer_prev = (diff_prev.unsqueeze(2) * diff_prev.unsqueeze(1)).reshape(b, dim * dim)
        packed = torch.cat((x.new_ones((b, 1)), x, outer_prev), dim=1)
        sums = x.new_zeros((k, 1 + dim + dim * dim))
        sums.index_add_(0, assign, packed)
        b_cnt = sums[:, 0]
        b_sum = sums[:, 1 : 1 + dim]
        b_cov_sum = sums[:, 1 + dim :].view(k, dim, dim)
        b_w = b_cnt / float(b)

        raw_spread = 2.0 * x.var(dim=0, unbiased=False).sum()
        x_energy = x.square().sum(dim=-1).mean().clamp_min(1e-24)
        has_spread_t = raw_spread > (1e-11 * x_energy)
        pair_spread = raw_spread.clamp_min(1e-24)
        var_floor = (1e-10 * pair_spread).clamp_min(1e-24)
        # Outlier-robust global scale-jump detector (median batch radius vs prototype cloud radius):
        # distinguishes whole-batch transient scale spikes (e.g., 1e4x scale shock) from single
        # uncovered-mode outliers or same-scale mode shifts without breaking scale equivariance.
        x_med = x.sort(dim=0).values[b // 2 : b // 2 + 1]
        x_rad_s = (x - x_med).norm(dim=-1).sort().values
        r_batch_rob = _quantile_1d_sorted(x_rad_s, 0.5).clamp_min(1e-12)
        c_med = c_prev.sort(dim=0).values[k // 2 : k // 2 + 1]
        r_proto_rob = torch.maximum(
            _quantile_1d_fast((c_prev - c_med).norm(dim=-1), 0.5),
            (float(dim) * _quantile_1d_fast(self.proto_var, 0.5).clamp_min(1e-24)).sqrt(),
        ).clamp_min(1e-12)
        is_scale_spike_t = (r_batch_rob / r_proto_rob) > 3.0
        # Symmetric causal downward scale-drop detector (95th-percentile batch radius vs prototype
        # cloud radius): fires only when the entire batch contracts >= 8x (never on stationary
        # multi-scale mixtures whose 95th percentile spans the large-scale modes).
        r_batch_q95 = _quantile_1d_sorted(x_rad_s, 0.95).clamp_min(1e-12)
        is_scale_drop_t = has_spread_t & ((r_batch_q95 / r_proto_rob) < 0.12)

        r2p_t = torch.where(has_spread_t, torch.sqrt(d2_min.mean() / pair_spread).double(), raw_spread.new_zeros((), dtype=torch.float64))
        shock_raw64 = ((r2p_t - 0.45) / 0.35).clamp(0.0, 1.0)
        shock_t64 = torch.where(is_scale_spike_t | is_scale_drop_t, shock_raw64.new_zeros(()), shock_raw64)
        hits_0 = torch.where(
            shock_t64 > 0.25,
            (self.proto_hits * (1.0 - 0.8 * shock_t64).float()).clamp_min(1.0),
            self.proto_hits,
        )

        shock_sq64 = shock_t64 * shock_t64
        shock_sq_f = shock_sq64.float()
        alpha_w_t64 = 0.02 + 0.48 * shock_sq64
        alpha_w_t = alpha_w_t64.float()
        next_proto_w = (1.0 - alpha_w_t64).float() * self.proto_w + alpha_w_t * b_w
        next_proto_w = next_proto_w / next_proto_w.sum().clamp_min(1e-12)
        next_proto_w_f = torch.where(is_scale_drop_t, self.proto_w, next_proto_w)

        hit = b_cnt > 0
        b_cnt_safe = b_cnt.clamp_min(1.0)
        b_mean = b_sum / b_cnt_safe.unsqueeze(1)
        var_eye = var_floor * eye_d.unsqueeze(0)
        cov_est = b_cov_sum / b_cnt_safe.view(k, 1, 1) + var_eye
        # Geometric trust-region during extreme upward scale spikes: cap single-step covariance
        # expansion to <= 4x current prototype scale so transient 1e4x spikes cannot inflate
        # proto_cov by 1e8x while genuine persistent scale shifts still adapt geometrically.
        tr_est = torch.diagonal(cov_est, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-24)
        tr_cap = (4.0 * torch.maximum(self.proto_var, self.proto_var.median().clamp_min(1e-24))).clamp_min(1e-24)
        cov_spike_scale = (tr_cap / tr_est).clamp_max(1.0).view(k, 1, 1)
        cov_est = torch.where(is_scale_spike_t, cov_est * cov_spike_scale, cov_est)

        # Symmetric hit-annealed covariance EMA: fast (0.14-0.25) on newly initialized/split/teleported
        # prototypes, smoothly annealing to 0.045 once settled (zero one-sided shrinkage bias).
        alpha_base_c = (0.045 + 0.16 * torch.rsqrt(hits_0)).clamp_max(0.22)
        alpha_cov_t = (alpha_base_c + 0.48 * shock_sq_f).clamp_max(0.60).view(k, 1, 1)
        next_proto_cov = torch.where(
            hit.view(k, 1, 1),
            (1.0 - alpha_cov_t) * self.proto_cov + alpha_cov_t * cov_est,
            self.proto_cov,
        )
        # During a genuine global downward scale shock, contract prototype geometry smoothly by 0.5x
        # (variance by 0.25x) toward x_med without injecting stale (x - c_prev)^2 into proto_cov.
        drop_cov = 0.25 * self.proto_cov + var_eye
        next_proto_cov_f = torch.where(is_scale_drop_t, drop_cov, next_proto_cov)
        next_push_cov_f = torch.where(
            is_scale_drop_t,
            0.25 * self.push_cov + var_eye,
            self.push_cov,
        )
        next_proto_var_f = torch.diagonal(next_proto_cov_f, dim1=-2, dim2=-1).mean(dim=-1).clamp_min(var_floor)
        next_v_push_f = (
            torch.where(is_scale_drop_t, (0.25 * self.v_push).clamp_min(var_floor), self.v_push)
            if self.v_push is not None
            else None
        )
        next_psi_f = torch.where(is_scale_drop_t, 0.25 * self.psi, self.psi)

        new_hits = (hits_0 + b_cnt).clamp_max(2000.0)
        next_hits = torch.where(hit, new_hits, hits_0)
        next_proto_hits_f = torch.where(is_scale_drop_t, (0.5 * hits_0).clamp_min(1.0), next_hits)
        base_c = (0.035 + 0.25 * torch.rsqrt(next_proto_hits_f)) + 0.38 * shock_sq_f
        alpha_c = (base_c * (b_cnt / (b_cnt + 2.0))).clamp_max(0.50).unsqueeze(1)
        step_c = alpha_c * (b_mean - c_prev)
        step_c_norm = step_c.norm(dim=-1, keepdim=True).clamp_min(1e-24)
        step_c_cap = (0.5 * r_proto_rob) / step_c_norm
        step_c = torch.where(is_scale_spike_t, step_c * step_c_cap.clamp_max(1.0), step_c)
        next_proto_c = torch.where(hit.unsqueeze(1), c_prev + step_c, c_prev)
        next_proto_c_f = torch.where(is_scale_drop_t, x_med + 0.5 * (c_prev - x_med), next_proto_c)

        if skip_mask_t is None:
            self.proto_hits = next_proto_hits_f
            self.proto_w = next_proto_w_f
            self.proto_cov = next_proto_cov_f
            self.push_cov = next_push_cov_f
            self.proto_var = next_proto_var_f
            if next_v_push_f is not None:
                self.v_push = next_v_push_f
            self.psi = next_psi_f
            self.proto_c = next_proto_c_f
        else:
            keep_t = ~skip_mask_t
            self.proto_hits = torch.where(keep_t, next_proto_hits_f, self.proto_hits)
            self.proto_w = torch.where(keep_t, next_proto_w_f, self.proto_w)
            self.proto_cov = torch.where(keep_t, next_proto_cov_f, self.proto_cov)
            self.push_cov = torch.where(keep_t, next_push_cov_f, self.push_cov)
            self.proto_var = torch.where(keep_t, next_proto_var_f, self.proto_var)
            if next_v_push_f is not None and self.v_push is not None:
                self.v_push = torch.where(keep_t, next_v_push_f, self.v_push)
            self.psi = torch.where(keep_t, next_psi_f, self.psi)
            self.proto_c = torch.where(keep_t, next_proto_c_f, self.proto_c)

        med_v = self.proto_var.median().clamp_min(var_floor)
        if dim == 2:
            lam_max_k = _sym_eigvals2x2(self.proto_cov)[0]
            v_loc_max = torch.maximum(lam_max_k[assign], lam_max_k.median().clamp_min(var_floor))
        else:
            lam_max_k = self.proto_var
            v_loc_max = torch.maximum(lam_max_k[assign], med_v)

        mean_w = 1.0 / float(k)
        dead = self.proto_w < (0.04 * mean_w)
        uncovered_ratio = d2_min / torch.maximum(36.0 * float(dim) * v_loc_max, 1e-3 * pair_spread)
        max_ur, worst_j = uncovered_ratio.max(dim=0)
        do_uncovered_t = (
            (max_ur > 1.0) & has_spread_t & (~is_scale_spike_t) & (~is_scale_drop_t)
            if k >= 8
            else raw_spread.new_zeros((), dtype=torch.bool)
        )

        d_eff = float(min(dim, 4))
        gamma = d_eff / (d_eff + 2.0)
        gersho_e = (self.proto_w.clamp_min(1e-12) ** gamma) * self.proto_var
        med_e = gersho_e.median().clamp_min(1e-24)
        max_e, pi_t = gersho_e.max(dim=0)
        w_pi = self.proto_w.index_select(0, pi_t.unsqueeze(0)).squeeze(0)
        need_gersho_split_t = (
            (max_e > 10.0 * med_e) & (w_pi > 0.25 * mean_w)
            if k >= 4
            else raw_spread.new_zeros((), dtype=torch.bool)
        )
        any_dead_t = dead.any()
        do_split_t = (
            (~do_uncovered_t) & (~is_scale_drop_t) & has_spread_t & (any_dead_t | need_gersho_split_t)
            if k >= 2
            else raw_spread.new_zeros((), dtype=torch.bool)
        )
        stage2_ctx = (k, dim, b, x, eye_d, med_v, worst_j, alpha_w_t, mean_w, var_floor, dead, gamma, pi_t)
        if defer_stage2:
            return do_uncovered_t, do_split_t, any_dead_t, stage2_ctx

        u_flag, s_flag, dead_flag = torch.stack((do_uncovered_t, do_split_t, any_dead_t)).tolist()
        if u_flag or s_flag:
            self._finish_quantizer_stage2(bool(u_flag), bool(s_flag), bool(dead_flag), stage2_ctx)
        return None

    @torch.no_grad()
    def _finish_quantizer_stage2(
        self,
        u_flag: bool,
        s_flag: bool,
        dead_flag: bool,
        stage2_ctx: Tuple[Any, ...],
    ) -> None:
        k, dim, b, x, eye_d, med_v, worst_j, alpha_w_t, mean_w, var_floor, dead, gamma, pi_t = stage2_ctx
        assert (
            self.proto_c is not None
            and self.proto_cov is not None
            and self.push_cov is not None
            and self.proto_var is not None
            and self.proto_hits is not None
            and self.proto_w is not None
            and self.w_fake_ema is not None
            and self.psi is not None
        )
        if u_flag:
            idx_k = torch.arange(k, device=x.device, dtype=torch.long)
            if dead_flag:
                slot_t = self.proto_w.argmin()
            else:
                d_cc = torch.cdist(self.proto_c, self.proto_c).square()
                d_cc.fill_diagonal_(float("inf"))
                slot_t = d_cc.min(dim=1).values.argmin()
            is_slot = idx_k == slot_t
            x_worst = x.index_select(0, worst_j.unsqueeze(0))
            self.proto_c = torch.where(is_slot.unsqueeze(1), x_worst, self.proto_c)
            self.proto_cov = torch.where(is_slot.view(k, 1, 1), (med_v * eye_d).unsqueeze(0), self.proto_cov)
            self.push_cov = torch.where(is_slot.view(k, 1, 1), (med_v * eye_d).unsqueeze(0), self.push_cov)
            self.proto_var = torch.where(is_slot, med_v, self.proto_var)
            self.proto_hits = torch.where(is_slot, self.proto_hits.new_full((), 2.0), self.proto_hits)
            new_w_t = torch.maximum(alpha_w_t / float(b), alpha_w_t.new_full((), 0.05 * mean_w))
            self.proto_w = torch.where(is_slot, new_w_t, self.proto_w)
            self.proto_w = self.proto_w / self.proto_w.sum().clamp_min(1e-12)
            # D-07 fix: renormalize w_fake_ema cleanly to conserve exact unit mass.
            self.w_fake_ema = torch.where(is_slot, new_w_t, self.w_fake_ema)
            self.w_fake_ema = self.w_fake_ema / self.w_fake_ema.sum().clamp_min(1e-12)
            psi_new = torch.where(is_slot, self.psi.new_zeros(()), self.psi)
            self.psi = psi_new - psi_new.mean()
        elif s_flag:
            dim_idx = torch.arange(1, dim + 1, device=x.device, dtype=torch.float32)
            idx_k = torch.arange(k, device=x.device, dtype=torch.long)

            def _ltc_split_child(p_idx_1: torch.Tensor, phase_ang: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                ang = dim_idx * (phase_ang * 2.0 * math.pi)
                fallback_dir = torch.cos(ang)
                fallback_dir = fallback_dir / fallback_dir.norm().clamp_min(1e-8)
                cov_pb = self.proto_cov.index_select(0, p_idx_1).squeeze(0)
                var_pb = torch.diagonal(cov_pb, dim1=-2, dim2=-1).mean().clamp_min(var_floor)
                lam1, v1 = _principal_eigenpair(cov_pb, fallback_dir)
                # Exact LTC split: Sigma_child = Sigma_pb - delta delta^T -> exact 0.84*v on isotropic 2D.
                alpha_sq = torch.minimum(var_pb.new_full((), 0.4225), (0.16 * float(dim) * var_pb) / lam1.clamp_min(var_floor))
                delta = (alpha_sq * lam1).clamp_min(var_floor).sqrt() * v1
                cov_child = cov_pb - torch.outer(delta, delta)
                cov_child = 0.5 * (cov_child + cov_child.transpose(0, 1))
                # Ensure strictly SPD diagonal floor while preserving exact LTC trace
                diag_c = torch.diagonal(cov_child, dim1=-2, dim2=-1)
                cov_child = cov_child + (var_floor - diag_c.amin()).clamp_min(0.0) * eye_d
                var_child = torch.diagonal(cov_child, dim1=-2, dim2=-1).mean().clamp_min(var_floor)
                return delta, cov_child, var_child

            if dead_flag:
                dead_ord = torch.where(dead, idx_k, idx_k.new_full((), k)).sort().values[:4]
                n_cand_slots = min(4, k)
                still_active = idx_k.new_ones((), dtype=torch.bool)
                for off in range(n_cand_slots):
                    di_t = dead_ord[off]
                    valid_slot = di_t < k
                    di_safe = di_t.clamp_max(k - 1)
                    is_di = idx_k == di_safe
                    ge = (self.proto_w.clamp_min(1e-12) ** gamma) * self.proto_var
                    ge = torch.where(is_di | (self.proto_w <= (0.20 * mean_w)), ge.new_zeros(()), ge)
                    p_best_t = ge.argmax()
                    p_best_1 = p_best_t.unsqueeze(0)
                    di_1 = di_safe.unsqueeze(0)
                    w_best = self.proto_w.index_select(0, p_best_1).squeeze(0)
                    still_active = still_active & valid_slot & (p_best_t != di_safe) & (w_best > 0.20 * mean_w)
                    is_pb = idx_k == p_best_t
                    delta, cov_child, var_child = _ltc_split_child(p_best_1, self.phase + (off + 1) * _PHI1)
                    c_orig = self.proto_c.index_select(0, p_best_1).squeeze(0)
                    self.proto_c = torch.where((still_active & is_pb).unsqueeze(1), (c_orig - delta).unsqueeze(0), self.proto_c)
                    self.proto_c = torch.where((still_active & is_di).unsqueeze(1), (c_orig + delta).unsqueeze(0), self.proto_c)
                    hw = 0.5 * (w_best + self.proto_w.index_select(0, di_1).squeeze(0))
                    both_m = still_active & (is_pb | is_di)
                    self.proto_w = torch.where(both_m, hw, self.proto_w)
                    self.proto_cov = torch.where(both_m.view(k, 1, 1), cov_child.unsqueeze(0), self.proto_cov)
                    self.push_cov = torch.where(both_m.view(k, 1, 1), cov_child.unsqueeze(0), self.push_cov)
                    self.proto_var = torch.where(both_m, var_child, self.proto_var)
                    hits_pb = self.proto_hits.index_select(0, p_best_1).squeeze(0)
                    self.proto_hits = torch.where(both_m, (0.5 * hits_pb).clamp(2.0, 6.0), self.proto_hits)
                    apsi = 0.5 * (self.psi.index_select(0, p_best_1).squeeze(0) + self.psi.index_select(0, di_1).squeeze(0))
                    self.psi = torch.where(both_m, apsi, self.psi)
                    af = 0.5 * (self.w_fake_ema.index_select(0, p_best_1).squeeze(0) + self.w_fake_ema.index_select(0, di_1).squeeze(0))
                    self.w_fake_ema = torch.where(both_m, af, self.w_fake_ema)
                self.proto_w = self.proto_w / self.proto_w.sum().clamp_min(1e-12)
                self.w_fake_ema = self.w_fake_ema / self.w_fake_ema.sum().clamp_min(1e-12)
                self.phase = (self.phase + _PHI1) % 1.0
            else:
                d_cc = torch.cdist(self.proto_c, self.proto_c).square()
                d_cc.fill_diagonal_(float("inf"))
                is_pi = idx_k == pi_t
                d_cc = d_cc.masked_fill(is_pi.unsqueeze(1) | is_pi.unsqueeze(0), float("inf"))
                min_pair_d2 = d_cc.min()
                do_merge = min_pair_d2 <= (16.0 * float(dim) * med_v)
                flat_min = d_cc.argmin()
                a_t = torch.div(flat_min, k, rounding_mode="floor")
                b_t = flat_min - a_t * k
                a_1 = a_t.unsqueeze(0)
                b_1 = b_t.unsqueeze(0)
                is_a = idx_k == a_t
                is_b = idx_k == b_t
                wa = self.proto_w.index_select(0, a_1).squeeze(0)
                wb = self.proto_w.index_select(0, b_1).squeeze(0)
                wtot64 = (wa.double() + wb.double()).clamp_min(1e-12)
                wtot = wtot64.float()
                inv_wtot = (1.0 / wtot64).float()
                ca = self.proto_c.index_select(0, a_1)
                cb = self.proto_c.index_select(0, b_1)
                # D-07 fix: exact Law of Total Covariance on Gersho merge-before-split.
                cova = self.proto_cov.index_select(0, a_1).squeeze(0)
                covb = self.proto_cov.index_select(0, b_1).squeeze(0)
                diff_ab = (ca - cb).squeeze(0)
                cov_merged = (wa * cova + wb * covb) * inv_wtot + ((wa * wb) * (inv_wtot * inv_wtot)) * torch.outer(diff_ab, diff_ab)
                var_merged = torch.diagonal(cov_merged, dim1=-2, dim2=-1).mean().clamp_min(var_floor)

                self.proto_c = torch.where((do_merge & is_a).unsqueeze(1), (wa * ca + wb * cb) * inv_wtot, self.proto_c)
                self.proto_cov = torch.where((do_merge & is_a).view(k, 1, 1), cov_merged.unsqueeze(0), self.proto_cov)
                self.push_cov = torch.where((do_merge & is_a).view(k, 1, 1), cov_merged.unsqueeze(0), self.push_cov)
                self.proto_var = torch.where(do_merge & is_a, var_merged, self.proto_var)
                self.proto_w = torch.where(do_merge & is_a, wtot, self.proto_w)
                self.proto_w = torch.where(do_merge & is_b, self.proto_w.new_zeros(()), self.proto_w)
                wf_sum = self.w_fake_ema.index_select(0, a_1).squeeze(0) + self.w_fake_ema.index_select(0, b_1).squeeze(0)
                self.w_fake_ema = torch.where(do_merge & is_a, wf_sum, self.w_fake_ema)
                self.w_fake_ema = torch.where(do_merge & is_b, self.w_fake_ema.new_zeros(()), self.w_fake_ema)

                ge = (self.proto_w.clamp_min(1e-12) ** gamma) * self.proto_var
                ge = torch.where(is_b | (self.proto_w <= (0.20 * mean_w)), ge.new_zeros(()), ge)
                p_best_t = ge.argmax()
                p_best_1 = p_best_t.unsqueeze(0)
                w_best = self.proto_w.index_select(0, p_best_1).squeeze(0)
                do_sp = do_merge & (p_best_t != b_t) & (w_best > 0.20 * mean_w)
                is_pb = idx_k == p_best_t
                delta, cov_child, var_child = _ltc_split_child(p_best_1, self.phase + _PHI1)
                c_orig = self.proto_c.index_select(0, p_best_1).squeeze(0)
                self.proto_c = torch.where((do_sp & is_pb).unsqueeze(1), (c_orig - delta).unsqueeze(0), self.proto_c)
                self.proto_c = torch.where((do_sp & is_b).unsqueeze(1), (c_orig + delta).unsqueeze(0), self.proto_c)
                hw = 0.5 * (w_best + self.proto_w.index_select(0, b_1).squeeze(0))
                both_m = do_sp & (is_pb | is_b)
                self.proto_w = torch.where(both_m, hw, self.proto_w)
                self.proto_cov = torch.where(both_m.view(k, 1, 1), cov_child.unsqueeze(0), self.proto_cov)
                self.push_cov = torch.where(both_m.view(k, 1, 1), cov_child.unsqueeze(0), self.push_cov)
                self.proto_var = torch.where(both_m, var_child, self.proto_var)
                hits_pb = self.proto_hits.index_select(0, p_best_1).squeeze(0)
                self.proto_hits = torch.where(both_m, (0.5 * hits_pb).clamp(2.0, 6.0), self.proto_hits)
                apsi = 0.5 * (self.psi.index_select(0, p_best_1).squeeze(0) + self.psi.index_select(0, b_1).squeeze(0))
                self.psi = torch.where(both_m, apsi, self.psi)
                af = 0.5 * (self.w_fake_ema.index_select(0, p_best_1).squeeze(0) + self.w_fake_ema.index_select(0, b_1).squeeze(0))
                self.w_fake_ema = torch.where(both_m, af, self.w_fake_ema)
                self.proto_w = torch.where(do_merge, self.proto_w / self.proto_w.sum().clamp_min(1e-12), self.proto_w)
                self.w_fake_ema = torch.where(do_merge, self.w_fake_ema / self.w_fake_ema.sum().clamp_min(1e-12), self.w_fake_ema)
                if bool(do_merge.item()):
                    self.phase = (self.phase + _PHI1) % 1.0

        if (
            self.quantizer_initialized
            and self.proto_c is not None
            and (self.v_push is None or self.v_push.shape != self.proto_c.shape or self.v_push.device != self.proto_c.device)
        ):
            self.v_push = self.proto_var.unsqueeze(1).expand_as(self.proto_c).clone()

    _update_quantizer = update_quantizer


def _gen_can_fuse_batch(gen: nn.Module) -> bool:
    """True iff ``gen`` has no cross-sample BatchNorm or stochastic Dropout (safe for batch fusion)."""
    cached = getattr(gen, "_unified_v22_can_fuse_batch", None)
    if cached is not None:
        return bool(cached)
    if getattr(gen, "_unified_v22_gen_has_bn", None) is True:
        gen._unified_v22_can_fuse_batch = False
        return False
    bad_types = (
        nn.modules.batchnorm._BatchNorm,
        nn.SyncBatchNorm,
        nn.modules.dropout._DropoutNd,
    )
    ok = not any(isinstance(m, bad_types) for m in gen.modules())
    gen._unified_v22_can_fuse_batch = ok
    return ok


@torch.no_grad()
def _update_isolated_component_ledger(
    reg: UnifiedV22PriorRegularizer,
    x_ctr_det: torch.Tensor,
    indices: torch.Tensor,
    num_particles: int,
    c_bar_all: torch.Tensor,
    cov_bar_all: torch.Tensor,
    sigma_bar_all: torch.Tensor,
    w_mat_all: torch.Tensor,
    *,
    need_whiten: bool | torch.Tensor,
    real_batch_size: int = 64,
    extra_bools: Tuple[torch.Tensor, ...] = (),
    cov_bar_lam2: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[bool, ...]]:
    """Coordinate-anchored, quantization-exact 1-stays / surplus-moves ledger on isolated components.

    Eliminates both B < K minibatch Sinkhorn barycentric ghosts and discrete-capacity Laguerre
    limit-cycle thrashing while remaining 100% invariant to prototype re-indexing/splitting/merging.
    """
    dev = x_ctr_det.device
    dim = int(x_ctr_det.shape[1])
    p_total = int(num_particles)

    comp_rep = (w_mat_all > 0.0).float().argmax(dim=1)
    uniq_reps, inv_k = torch.unique(comp_rep, sorted=True, return_inverse=True)
    m_comp = int(uniq_reps.shape[0])
    comp_c = c_bar_all[uniq_reps]
    comp_cov = cov_bar_all[uniq_reps]
    comp_sig = sigma_bar_all[uniq_reps]
    if dim == 2:
        comp_sig_min = (
            cov_bar_lam2[uniq_reps].sqrt()
            if cov_bar_lam2 is not None
            else _sym_eigvals2x2(comp_cov)[1].sqrt()
        )
    else:
        comp_sig_min = torch.diagonal(comp_cov, dim1=-2, dim2=-1).amin(dim=-1).clamp_min(1e-24).sqrt()
    assert reg.proto_w is not None
    comp_w = torch.zeros(m_comp, device=dev, dtype=torch.float32)
    comp_w.index_add_(0, inv_k, reg.proto_w.float())
    comp_w = comp_w / comp_w.sum().clamp_min(1e-12)

    if (
        not reg.ledger_initialized
        or reg.row_pos is None
        or reg.row_tgt_pos is None
        or reg.row_valid is None
        or tuple(reg.row_pos.shape) != (p_total, dim)
        or reg.row_pos.device != dev
    ):
        reg.row_pos = torch.zeros((p_total, dim), device=dev, dtype=torch.float32)
        reg.row_tgt_pos = torch.zeros((p_total, dim), device=dev, dtype=torch.float32)
        reg.row_valid = torch.zeros((p_total, 2), device=dev, dtype=torch.bool)
        reg.ledger_initialized = True

    idx_dev = indices.to(device=dev, dtype=torch.long)
    reg.row_pos.index_copy_(0, idx_dev, x_ctr_det)
    reg.row_valid[idx_dev, 0] = True

    scale = torch.maximum(reg.row_pos.abs().amax(), comp_c.abs().amax()).clamp_min(1e-12)
    d_pc = torch.cdist(reg.row_pos / scale, comp_c / scale, p=2.0) * scale
    d_near, near_c = d_pc.min(dim=1)

    if m_comp >= 2:
        d_cc = torch.cdist(comp_c / scale, comp_c / scale, p=2.0) * scale
        d_cc.fill_diagonal_(float("inf"))
        nn_comp = d_cc.amin(dim=1).clamp_min(1e-12 * scale)
    else:
        nn_comp = torch.full((1,), float("inf"), device=dev, dtype=torch.float32)

    d_tc = torch.cdist(reg.row_tgt_pos / scale, comp_c / scale, p=2.0) * scale
    d_t_min, prev_t = d_tc.min(dim=1)
    match_tol = torch.minimum(
        0.45 * nn_comp[prev_t],
        torch.maximum(3.0 * math.sqrt(float(dim)) * comp_sig[prev_t], 0.25 * nn_comp[prev_t]),
    )
    prev_t = torch.where(reg.row_valid[:, 1] & (d_t_min <= match_tol), prev_t, prev_t.new_full((), -1))

    pos_valid_mask = reg.row_valid[:, 0]
    d_valid_min = torch.where(pos_valid_mask.unsqueeze(1), d_pc, d_pc.new_full((), float("inf"))).amin(dim=0)
    aff_scale = nn_comp.clamp_max(scale) if m_comp >= 2 else comp_sig.clamp_min(1e-12)
    chart_aff_dev = torch.exp(-(d_valid_min / aff_scale.clamp_min(1e-12)))

    # Pack ALL particle/component metadata + optional scalar bool flags into ONE single float32 D2H copy
    # (p_total <= 2048 and m_comp <= 256 are exact integers in float32 up to 2^24; eliminates 2+ syncs/step):
    nw_t = (
        need_whiten.reshape(1).to(device=dev, dtype=torch.float32)
        if isinstance(need_whiten, torch.Tensor)
        else scale.new_full((1,), 1.0 if need_whiten else 0.0, dtype=torch.float32)
    )
    extra_parts = [t.reshape(1).to(device=dev, dtype=torch.float32) for t in extra_bools]
    packed_cpu = torch.cat(
        (
            scale.reshape(1),
            nw_t,
            *extra_parts,
            pos_valid_mask.to(dtype=torch.float32),
            near_c.to(dtype=torch.float32),
            prev_t.to(dtype=torch.float32),
            d_near,
            comp_w,
            chart_aff_dev,
        ),
        dim=0,
    ).detach().cpu()
    n_ex = len(extra_bools)
    off = 0
    scale_f = float(packed_cpu[off].item())
    off += 1
    need_whiten_b = bool(packed_cpu[off].item() > 0.5)
    off += 1
    extra_out = tuple(bool(packed_cpu[off + i].item() > 0.5) for i in range(n_ex))
    off += n_ex
    pv_list = [v > 0.5 for v in packed_cpu[off : off + p_total].tolist()]
    off += p_total
    nc_list = [int(v) for v in packed_cpu[off : off + p_total].tolist()]
    off += p_total
    pt_list = [int(v) for v in packed_cpu[off : off + p_total].tolist()]
    off += p_total
    dn_list = packed_cpu[off : off + p_total].tolist()
    off += p_total
    comp_w_cpu = packed_cpu[off : off + m_comp]
    off += m_comp
    chart_aff_cpu = packed_cpu[off : off + m_comp]
    pv_count = sum(1 for v in pv_list if v)
    chart_aff = chart_aff_cpu if pv_count > 0 else None

    quotas = compute_atomic_quotas(p_total, comp_w_cpu, chart_affinity=chart_aff)
    q_list = quotas.tolist()

    members: list[list[int]] = [[] for _ in range(m_comp)]
    for pid, cid in enumerate(pt_list):
        if 0 <= cid < m_comp:
            members[cid].append(pid)

    occ = [len(mem) for mem in members]
    # Hysteresis-guarded quota enforcement: immediately rescue any 0-occupancy component with q>=1,
    # and only evict established particles for mass rebalancing when excess/deficit exceeds the
    # minibatch EMA jitter band (prevents B < P rounding-boundary particle thrashing).
    cw_list = comp_w_cpu.tolist()
    n_exp = [float(p_total) * cw_list[c] for c in range(m_comp)]
    # Exact Binomial-EMA standard error of proto_w (alpha_w=0.02) at batch size real_batch_size:
    # prevents B < P minibatch weight jitter from evicting settled particles across the space.
    b_real_f = float(max(1, real_batch_size))
    ema_var_fac = (0.02 / 1.98) / b_real_f
    hyst = [
        max(0.85, 3.6 * float(p_total) * math.sqrt(max(ema_var_fac * cw_list[c] * max(1.0 - cw_list[c], 0.0), 0.0)))
        for c in range(m_comp)
    ]
    n_zero_need = sum(1 for c in range(m_comp) if occ[c] == 0 and q_list[c] >= 1)
    n_unseen = sum(1 for pid in range(p_total) if pt_list[pid] < 0)

    # Effective release ceilings: keep particles within [n_exp - hyst, n_exp + hyst] unless needed
    # to cover an empty component.
    eff_cap = [max(q_list[c], int(math.floor(n_exp[c] + hyst[c]))) for c in range(m_comp)]
    if n_zero_need > n_unseen:
        need_more = n_zero_need - n_unseen
        # Release from components with largest surplus above max(1, q_list[c])
        donors = sorted(
            [c for c in range(m_comp) if occ[c] > max(1, q_list[c])],
            key=lambda c: (occ[c] - n_exp[c], occ[c]),
            reverse=True,
        )
        for c in donors:
            if need_more <= 0:
                break
            give = min(need_more, occ[c] - max(1, q_list[c]))
            eff_cap[c] = min(eff_cap[c], occ[c] - give)
            need_more -= give

    # Also release genuine large-surplus components when genuine large-deficit components exist.
    big_def = sum(max(0, q_list[c] - occ[c]) for c in range(m_comp) if (n_exp[c] - occ[c]) > hyst[c])
    if big_def > 0:
        for c in range(m_comp):
            if (occ[c] - n_exp[c]) > hyst[c]:
                eff_cap[c] = min(eff_cap[c], q_list[c])

    for cid in range(m_comp):
        cap = eff_cap[cid]
        if occ[cid] > cap:
            mem = members[cid]
            mem.sort(key=lambda pid: (0 if (pv_list[pid] and nc_list[pid] == cid) else 1, dn_list[pid] if pv_list[pid] else 1e30, pid))
            for pid in mem[cap:]:
                pt_list[pid] = -1
            occ[cid] = cap

    unassigned = [pid for pid in range(p_total) if pv_list[pid] and pt_list[pid] < 0]
    if unassigned:
        if need_whiten_b and m_comp >= 4 and pv_count >= 4:
            vp = reg.row_pos[pos_valid_mask]
            vp_mean = vp.mean(dim=0, keepdim=True)
            vp_std = vp.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-12)
            c_mean = (comp_w.unsqueeze(1) * comp_c).sum(dim=0, keepdim=True)
            c_std = ((comp_w.unsqueeze(1) * (comp_c - c_mean).square()).sum(dim=0, keepdim=True)).sqrt().clamp_min(1e-12)
            d_assign_cpu = torch.cdist((reg.row_pos - vp_mean) / vp_std, (comp_c - c_mean) / c_std, p=2.0).detach().cpu()
            tie_scale = 1e-6
        else:
            d_assign_cpu = d_pc.detach().cpu()
            tie_scale = 1e-6 * scale_f
        unassigned.sort(key=lambda pid: (dn_list[pid], pid))
        # Prioritize zero-occupancy components first, then deficit components below q_list, then any below eff_cap.
        # Maintain incremental ascending candidate lists (zero per-iteration tensor allocations, bit-exact argmin tie order).
        tie_c = tie_scale * _weyl_tie(m_comp, device="cpu")
        d_score_rows = (d_assign_cpu + tie_c.unsqueeze(0)).tolist()
        zero_c = [c for c in range(m_comp) if occ[c] == 0 and q_list[c] >= 1]
        def_c = [c for c in range(m_comp) if occ[c] < q_list[c]]
        cap_c = [c for c in range(m_comp) if occ[c] < eff_cap[c]]
        for pid in unassigned:
            cands = zero_c if zero_c else (def_c if def_c else cap_c)
            if not cands:
                cid_best = nc_list[pid]
                pt_list[pid] = cid_best
                occ[cid_best] += 1
                continue
            row_sc = d_score_rows[pid]
            cid_best = min(cands, key=row_sc.__getitem__)
            pt_list[pid] = cid_best
            occ[cid_best] += 1
            new_o = occ[cid_best]
            if new_o == 1 and q_list[cid_best] >= 1 and cid_best in zero_c:
                zero_c.remove(cid_best)
            if new_o >= q_list[cid_best] and cid_best in def_c:
                def_c.remove(cid_best)
            if new_o >= eff_cap[cid_best] and cid_best in cap_c:
                cap_c.remove(cid_best)

    assigned_all = torch.tensor(pt_list, device=dev, dtype=torch.long)
    valid_assign = assigned_all >= 0
    safe_assign = assigned_all.clamp(0, m_comp - 1)
    reg.row_tgt_pos = torch.where(valid_assign.unsqueeze(1), comp_c[safe_assign], reg.row_tgt_pos)
    reg.row_valid[:, 1] = valid_assign

    # Synchronize reg.w_fake_ema to the exact discrete component occupancy (sum == 1.0).
    occ_sum_i = sum(occ)
    if occ_sum_i > 0:
        occ_t = torch.tensor(occ, device=dev, dtype=torch.float32)
        comp_wf = occ_t / float(occ_sum_i)
        proto_share = reg.proto_w.float() / comp_w[inv_k].clamp_min(1e-12)
        wf_new = comp_wf[inv_k] * proto_share
        reg.w_fake_ema = wf_new / wf_new.sum().clamp_min(1e-12)

    # Measure unsettled fraction on device using minor-axis halo (0 D2H syncs).
    tgt_dist = (reg.row_pos - comp_c[safe_assign]).norm(dim=-1)
    in_halo = pos_valid_mask & valid_assign & (tgt_dist <= 2.5 * math.sqrt(float(dim)) * comp_sig_min[safe_assign])
    unsettled_frac_t = (1.0 - in_halo.float().mean()).double().clamp(0.0, 1.0)
    return assigned_all, uniq_reps, comp_c, comp_cov, comp_sig_min, comp_w, unsettled_frac_t, extra_out


def _is_point_mass_batch(real: torch.Tensor) -> bool:
    """Scale-invariant point-mass predicate (never false-triggers on 1e-5x continuous clouds)."""
    xf = real.detach().float().reshape(len(real), -1)
    raw_var_t = xf.var(dim=0, unbiased=False).sum()
    ref_sq_t = xf.square().sum(dim=-1).mean()
    raw_var, ref_sq = torch.stack((raw_var_t, ref_sq_t)).tolist()
    return float(raw_var) <= 1e-11 * max(float(ref_sq), 1e-24)


def should_use_unified_v22_pullback(
    trainer: Any,
    real: torch.Tensor,
    latent: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    """Intrinsic geometric predicate for Unified-v22 Pullback + Rail-Escape + Laguerre Condensation."""
    del indices
    recipe = trainer.recipe
    if recipe.prior_regularizer != "unified_v22" or float(recipe.t1_pullback_weight) <= 0.0:
        return False
    if recipe.encoder_mode != "none" or recipe.conditioning != "scalar":
        return False
    # Principle A gauge invariance: treat 3D sequence tensors [B, L, D] and singleton-spatial (B, D, 1, 1)
    # identically to flat (B, L*D) vectors for low-D pullback routing.
    is_vector_like = real.ndim in (2, 3) or (real.ndim >= 4 and all(int(s) == 1 for s in real.shape[2:]))
    if not is_vector_like:
        return False
    dim = int(real[0].numel()) if real.shape[0] > 0 else 0
    if not (1 <= dim <= 64):
        return False
    # Differential-geometry rank guard: in high ambient dimension (dim > 16), a generator chart
    # G: R^{d_z} -> R^{d_x} with d_z < d_x is strictly rank-deficient in ambient space and must
    # route to Law 3.2 intrinsic-subspace split transport rather than full-rank ambient pullback.
    z_dim = int(latent.shape[-1]) if latent is not None and latent.ndim >= 2 else dim
    if dim > 16 and z_dim < dim:
        return False
    if _is_masked_observation_pair(real):
        return False
    if dim >= 2 and _has_positive_prior_sigma(trainer.prior):
        if dim >= 3 and is_singular_local_manifold_batch(real, record=getattr(trainer.opt_d, "record", None)):
            return False
        return True
    is_pm = _is_point_mass_batch(real)
    reg = getattr(trainer, "prior_regularizer", None)
    if reg is not None and hasattr(reg, "_last_raw_var_cache"):
        reg._last_raw_var_cache = (id(real), 0.0 if is_pm else 1.0)
    return is_pm


def _point_mass_rail_escape_step(
    trainer: Any,
    real: torch.Tensor,
    generator_real: Any,
    latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    sigma_out: Any,
    noise: torch.Generator,
    critic: nn.Module,
    loss_d: torch.Tensor,
    penalty: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Case A: Occam-pruned point-mass & tanh rail-escape step (zero forward-AD probe epicycle)."""
    recipe = trainer.recipe
    reg: UnifiedV22PriorRegularizer = trainer.prior_regularizer
    base_prior = unwrap_prior(trainer.prior)
    b = len(real)

    fake_g = trainer._postprocess(
        trainer.prior,
        trainer._generate(trainer.G, latent, sigma_out, noise, rows=indices),
    )
    fake_flat = fake_g.reshape(b, -1)
    if hasattr(trainer.opt_g, "bind_origin_sample"):
        trainer.opt_g.bind_origin_sample(None)

    fake_logits = critic(fake_g)
    real_g = generator_real() if callable(generator_real) else generator_real
    real_g = real if real_g is None else trainer._batch(real_g, "generator_real")
    if real_g.shape[1:] != real.shape[1:] or len(real_g) != len(real):
        raise ValueError("generator_real must match the real batch shape")
    if recipe.loss == "non_saturating":
        with torch.no_grad():
            real_logits = critic(real_g)
    else:
        real_logits = critic(real_g)

    rec_d = getattr(trainer.opt_d, "record", None)
    if rec_d is not None and hasattr(rec_d, "observe_margin_and_scale"):
        lk_obs = getattr(rec_d, "_last_observe_scale_key", None)
        cur_obs_st = int(getattr(rec_d, "observed_steps", 0))
        if (
            lk_obs is not None
            and lk_obs[0] == cur_obs_st - 1
            and lk_obs[5]
            and lk_obs[2] == int(getattr(real_g, "_version", 0))
            and lk_obs[1]() is real_g
        ):
            rec_d.observe_margin_and_scale(real_logits, fake_logits)
        else:
            rec_d.observe_margin_and_scale(real_logits, fake_logits, real_g, fake_g)

    loss_gan = F.softplus(-fake_logits).mean() if recipe.loss == "non_saturating" else trainer.loss.g_loss(fake_logits, real_logits)
    yr = real_g.detach().reshape(b, -1)

    with torch.no_grad():
        err_vec = (fake_flat.detach().float() - yr.float()).norm(dim=-1)
        cur_res = float(torch.maximum(err_vec.mean(), 0.35 * err_vec.amax()).item())
        if cur_res > max(3.5 * reg.res_ema, reg.res_ema + 0.12):
            reg.res_ema = min(cur_res, 10.0)
        else:
            reg.res_ema = 0.88 * reg.res_ema + 0.12 * min(cur_res, 10.0)
        g_scale_pt = max(0.015, min(1.0, reg.res_ema / 0.025))

    loss_pt = (torch.sqrt(1e-6 + (fake_flat - yr).square()) - 1e-3).mean()
    if base_prior.z.requires_grad:
        loss_pt = loss_pt + 0.004 * base_prior.z.float().square().mean().to(loss_pt.dtype)

    transport = recipe.kinetic_transport_loss(fake_g, real_g) if recipe.kinetic_transport_weight else loss_gan.new_zeros(())
    transport_local = (
        recipe.kinetic_transport_local_loss(fake_g, real_g) if recipe.kinetic_transport_local_weight else loss_gan.new_zeros(())
    )
    prior_reg_diag = loss_gan.new_zeros(())
    if base_prior.z.requires_grad and (recipe.prior_regularizer == "vicreg" or recipe.prior_reg > 0):
        raw = base_prior.z if recipe.num_particles <= 1024 else base_prior.z[torch.unique(indices)]
        prior_reg_diag = trainer.prior_regularizer(raw).detach()

    gan_blend_pt = 0.02 * min(1.0, reg.res_ema / 0.25)
    loss_g = gan_blend_pt * loss_gan + float(recipe.t1_pullback_weight) * loss_pt
    if base_prior.z.requires_grad and recipe.prior_l2 > 0:
        loss_g = loss_g + recipe.prior_l2 * base_prior.z.square().mean()

    prior_manip_loss = None
    if trainer._prior_penalty:
        raw_rows = base_prior.z if recipe.num_particles <= 1024 else base_prior.z[torch.unique(indices)]
        prior_manip_loss = trainer.prior.regularize(
            raw_rows, sampled_codes=latent, indices=indices, generated=fake_g, logits=fake_logits
        )
        loss_g = loss_g + prior_manip_loss
    if recipe.kinetic_transport_weight:
        loss_g = loss_g + transport
    if recipe.kinetic_transport_local_weight:
        loss_g = loss_g + transport_local

    if rec_d is not None and hasattr(rec_d, "_t1c_disc_gate"):
        rec_d._t1c_disc_gate = 0.0
    if hasattr(trainer.opt_g, "bind_v4_modulation"):
        trainer.opt_g.bind_v4_modulation(g_scale=g_scale_pt, wakeup_boost=1.0, prior_scale=g_scale_pt)

    trainer.opt_g.zero_grad()
    if getattr(trainer.opt_g, "direction_blend", False) and hasattr(trainer.opt_g, "bind_protected_from_grads"):
        loss_g.backward()
        trainer.opt_g.bind_protected_from_grads(exact_single=(trainer._gradient_response is None))
    else:
        constraint_geometry_backward(loss_g, trainer.opt_g, (loss_g,))
    trainer.policy.after_generator_backward(loss_gan=loss_gan.detach(), loss_critic=(loss_d - penalty).detach())
    trainer.opt_g.step()
    trainer.policy.after_generator_step()
    return loss_g, loss_gan, prior_reg_diag, prior_manip_loss, transport, transport_local


@torch.no_grad()
def _compute_pre_g_cell_analysis(
    reg: UnifiedV22PriorRegularizer,
    yr: torch.Tensor,
    dim: int,
    d_z: int,
) -> Tuple[Any, ...]:
    """Pure on-device Pythagorean cell + center-dispersion pre-analysis (0 D2H syncs)."""
    yf = yr if yr.dtype == torch.float32 else yr.float()
    r_macro = yf.std(dim=0, unbiased=False).mean()
    y_abs_ref = yf.abs().amax().clamp_min(1e-12)
    is_point_t = r_macro <= (1e-6 * y_abs_ref)
    r_macro_safe = r_macro.clamp_min(1e-12)

    assert reg.proto_c is not None and reg.proto_cov is not None and reg.proto_w is not None
    k_proto = len(reg.proto_c)
    idx_k, eye_k = reg._get_k_helpers(k_proto, yr.device)
    c_bar_all, cov_bar_all, sigma_bar_all, w_mat_all, iso_coal, multicell_coal = _compute_pythagorean_smoothed_cells_v22(
        reg.proto_c, reg.proto_cov, reg.proto_w, eye_k=eye_k, proto_hits=reg.proto_hits
    )
    sig_floor_t = (1e-5 * r_macro_safe).clamp_min(1e-12)
    sigma_cell_med = _quantile_1d_fast(sigma_bar_all, 0.35).clamp_min(sig_floor_t)
    has_iso_coal_t = iso_coal.any()
    all_proto_iso_t = iso_coal.all()
    has_multicell_coal_t = multicell_coal.any()

    # F3: compute cov_bar_all 2x2 eigendecomposition ONCE and reuse across pre-G, ledger, and Part A pullback!
    cov_bar_eig: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = (
        _sym_eig2x2_exact(cov_bar_all) if dim == 2 else None
    )
    v_mu_star_cand: Optional[torch.Tensor] = None
    v_mu_eig_cand: Optional[torch.Tensor] = None
    if reg.v_push is not None and dim == 2 and d_z == 2:
        assert cov_bar_eig is not None
        lam1_c, lam2_c, _, _ = cov_bar_eig
        near_iso_k = (lam1_c / lam2_c) <= 1.8
        v_bar_sq = sigma_bar_all.square().unsqueeze(1)
        v_push_bar = (w_mat_all @ reg.v_push).clamp_min(0.0)
        deficit_ratio = ((v_bar_sq - v_push_bar) / v_bar_sq.clamp_min(1e-24)).clamp(0.0, 1.0)
        u_def = ((deficit_ratio - 0.15) / 0.12).clamp(0.0, 1.0)
        v_mu_star_cand = torch.where(
            near_iso_k.unsqueeze(1),
            (u_def * u_def * (3.0 - 2.0 * u_def)) * (v_bar_sq - v_push_bar).clamp_min(0.0),
            v_bar_sq.new_zeros((k_proto, dim)),
        )
        any_v_mu_star_t = has_iso_coal_t & (v_mu_star_cand.amax() > 0.0)
    elif reg.push_cov is not None and dim == 2 and d_z != 2:
        assert cov_bar_eig is not None
        lam1_t, lam2_t, c_t, s_t = cov_bar_eig
        near_iso_k = (lam1_t / lam2_t) <= 1.8
        s_bar_prev = torch.einsum("ij,jde->ide", w_mat_all, reg.push_cov)
        s_bar_prev = 0.5 * (s_bar_prev + s_bar_prev.transpose(-2, -1))
        s00p, s01p, s11p = s_bar_prev[:, 0, 0], s_bar_prev[:, 0, 1], s_bar_prev[:, 1, 1]
        sp1 = (c_t * c_t * s00p + 2.0 * c_t * s_t * s01p + s_t * s_t * s11p).clamp_min(0.0)
        sp2 = (s_t * s_t * s00p - 2.0 * c_t * s_t * s01p + c_t * c_t * s11p).clamp_min(0.0)
        dr1 = ((lam1_t - sp1) / lam1_t.clamp_min(1e-24)).clamp(0.0, 1.0)
        dr2 = ((lam2_t - sp2) / lam2_t.clamp_min(1e-24)).clamp(0.0, 1.0)
        u1_d = ((dr1 - 0.20) / 0.15).clamp(0.0, 1.0)
        u2_d = ((dr2 - 0.20) / 0.15).clamp(0.0, 1.0)
        v1_s = torch.where(
            near_iso_k,
            (u1_d * u1_d * (3.0 - 2.0 * u1_d)) * (lam1_t - sp1).clamp_min(0.0),
            lam1_t.new_zeros(()),
        )
        v2_s = torch.where(
            near_iso_k,
            (u2_d * u2_d * (3.0 - 2.0 * u2_d)) * (lam2_t - sp2).clamp_min(0.0),
            lam2_t.new_zeros(()),
        )
        v_mu_eig_cand = torch.stack((v1_s, v2_s, c_t, s_t), dim=-1)
        any_v_mu_star_t = has_iso_coal_t & (torch.maximum(v1_s, v2_s).amax() > 0.0)
    else:
        any_v_mu_star_t = has_iso_coal_t.new_zeros((), dtype=torch.bool)

    return (
        yf, r_macro_safe, y_abs_ref, is_point_t, k_proto, idx_k, eye_k,
        c_bar_all, cov_bar_all, sigma_bar_all, w_mat_all, iso_coal, multicell_coal,
        sigma_cell_med, has_iso_coal_t, all_proto_iso_t, has_multicell_coal_t,
        v_mu_star_cand, v_mu_eig_cand, any_v_mu_star_t, cov_bar_eig,
    )


@torch.no_grad()
def _generate_part_b_fp32(trainer: Any, latent: torch.Tensor, noise: Any) -> torch.Tensor:
    """Evaluate Part-B finite-difference probe outside generator BF16 autocast (matched FP32, 0 training.py edits)."""
    dev_type = latent.device.type
    if dev_type in ("cpu", "cuda"):
        with torch.autocast(device_type=dev_type, enabled=False):
            out = trainer.policy.generate(latent, sigma=0.0, stream=noise, model=trainer.G, rows=None)
    else:
        out = trainer.policy.generate(latent, sigma=0.0, stream=noise, model=trainer.G, rows=None)
    return trainer._postprocess(trainer.prior, out).float()


def _should_use_fp32_part_b_fd(trainer: Any, c_probe: torch.Tensor) -> bool:
    """Return True when a float32 Part-B finite-difference probe would otherwise run under BF16 autocast."""
    if c_probe.dtype != torch.float32:
        return False
    dev_type = c_probe.device.type
    if getattr(trainer, "_bf16_generator", False) and dev_type == "cuda":
        return True
    return dev_type in ("cpu", "cuda") and bool(torch.is_autocast_enabled(dev_type))


def unified_v22_pullback_step(
    trainer: Any,
    real: torch.Tensor,
    generator_real: Any,
    latent: torch.Tensor,
    indices: torch.Tensor,
    *,
    sigma_out: Any,
    noise: torch.Generator,
    critic: nn.Module,
    loss_d: torch.Tensor,
    penalty: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Execute Unified-v22 4-Law Anisotropic LTC Pullback + Starvation-Free Laguerre Condensation."""
    reg: UnifiedV22PriorRegularizer = trainer.prior_regularizer
    rv_cache = getattr(reg, "_last_raw_var_cache", None)
    reg._last_raw_var_cache = None
    is_pm_known = rv_cache is not None and rv_cache[0] == id(real)
    if is_pm_known and (rv_cache[1] < 0.5):
        return _point_mass_rail_escape_step(
            trainer, real, generator_real, latent, indices,
            sigma_out=sigma_out, noise=noise, critic=critic, loss_d=loss_d, penalty=penalty,
        )

    recipe = trainer.recipe
    base_prior = unwrap_prior(trainer.prior)
    b = len(real)
    mu_g, sigma_z, has_sigma, can_condense_table = _resolve_v22_prior_kernel(trainer.prior, latent, indices)
    rec_d = getattr(trainer.opt_d, "record", None)

    real_g = generator_real() if callable(generator_real) else generator_real
    real_g = real if real_g is None else trainer._batch(real_g, "generator_real")
    if real_g.shape[1:] != real.shape[1:] or len(real_g) != len(real):
        raise ValueError("generator_real must match the real batch shape")
    yr = real_g.detach().reshape(b, -1)
    dim = int(yr.shape[1])
    mu_det = mu_g.detach()
    d_z = int(mu_det.shape[1])

    # Pre-G quantizer & Pythagorean cell analysis (P1 packed steady-state sync: 3 -> 1):
    # reveals is_pm, quantizer Stage-2 flags, is_point, has_iso, all_proto_iso, full_table_ledger,
    # and m_iso in ONE batched D2H sync so all non-BN G forwards fuse into ONE batched G launch!
    can_defer_q = (
        reg.quantizer_initialized
        and reg.proto_c is not None
        and int(reg.proto_c.shape[1]) == dim
    )
    is_pm_t: Optional[torch.Tensor] = None
    if not is_pm_known:
        with torch.no_grad():
            xf_pm = real.detach().float().reshape(b, -1)
            raw_var_pm_t = xf_pm.var(dim=0, unbiased=False).sum()
            ref_sq_pm_t = xf_pm.square().sum(dim=-1).mean()
            is_pm_t = raw_var_pm_t <= (1e-11 * ref_sq_pm_t.clamp_min(1e-24))
        if not can_defer_q:
            if bool(is_pm_t.item()):
                return _point_mass_rail_escape_step(
                    trainer, real, (real_g if generator_real is not None else None), latent, indices,
                    sigma_out=sigma_out, noise=noise, critic=critic, loss_d=loss_d, penalty=penalty,
                )
            is_pm_known = True
            is_pm_t = None

    is_pm_flag = False
    with torch.no_grad():
        if can_defer_q:
            q_deferred = reg.update_quantizer(yr, defer_stage2=True, skip_mask_t=is_pm_t)
            assert q_deferred is not None
            do_uncovered_t, do_split_t, any_dead_t, stage2_ctx = q_deferred
            (
                yf, r_macro_safe, y_abs_ref, is_point_t, k_proto, idx_k, eye_k,
                c_bar_all, cov_bar_all, sigma_bar_all, w_mat_all, iso_coal, multicell_coal,
                sigma_cell_med, has_iso_coal_t, all_proto_iso_t, has_multicell_coal_t,
                v_mu_star_cand, v_mu_eig_cand, any_v_mu_star_t, cov_bar_eig,
            ) = _compute_pre_g_cell_analysis(reg, yr, dim, d_z)
            if is_pm_t is not None:
                (
                    is_pm_raw,
                    u_flag,
                    s_flag,
                    dead_flag,
                    is_point_flag,
                    has_iso_flag,
                    all_proto_iso_flag,
                    has_coal_flag,
                    any_v_mu_star_flag,
                ) = torch.stack((
                    is_pm_t,
                    do_uncovered_t,
                    do_split_t,
                    any_dead_t,
                    is_point_t,
                    has_iso_coal_t,
                    all_proto_iso_t,
                    has_multicell_coal_t,
                    any_v_mu_star_t,
                )).tolist()
                is_pm_flag = bool(is_pm_raw)
            else:
                (
                    u_flag,
                    s_flag,
                    dead_flag,
                    is_point_flag,
                    has_iso_flag,
                    all_proto_iso_flag,
                    has_coal_flag,
                    any_v_mu_star_flag,
                ) = torch.stack((
                    do_uncovered_t,
                    do_split_t,
                    any_dead_t,
                    is_point_t,
                    has_iso_coal_t,
                    all_proto_iso_t,
                    has_multicell_coal_t,
                    any_v_mu_star_t,
                )).tolist()
            if (not is_pm_flag) and (u_flag or s_flag):
                reg._finish_quantizer_stage2(bool(u_flag), bool(s_flag), bool(dead_flag), stage2_ctx)
                (
                    yf, r_macro_safe, y_abs_ref, is_point_t, k_proto, idx_k, eye_k,
                    c_bar_all, cov_bar_all, sigma_bar_all, w_mat_all, iso_coal, multicell_coal,
                    sigma_cell_med, has_iso_coal_t, all_proto_iso_t, has_multicell_coal_t,
                    v_mu_star_cand, v_mu_eig_cand, any_v_mu_star_t, cov_bar_eig,
                ) = _compute_pre_g_cell_analysis(reg, yr, dim, d_z)
                (
                    is_point_flag,
                    has_iso_flag,
                    all_proto_iso_flag,
                    has_coal_flag,
                    any_v_mu_star_flag,
                ) = torch.stack((
                    is_point_t,
                    has_iso_coal_t,
                    all_proto_iso_t,
                    has_multicell_coal_t,
                    any_v_mu_star_t,
                )).tolist()
        else:
            reg.update_quantizer(yr)
            (
                yf, r_macro_safe, y_abs_ref, is_point_t, k_proto, idx_k, eye_k,
                c_bar_all, cov_bar_all, sigma_bar_all, w_mat_all, iso_coal, multicell_coal,
                sigma_cell_med, has_iso_coal_t, all_proto_iso_t, has_multicell_coal_t,
                v_mu_star_cand, v_mu_eig_cand, any_v_mu_star_t, cov_bar_eig,
            ) = _compute_pre_g_cell_analysis(reg, yr, dim, d_z)
            (
                is_point_flag,
                has_iso_flag,
                all_proto_iso_flag,
                has_coal_flag,
                any_v_mu_star_flag,
            ) = torch.stack((
                is_point_t,
                has_iso_coal_t,
                all_proto_iso_t,
                has_multicell_coal_t,
                any_v_mu_star_t,
            )).tolist()

    if is_pm_flag:
        return _point_mass_rail_escape_step(
            trainer, real, (real_g if generator_real is not None else None), latent, indices,
            sigma_out=sigma_out, noise=noise, critic=critic, loss_d=loss_d, penalty=penalty,
        )

    use_ledger = (
        bool(all_proto_iso_flag)
        and not is_point_flag
        and can_condense_table
        and base_prior.z.requires_grad
        and indices is not None
        and len(base_prior.z) <= 2048
    )
    full_table_ledger = use_ledger and len(base_prior.z) <= 512

    # --- PART A: Smooth Generator Chart G_theta + Anisotropic Whitened Pullback Covariance ---
    if has_sigma:
        eps_g = ((latent - mu_g) / sigma_z).detach()
        latent_det = mu_det + sigma_z * eps_g
    else:
        eps_g = None
        latent_det = mu_det

    want_iso_2d = bool(
        has_sigma and (recipe.t1_iso_weight > 0.0) and (not is_point_flag) and (dim == 2) and (d_z == 2)
    )
    m_iso = (b if has_iso_flag else min(b, 128)) if want_iso_2d else 0
    want_qmc_iso = bool(
        has_sigma
        and (recipe.t1_iso_weight > 0.0)
        and (not is_point_flag)
        and (not want_iso_2d)
        and (dim == 2)
        and full_table_ledger
        and (b < len(base_prior.z))
    )
    can_fuse_g = (
        _gen_can_fuse_batch(trainer.G)
        and float(sigma_out) == 0.0
        and getattr(trainer.policy, "controller", None) is None
        and not getattr(trainer, "_postprocesses", False)
    )

    x_ctr_all_grad: Optional[torch.Tensor] = None
    x_u1_pre: Optional[torch.Tensor] = None
    x_u2_pre: Optional[torch.Tensor] = None
    fake_iso_pre: Optional[torch.Tensor] = None

    if can_fuse_g and (has_sigma or full_table_ledger or want_iso_2d or want_qmc_iso):
        z_chunks = [latent_det]
        if has_sigma:
            z_chunks.append(mu_det)
        p_all_n = len(base_prior.z) if (full_table_ledger or want_qmc_iso) else 0
        c_all_det: Optional[torch.Tensor] = None
        if full_table_ledger:
            c_all_det = (base_prior.means() if isinstance(base_prior, MoGParticlePrior) else base_prior.z).detach()
            z_chunks.append(c_all_det)
        if want_iso_2d:
            assert eps_g is not None
            e1_u = eps_g[:m_iso] / eps_g[:m_iso].norm(dim=-1, keepdim=True).clamp_min(1e-6)
            e2_u = torch.stack((-e1_u[:, 1], e1_u[:, 0]), dim=1)
            z_chunks.append(mu_det[:m_iso] + sigma_z * e1_u)
            z_chunks.append(mu_det[:m_iso] + sigma_z * e2_u)
        if want_qmc_iso:
            assert c_all_det is not None
            qmc_rows = torch.arange(p_all_n, device=yr.device, dtype=torch.float64) + float(reg.phase) * 997.0
            reg.phase = (reg.phase + _PHI1) % 1.0
            eps_iso = _deterministic_box_muller(qmc_rows, d_z, mu_det.dtype).to(yr.device) * 1.0066
            z_chunks.append(c_all_det + sigma_z * eps_iso)

        z_fused = torch.cat(z_chunks, dim=0)
        prev_probe_en = getattr(rec_d, "_enable_secant_probe", True) if rec_d is not None else True
        if rec_d is not None:
            rec_d._enable_secant_probe = False
        try:
            out_fused = trainer._generate(trainer.G, z_fused, 0.0, noise, rows=indices)
        finally:
            if rec_d is not None:
                rec_d._enable_secant_probe = prev_probe_en

        pos_f = 0
        fake_g = out_fused[pos_f : pos_f + b]
        pos_f += b
        fake_flat = fake_g.reshape(b, -1)
        if has_sigma:
            x_ctr_raw = out_fused[pos_f : pos_f + b]
            pos_f += b
            x_ctr_flat = x_ctr_raw.reshape(b, -1)
        else:
            x_ctr_raw = fake_g
            x_ctr_flat = fake_flat
        if full_table_ledger:
            x_ctr_all_grad = out_fused[pos_f : pos_f + p_all_n].reshape(p_all_n, -1)
            pos_f += p_all_n
        if want_iso_2d:
            x_u1_pre = out_fused[pos_f : pos_f + m_iso].reshape(m_iso, -1)
            pos_f += m_iso
            x_u2_pre = out_fused[pos_f : pos_f + m_iso].reshape(m_iso, -1)
            pos_f += m_iso
        if want_qmc_iso:
            fake_iso_pre = out_fused[pos_f : pos_f + p_all_n].reshape(p_all_n, -1)
            pos_f += p_all_n
        if rec_d is not None and getattr(trainer.G, "_unified_v22_gen_hook_registered", False):
            record_unified_v22_generator_probe(
                trainer.G,
                (mu_det if has_sigma else latent_det,),
                {},
                x_ctr_raw,
                rec_d,
                require_module_training=True,
            )
    else:
        if has_sigma:
            fake_g = trainer._postprocess(trainer.prior, trainer._generate(trainer.G, latent_det, sigma_out, noise, rows=indices))
            fake_flat = fake_g.reshape(b, -1)
            x_ctr_flat = trainer._postprocess(trainer.prior, trainer._generate(trainer.G, mu_det, 0.0, noise)).reshape(b, -1)
        else:
            fake_g = trainer._postprocess(trainer.prior, trainer._generate(trainer.G, mu_det, sigma_out, noise, rows=indices))
            fake_flat = fake_g.reshape(b, -1)
            x_ctr_flat = fake_flat

    if hasattr(trainer.opt_g, "bind_origin_sample"):
        trainer.opt_g.bind_origin_sample(fake_g)

    fake_logits = critic(fake_g)
    if recipe.loss == "non_saturating":
        with torch.no_grad():
            real_logits = critic(real_g)
    else:
        real_logits = critic(real_g)

    if rec_d is not None and hasattr(rec_d, "observe_margin_and_scale"):
        lk_obs = getattr(rec_d, "_last_observe_scale_key", None)
        cur_obs_st = int(getattr(rec_d, "observed_steps", 0))
        if (
            lk_obs is not None
            and lk_obs[0] == cur_obs_st - 1
            and lk_obs[5]
            and lk_obs[2] == int(getattr(real_g, "_version", 0))
            and lk_obs[1]() is real_g
        ):
            rec_d.observe_margin_and_scale(real_logits, fake_logits)
        else:
            rec_d.observe_margin_and_scale(real_logits, fake_logits, real_g, fake_g)

    loss_gan = F.softplus(-fake_logits).mean() if recipe.loss == "non_saturating" else trainer.loss.g_loss(fake_logits, real_logits)

    with torch.no_grad():
        x_ctr_det = x_ctr_flat.detach().float()
        fake_det = fake_flat.detach().float()
        d_ctr = torch.cdist(x_ctr_det, c_bar_all, p=2.0)
        near_p_G = d_ctr.argmin(dim=1)
        # Clean-center OT applies to ALL externally isolated modes (1 <= |C| <= 4), eliminating
        # contractive L2 shrinkage on both coalesced and singleton isolated modes.
        is_coal_i = iso_coal[near_p_G]
        xff = x_ctr_det if all_proto_iso_flag else (fake_det if not has_iso_flag else torch.where(is_coal_i.unsqueeze(1), x_ctr_det, fake_det))

        f_std = xff.std(dim=0, unbiased=False).mean().clamp_min(1e-15)
        scale_ratio_t = f_std / r_macro_safe
        wakeup_boost_t = torch.where(
            scale_ratio_t < 0.50,
            scale_ratio_t.new_full((), 5.0),
            torch.where(scale_ratio_t < 0.80, scale_ratio_t.new_full((), 2.0), scale_ratio_t.new_full((), 1.0)),
        )
        need_whiten_t = scale_ratio_t < 0.35
        scale_ge_065_t = scale_ratio_t >= 0.65

        if has_sigma and not is_point_flag:
            iso_t = (sigma_z * r_macro_safe / sigma_cell_med).double().clamp(1.0, 4.5)
            if not reg.iso_initialized:
                reg._iso_ema_t = iso_t
                reg.iso_initialized = True
            else:
                reg._iso_ema_t = 0.95 * reg._get_ema_t("iso_ema", yr.device) + 0.05 * iso_t
        else:
            reg.iso_ema = 1.0
            reg.iso_initialized = True

        ledger_assigned: Optional[torch.Tensor] = None
        ledger_uniq_reps: Optional[torch.Tensor] = None
        ledger_comp_c: Optional[torch.Tensor] = None
        ledger_comp_cov: Optional[torch.Tensor] = None
        ledger_comp_sig: Optional[torch.Tensor] = None
        ledger_comp_w: Optional[torch.Tensor] = None
        ledger_unsettled_t: Optional[torch.Tensor] = None

        prev_res64 = reg._get_ema_t("res_ema", yr.device)
        if use_ledger:
            assert indices is not None
            any_coal_i_flag = True
            all_coal_flag = True
            if full_table_ledger:
                if x_ctr_all_grad is None:
                    c_all_det_fb = (base_prior.means() if isinstance(base_prior, MoGParticlePrior) else base_prior.z).detach()
                    with torch.enable_grad():
                        x_ctr_all_grad = trainer._postprocess(
                            trainer.prior, trainer._generate(trainer.G, c_all_det_fb, 0.0, noise)
                        ).reshape(len(base_prior.z), -1)
                ledger_pos_in = x_ctr_all_grad.detach().float()
                ledger_idx_in = torch.arange(len(base_prior.z), device=yr.device, dtype=torch.long)
            else:
                ledger_pos_in = x_ctr_det
                ledger_idx_in = indices
            (
                ledger_assigned,
                ledger_uniq_reps,
                ledger_comp_c,
                ledger_comp_cov,
                ledger_comp_sig,
                ledger_comp_w,
                ledger_unsettled_t,
                extra_ledger_bools,
            ) = _update_isolated_component_ledger(
                reg,
                ledger_pos_in,
                ledger_idx_in,
                len(base_prior.z),
                c_bar_all,
                cov_bar_all,
                sigma_bar_all,
                w_mat_all,
                need_whiten=need_whiten_t,
                real_batch_size=b,
                extra_bools=(),
                cov_bar_lam2=(cov_bar_eig[1] if cov_bar_eig is not None else None),
            )
            batch_comp = ledger_assigned[indices.to(device=yr.device, dtype=torch.long)]
            target_p_G = ledger_uniq_reps[batch_comp]
            y_ot = ledger_comp_c[batch_comp].to(fake_flat.dtype)
            # Full-table geometric residual across all observed particles eliminates B < K noise
            # without feeding minor-axis settling bounce back into G's learning rate.
            assert reg.row_pos is not None and reg.row_valid is not None
            pos_v = reg.row_valid[:, 0]
            d_full = torch.cdist(reg.row_pos[pos_v], ledger_comp_c, p=2.0)
            p2f = d_full.min(dim=0).values
            w_p2f = (ledger_comp_w * p2f).sum()
            f2p = d_full.min(dim=1).values.median()
            cell_ref = 1.45 * math.sqrt(float(dim)) * sigma_cell_med
            cur_res_t = ((torch.maximum(w_p2f, f2p) - cell_ref).clamp_min(0.0) / r_macro_safe).double()
            res_ema64 = 0.92 * prev_res64 + 0.08 * cur_res_t.clamp_max(10.0)
            reg._res_ema_t = res_ema64
        else:
            # P2 zero-sync routing: all_proto_iso_flag / has_iso_flag already bound from P1;
            # whiten & scale_ge_065 stay strictly on-device via torch.where (1 -> 0 syncs).
            any_coal_i_flag = bool(has_iso_flag)
            all_coal_flag = bool(all_proto_iso_flag)
            target_p_G = near_p_G
            d_xp_phys = d_ctr if all_coal_flag else torch.cdist(xff, c_bar_all, p=2.0)
            if k_proto >= 4:
                xff_w = (xff - xff.mean(dim=0, keepdim=True)) / xff.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-12)
                cb_mean = (reg.proto_w.unsqueeze(1) * c_bar_all).sum(dim=0, keepdim=True)
                cb_std = ((reg.proto_w.unsqueeze(1) * (c_bar_all - cb_mean).square()).sum(dim=0, keepdim=True)).sqrt().clamp_min(1e-12)
                d_xp_white = torch.cdist(xff_w, (c_bar_all - cb_mean) / cb_std, p=2.0)
                d_xp_route = torch.where(need_whiten_t, d_xp_white, d_xp_phys)
            else:
                d_xp_route = d_xp_phys

            c_scale = d_xp_route.mean().clamp_min(1e-12)
            eps_s_t64 = (0.25 * prev_res64).clamp(0.010, 0.06)
            L_xp = -(d_xp_route / c_scale) * (1.0 / eps_s_t64).float()
            y_ot = _sinkhorn_barycenter_fast(L_xp, -math.log(float(b)), torch.log(reg.proto_w.clamp_min(1e-12)), c_bar_all, b, fake_flat.dtype)

            p2f = d_xp_phys.min(dim=0).values
            w_p2f = (reg.proto_w * p2f).sum()
            f2p = d_xp_phys.min(dim=1).values.median()
            cell_ref = 1.45 * math.sqrt(float(dim)) * sigma_cell_med
            cur_res_t = d_xp_phys.mean().double() if is_point_flag else ((torch.maximum(w_p2f, f2p) - cell_ref).clamp_min(0.0) / r_macro_safe).double()
            res_ema64 = 0.92 * prev_res64 + 0.08 * cur_res_t.clamp_max(10.0)
            reg._res_ema_t = res_ema64

        comp_rep: Optional[torch.Tensor] = None
        cid_i: Optional[torch.Tensor] = None
        cnt_f: Optional[torch.Tensor] = None
        xi_i: Optional[torch.Tensor] = None
        xi_f_sum: Optional[torch.Tensor] = None
        need_vpush_reuse = (
            has_iso_flag and has_sigma and recipe.t1_iso_weight > 0.0 and not is_point_flag
            and dim == 2 and mu_det.shape[1] == 2 and reg.v_push is not None
        )
        v_mu_star_all = v_mu_star_cand if (has_iso_flag and any_v_mu_star_flag and v_mu_star_cand is not None) else None
        condense_part_a = (
            v_mu_star_all is not None and any_coal_i_flag
            and can_condense_table and not is_point_flag and indices is not None
        )
        if any_coal_i_flag or need_vpush_reuse or (v_mu_star_all is not None) or (has_sigma and not is_point_flag):
            comp_rep = (w_mat_all > 0.0).float().argmax(dim=1)
            cid_i = comp_rep[target_p_G]
            if condense_part_a:
                assert indices is not None
                xi_i = _deterministic_box_muller(indices, dim, torch.float32).to(yr.device)
                packed_cid = torch.cat((x_ctr_det.new_ones((b, 1)), xi_i), dim=1)
                sums_cid = x_ctr_det.new_zeros((k_proto, 1 + dim))
                sums_cid.index_add_(0, cid_i, packed_cid)
                cnt_f, xi_f_sum = sums_cid[:, 0], sums_cid[:, 1:]
            elif need_vpush_reuse:
                cnt_f = x_ctr_det.new_zeros((k_proto,))
                cnt_f.index_add_(0, cid_i, x_ctr_det.new_ones((b,)))

        if condense_part_a:
            assert v_mu_star_all is not None and cid_i is not None and cnt_f is not None and xi_i is not None and xi_f_sum is not None
            need_conc_i = iso_coal[target_p_G] & (v_mu_star_all[target_p_G].amax(dim=-1) > 0.0) & scale_ge_065_t
            d_near_i = (xff - c_bar_all[target_p_G]).norm(dim=-1)
            halo_r = 3.5 * math.sqrt(float(dim)) * sigma_bar_all[target_p_G]
            halo_blend = ((d_near_i / halo_r.clamp_min(1e-12)).clamp(0.0, 1.0) ** 2).unsqueeze(1).to(fake_flat.dtype)
            xi_f_mean = torch.where(cnt_f.unsqueeze(1) >= 2.0, xi_f_sum / cnt_f.clamp_min(1.0).unsqueeze(1), torch.zeros_like(xi_f_sum))
            c_exact_i = (c_bar_all[target_p_G] + v_mu_star_all[target_p_G].sqrt() * (xi_i - xi_f_mean[cid_i])).to(fake_flat.dtype)
            y_ot = torch.where(need_conc_i.unsqueeze(1), halo_blend * y_ot + (1.0 - halo_blend) * c_exact_i, y_ot)

        # Law of Total Variance + 0.995 Quartic-Frobenius Jensen Centering (P3 zero-sync masked mean)
        raw_sig_i = sigma_bar_all[target_p_G]
        raw_cov_i = cov_bar_all[target_p_G]
        if any_coal_i_flag and (not use_ledger or v_mu_star_all is not None):
            assert cid_i is not None
            in_halo_sh = is_coal_i & (
                (x_ctr_det - c_bar_all[target_p_G]).norm(dim=-1) <= (3.0 * math.sqrt(float(dim)) * raw_sig_i)
            )
            in_w_sh = in_halo_sh.float().unsqueeze(1)
            sums_sh = x_ctr_det.new_zeros((k_proto, 1 + dim))
            sums_sh.index_add_(0, cid_i, torch.cat((in_w_sh, in_w_sh * x_ctr_det), dim=1))
            cnt_sh = sums_sh[:, 0]
            mean_sh = sums_sh[:, 1:] / cnt_sh.clamp_min(1.0).unsqueeze(1)
            n_i = cnt_sh[cid_i]
            valid_sh = in_halo_sh & (n_i >= 2.0)
            n_valid_sh = valid_sh.sum()
            n_safe = n_i.clamp_min(2.0)
            v_mu_all = (n_safe / (n_safe - 1.0)) * ((x_ctr_det - mean_sh[cid_i]).square().sum(dim=-1) / float(dim))
            rho_elem = (v_mu_all / raw_sig_i.square().clamp_min(1e-24)).clamp(0.0, 0.75)
            rho_mu = torch.where(valid_sh, rho_elem, rho_elem.new_zeros(())).sum() / n_valid_sh.clamp_min(1).float()
            shrink = torch.sqrt((0.995 - rho_mu).clamp_min(0.25))
            shrink_i: Optional[torch.Tensor] = torch.where(
                is_coal_i & (n_valid_sh > 0), shrink.expand(b), raw_sig_i.new_ones((b,))
            )
            eff_raw_sig_i = raw_sig_i * shrink_i
            cov_eff_i = raw_cov_i * shrink_i.square().view(b, 1, 1)
        else:
            shrink_i = None
            eff_raw_sig_i = raw_sig_i
            cov_eff_i = raw_cov_i
        sigma_eff_i = eff_raw_sig_i.to(fake_flat.dtype)

        if use_ledger and ledger_comp_w is not None:
            m_comp_f = float(len(ledger_comp_w))
            inv_w_i = (1.0 / (m_comp_f * ledger_comp_w[batch_comp]).clamp_min(1e-4)).clamp(0.25, 6.0).to(fake_flat.dtype)
        else:
            inv_w_i = ((1.0 / (float(k_proto) * reg.proto_w[target_p_G]).clamp_min(1e-4)).sqrt().clamp(0.5, 4.0).to(fake_flat.dtype))

        if has_sigma and eps_g is not None:
            e_norm_raw = eps_g.float().norm(dim=-1)
            valid_e = e_norm_raw >= 0.45
            s_obs = (fake_det - x_ctr_det).norm(dim=-1) / (sigma_z * e_norm_raw.clamp_min(0.45))
            if has_iso_flag:
                n_valid_e = valid_e.sum()
                s_sorted = torch.where(valid_e, s_obs, s_obs.new_full((), float("inf"))).sort().values
                s_med = s_sorted.index_select(0, ((n_valid_e - 1).clamp_min(0) // 2).unsqueeze(0)).squeeze(0).clamp_min(1e-12)
                w_boost = (s_med / s_obs.clamp_min(1e-12)).clamp(1.0, 8.0)
                w_sat_vec = torch.where(valid_e & (s_obs < (0.50 * s_med)), w_boost, torch.ones_like(w_boost)).to(fake_flat.dtype)
            else:
                d_z_f = float(max(1, mu_det.shape[1]))
                s_target = (eff_raw_sig_i * math.sqrt(float(dim) / d_z_f)) / max(sigma_z, 1e-4)
                drift_d = (xff - y_ot.detach().float()).norm(dim=-1)
                is_rail = valid_e & (drift_d > (1.35 * math.sqrt(float(dim)) * raw_sig_i)) & (s_obs < (0.40 * s_target))
                w_boost = (0.45 * s_target / s_obs.clamp_min(1e-12)).clamp(1.0, 8.0)
                w_sat_vec = torch.where(is_rail, w_boost, torch.ones_like(w_boost)).to(fake_flat.dtype)
        else:
            w_sat_vec = torch.ones(b, device=yr.device, dtype=fake_flat.dtype)

        y_bound = yf.abs().amax(dim=0, keepdim=True) + 3.5 * sigma_cell_med
        # Scale-invariant OT reference (Part A = r_macro_safe to eliminate deep-MLP OT ringing;
        # Part B = 0.38 * r_macro_safe to balance prior condensation against latent dispersion).
        bound_scale_f = (y_abs_ref if is_point_flag else r_macro_safe).float()
        ot_scale_dt = (y_abs_ref if is_point_flag else r_macro_safe).to(fake_flat.dtype)
        cond_scale_dt = (y_abs_ref if is_point_flag else (0.38 * r_macro_safe)).to(fake_flat.dtype)

    sc_med_dt = sigma_cell_med.to(fake_flat.dtype)
    cached_full_table_c_target: Optional[torch.Tensor] = None
    if x_ctr_all_grad is not None and ledger_assigned is not None and ledger_comp_c is not None and ledger_comp_sig is not None and ledger_comp_w is not None:
        # Pin ALL P isolated-component centers simultaneously -> zero B < P whiplash on unvisited modes.
        # Law 1 topological separation: when target mode c already has >= 1 settled particle, exclude
        # in-flight migrating particles from Part A G-pull so Part B (prior.z) moves them across latent
        # space without stretching G's continuous Jacobian sheet on their source mode.
        with torch.no_grad():
            m_comp_f = float(len(ledger_comp_w))
            inv_w_all = (1.0 / (m_comp_f * ledger_comp_w[ledger_assigned]).clamp_min(1e-4)).clamp(0.25, 6.0).to(fake_flat.dtype)
            sat_all = torch.ones(len(ledger_assigned), device=yr.device, dtype=fake_flat.dtype)
            if indices is not None:
                sat_all.index_copy_(0, indices.to(device=yr.device, dtype=torch.long), w_sat_vec)
            y_ot_all_f = ledger_comp_c[ledger_assigned]
            if v_mu_eig_cand is not None and any_v_mu_star_flag and ledger_uniq_reps is not None:
                p_all_n = len(ledger_assigned)
                p_idx_all = torch.arange(p_all_n, device=yr.device, dtype=torch.long)
                xi_all = _deterministic_box_muller(p_idx_all, dim, torch.float32).to(yr.device)
                m_c_n = len(ledger_comp_c)
                pk_a = torch.cat((xi_all.new_ones((p_all_n, 1)), xi_all), dim=1)
                sm_a = xi_all.new_zeros((m_c_n, 1 + dim))
                sm_a.index_add_(0, ledger_assigned, pk_a)
                cnt_a = sm_a[:, 0]
                xi_am = torch.where(
                    cnt_a.unsqueeze(1) >= 2.0,
                    sm_a[:, 1:] / cnt_a.clamp_min(1.0).unsqueeze(1),
                    torch.zeros_like(sm_a[:, 1:]),
                )
                xi_ac = xi_all - xi_am[ledger_assigned]
                # Bound tail outliers & standardize per-component variance (fused single index_add_ for mean2+var2):
                xi_rad = xi_ac.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                xi_ac = xi_ac * (torch.minimum(xi_rad, xi_rad.new_full((), 1.85)) / xi_rad)
                sm_a2v = xi_ac.new_zeros((m_c_n, 2 * dim))
                sm_a2v.index_add_(0, ledger_assigned, torch.cat((xi_ac, xi_ac.square()), dim=1))
                sm_a2, sm_ax2 = sm_a2v[:, :dim], sm_a2v[:, dim:]
                xi_am2 = torch.where(
                    cnt_a.unsqueeze(1) >= 2.0,
                    sm_a2 / cnt_a.clamp_min(1.0).unsqueeze(1),
                    torch.zeros_like(sm_a2),
                )
                xi_ac = xi_ac - xi_am2[ledger_assigned]
                sm_var = (sm_ax2 - cnt_a.unsqueeze(1) * xi_am2.square()).clamp_min(0.0)
                xi_std = (sm_var / (cnt_a - 1.0).clamp_min(1.0).unsqueeze(1)).clamp_min(1e-4).sqrt()
                xi_ac = torch.where(cnt_a[ledger_assigned].unsqueeze(1) >= 6.0, xi_ac / xi_std[ledger_assigned], xi_ac)
                ve_a = v_mu_eig_cand[ledger_uniq_reps[ledger_assigned]]
                s1_a, s2_a = ve_a[:, 0].sqrt(), ve_a[:, 1].sqrt()
                ct_a, st_a = ve_a[:, 2], ve_a[:, 3]
                off_a = torch.stack(
                    (
                        s1_a * xi_ac[:, 0] * ct_a - s2_a * xi_ac[:, 1] * st_a,
                        s1_a * xi_ac[:, 0] * st_a + s2_a * xi_ac[:, 1] * ct_a,
                    ),
                    dim=-1,
                )
                disp_ok_a = (cnt_a[ledger_assigned] >= 6.0) & (torch.maximum(ve_a[:, 0], ve_a[:, 1]) > 0.0) & scale_ge_065_t
                y_ot_all_f = torch.where(disp_ok_a.unsqueeze(1), y_ot_all_f + off_a, y_ot_all_f)
                if full_table_ledger:
                    cached_full_table_c_target = y_ot_all_f
            y_ot_all = y_ot_all_f.to(fake_flat.dtype)
            sc_ot_all = ledger_comp_sig[ledger_assigned].to(fake_flat.dtype)
            d_ot_all = (x_ctr_all_grad.detach().float() - ledger_comp_c[ledger_assigned]).norm(dim=-1)
            in_mode_all = d_ot_all <= (3.5 * math.sqrt(float(dim)) * ledger_comp_sig[ledger_assigned])
            in_cnt_comp = d_ot_all.new_zeros((len(ledger_comp_w),))
            in_cnt_comp.index_add_(0, ledger_assigned, in_mode_all.float())
            ot_inlier_w = torch.where(
                in_cnt_comp[ledger_assigned] >= 1.0,
                in_mode_all.to(fake_flat.dtype),
                sat_all.new_ones(len(ledger_assigned)),
            )
        if dim > 2 and ledger_uniq_reps is not None:
            # Dimension-free GL(d)-equivariant Mahalanobis Born-Infeld pullback (Law 1.1b):
            # smooth quadratic core up to radius 0.5*sqrt(dim)*sigma_k with O(1) gradient norm,
            # eliminating high-D razor-sharp L1 sign-flip chatter across narrow modes.
            with torch.no_grad():
                comp_chol_ot = _cholesky_spd_safe(cov_bar_all[ledger_uniq_reps])
                scale_fac_ot = (sigma_cell_med / ot_scale_dt.float().clamp_min(1e-12)).clamp_max(1.0).sqrt()
            ew_all = torch.linalg.solve_triangular(
                comp_chol_ot[ledger_assigned],
                (x_ctr_all_grad.float() - y_ot_all.float()).unsqueeze(-1),
                upper=False,
            ).squeeze(-1)
            sqrt_d_ot = math.sqrt(float(dim))
            bi_all = (torch.sqrt(0.25 * float(dim) + ew_all.square().sum(dim=-1)) - 0.5 * sqrt_d_ot) / sqrt_d_ot
            loss_g_ot = (
                ot_inlier_w.float() * sat_all.float() * inv_w_all.float() * bi_all * scale_fac_ot
            ).mean().to(fake_flat.dtype)
        else:
            sq_ot_all = (x_ctr_all_grad - y_ot_all).square().sum(dim=-1)
            loss_g_ot = (ot_inlier_w * sat_all * inv_w_all * (torch.sqrt(sc_ot_all.square() + sq_ot_all) - sc_ot_all) / ot_scale_dt).mean()
    else:
        x_ot_src = x_ctr_flat if all_coal_flag else (fake_flat if not any_coal_i_flag else torch.where(is_coal_i.unsqueeze(1), x_ctr_flat, fake_flat))
        sq_ot = (x_ot_src - y_ot).square().sum(dim=-1)
        sc_ot_dt = (ledger_comp_sig[batch_comp].to(fake_flat.dtype) if (use_ledger and ledger_comp_sig is not None) else sc_med_dt)
        ot_row_w = (w_sat_vec * inv_w_i) if use_ledger else w_sat_vec
        if dim > 2:
            sqrt_d_ot = math.sqrt(float(dim))
            r_huber_ot = (0.5 * sqrt_d_ot) * sc_ot_dt.float()
            bi_ot = (torch.sqrt(r_huber_ot.square() + sq_ot.float()) - r_huber_ot) / (
                sqrt_d_ot * ot_scale_dt.float().clamp_min(1e-12)
            )
            loss_g_ot = (ot_row_w.float() * bi_ot).mean().to(fake_flat.dtype)
        else:
            loss_g_ot = (ot_row_w * (torch.sqrt(sc_ot_dt.square() + sq_ot) - sc_ot_dt) / ot_scale_dt).mean()
    excess_bound = F.relu(fake_flat.float().abs() - y_bound) / bound_scale_f
    loss_g_ot = loss_g_ot + (4.0 * (torch.sqrt(1.0 + excess_bound.square()) - 1.0).mean()).to(fake_flat.dtype)

    if has_sigma and recipe.t1_iso_weight > 0.0:
        if is_point_flag:
            loss_g_iso = ((fake_flat - x_ctr_flat) / ot_scale_dt).square().sum(dim=-1).mean()
        else:
            d_z = int(mu_det.shape[1])
            prev_iso_err64 = reg._get_ema_t("iso_err_ema", yr.device)
            if dim == 2 and d_z == 2:
                m_iso = b if has_iso_flag else min(b, 128)
                if x_u1_pre is not None and x_u2_pre is not None:
                    x_u1, x_u2 = x_u1_pre, x_u2_pre
                else:
                    e1_u = eps_g[:m_iso] / eps_g[:m_iso].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    e2_u = torch.stack((-e1_u[:, 1], e1_u[:, 0]), dim=1)
                    z_u_cat = torch.cat([mu_det[:m_iso] + sigma_z * e1_u, mu_det[:m_iso] + sigma_z * e2_u], dim=0)
                    x_u1, x_u2 = trainer._postprocess(trainer.prior, trainer._generate(trainer.G, z_u_cat, 0.0, noise)).reshape(2 * m_iso, -1).chunk(2, dim=0)
                dx_0 = x_u1 - x_ctr_flat[:m_iso]
                dx_p = x_u2 - x_ctr_flat[:m_iso]
                sc_sub2 = sigma_eff_i[:m_iso]
                # Exact per-sample target-whitened pullback frame W_i = Sigma_tgt^{-1/2}:
                # - On isotropic modes (or uncoalesced transient cells), reduces identically to
                #   dx / sc_sub2 -> zero saddle point & exact v14 quadratic norm+cov geometry.
                # - On genuinely anisotropic isolated ellipses, maps the target ellipse to I_2 so
                #   major and minor axes have unit condition number 1.0 and non-vanishing gradient
                #   down to dx_minor = 0 (eliminating rank-1 pancake collapse & 1/kappa^2 blindness).
                with torch.no_grad():
                    # F3: reuse cached cov_bar_all eigendecomposition directly (cov_eff = cov_bar[idx] * shrink^2 has identical eigenvectors!).
                    assert cov_bar_eig is not None
                    tp_sub = target_p_G[:m_iso]
                    if shrink_i is not None:
                        sh_sq_sub = shrink_i[:m_iso].square()
                        lam1_2 = (cov_bar_eig[0][tp_sub] * sh_sq_sub).clamp_min(1e-24)
                        lam2_2 = (cov_bar_eig[1][tp_sub] * sh_sq_sub).clamp_min(1e-24)
                    else:
                        lam1_2 = cov_bar_eig[0][tp_sub].clamp_min(1e-24)
                        lam2_2 = cov_bar_eig[1][tp_sub].clamp_min(1e-24)
                    c_th2 = cov_bar_eig[2][tp_sub]
                    s_th2 = cov_bar_eig[3][tp_sub]
                    lam2_2_safe = torch.maximum(lam2_2, 1e-4 * lam1_2)
                    is_aniso_i = iso_coal[tp_sub] & ((lam1_2 / lam2_2_safe) > 1.8)
                    iso_var2 = sc_sub2.detach().float().square().clamp_min(1e-24)
                    t_lam1 = torch.where(is_aniso_i, lam1_2, iso_var2)
                    t_lam2 = torch.where(is_aniso_i, lam2_2_safe, iso_var2)
                    inv_s1 = t_lam1.rsqrt().to(fake_flat.dtype)
                    inv_s2 = t_lam2.rsqrt().to(fake_flat.dtype)
                    c_dt2 = torch.where(is_aniso_i, c_th2, c_th2.new_ones(())).to(fake_flat.dtype)
                    s_dt2 = torch.where(is_aniso_i, s_th2, s_th2.new_zeros(())).to(fake_flat.dtype)
                # C6.4 batched [2, m_iso, 2] eigenframe whitening + norm (halves small eager op count on ring16/grid100):
                dx_both = torch.stack((dx_0, dx_p), dim=0)
                dx_w_both = torch.stack(
                    (
                        (c_dt2.unsqueeze(0) * dx_both[:, :, 0] + s_dt2.unsqueeze(0) * dx_both[:, :, 1]) * inv_s1.unsqueeze(0),
                        (-s_dt2.unsqueeze(0) * dx_both[:, :, 0] + c_dt2.unsqueeze(0) * dx_both[:, :, 1]) * inv_s2.unsqueeze(0),
                    ),
                    dim=-1,
                )
                w_n_both = dx_w_both.norm(dim=-1)
                w0_n, wp_n = w_n_both[0], w_n_both[1]
                dx_w0, dx_wp = dx_w_both[0], dx_w_both[1]
                with torch.no_grad():
                    min_w_n = torch.minimum(w0_n.detach(), wp_n.detach())
                    w_iso_sat = (1.0 / min_w_n.clamp_min(0.15)).clamp(1.0, 4.0)
                w_iso_sub = inv_w_i[:m_iso] * w_iso_sat
                sc_ratio2 = (sc_sub2 / sc_med_dt).clamp(0.1, 10.0)
                iso_u1 = (w_iso_sub * ((w0_n - 1.0) * sc_ratio2).square()).mean()
                iso_u2 = (w_iso_sub * ((wp_n - 1.0) * sc_ratio2).square()).mean()
                M_w2 = torch.stack((dx_w0, dx_wp), dim=-1)
                Sigma_w2 = M_w2 @ M_w2.transpose(1, 2)
                eye2 = reg._get_eye2(yr.device, fake_flat.dtype)

                if has_iso_flag:
                    with torch.no_grad():
                        if reg.v_push is not None:
                            assert comp_rep is not None and cid_i is not None and cnt_f is not None
                            vp_diag = dx_0.detach().float().square() + dx_p.detach().float().square()
                            sum_vp = vp_diag.new_zeros((k_proto, dim))
                            sum_vp.index_add_(0, cid_i, vp_diag)
                            cnt_k = cnt_f[comp_rep]
                            hit_k = (cnt_k > 0) & iso_coal
                            mean_vp_k = sum_vp[comp_rep] / cnt_k.clamp_min(1.0).unsqueeze(1)
                            reg.v_push = torch.where(hit_k.unsqueeze(1), 0.88 * reg.v_push + 0.12 * mean_vp_k, reg.v_push)
                        iso_frob_i = (Sigma_w2.detach().float() - eye2.float()).square().sum(dim=(1, 2)).sqrt()
                        cur_frob64 = 0.60 * iso_frob_i.mean().double() + 0.40 * _quantile_1d_fast(iso_frob_i, 0.92).double()
                        reg._iso_err_ema_t = 0.92 * prev_iso_err64 + 0.08 * cur_frob64.clamp_max(5.0)
                    iso_cov2 = (
                        w_iso_sub * ((Sigma_w2 - eye2) * sc_ratio2.view(m_iso, 1, 1)).square().sum(dim=(1, 2))
                    ).mean() * 0.5
                    loss_g_iso = 0.45 * (iso_u1 + iso_u2) + 0.55 * iso_cov2
                else:
                    with torch.no_grad():
                        eps_norm = eps_g.norm(dim=-1).clamp_min(0.25)
                        rel_iso_err = (((fake_det - x_ctr_det).norm(dim=-1) - eff_raw_sig_i * eps_norm) / sigma_cell_med.clamp_min(1e-12)).abs()
                        reg._iso_err_ema_t = 0.94 * prev_iso_err64 + 0.06 * rel_iso_err.mean().clamp_max(5.0).double()
                    cos_sq = ((dx_w0 * dx_wp).sum(dim=-1) / (w0_n * wp_n + 1e-6)).square().mean()
                    loss_g_iso = 0.5 * (iso_u1 + iso_u2) + 0.25 * cos_sq
            else:
                # General (dim, d_z): zero nullspace bias, zero eigh, zero d_z==4 epicycle!
                # Tracks per-component pushforward covariance reg.push_cov[K, D, D] and applies
                # exact Riemannian log-covariance straight-through pullback (sigma_target cancels
                # identically in d/d(dx) -> perfectly conditioned across 10:1 ellipses & 1e-5x scale).
                use_qmc_iso = (
                    dim == 2
                    and x_ctr_all_grad is not None
                    and ledger_assigned is not None
                    and ledger_uniq_reps is not None
                    and ledger_comp_cov is not None
                    and ledger_comp_w is not None
                    and b < len(base_prior.z)
                )
                if use_qmc_iso:
                    assert x_ctr_all_grad is not None and ledger_assigned is not None and ledger_uniq_reps is not None and ledger_comp_cov is not None and ledger_comp_w is not None
                    p_iso = len(base_prior.z)
                    if fake_iso_pre is not None:
                        fake_iso = fake_iso_pre
                    else:
                        c_all_iso = (base_prior.means() if isinstance(base_prior, MoGParticlePrior) else base_prior.z).detach()
                        qmc_rows = torch.arange(p_iso, device=yr.device, dtype=torch.float64) + float(reg.phase) * 997.0
                        reg.phase = (reg.phase + _PHI1) % 1.0
                        eps_iso = (_deterministic_box_muller(qmc_rows, d_z, mu_det.dtype).to(yr.device) * 1.0066)
                        fake_iso = trainer._postprocess(
                            trainer.prior, trainer._generate(trainer.G, c_all_iso + sigma_z * eps_iso, 0.0, noise)
                        ).reshape(p_iso, -1)
                    dx_ker = fake_iso - x_ctr_all_grad
                    iso_target_p = ledger_uniq_reps[ledger_assigned]
                    iso_cid = comp_rep[iso_target_p]
                    iso_cov_eff = ledger_comp_cov[ledger_assigned]
                    m_cf = float(len(ledger_comp_w))
                    iso_inv_w = (1.0 / (m_cf * ledger_comp_w[ledger_assigned]).clamp_min(1e-4)).clamp(0.25, 6.0).to(dx_ker.dtype)
                    n_iso = p_iso
                else:
                    dx_ker = fake_flat - x_ctr_flat
                    iso_target_p = target_p_G
                    iso_cid = cid_i
                    iso_cov_eff = cov_eff_i
                    iso_inv_w = inv_w_i
                    n_iso = b

                with torch.no_grad():
                    assert reg.push_cov is not None and comp_rep is not None and iso_cid is not None
                    dx_det = dx_ker.detach().float()
                    dx_outer = (dx_det.unsqueeze(2) * dx_det.unsqueeze(1)).reshape(n_iso, dim * dim)
                    eye_d_p = reg._get_eye(dim, yr.device, torch.float32)
                    # Exclude particles currently in flight across modes from polluting settled mode push_cov/loss_g_iso.
                    if use_qmc_iso and x_ctr_all_grad is not None and ledger_assigned is not None and ledger_comp_c is not None:
                        d_to_c = (x_ctr_all_grad.detach().float() - ledger_comp_c[ledger_assigned]).norm(dim=-1)
                        in_mode_m = d_to_c <= (3.5 * math.sqrt(float(dim)) * sigma_bar_all[iso_target_p])
                        in_cnt = dx_det.new_zeros((k_proto,))
                        in_cnt.index_add_(0, iso_cid, in_mode_m.float())
                        use_in_mask = in_cnt[iso_cid] >= 2.0
                        iso_valid_w = torch.where(use_in_mask, in_mode_m.float(), dx_det.new_ones((n_iso,)))
                    else:
                        iso_valid_w = dx_det.new_ones((n_iso,))
                    w_col_p = iso_valid_w.unsqueeze(1)
                    x_c_iso = (
                        (x_ctr_all_grad.detach().float() if (use_qmc_iso and x_ctr_all_grad is not None) else x_ctr_det)
                        if dim == 2
                        else None
                    )
                    if x_c_iso is not None:
                        # F3: pack sm_vm center accumulation directly into p_sums (saves 1 cat + zeros + index_add_).
                        p_sums = dx_det.new_zeros((k_proto, 1 + dim + dim * dim + dim))
                        p_sums.index_add_(
                            0,
                            iso_cid,
                            torch.cat((w_col_p, w_col_p * dx_det, w_col_p * dx_outer, w_col_p * x_c_iso), dim=1),
                        )
                    else:
                        p_sums = dx_det.new_zeros((k_proto, 1 + dim + dim * dim))
                        p_sums.index_add_(
                            0,
                            iso_cid,
                            torch.cat((w_col_p, w_col_p * dx_det, w_col_p * dx_outer), dim=1),
                        )
                    cnt_p = p_sums[comp_rep, 0]
                    hit_p = cnt_p > 0.0
                    mean_dx_k = p_sums[comp_rep, 1 : 1 + dim] / cnt_p.clamp_min(1.0).unsqueeze(1)
                    raw_sec_k = p_sums[comp_rep, 1 + dim : 1 + dim + dim * dim].view(k_proto, dim, dim) / cnt_p.clamp_min(1.0).view(k_proto, 1, 1)
                    # Unbiased centered sample covariance when a component has >= 3 samples (eliminates
                    # generator curvature mean-shift bias E[dx]E[dx]^T and finite-sample Bessel bias).
                    bessel_scale = torch.where(cnt_p >= 3.0, cnt_p / (cnt_p - 1.0).clamp_min(1.0), cnt_p.new_ones((k_proto,)))
                    cov_cen_k = bessel_scale.view(k_proto, 1, 1) * (
                        raw_sec_k - mean_dx_k.unsqueeze(2) * mean_dx_k.unsqueeze(1)
                    )
                    mean_outer_k = torch.where((cnt_p >= 3.0).view(k_proto, 1, 1), cov_cen_k, raw_sec_k)
                    mean_outer_k = 0.5 * (mean_outer_k + mean_outer_k.transpose(-2, -1))
                    var_fl_p = (1e-10 * r_macro_safe.square()).clamp_min(1e-24)
                    mean_outer_k = mean_outer_k + var_fl_p * eye_d_p.unsqueeze(0)

                    alpha_base_p = (0.18 * cnt_p / (cnt_p + 2.0)).clamp_max(0.25) if use_qmc_iso else (0.08 * cnt_p / (cnt_p + 0.5)).clamp_max(0.20)
                    tr_push = torch.diagonal(reg.push_cov, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-24)
                    tr_obs = torch.diagonal(mean_outer_k, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-24)
                    ratio_tr = torch.maximum(tr_push / tr_obs, tr_obs / tr_push)
                    shock_p = ((torch.log(ratio_tr.clamp_min(1.0)) - 2.0) / 3.0).clamp(0.0, 1.0)
                    alpha_p = (alpha_base_p + (0.35 - alpha_base_p) * shock_p).view(k_proto, 1, 1)
                    reg.push_cov = torch.where(
                        hit_p.view(k_proto, 1, 1),
                        (1.0 - alpha_p) * reg.push_cov + alpha_p * mean_outer_k,
                        reg.push_cov,
                    )
                    s_bar_all = torch.einsum("ij,jde->ide", w_mat_all, reg.push_cov)
                    s_bar_all = 0.5 * (s_bar_all + s_bar_all.transpose(-2, -1))
                    s_i = s_bar_all[iso_target_p]
                    # Linear scale balancing cancels the 1/sigma_k gradient disparity across
                    # unequal-width modes while preserving exact degree-0 global scale invariance.
                    iso_sc_r = (sigma_bar_all[iso_target_p] / sigma_cell_med.clamp_min(1e-12)).clamp(0.25, 4.0).to(dx_ker.dtype)
                    iso_row_w = iso_inv_w * iso_valid_w.to(dx_ker.dtype) * iso_sc_r

                if dim == 2:
                    with torch.no_grad():
                        # F3: reuse cached cov_bar_all eigendecomposition & packed sm_vm from p_sums (0 trig recompute!).
                        assert cov_bar_eig is not None and x_c_iso is not None
                        if use_qmc_iso or shrink_i is None:
                            lam1 = cov_bar_eig[0][iso_target_p].clamp_min(1e-24)
                            lam2 = cov_bar_eig[1][iso_target_p].clamp_min(1e-24)
                        else:
                            sh_sq_iso = shrink_i.square()
                            lam1 = (cov_bar_eig[0][iso_target_p] * sh_sq_iso).clamp_min(1e-24)
                            lam2 = (cov_bar_eig[1][iso_target_p] * sh_sq_iso).clamp_min(1e-24)
                        c_th = cov_bar_eig[2][iso_target_p]
                        s_th = cov_bar_eig[3][iso_target_p]
                        lam2 = torch.maximum(lam2, 1e-4 * lam1)
                        # Exact Law of Total Covariance: always subtract actual inlier center variance
                        # on near-isotropic multi-particle components (no discontinuous ve_i > 0 cliff).
                        cnt_vm = p_sums[:, 0]
                        mean_vm = p_sums[:, 1 + dim + dim * dim :] / cnt_vm.clamp_min(1.0).unsqueeze(1)
                        dx_vm = x_c_iso - mean_vm[iso_cid]
                        p1_vm = (c_th * dx_vm[:, 0] + s_th * dx_vm[:, 1]).square()
                        p2_vm = (-s_th * dx_vm[:, 0] + c_th * dx_vm[:, 1]).square()
                        sm_v2 = x_c_iso.new_zeros((k_proto, 2))
                        sm_v2.index_add_(0, iso_cid, w_col_p * torch.stack((p1_vm, p2_vm), dim=-1))
                        cnt_v_i = cnt_vm[iso_cid]
                        near_iso_vm = (lam1 / lam2) <= 1.8
                        use_vm = (cnt_v_i >= 4.0) & iso_coal[iso_target_p] & near_iso_vm
                        den_vm = (cnt_v_i - 1.0).clamp_min(1.0)
                        vm1_i = torch.where(use_vm, sm_v2[iso_cid, 0] / den_vm, lam1.new_zeros(()))
                        vm2_i = torch.where(use_vm, sm_v2[iso_cid, 1] / den_vm, lam2.new_zeros(()))
                        lam1 = torch.maximum(0.25 * lam1, 0.995 * lam1 - vm1_i)
                        lam2 = torch.maximum(0.25 * lam2, 0.995 * lam2 - vm2_i)
                        inv_s1 = lam1.rsqrt()
                        inv_s2 = lam2.rsqrt()
                        s00, s01, s11 = s_i[:, 0, 0], s_i[:, 0, 1], s_i[:, 1, 1]
                        # Whiten S_i into target eigenframe: U_i = W_i S_i W_i^T (pass entries directly, 0 stack/slice!)
                        u00 = (c_th * c_th * s00 + 2.0 * c_th * s_th * s01 + s_th * s_th * s11) / lam1
                        u11 = (s_th * s_th * s00 - 2.0 * c_th * s_th * s01 + c_th * c_th * s11) / lam2
                        u01 = (-c_th * s_th * s00 + (c_th * c_th - s_th * s_th) * s01 + c_th * s_th * s11) * (inv_s1 * inv_s2)
                        mu1, mu2, cu, su = _sym_eig2x2_from_entries(u00, u01, u11)
                        lm1 = torch.log(mu1.clamp(1e-3, 1e3)).clamp(-2.5, 2.5)
                        lm2 = torch.log(mu2.clamp(1e-3, 1e3)).clamp(-2.5, 2.5)
                        # Exact Riemannian Newton step: m_eff_j = log(mu_j) / max(mu_j, 0.05)
                        me1 = lm1 / mu1.clamp_min(0.05)
                        me2 = lm2 / mu2.clamp_min(0.05)
                        m00 = (me1 * cu * cu + me2 * su * su).to(dx_ker.dtype)
                        m11 = (me1 * su * su + me2 * cu * cu).to(dx_ker.dtype)
                        m01 = ((me1 - me2) * cu * su).to(dx_ker.dtype)
                        riem_val = (0.5 * (lm1.square() + lm2.square())).to(dx_ker.dtype)
                        riem_i = torch.sqrt(lm1.square() + lm2.square())
                        cur_riem64 = (0.60 * riem_i.mean() + 0.40 * _quantile_1d_fast(riem_i, 0.92)).clamp_max(5.0).double()
                        reg._iso_err_ema_t = 0.94 * prev_iso_err64 + 0.06 * cur_riem64
                        c_dt, s_dt = c_th.to(dx_ker.dtype), s_th.to(dx_ker.dtype)
                        is1_dt, is2_dt = inv_s1.to(dx_ker.dtype), inv_s2.to(dx_ker.dtype)
                    u0 = (c_dt * dx_ker[:, 0] + s_dt * dx_ker[:, 1]) * is1_dt
                    u1 = (-s_dt * dx_ker[:, 0] + c_dt * dx_ker[:, 1]) * is2_dt
                    quad_i = 0.5 * (m00 * u0.square() + 2.0 * m01 * u0 * u1 + m11 * u1.square())
                    loss_g_iso = (iso_row_w * (riem_val + (quad_i - quad_i.detach()))).mean()
                else:
                    # High-D O(d)-equivariant Cholesky-whitened Burg Log-Det pullback (Law 1.1b).
                    def _gen_flat_pb(z_in: torch.Tensor) -> torch.Tensor:
                        return trainer._postprocess(
                            trainer.prior, trainer._generate(trainer.G, z_in, 0.0, noise)
                        ).reshape(len(z_in), -1)

                    pb_phase = float(reg.phase)
                    reg.phase = (reg.phase + _PHI1) % 1.0
                    burg_loss, frob_err_hd = _whitened_burg_pullback_v22(
                        _gen_flat_pb,
                        mu_det,
                        sigma_z,
                        iso_cov_eff,
                        iso_row_w,
                        phase=pb_phase,
                        eps_g=eps_g,
                        dx_det=dx_ker.detach(),
                        comp_id=iso_cid,
                        num_comp=k_proto,
                    )
                    with torch.no_grad():
                        cur_hd64 = (0.60 * frob_err_hd.mean() + 0.40 * _quantile_1d_fast(frob_err_hd, 0.92)).clamp_max(5.0).double()
                        reg._iso_err_ema_t = 0.94 * prev_iso_err64 + 0.06 * cur_hd64
                    loss_g_iso = burg_loss.to(dx_ker.dtype)
    else:
        loss_g_iso = fake_flat.new_zeros(())

    transport = recipe.kinetic_transport_loss(fake_g, real_g) if recipe.kinetic_transport_weight else loss_gan.new_zeros(())
    transport_local = (
        recipe.kinetic_transport_local_loss(fake_g, real_g) if recipe.kinetic_transport_local_weight else loss_gan.new_zeros(())
    )

    with torch.no_grad():
        if has_iso_flag:
            eq_gate64 = ((0.030 - res_ema64) / 0.020).clamp(0.0, 1.0)
            adv_w_dt = (0.038 * (1.0 - eq_gate64) + 0.008 * eq_gate64).to(loss_gan.dtype)
            g_floor64 = 0.022 * (1.0 - eq_gate64) + 0.012 * eq_gate64
            row_floor64 = 0.15 * (1.0 - eq_gate64) + 0.38 * eq_gate64
        else:
            adv_w_dt = 0.15
            g_floor64 = res_ema64.new_full((), 0.04)
            row_floor64 = res_ema64.new_full((), 0.15)

    loss_g = adv_w_dt * loss_gan + float(recipe.t1_pullback_weight) * loss_g_ot + float(recipe.t1_iso_weight) * loss_g_iso
    if base_prior.z.requires_grad and recipe.prior_l2 > 0:
        loss_g = loss_g + recipe.prior_l2 * base_prior.z.square().mean()

    prior_manip_loss = None
    if trainer._prior_penalty:
        raw_rows = base_prior.z if recipe.num_particles <= 1024 else base_prior.z[torch.unique(indices)]
        prior_manip_loss = trainer.prior.regularize(
            raw_rows, sampled_codes=latent, indices=indices, generated=fake_g, logits=fake_logits
        )
        loss_g = loss_g + prior_manip_loss
    if recipe.kinetic_transport_weight:
        loss_g = loss_g + transport
    if recipe.kinetic_transport_local_weight:
        loss_g = loss_g + transport_local

    if rec_d is not None and hasattr(rec_d, "_t1c_disc_gate"):
        rec_d._t1c_disc_gate = 0.0

    trainer.opt_g.zero_grad()
    protected_evaluator = None
    if recipe.constraint_geometry_mode == "strict_progress":
        def protected_evaluator() -> Tuple[torch.Tensor]:
            rec = getattr(trainer.opt_d, "record", None)
            prev_probe = getattr(rec, "_in_protected_probe", False) if rec is not None else False
            if rec is not None:
                rec._in_protected_probe = True
            try:
                generated = trainer._postprocess(
                    trainer.prior, trainer._generate(trainer.G, latent_det if has_sigma else mu_det, sigma_out, noise, rows=indices)
                )
                return (F.softplus(-critic(generated)).mean(),)
            finally:
                if rec is not None:
                    rec._in_protected_probe = prev_probe

    if getattr(trainer.opt_g, "direction_blend", False) and hasattr(trainer.opt_g, "bind_protected_from_grads"):
        loss_g.backward()
        trainer.opt_g.bind_protected_from_grads(exact_single=(trainer._gradient_response is None))
    else:
        constraint_geometry_backward(loss_g, trainer.opt_g, (loss_g,), protected_evaluator=protected_evaluator)
    if (
        base_prior.z.requires_grad
        and base_prior.z.grad is None
        and (
            getattr(trainer.policy, "routed_control", None) is not None
            or getattr(trainer.policy, "row_evidence", None) is not None
        )
    ):
        base_prior.z.grad = torch.zeros_like(base_prior.z)

    trainer.policy.after_generator_backward(loss_gan=loss_gan.detach(), loss_critic=(loss_d - penalty).detach())

    with torch.no_grad():
        if is_point_flag:
            g_scale_t = res_ema64.new_full((), 1.0)
        else:
            iso_err64 = reg._get_ema_t("iso_err_ema", yr.device)
            # Match deadzone and gain to the active covariance metric: single-step 2D Euclidean
            # Frobenius (dim==2, d_z==2) has a ~0.28 finite-difference equilibrium floor, whereas
            # EMA-smoothed Riemannian log-eigenvalue distance converges near zero.
            if dim == 2 and int(mu_det.shape[1]) == 2:
                iso_gate64 = ((iso_err64 - 0.28) / 0.45).clamp(0.0, 1.0)
                iso_gain = 0.20
            elif dim > 2:
                iso_gate64 = ((iso_err64 - 0.15) / 0.30).clamp(0.0, 1.0)
                iso_gain = 1.0
            else:
                iso_gate64 = ((iso_err64 - 0.22) / 0.45).clamp(0.0, 1.0)
                iso_gain = 0.28
            one64 = res_ema64.new_ones(())
            g_scale_norm64 = torch.maximum(
                g_floor64,
                torch.minimum(one64, torch.maximum(res_ema64 / 0.10, iso_gain * iso_gate64)),
            )
            g_scale_t = torch.where(scale_ratio_t < 0.60, one64, g_scale_norm64)

    has_v4_mod = hasattr(trainer.opt_g, "bind_v4_modulation")
    pre_u_rows: Optional[torch.Tensor] = None
    if (
        can_condense_table and base_prior.z.requires_grad and float(recipe.t1_prior_row_lr) > 0.0 and not is_point_flag
        and has_v4_mod and hasattr(trainer.opt_g, "_supports_zerosync_v4_tensors")
        and not trainer.opt_g._supports_zerosync_v4_tensors()
    ):
        cand_rows = getattr(trainer.opt_g, "_sampled_rows", {}).get(base_prior.z)
        if cand_rows is not None and cand_rows.device == indices.device:
            pre_u_rows = cand_rows

    prior_in_opt_g = bool(
        base_prior.z.requires_grad
        and any(p is base_prior.z for grp in trainer.opt_g.param_groups for p in grp["params"])
    )
    prior_step_before = int(trainer.opt_g.state.get(base_prior.z, {}).get("step", 0)) if prior_in_opt_g else 0

    if has_v4_mod:
        trainer.opt_g.bind_v4_modulation(g_scale=g_scale_t, wakeup_boost=wakeup_boost_t, prior_scale=1.0)
        if trainer._gradient_response is not None:
            params = list(trainer.G.parameters())
            gain = trainer._gradient_response.observe([torch.zeros_like(p) if p.grad is None else p.grad for p in params])
            for p, m in zip(params, trainer._gradient_response.packet["means"]):
                p.grad = (m / trainer._gradient_response.packet["weight"]).to(p).clone()
            trainer.opt_g.bind_v4_modulation(g_scale=g_scale_t * gain, wakeup_boost=wakeup_boost_t, prior_scale=1.0)
            trainer.opt_g.step()
            trainer._gradient_response.response["applied_steps"] += 1
        else:
            trainer.opt_g.step()
    else:
        g_scale = float(g_scale_t.item())
        saved_lrs = [grp["lr"] for grp in trainer.opt_g.param_groups]
        for grp in trainer.opt_g.param_groups:
            grp["lr"] = grp["lr"] * g_scale
        try:
            if trainer._gradient_response is not None:
                params = list(trainer.G.parameters())
                gain = trainer._gradient_response.observe([torch.zeros_like(p) if p.grad is None else p.grad for p in params])
                for p, m in zip(params, trainer._gradient_response.packet["means"]):
                    p.grad = (m / trainer._gradient_response.packet["weight"]).to(p).clone()
                for group in trainer.opt_g.param_groups:
                    if group.get("role") == "generator":
                        group["lr"] = group["lr"] * gain
                trainer.opt_g.step()
                trainer._gradient_response.response["applied_steps"] += 1
            else:
                trainer.opt_g.step()
        finally:
            for grp, lr0 in zip(trainer.opt_g.param_groups, saved_lrs):
                grp["lr"] = lr0

    trainer.policy.after_generator_step()

    # --- PART B: Starvation-Free Kantorovich-Laguerre Condensation + Outward Dead-Clamp Rescue ---
    prior_reg_diag = loss_gan.new_zeros(())
    if can_condense_table and base_prior.z.requires_grad and float(recipe.t1_prior_row_lr) > 0.0 and not is_point_flag:
        gen_row_indep = _gen_can_fuse_batch(trainer.G)
        has_dups = False
        is_first: Optional[torch.Tensor] = None
        w_u: Optional[torch.Tensor] = None
        w_col: Optional[torch.Tensor] = None
        n_eff_t: Optional[torch.Tensor] = None
        if full_table_ledger and ledger_assigned is not None:
            u_rows = torch.arange(len(base_prior.z), device=yr.device, dtype=torch.long)
        elif pre_u_rows is not None:
            u_rows = pre_u_rows
        elif gen_row_indep:
            # P4 zero-sync sort+dedup mask (eliminates torch.unique(indices) sync while remaining bit-exact).
            u_rows, _ = torch.sort(indices.to(device=yr.device, dtype=torch.long))
            n_u_raw = len(u_rows)
            is_first = torch.ones(n_u_raw, device=u_rows.device, dtype=torch.bool)
            if n_u_raw > 1:
                is_first[1:] = u_rows[1:] != u_rows[:-1]
            w_u = is_first.float()
            w_col = w_u.unsqueeze(1)
            n_eff_t = is_first.sum().clamp_min(1).float()
            has_dups = True
        else:
            u_rows = torch.unique(indices)
        g_flags = [p.requires_grad for p in trainer.G.parameters()]
        try:
            for p in trainer.G.parameters():
                p.requires_grad_(False)

            n_u = len(u_rows)
            n_eff = float(n_u)
            c_u = (base_prior.means() if isinstance(base_prior, MoGParticlePrior) else base_prior.z)[u_rows]
            x_u = trainer._postprocess(trainer.prior, trainer._generate(trainer.G, c_u, 0.0, noise)).reshape(n_u, -1)

            with torch.no_grad():
                xu_det = x_u.detach().float()
                if use_ledger and ledger_assigned is not None and ledger_uniq_reps is not None and ledger_comp_c is not None and ledger_comp_sig is not None:
                    u_dev = u_rows.to(device=yr.device, dtype=torch.long)
                    u_comp = ledger_assigned[u_dev]
                    k_star = ledger_uniq_reps[u_comp]
                    c_bar_u = ledger_comp_c[u_comp]
                    sc_u = ledger_comp_sig[u_comp].to(x_u.dtype)
                    psi_gate64 = (
                        ledger_unsettled_t
                        if ledger_unsettled_t is not None
                        else res_ema64.new_zeros(())
                    )
                else:
                    psi_eff = w_mat_all @ reg.psi
                    d2_up = torch.cdist(xu_det, c_bar_all, p=2.0).square()
                    k_star = (d2_up - psi_eff.unsqueeze(0)).argmin(dim=1)

                    if has_dups:
                        assert w_col is not None and n_eff_t is not None
                        w_hard_u = (w_mat_all[k_star] * w_col).sum(dim=0) / n_eff_t
                    else:
                        w_hard_u = w_mat_all[k_star].mean(dim=0)
                    reg.w_fake_ema = 0.88 * reg.w_fake_ema + 0.12 * w_hard_u
                    reg.w_fake_ema = reg.w_fake_ema / reg.w_fake_ema.sum().clamp_min(1e-12)
                    w_feedback = 0.35 * w_hard_u + 0.65 * reg.w_fake_ema

                    k_float = float(k_proto)
                    tv_now64 = 0.5 * (reg.proto_w - reg.w_fake_ema).abs().sum().double()
                    if has_dups:
                        assert n_eff_t is not None
                        tv_floor64 = 0.35 * torch.sqrt(k_float / (n_eff_t.double() * 8.0).clamp_min(1.0))
                        tv_gate64 = ((tv_now64 - tv_floor64) / tv_floor64.clamp_min(0.08)).clamp(0.0, 1.0)
                    else:
                        tv_floor = 0.35 * math.sqrt(k_float / max(n_eff * 8.0, 1.0))
                        tv_gate64 = ((tv_now64 - tv_floor) / max(0.08, tv_floor)).clamp(0.0, 1.0)

                    # Component-level starvation override: never freeze psi_gate while any mode/atom
                    # expecting >= 0.75 particles is starved below 65% of its target mass.
                    comp_mask = (w_mat_all > 0.0).float()
                    comp_w = comp_mask @ reg.proto_w
                    comp_wf = comp_mask @ reg.w_fake_ema
                    starv_rel = F.relu(comp_w - comp_wf) / comp_w.clamp_min(1e-6)
                    starv_elig = (comp_w * float(len(base_prior.z))) >= 0.75
                    max_starv64 = torch.where(starv_elig, starv_rel, starv_rel.new_zeros(())).amax().double()
                    starv_gate64 = ((max_starv64 - 0.35) / 0.35).clamp(0.0, 1.0)
                    psi_gate64 = torch.maximum(tv_gate64, starv_gate64)

                    eta_scale = min(3.0, max(0.35, float(recipe.t1_laguerre_lr) * k_float))
                    r_mac_sq64 = r_macro_safe.square().double()
                    eta_psi64 = ((psi_gate64 * eta_scale) * float(dim)) * r_mac_sq64
                    psi_next = reg.psi * (1.0 - 0.008 * psi_gate64).float()
                    psi_next = torch.addcmul(psi_next, reg.proto_w - w_feedback, eta_psi64.float())
                    psi_next = w_mat_all @ psi_next
                    psi_next = psi_next - psi_next.mean()
                    psi_cap_t = (2.5 * float(dim) * r_mac_sq64).clamp_min(1e-12).float()
                    psi_clamped = torch.clamp(psi_next, -psi_cap_t, psi_cap_t)
                    reg.psi = psi_clamped - psi_clamped.mean()

                    c_bar_u = c_bar_all[k_star]
                    sc_u = sigma_bar_all[k_star].to(x_u.dtype)

                if v_mu_star_all is not None:
                    assert comp_rep is not None
                    coal_u = iso_coal[k_star]
                    xi_u = _deterministic_box_muller(u_rows, dim, torch.float32).to(yr.device)
                    cid_u = comp_rep[k_star]
                    if has_dups:
                        assert w_col is not None
                        packed_u = torch.cat((w_col, xi_u * w_col), dim=1)
                    else:
                        packed_u = torch.cat((xi_u.new_ones((n_u, 1)), xi_u), dim=1)
                    sums_u = xi_u.new_zeros((k_proto, 1 + dim))
                    sums_u.index_add_(0, cid_u, packed_u)
                    cnt_u, xi_u_sum = sums_u[:, 0], sums_u[:, 1:]
                    xi_u_mean = torch.where(cnt_u.unsqueeze(1) >= 2.0, xi_u_sum / cnt_u.clamp_min(1.0).unsqueeze(1), torch.zeros_like(xi_u_sum))
                    c_conc_u = c_bar_u + v_mu_star_all[k_star].sqrt() * (xi_u - xi_u_mean[cid_u])
                    c_target = torch.where(coal_u.unsqueeze(1), c_conc_u, c_bar_u).to(x_u.dtype)
                elif v_mu_eig_cand is not None and any_v_mu_star_flag:
                    if full_table_ledger and cached_full_table_c_target is not None:
                        # F3 bit-exact reuse of Part A full-table dispersion targets (-105 ops/st):
                        c_target = cached_full_table_c_target.to(x_u.dtype)
                    else:
                        assert comp_rep is not None
                        coal_u = iso_coal[k_star]
                        xi_u = _deterministic_box_muller(u_rows, dim, torch.float32).to(yr.device)
                        cid_u = comp_rep[k_star]
                        if has_dups:
                            assert w_col is not None
                            packed_u = torch.cat((w_col, xi_u * w_col), dim=1)
                        else:
                            packed_u = torch.cat((xi_u.new_ones((n_u, 1)), xi_u), dim=1)
                        sums_u = xi_u.new_zeros((k_proto, 1 + dim))
                        sums_u.index_add_(0, cid_u, packed_u)
                        cnt_u, xi_u_sum = sums_u[:, 0], sums_u[:, 1:]
                        xi_u_mean = torch.where(
                            cnt_u.unsqueeze(1) >= 2.0,
                            xi_u_sum / cnt_u.clamp_min(1.0).unsqueeze(1),
                            torch.zeros_like(xi_u_sum),
                        )
                        xi_uc = xi_u - xi_u_mean[cid_u]
                        xi_urad = xi_uc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        xi_uc = xi_uc * (torch.minimum(xi_urad, xi_urad.new_full((), 1.85)) / xi_urad)
                        # F3 fused single index_add_ for mean2 + var2:
                        pk_u2v = torch.cat(
                            (xi_uc * w_col, xi_uc.square() * w_col) if has_dups else (xi_uc, xi_uc.square()),
                            dim=1,
                        )
                        sm_u2v = xi_uc.new_zeros((k_proto, 2 * dim))
                        sm_u2v.index_add_(0, cid_u, pk_u2v)
                        sums_u2, sums_ux2 = sm_u2v[:, :dim], sm_u2v[:, dim:]
                        xi_um2 = torch.where(
                            cnt_u.unsqueeze(1) >= 2.0,
                            sums_u2 / cnt_u.clamp_min(1.0).unsqueeze(1),
                            torch.zeros_like(sums_u2),
                        )
                        xi_uc = xi_uc - xi_um2[cid_u]
                        sums_uvar = (sums_ux2 - cnt_u.unsqueeze(1) * xi_um2.square()).clamp_min(0.0)
                        xi_ustd = (sums_uvar / (cnt_u - 1.0).clamp_min(1.0).unsqueeze(1)).clamp_min(1e-4).sqrt()
                        xi_uc = torch.where(cnt_u[cid_u].unsqueeze(1) >= 6.0, xi_uc / xi_ustd[cid_u], xi_uc)
                        ve_u = v_mu_eig_cand[k_star]
                        s1_u, s2_u = ve_u[:, 0].sqrt(), ve_u[:, 1].sqrt()
                        ct_u, st_u = ve_u[:, 2], ve_u[:, 3]
                        off_u = torch.stack(
                            (
                                s1_u * xi_uc[:, 0] * ct_u - s2_u * xi_uc[:, 1] * st_u,
                                s1_u * xi_uc[:, 0] * st_u + s2_u * xi_uc[:, 1] * ct_u,
                            ),
                            dim=-1,
                        )
                        disp_ok_u = coal_u & (cnt_u[cid_u] >= 6.0) & (torch.maximum(ve_u[:, 0], ve_u[:, 1]) > 0.0) & scale_ge_065_t
                        c_target = torch.where(disp_ok_u.unsqueeze(1), c_bar_u + off_u, c_bar_u).to(x_u.dtype)
                else:
                    c_target = c_bar_u.to(x_u.dtype)
                row_settle64 = torch.maximum(
                    row_floor64,
                    torch.minimum(res_ema64.new_full((), 1.0), torch.maximum(res_ema64 / 0.10, psi_gate64)),
                )

            sq_u = (x_u - c_target).square().sum(dim=-1)
            per_u_cond = (torch.sqrt((0.4 * sc_u).square() + sq_u) - 0.4 * sc_u) / cond_scale_dt.to(x_u.dtype)
            if has_dups:
                assert w_u is not None and n_eff_t is not None
                loss_mu_condense = (per_u_cond * w_u.to(x_u.dtype)).sum() / n_eff_t.to(x_u.dtype)
            else:
                loss_mu_condense = per_u_cond.mean()

            mu_raw_u = base_prior.z[u_rows]
            if has_sigma and n_u >= 2:
                iso_tgt_dt = reg._get_ema_t("iso_ema", yr.device).to(mu_raw_u.dtype)
                if has_dups:
                    assert w_col is not None and n_eff_t is not None
                    w_mu = w_col.to(mu_raw_u.dtype)
                    n_eff_mu = n_eff_t.to(mu_raw_u.dtype)
                    mu_mean_u = (mu_raw_u * w_mu).sum(dim=0, keepdim=True) / n_eff_mu
                    mu_c = mu_raw_u - mu_mean_u
                    if dim > 2:
                        mu_rms = ((mu_c.square() * w_mu).sum() / (n_eff_mu * float(mu_c.shape[1])) + 1e-6).sqrt()
                        loss_mu_iso_raw = F.relu(iso_tgt_dt - mu_rms).square()
                    else:
                        mu_std = ((mu_c.square() * w_mu).sum(dim=0) / n_eff_mu + 1e-6).sqrt()
                        loss_mu_iso_raw = F.relu(iso_tgt_dt - mu_std).square().mean()
                    loss_mu_iso = torch.where(n_eff_t >= 2.0, loss_mu_iso_raw, x_u.new_zeros(()))
                else:
                    mu_c = mu_raw_u - mu_raw_u.mean(dim=0, keepdim=True)
                    if dim > 2:
                        # O(d_z)-invariant total RMS spread: K < d_z isolated modes span at most a
                        # (K-1)-dim subspace, so coordinate-wise std >= iso_ema cannot hold without
                        # un-condensing wide modes and fighting full-rank pullback isometry.
                        mu_rms = (mu_c.square().mean() + 1e-6).sqrt()
                        loss_mu_iso = F.relu(iso_tgt_dt - mu_rms).square()
                    else:
                        mu_std = (mu_c.square().mean(dim=0) + 1e-6).sqrt()
                        loss_mu_iso = F.relu(iso_tgt_dt - mu_std).square().mean()
            else:
                loss_mu_iso = x_u.new_zeros(())

            loss_mu_total = loss_mu_condense + 0.15 * loss_mu_iso
            prior_reg_diag = loss_mu_total.detach()

            if base_prior.z.grad is not None:
                base_prior.z.grad.zero_()
            loss_mu_total.backward()

            if not reg.rows_initialized or reg.row_m is None or reg.row_m.shape != base_prior.z.shape:
                reg.row_m = torch.zeros(base_prior.z.shape, device=base_prior.z.device, dtype=torch.float32)
                reg.row_v = torch.zeros((len(base_prior.z), 1), device=base_prior.z.device, dtype=torch.float32)
                reg.row_n = torch.zeros((len(base_prior.z), 1), device=base_prior.z.device, dtype=torch.float32)
                reg.rows_initialized = True
            elif reg.row_m.dtype != torch.float32 or reg.row_v.dtype != torch.float32 or reg.row_n.dtype != torch.float32:
                reg.row_m = reg.row_m.float()
                reg.row_v = reg.row_v.float()
                reg.row_n = reg.row_n.float()

            with torch.no_grad():
                if has_dups:
                    assert is_first is not None and w_col is not None and n_eff_t is not None
                    g_rows = (base_prior.z.grad[u_rows] * n_eff_t.to(base_prior.z.grad.dtype)).clone()
                else:
                    g_rows = (base_prior.z.grad[u_rows] * n_eff).clone()
                base_prior.z.grad.zero_()
                dist_u = sq_u.detach().float().sqrt()
                part_scale = (dist_u.to(sq_u.dtype).unsqueeze(1) / (1.5 * sc_u.unsqueeze(1))).clamp(0.02, 1.2)

                raw_far_1d = dist_u > (2.8 * math.sqrt(float(dim)) * sc_u.float())
                if has_dups:
                    assert is_first is not None
                    far_mask_1d = is_first & raw_far_1d
                    in_mask_1d = is_first & (~raw_far_1d)
                else:
                    far_mask_1d = raw_far_1d
                    in_mask_1d = ~raw_far_1d

                d_z_u = int(c_u.shape[1])
                if d_z_u <= 8 and can_fuse_g and (n_u * d_z_u) <= 8192:
                    # P5 zero-sync branchless dead-clamp rescue (4 -> 0 syncs, eliminates torch.quantile).
                    c_probe = c_u.detach()
                    x_probe = xu_det
                    eps_fd = 1e-2 if c_probe.dtype == torch.bfloat16 else 1e-3
                    out_sgn = torch.where(c_probe >= 0.0, 1.0, -1.0)
                    eye_z = reg._get_eye(d_z_u, c_u.device, torch.float32)
                    c_pert = (
                        c_probe.float().unsqueeze(1) + (eps_fd * out_sgn).unsqueeze(2) * eye_z.unsqueeze(0)
                    ).reshape(-1, d_z_u).to(dtype=c_probe.dtype)
                    if _should_use_fp32_part_b_fd(trainer, c_probe):
                        out_both = _generate_part_b_fp32(trainer, torch.cat((c_probe, c_pert), dim=0), noise)
                        x_probe_fd = out_both[:n_u].reshape(n_u, dim)
                        x_pert = out_both[n_u:].reshape(n_u, d_z_u, dim)
                    else:
                        x_probe_fd = x_probe
                        x_pert = (
                            trainer._postprocess(trainer.prior, trainer._generate(trainer.G, c_pert, 0.0, noise))
                            .float()
                            .reshape(n_u, d_z_u, dim)
                        )
                    col_sens = (x_pert - x_probe_fd.unsqueeze(1)).norm(dim=-1) / eps_fd

                    k_in = min(64, n_u)
                    idx_u = torch.arange(n_u, device=c_u.device, dtype=torch.long)
                    n_in = in_mask_1d.sum()
                    use_in_ord = n_in >= 4
                    if has_dups:
                        # F3 single keyed sort replacing 2 full sorts on n_u:
                        assert is_first is not None
                        key_in = torch.where(
                            in_mask_1d,
                            idx_u,
                            torch.where(is_first, idx_u + n_u, idx_u.new_full((), 2 * n_u)),
                        )
                        ks = key_in.sort().values[:k_in]
                        in_valid = torch.where(use_in_ord, ks < n_u, ks < (2 * n_u))
                        in_sel = torch.where(ks < n_u, ks, (ks - n_u).clamp(0, n_u - 1))
                    else:
                        in_ord = torch.where(in_mask_1d, idx_u, idx_u.new_full((), n_u)).sort().values[:k_in]
                        in_sel = torch.where(use_in_ord, in_ord.clamp_max(n_u - 1), idx_u[:k_in])
                        in_valid = torch.where(use_in_ord, in_ord < n_u, torch.ones(k_in, device=c_u.device, dtype=torch.bool))
                    n_in_eff = in_valid.sum().clamp_min(1)
                    sens_in = torch.where(
                        in_valid.unsqueeze(1),
                        col_sens[in_sel],
                        col_sens.new_full((), float("inf")),
                    ).sort(dim=0).values
                    lo_idx = ((n_in_eff - 1) // 2).clamp(0, k_in - 1)
                    hi_idx = (n_in_eff // 2).clamp(0, k_in - 1)
                    # Zero-sync GPU median via 1D index_select (eliminates 2 CUDA scalar-index syncs/step):
                    # Exact degree-0 scale-invariant raw reference guard prevents 0.0 < 0.04 * 1e-12 false positives.
                    s_ref_raw = sens_in.index_select(0, torch.stack((lo_idx, hi_idx))).mean(dim=0, keepdim=True)
                    dead_all = far_mask_1d.unsqueeze(1) & (s_ref_raw > 0.0) & (col_sens < (0.04 * s_ref_raw))
                    mu_ref = (
                        c_u[in_sel].detach() * in_valid.unsqueeze(1).to(c_u.dtype)
                    ).sum(dim=0, keepdim=True) / n_in_eff.to(c_u.dtype)
                    z_all = mu_raw_u.detach()
                    g_mag = torch.maximum(
                        g_rows.float().norm(dim=-1, keepdim=True),
                        torch.ones_like(z_all[:, :1], dtype=torch.float32),
                    )
                    inward_grad = (torch.sign(z_all - mu_ref).float() * g_mag).to(g_rows.dtype)
                    g_rows = torch.where(dead_all, inward_grad, g_rows)
                    part_scale = torch.where(
                        dead_all.any(dim=1).unsqueeze(1),
                        torch.ones_like(part_scale),
                        part_scale,
                    )
                elif d_z_u <= 8 and bool(far_mask_1d.any()):
                    far_idx = torch.nonzero(far_mask_1d, as_tuple=False).squeeze(-1)
                    k_in = min(64, n_u)
                    idx_u = torch.arange(n_u, device=c_u.device, dtype=torch.long)
                    n_in = in_mask_1d.sum()
                    use_in_ord = n_in >= 4
                    if has_dups:
                        assert is_first is not None
                        key_in = torch.where(
                            in_mask_1d,
                            idx_u,
                            torch.where(is_first, idx_u + n_u, idx_u.new_full((), 2 * n_u)),
                        )
                        ks = key_in.sort().values[:k_in]
                        in_valid = torch.where(use_in_ord, ks < n_u, ks < (2 * n_u))
                        in_sel = torch.where(ks < n_u, ks, (ks - n_u).clamp(0, n_u - 1))
                    else:
                        in_ord = torch.where(in_mask_1d, idx_u, idx_u.new_full((), n_u)).sort().values[:k_in]
                        in_sel = torch.where(use_in_ord, in_ord.clamp_max(n_u - 1), idx_u[:k_in])
                        in_valid = torch.where(use_in_ord, in_ord < n_u, torch.ones(k_in, device=c_u.device, dtype=torch.bool))
                    n_in_eff = in_valid.sum().clamp_min(1)
                    probe_idx = torch.cat([far_idx, in_sel], dim=0)
                    n_probe = int(probe_idx.shape[0])
                    c_probe = c_u[probe_idx].detach()
                    x_probe = xu_det[probe_idx]
                    eps_fd = 1e-2 if c_probe.dtype == torch.bfloat16 else 1e-3
                    out_sgn = torch.where(c_probe >= 0.0, 1.0, -1.0)
                    eye_z = reg._get_eye(d_z_u, c_u.device, torch.float32)
                    c_pert = (
                        c_probe.float().unsqueeze(1) + (eps_fd * out_sgn).unsqueeze(2) * eye_z.unsqueeze(0)
                    ).reshape(-1, d_z_u).to(dtype=c_probe.dtype)
                    if _should_use_fp32_part_b_fd(trainer, c_probe):
                        out_both = _generate_part_b_fp32(trainer, torch.cat((c_probe, c_pert), dim=0), noise)
                        x_probe_fd = out_both[:n_probe].reshape(n_probe, dim)
                        x_pert = out_both[n_probe:].reshape(n_probe, d_z_u, dim)
                    else:
                        x_probe_fd = x_probe
                        x_pert = (
                            trainer._postprocess(trainer.prior, trainer._generate(trainer.G, c_pert, 0.0, noise))
                            .float()
                            .reshape(n_probe, d_z_u, dim)
                        )
                    col_sens = (x_pert - x_probe_fd.unsqueeze(1)).norm(dim=-1) / eps_fd
                    sens_in = torch.where(
                        in_valid.unsqueeze(1),
                        col_sens[len(far_idx) :],
                        col_sens.new_full((), float("inf")),
                    ).sort(dim=0).values
                    lo_idx = ((n_in_eff - 1) // 2).clamp(0, k_in - 1)
                    hi_idx = (n_in_eff // 2).clamp(0, k_in - 1)
                    # Zero-sync GPU median via 1D index_select (eliminates 2 CUDA scalar-index syncs/step):
                    s_ref_raw = sens_in.index_select(0, torch.stack((lo_idx, hi_idx))).mean(dim=0, keepdim=True)
                    dead_far = (s_ref_raw > 0.0) & (col_sens[: len(far_idx)] < (0.04 * s_ref_raw))
                    mu_ref = (
                        c_u[in_sel].detach() * in_valid.unsqueeze(1).to(c_u.dtype)
                    ).sum(dim=0, keepdim=True) / n_in_eff.to(c_u.dtype)
                    z_far = mu_raw_u[far_idx].detach()
                    gu_far = g_rows[far_idx]
                    g_mag = torch.maximum(gu_far.float().norm(dim=-1, keepdim=True), torch.ones_like(z_far[:, :1], dtype=torch.float32))
                    inward_grad = (torch.sign(z_far - mu_ref).float() * g_mag).to(g_rows.dtype)
                    g_rows[far_idx] = torch.where(dead_far, inward_grad, gu_far)
                    part_scale[far_idx] = torch.where(dead_far.any(dim=1).unsqueeze(1), torch.ones_like(part_scale[far_idx]), part_scale[far_idx])

                g_rows_f = g_rows.float()
                prev_m = reg.row_m[u_rows]
                prev_v = reg.row_v[u_rows]
                prev_n = reg.row_n[u_rows]
                m = prev_m * 0.80 + 0.20 * g_rows_f
                v = prev_v * 0.80 + 0.20 * g_rows_f.square().sum(dim=-1, keepdim=True)
                n = prev_n + 1.0
                if has_dups:
                    assert w_col is not None
                    reg.row_m.index_add_(0, u_rows, (m - prev_m) * w_col)
                    reg.row_v.index_add_(0, u_rows, (v - prev_v) * w_col)
                    reg.row_n.index_add_(0, u_rows, (n - prev_n) * w_col)
                else:
                    reg.row_m[u_rows] = m
                    reg.row_v[u_rows] = v
                    reg.row_n[u_rows] = n
                bc = 1.0 - (0.80 ** n)
                step_vec = (m / bc) / ((v / bc).sqrt() + 1e-8)
                row_alpha = (-float(recipe.t1_prior_row_lr)) * row_settle64.float()
                row_delta_f = (step_vec * part_scale.float()) * row_alpha
                if has_dups:
                    assert w_col is not None
                    row_delta_f = row_delta_f * w_col
                row_delta = row_delta_f.to(base_prior.z.dtype)
                base_prior.z.index_add_(0, u_rows, row_delta, alpha=1.0)
        finally:
            for p, flag in zip(trainer.G.parameters(), g_flags):
                p.requires_grad_(flag)

    # Record exact prior optimizer update clock when Part B owns the prior update without running a 0-grad opt_g pass
    # (preserves 0 wasted ATen ops & 0 tensor state in opt_g.state[prior.z] while satisfying Forge views.py:670-671!).
    if prior_in_opt_g and int(trainer.opt_g.state.get(base_prior.z, {}).get("step", 0)) == prior_step_before:
        trainer.opt_g.state[base_prior.z]["step"] = prior_step_before + 1

    return loss_g, loss_gan, prior_reg_diag, prior_manip_loss, transport, transport_local


__all__ = [
    "UnifiedV22PriorRegularizer",
    "_compute_pythagorean_smoothed_cells_v22",
    "_sym_eig2x2_exact",
    "should_use_unified_v22_pullback",
    "unified_v22_pullback_step",
]
