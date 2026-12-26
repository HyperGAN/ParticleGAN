"""Upstream Conditional & Atomic Primitives for Unified-v22 Pure-Adversarial Training.

Implements four general, pure-PyTorch, zero-norm, zero-softmax, zero-`eigh`/`svd`/`pinv`,
`fwAD`-exact primitives proven in Round-6 adversarial sequence & conditional modeling:

1. **Convex Paired Real-Mismatched PMI Contrast** for conditional critics:
   - ``(1 - mis_w) * d_adv + mis_w * d_mis`` guarded by a strictly 1D ``diff_mask`` for
     Dirac batches so identical targets never corrupt contrast, paired with mixed
     ``pen_neg`` inside ``fwAD`` critic penalties (e.g. ``UnifiedV22CriticPenalty``).
2. **Joint-Fiber Unconditional Laguerre Critic** on ``[alpha * c_proj, x_iso]`` with
   ``K >= 2`` draws per context:
   - Requires only ONE real ``(c_i, x_i)`` per context; preserves multimodal conditional
     branching while staying deterministic on 1-to-1 recall and Dirac-safe.
   - Exposes a 1-arg unconditional ``forward(x_joint)`` unlocking ``UnifiedV22GANLoss``'s
     GPU-native Born-Infeld + Persistent Laguerre Chart Atlas without continuous-context
     bypass, paired with a zero-`eigh` Step-0 PCA fiber projector, zero-`eigh` bounded
     ZCA whitener, and checkpointable real-pair FIFO ring.
3. **Step-0 Empirical Zipf-vs-Hapax Support Rebalancing**:
   - Computes ``unif_frac = min(0.50, 4 * skew * rel^2)`` strictly from empirical training
     support so atomic manifold critics neither overfit Zipf heavy heads nor distort
     hapax-heavy streams, with full deterministic ``state_dict`` / ``load_state_dict``.
4. **EMA Critic Tracking (``EMA-D``) + Shift-Invariant Zero-Softmax ``topk(s_m)`` +
   Lower-Median Median-Gap Gumbel-Max Best-of-K Selection**:
   - Eliminates greedy ``argmax_K D`` mode collapse on multimodal tasks while automatically
     collapsing to ``tau -> 0`` exact greedy selection on deterministic / Dirac tasks.
   - Strictly zero softmax/norm layers anywhere, full ``state_dict`` / ``load_state_dict``
     for ``EMA-D``, and explicit ``torch.Generator`` RNG isolation for Gumbel noise.

All primitives obey strict pure-adversarial invariants: 0 CE/KL/MSE/L1 losses, 0 norm or
softmax layers, ``_fwad_path_is_attn_free = True``, ``< 1e-10`` fp64 ``fwAD`` parity, and
0 ``autograd.grad`` / ``svd`` / ``eigh`` / ``pinv`` calls.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bank import zero_eigh_symmetric

_PHI1: float = 0.6180339887498949
_PHI2: float = 0.7548776662466927
_ROUND_ROBIN_CACHE: Dict[Tuple[int, str], List[Tuple[torch.Tensor, torch.Tensor]]] = {}


# ---------------------------------------------------------------------------
# Zero-eigh / Zero-svd Deterministic Linear Algebra Helpers
# ---------------------------------------------------------------------------


def _get_round_robin_pairs(d: int, device: torch.device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Cached disjoint round-robin Jacobi pair schedule for dimension ``d >= 3``."""
    key = (int(d), str(device))
    cached = _ROUND_ROBIN_CACHE.get(key)
    if cached is not None:
        return cached
    m = d if (d % 2 == 0) else (d + 1)
    ring = list(range(m))
    rounds: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(m - 1):
        ps: List[int] = []
        qs: List[int] = []
        for k in range(m // 2):
            a = ring[k]
            b = ring[m - 1 - k]
            if a < d and b < d:
                if a < b:
                    ps.append(a)
                    qs.append(b)
                else:
                    ps.append(b)
                    qs.append(a)
        rounds.append(
            (
                torch.tensor(ps, dtype=torch.long, device=device),
                torch.tensor(qs, dtype=torch.long, device=device),
            )
        )
        ring = [ring[0], ring[-1]] + ring[1:-1]
    if len(_ROUND_ROBIN_CACHE) < 64:
        _ROUND_ROBIN_CACHE[key] = rounds
    return rounds


@torch.no_grad()
def _canonicalize_eigvec_signs(vecs: torch.Tensor) -> torch.Tensor:
    """Make eigenvector column signs deterministic (first entry with ``|v_i| > 1e-6`` positive)."""
    if vecs.numel() == 0:
        return vecs
    k = int(vecs.shape[1])
    out = vecs.clone()
    abs_v = out.abs()
    mask = abs_v > 1e-6
    has_any = mask.any(dim=0)
    first_idx = mask.to(dtype=torch.long).argmax(dim=0)
    cols = torch.arange(k, device=out.device, dtype=torch.long)
    pivot = out[first_idx, cols]
    neg = has_any & (pivot < 0.0)
    if bool(neg.any()):
        out[:, neg] = -out[:, neg]
    return out


@torch.no_grad()
def _parallel_jacobi_sym_decomp(
    mat: torch.Tensor,
    *,
    max_sweeps: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic zero-`eigh` parallel round-robin Jacobi symmetric eigendecomposition in fp64.

    Returns ascending ``(eigvals, eigvecs)`` with ``< 1e-14`` fp64 reconstruction accuracy and
    canonical eigenvector signs across CPU and CUDA.
    """
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D symmetric matrix, got shape {tuple(mat.shape)}")
    d = int(mat.shape[0])
    if d == 0:
        empty_v = torch.empty((0,), dtype=torch.float64, device=mat.device)
        empty_m = torch.empty((0, 0), dtype=torch.float64, device=mat.device)
        return empty_v, empty_m
    sym = 0.5 * (mat.to(dtype=torch.float64) + mat.to(dtype=torch.float64).T)
    if d <= 2:
        vals, vecs = zero_eigh_symmetric(sym)
        return vals.to(dtype=torch.float64), _canonicalize_eigvec_signs(vecs.to(dtype=torch.float64))

    a_mat = sym.clone()
    v_mat = torch.eye(d, dtype=torch.float64, device=a_mat.device)
    rounds = _get_round_robin_pairs(d, a_mat.device)

    for _ in range(int(max_sweeps)):
        any_rot = False
        for p_idx, q_idx in rounds:
            apq = a_mat[p_idx, q_idx]
            app = a_mat[p_idx, p_idx]
            aqq = a_mat[q_idx, q_idx]
            tol = 1e-15 * (app.abs() + aqq.abs() + 1e-30)
            active = apq.abs() > tol
            if not bool(active.any()):
                continue
            any_rot = True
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

            # Row rotation: B = J^T A (all p_idx, q_idx are pairwise disjoint)
            row_p = a_mat[p_idx, :].clone()
            row_q = a_mat[q_idx, :].clone()
            c_row = c_val.unsqueeze(1)
            s_row = s_val.unsqueeze(1)
            a_mat[p_idx, :] = c_row * row_p - s_row * row_q
            a_mat[q_idx, :] = s_row * row_p + c_row * row_q

            # Column rotation: A' = B J
            col_p = a_mat[:, p_idx].clone()
            col_q = a_mat[:, q_idx].clone()
            c_col = c_val.unsqueeze(0)
            s_col = s_val.unsqueeze(0)
            a_mat[:, p_idx] = c_col * col_p - s_col * col_q
            a_mat[:, q_idx] = s_col * col_p + c_col * col_q

            a_mat[p_idx, q_idx] = torch.where(active, torch.zeros_like(apq), a_mat[p_idx, q_idx])
            a_mat[q_idx, p_idx] = a_mat[p_idx, q_idx]

            # Accumulate eigenvectors: V <- V J
            vp = v_mat[:, p_idx].clone()
            vq = v_mat[:, q_idx].clone()
            v_mat[:, p_idx] = c_col * vp - s_col * vq
            v_mat[:, q_idx] = s_col * vp + c_col * vq

        a_mat = 0.5 * (a_mat + a_mat.T)
        diag = torch.diagonal(a_mat)
        off_abs_max = (a_mat - torch.diag(diag)).abs().amax()
        diag_abs_max = diag.abs().amax()
        if (not any_rot) or float(off_abs_max.item()) <= 1e-14 * (float(diag_abs_max.item()) + 1e-30):
            break

    vals_unsorted = torch.diagonal(a_mat)
    order = torch.argsort(vals_unsorted)
    vals_sorted = vals_unsorted.index_select(0, order)
    vecs_sorted = _canonicalize_eigvec_signs(v_mat.index_select(1, order))
    return vals_sorted, vecs_sorted


@torch.no_grad()
def _fit_top_k_pca_zero_eigh(
    x_cent: torch.Tensor,
    k: int,
    *,
    max_subspace_iters: int = 28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract top-``k`` descending sample-variance PCA ``(var_vals, components)`` with 0 ``eigh``/``svd``.

    - ``x_cent``: centered data ``[N, D]`` in float64.
    - Returns ``var_vals`` ``[k_out]`` (descending) and ``components`` ``[D, k_out]`` (orthonormal columns).
    """
    n, d = int(x_cent.shape[0]), int(x_cent.shape[1])
    k_eff = min(int(k), n, d)
    if k_eff <= 0 or n < 2:
        return (
            torch.zeros((0,), dtype=torch.float64, device=x_cent.device),
            torch.zeros((d, 0), dtype=torch.float64, device=x_cent.device),
        )
    denom = float(max(1, n - 1))

    if d <= 64:
        cov = (x_cent.T @ x_cent) / denom
        vals, vecs = _parallel_jacobi_sym_decomp(cov)
        vals_desc = vals.flip(0)[:k_eff].clamp_min(0.0)
        vecs_desc = _canonicalize_eigvec_signs(vecs.flip(1)[:, :k_eff])
        return vals_desc, vecs_desc

    if n <= 64:
        gram = (x_cent @ x_cent.T) / denom
        vals, u_vecs = _parallel_jacobi_sym_decomp(gram)
        vals_desc = vals.flip(0)[:k_eff].clamp_min(0.0)
        u_desc = u_vecs.flip(1)[:, :k_eff]
        v_raw = x_cent.T @ u_desc
        norms = v_raw.norm(dim=0, keepdim=True)
        valid = norms > 1e-12
        v_unit = torch.where(valid, v_raw / norms.clamp_min(1e-12), torch.zeros_like(v_raw))
        return vals_desc, _canonicalize_eigvec_signs(v_unit)

    # Large N > 64 and D > 64: deterministic Weyl-seeded block subspace iteration + Rayleigh-Ritz.
    q_dim = min(d, n, max(k_eff + 12, 2 * k_eff))
    i_idx = torch.arange(1, d + 1, dtype=torch.float64, device=x_cent.device).unsqueeze(1)
    j_idx = torch.arange(1, q_dim + 1, dtype=torch.float64, device=x_cent.device).unsqueeze(0)
    seed_phase = (i_idx * _PHI1 + j_idx * _PHI2) * (2.0 * math.pi)
    u0 = torch.cos(seed_phase) + 0.5 * torch.sin(seed_phase * 1.618033988749895)
    q_mat, _ = torch.linalg.qr(u0, mode="reduced")

    for it in range(int(max_subspace_iters)):
        z_mat = x_cent @ q_mat
        y_mat = (x_cent.T @ z_mat) / denom
        if float(y_mat.abs().amax().item()) <= 1e-30:
            return (
                torch.zeros((k_eff,), dtype=torch.float64, device=x_cent.device),
                torch.zeros((d, k_eff), dtype=torch.float64, device=x_cent.device),
            )
        q_next, _ = torch.linalg.qr(y_mat, mode="reduced")
        if (it + 1) % 4 == 0:
            qk = q_mat[:, :k_eff]
            proj = q_next @ (q_next.T @ qk)
            err = float((qk - proj).norm().item())
            q_mat = q_next
            if err < 1e-12:
                break
        else:
            q_mat = q_next

    z_final = x_cent @ q_mat
    b_small = (z_final.T @ z_final) / denom
    vals_q, vecs_q = _parallel_jacobi_sym_decomp(b_small)
    vals_desc = vals_q.flip(0)[:k_eff].clamp_min(0.0)
    vecs_desc = _canonicalize_eigvec_signs((q_mat @ vecs_q.flip(1))[:, :k_eff])
    return vals_desc, vecs_desc


def _reduce_logits_1d(logits: torch.Tensor) -> torch.Tensor:
    """Reduce per-sample critic logits ``[B, ...]`` to strictly 1D ``[B]``."""
    if logits.ndim == 0:
        return logits.reshape(1)
    if logits.ndim == 1:
        return logits
    bsz = int(logits.shape[0])
    return logits.reshape(bsz, -1).mean(dim=1)


# ===========================================================================
# Primitive 1: Convex Paired Real-Mismatched PMI Contrast for Conditional Critics
# ===========================================================================


@dataclass
class PMIContrastOutput:
    """Structured output of ``conditional_pmi_critic_loss``."""

    total_loss: torch.Tensor
    adv_loss: torch.Tensor
    d_adv: torch.Tensor
    d_mis: torch.Tensor
    penalty_loss: torch.Tensor
    d_real: torch.Tensor
    d_fake: torch.Tensor
    d_mis_logits: Optional[torch.Tensor]
    diff_mask: torch.Tensor
    pen_neg: torch.Tensor
    perm: torch.Tensor


def compute_pmi_diff_mask(
    target: torch.Tensor,
    perm: torch.Tensor,
    *,
    tol: float = 1e-4,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute strictly 1D Dirac-safe mismatch mask ``[B]`` indicating ``||x_i - x_{perm[i]}||_inf > tol``."""
    out_dtype = (
        dtype
        if dtype is not None
        else (target.dtype if target.is_floating_point() else torch.float32)
    )
    bsz = int(target.shape[0])
    if bsz == 0:
        return torch.empty((0,), device=target.device, dtype=out_dtype)
    if bsz == 1:
        return torch.zeros((1,), device=target.device, dtype=out_dtype)
    flat = target.detach().reshape(bsz, -1)
    perm_idx = perm.to(device=flat.device, dtype=torch.long).reshape(bsz)
    diff = (flat - flat.index_select(0, perm_idx)).abs().amax(dim=-1)
    return (diff > float(tol)).to(dtype=out_dtype)


def pmi_mismatched_contrast_loss(
    d_real: torch.Tensor,
    d_mis: torch.Tensor,
    diff_mask: torch.Tensor,
) -> torch.Tensor:
    """Pure-adversarial relativistic paired real-mismatched contrast loss (strictly 1D masked).

    Computes ``sum(softplus(-(d_real - d_mis)) * mask) / clamp_min(sum(mask), 1.0)``
    with 0 CE/KL/MSE/L1 and exact ``fwAD`` differentiation.
    """
    dr_1d = _reduce_logits_1d(d_real)
    dm_1d = _reduce_logits_1d(d_mis)
    if dr_1d.shape != dm_1d.shape:
        raise ValueError(
            f"d_real and d_mis batch shapes must match, got {tuple(dr_1d.shape)} vs {tuple(dm_1d.shape)}"
        )
    mask_1d = diff_mask.reshape(dr_1d.shape[0]).to(device=dr_1d.device, dtype=dr_1d.dtype)
    return (F.softplus(-(dr_1d - dm_1d)) * mask_1d).sum() / mask_1d.sum().clamp_min(1.0)


def convex_pmi_contrast_loss(
    d_adv: torch.Tensor,
    d_real: torch.Tensor,
    d_mis: torch.Tensor,
    diff_mask: torch.Tensor,
    *,
    mis_weight: float = 0.40,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dirac-guarded convex PMI blend ``(1 - mis_w) * d_adv + mis_w * d_mis`` (zero D2H syncs).

    When ``mis_weight == 0.0`` or ``diff_mask.sum() == 0`` (e.g. a Dirac batch where all
    targets are identical), returns ``(d_adv, 0.0)`` cleanly without scaling down ``d_adv``.
    """
    w = float(mis_weight)
    if isinstance(mis_weight, bool) or not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"mis_weight must be finite and in [0, 1], got {mis_weight!r}")
    zero = d_adv.new_zeros(())
    if w == 0.0:
        return d_adv, zero
    d_mis_loss = pmi_mismatched_contrast_loss(d_real, d_mis, diff_mask)
    mask_sum = diff_mask.reshape(-1).to(device=d_adv.device, dtype=d_adv.dtype).sum()
    has_diff = mask_sum > 0.0
    blended = torch.where(has_diff, (1.0 - w) * d_adv + w * d_mis_loss, d_adv)
    eff_mis = torch.where(has_diff, d_mis_loss, zero)
    return blended, eff_mis


def mix_pmi_penalty_negatives(
    x_fake: torch.Tensor,
    x_mis: torch.Tensor,
    diff_mask: torch.Tensor,
    *,
    mis_weight: float = 0.40,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Build mixed negative batch ``pen_neg`` for ``fwAD`` penalties on PMI conditional critics.

    Replaces row ``i`` of ``x_fake`` with ``x_mis[i]`` when ``u_i < mis_weight`` AND
    ``diff_mask[i] > 0.5``, preserving ``x_fake`` bit-for-bit on Dirac batches or
    when ``mis_weight == 0.0``.
    """
    w = float(mis_weight)
    if isinstance(mis_weight, bool) or not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"mis_weight must be finite and in [0, 1], got {mis_weight!r}")
    if x_fake.shape != x_mis.shape:
        raise ValueError(f"x_fake and x_mis must share shape, got {tuple(x_fake.shape)} vs {tuple(x_mis.shape)}")
    bsz = int(x_fake.shape[0])
    if bsz == 0 or w == 0.0:
        return x_fake
    g_dev = generator.device if generator is not None else x_fake.device
    u_mis = (
        torch.empty((bsz,), device=g_dev, dtype=torch.float32)
        .uniform_(0.0, 1.0, generator=generator)
        .to(device=x_fake.device)
    )
    mask_bool = diff_mask.reshape(bsz).to(device=x_fake.device) > 0.5
    use_mis = (u_mis < w) & mask_bool
    view_shape = (bsz,) + (1,) * (x_fake.ndim - 1)
    return torch.where(use_mis.reshape(view_shape), x_mis, x_fake)


def conditional_pmi_critic_loss(
    critic: Callable[..., torch.Tensor],
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    *cond_args: Any,
    adv_loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    penalty_fn: Optional[Callable[..., torch.Tensor]] = None,
    mis_weight: float = 0.40,
    diff_tol: float = 1e-4,
    perm: Optional[torch.Tensor] = None,
    compare_target: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    **cond_kwargs: Any,
) -> PMIContrastOutput:
    """Composable conditional critic PMI contrast + ``fwAD`` penalty step helper.

    Evaluates ``d_real = critic(x_real, ...)`` and ``d_fake = critic(x_fake, ...)`` and
    calls ``adv_loss_fn(d_real, d_fake)`` FIRST (preserving ``UnifiedV22GANLoss`` /
    ``UnifiedV22StepRecord`` probe captures on ``(x_real, x_fake)``), then adds the
    Dirac-guarded convex paired real-mismatched contrast and evaluates ``penalty_fn`` on
    ``(x_real, pen_neg)`` with all conditioning arguments forwarded verbatim.
    """
    w = float(mis_weight)
    if isinstance(mis_weight, bool) or not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"mis_weight must be finite and in [0, 1], got {mis_weight!r}")
    bsz = int(x_real.shape[0])
    if bsz < 1:
        raise ValueError(f"x_real batch size must be >= 1, got {bsz}")
    if int(x_fake.shape[0]) != bsz:
        raise ValueError(
            f"x_real and x_fake batch sizes must match, got {bsz} vs {int(x_fake.shape[0])}"
        )

    if perm is None:
        g_dev = generator.device if generator is not None else x_real.device
        perm_idx = torch.randperm(bsz, generator=generator, device=g_dev).to(device=x_real.device)
    else:
        perm_idx = perm.to(device=x_real.device, dtype=torch.long).reshape(bsz)

    d_real = critic(x_real, *cond_args, **cond_kwargs)
    d_fake = critic(x_fake, *cond_args, **cond_kwargs)
    if adv_loss_fn is None:
        dr_1d = _reduce_logits_1d(d_real)
        df_1d = _reduce_logits_1d(d_fake)
        d_adv = F.softplus(-(dr_1d - df_1d)).mean()
    else:
        d_adv = adv_loss_fn(d_real, d_fake)

    cmp_t = x_real if compare_target is None else compare_target
    diff_mask = compute_pmi_diff_mask(cmp_t, perm_idx, tol=diff_tol, dtype=d_real.dtype)

    d_mis_logits: Optional[torch.Tensor] = None
    has_active_diff = bool(w > 0.0 and bsz > 1 and bool((diff_mask > 0.5).any().item()))
    if has_active_diff:
        x_mis = x_real.index_select(0, perm_idx)
        d_mis_logits = critic(x_mis, *cond_args, **cond_kwargs)
        adv_loss, d_mis = convex_pmi_contrast_loss(
            d_adv, d_real, d_mis_logits, diff_mask, mis_weight=w
        )
        pen_neg = mix_pmi_penalty_negatives(
            x_fake, x_mis, diff_mask, mis_weight=w, generator=generator
        )
    else:
        adv_loss = d_adv
        d_mis = d_adv.new_zeros(())
        pen_neg = x_fake

    if penalty_fn is not None:
        penalty_loss = penalty_fn(critic, x_real, pen_neg, *cond_args, **cond_kwargs)
    else:
        penalty_loss = adv_loss.new_zeros(())

    total_loss = adv_loss + penalty_loss
    return PMIContrastOutput(
        total_loss=total_loss,
        adv_loss=adv_loss,
        d_adv=d_adv,
        d_mis=d_mis,
        penalty_loss=penalty_loss,
        d_real=d_real,
        d_fake=d_fake,
        d_mis_logits=d_mis_logits,
        diff_mask=diff_mask,
        pen_neg=pen_neg,
        perm=perm_idx,
    )


# ===========================================================================
# Primitive 2: Joint-Fiber Unconditional Laguerre Critic ([alpha*c_proj, x_iso], K >= 2)
# ===========================================================================


class ZeroNormResBlock(nn.Module):
    """Pure zero-norm GELU residual block (0 norms, 0 softmax, strictly O(||h||), ``fwAD``-exact)."""

    def __init__(self, dim: int, hidden_dim: int, *, resid_scale: float = 0.5) -> None:
        super().__init__()
        if int(dim) < 1 or int(hidden_dim) < 1:
            raise ValueError(f"dim and hidden_dim must be positive, got ({dim}, {hidden_dim})")
        self.dim: int = int(dim)
        self.hidden_dim: int = int(hidden_dim)
        self.resid_scale: float = float(resid_scale)
        self.fc1 = nn.Linear(self.dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.dim, bias=True)
        nn.init.normal_(self.fc1.weight, 0.0, 1.0 / math.sqrt(float(self.dim)))
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, 0.0, 1.0 / math.sqrt(float(self.hidden_dim)))
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.resid_scale * self.fc2(F.gelu(self.fc1(x)))


class BoundedZCAWhitener(nn.Module):
    """Frozen Step-0 bounded linear ZCA whitener (0 trainable params, 0 norms, 0 ``eigh``, Dirac-safe).

    Equalizes empirical variance across coordinates with singular values capped at ``sv_max``
    and supports exact ``(1 - a)`` stream + ``a`` unique-support mixture covariance.
    Falls back cleanly to identity on zero-variance Dirac targets so ``fwAD`` Jacobians remain
    well-conditioned.
    """

    def __init__(
        self,
        dim: int,
        *,
        reg_frac: float = 0.03,
        sv_max: float = 3.0,
        sv_min: float = 0.0,
        mu: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        is_dirac: bool = False,
    ) -> None:
        super().__init__()
        if int(dim) < 1:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim: int = int(dim)
        self.reg_frac: float = float(reg_frac)
        self.sv_max: float = float(sv_max)
        self.sv_min: float = float(sv_min)

        mu_buf = (
            torch.zeros((1, self.dim), dtype=torch.float32)
            if mu is None
            else mu.detach().to(dtype=torch.float32).reshape(1, self.dim).clone()
        )
        w_buf = (
            torch.eye(self.dim, dtype=torch.float32)
            if weight is None
            else weight.detach().to(dtype=torch.float32).reshape(self.dim, self.dim).clone()
        )
        self.register_buffer("iso_mu", mu_buf, persistent=True)
        self.register_buffer("iso_w", w_buf, persistent=True)
        self.register_buffer("is_dirac_buf", torch.tensor(bool(is_dirac), dtype=torch.bool), persistent=True)
        self.register_buffer(
            "fitted_buf", torch.tensor(mu is not None or weight is not None, dtype=torch.bool), persistent=True
        )

    @property
    def is_dirac(self) -> bool:
        return bool(self.is_dirac_buf.item())

    @property
    def fitted(self) -> bool:
        return bool(self.fitted_buf.item())

    @torch.no_grad()
    def fit(
        self,
        samples: torch.Tensor,
        *,
        unique_samples: Optional[torch.Tensor] = None,
        unique_frac: float = 0.0,
        reg_frac: Optional[float] = None,
        sv_max: Optional[float] = None,
        sv_min: Optional[float] = None,
    ) -> "BoundedZCAWhitener":
        """Fit bounded ZCA ``(iso_mu, iso_w)`` strictly from training samples (0 ``eigh``/``svd``)."""
        rf = self.reg_frac if reg_frac is None else float(reg_frac)
        smax = self.sv_max if sv_max is None else float(sv_max)
        smin = self.sv_min if sv_min is None else float(sv_min)

        flat = samples.detach().reshape(int(samples.shape[0]), -1)
        if int(flat.shape[1]) != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {int(flat.shape[1])}")
        n = int(flat.shape[0])
        dev = self.iso_w.device
        dt = self.iso_w.dtype

        if n < 2:
            self.iso_mu.zero_()
            self.iso_w.copy_(torch.eye(self.dim, device=dev, dtype=dt))
            self.is_dirac_buf.fill_(True)
            self.fitted_buf.fill_(True)
            return self

        p_s = flat.to(device=dev, dtype=torch.float64)
        mu_s = p_s.mean(dim=0, keepdim=True)
        pc_s = p_s - mu_s
        cov_s = (pc_s.T @ pc_s) / float(n)

        a = max(0.0, min(1.0, float(unique_frac)))
        if a > 0.0:
            if unique_samples is not None and int(unique_samples.shape[0]) > 0:
                p_u = unique_samples.detach().reshape(int(unique_samples.shape[0]), -1).to(
                    device=dev, dtype=torch.float64
                )
            else:
                p_u = torch.unique(flat.to(device=dev, dtype=torch.float32), dim=0).to(dtype=torch.float64)
            if int(p_u.shape[0]) > 0:
                mu_u = p_u.mean(dim=0, keepdim=True)
                pc_u = p_u - mu_u
                cov_u = (pc_u.T @ pc_u) / float(p_u.shape[0])
                mu = (1.0 - a) * mu_s + a * mu_u
                ds = mu_s - mu
                du = mu_u - mu
                cov = (1.0 - a) * (cov_s + ds.T @ ds) + a * (cov_u + du.T @ du)
            else:
                mu = mu_s
                cov = cov_s
        else:
            mu = mu_s
            cov = cov_s

        cov = 0.5 * (cov + cov.T)
        evals, evecs = _parallel_jacobi_sym_decomp(cov)
        evals = evals.clamp_min(0.0)
        mean_ev = float(evals.mean().item())

        if not math.isfinite(mean_ev) or mean_ev < 1e-8:
            self.iso_mu.copy_(mu.to(device=dev, dtype=dt))
            self.iso_w.copy_(torch.eye(self.dim, device=dev, dtype=dt))
            self.is_dirac_buf.fill_(True)
            self.fitted_buf.fill_(True)
            return self

        floor = max(rf, 1e-4) * mean_ev
        base_scale = math.sqrt(mean_ev + floor)
        scales = ((evals + floor).rsqrt() * base_scale).clamp_max(smax)
        if smin > 0.0:
            scales = scales.clamp_min(smin)
        w_zca = (evecs * scales.unsqueeze(0)) @ evecs.T

        mix_var = float((evals * scales.square()).mean().item())
        out_rms = math.sqrt(max(mix_var, 0.0))
        if math.isfinite(out_rms) and out_rms > 1e-6:
            mult = min(1.0 / out_rms, smax / max(float(scales.max().item()), 1e-6))
            w_zca = w_zca * mult

        self.iso_mu.copy_(mu.to(device=dev, dtype=dt))
        self.iso_w.copy_(w_zca.to(device=dev, dtype=dt))
        self.is_dirac_buf.fill_(False)
        self.fitted_buf.fill_(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact frozen linear whitening ``(x - iso_mu) @ iso_w`` (``fwAD``-exact)."""
        ref = self.iso_w
        flat = x.reshape(int(x.shape[0]), self.dim)
        mu = self.iso_mu.to(device=flat.device, dtype=flat.dtype)
        w = ref.to(device=flat.device, dtype=flat.dtype)
        return (flat - mu) @ w


class JointFiberProjector(nn.Module):
    """Frozen Step-0 top-``c_dim`` PCA context fiber projector (0 trainable params, 0 norms, 0 ``eigh``/``svd``).

    Maps arbitrary context tensors ``c: [B, d_c]`` linearly into compact unit-RMS fiber
    coordinates ``alpha * c_proj in R^{c_dim}``, with exact zero Dirac fallback when either
    context or target variance vanishes.
    """

    def __init__(
        self,
        context_dim: int,
        c_dim: int = 8,
        *,
        alpha: float = 6.0,
        reg_frac: float = 0.02,
        sv_max: float = 10.0,
        pca_whiten: str = "full",
    ) -> None:
        super().__init__()
        if int(context_dim) < 1 or int(c_dim) < 1:
            raise ValueError(f"context_dim and c_dim must be positive, got ({context_dim}, {c_dim})")
        whiten_mode = str(pca_whiten).strip().lower()
        if whiten_mode not in ("full", "sqrt", "unwhitened"):
            raise ValueError(f"pca_whiten must be 'full', 'sqrt', or 'unwhitened', got {pca_whiten!r}")
        self.context_dim: int = int(context_dim)
        self.c_dim: int = int(c_dim)
        self.alpha: float = float(alpha)
        self.reg_frac: float = float(reg_frac)
        self.sv_max: float = float(sv_max)
        self.pca_whiten: str = whiten_mode

        self.register_buffer("w_proj", torch.zeros((self.context_dim, self.c_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("bias", torch.zeros((1, self.c_dim), dtype=torch.float32), persistent=True)
        self.register_buffer("is_dirac_buf", torch.tensor(True, dtype=torch.bool), persistent=True)
        self.register_buffer("active_dims_buf", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("fitted_buf", torch.tensor(False, dtype=torch.bool), persistent=True)

    @property
    def is_dirac(self) -> bool:
        return bool(self.is_dirac_buf.item())

    @property
    def active_dims(self) -> int:
        return int(self.active_dims_buf.item())

    @property
    def fitted(self) -> bool:
        return bool(self.fitted_buf.item())

    def _set_dirac_fallback(self) -> "JointFiberProjector":
        self.w_proj.zero_()
        self.bias.zero_()
        self.is_dirac_buf.fill_(True)
        self.active_dims_buf.fill_(0)
        self.fitted_buf.fill_(True)
        return self

    @torch.no_grad()
    def fit(
        self,
        contexts: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        *,
        reg_frac: Optional[float] = None,
        sv_max: Optional[float] = None,
        pca_whiten: Optional[str] = None,
    ) -> "JointFiberProjector":
        """Fit top-``c_dim`` PCA fiber projection strictly from training contexts (0 ``eigh``/``svd``)."""
        rf = self.reg_frac if reg_frac is None else float(reg_frac)
        smax = self.sv_max if sv_max is None else float(sv_max)
        wmode = self.pca_whiten if pca_whiten is None else str(pca_whiten).strip().lower()
        if wmode not in ("full", "sqrt", "unwhitened"):
            raise ValueError(f"pca_whiten must be 'full', 'sqrt', or 'unwhitened', got {pca_whiten!r}")

        c_flat = contexts.detach().reshape(int(contexts.shape[0]), -1)
        if int(c_flat.shape[1]) != self.context_dim:
            raise ValueError(
                f"Expected context_dim={self.context_dim}, got {int(c_flat.shape[1])}"
            )
        n = int(c_flat.shape[0])
        if n < 2:
            return self._set_dirac_fallback()

        # Dirac target guard (zero-entropy constant target streams -> zero fiber projection)
        if targets is not None:
            t_flat = targets.detach().reshape(int(targets.shape[0]), -1).double()
            if int(t_flat.shape[0]) < 2:
                return self._set_dirac_fallback()
            t_cent = t_flat - t_flat.mean(dim=0, keepdim=True)
            t_mean_var = float(t_cent.square().mean().item())
            if not math.isfinite(t_mean_var) or t_mean_var < 1e-8:
                return self._set_dirac_fallback()

        dev = self.w_proj.device
        dt = self.w_proj.dtype
        c64 = c_flat.to(device=dev, dtype=torch.float64)
        rms_c = max(float(c64.square().mean().sqrt().item()), 1e-4)
        scale_c = 1.0 / (rms_c * math.sqrt(float(self.context_dim)))
        f_mat = c64 * scale_c
        f_mu = f_mat.mean(dim=0, keepdim=True)
        f_cent = f_mat - f_mu

        var_vals, comps = _fit_top_k_pca_zero_eigh(f_cent, self.c_dim)
        if int(var_vals.numel()) == 0:
            return self._set_dirac_fallback()
        v0 = float(var_vals[0].item())
        if not math.isfinite(v0) or v0 < 1e-10:
            return self._set_dirac_fallback()

        v_top = torch.zeros((self.context_dim, self.c_dim), dtype=torch.float64, device=dev)
        active = 0
        reg_floor = max(rf, 1e-4) * v0
        for j in range(int(var_vals.numel())):
            vj = float(var_vals[j].item())
            if math.isfinite(vj) and vj > 1e-6 * v0:
                if wmode == "unwhitened":
                    sc_j = 1.0
                elif wmode == "sqrt":
                    sc_j = min((vj + reg_floor) ** (-0.25), smax)
                else:
                    sc_j = min(1.0 / math.sqrt(vj + reg_floor), smax)
                v_top[:, j] = comps[:, j] * sc_j
                active += 1

        if active == 0:
            return self._set_dirac_fallback()

        proj_train = f_cent @ v_top
        act_rms = float(proj_train[:, :active].square().mean().sqrt().item())
        if math.isfinite(act_rms) and act_rms > 1e-6:
            v_top = v_top * (1.0 / act_rms)

        w_out = (v_top * scale_c).to(device=dev, dtype=dt)
        b_out = (-(f_mu @ v_top)).to(device=dev, dtype=dt)
        self.w_proj.copy_(w_out)
        self.bias.copy_(b_out)
        self.is_dirac_buf.fill_(False)
        self.active_dims_buf.fill_(active)
        self.fitted_buf.fill_(True)
        return self

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Project context ``[B, d_c]`` to ``alpha * c_proj`` ``[B, c_dim]`` (zeros on Dirac)."""
        bsz = int(context.shape[0])
        if self.is_dirac:
            return torch.zeros((bsz, self.c_dim), device=context.device, dtype=context.dtype)
        c_flat = context.reshape(bsz, self.context_dim)
        w = self.w_proj.to(device=c_flat.device, dtype=c_flat.dtype)
        b = self.bias.to(device=c_flat.device, dtype=c_flat.dtype)
        return (c_flat @ w + b) * self.alpha


class JointFiberRealRing(nn.Module):
    """Checkpointable FIFO ring buffer of real joint pairs for ``K >= 2`` vs 1-real-per-context steps."""

    def __init__(self, max_batches: int = 4) -> None:
        super().__init__()
        if int(max_batches) < 1:
            raise ValueError(f"max_batches must be >= 1, got {max_batches}")
        self.max_batches: int = int(max_batches)
        self.register_buffer("ring_data", torch.empty((0, 0), dtype=torch.float32), persistent=True)
        self.register_buffer("batch_lengths", torch.empty((0,), dtype=torch.long), persistent=True)

    @property
    def num_batches(self) -> int:
        return int(self.batch_lengths.numel())

    @property
    def num_samples(self) -> int:
        return int(self.ring_data.shape[0])

    @torch.no_grad()
    def reset(self) -> None:
        dev = self.ring_data.device
        dt = self.ring_data.dtype
        self.ring_data = torch.empty((0, 0), device=dev, dtype=dt)
        self.batch_lengths = torch.empty((0,), device=dev, dtype=torch.long)

    @torch.no_grad()
    def get_with_current(self, current_real: torch.Tensor) -> torch.Tensor:
        """Concatenate ``current_real`` with up to ``max_batches - 1`` previous batches (without pushing)."""
        cur = current_real.detach()
        if self.max_batches <= 1 or self.num_batches == 0:
            return cur
        dim = int(cur.shape[1])
        if self.ring_data.ndim != 2 or int(self.ring_data.shape[1]) != dim:
            return cur
        n_prev_batches = min(self.num_batches, self.max_batches - 1)
        prev_len = int(self.batch_lengths[-n_prev_batches:].sum().item())
        if prev_len <= 0:
            return cur
        prev = self.ring_data[-prev_len:].to(device=cur.device, dtype=cur.dtype)
        return torch.cat((cur, prev), dim=0).detach()

    @torch.no_grad()
    def push(self, current_real: torch.Tensor) -> None:
        """Append ``current_real`` to the FIFO ring, evicting oldest batches beyond ``max_batches``."""
        cur = current_real.detach()
        if cur.ndim != 2 or int(cur.shape[0]) == 0:
            return
        cur_n, dim = int(cur.shape[0]), int(cur.shape[1])
        dev = cur.device
        if self.num_batches == 0 or int(self.ring_data.shape[1]) != dim:
            self.ring_data = cur.clone()
            self.batch_lengths = torch.tensor([cur_n], device=dev, dtype=torch.long)
            return
        ring = torch.cat((self.ring_data.to(device=dev, dtype=cur.dtype), cur), dim=0)
        lens = torch.cat(
            (self.batch_lengths.to(device=dev, dtype=torch.long), torch.tensor([cur_n], device=dev, dtype=torch.long)),
            dim=0,
        )
        if int(lens.numel()) > self.max_batches:
            drop_batches = int(lens.numel()) - self.max_batches
            drop_rows = int(lens[:drop_batches].sum().item())
            ring = ring[drop_rows:].contiguous()
            lens = lens[drop_batches:].contiguous()
        self.ring_data = ring
        self.batch_lengths = lens

    @torch.no_grad()
    def get_and_push(self, current_real: torch.Tensor) -> torch.Tensor:
        """Return ``[current_real, *previous_batches]`` then push ``current_real`` into the ring."""
        combined = self.get_with_current(current_real)
        self.push(current_real)
        return combined

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        rk = prefix + "ring_data"
        lk = prefix + "batch_lengths"
        if rk in state_dict and isinstance(state_dict[rk], torch.Tensor):
            self.ring_data = torch.empty_like(state_dict[rk], device=self.ring_data.device)
        if lk in state_dict and isinstance(state_dict[lk], torch.Tensor):
            self.batch_lengths = torch.empty_like(state_dict[lk], device=self.batch_lengths.device)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if int(self.batch_lengths.numel()) > self.max_batches:
            error_msgs.append(
                f"{lk} length {int(self.batch_lengths.numel())} exceeds max_batches={self.max_batches}"
            )
        if int(self.batch_lengths.sum().item()) != int(self.ring_data.shape[0]):
            error_msgs.append(
                f"{lk} sum {int(self.batch_lengths.sum().item())} != {rk} rows {int(self.ring_data.shape[0])}"
            )


class JointFiberLaguerreCritic(nn.Module):
    """1-arg unconditional zero-norm Laguerre critic on ``[alpha * c_proj, x_iso]`` with ``K >= 2`` support.

    Exposes a strictly 1-arg ``forward(x_joint)`` so ``UnifiedV22GANLoss`` &
    ``UnifiedV22CriticPenalty`` operate with ``has_cont_cond == False`` (unlocking
    Born-Infeld + Persistent Laguerre Chart Atlas + orthogonal mode-conditioned transport
    with 0 dual-bank bypass), while ``build_joint(c, x)`` supports arbitrary ``(B, d_c)``
    contexts and ``(B, d_x)`` or ``(B, K, d_x)`` / ``(B * K, d_x)`` multi-draw targets.

    Strictly zero normalization layers, zero softmax layers, ``_fwad_path_is_attn_free = True``,
    and ``< 1e-10`` fp64 ``fwAD`` parity.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        *,
        context_dim: int,
        target_dim: int,
        c_dim: int = 8,
        alpha: float = 6.0,
        alpha_scale_ref_dim: Optional[float] = None,
        hidden_dim: int = 128,
        head_blocks: int = 1,
        pca_whiten: str = "full",
        pca_reg_frac: float = 0.02,
        pca_sv_max: float = 10.0,
        zca_reg_frac: float = 0.03,
        zca_sv_max: float = 3.0,
        zca_sv_min: float = 0.0,
        use_x_whitener: bool = True,
    ) -> None:
        super().__init__()
        if int(context_dim) < 1 or int(target_dim) < 1 or int(c_dim) < 1:
            raise ValueError(
                f"context_dim, target_dim, c_dim must be positive, got ({context_dim}, {target_dim}, {c_dim})"
            )
        if int(hidden_dim) < 1 or int(head_blocks) < 0:
            raise ValueError(f"hidden_dim must be >= 1 and head_blocks >= 0, got ({hidden_dim}, {head_blocks})")

        self.context_dim: int = int(context_dim)
        self.target_dim: int = int(target_dim)
        self.c_dim: int = int(c_dim)
        self.joint_dim: int = self.c_dim + self.target_dim
        self.hidden_dim: int = int(hidden_dim)
        self.head_blocks: int = int(head_blocks)
        self.use_x_whitener: bool = bool(use_x_whitener)

        eff_alpha = (
            float(alpha) * math.sqrt(float(self.target_dim) / float(alpha_scale_ref_dim))
            if (alpha_scale_ref_dim is not None and float(alpha_scale_ref_dim) > 0.0)
            else float(alpha)
        )
        self.alpha: float = eff_alpha

        self.fiber_proj = JointFiberProjector(
            context_dim=self.context_dim,
            c_dim=self.c_dim,
            alpha=self.alpha,
            reg_frac=pca_reg_frac,
            sv_max=pca_sv_max,
            pca_whiten=pca_whiten,
        )
        self.x_whitener = BoundedZCAWhitener(
            dim=self.target_dim,
            reg_frac=zca_reg_frac,
            sv_max=zca_sv_max,
            sv_min=zca_sv_min,
        )

        self.inp_proj = nn.Linear(self.joint_dim, self.hidden_dim, bias=True)
        nn.init.normal_(self.inp_proj.weight, 0.0, 1.0 / math.sqrt(float(self.joint_dim)))
        nn.init.zeros_(self.inp_proj.bias)

        self.blocks = nn.ModuleList(
            [ZeroNormResBlock(self.hidden_dim, self.hidden_dim * 2, resid_scale=0.5) for _ in range(self.head_blocks)]
        )
        self.score_head = nn.Linear(self.hidden_dim, 1, bias=True)
        nn.init.normal_(self.score_head.weight, 0.0, 1.0 / math.sqrt(float(self.hidden_dim)))
        nn.init.zeros_(self.score_head.bias)

    @property
    def is_dirac(self) -> bool:
        return self.fiber_proj.is_dirac or self.x_whitener.is_dirac

    @torch.no_grad()
    def fit_step0(
        self,
        c_train: torch.Tensor,
        x_train: torch.Tensor,
        *,
        x_unique: Optional[torch.Tensor] = None,
        unique_frac: float = 0.0,
    ) -> "JointFiberLaguerreCritic":
        """Fit frozen Step-0 fiber PCA and target ZCA whitener strictly from training pairs."""
        self.fiber_proj.fit(c_train, targets=x_train)
        if self.use_x_whitener:
            self.x_whitener.fit(x_train, unique_samples=x_unique, unique_frac=unique_frac)
        return self

    def project_context(self, c: torch.Tensor, *, detach: bool = True) -> torch.Tensor:
        """Compute ``alpha * c_proj`` of shape ``[B, c_dim]``."""
        c_in = c.detach() if detach else c
        return self.fiber_proj(c_in)

    def project_target(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ``x_iso`` of shape ``[N, target_dim]`` preserving autograd and ``fwAD`` tangents."""
        x_2d = x.reshape(-1, self.target_dim)
        if self.use_x_whitener:
            return self.x_whitener(x_2d)
        return x_2d

    def build_joint(
        self,
        c: torch.Tensor,
        x: torch.Tensor,
        *,
        detach_context: bool = True,
    ) -> torch.Tensor:
        """Construct ``[alpha * c_proj, x_iso]`` for 1-draw ``[B, d_x]`` or ``K``-draw ``[B, K, d_x]`` / ``[B*K, d_x]``."""
        bsz = int(c.shape[0])
        c_proj = self.project_context(c, detach=detach_context)
        if x.ndim >= 3 and int(x.shape[0]) == bsz:
            k_draws = int(x.shape[1])
            x_flat = x.reshape(bsz * k_draws, self.target_dim)
            c_rep = c_proj.repeat_interleave(k_draws, dim=0) if k_draws > 1 else c_proj
        else:
            x_flat = x.reshape(-1, self.target_dim)
            n_x = int(x_flat.shape[0])
            if n_x == bsz:
                c_rep = c_proj
            elif bsz > 0 and n_x % bsz == 0:
                k_draws = n_x // bsz
                c_rep = c_proj.repeat_interleave(k_draws, dim=0)
            else:
                raise ValueError(
                    f"Target batch size {n_x} must equal or be a multiple of context batch size {bsz}"
                )
        x_iso = self.project_target(x_flat)
        c_aligned = c_rep.to(device=x_iso.device, dtype=x_iso.dtype)
        return torch.cat((c_aligned, x_iso), dim=-1)

    def score_pair(
        self,
        c: torch.Tensor,
        x: torch.Tensor,
        *,
        detach_context: bool = True,
        preserve_k_dim: bool = False,
    ) -> torch.Tensor:
        """Score ``(c, x)`` through ``build_joint`` + 1-arg ``forward`` (supports ``K >= 2`` draws)."""
        bsz = int(c.shape[0])
        is_3d = bool(x.ndim >= 3 and int(x.shape[0]) == bsz)
        k_draws = int(x.shape[1]) if is_3d else 1
        x_joint = self.build_joint(c, x, detach_context=detach_context)
        scores = self.forward(x_joint)
        if preserve_k_dim and is_3d:
            return scores.reshape(bsz, k_draws, 1)
        return scores

    def forward(self, x_joint: torch.Tensor) -> torch.Tensor:
        """1-arg unconditional forward on ``x_joint: [N, c_dim + target_dim]`` (``fwAD``-exact)."""
        ref = self.inp_proj.weight
        x_in = x_joint.reshape(-1, self.joint_dim).to(device=ref.device, dtype=ref.dtype)
        h = F.gelu(self.inp_proj(x_in))
        for blk in self.blocks:
            h = blk(h)
        return self.score_head(h)


# ===========================================================================
# Primitive 3: Step-0 Empirical Zipf-vs-Hapax Support Rebalancing
# ===========================================================================


@dataclass
class SupportRebalanceStats:
    """Empirical Step-0 Zipf-vs-hapax support rebalancing statistics."""

    vocab_size: int
    skew: float
    rel: float
    unif_frac: float
    n_unif: int
    zca_u_frac: float
    unique_support: torch.Tensor


@torch.no_grad()
def compute_empirical_support_stats(
    samples: torch.Tensor,
    *,
    unif_base: int = 256,
    unif_cap: float = 0.50,
    unif_scale: float = 4.0,
) -> SupportRebalanceStats:
    """Compute Step-0 empirical Zipf-vs-hapax support statistics purely in PyTorch tensors.

    Formula (strictly from training samples):
    - ``uniq, counts = torch.unique(flat, dim=0, return_counts=True)``
    - For ``V >= 2``:
      ``skew = max(0, 1 - H(p) / log(V))``, ``rel = mean(counts >= 2)``,
      ``unif_frac = min(unif_cap, unif_scale * skew * rel^2)``,
      ``n_unif = clamp(round(unif_base * unif_frac / (1 - unif_frac)), 0, unif_base)``,
      ``zca_u_frac = 0.5 * unif_frac``.
    - For ``V < 2`` (Dirac or empty): all rates are exact ``0.0`` / ``0``.
    """
    cap = max(0.0, min(0.50, float(unif_cap)))
    base = max(0, int(unif_base))
    scale = max(0.0, float(unif_scale))

    if samples.ndim == 0 or int(samples.shape[0]) == 0:
        feat_dim = int(samples.shape[1]) if samples.ndim >= 2 else 0
        return SupportRebalanceStats(
            vocab_size=0,
            skew=0.0,
            rel=0.0,
            unif_frac=0.0,
            n_unif=0,
            zca_u_frac=0.0,
            unique_support=torch.empty((0, feat_dim), device=samples.device, dtype=torch.float32),
        )

    flat = samples.detach().reshape(int(samples.shape[0]), -1)
    if not flat.is_floating_point():
        flat = flat.to(dtype=torch.float32)
    uniq, counts = torch.unique(flat, dim=0, return_counts=True)
    v_size = int(uniq.shape[0])

    if v_size >= 2:
        if bool((counts == counts[0]).all().item()):
            skew = 0.0
        else:
            c64 = counts.to(dtype=torch.float64)
            p = c64 / c64.sum().clamp_min(1.0)
            h_nat = float(-(p * torch.log(p.clamp_min(1e-30))).sum().item())
            skew = max(0.0, 1.0 - h_nat / math.log(float(v_size)))
        rel = float((counts >= 2).to(dtype=torch.float64).mean().item())
        unif_frac = min(cap, scale * skew * (rel ** 2))
        denom = max(1.0 - unif_frac, 1e-6)
        n_unif = max(0, min(base, int(round(float(base) * unif_frac / denom))))
        zca_u_frac = 0.5 * unif_frac
    else:
        skew = 0.0
        rel = 0.0
        unif_frac = 0.0
        n_unif = 0
        zca_u_frac = 0.0

    return SupportRebalanceStats(
        vocab_size=v_size,
        skew=float(skew),
        rel=float(rel),
        unif_frac=float(unif_frac),
        n_unif=int(n_unif),
        zca_u_frac=float(zca_u_frac),
        unique_support=uniq.contiguous(),
    )


def compute_support_balanced_man_weight(
    *,
    unif_frac: float,
    particle_dim: int,
    base_weight: float = 2.0,
    unif_boost: float = 0.75,
    scale_dim: bool = True,
    ref_dim: float = 96.0,
) -> float:
    """Compute smooth support-balanced and dimension-normalized manifold critic weight."""
    w = float(base_weight) + float(unif_boost) * (2.0 * float(unif_frac))
    if scale_dim:
        w = w * (float(ref_dim) / float(max(1, int(particle_dim))))
    return float(w)


class EmpiricalSupportRebalancer(nn.Module):
    """Deterministic, checkpointable Step-0 empirical Zipf-vs-hapax support rebalancer.

    Stores the unique training support atoms and computed rebalancing scalars strictly as
    persistent buffers (0 trainable parameters, 0 norms, 0 softmax) and supports exact
    ``state_dict()`` / ``load_state_dict()`` continuation into a fresh unfitted instance.
    """

    def __init__(
        self,
        *,
        unif_base: int = 256,
        unif_cap: float = 0.50,
        unif_scale: float = 4.0,
    ) -> None:
        super().__init__()
        if int(unif_base) < 0:
            raise ValueError(f"unif_base must be >= 0, got {unif_base}")
        if not (0.0 <= float(unif_cap) <= 0.50):
            raise ValueError(f"unif_cap must be in [0.0, 0.50], got {unif_cap}")
        if float(unif_scale) < 0.0:
            raise ValueError(f"unif_scale must be >= 0.0, got {unif_scale}")
        self.unif_base: int = int(unif_base)
        self.unif_cap: float = float(unif_cap)
        self.unif_scale: float = float(unif_scale)

        self.register_buffer("unique_support", torch.empty((0, 0), dtype=torch.float32), persistent=True)
        self.register_buffer("vocab_size_buf", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("skew_buf", torch.tensor(0.0, dtype=torch.float64), persistent=True)
        self.register_buffer("rel_buf", torch.tensor(0.0, dtype=torch.float64), persistent=True)
        self.register_buffer("unif_frac_buf", torch.tensor(0.0, dtype=torch.float64), persistent=True)
        self.register_buffer("n_unif_buf", torch.tensor(0, dtype=torch.long), persistent=True)
        self.register_buffer("zca_u_frac_buf", torch.tensor(0.0, dtype=torch.float64), persistent=True)
        self.register_buffer("fitted_buf", torch.tensor(False, dtype=torch.bool), persistent=True)

    @property
    def vocab_size(self) -> int:
        return int(self.vocab_size_buf.item())

    @property
    def skew(self) -> float:
        return float(self.skew_buf.item())

    @property
    def rel(self) -> float:
        return float(self.rel_buf.item())

    @property
    def unif_frac(self) -> float:
        return float(self.unif_frac_buf.item())

    @property
    def n_unif(self) -> int:
        return int(self.n_unif_buf.item())

    @property
    def zca_u_frac(self) -> float:
        return float(self.zca_u_frac_buf.item())

    @property
    def fitted(self) -> bool:
        return bool(self.fitted_buf.item())

    @torch.no_grad()
    def fit(self, samples: torch.Tensor) -> SupportRebalanceStats:
        """Fit support statistics and unique support atoms strictly from training samples."""
        stats = compute_empirical_support_stats(
            samples,
            unif_base=self.unif_base,
            unif_cap=self.unif_cap,
            unif_scale=self.unif_scale,
        )
        dev = self.vocab_size_buf.device
        self.unique_support = stats.unique_support.to(device=dev).contiguous()
        self.vocab_size_buf.fill_(stats.vocab_size)
        self.skew_buf.fill_(stats.skew)
        self.rel_buf.fill_(stats.rel)
        self.unif_frac_buf.fill_(stats.unif_frac)
        self.n_unif_buf.fill_(stats.n_unif)
        self.zca_u_frac_buf.fill_(stats.zca_u_frac)
        self.fitted_buf.fill_(True)
        return stats

    @torch.no_grad()
    def sample_uniform(
        self,
        n: Optional[int] = None,
        *,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Draw ``n`` (default ``self.n_unif``) uniform samples from unique training support atoms."""
        count = self.n_unif if n is None else max(0, int(n))
        tgt_dev = self.unique_support.device if device is None else torch.device(device)
        tgt_dt = self.unique_support.dtype if dtype is None else dtype
        feat_dim = int(self.unique_support.shape[1]) if self.unique_support.ndim == 2 else 0
        if count == 0 or self.vocab_size == 0:
            return torch.empty((0, feat_dim), device=tgt_dev, dtype=tgt_dt)
        g_dev = generator.device if generator is not None else tgt_dev
        idx = torch.randint(0, self.vocab_size, (count,), generator=generator, device=g_dev).to(
            device=self.unique_support.device
        )
        return self.unique_support.index_select(0, idx).to(device=tgt_dev, dtype=tgt_dt)

    @torch.no_grad()
    def build_rebalanced_batch(
        self,
        stream_batch: torch.Tensor,
        *,
        n_unif: Optional[int] = None,
        penalty_batch_size: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct ``(rebalanced_real, penalty_real)`` matching Round-6 support rebalancing.

        - ``rebalanced_real``: ``cat((stream_batch, uniform_draws), dim=0)`` when ``n_unif > 0``,
          else ``stream_batch``.
        - ``penalty_real``: balanced ``[B_pen - u_pen stream + u_pen uniform]`` batch of size
          ``B_pen`` (default ``stream_batch.shape[0]``) so ``fwAD`` penalties see the exact
          empirical ``unif_frac`` mixture.
        """
        bsz = int(stream_batch.shape[0])
        b_pen = bsz if penalty_batch_size is None else min(bsz, max(1, int(penalty_batch_size)))
        eff_n_unif = self.n_unif if n_unif is None else max(0, int(n_unif))

        if eff_n_unif > 0 and self.vocab_size > 0:
            unif_draws = self.sample_uniform(
                eff_n_unif,
                generator=generator,
                device=stream_batch.device,
                dtype=stream_batch.dtype,
            ).reshape((eff_n_unif,) + tuple(stream_batch.shape[1:]))
            rebalanced = torch.cat((stream_batch.detach(), unif_draws), dim=0).detach()
            u_pen = min(int(round(float(b_pen) * self.unif_frac)), eff_n_unif)
            if u_pen > 0:
                if u_pen < b_pen:
                    pen_real = torch.cat((rebalanced[: b_pen - u_pen], rebalanced[-u_pen:]), dim=0).detach()
                else:
                    pen_real = rebalanced[-b_pen:].detach()
            else:
                pen_real = rebalanced[:b_pen].detach()
            return rebalanced, pen_real

        det = stream_batch.detach()
        return det, det[:b_pen].detach()

    def effective_manifold_weight(
        self,
        particle_dim: int,
        *,
        base_weight: float = 2.0,
        unif_boost: float = 0.75,
        scale_dim: bool = True,
        ref_dim: float = 96.0,
    ) -> float:
        return compute_support_balanced_man_weight(
            unif_frac=self.unif_frac,
            particle_dim=particle_dim,
            base_weight=base_weight,
            unif_boost=unif_boost,
            scale_dim=scale_dim,
            ref_dim=ref_dim,
        )

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        uk = prefix + "unique_support"
        if uk in state_dict and isinstance(state_dict[uk], torch.Tensor):
            src = state_dict[uk]
            if src.ndim != 2:
                error_msgs.append(f"{uk} must be 2D, got shape {tuple(src.shape)}")
            else:
                self.unique_support = torch.empty_like(src, device=self.unique_support.device)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        uf = float(self.unif_frac_buf.item())
        if not math.isfinite(uf) or uf < 0.0 or uf > 0.50 + 1e-12:
            error_msgs.append(f"invalid unif_frac={uf} outside [0.0, 0.50]")
        if int(self.vocab_size_buf.item()) != int(self.unique_support.shape[0]):
            error_msgs.append(
                f"vocab_size {int(self.vocab_size_buf.item())} != unique_support rows {int(self.unique_support.shape[0])}"
            )
        if self.unique_support.numel() > 0 and not bool(torch.isfinite(self.unique_support).all().item()):
            error_msgs.append(f"{uk} contains non-finite values")


# ===========================================================================
# Primitive 4: EMA Critic Tracking (EMA-D) + Shift-Invariant Zero-Softmax
#              Top-K Manifold + Lower-Median Median-Gap Gumbel-Max Best-of-K
# ===========================================================================


@torch.no_grad()
def update_ema_module(ema_module: nn.Module, live_module: nn.Module, decay: float) -> None:
    """In-place exponential moving average update of ``ema_module`` from ``live_module``."""
    d = float(decay)
    if isinstance(decay, bool) or not math.isfinite(d) or d < 0.0 or d > 1.0:
        raise ValueError(f"decay must be finite and in [0, 1], got {decay!r}")
    for p_ema, p_live in zip(ema_module.parameters(), live_module.parameters(), strict=True):
        src = p_live.detach().to(device=p_ema.device, dtype=p_ema.dtype)
        if p_live.requires_grad and p_ema.is_floating_point():
            p_ema.lerp_(src, 1.0 - d)
        else:
            p_ema.copy_(src)
    for b_ema, b_live in zip(ema_module.buffers(), live_module.buffers(), strict=True):
        b_ema.copy_(b_live.detach().to(device=b_ema.device, dtype=b_ema.dtype))


def _strip_live_critic_hooks(module: nn.Module) -> None:
    """Remove live ``unified_v22`` record hooks from an isolated EMA critic copy."""
    for mod in module.modules():
        for attr in (
            "_unified_v22_record",
            "_unified_record",
            "_t1c_record",
            "_t2_record",
            "_unified_v22_hook_registered",
            "_unified_v22_gen_hook_registered",
            "_unified_v22_submod_hook_registered",
        ):
            if hasattr(mod, attr):
                delattr(mod, attr)
        for hook_dict_name in ("_forward_pre_hooks", "_forward_hooks"):
            hdict = getattr(mod, hook_dict_name, None)
            if isinstance(hdict, dict):
                drop_ids = [
                    hid
                    for hid, fn in hdict.items()
                    if "_unified_v22_" in getattr(fn, "__name__", "")
                ]
                for hid in drop_ids:
                    hdict.pop(hid, None)


class EMACriticTracker(nn.Module):
    """Checkpointable EMA critic tracker (``EMA-D``) with hook-clean isolated eval copy.

    Tracks an exponential moving average of any critic ``nn.Module`` using either the
    Round-6 warmup ramp ``decay = min(max_decay, (step + 1) / (step + warmup_offset))``
    (default ``max_decay=0.99, warmup_offset=10.0``) or fixed ``decay = max_decay``.

    Preserves ``_fwad_path_is_attn_free``, introduces zero normalization/softmax layers,
    strips live training record hooks so EMA evaluation never mutates live critic state,
    and supports exact ``state_dict()`` / ``load_state_dict()`` continuation.
    """

    def __init__(
        self,
        live_critic: nn.Module,
        *,
        max_decay: float = 0.99,
        use_warmup: bool = True,
        warmup_offset: float = 10.0,
    ) -> None:
        super().__init__()
        md = float(max_decay)
        wo = float(warmup_offset)
        if isinstance(max_decay, bool) or not math.isfinite(md) or md < 0.0 or md > 1.0:
            raise ValueError(f"max_decay must be finite and in [0, 1], got {max_decay!r}")
        if isinstance(warmup_offset, bool) or not math.isfinite(wo) or wo <= 0.0:
            raise ValueError(f"warmup_offset must be finite and positive, got {warmup_offset!r}")
        self.max_decay: float = md
        self.use_warmup: bool = bool(use_warmup)
        self.warmup_offset: float = wo

        ema_copy = copy.deepcopy(live_critic)
        _strip_live_critic_hooks(ema_copy)
        ema_copy.eval()
        for p in ema_copy.parameters():
            p.requires_grad_(False)
        if hasattr(ema_copy, "clear_conditioning_cache"):
            ema_copy.clear_conditioning_cache()

        self.ema_module: nn.Module = ema_copy
        self.register_buffer("num_updates", torch.tensor(0, dtype=torch.long), persistent=True)

    @property
    def _fwad_path_is_attn_free(self) -> bool:
        return bool(getattr(self.ema_module, "_fwad_path_is_attn_free", False))

    @property
    def updates(self) -> int:
        return int(self.num_updates.item())

    def compute_decay(self, step: int) -> float:
        """Compute EMA decay for 1-indexed update count ``step``."""
        if not self.use_warmup:
            return self.max_decay
        s = max(1, int(step))
        return float(min(self.max_decay, float(s + 1) / (float(s) + self.warmup_offset)))

    @torch.no_grad()
    def update(self, live_critic: nn.Module, *, decay: Optional[float] = None) -> float:
        """Advance EMA weights by one step from ``live_critic`` and return the applied decay."""
        next_step = self.updates + 1
        eff_decay = self.compute_decay(next_step) if decay is None else float(decay)
        update_ema_module(self.ema_module, live_critic, eff_decay)
        self.num_updates.fill_(next_step)
        if hasattr(self.ema_module, "clear_conditioning_cache"):
            self.ema_module.clear_conditioning_cache()
        return eff_decay

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Evaluate the tracked EMA critic directly (preserves ``fwAD`` dual tensors)."""
        return self.ema_module(*args, **kwargs)

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if int(self.num_updates.item()) < 0:
            error_msgs.append(f"num_updates must be >= 0, got {int(self.num_updates.item())}")
        self.ema_module.eval()
        for p in self.ema_module.parameters():
            p.requires_grad_(False)
        if hasattr(self.ema_module, "clear_conditioning_cache"):
            self.ema_module.clear_conditioning_cache()


@dataclass
class BestOfKSelection:
    """Result of ``select_best_of_k_candidates``."""

    selected: torch.Tensor
    best_idx: torch.Tensor
    tau: torch.Tensor


@torch.no_grad()
def select_topk_median_gap_gumbel(
    s_cond: torch.Tensor,
    s_man: Optional[torch.Tensor] = None,
    *,
    top_k_man: int = 7,
    gap_mult: float = 5.5,
    tau_max: float = 5.5,
    top_n: int = 7,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shift-invariant, zero-softmax within-draw ``topk(s_m)`` + lower-median Median-Gap Gumbel-Max selection.

    1. When ``s_man`` is provided: filters each row to its top ``kk = min(top_k_man, K)``
       manifold-ranked draws via ``tm_idx = topk(s_man, k=kk, dim=1)`` (100% invariant to
       relativistic score shifts ``s_man + c``) and gathers ``sc_sub = s_cond.gather(1, tm_idx)``.
       When ``s_man`` is ``None``: evaluates all ``K`` draws directly.
    2. Scale- and shift-invariant lower-median Median-Gap Gumbel-Max over ``sc_sub``:
       sorts top ``min(top_n, kk)`` values descending, computes adjacent non-negative gaps
       ``vals[:, :-1] - vals[:, 1:]``, takes the exact lower median
       ``sorted_gaps[:, (g_len - 1) // 2]``, sets ``tau = clamp(gap_mult * med_gap, 0.0, tau_max)``,
       adds explicit-RNG Gumbel noise ``-log(-log(u))`` (``u in (1e-6, 1 - 1e-6)``), and picks
       ``argmax`` (strictly 0 softmax!).

    Automatically collapses to ``tau -> 0`` exact greedy on Dirac / deterministic / unique-winner
    score distributions while preserving multimodal diversity when multiple draws compete.
    """
    if s_cond.ndim != 2:
        raise ValueError(f"s_cond must have shape [B, K], got {tuple(s_cond.shape)}")
    bsz, k_eff = int(s_cond.shape[0]), int(s_cond.shape[1])
    if k_eff < 1:
        raise ValueError(f"K must be >= 1, got {k_eff}")
    if s_man is not None and tuple(s_man.shape) != (bsz, k_eff):
        raise ValueError(f"s_man shape {tuple(s_man.shape)} must match s_cond shape {(bsz, k_eff)}")

    dev, dt = s_cond.device, s_cond.dtype
    if bsz == 0:
        return (
            torch.empty((0,), device=dev, dtype=torch.long),
            torch.empty((0,), device=dev, dtype=dt),
        )
    if k_eff == 1:
        return (
            torch.zeros((bsz,), device=dev, dtype=torch.long),
            torch.zeros((bsz,), device=dev, dtype=dt),
        )

    if s_man is not None:
        kk = max(1, min(int(top_k_man), k_eff))
        tm_idx: Optional[torch.Tensor] = torch.topk(
            s_man, k=kk, dim=1, largest=True, sorted=True
        ).indices
        sc_sub = s_cond.gather(1, tm_idx)
    else:
        kk = k_eff
        tm_idx = None
        sc_sub = s_cond

    gm = float(gap_mult)
    tmax = float(tau_max)
    if kk < 2 or gm <= 0.0 or tmax <= 0.0:
        local_idx = sc_sub.argmax(dim=1)
        best_idx = tm_idx.gather(1, local_idx.unsqueeze(1)).squeeze(1) if tm_idx is not None else local_idx
        return best_idx, torch.zeros((bsz,), device=dev, dtype=dt)

    n_top = min(kk, max(2, int(top_n)))
    vals = torch.topk(sc_sub, k=n_top, dim=1, largest=True, sorted=True).values
    gaps = (vals[:, :-1] - vals[:, 1:]).clamp_min(0.0)
    sorted_gaps = torch.sort(gaps, dim=1).values
    g_len = int(sorted_gaps.shape[1])
    # Exact lower median (matches torch.Tensor.median(dim=1).values; avoids right-skew inflation on even g_len)
    med_gap = sorted_gaps[:, (g_len - 1) // 2]

    tau = (gm * med_gap).clamp(0.0, tmax)
    tau = torch.where(torch.isfinite(tau), tau, torch.zeros_like(tau))

    g_dev = generator.device if generator is not None else dev
    u = torch.empty((bsz, kk), device=g_dev, dtype=torch.float32).uniform_(
        1e-6, 1.0 - 1e-6, generator=generator
    )
    gumbel = (-torch.log(-torch.log(u))).to(device=dev, dtype=dt)
    # Center per-row before adding Gumbel noise to avoid ULP cancellation under huge relativistic offsets.
    sc_max = sc_sub.amax(dim=1, keepdim=True)
    sc_centered = torch.where(torch.isfinite(sc_max), sc_sub - sc_max, sc_sub)
    local_idx = (sc_centered + tau.unsqueeze(1) * gumbel).argmax(dim=1)
    best_idx = tm_idx.gather(1, local_idx.unsqueeze(1)).squeeze(1) if tm_idx is not None else local_idx
    return best_idx, tau


@torch.no_grad()
def select_best_of_k_candidates(
    candidates: torch.Tensor,
    s_cond: torch.Tensor,
    s_man: Optional[torch.Tensor] = None,
    *,
    top_k_man: int = 7,
    gap_mult: float = 5.5,
    tau_max: float = 5.5,
    top_n: int = 7,
    generator: Optional[torch.Generator] = None,
) -> BestOfKSelection:
    """Gather winning candidates from ``candidates: [B, K, ...]`` via shift-invariant Median-Gap Gumbel-Max."""
    if candidates.ndim < 2:
        raise ValueError(f"candidates must have shape [B, K, ...], got {tuple(candidates.shape)}")
    bsz, k_eff = int(candidates.shape[0]), int(candidates.shape[1])
    if tuple(s_cond.shape) != (bsz, k_eff):
        raise ValueError(f"s_cond shape {tuple(s_cond.shape)} must match candidates[:2] {(bsz, k_eff)}")
    best_idx, tau = select_topk_median_gap_gumbel(
        s_cond,
        s_man,
        top_k_man=top_k_man,
        gap_mult=gap_mult,
        tau_max=tau_max,
        top_n=top_n,
        generator=generator,
    )
    row_idx = torch.arange(bsz, device=candidates.device, dtype=torch.long)
    selected = candidates[row_idx, best_idx.to(device=candidates.device)]
    return BestOfKSelection(selected=selected, best_idx=best_idx, tau=tau)


__all__ = [
    "BestOfKSelection",
    "BoundedZCAWhitener",
    "EMACriticTracker",
    "EmpiricalSupportRebalancer",
    "JointFiberLaguerreCritic",
    "JointFiberProjector",
    "JointFiberRealRing",
    "PMIContrastOutput",
    "SupportRebalanceStats",
    "ZeroNormResBlock",
    "compute_empirical_support_stats",
    "compute_pmi_diff_mask",
    "compute_support_balanced_man_weight",
    "conditional_pmi_critic_loss",
    "convex_pmi_contrast_loss",
    "mix_pmi_penalty_negatives",
    "pmi_mismatched_contrast_loss",
    "select_best_of_k_candidates",
    "select_topk_median_gap_gumbel",
    "update_ema_module",
]
