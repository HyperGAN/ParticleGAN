"""Composable anti-collapse diversity regularization for simplex / categorical particle generators.

Designed for pure zero-norm HNDL particle generators whose ``forward()`` emits raw,
unbounded logits ``[..., K, C]`` over ``C`` categories across ``K`` particles:

- **Never alters generator ``forward()``**: applied strictly inside the training loss on
  raw unbounded logits so zero-norm unbounded linear-head invariants stay intact.
- **Zero-norm & zero-SwiGLU**: stateless pure-PyTorch arithmetic with zero normalization
  layers, zero SwiGLU activations, zero RNG draws, and zero ``svd``/``eigh``/``pinv``/
  ``autograd.grad`` calls.
- **Machine-precision FP64 ``fwAD`` parity (``< 1e-10``)**: avoids PyTorch's inplace
  ``fwAD + .backward()`` softmax hazard and uses smooth ``C^inf`` / ``C^1`` primitives
  (out-of-place elementary softmax/log-softmax, Charbonnier smooth L1, convex-mixture
  forward KL, mean-LogSumExp smooth peak, and split-hinge quadratic logit box) so forward-
  mode AD matches reverse-mode autograd, finite differences, and ``fwAD + .backward()``
  even at exact particle ties or collapse boundaries.

Composable terms (all individually weighted via :class:`SimplexDiversityConfig`):
1. Pairwise simplex L1 (Total Variation) repulsion across the ``K`` particles.
2. Pairwise cosine similarity repulsion across the ``K`` particles.
3. Forward-KL marginal coverage ``KL(target || mean_p)`` (default ``target = Uniform``).
4. Per-category mean-share floor coverage.
5. Per-category peak-champion coverage (every category strongly featured in ``>= 1`` particle).
6. Per-particle normalized entropy moderation (prevents both 1-category collapse and flat
   uniform blobs).
7. Smooth quadratic logit box anchor ``max(0, |z| - B)^2`` (inactive inside ``[-B, B]``).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch import nn


def _validate_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


@dataclass(frozen=True)
class SimplexDiversityConfig:
    """Validated configuration for composable simplex / categorical particle diversity loss.

    Default weights and margins match the anti-collapse recipe validated across multi-wave
    adversarial composition-generator training (keeping full-roster coverage and high
    marginal entropy with zero dead categories while preserving unbounded generator heads).
    """

    # Global multiplier (0.0 cleanly disables the regularizer)
    weight: float = 1.0
    # Softmax temperature applied inside the loss: probs = softmax(logits / temperature)
    temperature: float = 1.5

    # 1. Pairwise simplex L1 (Total Variation) repulsion across K particles
    l1_weight: float = 1.2
    l1_margin: float = 0.42
    l1_eps: float = 1e-6

    # 2. Pairwise cosine similarity repulsion across K particles
    cosine_weight: float = 0.6
    cosine_margin: float = 0.55
    cosine_eps: float = 1e-12

    # 3. Forward-KL marginal coverage KL(target || mean_p)
    kl_weight: float = 0.8
    kl_eps: float = 1e-6

    # 4. Per-category mean-share floor coverage
    floor_weight: float = 1.0
    floor_ratio: float = 0.55

    # 5. Per-category peak-champion coverage
    peak_weight: float = 0.8
    peak_ratio: float = 1.5
    peak_cap: float = 0.32
    peak_beta: float = 40.0

    # 6. Per-particle normalized entropy moderation
    entropy_weight: float = 0.5
    min_entropy: float = 0.28
    max_entropy: float = 0.92
    upper_entropy_scale: float = 0.30

    # 7. Smooth quadratic logit box anchor (inactive inside [-logit_bound, +logit_bound])
    box_weight: float = 0.15
    logit_bound: float = 2.5

    # Diagnostic dead-category threshold: mean_p_c < dead_share_ratio * target_q_c
    dead_share_ratio: float = 0.05

    def __post_init__(self) -> None:
        for f in fields(self):
            coerced = _validate_finite_float(f.name, getattr(self, f.name))
            object.__setattr__(self, f.name, coerced)

        for name in (
            "weight",
            "l1_weight",
            "cosine_weight",
            "kl_weight",
            "floor_weight",
            "peak_weight",
            "entropy_weight",
            "upper_entropy_scale",
            "box_weight",
            "peak_ratio",
            "logit_bound",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be nonnegative, got {getattr(self, name)!r}")

        for name in ("temperature", "l1_eps", "cosine_eps", "peak_beta"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be strictly positive, got {getattr(self, name)!r}")

        if not (0.0 <= self.l1_margin <= 1.0):
            raise ValueError(f"l1_margin must lie in [0, 1], got {self.l1_margin!r}")
        if not (-1.0 <= self.cosine_margin <= 1.0):
            raise ValueError(f"cosine_margin must lie in [-1, 1], got {self.cosine_margin!r}")
        if not (0.0 < self.kl_eps < 1.0):
            raise ValueError(f"kl_eps must lie strictly in (0, 1), got {self.kl_eps!r}")
        if not (0.0 <= self.floor_ratio <= 1.0):
            raise ValueError(f"floor_ratio must lie in [0, 1], got {self.floor_ratio!r}")
        if not (0.0 <= self.peak_cap <= 1.0):
            raise ValueError(f"peak_cap must lie in [0, 1], got {self.peak_cap!r}")
        if not (0.0 <= self.min_entropy <= 1.0):
            raise ValueError(f"min_entropy must lie in [0, 1], got {self.min_entropy!r}")
        if not (0.0 <= self.max_entropy <= 1.0):
            raise ValueError(f"max_entropy must lie in [0, 1], got {self.max_entropy!r}")
        if self.min_entropy > self.max_entropy:
            raise ValueError(
                f"min_entropy ({self.min_entropy!r}) must be <= max_entropy ({self.max_entropy!r})"
            )
        if not (0.0 <= self.dead_share_ratio <= 1.0):
            raise ValueError(f"dead_share_ratio must lie in [0, 1], got {self.dead_share_ratio!r}")

    @classmethod
    def zero(cls) -> SimplexDiversityConfig:
        """Return a disabled zero-weight configuration (semantic no-op control)."""
        return cls(
            weight=0.0,
            l1_weight=0.0,
            cosine_weight=0.0,
            kl_weight=0.0,
            floor_weight=0.0,
            peak_weight=0.0,
            entropy_weight=0.0,
            box_weight=0.0,
        )

    @classmethod
    def only(cls, **overrides: float) -> SimplexDiversityConfig:
        """Build a config with all term weights set to 0.0 except those explicitly supplied."""
        params: dict[str, Any] = {
            "l1_weight": 0.0,
            "cosine_weight": 0.0,
            "kl_weight": 0.0,
            "floor_weight": 0.0,
            "peak_weight": 0.0,
            "entropy_weight": 0.0,
            "box_weight": 0.0,
        }
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, float]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SimplexDiversityConfig:
        """Deserialize configuration from a mapping, failing closed on unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(f"data must be a mapping, got {type(data).__name__}")
        valid_names = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_names)
        if unknown:
            raise ValueError(f"Unknown SimplexDiversityConfig field(s): {', '.join(unknown)}")
        return cls(**dict(data))


@dataclass(frozen=True)
class SimplexDiversityOutput:
    """Structured output carrying differentiable loss, unweighted terms, and detached diagnostics."""

    loss: torch.Tensor
    l1_repulsion: torch.Tensor
    cosine_repulsion: torch.Tensor
    marginal_kl: torch.Tensor
    floor_coverage: torch.Tensor
    peak_coverage: torch.Tensor
    entropy_moderation: torch.Tensor
    logit_box: torch.Tensor
    diagnostics: dict[str, torch.Tensor]

    def terms_dict(self) -> dict[str, torch.Tensor]:
        """Return the unweighted differentiable term tensors keyed by canonical term name."""
        return {
            "l1_repulsion": self.l1_repulsion,
            "cosine_repulsion": self.cosine_repulsion,
            "marginal_kl": self.marginal_kl,
            "floor_coverage": self.floor_coverage,
            "peak_coverage": self.peak_coverage,
            "entropy_moderation": self.entropy_moderation,
            "logit_box": self.logit_box,
        }

    def diagnostics_float(self) -> dict[str, float]:
        """Materialize detached diagnostics as host Python floats (triggers device sync if on GPU)."""
        return {k: float(v.item()) for k, v in self.diagnostics.items()}


_CONFIG_FIELD_NAMES = frozenset(f.name for f in fields(SimplexDiversityConfig))


def _resolve_config(
    config: SimplexDiversityConfig | None,
    overrides: Mapping[str, Any],
) -> SimplexDiversityConfig:
    if config is not None and not isinstance(config, SimplexDiversityConfig):
        raise TypeError(f"config must be SimplexDiversityConfig or None, got {type(config).__name__}")
    base = config if config is not None else SimplexDiversityConfig()
    if not overrides:
        return base
    unknown = sorted(set(overrides.keys()) - _CONFIG_FIELD_NAMES)
    if unknown:
        raise TypeError(f"Unexpected SimplexDiversityConfig parameter(s): {', '.join(unknown)}")
    return replace(base, **overrides)


def _validate_and_prepare_inputs(
    logits: torch.Tensor,
    category_mask: torch.Tensor | None,
    category_weights: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.dtype,
    tuple[int, ...],
    int,
    int,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    """Fail-closed validation and broadcasting preparation for logits, masks, and target weights."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}")
    if not logits.is_floating_point():
        raise ValueError(f"logits must be a floating-point tensor, got dtype {logits.dtype}")
    if logits.ndim < 2:
        raise ValueError(
            f"logits must have at least 2 dimensions [..., K, C], got shape {tuple(logits.shape)}"
        )
    if logits.numel() == 0:
        raise ValueError(f"logits must be nonempty in every dimension, got shape {tuple(logits.shape)}")

    lead_shape = tuple(int(d) for d in logits.shape[:-2])
    k = int(logits.shape[-2])
    c = int(logits.shape[-1])
    calc_dtype = torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
    logits_c = logits if logits.dtype == calc_dtype else logits.to(dtype=calc_dtype)
    expected_lead_c = lead_shape + (c,)

    mask_lead: torch.Tensor | None = None
    mask_full: torch.Tensor | None = None
    active_count: torch.Tensor | None = None

    if category_mask is not None:
        if not isinstance(category_mask, torch.Tensor):
            raise TypeError(f"category_mask must be a torch.Tensor, got {type(category_mask).__name__}")
        if category_mask.dtype != torch.bool:
            raise ValueError(f"category_mask must have dtype torch.bool, got {category_mask.dtype}")
        if category_mask.device != logits.device:
            raise ValueError(
                f"category_mask device ({category_mask.device}) must match logits device ({logits.device})"
            )
        m_shape = tuple(int(d) for d in category_mask.shape)
        if m_shape == (c,):
            mask_lead = category_mask.expand(expected_lead_c) if lead_shape else category_mask
        elif m_shape == expected_lead_c:
            mask_lead = category_mask
        else:
            raise ValueError(
                f"category_mask must have shape {(c,)} or {expected_lead_c}, got {m_shape}"
            )
        active_count = mask_lead.sum(dim=-1)
        if bool((active_count == 0).any().item()):
            raise ValueError("category_mask must leave at least one active category in every slice")
        mask_full = mask_lead.unsqueeze(-2).expand(lead_shape + (k, c))

    if category_weights is not None:
        if not isinstance(category_weights, torch.Tensor):
            raise TypeError(
                f"category_weights must be a torch.Tensor, got {type(category_weights).__name__}"
            )
        if not category_weights.is_floating_point():
            raise ValueError(
                f"category_weights must be a floating-point tensor, got dtype {category_weights.dtype}"
            )
        if category_weights.device != logits.device:
            raise ValueError(
                f"category_weights device ({category_weights.device}) must match logits device ({logits.device})"
            )
        w_shape = tuple(int(d) for d in category_weights.shape)
        if w_shape == (c,):
            w_raw = category_weights.expand(expected_lead_c) if lead_shape else category_weights
        elif w_shape == expected_lead_c:
            w_raw = category_weights
        else:
            raise ValueError(
                f"category_weights must have shape {(c,)} or {expected_lead_c}, got {w_shape}"
            )
        w_det = fwAD.unpack_dual(w_raw)[0].detach().to(dtype=calc_dtype)
        if not bool(torch.isfinite(w_det).all().item()):
            raise ValueError("category_weights must be finite")
        if bool((w_det < 0.0).any().item()):
            raise ValueError("category_weights must be nonnegative")
        if mask_lead is not None:
            w_eff = torch.where(mask_lead, w_det, torch.zeros_like(w_det))
        else:
            w_eff = w_det
        w_sum = w_eff.sum(dim=-1, keepdim=True)
        if bool((w_sum <= 0.0).any().item()):
            raise ValueError("category_weights must have strictly positive sum over active categories")
        target_q = w_eff / w_sum
        valid_q = (target_q > 0.0) if mask_lead is None else (mask_lead & (target_q > 0.0))
    else:
        if mask_lead is None:
            target_q = torch.full(
                expected_lead_c,
                1.0 / float(c),
                device=logits.device,
                dtype=calc_dtype,
            )
            valid_q = torch.ones(expected_lead_c, device=logits.device, dtype=torch.bool)
        else:
            assert active_count is not None
            target_q = mask_lead.to(dtype=calc_dtype) / active_count.unsqueeze(-1).to(dtype=calc_dtype)
            valid_q = mask_lead

    return (
        logits_c,
        calc_dtype,
        lead_shape,
        k,
        c,
        mask_lead,
        mask_full,
        active_count,
        target_q,
        valid_q,
    )


def _stable_softmax_and_log_softmax(
    scaled_logits: torch.Tensor,
    mask_full: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place elementary softmax + log-softmax safe under ``fwAD`` AND ``fwAD + .backward()``.

    PyTorch's native ``F.softmax`` / ``torch.softmax`` triggers an inplace version error when
    differentiated through ``fwAD`` followed by reverse-mode ``.backward()``. Using pure
    out-of-place shifted exponentials eliminates that hazard and stays exact to machine
    precision in FP64 with exact zero gradients/tangents on masked-out entries.
    """
    primal_scaled = fwAD.unpack_dual(scaled_logits)[0].detach()
    if mask_full is None:
        shift = primal_scaled.amax(dim=-1, keepdim=True)
        shifted = scaled_logits - shift
        exp_s = torch.exp(shifted)
        denom = exp_s.sum(dim=-1, keepdim=True)
        probs = exp_s / denom
        log_probs = shifted - torch.log(denom)
        return probs, log_probs

    zero = scaled_logits.new_zeros(())
    neg_inf = torch.full_like(primal_scaled, float("-inf"))
    shift = torch.where(mask_full, primal_scaled, neg_inf).amax(dim=-1, keepdim=True)
    safe_scaled = torch.where(mask_full, scaled_logits, zero)
    shifted = torch.where(mask_full, safe_scaled - shift, zero)
    exp_s = torch.where(mask_full, torch.exp(shifted), zero)
    denom = exp_s.sum(dim=-1, keepdim=True)
    probs = exp_s / denom
    log_probs = torch.where(mask_full, shifted - torch.log(denom), zero)
    return probs, log_probs


def _compute_core(
    logits: torch.Tensor,
    *,
    cfg: SimplexDiversityConfig,
    category_mask: torch.Tensor | None,
    category_weights: torch.Tensor | None,
    compute_all_terms_and_diagnostics: bool,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    dict[str, torch.Tensor] | None,
]:
    (
        logits_c,
        calc_dtype,
        _lead_shape,
        k,
        c,
        mask_lead,
        mask_full,
        active_count,
        target_q,
        valid_q,
    ) = _validate_and_prepare_inputs(logits, category_mask, category_weights)

    zero_connected = logits_c.reshape(-1)[:0].sum()
    any_term_active = (
        cfg.weight > 0.0
        and (
            cfg.l1_weight > 0.0
            or cfg.cosine_weight > 0.0
            or cfg.kl_weight > 0.0
            or cfg.floor_weight > 0.0
            or cfg.peak_weight > 0.0
            or cfg.entropy_weight > 0.0
            or cfg.box_weight > 0.0
        )
    )

    if not compute_all_terms_and_diagnostics and not any_term_active:
        return zero_connected, None, None

    need_l1 = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.l1_weight > 0.0)
    need_cos = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.cosine_weight > 0.0)
    need_kl = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.kl_weight > 0.0)
    need_floor = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.floor_weight > 0.0)
    need_peak = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.peak_weight > 0.0)
    need_ent = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.entropy_weight > 0.0)
    need_box = compute_all_terms_and_diagnostics or (cfg.weight > 0.0 and cfg.box_weight > 0.0)
    need_probs = need_l1 or need_cos or need_kl or need_floor or need_peak or need_ent

    zero_const = logits_c.new_zeros(())
    one_const = logits_c.new_ones(())
    multi_cat_f: torch.Tensor | None = None
    if mask_lead is not None:
        assert active_count is not None
        multi_cat_f = (active_count >= 2).to(dtype=calc_dtype)

    probs: torch.Tensor | None = None
    log_probs: torch.Tensor | None = None
    if need_probs:
        probs, log_probs = _stable_softmax_and_log_softmax(logits_c / cfg.temperature, mask_full)

    # 1 & 2. Pairwise simplex L1 (TV) repulsion + pairwise cosine repulsion across K particles
    l1_repulsion = zero_connected
    cosine_repulsion = zero_connected
    if (need_l1 or need_cos) and k >= 2 and c >= 2:
        assert probs is not None
        eye = torch.eye(k, device=logits_c.device, dtype=torch.bool)
        off_f = (~eye).to(dtype=calc_dtype)
        num_pairs = float(k * (k - 1))

        if need_l1:
            delta = probs.unsqueeze(-2) - probs.unsqueeze(-3)  # [..., K, K, C]
            eps = cfg.l1_eps
            smooth_abs = torch.sqrt(delta.square() + (eps * eps)) - eps
            if mask_lead is not None:
                smooth_abs = smooth_abs * mask_lead.unsqueeze(-2).unsqueeze(-2).to(dtype=calc_dtype)
            pair_l1 = 0.5 * smooth_abs.sum(dim=-1)
            l1_slice = (F.relu(cfg.l1_margin - pair_l1).square() * off_f).sum(dim=(-1, -2)) / num_pairs
            if multi_cat_f is not None:
                l1_slice = l1_slice * multi_cat_f
            l1_repulsion = l1_slice.mean()

        if need_cos:
            cos_eps_sq = cfg.cosine_eps * cfg.cosine_eps
            p_norm = torch.sqrt(probs.square().sum(dim=-1, keepdim=True) + cos_eps_sq)
            p_unit = probs / p_norm
            cos_mat = torch.matmul(p_unit, p_unit.transpose(-1, -2))
            cos_slice = (F.relu(cos_mat - cfg.cosine_margin).square() * off_f).sum(dim=(-1, -2)) / num_pairs
            if multi_cat_f is not None:
                cos_slice = cos_slice * multi_cat_f
            cosine_repulsion = cos_slice.mean()

    # 3 & 4. Forward-KL marginal coverage KL(target || mean_p) + per-category floor coverage
    marginal_kl = zero_connected
    floor_coverage = zero_connected
    mean_p: torch.Tensor | None = None
    q_safe: torch.Tensor | None = None
    if (need_kl or need_floor or need_peak) and c >= 2:
        q_safe = torch.where(valid_q, target_q, one_const)
    if (need_kl or need_floor or compute_all_terms_and_diagnostics) and probs is not None:
        mean_p = probs.mean(dim=-2)  # [..., C]

    if need_kl and c >= 2:
        assert mean_p is not None and q_safe is not None
        # Smooth convex mixture ratio: ((1 - eps) * mean_p + eps * target_q) / target_q
        # Exact 1.0 (KL == 0.0) when mean_p == target_q; strictly >= kl_eps > 0 everywhere.
        kl_eps = cfg.kl_eps
        ratio = torch.where(valid_q, (1.0 - kl_eps) * (mean_p / q_safe) + kl_eps, one_const)
        kl_terms = torch.where(valid_q, -target_q * torch.log(ratio), zero_const)
        kl_slice = kl_terms.sum(dim=-1)
        if multi_cat_f is not None:
            kl_slice = kl_slice * multi_cat_f
        marginal_kl = kl_slice.mean()

    if need_floor and c >= 2:
        assert mean_p is not None and q_safe is not None
        rel_mean = torch.where(valid_q, mean_p / q_safe, zero_const)
        floor_terms = torch.where(valid_q, target_q * F.relu(cfg.floor_ratio - rel_mean).square(), zero_const)
        floor_slice = floor_terms.sum(dim=-1)
        if multi_cat_f is not None:
            floor_slice = floor_slice * multi_cat_f
        floor_coverage = floor_slice.mean()

    # 5. Per-category peak-champion coverage (smooth mean-LogSumExp over K particles)
    peak_coverage = zero_connected
    if need_peak and c >= 2:
        assert probs is not None and q_safe is not None
        primal_p = fwAD.unpack_dual(probs)[0].detach()
        p_shift = primal_p.amax(dim=-2, keepdim=True)
        beta = cfg.peak_beta
        peak_smooth = p_shift.squeeze(-2) + torch.log(torch.exp(beta * (probs - p_shift)).mean(dim=-2)) / beta
        peak_tgt = torch.minimum(torch.full_like(target_q, cfg.peak_cap), cfg.peak_ratio * target_q)
        inv_q = torch.where(valid_q, 1.0 / q_safe, zero_const)
        peak_terms = torch.where(valid_q, F.relu(peak_tgt - peak_smooth).square() * inv_q, zero_const)
        peak_slice = peak_terms.sum(dim=-1)
        if multi_cat_f is not None:
            peak_slice = peak_slice * multi_cat_f
        peak_coverage = peak_slice.mean()

    # 6. Per-particle normalized entropy moderation
    entropy_moderation = zero_connected
    if need_ent and c >= 2:
        assert probs is not None and log_probs is not None
        raw_ent = -(probs * log_probs).sum(dim=-1)  # [..., K]
        if mask_lead is None:
            norm_ent = raw_ent / math.log(float(c))
            ent_slice = (
                F.relu(cfg.min_entropy - norm_ent).square()
                + cfg.upper_entropy_scale * F.relu(norm_ent - cfg.max_entropy).square()
            ).mean(dim=-1)
        else:
            assert active_count is not None and multi_cat_f is not None
            safe_count = active_count.clamp_min(2).to(dtype=calc_dtype).unsqueeze(-1)
            norm_ent = raw_ent / torch.log(safe_count)
            ent_slice = (
                F.relu(cfg.min_entropy - norm_ent).square()
                + cfg.upper_entropy_scale * F.relu(norm_ent - cfg.max_entropy).square()
            ).mean(dim=-1) * multi_cat_f
        entropy_moderation = ent_slice.mean()

    # 7. Smooth quadratic logit box anchor: max(0, |z| - B)^2 == max(0, z - B)^2 + max(0, -z - B)^2
    logit_box = zero_connected
    if need_box:
        bound = cfg.logit_bound
        box_elem = F.relu(logits_c - bound).square() + F.relu(-logits_c - bound).square()
        if mask_full is None:
            logit_box = box_elem.mean()
        else:
            assert active_count is not None
            mask_full_f = mask_full.to(dtype=calc_dtype)
            active_f = active_count.to(dtype=calc_dtype).unsqueeze(-1)
            logit_box = ((box_elem * mask_full_f).sum(dim=-1) / active_f).mean()

    # Compose total weighted loss
    if not any_term_active:
        total = zero_connected
    else:
        weighted_terms = []
        if cfg.l1_weight > 0.0:
            weighted_terms.append(cfg.l1_weight * l1_repulsion)
        if cfg.cosine_weight > 0.0:
            weighted_terms.append(cfg.cosine_weight * cosine_repulsion)
        if cfg.kl_weight > 0.0:
            weighted_terms.append(cfg.kl_weight * marginal_kl)
        if cfg.floor_weight > 0.0:
            weighted_terms.append(cfg.floor_weight * floor_coverage)
        if cfg.peak_weight > 0.0:
            weighted_terms.append(cfg.peak_weight * peak_coverage)
        if cfg.entropy_weight > 0.0:
            weighted_terms.append(cfg.entropy_weight * entropy_moderation)
        if cfg.box_weight > 0.0:
            weighted_terms.append(cfg.box_weight * logit_box)
        acc = weighted_terms[0]
        for term in weighted_terms[1:]:
            acc = acc + term
        total = cfg.weight * acc if cfg.weight != 1.0 else acc

    if not compute_all_terms_and_diagnostics:
        return total, None, None

    # Detached diagnostics on primals only (zero GPU sync, zero dual/autograd graph overhead)
    with torch.no_grad():
        assert probs is not None and log_probs is not None and mean_p is not None
        logits_det = fwAD.unpack_dual(logits_c)[0].detach()
        probs_det = fwAD.unpack_dual(probs)[0].detach()
        log_probs_det = fwAD.unpack_dual(log_probs)[0].detach()
        mean_p_det = fwAD.unpack_dual(mean_p)[0].detach()
        zero_det = logits_det.new_zeros(())
        one_det = logits_det.new_ones(())

        # Active category entropy metrics
        if c >= 2:
            if mask_lead is None:
                log_c_val = math.log(float(c))
                mp_safe = mean_p_det.clamp_min(1e-30)
                m_ent_diag = (-(mean_p_det * torch.log(mp_safe)).sum(dim=-1) / log_c_val).mean()
                p_ent_diag = (-(probs_det * log_probs_det).sum(dim=-1) / log_c_val).mean()
            else:
                assert active_count is not None and multi_cat_f is not None
                safe_cnt = active_count.clamp_min(2).to(dtype=calc_dtype)
                log_cnt = torch.log(safe_cnt)
                mp_safe = torch.where(mask_lead, mean_p_det.clamp_min(1e-30), one_det)
                m_ent_slice = -(torch.where(mask_lead, mean_p_det * torch.log(mp_safe), zero_det)).sum(dim=-1)
                m_ent_diag = ((m_ent_slice / log_cnt) * multi_cat_f).mean()
                p_ent_slice = -(probs_det * log_probs_det).sum(dim=-1).mean(dim=-1)
                p_ent_diag = ((p_ent_slice / log_cnt) * multi_cat_f).mean()
        else:
            m_ent_diag = zero_det
            p_ent_diag = zero_det

        # Dead category count and minimum shares over target support
        dead_thresh = cfg.dead_share_ratio * target_q
        dead_categories = (valid_q & (mean_p_det < dead_thresh)).to(dtype=calc_dtype).sum(dim=-1).mean()
        min_mean_share = torch.where(valid_q, mean_p_det, one_det).amin()
        exact_peak = probs_det.amax(dim=-2)
        min_peak_share = torch.where(valid_q, exact_peak, one_det).amin()

        # Exact pairwise simplex L1 & cosine averages
        if k >= 2 and c >= 2:
            eye_d = torch.eye(k, device=logits_det.device, dtype=torch.bool)
            off_fd = (~eye_d).to(dtype=calc_dtype)
            num_pairs_d = float(k * (k - 1))
            exact_l1 = 0.5 * (probs_det.unsqueeze(-2) - probs_det.unsqueeze(-3)).abs().sum(dim=-1)
            l1_diag_slice = (exact_l1 * off_fd).sum(dim=(-1, -2)) / num_pairs_d
            p_n = torch.sqrt(probs_det.square().sum(dim=-1, keepdim=True) + (cfg.cosine_eps * cfg.cosine_eps))
            p_u = probs_det / p_n
            cos_d = torch.matmul(p_u, p_u.transpose(-1, -2))
            cos_diag_slice = (cos_d * off_fd).sum(dim=(-1, -2)) / num_pairs_d
            if multi_cat_f is not None:
                l1_diag_slice = l1_diag_slice * multi_cat_f
                cos_diag_slice = cos_diag_slice * multi_cat_f
            mean_pairwise_l1 = l1_diag_slice.mean()
            mean_pairwise_cosine = cos_diag_slice.mean()
        else:
            mean_pairwise_l1 = zero_det
            mean_pairwise_cosine = zero_det

        # Logit box conditioning diagnostics
        abs_logits = logits_det.abs()
        if mask_full is None:
            max_abs_logit = abs_logits.amax()
            outside_box_fraction = (abs_logits > cfg.logit_bound).to(dtype=calc_dtype).mean()
        else:
            assert active_count is not None
            max_abs_logit = torch.where(mask_full, abs_logits, zero_det).amax()
            active_f = active_count.to(dtype=calc_dtype).unsqueeze(-1)
            outside_box_fraction = (
                ((abs_logits > cfg.logit_bound) & mask_full).to(dtype=calc_dtype).sum(dim=-1) / active_f
            ).mean()

        diagnostics: dict[str, torch.Tensor] = {
            "marginal_entropy": m_ent_diag,
            "mean_particle_entropy": p_ent_diag,
            "dead_categories": dead_categories,
            "min_mean_share": min_mean_share,
            "min_peak_share": min_peak_share,
            "mean_pairwise_l1": mean_pairwise_l1,
            "mean_pairwise_cosine": mean_pairwise_cosine,
            "max_abs_logit": max_abs_logit,
            "outside_box_fraction": outside_box_fraction,
        }

    terms = (
        l1_repulsion,
        cosine_repulsion,
        marginal_kl,
        floor_coverage,
        peak_coverage,
        entropy_moderation,
        logit_box,
    )
    return total, terms, diagnostics


def evaluate_simplex_diversity(
    logits: torch.Tensor,
    *,
    config: SimplexDiversityConfig | None = None,
    category_mask: torch.Tensor | None = None,
    category_weights: torch.Tensor | None = None,
    **overrides: Any,
) -> SimplexDiversityOutput:
    """Compute the full simplex particle diversity loss, unweighted terms, and detached diagnostics.

    Args:
        logits: Unbounded categorical particle logits of shape ``[..., K, C]`` where ``K`` is the
            number of particles per slice and ``C`` is the number of categories.
        config: Optional :class:`SimplexDiversityConfig`. Defaults to the calibrated full recipe.
        category_mask: Optional boolean tensor of shape ``[C]`` or ``[..., C]`` marking active
            categories. Masked-out categories receive zero probability and zero gradient/tangent.
        category_weights: Optional nonnegative floating tensor of shape ``[C]`` or ``[..., C]``
            defining target marginal coverage weights (normalized over active categories; defaults
            to uniform ``1 / C_active``).
        **overrides: Optional keyword overrides matching :class:`SimplexDiversityConfig` fields.

    Returns:
        :class:`SimplexDiversityOutput` containing differentiable ``loss``, all 7 unweighted term
        tensors, and detached scalar ``diagnostics``.
    """
    cfg = _resolve_config(config, overrides)
    total, terms, diagnostics = _compute_core(
        logits,
        cfg=cfg,
        category_mask=category_mask,
        category_weights=category_weights,
        compute_all_terms_and_diagnostics=True,
    )
    assert terms is not None and diagnostics is not None
    return SimplexDiversityOutput(
        loss=total,
        l1_repulsion=terms[0],
        cosine_repulsion=terms[1],
        marginal_kl=terms[2],
        floor_coverage=terms[3],
        peak_coverage=terms[4],
        entropy_moderation=terms[5],
        logit_box=terms[6],
        diagnostics=diagnostics,
    )


def simplex_diversity_loss(
    logits: torch.Tensor,
    *,
    config: SimplexDiversityConfig | None = None,
    category_mask: torch.Tensor | None = None,
    category_weights: torch.Tensor | None = None,
    **overrides: Any,
) -> torch.Tensor:
    """Compute the scalar anti-collapse diversity regularizer on unbounded logits ``[..., K, C]``.

    Fast training entry point returning the exact same scalar loss as
    :func:`evaluate_simplex_diversity` without materializing detached diagnostic summaries or
    computing zero-weighted terms.
    """
    cfg = _resolve_config(config, overrides)
    total, _, _ = _compute_core(
        logits,
        cfg=cfg,
        category_mask=category_mask,
        category_weights=category_weights,
        compute_all_terms_and_diagnostics=False,
    )
    return total


class SimplexDiversityRegularizer(nn.Module):
    """Stateless composable ``nn.Module`` wrapper for simplex / categorical particle diversity.

    Holds only an immutable validated :class:`SimplexDiversityConfig` (zero learned parameters,
    zero normalization layers, zero SwiGLU, zero RNG state). Applied strictly inside the training
    loss on unbounded generator logits ``[..., K, C]`` — never inside a generator's ``forward()``.
    """

    def __init__(
        self,
        config: SimplexDiversityConfig | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__()
        self.config: SimplexDiversityConfig = _resolve_config(config, overrides)

    def forward(
        self,
        logits: torch.Tensor,
        *,
        category_mask: torch.Tensor | None = None,
        category_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the scalar diversity regularization loss for unbounded logits ``[..., K, C]``."""
        return simplex_diversity_loss(
            logits,
            config=self.config,
            category_mask=category_mask,
            category_weights=category_weights,
        )

    def evaluate(
        self,
        logits: torch.Tensor,
        *,
        category_mask: torch.Tensor | None = None,
        category_weights: torch.Tensor | None = None,
    ) -> SimplexDiversityOutput:
        """Return full :class:`SimplexDiversityOutput` (loss, unweighted terms, and diagnostics)."""
        return evaluate_simplex_diversity(
            logits,
            config=self.config,
            category_mask=category_mask,
            category_weights=category_weights,
        )

    def extra_repr(self) -> str:
        c = self.config
        return (
            f"weight={c.weight}, temperature={c.temperature}, "
            f"l1={c.l1_weight}(m={c.l1_margin}), cos={c.cosine_weight}(m={c.cosine_margin}), "
            f"kl={c.kl_weight}, floor={c.floor_weight}(r={c.floor_ratio}), "
            f"peak={c.peak_weight}(r={c.peak_ratio},cap={c.peak_cap},beta={c.peak_beta}), "
            f"ent={c.entropy_weight}([{c.min_entropy},{c.max_entropy}]), "
            f"box={c.box_weight}(B={c.logit_bound})"
        )


__all__ = [
    "SimplexDiversityConfig",
    "SimplexDiversityOutput",
    "SimplexDiversityRegularizer",
    "evaluate_simplex_diversity",
    "simplex_diversity_loss",
]
