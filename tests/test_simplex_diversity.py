"""Unit, FP64 fwAD parity, adversarial anti-collapse, and fail-closed tests for simplex_diversity."""
from __future__ import annotations

import ast
import copy
import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch import nn

from particlegan._unified_v22.conditional_primitives import ZeroNormResBlock
from particlegan.simplex_diversity import (
    SimplexDiversityConfig,
    SimplexDiversityOutput,
    SimplexDiversityRegularizer,
    evaluate_simplex_diversity,
    simplex_diversity_loss,
)

# ---------------------------------------------------------------------------
# Pure Zero-Norm HNDL-Style Simplex Particle Generator Fixture (Unbounded Head)
# ---------------------------------------------------------------------------


class _ZeroNormSimplexGenerator(nn.Module):
    """Pure zero-norm GELU residual generator emitting raw unbounded logits [..., K, C].

    Contains 0 normalization layers, 0 SwiGLU, and 0 output bounding (no softmax/tanh/clamp)
    inside ``forward()`` — mirroring ``HndlCompGenerator``'s architectural invariants.
    """

    def __init__(self, z_dim: int, cond_dim: int, num_categories: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Linear(z_dim + cond_dim, hidden_dim)
        self.block1 = ZeroNormResBlock(hidden_dim, hidden_dim, resid_scale=0.5)
        self.block2 = ZeroNormResBlock(hidden_dim, hidden_dim, resid_scale=0.5)
        self.head = nn.Linear(hidden_dim, num_categories)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # z: [B, K, z_dim], cond: [B, cond_dim] -> raw unbounded logits [B, K, C]
        c_exp = cond.unsqueeze(-2).expand(*z.shape[:-1], cond.shape[-1])
        h = F.gelu(self.in_proj(torch.cat((z, c_exp), dim=-1)))
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h)


def _assert_zero_norm_and_unbounded_head(module: nn.Module) -> None:
    forbidden_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.Softmax,
        nn.LogSoftmax,
        nn.Tanh,
        nn.Sigmoid,
    )
    if hasattr(nn, "RMSNorm"):
        forbidden_types = forbidden_types + (nn.RMSNorm,)
    for name, sub in module.named_modules():
        assert not isinstance(sub, forbidden_types), f"Forbidden module {type(sub).__name__} at {name}"
        assert "swiglu" not in type(sub).__name__.lower(), f"Forbidden SwiGLU module at {name}"


def _check_fp64_fwad_parity(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    v: torch.Tensor,
    *,
    tol_fw_rev: float = 1e-10,
    check_fd: bool = True,
    fd_h: float = 1e-6,
    tol_fd: float = 1e-7,
) -> tuple[float, float]:
    """Compare FP64 forward-mode AD JVP against reverse-mode autograd and central finite differences."""
    assert x.dtype == torch.float64 and v.dtype == torch.float64

    x_rev = x.detach().clone().requires_grad_(True)
    y_rev = fn(x_rev)
    (g_rev,) = torch.autograd.grad(y_rev, x_rev)
    jvp_rev = float((g_rev * v).sum().item())

    with fwAD.dual_level():
        x_dual = fwAD.make_dual(x.detach(), v)
        y_dual = fn(x_dual)
        y_primal, jvp_fw_t = fwAD.unpack_dual(y_dual)

    assert y_primal is not None
    assert abs(float(y_primal.item()) - float(y_rev.item())) < 1e-12
    jvp_fw = 0.0 if jvp_fw_t is None else float(jvp_fw_t.item())
    err_fw_rev = abs(jvp_fw - jvp_rev)
    assert err_fw_rev < tol_fw_rev, f"FP64 fwAD vs revAD mismatch: {err_fw_rev:.3e} >= {tol_fw_rev:.3e}"

    err_fd = 0.0
    if check_fd:
        with torch.no_grad():
            y_plus = float(fn(x.detach() + fd_h * v).item())
            y_minus = float(fn(x.detach() - fd_h * v).item())
        jvp_fd = (y_plus - y_minus) / (2.0 * fd_h)
        err_fd = abs(jvp_fw - jvp_fd)
        assert err_fd < tol_fd, f"FP64 fwAD vs central FD mismatch: {err_fd:.3e} >= {tol_fd:.3e}"

    return err_fw_rev, err_fd


# ---------------------------------------------------------------------------
# 1. Multi-Step Adversarial Optimization Non-Collapse Test
# ---------------------------------------------------------------------------


def test_multistep_adversarial_non_collapse_preserves_unbounded_zero_norm_forward() -> None:
    """Reproduce single-target CE/best-response collapse on K=8, C=16 and prove non-collapse.

    Protocol: seed 0, identical initial generator weights and seen latent sequence for both
    unregularized control and regularized run. Generator ``forward()`` stays 100% zero-norm
    and strictly unbounded before and after training.
    """
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)

    bsz, k_particles, num_cats = 4, 8, 16
    z_dim, cond_dim = 16, 8
    steps = 120

    base_gen = _ZeroNormSimplexGenerator(z_dim=z_dim, cond_dim=cond_dim, num_categories=num_cats)
    _assert_zero_norm_and_unbounded_head(base_gen)

    gen_ctrl = copy.deepcopy(base_gen)
    gen_reg = copy.deepcopy(base_gen)
    opt_ctrl = torch.optim.Adam(gen_ctrl.parameters(), lr=1.5e-2)
    opt_reg = torch.optim.Adam(gen_reg.parameters(), lr=1.5e-2)

    reg_disabled = SimplexDiversityRegularizer(SimplexDiversityConfig.zero())
    reg_active = SimplexDiversityRegularizer(SimplexDiversityConfig())
    _assert_zero_norm_and_unbounded_head(reg_active)

    # Fixed single-target "cheap-unit rush" distribution concentrated on categories 0 and 1
    # (mirrors single-target CE / best-response pressure that collapsed HndlCompGenerator).
    rush_target = torch.zeros(num_cats)
    rush_target[0] = 0.60
    rush_target[1] = 0.40

    # Fixed latent & conditioning sequence shared identically across both runs
    z_seq = [torch.randn(bsz, k_particles, z_dim, generator=rng) for _ in range(steps)]
    c_seq = [torch.randn(bsz, cond_dim, generator=rng) for _ in range(steps)]
    z_eval = torch.randn(bsz, k_particles, z_dim, generator=rng)
    c_eval = torch.randn(bsz, cond_dim, generator=rng)

    def _rush_ce(logits: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits / 1.5, dim=-1)
        return -(rush_target * log_p).sum(dim=-1).mean()

    for step in range(steps):
        z_t, c_t = z_seq[step], c_seq[step]

        # Control: unregularized single-target CE (exact same task weight, diversity weight == 0)
        opt_ctrl.zero_grad(set_to_none=True)
        logits_ctrl = gen_ctrl(z_t, c_t)
        loss_ctrl = 0.25 * _rush_ce(logits_ctrl) + reg_disabled(logits_ctrl)
        loss_ctrl.backward()
        opt_ctrl.step()

        # Regularized: same adversarial CE + composable simplex diversity regularizer
        opt_reg.zero_grad(set_to_none=True)
        logits_reg = gen_reg(z_t, c_t)
        loss_reg = 0.25 * _rush_ce(logits_reg) + 0.90 * reg_active(logits_reg)
        loss_reg.backward()
        opt_reg.step()

    with torch.no_grad():
        eval_ctrl = reg_active.evaluate(gen_ctrl(z_eval, c_eval))
        eval_reg = reg_active.evaluate(gen_reg(z_eval, c_eval))

    d_ctrl = eval_ctrl.diagnostics_float()
    d_reg = eval_reg.diagnostics_float()

    # Control collapses onto the 2 rush categories: low entropy, >= 12 dead categories, near-zero L1
    assert d_ctrl["marginal_entropy"] < 0.30, f"Expected control collapse, got {d_ctrl}"
    assert d_ctrl["dead_categories"] >= 12.0, f"Expected >= 12 dead categories in control, got {d_ctrl}"
    assert d_ctrl["mean_pairwise_l1"] < 0.10, f"Expected collapsed pairwise L1 in control, got {d_ctrl}"
    assert d_ctrl["min_peak_share"] < 1e-3, f"Expected starved categories in control, got {d_ctrl}"

    # Regularized generator maintains full-roster coverage, zero dead categories, and distinct particles
    assert d_reg["marginal_entropy"] > 0.80, f"Expected high marginal entropy, got {d_reg}"
    assert d_reg["dead_categories"] == 0.0, f"Expected 0 dead categories, got {d_reg}"
    assert d_reg["mean_pairwise_l1"] > 0.30, f"Expected diverse particles (L1 > 0.30), got {d_reg}"
    assert d_reg["min_peak_share"] > (1.0 / num_cats), f"Expected peak champion > 1/C per category, got {d_reg}"
    assert d_reg["max_abs_logit"] < 4.0, f"Expected box-conditioned logits on in-distribution z, got {d_reg}"

    # Verify generator forward() was NEVER modified to clamp/bound outputs:
    # scaling inputs by 100x must produce unbounded linear-head outputs well past logit_bound.
    _assert_zero_norm_and_unbounded_head(gen_reg)
    with torch.no_grad():
        large_logits = gen_reg(z_eval * 100.0, c_eval * 100.0)
    assert float(large_logits.abs().max().item()) > 10.0 * reg_active.config.logit_bound


# ---------------------------------------------------------------------------
# 2. Exact < 1e-10 FP64 fwAD Parity Across All Active Terms & Edge Points
# ---------------------------------------------------------------------------


def test_fp64_fwad_parity_full_and_individual_terms() -> None:
    """Verify < 1e-10 FP64 fwAD parity vs revAD (and central FD) across all 7 strictly active terms."""
    g = torch.Generator().manual_seed(11)
    # Construct logits exercising EVERY hinge branch simultaneously:
    # - Slice 0: sharp peaked particles (norm_ent < 0.28 -> lower entropy hinge, floor, peak, KL, box)
    # - Slice 1: near-uniform particles (norm_ent > 0.92 -> upper entropy hinge, L1 & cosine repulsion)
    logits = torch.randn(2, 6, 10, dtype=torch.float64, generator=g) * 0.25
    logits[0] = logits[0] * 1.5 - 3.5
    logits[0, :, 0] += 8.0  # sharp concentration & outside logit_bound=2.5
    logits[0, 3:, 1] += 7.5
    tangent = torch.randn(2, 6, 10, dtype=torch.float64, generator=g)

    # Full default recipe (all 7 terms simultaneously active)
    cfg_full = SimplexDiversityConfig()
    full_out = evaluate_simplex_diversity(logits, config=cfg_full)
    for term_name, term_val in full_out.terms_dict().items():
        assert float(term_val.item()) > 0.0, f"Expected term {term_name} to be strictly active (> 0)"

    _check_fp64_fwad_parity(
        lambda x: simplex_diversity_loss(x, config=cfg_full),
        logits,
        tangent,
    )
    _check_fp64_fwad_parity(
        lambda x: evaluate_simplex_diversity(x, config=cfg_full).loss,
        logits,
        tangent,
    )

    # Every individual composable term independently active (non-vacuous non-zero JVP)
    term_configs = {
        "l1_repulsion": SimplexDiversityConfig.only(l1_weight=1.2),
        "cosine_repulsion": SimplexDiversityConfig.only(cosine_weight=0.6),
        "marginal_kl": SimplexDiversityConfig.only(kl_weight=0.8),
        "floor_coverage": SimplexDiversityConfig.only(floor_weight=1.0),
        "peak_coverage": SimplexDiversityConfig.only(peak_weight=0.8),
        "entropy_moderation": SimplexDiversityConfig.only(entropy_weight=0.5),
        "logit_box": SimplexDiversityConfig.only(box_weight=0.15),
    }
    for name, cfg in term_configs.items():
        with fwAD.dual_level():
            xd = fwAD.make_dual(logits.detach(), tangent)
            vp, vt = fwAD.unpack_dual(simplex_diversity_loss(xd, config=cfg))
        assert float(vp.item()) > 0.0, f"Term {name} was vacuous (primal == 0)"
        assert vt is not None and abs(float(vt.item())) > 1e-6, f"Term {name} had vacuous tangent"
        err_fw_rev, _ = _check_fp64_fwad_parity(
            lambda x, c=cfg: simplex_diversity_loss(x, config=c),
            logits,
            tangent,
        )
        assert err_fw_rev < 1e-10, f"Term {name} exceeded 1e-10 fwAD parity: {err_fw_rev:.3e}"


def test_fp64_fwad_parity_collapsed_ties_and_box_boundaries() -> None:
    """Verify < 1e-10 FP64 fwAD parity at exact particle collapse/ties and exact box boundaries."""
    g = torch.Generator().manual_seed(23)
    base = torch.randn(2, 1, 8, dtype=torch.float64, generator=g) * 1.5
    # Exact tie across all K=6 particles (every pairwise diff is 0; all particles tie for peak)
    logits_tied = base.expand(2, 6, 8).clone()
    # Place specific entries exactly at 0.0, +logit_bound, and -logit_bound
    logits_tied[0, 0, 0] = 0.0
    logits_tied[0, 1, 1] = 2.5
    logits_tied[0, 2, 2] = -2.5
    tangent = torch.randn(2, 6, 8, dtype=torch.float64, generator=g)

    cfg = SimplexDiversityConfig(logit_bound=2.5)
    _check_fp64_fwad_parity(
        lambda x: simplex_diversity_loss(x, config=cfg),
        logits_tied,
        tangent,
        # Smaller finite-diff step h=1e-7 keeps O(h^2 / eps) tiny even right at delta=0
        fd_h=1e-7,
        tol_fd=1e-6,
    )


def test_fp64_fwad_parity_with_masks_and_category_weights() -> None:
    """Verify < 1e-10 FP64 fwAD parity with per-slice category_mask and non-uniform category_weights."""
    g = torch.Generator().manual_seed(37)
    logits = torch.randn(3, 5, 9, dtype=torch.float64, generator=g) * 2.0
    tangent = torch.randn(3, 5, 9, dtype=torch.float64, generator=g)

    # Heterogeneous active category masks per batch item (including 1-category slice and masked tail)
    mask = torch.ones(3, 9, dtype=torch.bool)
    mask[0, -2:] = False
    mask[1, -4:] = False
    mask[2, 1:] = False  # single active category slice

    # Non-uniform positive target weights with one zero-weight active category in slice 0
    weights = torch.linspace(0.5, 2.5, 9, dtype=torch.float64).unsqueeze(0).expand(3, 9).clone()
    weights[0, 3] = 0.0

    cfg = SimplexDiversityConfig()
    _check_fp64_fwad_parity(
        lambda x: simplex_diversity_loss(x, config=cfg, category_mask=mask, category_weights=weights),
        logits,
        tangent,
    )

    # Masked-out logits must carry exact 0.0 reverse gradient and 0.0 forward tangent effect
    x_req = logits.clone().requires_grad_(True)
    out = evaluate_simplex_diversity(x_req, config=cfg, category_mask=mask, category_weights=weights)
    (grad,) = torch.autograd.grad(out.loss, x_req)
    inactive = ~mask.unsqueeze(-2).expand_as(logits)
    assert float(grad[inactive].abs().max().item()) == 0.0

    # Tangent supported ONLY on masked-out entries must yield exact 0.0 JVP
    v_inactive = torch.where(inactive, tangent, torch.zeros_like(tangent))
    with fwAD.dual_level():
        xd = fwAD.make_dual(logits.detach(), v_inactive)
        _, jvp_inactive = fwAD.unpack_dual(
            simplex_diversity_loss(xd, config=cfg, category_mask=mask, category_weights=weights)
        )
    assert jvp_inactive is None or abs(float(jvp_inactive.item())) == 0.0


def test_fp64_fwad_plus_backward_through_zero_norm_generator() -> None:
    """Verify < 1e-10 FP64 fwAD + .backward() param-grad parity (no inplace-softmax crash)."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(41)
    gen = _ZeroNormSimplexGenerator(z_dim=8, cond_dim=4, num_categories=7, hidden_dim=16).double()
    reg = SimplexDiversityRegularizer()

    z = torch.randn(2, 5, 8, dtype=torch.float64, generator=g)
    cond = torch.randn(2, 4, dtype=torch.float64, generator=g)
    v_z = torch.randn(2, 5, 8, dtype=torch.float64, generator=g)

    # Reverse-mode double-backward reference: d/dtheta [ <grad_z L(gen(z, cond)), v_z> ]
    z_req = z.clone().requires_grad_(True)
    loss_ref = reg(gen(z_req, cond))
    (gz_ref,) = torch.autograd.grad(loss_ref, z_req, create_graph=True)
    jvp_ref = (gz_ref * v_z).sum()
    params = list(gen.parameters())
    g_param_rev = torch.autograd.grad(jvp_ref, params)

    # Forward-mode JVP + reverse-mode .backward() to parameters
    with fwAD.dual_level():
        z_dual = fwAD.make_dual(z.detach(), v_z)
        loss_dual = reg(gen(z_dual, cond))
        _, jvp_fw = fwAD.unpack_dual(loss_dual)
    assert jvp_fw is not None
    assert abs(float(jvp_fw.item()) - float(jvp_ref.item())) < 1e-10

    g_param_fw = torch.autograd.grad(jvp_fw, params)
    max_param_err = max(
        float((a - b).abs().max().item()) for a, b in zip(g_param_rev, g_param_fw, strict=True)
    )
    assert max_param_err < 1e-10, f"fwAD + .backward() param-grad err={max_param_err:.3e}"


# ---------------------------------------------------------------------------
# 3. Semantic Controls & Structural Invariants
# ---------------------------------------------------------------------------


def test_zero_weights_semantic_control() -> None:
    """Zero global weight or all-zero term weights yield exact 0 loss, 0 grad, and 0 fwAD tangent."""
    g = torch.Generator().manual_seed(7)
    logits = (torch.randn(2, 6, 8, dtype=torch.float64, generator=g) * 4.0).requires_grad_(True)
    tangent = torch.randn(2, 6, 8, dtype=torch.float64, generator=g)

    for cfg in (
        SimplexDiversityConfig.zero(),
        SimplexDiversityConfig(weight=0.0),
        SimplexDiversityConfig.only(),
    ):
        loss = simplex_diversity_loss(logits, config=cfg)
        out = evaluate_simplex_diversity(logits, config=cfg)
        assert float(loss.item()) == 0.0
        assert float(out.loss.item()) == 0.0
        (grad_fast,) = torch.autograd.grad(loss, logits)
        (grad_eval,) = torch.autograd.grad(out.loss, logits)
        assert float(grad_fast.abs().max().item()) == 0.0
        assert float(grad_eval.abs().max().item()) == 0.0
        with fwAD.dual_level():
            xd = fwAD.make_dual(logits.detach(), tangent)
            _, jt = fwAD.unpack_dual(simplex_diversity_loss(xd, config=cfg))
        assert jt is None or float(jt.abs().item()) == 0.0
        # evaluate_simplex_diversity still reports meaningful unweighted diagnostics even at weight=0
        assert out.diagnostics["outside_box_fraction"] > 0.0


def test_collapsed_and_flat_uniform_strictly_penalized_vs_diverse_roster() -> None:
    """Verify collapsed particles and flat-uniform blobs are strictly penalized vs diverse archetypes."""
    k_particles, num_cats = 8, 16
    cfg = SimplexDiversityConfig()

    # Diverse specialized roster: each of 8 particles champions 2 distinct categories (covers all 16)
    diverse_logits = torch.full((k_particles, num_cats), -1.2, dtype=torch.float64)
    for k in range(k_particles):
        diverse_logits[k, 2 * k] = 2.0
        diverse_logits[k, 2 * k + 1] = 2.0

    # Collapsed roster: all 8 particles concentrated onto category 0 (true 1-category collapse)
    collapsed_logits = torch.full((k_particles, num_cats), -5.0, dtype=torch.float64)
    collapsed_logits[:, 0] = 5.0

    # Flat uniform blob: every particle identical uniform [1/16, ..., 1/16]
    uniform_logits = torch.zeros((k_particles, num_cats), dtype=torch.float64)

    out_div = evaluate_simplex_diversity(diverse_logits, config=cfg)
    out_col = evaluate_simplex_diversity(collapsed_logits, config=cfg)
    out_uni = evaluate_simplex_diversity(uniform_logits, config=cfg)

    # Collapsed roster strictly penalized vs diverse roster on total loss and every diversity term
    assert abs(float(out_div.loss.item())) < 1e-14
    assert float(out_col.loss.item()) > float(out_div.loss.item()) + 1.0
    assert float(out_col.l1_repulsion.item()) > float(out_div.l1_repulsion.item())
    assert float(out_col.cosine_repulsion.item()) > float(out_div.cosine_repulsion.item())
    assert float(out_col.marginal_kl.item()) > float(out_div.marginal_kl.item())
    assert float(out_col.floor_coverage.item()) > float(out_div.floor_coverage.item())
    assert float(out_col.peak_coverage.item()) > float(out_div.peak_coverage.item())
    assert float(out_col.entropy_moderation.item()) > float(out_div.entropy_moderation.item())
    assert float(out_div.diagnostics["dead_categories"].item()) == 0.0
    assert float(out_col.diagnostics["dead_categories"].item()) >= 14.0

    # Flat uniform has exact 0.0 marginal_kl and 0.0 floor_coverage, but is still strictly
    # penalized by pairwise repulsion, peak-champion coverage, and upper entropy moderation.
    assert abs(float(out_uni.marginal_kl.item())) < 1e-14
    assert float(out_uni.floor_coverage.item()) == 0.0
    assert float(out_uni.l1_repulsion.item()) > float(out_div.l1_repulsion.item())
    assert float(out_uni.cosine_repulsion.item()) > float(out_div.cosine_repulsion.item())
    assert float(out_uni.peak_coverage.item()) > float(out_div.peak_coverage.item())
    assert float(out_uni.entropy_moderation.item()) > float(out_div.entropy_moderation.item())
    assert float(out_uni.loss.item()) > float(out_div.loss.item()) + 0.1


def test_logit_box_anchor_inactive_inside_and_active_outside_without_mutating_logits() -> None:
    """Logit box anchor is identically 0 inside [-B, B] and quadratic outside without mutating input."""
    bound = 2.5
    cfg_box = SimplexDiversityConfig.only(box_weight=1.0, logit_bound=bound)

    # Strictly inside & right on boundary [-B, B]
    inside = torch.tensor(
        [[-2.5, -1.0, 0.0, 1.25, 2.5], [-0.5, 0.5, 2.499, -2.499, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    inside_snapshot = inside.detach().clone()
    out_in = evaluate_simplex_diversity(inside, config=cfg_box)
    assert float(out_in.loss.detach().item()) == 0.0
    assert float(out_in.logit_box.detach().item()) == 0.0
    assert float(out_in.diagnostics["outside_box_fraction"].item()) == 0.0
    (grad_in,) = torch.autograd.grad(out_in.loss, inside)
    assert float(grad_in.abs().max().item()) == 0.0
    assert torch.equal(inside.detach(), inside_snapshot)

    # Outside [-B, B]
    outside = torch.tensor(
        [[-4.0, -2.5, 0.0, 3.5], [2.5, 5.0, -3.0, 1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    outside_snapshot = outside.detach().clone()
    out_out = evaluate_simplex_diversity(outside, config=cfg_box)
    expected = ((outside.detach().abs() - bound).clamp_min(0.0).square()).mean()
    assert abs(float(out_out.loss.detach().item()) - float(expected.item())) < 1e-14
    assert abs(float(out_out.diagnostics["outside_box_fraction"].item()) - (4.0 / 8.0)) < 1e-12
    (grad_out,) = torch.autograd.grad(out_out.loss, outside)
    # Gradients push positive outliers downward (>0 grad) and negative outliers upward (<0 grad)
    assert float(grad_out[0, 0].item()) < 0.0
    assert float(grad_out[0, 3].item()) > 0.0
    assert float(grad_out[1, 1].item()) > 0.0
    assert float(grad_out[1, 2].item()) < 0.0
    assert (
        float(grad_out[0, 1].item()) == 0.0
        and float(grad_out[0, 2].item()) == 0.0
        and float(grad_out[1, 3].item()) == 0.0
    )
    assert torch.equal(outside.detach(), outside_snapshot)


def test_shapes_broadcasting_custom_weights_and_api_equivalence() -> None:
    """Verify 2D/3D/4D shapes, K=1, C=1, custom category_weights, dtypes, and API equivalence."""
    g = torch.Generator().manual_seed(55)
    reg = SimplexDiversityRegularizer()
    assert sum(p.numel() for p in reg.parameters()) == 0
    assert len(list(reg.buffers())) == 0
    assert reg.state_dict() == {}

    # 2D [K, C], 3D [B, K, C], 4D [B, R, K, C]
    for shape in ((5, 7), (3, 5, 7), (2, 3, 5, 7)):
        x = torch.randn(shape, dtype=torch.float64, generator=g)
        loss_fn = simplex_diversity_loss(x)
        loss_mod = reg(x)
        out = reg.evaluate(x)
        assert isinstance(out, SimplexDiversityOutput)
        assert torch.equal(loss_fn, loss_mod)
        assert torch.equal(loss_fn, out.loss)
        assert len(out.terms_dict()) == 7
        assert all(math.isfinite(v) for v in out.diagnostics_float().values())

    # K == 1 (single particle): pairwise repulsion vanishes cleanly; marginal/box stay active
    x_k1 = torch.tensor([[3.5, -3.5, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    out_k1 = evaluate_simplex_diversity(x_k1)
    assert float(out_k1.l1_repulsion.detach().item()) == 0.0
    assert float(out_k1.cosine_repulsion.detach().item()) == 0.0
    assert float(out_k1.logit_box.detach().item()) > 0.0
    assert float(out_k1.marginal_kl.detach().item()) > 0.0
    (g_k1,) = torch.autograd.grad(out_k1.loss, x_k1)
    assert bool(torch.isfinite(g_k1).all())

    # C == 1 (single category): simplex diversity terms vanish cleanly; logit_box stays active
    x_c1 = torch.tensor([[4.0], [-4.0], [0.0]], dtype=torch.float64, requires_grad=True)
    out_c1 = evaluate_simplex_diversity(x_c1)
    assert float(out_c1.l1_repulsion.detach().item()) == 0.0
    assert float(out_c1.cosine_repulsion.detach().item()) == 0.0
    assert float(out_c1.marginal_kl.detach().item()) == 0.0
    assert float(out_c1.floor_coverage.detach().item()) == 0.0
    assert float(out_c1.peak_coverage.detach().item()) == 0.0
    assert float(out_c1.entropy_moderation.detach().item()) == 0.0
    assert float(out_c1.logit_box.detach().item()) > 0.0

    # Non-uniform category_weights: KL == 0 when mean_p matches target_q exactly
    target = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    logits_match = torch.log(target).unsqueeze(0).expand(4, 3).clone()
    out_match = evaluate_simplex_diversity(logits_match, temperature=1.0, category_weights=target)
    assert abs(float(out_match.marginal_kl)) < 1e-14
    assert float(out_match.floor_coverage) == 0.0

    # Config round-trip serialization
    cfg = SimplexDiversityConfig(l1_weight=1.5, logit_bound=3.0)
    assert SimplexDiversityConfig.from_dict(cfg.to_dict()) == cfg

    # FP32 & BF16 dtype support (BF16 accumulates cleanly in FP32)
    x_bf16 = torch.randn(2, 6, 8, dtype=torch.bfloat16, requires_grad=True)
    loss_bf16 = reg(x_bf16)
    assert loss_bf16.dtype == torch.float32
    assert bool(torch.isfinite(loss_bf16))
    loss_bf16.backward()
    assert x_bf16.grad is not None and bool(torch.isfinite(x_bf16.grad).all())


# ---------------------------------------------------------------------------
# 4. Fail-Closed Validation & Static Zero-Norm / fwAD-Safe AST Audit
# ---------------------------------------------------------------------------


def test_fail_closed_validation_on_invalid_inputs_and_config() -> None:
    """Invalid shapes, dtypes, masks, weights, and config values must fail closed loudly."""
    good = torch.randn(2, 4, 6)

    # Bad logits
    with pytest.raises(TypeError, match="torch.Tensor"):
        simplex_diversity_loss([[1.0, 2.0]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="floating-point"):
        simplex_diversity_loss(torch.ones(4, 6, dtype=torch.long))
    with pytest.raises(ValueError, match="floating-point"):
        simplex_diversity_loss(torch.ones(4, 6, dtype=torch.bool))
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        simplex_diversity_loss(torch.randn(6))
    with pytest.raises(ValueError, match="nonempty"):
        simplex_diversity_loss(torch.empty(2, 0, 6))
    with pytest.raises(ValueError, match="nonempty"):
        simplex_diversity_loss(torch.empty(0, 4, 6))
    with pytest.raises(ValueError, match="nonempty"):
        simplex_diversity_loss(torch.empty(2, 4, 0))

    # Bad category_mask
    with pytest.raises(TypeError, match="torch.Tensor"):
        simplex_diversity_loss(good, category_mask=[True] * 6)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="torch.bool"):
        simplex_diversity_loss(good, category_mask=torch.ones(6, dtype=torch.float32))
    with pytest.raises(ValueError, match="shape"):
        simplex_diversity_loss(good, category_mask=torch.ones(4, 6, dtype=torch.bool))
    with pytest.raises(ValueError, match="at least one active"):
        bad_mask = torch.ones(2, 6, dtype=torch.bool)
        bad_mask[1] = False
        simplex_diversity_loss(good, category_mask=bad_mask)

    # Bad category_weights
    with pytest.raises(TypeError, match="torch.Tensor"):
        simplex_diversity_loss(good, category_weights=[1.0] * 6)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="floating-point"):
        simplex_diversity_loss(good, category_weights=torch.ones(6, dtype=torch.int64))
    with pytest.raises(ValueError, match="shape"):
        simplex_diversity_loss(good, category_weights=torch.ones(3, 6))
    with pytest.raises(ValueError, match="nonnegative"):
        simplex_diversity_loss(good, category_weights=torch.tensor([1.0, -0.1, 1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        simplex_diversity_loss(good, category_weights=torch.tensor([1.0, float("nan"), 1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="strictly positive sum"):
        simplex_diversity_loss(good, category_weights=torch.zeros(6))
    with pytest.raises(ValueError, match="strictly positive sum"):
        m_only_last = torch.tensor([False, False, False, False, False, True])
        w_zero_last = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        simplex_diversity_loss(good, category_mask=m_only_last, category_weights=w_zero_last)

    # Bad config fields & types
    with pytest.raises(TypeError, match="finite real number"):
        SimplexDiversityConfig(l1_weight=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        SimplexDiversityConfig.from_dict([("weight", 1.0)])  # type: ignore[arg-type]
    bad_configs = [
        {"weight": -0.1},
        {"l1_weight": -1.0},
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"l1_margin": 1.5},
        {"l1_eps": 0.0},
        {"cosine_margin": -1.5},
        {"cosine_eps": 0.0},
        {"kl_eps": 0.0},
        {"kl_eps": 1.0},
        {"floor_ratio": 1.2},
        {"peak_ratio": -0.5},
        {"peak_cap": 1.1},
        {"peak_beta": 0.0},
        {"min_entropy": 0.8, "max_entropy": 0.4},
        {"max_entropy": 1.2},
        {"logit_bound": -0.1},
        {"dead_share_ratio": 1.5},
    ]
    for kwargs in bad_configs:
        with pytest.raises(ValueError):
            SimplexDiversityConfig(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="SimplexDiversityConfig"):
        simplex_diversity_loss(good, config={"weight": 1.0})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Unexpected"):
        simplex_diversity_loss(good, nonexistent_param=1.0)
    with pytest.raises(ValueError, match="Unknown"):
        SimplexDiversityConfig.from_dict({"nonexistent_param": 1.0})


def test_static_ast_zero_norm_zero_swiglu_and_fwad_safe_ops() -> None:
    """Verify particlegan/simplex_diversity.py uses zero norms, zero SwiGLU, and zero inplace-softmax ops."""
    src_path = Path(__file__).resolve().parents[1] / "particlegan" / "simplex_diversity.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_attrs = {
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "LayerNorm",
        "GroupNorm",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
        "RMSNorm",
        "SwiGLU",
        "softmax",
        "log_softmax",
        "svd",
        "svdvals",
        "eigh",
        "eigvalsh",
        "pinv",
        "grad",
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            found.append(f"attr:{node.attr}@L{node.lineno}")
        elif isinstance(node, ast.Name) and node.id in forbidden_attrs:
            found.append(f"name:{node.id}@L{node.lineno}")
    assert not found, f"Forbidden ops found in simplex_diversity.py: {found}"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp64_fwad_parity_and_device_mismatch_fail_closed() -> None:
    """Verify exact < 1e-10 FP64 fwAD parity on CUDA and fail-closed cross-device validation."""
    g = torch.Generator().manual_seed(73)
    logits_cpu = torch.randn(2, 6, 10, dtype=torch.float64, generator=g) * 0.3
    logits_cpu[0] = logits_cpu[0] * 1.5 - 3.5
    logits_cpu[0, :, 0] += 8.0
    tangent_cpu = torch.randn(2, 6, 10, dtype=torch.float64, generator=g)

    logits_gpu = logits_cpu.cuda()
    tangent_gpu = tangent_cpu.cuda()
    cfg = SimplexDiversityConfig()

    err_fw_rev, _ = _check_fp64_fwad_parity(
        lambda x: simplex_diversity_loss(x, config=cfg),
        logits_gpu,
        tangent_gpu,
    )
    assert err_fw_rev < 1e-10

    # CPU/CUDA parity
    loss_cpu = float(simplex_diversity_loss(logits_cpu, config=cfg).item())
    loss_gpu = float(simplex_diversity_loss(logits_gpu, config=cfg).item())
    assert abs(loss_cpu - loss_gpu) < 1e-12

    # Cross-device mask / weights fail closed
    with pytest.raises(ValueError, match="device"):
        simplex_diversity_loss(logits_gpu, category_mask=torch.ones(10, dtype=torch.bool))
    with pytest.raises(ValueError, match="device"):
        simplex_diversity_loss(logits_gpu, category_weights=torch.ones(10, dtype=torch.float64))
