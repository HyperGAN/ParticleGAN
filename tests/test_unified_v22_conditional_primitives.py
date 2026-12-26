"""Unit, invariant, fp64 fwAD parity, continuation, and behavioral tests for Unified-v22 conditional & atomic primitives."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from particlegan import get_recipe
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.training import bind_formulation_records, critic_g_step_mode
from particlegan._unified_v22.conditional_primitives import (
    BestOfKSelection,
    BoundedZCAWhitener,
    EMACriticTracker,
    EmpiricalSupportRebalancer,
    JointFiberLaguerreCritic,
    JointFiberProjector,
    JointFiberRealRing,
    PMIContrastOutput,
    SupportRebalanceStats,
    ZeroNormResBlock,
    _fit_top_k_pca_zero_eigh,
    _parallel_jacobi_sym_decomp,
    compute_empirical_support_stats,
    compute_pmi_diff_mask,
    compute_support_balanced_man_weight,
    conditional_pmi_critic_loss,
    convex_pmi_contrast_loss,
    mix_pmi_penalty_negatives,
    pmi_mismatched_contrast_loss,
    select_best_of_k_candidates,
    select_topk_median_gap_gumbel,
    update_ema_module,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIMITIVES_PATH = REPO_ROOT / "particlegan" / "_unified_v22" / "conditional_primitives.py"

_NORM_AND_SOFTMAX_TYPES = tuple(
    t
    for t in (
        nn.LayerNorm,
        getattr(nn, "RMSNorm", None),
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.LocalResponseNorm,
        nn.Softmax,
        nn.LogSoftmax,
        nn.Softmax2d,
        nn.Softmin,
    )
    if t is not None
)


# ---------------------------------------------------------------------------
# Test Helpers (Pure Zero-Norm Conditional Critic & Generator + fwAD Verifier)
# ---------------------------------------------------------------------------


class _ZeroNormCondCritic(nn.Module):
    """Lightweight pure zero-norm conditional critic (0 norms, 0 softmax, fwAD-exact)."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, x_dim: int, c_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.x_dim = int(x_dim)
        self.c_dim = int(c_dim)
        self.c_proj = nn.Linear(self.c_dim, hidden_dim)
        self.c_scale = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.x_proj = nn.Linear(self.x_dim, hidden_dim)
        self.block = ZeroNormResBlock(hidden_dim, hidden_dim * 2, resid_scale=0.5)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        ref = self.x_proj.weight
        xf = x.reshape(x.shape[0], self.x_dim).to(device=ref.device, dtype=ref.dtype)
        cf = c.detach().reshape(c.shape[0], self.c_dim).to(device=ref.device, dtype=ref.dtype)
        hc = F.gelu(self.c_proj(cf))
        scale = 1.0 + 0.5 * self.c_scale(hc)
        h = F.gelu(hc + scale * self.x_proj(xf))
        return self.head(self.block(h))


class _ZeroNormCondGenerator(nn.Module):
    """Lightweight pure zero-norm conditional FiLM generator (0 norms, 0 softmax)."""

    def __init__(self, z_dim: int, c_dim: int, x_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.c_dim = int(c_dim)
        self.x_dim = int(x_dim)
        self.c_proj = nn.Linear(self.c_dim, hidden_dim)
        self.z_scale1 = nn.Linear(self.z_dim, hidden_dim, bias=False)
        self.z_shift1 = nn.Linear(self.z_dim, hidden_dim, bias=False)
        self.block1 = ZeroNormResBlock(hidden_dim, hidden_dim * 2, resid_scale=0.5)
        self.z_scale2 = nn.Linear(self.z_dim, hidden_dim, bias=False)
        self.z_shift2 = nn.Linear(self.z_dim, hidden_dim, bias=False)
        self.block2 = ZeroNormResBlock(hidden_dim, hidden_dim * 2, resid_scale=0.5)
        self.z_hw = nn.Linear(self.z_dim, hidden_dim // 2, bias=False)
        self.out = nn.Linear(hidden_dim + hidden_dim // 2, self.x_dim)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        hc = F.gelu(self.c_proj(c))
        if z.ndim == 3:
            bsz, k, _ = z.shape
            hc_rep = hc.repeat_interleave(k, dim=0)
            z_flat = z.reshape(bsz * k, self.z_dim)
            out = self._decode(z_flat, hc_rep)
            return out.reshape(bsz, k, self.x_dim)
        return self._decode(z, hc)

    def _decode(self, z: torch.Tensor, hc: torch.Tensor) -> torch.Tensor:
        h = self.block1(hc * (1.0 + 0.5 * torch.tanh(self.z_scale1(z))) + self.z_shift1(z))
        h = self.block2(h * (1.0 + 0.5 * torch.tanh(self.z_scale2(z))) + self.z_shift2(z))
        return self.out(torch.cat((h, self.z_hw(z)), dim=-1))


def _audit_no_norm_or_softmax(modules: list[nn.Module]) -> list[str]:
    bad: list[str] = []
    for mod in modules:
        for name, sub in mod.named_modules():
            if isinstance(sub, _NORM_AND_SOFTMAX_TYPES):
                bad.append(f"{type(mod).__name__}.{name}:{type(sub).__name__}")
    return bad


def _fp64_jvp_parity(fn, x: torch.Tensor, v: torch.Tensor) -> float:
    """Compare exact reverse-mode JVP vs forward-mode fwAD JVP in float64."""
    x_rev = x.detach().to(dtype=torch.float64).clone().requires_grad_(True)
    v64 = v.detach().to(dtype=torch.float64)
    y_rev = fn(x_rev)
    (grad_x,) = torch.autograd.grad(y_rev.sum(), x_rev, create_graph=False)
    jvp_rev = (grad_x * v64).sum()

    with fwAD.dual_level():
        x_dual = fwAD.make_dual(x_rev.detach(), v64)
        y_dual = fn(x_dual)
        _, jvp_fw = fwAD.unpack_dual(y_dual)
        assert jvp_fw is not None, "fwAD tangent returned None"
        jvp_fw_sum = jvp_fw.sum()

    return float((jvp_fw_sum.detach() - jvp_rev.detach()).abs().item())


# ---------------------------------------------------------------------------
# 0. Strict Static AST & Module Invariants + Zero-eigh Linear Algebra Parity
# ---------------------------------------------------------------------------


def test_ast_pure_adversarial_zero_forbidden_ops():
    source = PRIMITIVES_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PRIMITIVES_PATH))

    forbidden_linalg = {"svd", "svdvals", "eigh", "eigvalsh", "pinv"}
    forbidden_losses = {
        "cross_entropy",
        "nll_loss",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "CrossEntropyLoss",
        "NLLLoss",
        "KLDivLoss",
        "MSELoss",
        "L1Loss",
        "BCELoss",
        "BCEWithLogitsLoss",
    }
    forbidden_norm_softmax = {
        "softmax",
        "log_softmax",
        "softmin",
        "gumbel_softmax",
        "layer_norm",
        "batch_norm",
        "group_norm",
        "instance_norm",
        "rms_norm",
        "Softmax",
        "LogSoftmax",
        "Softmax2d",
        "LayerNorm",
        "RMSNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "GroupNorm",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                assert attr not in forbidden_linalg, f"Forbidden op {attr} at line {node.lineno}"
                assert attr not in forbidden_losses, f"Forbidden loss {attr} at line {node.lineno}"
                assert attr not in forbidden_norm_softmax, f"Forbidden norm/softmax {attr} at line {node.lineno}"
                if (
                    attr == "grad"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "autograd"
                ):
                    raise AssertionError(f"Forbidden autograd.grad at line {node.lineno}")
            elif isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_losses, f"Forbidden loss {node.func.id} at line {node.lineno}"
                assert node.func.id not in forbidden_norm_softmax, (
                    f"Forbidden norm/softmax {node.func.id} at line {node.lineno}"
                )


def test_runtime_zero_norm_zero_softmax_and_fwad_flag():
    crit_pair = JointFiberLaguerreCritic(context_dim=24, target_dim=12, c_dim=6, hidden_dim=32, head_blocks=2)
    cond_crit = _ZeroNormCondCritic(x_dim=12, c_dim=24, hidden_dim=32)
    ema_pair = EMACriticTracker(crit_pair)
    ema_cond = EMACriticTracker(cond_crit)
    rebalancer = EmpiricalSupportRebalancer()
    ring = JointFiberRealRing(max_batches=4)

    mods = [crit_pair, cond_crit, ema_pair, ema_cond, rebalancer, ring]
    assert _audit_no_norm_or_softmax(mods) == []
    assert crit_pair._fwad_path_is_attn_free is True
    assert ema_pair._fwad_path_is_attn_free is True
    assert ema_cond._fwad_path_is_attn_free is True


@pytest.mark.parametrize("dim", [1, 2, 3, 8, 17, 45])
def test_zero_eigh_parallel_jacobi_matches_exact_eigh_fp64(dim: int):
    gen = torch.Generator(device="cpu").manual_seed(100 + dim)
    a = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    sym = 0.5 * (a + a.T)

    vals_j, vecs_j = _parallel_jacobi_sym_decomp(sym)
    vals_ref, _ = torch.linalg.eigh(sym)

    assert (vals_j - vals_ref).abs().max().item() < 1e-12
    recon = (vecs_j * vals_j.unsqueeze(0)) @ vecs_j.T
    assert (recon - sym).abs().max().item() < 1e-12
    orth_err = (vecs_j.T @ vecs_j - torch.eye(dim, dtype=torch.float64)).abs().max().item()
    assert orth_err < 1e-12


@pytest.mark.parametrize("n_rows,d_cols,k_top", [(128, 32, 8), (32, 128, 8), (200, 128, 8)])
def test_zero_eigh_top_k_pca_matches_svd_fp64(n_rows: int, d_cols: int, k_top: int):
    gen = torch.Generator(device="cpu").manual_seed(2026 + n_rows + d_cols)
    # Well-separated spectrum to ensure unique top-k subspace
    u_raw = torch.randn((n_rows, k_top + 4), generator=gen, dtype=torch.float64)
    v_raw = torch.randn((d_cols, k_top + 4), generator=gen, dtype=torch.float64)
    scales = torch.linspace(10.0, 1.0, k_top + 4, dtype=torch.float64)
    x = (u_raw * scales.unsqueeze(0)) @ v_raw.T + 0.05 * torch.randn((n_rows, d_cols), generator=gen, dtype=torch.float64)
    x_cent = x - x.mean(dim=0, keepdim=True)

    vars_j, comps_j = _fit_top_k_pca_zero_eigh(x_cent, k_top)
    _, s_ref, vt_ref = torch.linalg.svd(x_cent, full_matrices=False)
    vars_ref = (s_ref[:k_top].square()) / float(n_rows - 1)

    rel_err = ((vars_j - vars_ref).abs() / vars_ref.clamp_min(1e-12)).max().item()
    assert rel_err < 1e-10
    # Subspace projection match: ||V_ref V_ref^T - V_j V_j^T||_max < 1e-9
    v_ref = vt_ref[:k_top].T
    sub_err = (v_ref @ v_ref.T - comps_j @ comps_j.T).abs().max().item()
    assert sub_err < 1e-9


# ---------------------------------------------------------------------------
# 1. Primitive 1: Convex Paired Real-Mismatched PMI Contrast
# ---------------------------------------------------------------------------


def test_pmi_diff_mask_dirac_partial_and_multidim():
    # Dirac batch: all rows identical -> mask strictly all zeros
    x_dirac = torch.ones((16, 8), dtype=torch.float32) * 3.14
    perm = torch.roll(torch.arange(16), shifts=1)
    mask_dirac = compute_pmi_diff_mask(x_dirac, perm, tol=1e-4)
    assert mask_dirac.shape == (16,)
    assert float(mask_dirac.sum().item()) == 0.0

    # Partial duplicate batch (4 copies of atom A, 4 copies of atom B)
    x_part = torch.cat((torch.zeros((4, 6)), torch.ones((4, 6))), dim=0)
    # Roll by 2: rows 0,1 compare 0 vs 0 (mask=0); rows 2,3 compare 0 vs 1 (mask=1);
    # rows 4,5 compare 1 vs 1 (mask=0); rows 6,7 compare 1 vs 0 (mask=1)
    perm2 = torch.tensor([2, 3, 4, 5, 6, 7, 0, 1], dtype=torch.long)
    mask_part = compute_pmi_diff_mask(x_part, perm2, tol=1e-4)
    assert torch.equal(mask_part, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]))

    # 3D and 4D tensor shapes flatten cleanly per sample
    x_3d = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1).expand(8, 4, 3).clone()
    mask_3d = compute_pmi_diff_mask(x_3d, torch.roll(torch.arange(8), shifts=1))
    assert mask_3d.shape == (8,)
    assert torch.all(mask_3d == 1.0)


def test_pmi_dirac_guard_and_convex_blend_exactness():
    gen = torch.Generator(device="cpu").manual_seed(7)
    d_real = torch.randn((12, 1), generator=gen, dtype=torch.float64)
    d_fake = torch.randn((12, 1), generator=gen, dtype=torch.float64)
    d_mis = torch.randn((12, 1), generator=gen, dtype=torch.float64)
    d_adv = F.softplus(-(d_real.reshape(-1) - d_fake.reshape(-1))).mean()

    # Dirac mask (all 0): MUST return exact d_adv (NOT 0.6 * d_adv)
    zero_mask = torch.zeros((12,), dtype=torch.float64)
    blended_dirac, eff_mis_dirac = convex_pmi_contrast_loss(d_adv, d_real, d_mis, zero_mask, mis_weight=0.40)
    assert torch.allclose(blended_dirac, d_adv, atol=0.0, rtol=0.0)
    assert float(eff_mis_dirac.item()) == 0.0

    # Non-Dirac mask: exact (1 - mis_w) * d_adv + mis_w * d_mis
    mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1], dtype=torch.float64)
    direct_mis = pmi_mismatched_contrast_loss(d_real, d_mis, mask)
    blended, eff_mis = convex_pmi_contrast_loss(d_adv, d_real, d_mis, mask, mis_weight=0.40)
    expected_mis = (F.softplus(-(d_real.reshape(-1) - d_mis.reshape(-1))) * mask).sum() / mask.sum()
    expected_blend = 0.60 * d_adv + 0.40 * expected_mis
    assert (direct_mis - expected_mis).abs().item() < 1e-14
    assert (eff_mis - expected_mis).abs().item() < 1e-14
    assert (blended - expected_blend).abs().item() < 1e-14

    # Mix penalty negatives: Dirac stays bit-identical to x_fake; non-Dirac mixes cleanly with generator
    x_fake = torch.randn((12, 5), generator=gen)
    x_mis = torch.randn((12, 5), generator=gen) + 10.0
    pen_dirac = mix_pmi_penalty_negatives(x_fake, x_mis, zero_mask, mis_weight=0.40, generator=torch.Generator().manual_seed(1))
    assert torch.equal(pen_dirac, x_fake)

    pen_a = mix_pmi_penalty_negatives(x_fake, x_mis, mask, mis_weight=0.50, generator=torch.Generator().manual_seed(99))
    pen_b = mix_pmi_penalty_negatives(x_fake, x_mis, mask, mis_weight=0.50, generator=torch.Generator().manual_seed(99))
    assert torch.equal(pen_a, pen_b)
    # Rows where mask == 0 MUST remain exact x_fake
    zero_rows = mask < 0.5
    assert torch.equal(pen_a[zero_rows], x_fake[zero_rows])
    # Rows where mask == 1 must each be either x_fake or x_mis
    for i in range(12):
        assert torch.equal(pen_a[i], x_fake[i]) or torch.equal(pen_a[i], x_mis[i])


def test_pmi_loss_and_penalty_fp64_fwad_parity():
    torch.manual_seed(0)
    crit = _ZeroNormCondCritic(x_dim=8, c_dim=6, hidden_dim=24).to(dtype=torch.float64).eval()
    gen = torch.Generator(device="cpu").manual_seed(11)
    x_real = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    x_fake = torch.randn((8, 8), generator=gen, dtype=torch.float64)
    c = torch.randn((8, 6), generator=gen, dtype=torch.float64)
    perm = torch.roll(torch.arange(8), shifts=1)
    diff_mask = compute_pmi_diff_mask(x_real, perm, dtype=torch.float64)
    v = torch.randn((8, 8), generator=gen, dtype=torch.float64)

    # 1. Critic fp64 fwAD parity
    err_crit = _fp64_jvp_parity(lambda x: crit(x, c), x_real, v)
    assert err_crit < 1e-12, f"critic fwAD err={err_crit}"

    # 2. Convex PMI contrast loss fp64 fwAD parity w.r.t. x_real
    def _pmi_fn(xr: torch.Tensor) -> torch.Tensor:
        dr = crit(xr, c)
        df = crit(x_fake, c)
        dm = crit(xr[perm], c)
        d_adv = F.softplus(-(dr.reshape(-1) - df.reshape(-1))).mean()
        blended, _ = convex_pmi_contrast_loss(d_adv, dr, dm, diff_mask, mis_weight=0.40)
        return blended

    err_pmi = _fp64_jvp_parity(_pmi_fn, x_real, v)
    assert err_pmi < 1e-12, f"pmi contrast fwAD err={err_pmi}"

    # 3. End-to-end integration with UnifiedV22GANLoss + UnifiedV22CriticPenalty (mixed pen_neg inside fwAD!)
    crit_f32 = _ZeroNormCondCritic(x_dim=8, c_dim=6, hidden_dim=24)
    recipe = get_recipe("unified_v22", batch_size=16, num_particles=32, z_dim=8, total_steps=50)
    opt_d = recipe.make_critic_optimizer(crit_f32)
    loss_d = recipe.make_loss()
    pen_d = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_d, None)

    xr32 = torch.randn((16, 8), generator=torch.Generator().manual_seed(2))
    xf32 = torch.randn((16, 8), generator=torch.Generator().manual_seed(3))
    c32 = torch.randn((16, 6), generator=torch.Generator().manual_seed(4))

    opt_d.zero_grad(set_to_none=True)
    out = conditional_pmi_critic_loss(
        crit_f32,
        xr32,
        xf32,
        c32,
        adv_loss_fn=loss_d.d_loss,
        penalty_fn=pen_d,
        mis_weight=0.40,
        generator=torch.Generator().manual_seed(5),
    )
    assert isinstance(out, PMIContrastOutput)
    assert out.d_mis_logits is not None
    assert torch.isfinite(out.total_loss)
    assert torch.isfinite(out.penalty_loss)
    assert not torch.equal(out.pen_neg, xf32)  # mixed pen_neg actually active!
    out.total_loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in crit_f32.parameters())
    opt_d.step()

    # 4. Dirac batch through conditional_pmi_critic_loss skips mismatched forward & keeps pen_neg == x_fake
    call_count = {"n": 0}
    orig_fwd = crit_f32.forward

    def _counting_fwd(*args, **kwargs):
        call_count["n"] += 1
        return orig_fwd(*args, **kwargs)

    crit_f32.forward = _counting_fwd  # type: ignore[method-assign]
    xr_dirac = torch.ones((16, 8)) * 2.0
    out_dirac = conditional_pmi_critic_loss(
        crit_f32,
        xr_dirac,
        xf32,
        c32,
        adv_loss_fn=loss_d.d_loss,
        penalty_fn=None,
        mis_weight=0.40,
        generator=torch.Generator().manual_seed(6),
    )
    assert call_count["n"] == 2  # strictly d_real + d_fake, NO mismatched critic call!
    assert out_dirac.d_mis_logits is None
    assert float(out_dirac.d_mis.item()) == 0.0
    assert torch.equal(out_dirac.adv_loss, out_dirac.d_adv)
    assert torch.equal(out_dirac.pen_neg, xf32)


def test_pmi_contrast_behavioral_heldout_conditional_discrimination():
    """Verify PMI contrast breaks the spelling-sharpness shortcut & improves held-out conditional discrimination."""
    torch.manual_seed(0)
    n_classes = 8
    d_sem = 6
    d_orth = 6
    d_x = d_sem + d_orth
    d_c = 12

    # Reproduce the exact spelling-sharpness shortcut from theory-learnings.md §3 & §9:
    # Real x = [sem(cls), sharp_orth] sits on a sharp orthogonal manifold;
    # Fake x = [sem(cls), soft_orth] has IDENTICAL conditional class semantics sem(cls)
    # and differs ONLY in orthogonal sharpness! Without PMI contrast (mis_weight=0), D
    # exploits the sharpness shortcut and fails held-out (c, x_real) vs (c, x_wrong_real).
    g_proto = torch.Generator(device="cpu").manual_seed(42)
    ctx_protos = F.normalize(torch.randn((n_classes, d_c), generator=g_proto), dim=-1) * 2.5
    sem_protos = F.normalize(torch.randn((n_classes, d_sem), generator=g_proto), dim=-1) * 2.5
    sharp_orth_base = torch.ones((1, d_orth)) * 2.0

    def _sample_batch(bsz: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls = torch.randint(0, n_classes, (bsz,), generator=gen)
        c = ctx_protos[cls] + 0.05 * torch.randn((bsz, d_c), generator=gen)
        sem = sem_protos[cls]
        x_real = torch.cat((sem, sharp_orth_base.expand(bsz, d_orth)), dim=-1)
        # Same exact sem(cls), soft/blurred orth -> effortless sharpness tell when mis_weight == 0!
        soft_orth = 0.25 * torch.randn((bsz, d_orth), generator=gen)
        x_fake = torch.cat((sem, soft_orth), dim=-1)
        return c, x_real, x_fake

    def _train_critic(mis_weight: float) -> tuple[float, float, float]:
        torch.manual_seed(123)
        crit = _ZeroNormCondCritic(x_dim=d_x, c_dim=d_c, hidden_dim=48)
        recipe = get_recipe("unified_v22", batch_size=32, num_particles=32, z_dim=8, total_steps=120)
        opt_d = recipe.make_critic_optimizer(crit)
        loss_d = recipe.make_loss()
        pen_d = recipe.make_critic_penalty(opt_d)
        bind_formulation_records(recipe, opt_d, loss_d, None)

        g_data = torch.Generator(device="cpu").manual_seed(10)
        g_pmi = torch.Generator(device="cpu").manual_seed(20)
        for _ in range(120):
            c, xr, xf = _sample_batch(32, g_data)
            opt_d.zero_grad(set_to_none=True)
            out = conditional_pmi_critic_loss(
                crit,
                xr,
                xf,
                c,
                adv_loss_fn=loss_d.d_loss,
                penalty_fn=pen_d,
                mis_weight=mis_weight,
                generator=g_pmi,
            )
            out.total_loss.backward()
            opt_d.step()

        # Evaluate strictly on HELD-OUT sharp-real vs sharp-mismatched-real pairs (zero sharpness tell!)
        crit.eval()
        with torch.no_grad():
            g_eval = torch.Generator(device="cpu").manual_seed(999)
            cls_eval = torch.randint(0, n_classes, (256,), generator=g_eval)
            shift = torch.randint(1, n_classes, (256,), generator=g_eval)
            cls_wrong = (cls_eval + shift) % n_classes
            c_eval = ctx_protos[cls_eval] + 0.05 * torch.randn((256, d_c), generator=g_eval)
            xr_eval = torch.cat((sem_protos[cls_eval], sharp_orth_base.expand(256, d_orth)), dim=-1)
            xw_eval = torch.cat((sem_protos[cls_wrong], sharp_orth_base.expand(256, d_orth)), dim=-1)
            sr = crit(xr_eval, c_eval).reshape(-1)
            sw = crit(xw_eval, c_eval).reshape(-1)
            acc = float((sr > sw).float().mean().item())
            margin = float((sr - sw).mean().item())
            # Semantic control: random context shuffle destroys margin
            c_shuf = c_eval[torch.randperm(256, generator=g_eval)]
            sr_shuf = crit(xr_eval, c_shuf).reshape(-1)
            sw_shuf = crit(xw_eval, c_shuf).reshape(-1)
            shuf_margin = float((sr_shuf - sw_shuf).mean().item())
        return acc, margin, shuf_margin

    acc_base, margin_base, _ = _train_critic(mis_weight=0.0)
    acc_pmi, margin_pmi, shuf_margin_pmi = _train_critic(mis_weight=0.40)

    assert acc_pmi >= 0.95, f"PMI critic held-out acc too low: {acc_pmi:.4f} (base={acc_base:.4f})"
    assert acc_pmi > acc_base + 0.25, (
        f"PMI contrast did not break sharpness shortcut over baseline: "
        f"pmi={acc_pmi:.4f} vs base={acc_base:.4f}"
    )
    assert margin_pmi > margin_base + 1.0, (
        f"PMI margin={margin_pmi:.4f} did not clearly beat base margin={margin_base:.4f}"
    )
    assert abs(shuf_margin_pmi) < 0.25 * margin_pmi, (
        f"Context-shuffle semantic control failed: shuf_margin={shuf_margin_pmi:.4f} vs margin={margin_pmi:.4f}"
    )


# ---------------------------------------------------------------------------
# 2. Primitive 2: Joint-Fiber Unconditional Laguerre Critic ([alpha*c_proj, x_iso], K >= 2)
# ---------------------------------------------------------------------------


def test_joint_fiber_critic_shapes_dirac_fwad_and_checkpointing():
    gen = torch.Generator(device="cpu").manual_seed(31)
    c_train = torch.randn((128, 32), generator=gen)
    x_train = torch.randn((128, 16), generator=gen)

    crit = JointFiberLaguerreCritic(
        context_dim=32,
        target_dim=16,
        c_dim=8,
        alpha=6.0,
        hidden_dim=64,
        head_blocks=2,
    )
    crit.fit_step0(c_train, x_train)
    assert not crit.is_dirac
    assert crit.fiber_proj.active_dims == 8
    assert crit._fwad_path_is_attn_free is True

    # 1-draw, 3D K-draw, and flat B*K-draw shapes
    c_b = c_train[:8]
    x_1 = x_train[:8]
    x_3d = torch.randn((8, 4, 16), generator=gen)
    x_bk = x_3d.reshape(32, 16)

    j1 = crit.build_joint(c_b, x_1)
    j3 = crit.build_joint(c_b, x_3d)
    jbk = crit.build_joint(c_b, x_bk)
    assert j1.shape == (8, 24)
    assert j3.shape == (32, 24)
    assert torch.allclose(j3, jbk, atol=1e-6)
    assert crit.score_pair(c_b, x_3d, preserve_k_dim=True).shape == (8, 4, 1)

    # FP64 fwAD parity < 1e-12 on 1-arg forward(x_joint), score_pair(c, x), and K-draw score_pair
    crit64 = copy.deepcopy(crit).to(dtype=torch.float64).eval()
    j64 = j1.to(dtype=torch.float64)
    vj = torch.randn_like(j64)
    err_joint = _fp64_jvp_parity(crit64, j64, vj)
    assert err_joint < 1e-12, f"JointFiberLaguerreCritic 1-arg fwAD err={err_joint}"

    x64 = x_1.to(dtype=torch.float64)
    c64 = c_b.to(dtype=torch.float64)
    vx = torch.randn_like(x64)
    err_pair = _fp64_jvp_parity(lambda xx: crit64.score_pair(c64, xx), x64, vx)
    assert err_pair < 1e-12, f"JointFiberLaguerreCritic score_pair fwAD err={err_pair}"

    x3d64 = x_3d.to(dtype=torch.float64)
    vx3d = torch.randn_like(x3d64)
    err_k = _fp64_jvp_parity(lambda xx: crit64.score_pair(c64, xx), x3d64, vx3d)
    assert err_k < 1e-12, f"JointFiberLaguerreCritic K-draw fwAD err={err_k}"

    # Fresh-object state_dict continuation parity
    fresh = JointFiberLaguerreCritic(
        context_dim=32, target_dim=16, c_dim=8, alpha=6.0, hidden_dim=64, head_blocks=2
    )
    fresh.load_state_dict(crit.state_dict())
    assert torch.equal(fresh.score_pair(c_b, x_3d), crit.score_pair(c_b, x_3d))

    # Dirac safety: constant targets -> fiber_proj zeros, x_whitener identity, fwAD exact!
    x_dirac = torch.ones((64, 16)) * 5.0
    crit_dirac = JointFiberLaguerreCritic(context_dim=32, target_dim=16, c_dim=8, hidden_dim=32, head_blocks=1)
    crit_dirac.fit_step0(c_train[:64], x_dirac)
    assert crit_dirac.is_dirac
    assert crit_dirac.fiber_proj.is_dirac
    assert crit_dirac.x_whitener.is_dirac
    assert torch.all(crit_dirac.project_context(c_b) == 0.0)
    assert torch.allclose(crit_dirac.x_whitener.iso_w, torch.eye(16))

    cd64 = copy.deepcopy(crit_dirac).to(dtype=torch.float64).eval()
    err_dirac = _fp64_jvp_parity(lambda xx: cd64.score_pair(c64, xx), x64, vx)
    assert err_dirac < 1e-12, f"Dirac JointFiberLaguerreCritic fwAD err={err_dirac}"

    # JointFiberRealRing FIFO + fresh-object state_dict continuation
    ring = JointFiberRealRing(max_batches=3)
    b1 = torch.ones((4, 24)) * 1.0
    b2 = torch.ones((4, 24)) * 2.0
    b3 = torch.ones((4, 24)) * 3.0
    b4 = torch.ones((4, 24)) * 4.0
    assert ring.get_and_push(b1).shape == (4, 24)
    assert ring.get_and_push(b2).shape == (8, 24)
    sd = copy.deepcopy(ring.state_dict())
    ring_fresh = JointFiberRealRing(max_batches=3)
    ring_fresh.load_state_dict(sd)
    c_orig = ring.get_and_push(b3)
    c_fresh = ring_fresh.get_and_push(b3)
    assert torch.equal(c_orig, c_fresh)
    assert c_orig.shape == (12, 24)
    c4_orig = ring.get_and_push(b4)
    c4_fresh = ring_fresh.get_and_push(b4)
    assert torch.equal(c4_orig, c4_fresh)
    assert c4_orig.shape == (12, 24)  # bounded to max_batches=3
    assert ring.num_batches == 3


def test_joint_fiber_critic_behavioral_8way_multimodal_branching():
    """8-way multimodal conditional branching with ONLY 1 real (c_i, x_i) per context and K=8 draws."""
    torch.manual_seed(0)
    n_ctx = 4
    n_branch = 8
    d_c = 8
    d_x = 8
    z_dim = 8

    # 4 orthogonal context vectors; each context branches uniformly onto 8 distinct target vertices
    g_env = torch.Generator(device="cpu").manual_seed(77)
    ctx_bank = torch.eye(d_c)[:n_ctx] * 2.0
    # 32 well-separated mode centers (4 contexts x 8 branches) on a hypersphere
    modes = torch.zeros((n_ctx, n_branch, d_x))
    for ci in range(n_ctx):
        for bi in range(n_branch):
            ang = 2.0 * math.pi * float(bi) / float(n_branch)
            v = torch.zeros(d_x)
            # Context-specific subspace coordinates + 8-gon ring in orthogonal coords
            v[ci] = 2.0
            v[4] = 2.0 * math.cos(ang)
            v[5] = 2.0 * math.sin(ang)
            v[6] = 1.5 * math.cos(2.0 * ang + 0.5 * ci)
            v[7] = 1.5 * math.sin(2.0 * ang + 0.5 * ci)
            modes[ci, bi] = v

    def _sample_pairs(bsz: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_idx = torch.randint(0, n_ctx, (bsz,), generator=gen)
        b_idx = torch.randint(0, n_branch, (bsz,), generator=gen)
        c = ctx_bank[c_idx]
        x = modes[c_idx, b_idx]
        return c, x, c_idx

    c_fit, x_fit, _ = _sample_pairs(512, g_env)

    gen_net = _ZeroNormCondGenerator(z_dim=z_dim, c_dim=d_c, x_dim=d_x, hidden_dim=64)
    crit_pair = JointFiberLaguerreCritic(
        context_dim=d_c,
        target_dim=d_x,
        c_dim=4,
        alpha=5.0,
        hidden_dim=64,
        head_blocks=1,
    )
    crit_pair.fit_step0(c_fit, x_fit)
    real_ring = JointFiberRealRing(max_batches=4)

    bsz = 32
    k_draws = 8
    steps = 140
    recipe = get_recipe(
        "unified_v22",
        batch_size=bsz * 4,
        num_particles=64,
        z_dim=z_dim,
        total_steps=steps,
        t1c_chart_capacity=128,
        training_precision="float32",
    )
    prior = recipe.make_prior()
    opt_g = recipe.make_generator_optimizer(
        list(gen_net.parameters()), modules=[gen_net], latent_table=prior.z
    )
    opt_d = recipe.make_critic_optimizer(crit_pair)
    loss_pair = recipe.make_loss()
    prior_reg = recipe.make_prior_regularizer(prior=prior, reference=prior)
    pen_pair = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_pair, prior_reg, generator=gen_net)

    g_data = torch.Generator(device="cpu").manual_seed(101)
    g_prior = torch.Generator(device="cpu").manual_seed(102)

    for _ in range(steps):
        c_b, x_b, _ = _sample_pairs(bsz, g_data)
        x_pair_real = crit_pair.build_joint(c_b, x_b).detach()

        # Critic step (1-arg unconditional forward -> unlocks Laguerre Chart Atlas!)
        with torch.no_grad():
            z_d, _ = prior.sample(bsz, generator=g_prior)
            xf_d = gen_net(z_d, c_b)
            x_pair_fake_d = crit_pair.build_joint(c_b, xf_d).detach()

        opt_d.zero_grad(set_to_none=True)
        dr = crit_pair(x_pair_real)
        df = crit_pair(x_pair_fake_d)
        d_loss = loss_pair.d_loss(dr, df) + pen_pair(crit_pair, x_pair_real, x_pair_fake_d)
        assert torch.isfinite(d_loss)
        d_loss.backward()
        opt_d.step()

        # Generator step: K=8 draws per context vs FIFO ring of distinct real pairs
        x_pair_real_g = real_ring.get_and_push(x_pair_real)
        opt_g.zero_grad(set_to_none=True)
        z_g, rows_g = prior.sample(bsz * k_draws, generator=g_prior)
        xf_g = gen_net(z_g.reshape(bsz, k_draws, z_dim), c_b)
        x_pair_fake_g = crit_pair.build_joint(c_b, xf_g)

        with torch.no_grad():
            dr_g = crit_pair(x_pair_real_g)
        with critic_g_step_mode(crit_pair):
            df_g = crit_pair(x_pair_fake_g)
        g_loss = loss_pair.g_loss(df_g, dr_g)
        p_loss = prior_reg(prior.z)
        if hasattr(opt_g, "set_sampled_rows"):
            opt_g.set_sampled_rows(prior.z, rows_g)
        assert torch.isfinite(g_loss) and torch.isfinite(p_loss)
        constraint_geometry_backward(g_loss, opt_g, (p_loss,))
        opt_g.step()

    # Confirm 1-arg unconditional UnifiedV22GANLoss activated Laguerre charts!
    rec = loss_pair.record
    assert rec is not None
    assert bool(getattr(rec, "chart_initialized", False)) is True

    # Evaluate 8-way conditional branching entropy, mode coverage, and context validity
    gen_net.eval()
    all_modes_flat = modes.reshape(n_ctx * n_branch, d_x)
    ent_ratios: list[float] = []
    covs: list[float] = []
    valid_rates: list[float] = []
    g_eval = torch.Generator(device="cpu").manual_seed(555)
    with torch.no_grad():
        for ci in range(n_ctx):
            c_eval = ctx_bank[ci : ci + 1].expand(256, d_c)
            z_eval, _ = prior.sample(256, generator=g_eval)
            x_gen = gen_net(z_eval, c_eval)
            dists_all = torch.cdist(x_gen, all_modes_flat)
            nn_global = dists_all.argmin(dim=1)
            nn_ctx = nn_global // n_branch
            nn_branch = nn_global % n_branch
            valid_mask = nn_ctx == ci
            valid_rates.append(float(valid_mask.float().mean().item()))

            # Branch entropy & coverage among valid draws
            counts = torch.bincount(nn_branch[valid_mask], minlength=n_branch).double()
            cov = float((counts > 0).double().mean().item())
            p = counts / counts.sum().clamp_min(1.0)
            ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum().item())
            ent_ratios.append(ent / math.log(float(n_branch)))
            covs.append(cov)

    mean_valid = sum(valid_rates) / len(valid_rates)
    mean_cov = sum(covs) / len(covs)
    mean_ent = sum(ent_ratios) / len(ent_ratios)
    assert mean_valid >= 0.85, f"8-way cond validity too low: {mean_valid:.4f}"
    assert mean_cov >= 0.85, f"8-way mode coverage too low: {mean_cov:.4f}"
    assert mean_ent >= 0.80, f"8-way branching entropy ratio too low: {mean_ent:.4f}"


def test_joint_fiber_critic_behavioral_1to1_recall_and_dirac_training():
    """Verify JointFiberLaguerreCritic stays sharp on 1-to-1 deterministic recall AND safe on Dirac targets."""
    # Part A: 1-to-1 deterministic recall (8 contexts -> 8 distinct targets)
    torch.manual_seed(0)
    n_ctx = 8
    d_c = 8
    d_x = 8
    z_dim = 6
    ctx_bank = torch.eye(d_c) * 2.0
    tgt_bank = torch.roll(torch.eye(d_x), shifts=3, dims=1) * 2.5

    gen_net = _ZeroNormCondGenerator(z_dim=z_dim, c_dim=d_c, x_dim=d_x, hidden_dim=48)
    crit_pair = JointFiberLaguerreCritic(
        context_dim=d_c, target_dim=d_x, c_dim=8, alpha=4.0, hidden_dim=48, head_blocks=1
    )
    crit_pair.fit_step0(ctx_bank.repeat(16, 1), tgt_bank.repeat(16, 1))
    real_ring = JointFiberRealRing(max_batches=4)

    bsz = 32
    k_draws = 4
    steps = 100
    recipe = get_recipe(
        "unified_v22",
        batch_size=bsz * 4,
        num_particles=32,
        z_dim=z_dim,
        total_steps=steps,
        t1c_chart_capacity=64,
    )
    prior = recipe.make_prior()
    opt_g = recipe.make_generator_optimizer(list(gen_net.parameters()), modules=[gen_net], latent_table=prior.z)
    opt_d = recipe.make_critic_optimizer(crit_pair)
    loss_pair = recipe.make_loss()
    prior_reg = recipe.make_prior_regularizer(prior=prior, reference=prior)
    pen_pair = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_pair, prior_reg, generator=gen_net)

    g_data = torch.Generator(device="cpu").manual_seed(201)
    g_prior = torch.Generator(device="cpu").manual_seed(202)
    for _ in range(steps):
        idx = torch.randint(0, n_ctx, (bsz,), generator=g_data)
        c_b, x_b = ctx_bank[idx], tgt_bank[idx]
        x_pair_real = crit_pair.build_joint(c_b, x_b).detach()

        with torch.no_grad():
            z_d, _ = prior.sample(bsz, generator=g_prior)
            x_pair_fake_d = crit_pair.build_joint(c_b, gen_net(z_d, c_b)).detach()
        opt_d.zero_grad(set_to_none=True)
        d_loss = loss_pair.d_loss(crit_pair(x_pair_real), crit_pair(x_pair_fake_d)) + pen_pair(
            crit_pair, x_pair_real, x_pair_fake_d
        )
        d_loss.backward()
        opt_d.step()

        x_pair_real_g = real_ring.get_and_push(x_pair_real)
        opt_g.zero_grad(set_to_none=True)
        z_g, rows_g = prior.sample(bsz * k_draws, generator=g_prior)
        x_pair_fake_g = crit_pair.build_joint(c_b, gen_net(z_g.reshape(bsz, k_draws, z_dim), c_b))
        with torch.no_grad():
            dr_g = crit_pair(x_pair_real_g)
        with critic_g_step_mode(crit_pair):
            df_g = crit_pair(x_pair_fake_g)
        g_loss = loss_pair.g_loss(df_g, dr_g)
        p_loss = prior_reg(prior.z)
        if hasattr(opt_g, "set_sampled_rows"):
            opt_g.set_sampled_rows(prior.z, rows_g)
        constraint_geometry_backward(g_loss, opt_g, (p_loss,))
        opt_g.step()

    gen_net.eval()
    with torch.no_grad():
        g_eval = torch.Generator(device="cpu").manual_seed(303)
        eval_idx = torch.arange(n_ctx).repeat_interleave(16)
        z_eval, _ = prior.sample(len(eval_idx), generator=g_eval)
        x_gen = gen_net(z_eval, ctx_bank[eval_idx])
        pred_idx = torch.cdist(x_gen, tgt_bank).argmin(dim=1)
        recall_acc = float((pred_idx == eval_idx).float().mean().item())
        # Low intra-fiber dispersion (deterministic 1-to-1 collapse!)
        per_ctx_std = x_gen.reshape(n_ctx, 16, d_x).std(dim=1).mean().item()
    assert recall_acc >= 0.90, f"1-to-1 recall acc too low: {recall_acc:.4f}"
    assert per_ctx_std < 0.65, f"1-to-1 intra-fiber std too noisy: {per_ctx_std:.4f}"

    # Part B: Dirac target training stability (all contexts -> identical constant target x_0)
    torch.manual_seed(0)
    x0 = torch.full((1, d_x), 1.75)
    gen_dirac = _ZeroNormCondGenerator(z_dim=z_dim, c_dim=d_c, x_dim=d_x, hidden_dim=32)
    crit_dirac = JointFiberLaguerreCritic(
        context_dim=d_c, target_dim=d_x, c_dim=4, alpha=4.0, hidden_dim=32, head_blocks=1
    )
    crit_dirac.fit_step0(ctx_bank.repeat(8, 1), x0.expand(64, d_x))
    assert crit_dirac.is_dirac

    rec_d = get_recipe("unified_v22", batch_size=16, num_particles=16, z_dim=z_dim, total_steps=25)
    pr_d = rec_d.make_prior()
    og_d = rec_d.make_generator_optimizer(list(gen_dirac.parameters()), modules=[gen_dirac], latent_table=pr_d.z)
    od_d = rec_d.make_critic_optimizer(crit_dirac)
    ls_d = rec_d.make_loss()
    preg_d = rec_d.make_prior_regularizer(prior=pr_d, reference=pr_d)
    pen_d = rec_d.make_critic_penalty(od_d)
    bind_formulation_records(rec_d, od_d, ls_d, preg_d, generator=gen_dirac)

    gp_d = torch.Generator(device="cpu").manual_seed(404)
    for _ in range(25):
        c_b = ctx_bank.repeat(2, 1)
        x_b = x0.expand(16, d_x)
        xr_j = crit_dirac.build_joint(c_b, x_b).detach()
        with torch.no_grad():
            z_d, _ = pr_d.sample(16, generator=gp_d)
            xf_j = crit_dirac.build_joint(c_b, gen_dirac(z_d, c_b)).detach()
        od_d.zero_grad(set_to_none=True)
        dl = ls_d.d_loss(crit_dirac(xr_j), crit_dirac(xf_j)) + pen_d(crit_dirac, xr_j, xf_j)
        assert torch.isfinite(dl)
        dl.backward()
        od_d.step()

        og_d.zero_grad(set_to_none=True)
        z_g, rows_g = pr_d.sample(32, generator=gp_d)
        xf_g_j = crit_dirac.build_joint(c_b, gen_dirac(z_g.reshape(16, 2, z_dim), c_b))
        with torch.no_grad():
            dr_g = crit_dirac(xr_j)
        with critic_g_step_mode(crit_dirac):
            df_g = crit_dirac(xf_g_j)
        gl = ls_d.g_loss(df_g, dr_g)
        pl = preg_d(pr_d.z)
        if hasattr(og_d, "set_sampled_rows"):
            og_d.set_sampled_rows(pr_d.z, rows_g)
        assert torch.isfinite(gl) and torch.isfinite(pl)
        constraint_geometry_backward(gl, og_d, (pl,))
        og_d.step()

    assert all(torch.isfinite(p).all() for p in gen_dirac.parameters())
    assert all(torch.isfinite(p).all() for p in crit_dirac.parameters())


# ---------------------------------------------------------------------------
# 3. Primitive 3: Step-0 Empirical Zipf-vs-Hapax Support Rebalancing
# ---------------------------------------------------------------------------


def test_support_rebalancer_zipf_hapax_uniform_dirac_exact_formula():
    # 1. Empty tensor
    st_empty = compute_empirical_support_stats(torch.empty((0, 8)))
    assert isinstance(st_empty, SupportRebalanceStats)
    assert st_empty.vocab_size == 0
    assert st_empty.unif_frac == 0.0 and st_empty.n_unif == 0 and st_empty.zca_u_frac == 0.0

    # 2. Dirac / single-atom stream (V = 1)
    x_dirac = torch.ones((200, 6)) * 7.0
    st_dirac = compute_empirical_support_stats(x_dirac)
    assert st_dirac.vocab_size == 1
    assert st_dirac.skew == 0.0 and st_dirac.rel == 0.0
    assert st_dirac.unif_frac == 0.0 and st_dirac.n_unif == 0 and st_dirac.zca_u_frac == 0.0

    # 3. Exact uniform distribution (V = 48, 20 copies each) -> skew == 0 -> unif_frac == 0
    atoms_u = torch.arange(48, dtype=torch.float32).unsqueeze(1).expand(48, 4).contiguous()
    x_unif = atoms_u.repeat(20, 1)
    st_unif = compute_empirical_support_stats(x_unif)
    assert st_unif.vocab_size == 48
    assert abs(st_unif.skew) < 1e-12
    assert abs(st_unif.rel - 1.0) < 1e-12
    assert st_unif.unif_frac == 0.0 and st_unif.n_unif == 0 and st_unif.zca_u_frac == 0.0

    # 4. Zipf heavy-head prose-like stream (high skew + high rel -> hits 0.50 cap, n_unif == 256)
    v_zipf = 400
    ranks = torch.arange(1, v_zipf + 1, dtype=torch.float64)
    counts_zipf = torch.round(5000.0 / (ranks ** 1.15)).clamp_min(2.0).to(dtype=torch.long)
    atoms_zipf = torch.arange(v_zipf, dtype=torch.float32).unsqueeze(1)
    x_zipf = atoms_zipf.repeat_interleave(counts_zipf, dim=0)
    st_zipf = compute_empirical_support_stats(x_zipf)

    # Verify exact closed-form formula match
    p_z = counts_zipf.double() / counts_zipf.double().sum()
    h_z = float(-(p_z * torch.log(p_z)).sum().item())
    exp_skew_z = max(0.0, 1.0 - h_z / math.log(float(v_zipf)))
    exp_rel_z = float((counts_zipf >= 2).double().mean().item())
    exp_uf_z = min(0.50, 4.0 * exp_skew_z * (exp_rel_z ** 2))
    assert abs(st_zipf.skew - exp_skew_z) < 1e-12
    assert abs(st_zipf.rel - exp_rel_z) < 1e-12
    assert abs(st_zipf.unif_frac - exp_uf_z) < 1e-12
    assert st_zipf.unif_frac == pytest.approx(0.50, abs=1e-12)
    assert st_zipf.n_unif == 256
    assert st_zipf.zca_u_frac == pytest.approx(0.25, abs=1e-12)

    # 5. Hapax-heavy MIDI-like stream (~70% count-1 singletons -> rel^2 suppresses unif_frac!)
    v_hapax = 1000
    counts_hapax = torch.ones((v_hapax,), dtype=torch.long)
    # Top 300 atoms repeat with mild Zipf; remaining 700 are count-1 hapaxes
    ranks_h = torch.arange(1, 301, dtype=torch.float64)
    counts_hapax[:300] = torch.round(80.0 / (ranks_h ** 0.75)).clamp_min(2.0).to(dtype=torch.long)
    atoms_hapax = torch.arange(v_hapax, dtype=torch.float32).unsqueeze(1)
    x_hapax = atoms_hapax.repeat_interleave(counts_hapax, dim=0)
    st_hapax = compute_empirical_support_stats(x_hapax)

    p_h = counts_hapax.double() / counts_hapax.double().sum()
    h_h = float(-(p_h * torch.log(p_h)).sum().item())
    exp_skew_h = max(0.0, 1.0 - h_h / math.log(float(v_hapax)))
    exp_rel_h = float((counts_hapax >= 2).double().mean().item())
    exp_uf_h = min(0.50, 4.0 * exp_skew_h * (exp_rel_h ** 2))
    assert abs(st_hapax.skew - exp_skew_h) < 1e-12
    assert abs(st_hapax.rel - exp_rel_h) < 1e-12
    assert abs(st_hapax.unif_frac - exp_uf_h) < 1e-12
    assert 0.0 < st_hapax.unif_frac < 0.15  # quadratically suppressed well below 0.50!
    assert st_hapax.unif_frac < st_zipf.unif_frac
    assert 0 < st_hapax.n_unif < 45

    # Support-balanced manifold weight formula
    w96 = compute_support_balanced_man_weight(unif_frac=0.50, particle_dim=96)
    w136 = compute_support_balanced_man_weight(unif_frac=0.50, particle_dim=136)
    assert w96 == pytest.approx(2.75, abs=1e-12)
    assert w136 == pytest.approx(2.75 * (96.0 / 136.0), abs=1e-12)


def test_support_rebalancer_checkpoint_determinism_and_balanced_zca():
    # Build Zipf-skewed stream in R^16 where rare atoms occupy orthogonal subspace
    g = torch.Generator(device="cpu").manual_seed(77)
    v_n = 120
    atoms = torch.randn((v_n, 16), generator=g)
    # Give head atoms small variance on dims 8..15 and rare atoms large variance on dims 8..15
    atoms[:10, 8:] *= 0.1
    atoms[10:, 8:] *= 1.5
    ranks = torch.arange(1, v_n + 1, dtype=torch.float64)
    counts = torch.round(800.0 / (ranks ** 1.3)).clamp_min(2.0).to(dtype=torch.long)
    stream = atoms.repeat_interleave(counts, dim=0)

    reb = EmpiricalSupportRebalancer(unif_base=128, unif_cap=0.50, unif_scale=4.0)
    reb.fit(stream)
    assert reb.fitted
    assert reb.vocab_size == v_n
    assert 0.20 < reb.unif_frac <= 0.50

    # Global RNG isolation & determinism
    global_before = torch.get_rng_state().clone()
    batch_in = stream[:32]
    rb_a, pen_a = reb.build_rebalanced_batch(batch_in, generator=torch.Generator().manual_seed(1234))
    rb_b, pen_b = reb.build_rebalanced_batch(batch_in, generator=torch.Generator().manual_seed(1234))
    assert torch.equal(torch.get_rng_state(), global_before)
    assert torch.equal(rb_a, rb_b)
    assert torch.equal(pen_a, pen_b)
    assert rb_a.shape == (32 + reb.n_unif, 16)
    assert pen_a.shape == (32, 16)

    # Fresh unfitted object state_dict / load_state_dict continuation
    fresh = EmpiricalSupportRebalancer(unif_base=128, unif_cap=0.50, unif_scale=4.0)
    assert not fresh.fitted
    fresh.load_state_dict(copy.deepcopy(reb.state_dict()))
    assert fresh.fitted
    assert fresh.vocab_size == reb.vocab_size
    assert fresh.unif_frac == pytest.approx(reb.unif_frac, abs=1e-15)
    assert fresh.n_unif == reb.n_unif
    assert fresh.zca_u_frac == pytest.approx(reb.zca_u_frac, abs=1e-15)
    rb_f, pen_f = fresh.build_rebalanced_batch(batch_in, generator=torch.Generator().manual_seed(1234))
    assert torch.equal(rb_a, rb_f)
    assert torch.equal(pen_a, pen_f)

    # Corrupted checkpoint must be rejected
    bad_sd = copy.deepcopy(reb.state_dict())
    bad_sd["unif_frac_buf"] = torch.tensor(0.95, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="unif_frac"):
        EmpiricalSupportRebalancer().load_state_dict(bad_sd)

    # Verify balanced ZCA using reb.zca_u_frac reduces rare-vs-head radius inflation vs stream-only ZCA
    zca_stream = BoundedZCAWhitener(dim=16, sv_max=3.0).fit(stream, unique_frac=0.0)
    zca_bal = BoundedZCAWhitener(dim=16, sv_max=3.0).fit(
        stream, unique_samples=reb.unique_support, unique_frac=reb.zca_u_frac
    )
    head_r_s = zca_stream(atoms[:10]).norm(dim=-1).mean().item()
    rare_r_s = zca_stream(atoms[60:]).norm(dim=-1).mean().item()
    head_r_b = zca_bal(atoms[:10]).norm(dim=-1).mean().item()
    rare_r_b = zca_bal(atoms[60:]).norm(dim=-1).mean().item()
    ratio_stream = rare_r_s / max(head_r_s, 1e-6)
    ratio_bal = rare_r_b / max(head_r_b, 1e-6)
    assert ratio_bal < ratio_stream, (
        f"Balanced ZCA should reduce rare/head radius distortion: bal={ratio_bal:.3f} vs stream={ratio_stream:.3f}"
    )


# ---------------------------------------------------------------------------
# 4. Primitive 4: EMA-D + Shift-Invariant Zero-Softmax Top-K + Median-Gap Gumbel
# ---------------------------------------------------------------------------


def test_ema_critic_tracker_warmup_hook_isolation_fwad_and_checkpoint_continuation():
    torch.manual_seed(0)
    live = JointFiberLaguerreCritic(context_dim=12, target_dim=8, c_dim=4, hidden_dim=32, head_blocks=1)
    c_fit = torch.randn((64, 12), generator=torch.Generator().manual_seed(1))
    x_fit = torch.randn((64, 8), generator=torch.Generator().manual_seed(2))
    live.fit_step0(c_fit, x_fit)

    # Attach Unified-v22 critic hook to live critic via recipe to verify EMA strips live hooks!
    recipe = get_recipe("unified_v22", batch_size=16, num_particles=16, z_dim=6, total_steps=20)
    opt_d = recipe.make_critic_optimizer(live)
    loss_d = recipe.make_loss()
    bind_formulation_records(recipe, opt_d, loss_d, None)

    ema = EMACriticTracker(live, max_decay=0.99, use_warmup=True, warmup_offset=10.0)
    assert ema._fwad_path_is_attn_free is True
    assert ema.updates == 0
    assert ema.compute_decay(1) == pytest.approx(2.0 / 11.0, abs=1e-12)
    assert ema.compute_decay(1000) == pytest.approx(0.99, abs=1e-12)

    # Evaluating EMA must NOT pollute live critic's record probes or captures
    x_probe = live.build_joint(c_fit[:16], x_fit[:16])
    n_probes_before = len(opt_d.record._d_probe_list)
    _ = ema(x_probe)
    assert len(opt_d.record._d_probe_list) == n_probes_before
    assert not any(p.requires_grad for p in ema.parameters())

    # Uninterrupted steps 1..10 vs checkpoint at step 5 + fresh EMACriticTracker continuation 6..10
    live_copy = copy.deepcopy(live)
    ema_unint = EMACriticTracker(live_copy, max_decay=0.99, use_warmup=True, warmup_offset=10.0)
    g_step = torch.Generator(device="cpu").manual_seed(88)
    saved_sd: Optional[dict[str, Any]] = None
    ema_resumed: Optional[EMACriticTracker] = None

    for step in range(1, 11):
        with torch.no_grad():
            for p in live_copy.parameters():
                p.add_(0.05 * torch.randn(p.shape, generator=g_step))
        d_applied = ema_unint.update(live_copy)
        assert d_applied == pytest.approx(min(0.99, float(step + 1) / float(step + 10)), abs=1e-12)
        if step == 5:
            saved_sd = copy.deepcopy(ema_unint.state_dict())
            # Build completely fresh tracker from differently-initialized critic
            blank_crit = JointFiberLaguerreCritic(context_dim=12, target_dim=8, c_dim=4, hidden_dim=32, head_blocks=1)
            ema_resumed = EMACriticTracker(blank_crit, max_decay=0.99, use_warmup=True, warmup_offset=10.0)
            ema_resumed.load_state_dict(saved_sd)
            assert ema_resumed.updates == 5
        elif step > 5:
            assert ema_resumed is not None
            ema_resumed.update(live_copy)

    assert ema_resumed is not None
    assert ema_resumed.updates == 10
    for (k1, v1), (k2, v2) in zip(ema_unint.state_dict().items(), ema_resumed.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.equal(v1, v2), f"EMA checkpoint continuation diverged at {k1}"

    # Verify direct update_ema_module functional helper matches lerp
    m_src = nn.Linear(4, 2)
    m_dst = copy.deepcopy(m_src)
    with torch.no_grad():
        m_src.weight.add_(2.0)
    w_before = m_dst.weight.detach().clone()
    update_ema_module(m_dst, m_src, decay=0.75)
    assert torch.allclose(m_dst.weight, w_before + 0.5, atol=1e-6)

    # Verify EMA weights genuinely moved toward live weights (not stuck at init or equal to live)
    init_w = live.inp_proj.weight.detach()
    live_w = live_copy.inp_proj.weight.detach()
    ema_w = ema_unint.ema_module.inp_proj.weight.detach()
    assert (ema_w - init_w).abs().max().item() > 1e-3
    assert (ema_w - live_w).abs().max().item() > 1e-3

    # FP64 fwAD parity < 1e-12 on EMACriticTracker
    ema64 = copy.deepcopy(ema_unint).to(dtype=torch.float64).eval()
    j64 = x_probe.to(dtype=torch.float64)
    vj = torch.randn_like(j64)
    err_ema = _fp64_jvp_parity(ema64, j64, vj)
    assert err_ema < 1e-12, f"EMACriticTracker fwAD err={err_ema}"


def test_median_gap_gumbel_shift_scale_invariance_lower_median_and_rng_isolation():
    gen_s = torch.Generator(device="cpu").manual_seed(55)
    s_cond = torch.randn((32, 16), generator=gen_s, dtype=torch.float64) * 1.5
    s_man = torch.randn((32, 16), generator=gen_s, dtype=torch.float64) * 2.0

    # 1. Exact shift invariance on BOTH s_cond and s_man (global and per-row shifts, including +1000.0)
    row_shift_c = torch.linspace(-500.0, 1000.0, 32, dtype=torch.float64).unsqueeze(1)
    row_shift_m = torch.linspace(1000.0, -300.0, 32, dtype=torch.float64).unsqueeze(1)

    idx_0, tau_0 = select_topk_median_gap_gumbel(
        s_cond, s_man, top_k_man=7, gap_mult=5.5, tau_max=5.5, top_n=7, generator=torch.Generator().manual_seed(7)
    )
    idx_shift, tau_shift = select_topk_median_gap_gumbel(
        s_cond + row_shift_c,
        s_man + row_shift_m,
        top_k_man=7,
        gap_mult=5.5,
        tau_max=5.5,
        top_n=7,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(idx_0, idx_shift)
    assert (tau_0 - tau_shift).abs().max().item() < 1e-11

    # 2. Scale invariance of tau (below tau_max clip): scaling s_cond by lam scales tau by lam
    lam = 0.25
    _, tau_base = select_topk_median_gap_gumbel(
        s_cond, s_man, top_k_man=7, gap_mult=5.5, tau_max=100.0, top_n=7, generator=torch.Generator().manual_seed(7)
    )
    _, tau_scaled = select_topk_median_gap_gumbel(
        s_cond * lam, s_man, top_k_man=7, gap_mult=5.5, tau_max=100.0, top_n=7, generator=torch.Generator().manual_seed(7)
    )
    assert (tau_scaled - lam * tau_base).abs().max().item() < 1e-12

    # 3. Exact lower-median check (g_len = 6 -> sorted_gaps[:, 2], NOT average of [2] and [3])
    # Top-7 values: [20, 10, 9, 8.9, 8.8, 8.7, 8.6] -> gaps = [10, 1, 0.1, 0.1, 0.1, 0.1]
    # sorted_gaps = [0.1, 0.1, 0.1, 0.1, 1.0, 10.0]; lower median idx (6-1)//2 = 2 -> 0.1!
    # Also test [20, 19, 18, 17, 10, 9, 8] -> gaps = [1, 1, 1, 7, 1, 1] -> sorted=[1,1,1,1,1,7]
    # Better contrast between idx 2 and idx 3: gaps = [0.1, 0.2, 0.3, 2.0, 3.0, 4.0]
    vals_row = torch.tensor([[10.0, 6.0, 3.0, 1.0, 0.7, 0.5, 0.4]], dtype=torch.float64)
    # gaps = [4.0, 3.0, 2.0, 0.3, 0.2, 0.1] -> sorted = [0.1, 0.2, 0.3, 2.0, 3.0, 4.0]
    # lower median = 0.3 (NOT 0.5*(0.3+2.0)=1.15!)
    _, tau_lm = select_topk_median_gap_gumbel(
        vals_row, None, gap_mult=1.0, tau_max=100.0, top_n=7, generator=torch.Generator().manual_seed(0)
    )
    assert tau_lm.item() == pytest.approx(0.3, abs=1e-12)

    # 4. Exact global RNG isolation & k_eff == 1 untouched
    g_state = torch.get_rng_state().clone()
    g_local = torch.Generator(device="cpu").manual_seed(42)
    g_local_before = g_local.get_state().clone()
    idx_k1, tau_k1 = select_topk_median_gap_gumbel(s_cond[:, :1], s_man[:, :1], generator=g_local)
    assert torch.equal(idx_k1, torch.zeros((32,), dtype=torch.long))
    assert torch.all(tau_k1 == 0.0)
    assert torch.equal(g_local.get_state(), g_local_before)  # k=1 did not consume RNG!
    assert torch.equal(torch.get_rng_state(), g_state)

    # 5. Candidate gathering helper
    cands = torch.randn((32, 16, 5), generator=gen_s, dtype=torch.float64)
    sel = select_best_of_k_candidates(
        cands, s_cond, s_man, top_k_man=7, gap_mult=5.5, tau_max=5.5, generator=torch.Generator().manual_seed(7)
    )
    assert isinstance(sel, BestOfKSelection)
    assert torch.equal(sel.best_idx, idx_0)
    assert torch.equal(sel.selected, cands[torch.arange(32), idx_0])


def test_median_gap_gumbel_dirac_collapse_and_multimodal_diversity_vs_greedy():
    # Part A: Automatic tau -> 0 exact greedy on Dirac & bimodal unique-winner recall across splits m=1..6
    # On-manifold draws (indices 0..6) score high on s_man (+2.0), off-manifold draws (7..15) score low (-2.0).
    s_man_split = torch.full((128, 16), -2.0, dtype=torch.float32)
    s_man_split[:, :7] = 2.0

    # Exact Dirac (all draws identical)
    s_dirac = torch.full((64, 16), 3.25, dtype=torch.float32)
    _, tau_dirac = select_topk_median_gap_gumbel(
        s_dirac, s_man_split[:64], top_k_man=7, gap_mult=5.5, tau_max=5.5, generator=torch.Generator().manual_seed(1)
    )
    assert torch.all(tau_dirac == 0.0)

    # Bimodal deterministic recall: m copies of true winner (score +6.0) among the 7 on-manifold draws
    # + (7 - m) wrong on-manifold draws (score -2.0) + 9 off-manifold draws
    for m_winners in (1, 2, 3, 4, 5, 6):
        s_bi = torch.full((128, 16), -2.0, dtype=torch.float32)
        s_bi[:, :m_winners] = 6.0
        idx_bi, tau_bi = select_topk_median_gap_gumbel(
            s_bi,
            s_man_split,
            top_k_man=7,
            gap_mult=5.5,
            tau_max=5.5,
            top_n=7,
            generator=torch.Generator().manual_seed(10 + m_winners),
        )
        assert torch.all(tau_bi == 0.0), f"Expected exact tau=0 on bimodal m={m_winners}, got max={tau_bi.max().item()}"
        assert bool((idx_bi < m_winners).all().item()), f"Bimodal m={m_winners} failed to pick winner!"

        # Also test single-critic (s_man=None) with tiny jitter (1e-4) -> tau collapses near 0 and picks winner 100%
        g_j = torch.Generator(device="cpu").manual_seed(200 + m_winners)
        s_bi_jit = s_bi + 1e-4 * torch.randn((128, 16), generator=g_j)
        idx_jit, tau_jit = select_topk_median_gap_gumbel(
            s_bi_jit,
            None,
            gap_mult=5.5,
            tau_max=5.5,
            top_n=7,
            generator=torch.Generator().manual_seed(300 + m_winners),
        )
        assert float(tau_jit.mean().item()) < 5e-3
        assert float((idx_jit < m_winners).float().mean().item()) == 1.0

    # Part B: Multimodal diversity vs greedy argmax_K collapse (while filtering off-manifold draws!)
    # 16 draws per row: 8 on-manifold modes (indices 0..7, s_man ~ +2.0) with mild Zipf-tilted s_cond,
    # plus 8 off-manifold gibberish draws (indices 8..15, s_man ~ -3.0) with high noisy s_cond!
    n_trials = 512
    g_mm = torch.Generator(device="cpu").manual_seed(42)
    mode_base_scores = torch.tensor([1.30, 1.15, 1.02, 0.90, 0.78, 0.66, 0.55, 0.45], dtype=torch.float32)
    s_cond_on = mode_base_scores.unsqueeze(0) + 0.06 * torch.randn((n_trials, 8), generator=g_mm)
    s_cond_off = 2.5 + 0.2 * torch.randn((n_trials, 8), generator=g_mm)  # tempting off-manifold hallucination!
    s_cond_mm = torch.cat((s_cond_on, s_cond_off), dim=1)

    s_man_on = 2.0 + 0.1 * torch.randn((n_trials, 8), generator=g_mm)
    s_man_off = -3.0 + 0.1 * torch.randn((n_trials, 8), generator=g_mm)
    s_man_mm = torch.cat((s_man_on, s_man_off), dim=1)

    # Greedy argmax_K(s_cond + s_man): collapses onto mode 0!
    greedy_idx = (s_cond_mm + s_man_mm).argmax(dim=1)
    greedy_on_rate = float((greedy_idx < 8).float().mean().item())
    greedy_counts = torch.bincount(greedy_idx.clamp_max(7), minlength=8).double()
    p_greedy = greedy_counts / greedy_counts.sum().clamp_min(1.0)
    greedy_ent = float(-(p_greedy * torch.log(p_greedy.clamp_min(1e-30))).sum().item()) / math.log(8.0)

    # Shift-invariant topk(s_m) + Median-Gap Gumbel-Max: 100% on-manifold AND high multimodal diversity!
    sel_idx, tau_mm = select_topk_median_gap_gumbel(
        s_cond_mm,
        s_man_mm,
        top_k_man=7,
        gap_mult=5.5,
        tau_max=5.5,
        top_n=7,
        generator=torch.Generator().manual_seed(99),
    )
    sel_on_rate = float((sel_idx < 8).float().mean().item())
    sel_counts = torch.bincount(sel_idx[sel_idx < 8], minlength=8).double()
    p_sel = sel_counts / sel_counts.sum().clamp_min(1.0)
    sel_ent = float(-(p_sel * torch.log(p_sel.clamp_min(1e-30))).sum().item()) / math.log(8.0)
    sel_unique_modes = int((sel_counts > 0).sum().item())

    assert sel_on_rate == 1.0, f"Off-manifold draw leaked past topk(s_m): on_rate={sel_on_rate}"
    assert float(tau_mm.mean().item()) > 0.3, f"Expected active positive tau on multimodal scores, got {tau_mm.mean().item()}"
    assert sel_unique_modes >= 7, f"Expected >=7/8 modes covered, got {sel_unique_modes}"
    assert sel_ent > greedy_ent + 0.45, (
        f"Median-Gap Gumbel should break greedy collapse: sel_ent={sel_ent:.4f} vs greedy_ent={greedy_ent:.4f} "
        f"(greedy_on={greedy_on_rate:.3f})"
    )


# ---------------------------------------------------------------------------
# 5. CUDA Determinism & CPU/CUDA Parity Across All 4 Primitives
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_all_four_primitives_cuda_determinism_and_parity():
    dev = torch.device("cuda:0")

    # 1. PMI contrast + mixed pen_neg on CUDA (deterministic with CUDA generator & CPU generator)
    crit_c = _ZeroNormCondCritic(x_dim=8, c_dim=6, hidden_dim=24).to(dev)
    recipe = get_recipe("unified_v22", batch_size=16, num_particles=16, z_dim=6, total_steps=20)
    opt_d = recipe.make_critic_optimizer(crit_c)
    loss_d = recipe.make_loss()
    pen_d = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_d, None)

    g_in = torch.Generator(device=dev).manual_seed(11)
    xr = torch.randn((16, 8), generator=g_in, device=dev)
    xf = torch.randn((16, 8), generator=g_in, device=dev)
    c = torch.randn((16, 6), generator=g_in, device=dev)
    o1 = conditional_pmi_critic_loss(
        crit_c, xr, xf, c, adv_loss_fn=loss_d.d_loss, penalty_fn=pen_d, mis_weight=0.40,
        generator=torch.Generator(device=dev).manual_seed(22),
    )
    o2 = conditional_pmi_critic_loss(
        crit_c, xr, xf, c, adv_loss_fn=loss_d.d_loss, penalty_fn=pen_d, mis_weight=0.40,
        generator=torch.Generator(device=dev).manual_seed(22),
    )
    assert torch.allclose(o1.adv_loss, o2.adv_loss, atol=1e-6)
    assert torch.equal(o1.pen_neg, o2.pen_neg)
    assert o1.pen_neg.device == dev
    assert torch.isfinite(o1.total_loss)

    # 2. JointFiberLaguerreCritic + Ring on CUDA
    c_tr = torch.randn((64, 16), generator=torch.Generator(device=dev).manual_seed(3), device=dev)
    x_tr = torch.randn((64, 10), generator=torch.Generator(device=dev).manual_seed(4), device=dev)
    jcrit = JointFiberLaguerreCritic(context_dim=16, target_dim=10, c_dim=6, hidden_dim=32, head_blocks=1).to(dev)
    jcrit.fit_step0(c_tr, x_tr)
    j_out = jcrit.score_pair(c_tr[:8], torch.randn((8, 4, 10), generator=g_in, device=dev), preserve_k_dim=True)
    assert j_out.device == dev and j_out.shape == (8, 4, 1) and torch.isfinite(j_out).all()

    ring_gpu = JointFiberRealRing(max_batches=3).to(dev)
    xj = jcrit.build_joint(c_tr[:8], x_tr[:8])
    comb = ring_gpu.get_and_push(xj)
    assert comb.device == dev and comb.shape == (8, 16)

    # 3. EmpiricalSupportRebalancer on CUDA matches CPU exact stats
    atoms_cpu = torch.arange(32, dtype=torch.float32).unsqueeze(1).expand(32, 4).contiguous()
    counts = torch.round(300.0 / (torch.arange(1, 33, dtype=torch.float64) ** 1.2)).clamp_min(2.0).to(torch.long)
    stream_cpu = atoms_cpu.repeat_interleave(counts, dim=0)
    reb_cpu = EmpiricalSupportRebalancer().fit(stream_cpu)
    reb_gpu_mod = EmpiricalSupportRebalancer().to(dev)
    reb_gpu = reb_gpu_mod.fit(stream_cpu.to(dev))
    assert reb_cpu.vocab_size == reb_gpu.vocab_size
    assert abs(reb_cpu.unif_frac - reb_gpu.unif_frac) < 1e-12
    assert reb_cpu.n_unif == reb_gpu.n_unif
    rb_g, pen_g = reb_gpu_mod.build_rebalanced_batch(
        stream_cpu[:16].to(dev), generator=torch.Generator(device=dev).manual_seed(5)
    )
    assert rb_g.device == dev and pen_g.device == dev

    # 4. EMACriticTracker + select_topk_median_gap_gumbel on CUDA (deterministic with both CPU and CUDA generators)
    ema_gpu = EMACriticTracker(jcrit).to(dev)
    ema_gpu.update(jcrit)
    assert ema_gpu(xj).device == dev

    sc = torch.randn((32, 16), generator=g_in, device=dev)
    sm = torch.randn((32, 16), generator=g_in, device=dev)
    i_a, t_a = select_topk_median_gap_gumbel(sc, sm, generator=torch.Generator(device=dev).manual_seed(77))
    i_b, t_b = select_topk_median_gap_gumbel(sc, sm, generator=torch.Generator(device=dev).manual_seed(77))
    assert i_a.device == dev and t_a.device == dev
    assert torch.equal(i_a, i_b)
    assert torch.equal(t_a, t_b)
    # Also works cleanly when caller passes a CPU generator for CUDA scores
    i_c, t_c = select_topk_median_gap_gumbel(sc, sm, generator=torch.Generator(device="cpu").manual_seed(77))
    assert i_c.device == dev and t_c.device == dev


def test_edge_cases_validation_and_multi_kwargs_integration():
    # 1. PMI validation, bsz=1, compare_target slice, and multi-kwargs forwarding to UnifiedV22CriticPenalty
    class _KwargsCondCritic(nn.Module):
        _fwad_path_is_attn_free: bool = True

        def __init__(self) -> None:
            super().__init__()
            self.lx = nn.Linear(6, 16)
            self.la = nn.Linear(4, 16)
            self.lb = nn.Linear(3, 16)
            self.out = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor, c_pos: torch.Tensor, *, c_kw: torch.Tensor) -> torch.Tensor:
            return self.out(F.gelu(self.lx(x) + self.la(c_pos.detach()) + self.lb(c_kw.detach())))

    kc = _KwargsCondCritic()
    recipe = get_recipe("unified_v22", batch_size=8, num_particles=16, z_dim=4, total_steps=10)
    opt_d = recipe.make_critic_optimizer(kc)
    loss_d = recipe.make_loss()
    pen_d = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_d, None)

    g = torch.Generator(device="cpu").manual_seed(3)
    xr = torch.randn((8, 6), generator=g)
    xf = torch.randn((8, 6), generator=g)
    cp = torch.randn((8, 4), generator=g)
    ck = torch.randn((8, 3), generator=g)
    # Compare only on slice xr[:, :4] (matching target_z vs [target_z, done_logit])
    out = conditional_pmi_critic_loss(
        kc, xr, xf, cp, adv_loss_fn=loss_d.d_loss, penalty_fn=pen_d,
        mis_weight=0.40, compare_target=xr[:, :4], generator=torch.Generator().manual_seed(9), c_kw=ck,
    )
    assert torch.isfinite(out.total_loss) and torch.isfinite(out.penalty_loss)
    out.total_loss.backward()

    # bsz == 1 safe (no crash, skips mismatch)
    out1 = conditional_pmi_critic_loss(kc, xr[:1], xf[:1], cp[:1], mis_weight=0.40, c_kw=ck[:1])
    assert out1.d_mis_logits is None and float(out1.d_mis.item()) == 0.0

    # Invalid mis_weight and bsz == 0 rejected
    with pytest.raises(ValueError):
        conditional_pmi_critic_loss(kc, xr[:0], xf[:0], cp[:0], c_kw=ck[:0])
    with pytest.raises(ValueError):
        convex_pmi_contrast_loss(out1.d_adv, out1.d_real, out1.d_fake, out1.diff_mask, mis_weight=1.5)

    # 2. BoundedZCAWhitener direct fp64 fwAD parity + JointFiberProjector c_dim > context_dim + high-D
    zca = BoundedZCAWhitener(dim=12, sv_max=3.0).fit(torch.randn((64, 12), generator=g))
    zca64 = copy.deepcopy(zca).to(dtype=torch.float64)
    x64 = torch.randn((8, 12), generator=g, dtype=torch.float64)
    v64 = torch.randn((8, 12), generator=g, dtype=torch.float64)
    assert _fp64_jvp_parity(zca64, x64, v64) < 1e-13

    fp_over = JointFiberProjector(context_dim=4, c_dim=8, pca_whiten="sqrt").fit(torch.randn((32, 4), generator=g))
    assert fp_over.active_dims == 4
    proj_over = fp_over(torch.randn((5, 4), generator=g))
    assert proj_over.shape == (5, 8)
    assert torch.all(proj_over[:, 4:] == 0.0)

    # High-D JointFiberLaguerreCritic (d_c=192, d_x=64, alpha_scale_ref_dim=32.0, use_x_whitener=False)
    jhi = JointFiberLaguerreCritic(
        context_dim=192, target_dim=64, c_dim=8, alpha=6.0, alpha_scale_ref_dim=32.0,
        hidden_dim=32, head_blocks=1, use_x_whitener=False,
    )
    assert jhi.alpha == pytest.approx(6.0 * math.sqrt(2.0), abs=1e-12)
    jhi.fit_step0(torch.randn((96, 192), generator=g), torch.randn((96, 64), generator=g))
    assert jhi.fiber_proj.active_dims == 8
    assert jhi.score_pair(torch.randn((4, 192), generator=g), torch.randn((4, 2, 64), generator=g)).shape == (8, 1)

    # Corrupted JointFiberRealRing checkpoint rejected
    bad_ring_sd = {
        "ring_data": torch.zeros((5, 8)),
        "batch_lengths": torch.tensor([2, 2], dtype=torch.long),  # sum=4 != 5
    }
    with pytest.raises(RuntimeError, match="ring_data"):
        JointFiberRealRing(max_batches=4).load_state_dict(bad_ring_sd)

    # 3. EmpiricalSupportRebalancer penalty_batch_size < stream_batch and integer/3D input
    int_samples = torch.randint(0, 20, (200, 2, 3), generator=g)
    reb = EmpiricalSupportRebalancer(unif_base=64)
    st = reb.fit(int_samples)
    assert st.vocab_size > 1
    stream_256 = torch.randn((128, 6), generator=g)
    rb, pen = reb.build_rebalanced_batch(stream_256, penalty_batch_size=32, generator=torch.Generator().manual_seed(1))
    assert rb.shape == (128 + reb.n_unif, 6)
    assert pen.shape == (32, 6)

    # 4. EMACriticTracker fixed decay & corrupted checkpoint rejection + Best-of-K edge cases (B=0, K=2, top_k_man=1)
    ema_fixed = EMACriticTracker(kc, max_decay=0.95, use_warmup=False)
    assert ema_fixed.update(kc) == pytest.approx(0.95, abs=1e-12)
    bad_ema_sd = copy.deepcopy(ema_fixed.state_dict())
    bad_ema_sd["num_updates"] = torch.tensor(-1, dtype=torch.long)
    with pytest.raises(RuntimeError, match="num_updates"):
        EMACriticTracker(kc).load_state_dict(bad_ema_sd)

    idx_empty, tau_empty = select_topk_median_gap_gumbel(torch.empty((0, 4)), torch.empty((0, 4)))
    assert idx_empty.shape == (0,) and tau_empty.shape == (0,)
    idx_k2, tau_k2 = select_topk_median_gap_gumbel(
        torch.tensor([[1.0, 0.2], [0.5, 0.5]]), None, gap_mult=2.0, tau_max=5.0, generator=torch.Generator().manual_seed(0)
    )
    assert idx_k2.shape == (2,) and tau_k2[0].item() == pytest.approx(1.6, abs=1e-6) and tau_k2[1].item() == 0.0
    idx_tk1, tau_tk1 = select_topk_median_gap_gumbel(
        torch.tensor([[1.0, 9.0, 2.0]]), torch.tensor([[5.0, 1.0, 2.0]]), top_k_man=1
    )
    assert int(idx_tk1.item()) == 0 and float(tau_tk1.item()) == 0.0

