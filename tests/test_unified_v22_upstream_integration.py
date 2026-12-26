"""End-to-end cross-feature integration tests for Unified-v22 upstream fixes (Items 1-4).

Verifies all four upstream capabilities working together cleanly on CPU and CUDA
(``cuda:0`` and ``cuda:1`` when available, with zero hard wallclock assertions):
1. GPU-native ``laguerre_hard_commitment`` (Item 1) + ``O(B_r^2)`` exact Boruvka/Prim MST
   persistence & ``smooth_1nn`` Born-Infeld horizon without the ``B_r=400`` cliff (Item 2)
   at ``B_r=512``.
2. Opt-in conditional discrete engine (``cond_discrete_weight=1.0``) + high-dim Dual-Bank
   multimodal guard (``d_c=512, ring_len=128``) + Primal-Bank Dirac safety (``d_c=16``)
   (Item 3A) combined with all four ``conditional_primitives`` (Item 3B):
   ``conditional_pmi_critic_loss``, ``JointFiberLaguerreCritic`` + ``JointFiberRealRing``,
   ``EmpiricalSupportRebalancer``, and ``EMACriticTracker`` + ``select_best_of_k_candidates``.
3. FP64 ``fwAD`` exact VJP parity (``< 1e-10``) on the combined path, strict pure-adversarial
   AST & clockfree audit invariants across all 12 ``particlegan/_unified_v22/*.py`` files,
   public package re-export conventions, and ``particlegan_forge`` guardrails smoke check
   (Item 4) driving a real ``unified_v22`` micro-run.
"""
from __future__ import annotations

import ast
import copy
import importlib
import math
import os
from pathlib import Path
import sys
import textwrap
from typing import Callable, List, Optional, Tuple

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from experiments.forge.clockfree import source_audit
import particlegan
from particlegan import (
    DEFAULT_RECIPE,
    UnifiedV22GANLoss,
    UnifiedV22StepRecord,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward
import particlegan._unified_v22 as v22_pkg
from particlegan._unified_v22 import (
    BestOfKSelection,
    BoundedZCAWhitener,
    EMACriticTracker,
    EmpiricalSupportRebalancer,
    HORIZON_K_MODES,
    JointFiberLaguerreCritic,
    JointFiberProjector,
    JointFiberRealRing,
    PMIContrastOutput,
    SupportRebalanceStats,
    UnifiedV22CondFiberBank,
    ZeroNormResBlock,
    batch_ell_quantile_tensor,
    compute_empirical_support_stats,
    compute_pmi_diff_mask,
    compute_support_balanced_man_weight,
    conditional_pmi_critic_loss,
    convex_pmi_contrast_loss,
    deterministic_spatial_pool2d,
    laguerre_hard_commitment,
    minimax_persistence_max,
    mix_pmi_penalty_negatives,
    pmi_mismatched_contrast_loss,
    project_chart_features,
    project_transport_features,
    select_best_of_k_candidates,
    select_topk_median_gap_gumbel,
    unified_v22_conditional_loss,
    update_ema_module,
    validate_horizon_k_controls,
)
from particlegan._unified_v22 import conditional_primitives as cp_mod
from particlegan._unified_v22.critic import _attach_unified_v22_critic_hook
from particlegan_forge import (
    CandidateSpec,
    EmpiricalBaselineSpec,
    ForgeWorkspace,
    MetricBound,
    TaskSpec,
    TierSpec,
    TierView,
    adapter_files_digest,
    check_empirical_baseline,
    read_json,
    validate_task_controls,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V22_DIR = REPO_ROOT / "particlegan" / "_unified_v22"


def _available_devices() -> List[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        for idx in range(min(2, torch.cuda.device_count())):
            devs.append(torch.device(f"cuda:{idx}"))
    return devs


class _ZeroNormUncondCritic(nn.Module):
    """Pure zero-norm unconditional critic (0 norms, 0 softmax, fwAD-exact)."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, dim: int, hidden: int = 48) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.block = ZeroNormResBlock(hidden, hidden * 2, resid_scale=0.5)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x.reshape(x.shape[0], -1)))
        return self.head(self.block(h)).squeeze(-1)


class _ZeroNormUncondGen(nn.Module):
    """Lightweight pure zero-norm unconditional generator."""

    def __init__(self, z_dim: int, out_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _ZeroNormCondGen(nn.Module):
    """Lightweight pure zero-norm conditional generator."""

    def __init__(self, z_dim: int, c_dim: int, out_dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim + c_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z, c), dim=-1))


class _ZeroNormCondCritic(nn.Module):
    """Pure zero-norm conditional critic (0 norms, 0 softmax, fwAD-exact)."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, x_dim: int, c_dim: int, hidden: int = 48) -> None:
        super().__init__()
        self.x_dim = int(x_dim)
        self.c_dim = int(c_dim)
        self.c_proj = nn.Linear(self.c_dim, hidden)
        self.x_proj = nn.Linear(self.x_dim, hidden)
        self.block = ZeroNormResBlock(hidden, hidden * 2, resid_scale=0.5)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        ref = self.x_proj.weight
        xf = x.reshape(x.shape[0], self.x_dim).to(device=ref.device, dtype=ref.dtype)
        cf = c.detach().reshape(c.shape[0], self.c_dim).to(device=ref.device, dtype=ref.dtype)
        h = F.gelu(self.x_proj(xf) + 0.5 * F.gelu(self.c_proj(cf)))
        return self.head(self.block(h)).squeeze(-1)


def _fp64_jvp_vs_vjp_stats(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    v: torch.Tensor,
    *,
    before_eval: Optional[Callable[[], None]] = None,
) -> Tuple[float, float, float]:
    """Return ``(abs(jvp - vjp), primal_loss, jvp)`` while asserting primal parity between VJP and JVP."""
    if before_eval is not None:
        before_eval()
    x_rev = x.detach().clone().requires_grad_(True)
    loss_rev = fn(x_rev)
    (grad_x,) = torch.autograd.grad(loss_rev, x_rev)
    vjp = float((grad_x * v).sum().item())
    primal_rev = float(loss_rev.detach().item())

    if before_eval is not None:
        before_eval()
    with fwAD.dual_level():
        x_dual = fwAD.make_dual(x.detach().clone().requires_grad_(True), v.detach().clone())
        out_dual = fn(x_dual)
        primal_dual_t, jvp_t = fwAD.unpack_dual(out_dual)
    primal_dual = float(primal_dual_t.detach().item())
    jvp = 0.0 if jvp_t is None else float(jvp_t.detach().item())
    assert abs(primal_rev - primal_dual) < 1e-12, (
        f"Primal mismatch between VJP ({primal_rev:.16e}) and JVP ({primal_dual:.16e})"
    )
    return abs(jvp - vjp), primal_rev, jvp


def _fp64_jvp_vs_vjp_error(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    v: torch.Tensor,
    *,
    before_eval: Optional[Callable[[], None]] = None,
) -> float:
    err, _, _ = _fp64_jvp_vs_vjp_stats(fn, x, v, before_eval=before_eval)
    return err


# ---------------------------------------------------------------------------
# 1. Public Re-exports, Clockfree Audit, and Pure-Adversarial AST Invariants
# ---------------------------------------------------------------------------


def test_v22_reexports_clockfree_and_pure_adversarial_invariants() -> None:
    """All 12 _unified_v22 modules are clockfree-audited, pure-adversarial, and cleanly exported."""
    assert DEFAULT_RECIPE == "unified_v22"
    recipe = get_recipe("unified_v22")

    # Public re-exports in particlegan._unified_v22
    expected_new_exports = {
        "laguerre_hard_commitment",
        "HORIZON_K_MODES",
        "batch_ell_quantile_tensor",
        "minimax_persistence_max",
        "validate_horizon_k_controls",
        *cp_mod.__all__,
    }
    assert expected_new_exports <= set(v22_pkg.__all__)
    for name in expected_new_exports:
        assert hasattr(v22_pkg, name), f"Missing re-export {name} on particlegan._unified_v22"

    # Match existing repo convention: particlegan.__all__ exports the 10 top-level UnifiedV22* APIs
    # while submodule helpers live under particlegan._unified_v22.
    core_top_level = {
        "UnifiedV22CondFiberBank",
        "UnifiedV22CouplingLoss",
        "UnifiedV22CriticAdam",
        "UnifiedV22CriticPenalty",
        "UnifiedV22GANLoss",
        "UnifiedV22Optimizer",
        "UnifiedV22PriorRegularizer",
        "UnifiedV22StepRecord",
        "bind_unified_v22_record",
        "record_unified_v22_generator_probe",
    }
    assert core_top_level <= set(particlegan.__all__)
    assert "conditional_pmi_critic_loss" not in particlegan.__all__
    assert "laguerre_hard_commitment" not in particlegan.__all__

    # Verify imported convenience references are identical objects
    assert BestOfKSelection is cp_mod.BestOfKSelection
    assert BoundedZCAWhitener is cp_mod.BoundedZCAWhitener
    assert PMIContrastOutput is cp_mod.PMIContrastOutput
    assert SupportRebalanceStats is cp_mod.SupportRebalanceStats
    assert JointFiberProjector is cp_mod.JointFiberProjector
    assert compute_empirical_support_stats is cp_mod.compute_empirical_support_stats
    assert compute_pmi_diff_mask is cp_mod.compute_pmi_diff_mask
    assert compute_support_balanced_man_weight is cp_mod.compute_support_balanced_man_weight
    assert convex_pmi_contrast_loss is cp_mod.convex_pmi_contrast_loss
    assert mix_pmi_penalty_negatives is cp_mod.mix_pmi_penalty_negatives
    assert pmi_mismatched_contrast_loss is cp_mod.pmi_mismatched_contrast_loss
    assert select_topk_median_gap_gumbel is cp_mod.select_topk_median_gap_gumbel
    assert update_ema_module is cp_mod.update_ema_module
    assert "smooth_1nn" in HORIZON_K_MODES
    validate_horizon_k_controls("smooth_1nn", 256, None)

    # Clockfree audit covers all 12 particlegan/_unified_v22/*.py files cleanly
    py_files = sorted(V22_DIR.glob("*.py"))
    assert len(py_files) == 12
    audit = source_audit(recipe.to_dict(), {})
    assert audit["unexplained_clock_dependencies"] == []
    for path in py_files:
        rel = f"particlegan/_unified_v22/{path.name}"
        assert rel in audit["source_sha256"], f"Missing from clockfree source_audit: {rel}"

    # Pure-adversarial AST checks across all 12 files
    forbidden_attrs = {
        "svd",
        "svdvals",
        "eigh",
        "eigvalsh",
        "pinv",
        "cross_entropy",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "nll_loss",
    }
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, (
                    f"Forbidden call .{node.func.attr} in {path.name}:{node.lineno}"
                )
                if (
                    node.func.attr == "grad"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "autograd"
                ):
                    raise AssertionError(f"Forbidden autograd.grad in {path.name}:{node.lineno}")
            if path.name == "charts.py":
                if isinstance(node, ast.Import):
                    assert all(alias.name != "numpy" for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "numpy"
            if path.name == "conditional_primitives.py":
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in {
                        "softmax",
                        "log_softmax",
                        "LayerNorm",
                        "RMSNorm",
                        "BatchNorm1d",
                        "BatchNorm2d",
                        "GroupNorm",
                    }, f"Forbidden norm/softmax .{node.func.attr} in conditional_primitives.py:{node.lineno}"


# ---------------------------------------------------------------------------
# 2. Item 1 + Item 2 Integration: B_r=512 GPU Laguerre + O(B_r^2) MST + smooth_1nn
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _available_devices(), ids=lambda d: str(d))
def test_v22_br512_gpu_laguerre_persistence_and_smooth_horizon(device: torch.device) -> None:
    """UnifiedV22GANLoss at B_r=512 exercises GPU-native Laguerre charts, O(B_r^2) MST, and smooth_1nn."""
    b_r = 512
    dim = 16
    g = torch.Generator(device="cpu").manual_seed(2026)

    # 16 well-separated exact atomic modes so Laguerre Chart Atlas + atomic ledger + MST persistence activate cleanly
    centers = torch.randn((16, dim), generator=g) * 6.0
    idx_r = torch.randint(0, 16, (b_r,), generator=g)
    idx_f = torch.randint(0, 16, (b_r,), generator=g)
    y_cpu = centers[idx_r]
    x_cpu = centers[idx_f] + 0.15 * torch.randn((b_r, dim), generator=g)

    y_real = y_cpu.to(device)
    x_base = x_cpu.to(device)

    # Direct O(B_r^2) MST persistence check (Prim on CPU, Contracting Boruvka on CUDA)
    d_yy = torch.cdist(y_real, y_real, p=2.0)
    mst_max = minimax_persistence_max(d_yy)
    assert mst_max.device == device and torch.isfinite(mst_max) and float(mst_max.item()) > 0.0
    if device.type == "cuda":
        d_yy_cpu = torch.cdist(y_cpu, y_cpu, p=2.0)
        mst_cpu = minimax_persistence_max(d_yy_cpu)
        assert abs(float(mst_max.item()) - float(mst_cpu.item())) < 1e-4

    # Smooth continuity of smooth_1nn across B_r=384..512 (no B_r=400 k_nn floor cliff)
    pts_cont = torch.randn((512, 4), generator=g).to(device)
    ell_384 = float(batch_ell_quantile_tensor(pts_cont[:384], horizon_k_mode="smooth_1nn").item())
    ell_400 = float(batch_ell_quantile_tensor(pts_cont[:400], horizon_k_mode="smooth_1nn").item())
    ell_416 = float(batch_ell_quantile_tensor(pts_cont[:416], horizon_k_mode="smooth_1nn").item())
    ell_512 = float(batch_ell_quantile_tensor(pts_cont[:512], horizon_k_mode="smooth_1nn").item())
    assert all(math.isfinite(v) and v > 0.0 for v in (ell_384, ell_400, ell_416, ell_512))
    assert abs(ell_400 - ell_384) / max(ell_384, 1e-6) < 0.20
    assert abs(ell_416 - ell_400) / max(ell_400, 1e-6) < 0.20

    # Direct GPU-native laguerre_hard_commitment check at B_f=512, K=64
    charts = y_real[:64].contiguous()
    weights = torch.full((64,), 1.0 / 64.0, device=device)
    radii = torch.full((64,), 0.25, device=device)
    ell_t = torch.tensor(0.5, device=device)
    tgt_charts, tgt_radii, win_k = laguerre_hard_commitment(x_base, charts, weights, radii, ell_t)
    assert tgt_charts.device == device and tgt_charts.shape == (b_r, dim)
    assert tgt_radii.device == device and tgt_radii.shape == (b_r,)
    assert win_k.device == device and win_k.shape == (b_r,)
    counts = torch.bincount(win_k, minlength=64)
    assert int(counts.sum().item()) == b_r
    assert int(counts.min().item()) == 8 and int(counts.max().item()) == 8

    # End-to-end UnifiedV22GANLoss + ParticlePrior + UnifiedV22CriticPenalty + UnifiedV22Optimizer at B_r=512
    torch.manual_seed(0)
    gen = _ZeroNormUncondGen(z_dim=4, out_dim=dim, hidden=32).to(device)
    critic = _ZeroNormUncondCritic(dim=dim, hidden=32).to(device)
    recipe = get_recipe(
        "unified_v22",
        batch_size=b_r,
        num_particles=64,
        z_dim=4,
        prior_kind="particles",
        total_steps=10,
    )
    prior = recipe.make_prior().to(device)
    opt_g, opt_d = recipe.make_optimizers(gen, critic, prior)
    loss_fn = UnifiedV22GANLoss(
        horizon_k_mode="smooth_1nn",
        horizon_k_ref=256,
        self_coupling="feydy_atomic_v22",
    )
    spread = recipe.make_prior_regularizer(prior=prior)
    pen_fn = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_fn, spread, generator=gen)
    rec = opt_d.record
    g_prior = torch.Generator(device=device).manual_seed(2027)

    for _ in range(2):
        z_b, pids = prior.sample(b_r, generator=g_prior)
        x_fake = gen(z_b)
        opt_d.zero_grad(set_to_none=True)
        d_real = critic(y_real)
        d_fake_det = critic(x_fake.detach())
        d_loss = loss_fn.d_loss(d_real, d_fake_det)
        p_loss = pen_fn(critic, y_real, x_fake.detach())
        assert torch.isfinite(d_loss) and torch.isfinite(p_loss)
        (d_loss + p_loss).backward()
        opt_d.step()

        with critic_g_step_mode(critic):
            opt_g.zero_grad(set_to_none=True)
            opt_g.set_sampled_rows(prior.z, pids)
            g_loss = loss_fn.g_loss(critic(x_fake), critic(y_real).detach())
            tot_g = g_loss + spread(prior.z[pids.unique()])
            assert torch.isfinite(g_loss) and torch.isfinite(tot_g)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()

    assert rec.chart_initialized is True
    assert rec.atomic_ledger_initialized is True
    assert rec.atomic_row_target is not None


# ---------------------------------------------------------------------------
# 3. Item 3A + Item 3B Integration: Conditional Discrete + Dual/Primal Banks + All 4 Primitives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _available_devices(), ids=lambda d: str(d))
def test_v22_conditional_bank_discrete_and_primitives_end_to_end(device: torch.device) -> None:
    """Combines cond_discrete_weight=1.0, Dual-Bank (d_c=512, ring_len=128), Primal-Bank Dirac (d_c=16), and all 4 primitives."""
    g_cpu = torch.Generator(device="cpu").manual_seed(31415)
    g_dev = torch.Generator(device=device).manual_seed(27182)

    # --- Part A: Zipf-skewed atomic stream + High-dim Dual-Bank (d_c=512, ring_len=128) + cond_discrete_weight=1.0 + PMI + EMA-D ---
    d_x = 16
    d_c_hi = 512
    b_step = 32
    atoms_cpu = torch.randn((8, d_x), generator=g_cpu)
    atoms_cpu[:, 0] *= 8.0
    zipf_counts = torch.tensor([160, 80, 48, 32, 20, 16, 12, 12], dtype=torch.long)
    stream_cpu = atoms_cpu.repeat_interleave(zipf_counts, dim=0)

    rebalancer = EmpiricalSupportRebalancer(unif_base=32).to(device)
    reb_stats = rebalancer.fit(stream_cpu.to(device))
    assert reb_stats.vocab_size == 8
    assert reb_stats.unif_frac > 0.0 and reb_stats.n_unif > 0
    assert rebalancer.effective_manifold_weight(d_x) > 0.0

    torch.manual_seed(1)
    g_cond = _ZeroNormCondGen(z_dim=4, c_dim=d_c_hi, out_dim=d_x, hidden=32).to(device)
    d_cond = _ZeroNormCondCritic(x_dim=d_x, c_dim=d_c_hi, hidden=32).to(device)
    recipe = get_recipe(
        "unified_v22",
        batch_size=b_step,
        num_particles=32,
        z_dim=4,
        prior_kind="particles",
        total_steps=20,
    )
    prior_hi = recipe.make_prior().to(device)
    opt_g, opt_d = recipe.make_optimizers(g_cond, d_cond, prior_hi)
    loss_hi = UnifiedV22GANLoss(
        cond_discrete_weight=1.0,
        cond_discrete_subspace_split=True,
        dual_multimodal_guard=True,
        horizon_k_mode="smooth_1nn",
        self_coupling="feydy_atomic_v22",
    )
    spread_hi = recipe.make_prior_regularizer(prior=prior_hi)
    pen_hi = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, loss_hi, spread_hi, generator=g_cond)
    rec_hi = opt_d.record
    ema_d = EMACriticTracker(d_cond, max_decay=0.99, use_warmup=True).to(device)

    # 4 steps of B=32 fill the high-dim Dual-Bank ring to ring_len=128 (d_c=512 > 0.5*128)
    atoms_dev = atoms_cpu.to(device)
    for _ in range(4):
        c_b = torch.randn((b_step, d_c_hi), generator=g_cpu).to(device)
        y_idx = torch.randint(0, 8, (b_step,), generator=g_cpu).to(device)
        y_b = atoms_dev[y_idx]
        z_b, pids_b = prior_hi.sample(b_step, generator=g_dev)
        x_b = g_cond(z_b, c_b)

        rebal_real, pen_real = rebalancer.build_rebalanced_batch(
            y_b, penalty_batch_size=b_step, generator=g_dev
        )
        assert rebal_real.shape[0] == b_step + rebalancer.n_unif
        assert pen_real.shape == (b_step, d_x)

        opt_d.zero_grad(set_to_none=True)
        pmi_out = conditional_pmi_critic_loss(
            d_cond,
            pen_real,
            x_b.detach(),
            c_b,
            adv_loss_fn=loss_hi.d_loss,
            penalty_fn=pen_hi,
            mis_weight=0.40,
            generator=g_dev,
        )
        assert torch.isfinite(pmi_out.total_loss)
        assert pmi_out.d_mis_logits is not None and float(pmi_out.diff_mask.sum().item()) > 0.0
        pmi_out.total_loss.backward()
        opt_d.step()
        ema_d.update(d_cond)

        with critic_g_step_mode(d_cond):
            opt_g.zero_grad(set_to_none=True)
            opt_g.set_sampled_rows(prior_hi.z, pids_b)
            g_loss = loss_hi.g_loss(d_cond(x_b, c_b), d_cond(y_b, c_b).detach())
            tot_g = g_loss + spread_hi(prior_hi.z[pids_b.unique()])
            assert torch.isfinite(g_loss) and torch.isfinite(tot_g)
            constraint_geometry_backward(tot_g, opt_g, (g_loss,))
            opt_g.step()

    # Verify Dual-Bank reached ring_len=128 with active multimodal guard AND discrete charts + atomic ledger initialized
    bank_hi = rec_hi.cond_fiber_bank
    assert isinstance(bank_hi, UnifiedV22CondFiberBank)
    assert bank_hi.mode == "dual"
    st_hi = bank_hi.strata[(0,)]
    assert int(st_hi["ring_c"].shape[0]) == 128
    q_hi = bank_hi.query_stratum((0,), c_b, x_b.detach(), y_b, multimodal_guard=True)
    assert q_hi is not None and int(q_hi["ring_len"]) == 128 and float(q_hi["mm_guard"]) > 0.5
    assert rec_hi.chart_initialized is True
    assert rec_hi.atomic_ledger_initialized is True
    assert ema_d.updates == 4
    with torch.no_grad():
        s_ema = ema_d(x_b.detach(), c_b)
        assert s_ema.device == device and torch.isfinite(s_ema).all()

    # --- Part B: Primal-Bank Dirac safety (d_c=16, d_x=32) + PMI Dirac guard ---
    d_c_lo = 16
    d_x_dirac = 32
    y_dirac = torch.randn((1, d_x_dirac), generator=g_cpu).expand(b_step, d_x_dirac).contiguous().to(device)
    torch.manual_seed(2)
    d_dirac = _ZeroNormCondCritic(x_dim=d_x_dirac, c_dim=d_c_lo, hidden=32).to(device)
    rec_dirac = UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(d_dirac, rec_dirac)
    loss_dirac = UnifiedV22GANLoss(
        record=rec_dirac,
        cond_discrete_weight=1.0,
        primal_bank_device="auto",
        horizon_k_mode="smooth_1nn",
    )
    prev_ring_dirac = 0
    for _ in range(4):
        c_d = torch.randn((b_step, d_c_lo), generator=g_cpu).to(device)
        x_d_base = y_dirac + 1e-2 * torch.randn((b_step, d_x_dirac), generator=g_cpu).to(device)
        pmi_d = conditional_pmi_critic_loss(
            d_dirac,
            y_dirac,
            x_d_base.detach(),
            c_d,
            adv_loss_fn=loss_dirac.d_loss,
            mis_weight=0.40,
            generator=g_dev,
        )
        # Dirac guard: diff_mask == 0, d_mis == 0, pen_neg == x_fake bit-identically
        assert float(pmi_d.diff_mask.sum().item()) == 0.0
        assert float(pmi_d.d_mis.item()) == 0.0
        assert torch.equal(pmi_d.pen_neg, x_d_base.detach())

        x_d_req = x_d_base.detach().clone().requires_grad_(True)
        gl_d = loss_dirac.g_loss(d_dirac(x_d_req, c_d), d_dirac(y_dirac, c_d))
        (gxd,) = torch.autograd.grad(gl_d, x_d_req)
        assert torch.isfinite(gl_d) and torch.isfinite(gxd).all()
        st_d = rec_dirac.cond_fiber_bank.strata[(0,)]
        cur_ring = int(st_d["ring_c"].shape[0])
        assert cur_ring >= prev_ring_dirac
        prev_ring_dirac = cur_ring
    assert rec_dirac.cond_fiber_bank.mode == "primal"

    # --- Part C: JointFiberLaguerreCritic + JointFiberRealRing + EMA-D + select_best_of_k_candidates ---
    d_c_jf = 24
    k_draws = 8
    c_tr = torch.randn((64, d_c_jf), generator=g_cpu).to(device)
    x_tr = atoms_dev[torch.randint(0, 8, (64,), generator=g_cpu).to(device)]
    torch.manual_seed(3)
    jcrit = JointFiberLaguerreCritic(
        context_dim=d_c_jf,
        target_dim=d_x,
        c_dim=8,
        alpha=6.0,
        hidden_dim=32,
        head_blocks=1,
    ).to(device)
    jcrit.fit_step0(c_tr, x_tr, x_unique=rebalancer.unique_support, unique_frac=rebalancer.zca_u_frac)
    assert jcrit.fiber_proj.fitted and jcrit.x_whitener.fitted and not jcrit.is_dirac

    rec_jf = UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(jcrit, rec_jf)
    loss_jf = UnifiedV22GANLoss(record=rec_jf, horizon_k_mode="smooth_1nn", self_coupling="feydy_atomic_v22")
    ring_jf = JointFiberRealRing(max_batches=3).to(device)
    ema_jf = EMACriticTracker(jcrit, max_decay=0.99).to(device)

    for _ in range(3):
        c_q = c_tr[:16]
        x_r_q = x_tr[:16]
        x_f_q = (
            atoms_dev[torch.randint(0, 8, (16, k_draws), generator=g_cpu).to(device)]
            + 0.1 * torch.randn((16, k_draws, d_x), generator=g_cpu).to(device)
        ).requires_grad_(True)
        real_joint = ring_jf.get_and_push(jcrit.build_joint(c_q, x_r_q))
        fake_joint = jcrit.build_joint(c_q, x_f_q)
        g_jf = loss_jf.g_loss(jcrit(fake_joint), jcrit(real_joint))
        (gx_jf,) = torch.autograd.grad(g_jf, x_f_q)
        assert torch.isfinite(g_jf) and torch.isfinite(gx_jf).all()
        ema_jf.update(jcrit)
    assert rec_jf.chart_initialized is True

    # Best-of-K selection via EMA-D + shift-invariant zero-softmax Median-Gap Gumbel-Max
    c_eval = c_tr[:12]
    cands = (
        atoms_dev[torch.randint(0, 8, (12, k_draws), generator=g_cpu).to(device)]
        + 0.05 * torch.randn((12, k_draws, d_x), generator=g_cpu).to(device)
    )
    with torch.no_grad():
        s_cond = ema_jf(jcrit.build_joint(c_eval, cands)).reshape(12, k_draws)
        s_man = -cands.square().mean(dim=-1)
        sel1 = select_best_of_k_candidates(
            cands, s_cond, s_man, top_k_man=5, generator=torch.Generator(device=device).manual_seed(99)
        )
        sel2 = select_best_of_k_candidates(
            cands, s_cond + 123.45, s_man - 67.89, top_k_man=5, generator=torch.Generator(device=device).manual_seed(99)
        )
    assert sel1.selected.shape == (12, d_x)
    assert torch.equal(sel1.best_idx, sel2.best_idx)
    assert torch.allclose(sel1.tau, sel2.tau, atol=1e-3, rtol=1e-3)
    # Exact FP64 shift invariance (< 1e-12)
    sel64_1 = select_best_of_k_candidates(
        cands, s_cond.double(), s_man.double(), top_k_man=5, generator=torch.Generator(device=device).manual_seed(99)
    )
    sel64_2 = select_best_of_k_candidates(
        cands,
        s_cond.double() + 123.45,
        s_man.double() - 67.89,
        top_k_man=5,
        generator=torch.Generator(device=device).manual_seed(99),
    )
    assert torch.equal(sel64_1.best_idx, sel64_2.best_idx)
    assert torch.allclose(sel64_1.tau, sel64_2.tau, atol=1e-12, rtol=1e-12)

    # Identical/Dirac score collapse -> tau == 0.0 exact greedy
    tie_scores = torch.full((4, k_draws), 2.5, device=device)
    sel_dirac = select_best_of_k_candidates(
        cands[:4], tie_scores, None, generator=torch.Generator(device=device).manual_seed(7)
    )
    assert torch.all(sel_dirac.tau == 0.0)


# ---------------------------------------------------------------------------
# 4. FP64 fwAD Exact VJP Parity (< 1e-10) Across the Combined Path
# ---------------------------------------------------------------------------


def test_combined_path_fp64_fwad_parity() -> None:
    """Combined conditional_primitives + Dual/Primal Bank + cond_discrete_weight=1.0 maintains < 1e-10 fp64 fwAD parity."""
    g = torch.Generator(device="cpu").manual_seed(4242)

    # 1. JointFiberLaguerreCritic + EMACriticTracker fp64 fwAD parity
    c_tr = torch.randn((48, 16), generator=g, dtype=torch.float64)
    x_tr = torch.randn((48, 10), generator=g, dtype=torch.float64)
    torch.manual_seed(10)
    jcrit = JointFiberLaguerreCritic(context_dim=16, target_dim=10, c_dim=6, hidden_dim=24, head_blocks=1)
    jcrit.fit_step0(c_tr.float(), x_tr.float())
    jcrit64 = copy.deepcopy(jcrit).to(dtype=torch.float64)
    ema64 = EMACriticTracker(jcrit64)
    ema64.update(jcrit64)

    c_q = torch.randn((8, 16), generator=g, dtype=torch.float64)
    x_q = torch.randn((8, 2, 10), generator=g, dtype=torch.float64)
    v_q = torch.randn((8, 2, 10), generator=g, dtype=torch.float64)
    err_jf = _fp64_jvp_vs_vjp_error(lambda x: ema64(jcrit64.build_joint(c_q, x)).sum(), x_q, v_q)
    assert err_jf < 1e-10, f"JointFiberLaguerreCritic+EMA fp64 fwAD err={err_jf:.2e}"

    # 2. conditional_pmi_critic_loss fp64 fwAD parity
    torch.manual_seed(11)
    d_pmi = _ZeroNormCondCritic(x_dim=10, c_dim=12, hidden=24).to(dtype=torch.float64)
    xr = torch.randn((8, 10), generator=g, dtype=torch.float64)
    xf = torch.randn((8, 10), generator=g, dtype=torch.float64)
    cf = torch.randn((8, 12), generator=g, dtype=torch.float64)
    vf = torch.randn((8, 10), generator=g, dtype=torch.float64)
    perm = torch.roll(torch.arange(8, dtype=torch.long), shifts=1)
    err_pmi = _fp64_jvp_vs_vjp_error(
        lambda x: conditional_pmi_critic_loss(d_pmi, xr, x, cf, mis_weight=0.40, perm=perm).adv_loss,
        xf,
        vf,
    )
    assert err_pmi < 1e-10, f"PMI contrast fp64 fwAD err={err_pmi:.2e}"

    # 3. Combined Dual-Bank (d_c=256, guard=True) + cond_discrete_weight=1.0 + active charts + smooth_1nn fp64 fwAD parity
    torch.manual_seed(12)
    d_hi = _ZeroNormCondCritic(x_dim=12, c_dim=256, hidden=24).to(dtype=torch.float64)
    rec_hi = UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(d_hi, rec_hi)
    loss_hi = UnifiedV22GANLoss(
        record=rec_hi,
        cond_discrete_weight=1.0,
        dual_multimodal_guard=True,
        horizon_k_mode="smooth_1nn",
        self_coupling="feydy_atomic_v22",
    )
    atoms64 = torch.randn((6, 12), generator=g, dtype=torch.float64) * 5.0
    for _ in range(5):
        cd = torch.randn((32, 256), generator=g, dtype=torch.float64)
        yd = atoms64[torch.randint(0, 6, (32,), generator=g)]
        xd = (atoms64[torch.randint(0, 6, (32,), generator=g)] + 0.1 * torch.randn((32, 12), generator=g, dtype=torch.float64)).requires_grad_(True)
        _ = torch.autograd.grad(loss_hi.g_loss(d_hi(xd, cd), d_hi(yd, cd)), xd)[0]
    assert rec_hi.chart_initialized is True
    assert rec_hi.cond_fiber_bank.mode == "dual"
    assert loss_hi.t1c.chart_weight > 0.0

    # Snapshot state_dict and restore between VJP and JVP passes WITHOUT setting _in_probe=True,
    # so _unified_v22_critic_forward_hook captures real live inputs on every pass identically.
    rec_hi_sd = copy.deepcopy(rec_hi.state_dict())
    t1c_hi_sd = copy.deepcopy(loss_hi.t1c.state_dict())

    def _restore_hi(*, protected_probe: bool = False) -> None:
        rec_hi.load_state_dict(copy.deepcopy(rec_hi_sd))
        loss_hi.t1c.load_state_dict(copy.deepcopy(t1c_hi_sd))
        rec_hi._in_probe = False
        rec_hi._in_protected_probe = protected_probe

    orig_cw = loss_hi.t1c.chart_weight
    orig_cow = loss_hi.cond_ot_weight
    orig_cdw = loss_hi.cond_discrete_weight

    # Run across multiple independent trials to verify zero capture-ring flakiness,
    # and run semantic controls proving BOTH unified_v22_conditional_loss AND
    # _conditional_discrete_transport_loss (with active charts) execute and contribute to loss & JVP.
    for trial_idx in range(5):
        if trial_idx == 0:
            cd_t, yd_t, xd_t = cd, yd, xd.detach()
        else:
            cd_t = torch.randn((32, 256), generator=g, dtype=torch.float64)
            yd_t = atoms64[torch.randint(0, 6, (32,), generator=g)]
            xd_t = atoms64[torch.randint(0, 6, (32,), generator=g)] + 0.1 * torch.randn((32, 12), generator=g, dtype=torch.float64)
        vd_t = torch.randn((32, 12), generator=g, dtype=torch.float64)

        err_full, loss_full, jvp_full = _fp64_jvp_vs_vjp_stats(
            lambda x, _c=cd_t, _y=yd_t: loss_hi.g_loss(d_hi(x, _c), d_hi(_y, _c)),
            xd_t,
            vd_t,
            before_eval=lambda: _restore_hi(protected_probe=False),
        )
        assert rec_hi._in_probe is False
        assert err_full < 1e-10, f"Combined Dual-Bank + cond_discrete + charts (trial {trial_idx}) fp64 fwAD err={err_full:.2e}"

        # Also check protected-probe mode (real captured-critic hook active, record mutation frozen).
        err_prot, _, _ = _fp64_jvp_vs_vjp_stats(
            lambda x, _c=cd_t, _y=yd_t: loss_hi.g_loss(d_hi(x, _c), d_hi(_y, _c)),
            xd_t,
            vd_t,
            before_eval=lambda: _restore_hi(protected_probe=True),
        )
        assert err_prot < 1e-10, f"Combined protected-probe (trial {trial_idx}) fp64 fwAD err={err_prot:.2e}"

        # Semantic control A: toggling cond_ot_weight=0.0 proves unified_v22_conditional_loss executed.
        try:
            loss_hi.cond_ot_weight = 0.0
            err_no_cot, loss_no_cot, jvp_no_cot = _fp64_jvp_vs_vjp_stats(
                lambda x, _c=cd_t, _y=yd_t: loss_hi.g_loss(d_hi(x, _c), d_hi(_y, _c)),
                xd_t,
                vd_t,
                before_eval=lambda: _restore_hi(protected_probe=False),
            )
        finally:
            loss_hi.cond_ot_weight = orig_cow
        assert err_no_cot < 1e-10, f"cond_ot_weight=0 (trial {trial_idx}) fp64 fwAD err={err_no_cot:.2e}"
        assert abs(loss_full - loss_no_cot) > 1e-3, (
            f"Semantic control failed (trial {trial_idx}): unified_v22_conditional_loss did not affect loss "
            f"(full={loss_full:.6f}, no_cot={loss_no_cot:.6f})"
        )
        assert abs(jvp_full - jvp_no_cot) > 1e-6, (
            f"Semantic control failed (trial {trial_idx}): unified_v22_conditional_loss did not affect JVP "
            f"(full={jvp_full:.6e}, no_cot={jvp_no_cot:.6e})"
        )

        # Semantic control B: toggling cond_discrete_weight=0.0 proves _conditional_discrete_transport_loss executed.
        try:
            loss_hi.cond_discrete_weight = 0.0
            err_no_disc, loss_no_disc, jvp_no_disc = _fp64_jvp_vs_vjp_stats(
                lambda x, _c=cd_t, _y=yd_t: loss_hi.g_loss(d_hi(x, _c), d_hi(_y, _c)),
                xd_t,
                vd_t,
                before_eval=lambda: _restore_hi(protected_probe=False),
            )
        finally:
            loss_hi.cond_discrete_weight = orig_cdw
        assert err_no_disc < 1e-10, f"cond_discrete_weight=0 (trial {trial_idx}) fp64 fwAD err={err_no_disc:.2e}"
        assert abs(loss_full - loss_no_disc) > 1e-2, (
            f"Semantic control failed (trial {trial_idx}): _conditional_discrete_transport_loss did not affect loss "
            f"(full={loss_full:.6f}, no_disc={loss_no_disc:.6f})"
        )
        assert abs(jvp_full - jvp_no_disc) > 1e-5, (
            f"Semantic control failed (trial {trial_idx}): _conditional_discrete_transport_loss did not affect JVP "
            f"(full={jvp_full:.6e}, no_disc={jvp_no_disc:.6e})"
        )

        # Semantic control C: toggling chart_weight=0.0 proves the active chart halo commitment path executed.
        try:
            loss_hi.t1c.chart_weight = 0.0
            err_no_chart, loss_no_chart, jvp_no_chart = _fp64_jvp_vs_vjp_stats(
                lambda x, _c=cd_t, _y=yd_t: loss_hi.g_loss(d_hi(x, _c), d_hi(_y, _c)),
                xd_t,
                vd_t,
                before_eval=lambda: _restore_hi(protected_probe=False),
            )
        finally:
            loss_hi.t1c.chart_weight = orig_cw
        assert err_no_chart < 1e-10, f"chart_weight=0 (trial {trial_idx}) fp64 fwAD err={err_no_chart:.2e}"
        assert abs(loss_full - loss_no_chart) > 1e-2, (
            f"Semantic control failed (trial {trial_idx}): chart halo commitment did not affect loss "
            f"(full={loss_full:.6f}, no_chart={loss_no_chart:.6f})"
        )
        assert abs(jvp_full - jvp_no_chart) > 1e-5, (
            f"Semantic control failed (trial {trial_idx}): chart halo commitment did not affect JVP "
            f"(full={jvp_full:.6e}, no_chart={jvp_no_chart:.6e})"
        )

    # 4. Combined Primal-Bank Dirac (d_c=16) fp64 fwAD parity (using clean state_dict restore)
    rec_pr = UnifiedV22StepRecord()
    y_dirac64 = torch.randn((1, 16), generator=g, dtype=torch.float64).expand(24, 16).clone()
    for _ in range(4):
        cp = torch.randn((24, 16), generator=g, dtype=torch.float64)
        xp = (y_dirac64 + 1e-2 * torch.randn((24, 16), generator=g, dtype=torch.float64)).requires_grad_(True)
        _ = torch.autograd.grad(unified_v22_conditional_loss(xp, y_dirac64, cp, record=rec_pr), xp)[0]
    rec_pr_sd = copy.deepcopy(rec_pr.state_dict())

    def _restore_pr() -> None:
        rec_pr.load_state_dict(copy.deepcopy(rec_pr_sd))
        rec_pr._in_probe = False
        rec_pr._in_protected_probe = False

    vp = torch.randn((24, 16), generator=g, dtype=torch.float64)
    err_pr = _fp64_jvp_vs_vjp_error(
        lambda x: unified_v22_conditional_loss(x, y_dirac64, cp, record=rec_pr),
        xp.detach(),
        vp,
        before_eval=_restore_pr,
    )
    assert err_pr < 1e-10, f"Primal-Bank Dirac (d_c=16) fp64 fwAD err={err_pr:.2e}"

    # 5. Spatial pool (>8x8) fp64 fwAD preservation & fp32/bf16/fp16 dtype invariance
    x_img64 = torch.randn((4, 3, 13, 15), generator=g, dtype=torch.float64)
    v_img64 = torch.randn((4, 3, 13, 15), generator=g, dtype=torch.float64)
    err_pool64 = _fp64_jvp_vs_vjp_error(
        lambda x: (deterministic_spatial_pool2d(x, max_spatial=8)[0] ** 2).mean(),
        x_img64,
        v_img64,
    )
    err_tproj64 = _fp64_jvp_vs_vjp_error(
        lambda x: (project_transport_features(x, max_spatial=8) ** 2).mean(),
        x_img64,
        v_img64,
    )
    assert err_pool64 < 1e-10, f"deterministic_spatial_pool2d (>8x8) fp64 fwAD err={err_pool64:.2e}"
    assert err_tproj64 < 1e-10, f"project_transport_features (>8x8) fp64 fwAD err={err_tproj64:.2e}"
    assert project_chart_features(x_img64, max_spatial=8).dtype == torch.float32
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        x_lo = x_img64.to(dtype=dt)
        flat_lo, ratio_lo = deterministic_spatial_pool2d(x_lo, max_spatial=8)
        assert flat_lo.dtype == torch.float32 and ratio_lo > 1.0
        assert project_transport_features(x_lo, max_spatial=8).dtype == dt


# ---------------------------------------------------------------------------
# 5. Item 4 particlegan_forge Guardrails Smoke Check Alongside unified_v22
# ---------------------------------------------------------------------------


def test_particlegan_forge_guardrails_smoke_with_unified_v22(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Decoupled family hashing, --no-compile multi-GPU-safe run, and empirical Bayes sanity controls work cleanly with unified_v22."""
    pkg_name = f"pgf_v22_integration_{os.getpid()}"
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "families_v22.py").write_text(
        textwrap.dedent(
            """
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from particlegan import UnifiedV22GANLoss, bind_formulation_records, get_recipe
            from particlegan._unified_v22 import (
                EMACriticTracker,
                EmpiricalSupportRebalancer,
                ZeroNormResBlock,
                conditional_pmi_critic_loss,
            )

            class _TinyCritic(nn.Module):
                _fwad_path_is_attn_free = True
                def __init__(self):
                    super().__init__()
                    self.lx = nn.Linear(8, 16)
                    self.lc = nn.Linear(8, 16)
                    self.blk = ZeroNormResBlock(16, 32)
                    self.out = nn.Linear(16, 1)
                def forward(self, x, c):
                    return self.out(self.blk(F.gelu(self.lx(x) + self.lc(c.detach())))).squeeze(-1)

            def run_candidate(task, candidate, streams, device):
                g = streams.generator("data", component="v22_smoke", purpose="batch")
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(0)
                    crit = _TinyCritic().to(device)
                recipe = get_recipe("unified_v22", batch_size=16, num_particles=16, z_dim=4, total_steps=4)
                opt_d = recipe.make_critic_optimizer(crit)
                loss_fn = UnifiedV22GANLoss(cond_discrete_weight=1.0, horizon_k_mode="smooth_1nn")
                pen_fn = recipe.make_critic_penalty(opt_d)
                bind_formulation_records(recipe, opt_d, loss_fn, None)
                ema = EMACriticTracker(crit).to(device)
                atoms = torch.randn((4, 8), generator=g).to(device) * 4.0
                reb = EmpiricalSupportRebalancer(unif_base=16).to(device)
                reb.fit(atoms.repeat_interleave(torch.tensor([32, 16, 8, 4], device=device), dim=0))

                obs = []
                for step in task.observation_steps():
                    c = torch.randn((16, 8), generator=g).to(device)
                    xr = atoms[torch.randint(0, 4, (16,), generator=g).to(device)]
                    xf = (atoms[torch.randint(0, 4, (16,), generator=g).to(device)] + 0.1 * torch.randn((16, 8), generator=g).to(device))
                    _, pen_r = reb.build_rebalanced_batch(xr, penalty_batch_size=16, generator=g)
                    opt_d.zero_grad(set_to_none=True)
                    pmi = conditional_pmi_critic_loss(crit, pen_r, xf, c, adv_loss_fn=loss_fn.d_loss, penalty_fn=pen_fn, generator=g)
                    pmi.total_loss.backward()
                    opt_d.step()
                    ema.update(crit)
                    xf_req = xf.detach().clone().requires_grad_(True)
                    gl = loss_fn.g_loss(crit(xf_req, c), crit(xr, c))
                    finite = bool(torch.isfinite(pmi.total_loss) and torch.isfinite(gl))
                    obs.append({"step": step, "metrics": {"finite_rate": 1.0 if finite else 0.0}})
                return {"observations": obs, "all_finite": True, "ema_updates": ema.updates}
            """
        ),
        encoding="utf-8",
    )
    (pkg_dir / "suite.py").write_text(
        textwrap.dedent(
            f"""
            from particlegan_forge import ForgeRegistry, dispatch_family_entrypoint

            CORE_FILES = ("suite.py",)
            REGISTRY = ForgeRegistry()

            @REGISTRY.adapter(
                "v22_smoke",
                source_files=CORE_FILES,
                family_package={pkg_name!r},
                default_family_module="families_v22.py",
            )
            def run_v22_smoke(*, task, candidate, streams, attempt_dir, workspace_root, device, steps_override, log_event):
                fn = dispatch_family_entrypoint(
                    candidate,
                    package={pkg_name!r},
                    entrypoint="run_candidate",
                    default="families_v22.py",
                )
                out = fn(task, candidate, streams, device)
                return {{
                    "observations": out["observations"],
                    "all_finite": out["all_finite"],
                    "unintended_rng_deviations": 0,
                    "completed_steps": task.steps,
                    "artifacts": {{"ema_updates": out["ema_updates"]}},
                }}
            """
        ),
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        suite_mod = importlib.import_module(f"{pkg_name}.suite")
        ws = ForgeWorkspace(tmp_path / "ws", registry=suite_mod.REGISTRY)
        core_digest = adapter_files_digest(pkg_dir, suite_mod.CORE_FILES, strict=True)

        # Realistic passing empirical Bayes baseline alongside unified_v22 task
        task = TaskSpec(
            id="v22_upstream_smoke",
            description="Unified-v22 combined upstream smoke check",
            adapter="v22_smoke",
            steps=2,
            observations=2,
            minimum_stable_checks=2,
            thresholds=[MetricBound("finite_rate", ">=", 0.9)],
            host_definition={"implementation": core_digest},
            empirical_baseline=EmpiricalBaselineSpec(
                name="train_split_floor",
                metrics={"finite_rate": 1.0},
                tight_margin_ratio=0.05,
                strict=True,
            ),
        )
        assert check_empirical_baseline(task)["status"] == "PASS"
        assert validate_task_controls(task)["status"] == "PASS"

        # Negative control: impossible threshold past empirical Bayes floor is caught cleanly
        impossible_task = TaskSpec(
            id="impossible_bound",
            description="Threshold past finite-sample train-vs-val floor",
            adapter="v22_smoke",
            steps=2,
            observations=2,
            minimum_stable_checks=2,
            thresholds=[MetricBound("bigram_js", "<=", 0.25)],
            empirical_baseline=EmpiricalBaselineSpec(
                name="train_split_floor",
                metrics={"bigram_js": 0.497},
            ),
        )
        imp_check = check_empirical_baseline(impossible_task)
        assert (
            imp_check["status"] == "FAIL"
            and len(imp_check["impossible_bounds"]) == 1
            and imp_check["impossible_bounds"][0].startswith("bigram_js <= 0.25")
        )

        ws.register_task(task)
        ws.register_view(
            TierView.from_tiers(id="v22_view", goal="unified_v22_integration", tiers=[TierSpec(tier=1, required=["v22_upstream_smoke"])])
        )
        cand = CandidateSpec(
            id="v22-combined",
            technique="unified_v22_upstream",
            changed_factors=["laguerre_gpu", "mst_persistence", "cond_bank_discrete", "cond_primitives"],
            recipe_preset="unified_v22",
            recipe_overrides={"family_module": "families_v22.py"},
        )
        ws.register_candidate(cand)

        # Multi-GPU-safe run with no_compile=True followed by explicit compile_reports()
        res = ws.run("v22-combined", "v22_view", device="cpu", seed=0, no_compile=True)
        assert res["status"] == "PASS" and res["eligible"] is True
        ws.compile_reports(view_id="v22_view", device="cpu", seed=0)

        # Adding an unrelated family module must NEVER invalidate v22-combined's receipt
        (pkg_dir / "families_round8.py").write_text("X = 1\n", encoding="utf-8")
        q_after = ws.qualify("v22-combined", "v22_view", device="cpu", seed=0)
        assert q_after["status"] == "PASS" and q_after["eligible"] is True
        receipt_path = q_after["tiers"][1]["tasks"]["v22_upstream_smoke"]["receipt"]
        receipt_doc = read_json(Path(receipt_path))
        assert list(receipt_doc["binding"]["candidate_implementation"]) == ["families_v22.py"]
    finally:
        for mod_key in list(sys.modules):
            if mod_key == pkg_name or mod_key.startswith(pkg_name + "."):
                sys.modules.pop(mod_key, None)
