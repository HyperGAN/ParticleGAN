"""Layer-1 & Integration Contract Suite for Unified-v17 Law 4 Optimizer (`unified_v17_equil`).

Covers every Law-4 Four-Laws audit invariant plus Unified-v17 late-step settling & conditioning:
  - D-02: Exact FP32 quintic polar for m <= 256 (Tikhonov, s=0, and post_settle=True Polar-Then-Settle),
          rank-1 sigma_1 <= 1.25 cap, and accurate docstrings.
  - D-03: 1e-25 / 1e-35 scale-safe norms (neural-G & generator-free critic) and 1D invariance
          across fast, slow, fg_damp, and generator-free paths.
  - 4D _conv_layouts dispatch: strict registration dispatch, ungrouped 1x1 Conv2d == 2D Linear
          exact single-step parity (G NS + shallow D + deep >=8L Polar-Then-Settle D + Schatten-6 + gen-free D),
          spatial/grouped/transpose Conv2d stays 0-NS/0-S6/0-B/p state, and zero-sync S6 deadband short-circuit.
  - Deep-critic Depth-Gated Polar-Then-Settle: activates strictly for >= 8 non-spatial m>=2 critic matrices,
          preserves 2D == 1x1 Conv2d parity, and leaves shallow MLPs and spatial Conv2d critics at 0 Critic NS.
  - D-04: C^2-smooth _band_scale with exact 1.0 deadband (0 extra forwards inside deadband),
          verified iterative backtracking, mode-matched eval() y_pre capture, and scale-homogeneous coord_scale.
  - D-05 & Law 4.2 Temporal Filtering: 24-decade trajectory degree-0 parity, 1-step 1e4x & 2-step 1e9x
          spike immunity, exact covariant scale gauge transport on confirmed downward shifts (0 on stationary
          & 1-step spikes), and live prior peak_rms.
  - Unified-v17 Law 4.1/4.3 Extensions:
      * Contracting spatial-conv floor (`_CONV_CONTRACT_RATIO_FLOOR = 0.50`): leaves encoder and interior
        2:1 decoder stages untouched while lifting extreme contracting RGB output heads (`64 -> 3`) with
        0 B/p tensor state, 0 NS, and 24-decade degree-0 invariance.
      * Multi-objective peak relaxation (`_protected.shape[0] >= 2`, non-simplicial, non-cond-fiber):
        relaxes generator peak cleanly when off-manifold without erasing 1x..8x cold-wakeup/stationary
        memory on single-objective, simplicial (`is_simp`), or conditional-fiber (`is_cond_fiber`) tasks.
      * Deep-Nash equilibrium critic settling (`|ema_margin| < 0.020` & `ema_push_res < 0.042`): bit-exact 0
        off-equilibrium; smoothly harmonizes critic Tikhonov settling across hidden matrices, `m=1` readout
        hyperplanes, and 1D biases at Nash equilibrium with 24-decade degree-0 invariance (`1e-25` slow path
        included), exact 1x1 Conv2d == 2D Linear parity, and fresh-process checkpoint/resume continuation.
  - Clock-free invariance, fresh-process subprocess checkpoint continuation across shock and deep-Nash
          boundaries, cross-family rejection (v11..v16), BF16 FP32-state roundtrip, single-loss
          direction_blend non-ascent, and zero forbidden primitives (svd/eigh/pinv/autograd.grad).
"""
from __future__ import annotations

import copy
import inspect
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch
from torch import nn

from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior
from particlegan._unified_v17.critic import record_unified_v17_generator_probe
from particlegan._unified_v17.optimizer import (
    _CONV_CONTRACT_RATIO_FLOOR,
    UnifiedV17Optimizer,
    _band_scale,
    _schatten6_spectral_decay_2d,
    quintic_orthogonalize_2d,
    quintic_orthogonalize_batched,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward


def _step_gen_loss(opt_g: Any, loss: torch.Tensor) -> None:
    opt_g.zero_grad(set_to_none=True)
    constraint_geometry_backward(loss, opt_g, (loss,))
    opt_g.step()


def _build_v17_pair(
    g_mod: nn.Module,
    d_mod: nn.Module,
    *,
    smoothing: float | None = None,
    num_particles: int = 64,
    z_dim: int = 4,
    batch_size: int = 32,
):
    kw: dict[str, Any] = {"num_particles": num_particles, "z_dim": z_dim, "batch_size": batch_size}
    if smoothing is not None:
        kw["optimizer_smoothing"] = smoothing
    rec = get_recipe("unified_v17", **kw)
    prior = rec.make_prior()
    opt_g, opt_d = rec.make_optimizers(g_mod, d_mod, prior)
    return rec, prior, opt_g, opt_d


# ---------------------------------------------------------------------------
# D-02 & D-13: FP32 m<=256 Quintic Polar, Polar-Then-Settle & Rank-1 Cap
# ---------------------------------------------------------------------------

def test_d02_s0_quintic_rank1_frob_cap_and_fp32_m256() -> None:
    """Rank-1 s=0 & post_settle polar updates must keep sigma_1 <= 1.25 and run m <= 256 in FP32."""
    torch.set_num_threads(1)
    m = 64
    qu, _ = torch.linalg.qr(torch.randn(m, m, generator=torch.Generator().manual_seed(201), dtype=torch.float64))
    qv, _ = torch.linalg.qr(torch.randn(m, m, generator=torch.Generator().manual_seed(202), dtype=torch.float64))
    g_r1 = torch.outer(qu[:, 0], qv[:, 0]).float()

    g_mod = nn.Linear(m, m, bias=False)
    with torch.no_grad():
        g_mod.weight.zero_()
    _, _, opt_g, _ = _build_v17_pair(g_mod, nn.Linear(m, 1, bias=False))
    opt_g._ema_func_gain = 0.15
    lr = float(opt_g.param_groups[0]["lr"])
    _step_gen_loss(opt_g, (g_mod.weight * g_r1).sum())
    s1_opt = float(torch.linalg.svdvals(g_mod.weight.detach().float())[0].item()) / max(lr, 1e-12)
    assert s1_opt <= 1.25, f"optimizer s_base=0 rank-1 sigma_1/lr blew up to {s1_opt:.3f}"

    out_2d = quintic_orthogonalize_2d(g_r1, steps=5, smoothing=0.0)
    out_b = quintic_orthogonalize_batched(torch.stack([g_r1, g_r1 * 1e-6], dim=0), steps=5, smoothing=0.0)
    assert float(torch.linalg.svdvals(out_2d.double())[0].item()) <= 1.25
    assert float(torch.linalg.svdvals(out_b[0].double())[0].item()) <= 1.25
    assert torch.allclose(out_b[0], out_b[1], atol=1e-5, rtol=1e-4)

    g_ill = (torch.outer(qu[:, 0], qv[:, 0]) + 1e-3 * torch.outer(qu[:, 1], qv[:, 1])).float()
    out_tikh = quintic_orthogonalize_2d(g_ill, steps=5, smoothing=0.05, post_settle=False)
    out_post = quintic_orthogonalize_2d(g_ill, steps=5, smoothing=0.05, post_settle=True)
    sv_tikh = torch.linalg.svdvals(out_tikh.double())
    sv_post = torch.linalg.svdvals(out_post.double())
    ratio_tikh = float((sv_tikh[1] / sv_tikh[0].clamp_min(1e-12)).item())
    ratio_post = float((sv_post[1] / sv_post[0].clamp_min(1e-12)).item())
    assert ratio_post > 10.0 * ratio_tikh
    out_small = quintic_orthogonalize_2d(g_ill * 1e-4, steps=5, smoothing=0.05, post_settle=True)
    assert float(out_small.norm().item()) < 0.05 * float(out_post.norm().item())

    src_2d = inspect.getsource(quintic_orthogonalize_2d)
    src_b = inspect.getsource(quintic_orthogonalize_batched)
    assert "min(r_dim, c_dim) >= 64" not in src_2d
    assert "min(r_dim, c_dim) >= 64" not in src_b
    assert "m <= 256" in (quintic_orthogonalize_2d.__doc__ or "")
    assert "Schatten-6" not in (UnifiedV17Optimizer._step_generator_free_critic.__doc__ or "")

    if torch.cuda.is_available():
        g_128 = torch.randn((128, 128), generator=torch.Generator().manual_seed(203), dtype=torch.float32)
        cpu_out = quintic_orthogonalize_2d(g_128, steps=5, smoothing=0.0)
        cuda_out = quintic_orthogonalize_2d(g_128.cuda(), steps=5, smoothing=0.0).cpu()
        rel_err = float((cuda_out - cpu_out).norm().item() / max(float(cpu_out.norm().item()), 1e-12))
        assert rel_err < 1e-4, f"CUDA m=128 s=0 polar leaked into BF16 (rel_err={rel_err:.4e})"


# ---------------------------------------------------------------------------
# D-03: 1e-25 / 1e-35 Underflow Protection & 1D Exact Degree-0 Invariance
# ---------------------------------------------------------------------------

def test_d03_1e25_underflow_and_1d_scale_invariance() -> None:
    """peak_rms must stay positive at 1e-25/1e-35 and 1D params must stay degree-0 invariant."""
    torch.set_num_threads(1)
    base_g = torch.randn(16, 16, generator=torch.Generator().manual_seed(301))

    for tiny_scale in (1e-25, 1e-35):
        g_mod = nn.Linear(16, 16, bias=False)
        _, _, opt_g, _ = _build_v17_pair(g_mod, nn.Linear(16, 1, bias=False))
        _step_gen_loss(opt_g, (g_mod.weight * (base_g * tiny_scale)).sum())
        pk_g = opt_g.state[g_mod.weight].get("peak_rms", opt_g.state[g_mod.weight].get("peak_rms_val", 0.0))
        pk_g_val = float(pk_g.item()) if isinstance(pk_g, torch.Tensor) else float(pk_g)
        assert pk_g_val > 0.0, f"neural-G peak_rms underflowed at {tiny_scale}"

        d_gf = nn.Linear(16, 16, bias=False)
        _, _, _, opt_d_gf = _build_v17_pair(nn.Identity(), d_gf)
        d_gf.weight.grad = base_g * tiny_scale
        opt_d_gf.step()
        pk_d_val = float(opt_d_gf.state[d_gf.weight]["peak_rms"].item())
        assert pk_d_val > 0.0, f"generator-free critic peak_rms underflowed at {tiny_scale}"

    v_grad = torch.linspace(0.5, 1.5, 16)
    for mode in ("gen_free_default", "s0_fast_path", "fg_damp_default"):
        moves = {}
        for scale in (1e-6, 1e-12, 1e-25):
            p = nn.Parameter(torch.zeros(16))
            if mode == "gen_free_default":
                dm = nn.Module()
                dm.register_parameter("bias_1d", p)
                _, _, _, opt = _build_v17_pair(nn.Identity(), dm)
                p.grad = v_grad * scale
                opt.step()
            elif mode == "s0_fast_path":
                gm = nn.Module()
                gm.register_parameter("bias_1d", p)
                _, _, opt, _ = _build_v17_pair(gm, nn.Linear(4, 1), smoothing=0.0)
                _step_gen_loss(opt, (p * (v_grad * scale)).sum())
            else:
                gm = nn.Module()
                gm.register_parameter("bias_1d", p)
                _, _, opt, _ = _build_v17_pair(gm, nn.Linear(4, 1))
                opt._ema_func_gain = 0.15
                _step_gen_loss(opt, (p * (v_grad * scale)).sum())
            moves[scale] = float(p.detach().norm().item())
        assert abs(moves[1e-12] / moves[1e-6] - 1.0) < 1e-4
        assert abs(moves[1e-25] / moves[1e-6] - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 4D _conv_layouts Dispatch, Deep-Critic Polar-Then-Settle & 1x1 Parity
# ---------------------------------------------------------------------------

def test_4d_conv1x1_equals_2d_linear_single_step_parity_and_schatten6() -> None:
    """Ungrouped 1x1 Conv2d must match 2D Linear bit-closely on G, shallow D, deep >=8L D, and gen-free D."""
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(601)
    w_small = torch.randn((128, 128), generator=g) * 0.05
    w_large = torch.randn((128, 128), generator=g) * 0.50
    grad0 = torch.randn((128, 128), generator=g) * 0.02

    for w0, expect_s6_active in ((w_small, False), (w_large, True)):
        g_lin, d_lin = nn.Linear(128, 128, bias=False), nn.Linear(128, 128, bias=False)
        g_c1, d_c1 = nn.Conv2d(128, 128, 1, bias=False), nn.Conv2d(128, 128, 1, bias=False)
        with torch.no_grad():
            g_lin.weight.copy_(w0)
            d_lin.weight.copy_(w0)
            g_c1.weight.copy_(w0.view(128, 128, 1, 1))
            d_c1.weight.copy_(w0.view(128, 128, 1, 1))

        _, _, ogl, odl = _build_v17_pair(g_lin, d_lin)
        _, _, ogc, odc = _build_v17_pair(g_c1, d_c1)

        _step_gen_loss(ogl, (g_lin.weight * grad0).sum())
        _step_gen_loss(ogc, (g_c1.weight * grad0.view(128, 128, 1, 1)).sum())
        d_lin.weight.grad = grad0.clone()
        odl.step()
        d_c1.weight.grad = grad0.view(128, 128, 1, 1).clone()
        odc.step()

        dg_l = g_lin.weight.detach() - w0
        dg_c = g_c1.weight.detach().view(128, 128) - w0
        dd_l = d_lin.weight.detach() - w0
        dd_c = d_c1.weight.detach().view(128, 128) - w0

        assert float((dg_c - dg_l).norm().item() / max(float(dg_l.norm().item()), 1e-12)) < 1e-6
        assert float((dd_c - dd_l).norm().item() / max(float(dd_l.norm().item()), 1e-12)) < 1e-6
        assert ogc.ns_2d_activations == 1
        assert odl.critic_ns_calls == 0 and odc.critic_ns_calls == 0
        if expect_s6_active:
            assert odl.s6_skipped_deadband == 0 and odc.s6_skipped_deadband == 0

    d_gf_l = nn.Linear(64, 64, bias=False)
    d_gf_c = nn.Conv2d(64, 64, 1, bias=False)
    w64 = torch.randn((64, 64), generator=torch.Generator().manual_seed(602)) * 0.05
    g64 = torch.randn((64, 64), generator=torch.Generator().manual_seed(603)) * 0.02
    with torch.no_grad():
        d_gf_l.weight.copy_(w64)
        d_gf_c.weight.copy_(w64.view(64, 64, 1, 1))
    _, _, _, od_gf_l = _build_v17_pair(nn.Identity(), d_gf_l)
    _, _, _, od_gf_c = _build_v17_pair(nn.Identity(), d_gf_c)
    d_gf_l.weight.grad = g64.clone()
    od_gf_l.step()
    d_gf_c.weight.grad = g64.view(64, 64, 1, 1).clone()
    od_gf_c.step()
    rel_gf = float(
        ((d_gf_c.weight.detach().view(64, 64) - w64) - (d_gf_l.weight.detach() - w64)).norm().item()
        / max(float((d_gf_l.weight.detach() - w64).norm().item()), 1e-12)
    )
    assert rel_gf < 1e-6 and od_gf_c.critic_ns_calls == 1


def test_deep_critic_depth_gated_polar_then_settle_and_shallow_zero_ns_control() -> None:
    """Deep (>=8 non-spatial m>=2) critics must use Polar-Then-Settle with 2D==1x1 parity; shallow & Conv2d stay 0-NS."""
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(610)
    g_dummy = nn.Linear(16, 16)

    d_shallow = nn.Sequential(*[nn.Linear(16, 16, bias=False) for _ in range(4)], nn.Linear(16, 1))
    _, _, _, od_sh = _build_v17_pair(g_dummy, d_shallow)
    for p in d_shallow.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 0.05
    od_sh.step()
    assert od_sh.critic_ns_calls == 0

    d_conv = nn.Sequential(*[nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False) for _ in range(10)])
    _, _, _, od_cv = _build_v17_pair(g_dummy, d_conv)
    for p in d_conv.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 0.05
    od_cv.step()
    assert od_cv.critic_ns_calls == 0
    tensor_bytes = sum(
        v.numel() * v.element_size()
        for st in od_cv.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    assert tensor_bytes == 0, f"spatial Conv2d critic allocated {tensor_bytes} B GPU/tensor state"

    w_init = [torch.randn((16, 16), generator=gen) * 0.15 for _ in range(10)]
    g_list = [torch.randn((16, 16), generator=gen) * 0.03 for _ in range(10)]
    d_deep_lin = nn.Sequential(*[nn.Linear(16, 16, bias=False) for _ in range(10)])
    d_deep_c1 = nn.Sequential(*[nn.Conv2d(16, 16, kernel_size=1, bias=False) for _ in range(10)])
    with torch.no_grad():
        for ml, mc, w0 in zip(d_deep_lin, d_deep_c1, w_init):
            ml.weight.copy_(w0)
            mc.weight.copy_(w0.view(16, 16, 1, 1))
    _, _, _, od_dl = _build_v17_pair(g_dummy, d_deep_lin)
    _, _, _, od_dc = _build_v17_pair(g_dummy, d_deep_c1)
    for ml, mc, g0 in zip(d_deep_lin, d_deep_c1, g_list):
        ml.weight.grad = g0.clone()
        mc.weight.grad = g0.view(16, 16, 1, 1).clone()
    od_dl.step()
    od_dc.step()
    assert od_dl.critic_ns_calls == 10 and od_dc.critic_ns_calls == 10
    for ml, mc, w0 in zip(d_deep_lin, d_deep_c1, w_init):
        dl = ml.weight.detach() - w0
        dc = mc.weight.detach().view(16, 16) - w0
        rel = float((dc - dl).norm().item() / max(float(dl.norm().item()), 1e-12))
        assert rel < 1e-5


def test_spatial_conv_stays_zero_ns_nonconv_4d_uses_2d_ns_and_s6_deadband_skips() -> None:
    """Spatial k>1 / grouped / transpose Conv2d keep 0 NS; unregistered 4D uses 2D NS; S6 skips <= tau."""
    torch.set_num_threads(1)
    for mod in (
        nn.Conv2d(16, 16, kernel_size=3, bias=False),
        nn.Conv2d(16, 16, kernel_size=1, groups=2, bias=False),
        nn.ConvTranspose2d(16, 16, kernel_size=1, bias=False),
    ):
        _, _, og, _ = _build_v17_pair(mod, nn.Conv2d(16, 1, kernel_size=3, bias=False))
        _step_gen_loss(og, mod.weight.sum())
        assert og.ns_2d_activations == 0

    m_4d = nn.Module()
    m_4d.register_parameter("attn_4d", nn.Parameter(torch.randn(8, 8, 2, 2)))
    _, _, og_4d, _ = _build_v17_pair(m_4d, nn.Linear(4, 1))
    _step_gen_loss(og_4d, m_4d.attn_4d.sum())
    assert og_4d.ns_2d_activations == 1

    d_small = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        d_small.weight.mul_(0.05)
    _, _, _, od_small = _build_v17_pair(nn.Linear(16, 16), d_small)
    d_small.weight.grad = torch.randn(16, 16, generator=torch.Generator().manual_seed(604)) * 0.01
    od_small.step()
    assert od_small.s6_skipped_deadband == 1

    w_in = torch.eye(16) * 0.25
    assert torch.equal(_schatten6_spectral_decay_2d(w_in, torch.tensor(0.02)), torch.zeros_like(w_in))
    w_hi = torch.eye(16) * 3.5
    disp_hi = _schatten6_spectral_decay_2d(w_hi, torch.tensor(0.02))
    assert float(torch.linalg.svdvals(w_hi + disp_hi)[0].item()) < float(torch.linalg.svdvals(w_hi)[0].item())


# ---------------------------------------------------------------------------
# Unified-v17 Law 4.1/4.3 New Mechanisms (Contracting Conv, pr_gate, Deep-Nash)
# ---------------------------------------------------------------------------

def test_v17_conv_contract_ratio_floor_zero_state_and_24decade_degree0() -> None:
    """_conv_metrics must leave >=0.50 convs untouched, floor >2:1 RGB heads at 0.50, use 0 B/p, and stay degree-0."""
    torch.set_num_threads(1)
    assert _CONV_CONTRACT_RATIO_FLOOR == 0.50

    gen = nn.Sequential(
        nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1, bias=False),
    )
    disc = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1, bias=False),
        nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
    )
    _, _, og, od = _build_v17_pair(gen, disc)

    # Interior 2:1 decoder layers (256->128, 128->64) and expanding critic layers (3->64, 64->128) keep exact unfloored ratio:
    for mod, opt, is_tr, in_c, out_c in (
        (gen[0], og, True, 256, 128),
        (gen[2], og, True, 128, 64),
        (disc[0], od, False, 3, 64),
        (disc[1], od, False, 64, 128),
    ):
        fac, _ = opt._conv_metrics(mod.weight)
        k_eff = 4.0 if is_tr else 16.0
        m_g = float(min(in_c, out_c))
        expected = math.sqrt(float(out_c) / float(in_c)) * math.sqrt(1.0 / k_eff) * (m_g ** 0.25)
        assert abs(fac - expected) < 1e-12, f"interior/encoder conv altered: {fac} != {expected}"

    # Extreme contracting RGB head (64 -> 3): floored at sqrt(0.50) instead of sqrt(3/64):
    fac_rgb, _ = og._conv_metrics(gen[4].weight)
    expected_rgb = math.sqrt(0.50) * math.sqrt(1.0 / 4.0) * (3.0 ** 0.25)
    unfloored_rgb = math.sqrt(3.0 / 64.0) * math.sqrt(1.0 / 4.0) * (3.0 ** 0.25)
    assert abs(fac_rgb - expected_rgb) < 1e-12
    assert fac_rgb > 3.0 * unfloored_rgb

    # Zero NS and 0 bytes of tensor optimizer state on both Conv2d+BN generator and Conv2d critic:
    g_rng = torch.Generator().manual_seed(1701)
    loss_g = sum((p * (torch.randn(p.shape, generator=g_rng) * 0.05)).sum() for p in gen.parameters())
    _step_gen_loss(og, loss_g)
    for p in disc.parameters():
        p.grad = torch.randn(p.shape, generator=g_rng) * 0.05
    od.step()
    assert og.ns_2d_activations == 0 and od.critic_ns_calls == 0
    for opt_chk, name in ((og, "gen"), (od, "disc")):
        t_bytes = sum(
            v.numel() * v.element_size()
            for p_k, st in opt_chk.state.items()
            if p_k in set(gen.parameters()) | set(disc.parameters())
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        assert t_bytes == 0, f"{name} spatial conv/BN optimizer allocated {t_bytes} B tensor state"

    # 24-decade degree-0 invariance on contracting RGB ConvTranspose2d:
    g_seq = [torch.randn((64, 3, 4, 4), generator=torch.Generator().manual_seed(1702 + t)) * (0.3 ** t) for t in range(4)]

    def _run_rgb_scale(sc: float) -> torch.Tensor:
        conv = nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1, bias=False)
        init.deterministic_orthogonal_(conv, seed=1700)
        _, _, opt_c, _ = _build_v17_pair(conv, nn.Conv2d(3, 8, kernel_size=4, stride=2, padding=1, bias=False))
        for gt in g_seq:
            _step_gen_loss(opt_c, (conv.weight * (gt * sc)).sum())
        return conv.weight.detach().clone()

    w_ref = _run_rgb_scale(1.0)
    for sc in (1e-12, 1e-6, 1e6, 1e12):
        assert float((_run_rgb_scale(sc) - w_ref).abs().max().item()) < 1e-4, f"RGB conv scale {sc} broke degree-0"


def test_v17_multi_obj_peak_relaxation_and_single_obj_simp_cond_preservation() -> None:
    """Multi-obj non-simp/non-cond G relaxes peak below 8x fast; single-obj, simp & cond-fiber keep 8x floor."""
    torch.set_num_threads(1)

    def _measure_peak_after_relax(
        *,
        push_res: float,
        margin: float,
        multi_obj: bool,
        is_simp: bool,
        is_cond_fiber: bool,
    ) -> tuple[float, float]:
        g_mod = nn.Linear(8, 8, bias=False)
        init.deterministic_orthogonal_(g_mod, seed=1710)
        _, _, og, od = _build_v17_pair(g_mod, nn.Linear(8, 1))
        rec = od.record
        og._unified_v11_record = rec
        rec._thermal_scale = 1.0
        rec.margin_initialized = True
        rec.ema_push_res = push_res
        rec.ema_margin = margin
        rec._simplicial_step = is_simp
        rec.t1c_cond_initialized = is_cond_fiber
        # Seed peak = 4.0 * fast (inside the 1x..8x band where 8x floor holds peak stationary!)
        g_unit = torch.randn((8, 8), generator=torch.Generator().manual_seed(1711))
        g_unit = g_unit / g_unit.norm() * math.sqrt(8.0)  # cur_sv = 1.0
        st = og.state[g_mod.weight]
        st["step"] = 5
        st["peak_rms_val"] = 4.0
        st["fast_rms_val"] = 1.0
        if multi_obj:
            og.zero_grad(set_to_none=True)
            l_a = (g_mod.weight * (0.5 * g_unit)).sum()
            l_b = (g_mod.weight * (0.5 * g_unit)).sum()
            constraint_geometry_backward(l_a + l_b, og, (l_a, l_b))
            og.step()
        else:
            _step_gen_loss(og, (g_mod.weight * g_unit).sum())
        return float(og.state[g_mod.weight]["peak_rms_val"]), float(og.state[g_mod.weight]["fast_rms_val"])

    # 1. Multi-objective non-simp, non-cond task with high off-manifold residual/margin: relaxes below 4.0!
    pk_m_pr, fk_m_pr = _measure_peak_after_relax(push_res=0.80, margin=0.0, multi_obj=True, is_simp=False, is_cond_fiber=False)
    assert abs(pk_m_pr - 4.0 * 0.85) < 1e-5, f"multi-obj pr_gate failed to relax G peak: {pk_m_pr} vs {4.0 * 0.85}"
    assert abs(fk_m_pr - 1.0) < 1e-6
    pk_m_mg, _ = _measure_peak_after_relax(push_res=0.0, margin=2.0, multi_obj=True, is_simp=False, is_cond_fiber=False)
    assert abs(pk_m_mg - 4.0 * 0.85) < 1e-5, f"multi-obj mg_gate failed to relax G peak: {pk_m_mg}"

    # 2. Single-objective tasks preserve 1x..8x stationary & cold-wakeup settling memory (peak stays 4.0)!
    pk_s_pr, _ = _measure_peak_after_relax(push_res=0.80, margin=0.0, multi_obj=False, is_simp=False, is_cond_fiber=False)
    pk_s_mg, _ = _measure_peak_after_relax(push_res=0.0, margin=2.0, multi_obj=False, is_simp=False, is_cond_fiber=False)
    assert abs(pk_s_pr - 4.0) < 1e-6, f"single-obj pr_gate erased 4x settling memory: {pk_s_pr}"
    assert abs(pk_s_mg - 4.0) < 1e-6, f"single-obj mg_gate erased 4x cold-wakeup memory: {pk_s_mg}"

    # 3. Simplicial chart (is_simp=True) and conditional-fiber (is_cond_fiber=True) preserve 8x floor even on multi-obj!
    pk_simp, _ = _measure_peak_after_relax(push_res=0.80, margin=0.0, multi_obj=True, is_simp=True, is_cond_fiber=False)
    pk_cond, _ = _measure_peak_after_relax(push_res=0.80, margin=0.0, multi_obj=True, is_simp=False, is_cond_fiber=True)
    assert abs(pk_simp - 4.0) < 1e-6, f"is_simp failed to preserve 8x settling floor: {pk_simp}"
    assert abs(pk_cond - 4.0 * 0.9995) < 1e-5, f"is_cond_fiber did not preserve 8x floor + p_dec=0.9995: {pk_cond}"


def test_v17_deep_nash_critic_settling_off_eq_zero_readout_damping_parity_and_degree0() -> None:
    """Deep-Nash critic settling must be bit-exact 0 off-eq, damp readout+hidden at Nash, keep 1x1==2D & degree-0."""
    torch.set_num_threads(1)

    def _run_critic_step(
        *,
        ema_margin: float,
        ema_push_res: float,
        scale: float = 1.0,
        use_conv1x1: bool = False,
        deep: bool = False,
    ) -> list[torch.Tensor]:
        gen = torch.Generator().manual_seed(1720)
        if deep:
            layers: list[nn.Module] = (
                [nn.Conv2d(16, 16, 1, bias=False) for _ in range(8)]
                if use_conv1x1
                else [nn.Linear(16, 16, bias=False) for _ in range(8)]
            )
            layers.append(nn.Conv2d(16, 1, 1, bias=True) if use_conv1x1 else nn.Linear(16, 1, bias=True))
            d_mod = nn.Sequential(*layers)
        else:
            if use_conv1x1:
                d_mod = nn.Sequential(nn.Conv2d(16, 32, 1), nn.Conv2d(32, 1, 1))
            else:
                d_mod = nn.Sequential(nn.Linear(16, 32), nn.Linear(32, 1))
        with torch.no_grad():
            for p in d_mod.parameters():
                base_w = torch.randn((p.shape[0], p.numel() // max(1, p.shape[0])), generator=gen) * 0.1
                p.copy_(base_w.reshape_as(p))
        w_start = [p.detach().clone() for p in d_mod.parameters()]
        _, _, _, od = _build_v17_pair(nn.Linear(16, 16), d_mod)
        rec = od.record
        rec._thermal_scale = 1.0
        rec.margin_initialized = True
        # Step 1: establish peak scale (off-equilibrium)
        rec.ema_margin = 0.50
        rec.ema_push_res = 0.50
        g1 = [torch.randn((p.shape[0], p.numel() // max(1, p.shape[0])), generator=gen).reshape_as(p) for p in d_mod.parameters()]
        for p, gt in zip(d_mod.parameters(), g1):
            p.grad = gt * scale
        od.step()
        w_mid = [p.detach().clone() for p in d_mod.parameters()]
        # Step 2: tiny residual gradient (1% of peak) at requested (ema_margin, ema_push_res)
        rec.ema_margin = ema_margin
        rec.ema_push_res = ema_push_res
        g2 = [torch.randn((p.shape[0], p.numel() // max(1, p.shape[0])), generator=gen).reshape_as(p) * 0.01 for p in d_mod.parameters()]
        for p, gt in zip(d_mod.parameters(), g2):
            p.grad = gt * scale
        od.step()
        _ = w_start
        return [p.detach() - wm for p, wm in zip(d_mod.parameters(), w_mid)]

    # 1. Off-equilibrium bit-exact invariance (|em|>=0.020 or pr>=0.042 -> critic_eq_gate == 0.0 identically!):
    d_off_a = _run_critic_step(ema_margin=0.025, ema_push_res=0.01)
    d_off_b = _run_critic_step(ema_margin=0.50, ema_push_res=0.50)
    d_off_c = _run_critic_step(ema_margin=0.00, ema_push_res=0.045)
    for pa, pb, pc in zip(d_off_a, d_off_b, d_off_c):
        assert torch.equal(pa, pb), "off-equilibrium margin>=0.020 altered critic step"
        assert torch.equal(pa, pc), "off-equilibrium push_res>=0.042 altered critic step"

    # 2. Deep Nash (em=0.0, pr=0.01): strongly damps BOTH hidden weights AND m=1 readout weight!
    d_nash = _run_critic_step(ema_margin=0.0, ema_push_res=0.01)
    hidden_ratio = float(d_nash[0].norm().item() / max(float(d_off_a[0].norm().item()), 1e-12))
    readout_ratio = float(d_nash[2].norm().item() / max(float(d_off_a[2].norm().item()), 1e-12))
    assert hidden_ratio < 0.35, f"Nash settling did not damp hidden critic matrix: ratio={hidden_ratio:.4f}"
    assert readout_ratio < 0.25, f"Nash settling did not damp m=1 readout hyperplane: ratio={readout_ratio:.4f}"

    # 3. Exact 1x1 Conv2d == 2D Linear parity at deep Nash (both shallow and deep >=8L Polar-Then-Settle!):
    for deep_flag in (False, True):
        d_lin = _run_critic_step(ema_margin=0.0, ema_push_res=0.01, use_conv1x1=False, deep=deep_flag)
        d_c1 = _run_critic_step(ema_margin=0.0, ema_push_res=0.01, use_conv1x1=True, deep=deep_flag)
        for pl, pc in zip(d_lin, d_c1):
            rel = float((pc.reshape_as(pl) - pl).norm().item() / max(float(pl.norm().item()), 1e-12))
            assert rel < 1e-5, f"deep={deep_flag} Nash 1x1 Conv2d vs 2D Linear parity gap={rel:.3e}"

    # 4. Exact 24-decade + 1e-25 slow-path degree-0 invariance at deep Nash!
    for sc in (1e-25, 1e-12, 1e-6, 1e6, 1e12):
        d_sc = _run_critic_step(ema_margin=0.0, ema_push_res=0.01, scale=sc)
        for pref, psc in zip(d_nash, d_sc):
            rel = float((psc - pref).norm().item() / max(float(pref.norm().item()), 1e-12))
            assert rel < 1e-4, f"Nash critic settling broke degree-0 at scale={sc}: rel={rel:.4e}"

    # 5. Deep non-stiff generator equilibrium fg_damp restoration (0 off-eq & on stiff_gate; restores settling at Nash!):
    def _gen_move_low_fg(*, ema_margin: float, ema_push_res: float, scale: float = 1.0) -> torch.Tensor:
        g_m = nn.Linear(16, 16, bias=False)
        init.deterministic_orthogonal_(g_m, seed=1725)
        _, _, og_l, od_l = _build_v17_pair(g_m, nn.Linear(16, 1))
        og_l._unified_v11_record = od_l.record
        od_l.record._thermal_scale = 1.0
        od_l.record.margin_initialized = True
        og_l._ema_func_gain = 0.12  # low ema_fg -> fg_damp=1.0 off-equilibrium!
        gen_g = torch.Generator().manual_seed(1726)
        g_hi = torch.randn((16, 16), generator=gen_g)
        od_l.record.ema_margin = 0.50
        od_l.record.ema_push_res = 0.50
        _step_gen_loss(og_l, (g_m.weight * (g_hi * scale)).sum())
        w_m = g_m.weight.detach().clone()
        od_l.record.ema_margin = ema_margin
        od_l.record.ema_push_res = ema_push_res
        g_lo = torch.randn((16, 16), generator=gen_g) * 0.005
        _step_gen_loss(og_l, (g_m.weight * (g_lo * scale)).sum())
        return g_m.weight.detach() - w_m

    gm_off = _gen_move_low_fg(ema_margin=0.05, ema_push_res=0.01)
    gm_off2 = _gen_move_low_fg(ema_margin=0.50, ema_push_res=0.50)
    assert torch.equal(gm_off, gm_off2), "off-eq low-fg generator step differed"
    gm_nash = _gen_move_low_fg(ema_margin=0.0, ema_push_res=0.01)
    assert float(gm_nash.norm().item()) < 0.50 * float(gm_off.norm().item()), "equilibrium failed to restore low-fg G settling"
    gm_nash_sc = _gen_move_low_fg(ema_margin=0.0, ema_push_res=0.01, scale=1e-12)
    assert float((gm_nash_sc - gm_nash).norm().item() / max(float(gm_nash.norm().item()), 1e-12)) < 1e-4


def test_v17_deep_generator_polar_then_settle_no_pinching_parity_and_degree0() -> None:
    """Deep (>=8 non-spatial m>=2) generators must use Polar-Then-Settle: no minor-axis pinching, 1x1==2D, degree-0."""
    torch.set_num_threads(1)
    m = 16
    qu, _ = torch.linalg.qr(torch.randn(m, m, generator=torch.Generator().manual_seed(1741), dtype=torch.float64))
    qv, _ = torch.linalg.qr(torch.randn(m, m, generator=torch.Generator().manual_seed(1742), dtype=torch.float64))
    g_ill = (torch.outer(qu[:, 0], qv[:, 0]) + 1e-3 * torch.outer(qu[:, 1], qv[:, 1])).float()

    def _run_gen(
        *,
        n_layers: int,
        use_conv1x1: bool = False,
        scale: float = 1.0,
        low_fg_eq: bool = True,
        small_step2: float = 1.0,
    ) -> list[torch.Tensor]:
        gen_rng = torch.Generator().manual_seed(1743)
        layers: list[nn.Module] = (
            [nn.Conv2d(m, m, 1, bias=False) for _ in range(n_layers)]
            if use_conv1x1
            else [nn.Linear(m, m, bias=False) for _ in range(n_layers)]
        )
        g_mod = nn.Sequential(*layers)
        with torch.no_grad():
            for p in g_mod.parameters():
                w0 = torch.randn((m, m), generator=gen_rng) * 0.1
                p.copy_(w0.reshape_as(p))
        _, _, og, od = _build_v17_pair(g_mod, nn.Linear(m, 1))
        og._unified_v11_record = od.record
        od.record._thermal_scale = 1.0
        od.record.margin_initialized = True
        if low_fg_eq:
            og._ema_func_gain = 0.12
        # Step 1: establish peak scale off-equilibrium
        od.record.ema_margin = 0.50
        od.record.ema_push_res = 0.50
        g1 = [torch.randn((m, m), generator=gen_rng) for _ in range(n_layers)]
        _step_gen_loss(og, sum((p * (gt.reshape_as(p) * scale)).sum() for p, gt in zip(g_mod.parameters(), g1)))
        w_mid = [p.detach().clone() for p in g_mod.parameters()]
        # Step 2: ill-conditioned gradient at Nash equilibrium (or off-equilibrium if not low_fg_eq)
        od.record.ema_margin = 0.0 if low_fg_eq else 0.50
        od.record.ema_push_res = 0.01 if low_fg_eq else 0.50
        _step_gen_loss(
            og,
            sum((p * (g_ill.reshape_as(p) * (small_step2 * scale))).sum() for p in g_mod.parameters()),
        )
        return [p.detach().reshape(m, m) - wm.reshape(m, m) for p, wm in zip(g_mod.parameters(), w_mid)]

    # 1. Deep (8L) preserves minor singular axis via Polar-Then-Settle (>10x ratio vs shallow 2L Tikhonov!):
    d_shallow = _run_gen(n_layers=2, low_fg_eq=True)
    d_deep = _run_gen(n_layers=8, low_fg_eq=True)
    sv_sh = torch.linalg.svdvals(d_shallow[0].double())
    sv_dp = torch.linalg.svdvals(d_deep[0].double())
    ratio_sh = float((sv_sh[1] / sv_sh[0].clamp_min(1e-12)).item())
    ratio_dp = float((sv_dp[1] / sv_dp[0].clamp_min(1e-12)).item())
    assert ratio_dp > 10.0 * ratio_sh, f"deep G Polar-Then-Settle did not prevent minor-axis pinching: {ratio_dp:.4f} vs {ratio_sh:.4f}"

    # 2. Deep (8L) still smoothly settles step norm at equilibrium when residual gradient shrinks!
    d_deep_small = _run_gen(n_layers=8, low_fg_eq=True, small_step2=0.01)
    assert float(d_deep_small[0].norm().item()) < 0.20 * float(d_deep[0].norm().item())

    # 3. Exact ungrouped 1x1 Conv2d == 2D Linear parity on deep 8L generator:
    d_deep_c1 = _run_gen(n_layers=8, use_conv1x1=True, low_fg_eq=True)
    for pl, pc in zip(d_deep, d_deep_c1):
        rel = float((pc - pl).norm().item() / max(float(pl.norm().item()), 1e-12))
        assert rel < 1e-5, f"deep G 1x1 Conv2d vs 2D Linear parity gap={rel:.3e}"

    # 4. Exact 24-decade + 1e-25 slow-path degree-0 invariance on deep 8L generator:
    for sc in (1e-25, 1e-12, 1e-6, 1e6, 1e12):
        d_sc = _run_gen(n_layers=8, scale=sc, low_fg_eq=True)
        for pref, psc in zip(d_deep, d_sc):
            rel = float((psc - pref).norm().item() / max(float(pref.norm().item()), 1e-12))
            assert rel < 1e-4, f"deep G Polar-Then-Settle broke degree-0 at scale={sc}: rel={rel:.4e}"

    # 5. Zero extra GPU-CPU syncs: pending EMA tensors on record must be drained exclusively inside
    #    the single batched _take_pending_ema_tensors() sync (never prematurely via _flush_ema_scalars)!
    g_sync = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 2))
    d_sync = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))
    _, _, og_s, od_s = _build_v17_pair(g_sync, d_sync)
    rec_s = od_s.record
    og_s._unified_v11_record = rec_s
    rec_s._thermal_scale = 1.0
    for opt_s, mod_s, is_g, low_fg in (
        (og_s, g_sync, True, False),
        (og_s, g_sync, True, True),
        (od_s, d_sync, False, False),
    ):
        if is_g:
            opt_s._ema_func_gain = 0.12 if low_fg else 1.0
        rec_s._ema_margin_t = torch.tensor(0.005)
        rec_s._ema_push_res_t = torch.tensor(0.015)
        rec_s._ema_data_scale_t = torch.tensor(1.0)
        rec_s._margin_init_t = torch.tensor(1.0)
        flush_calls = {"n": 0}
        orig_flush = rec_s._flush_ema_scalars

        def _count_flush() -> None:
            flush_calls["n"] += 1
            orig_flush()

        rec_s._flush_ema_scalars = _count_flush  # type: ignore[method-assign]
        try:
            if is_g:
                _step_gen_loss(opt_s, sum((p * 0.05).sum() for p in mod_s.parameters()))
            else:
                for p in mod_s.parameters():
                    p.grad = torch.full_like(p, 0.05)
                opt_s.step()
        finally:
            rec_s._flush_ema_scalars = orig_flush  # type: ignore[method-assign]
        assert flush_calls["n"] == 0, f"{'G' if is_g else 'D'} optimizer triggered premature _flush_ema_scalars() sync"
        assert rec_s._ema_margin_t is None and rec_s._ema_push_res_t is None


def test_v17_fresh_process_checkpoint_continuation_across_nash_boundary(tmp_path: Path) -> None:
    """Fresh-process checkpoint/resume across the deep-Nash critic settling boundary must be bit-exact."""
    ckpt_path = tmp_path / "v17_nash_ckpt.pt"
    ref_path = tmp_path / "v17_nash_ref.pt"
    res_path = tmp_path / "v17_nash_res.pt"

    common = """
import torch
from torch import nn
from particlegan import get_recipe, init

torch.set_num_threads(1)

def make_pair():
    g = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
    d = nn.Sequential(nn.Linear(2, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
    init.deterministic_orthogonal_(g, seed=1731)
    init.deterministic_orthogonal_(d, seed=1732)
    rec = get_recipe("unified_v17", num_particles=32, z_dim=4, batch_size=16)
    pr = rec.make_prior()
    og, od = rec.make_optimizers(g, d, pr)
    od.record._thermal_scale = 1.0
    od.record.margin_initialized = True
    return g, d, og, od

rng = torch.Generator().manual_seed(1733)
# Crosses from off-equilibrium (steps 0..4) into deep Nash (steps 5..12) across checkpoint at step 6!
d_grads_seq = [
    [torch.randn(p.shape, generator=rng) * (0.2 if t < 4 else 0.002) for p in make_pair()[1].parameters()]
    for t in range(12)
]
m_seq = [0.40, 0.25, 0.12, 0.05, 0.025, 0.015, 0.008, 0.004, 0.002, 0.001, 0.0005, 0.0002]
pr_seq = [0.45, 0.30, 0.15, 0.06, 0.035, 0.025, 0.018, 0.014, 0.012, 0.011, 0.010, 0.010]
"""
    phase1 = common + f"""
_, d_full, _, od_full = make_pair()
_, d_split, _, od_split = make_pair()
for t in range(6):
    for dm, odm in ((d_full, od_full), (d_split, od_split)):
        odm.record.ema_margin = m_seq[t]
        odm.record.ema_push_res = pr_seq[t]
        for p, g in zip(dm.parameters(), d_grads_seq[t]):
            p.grad = g.clone()
        odm.step()
torch.save({{"d": d_split.state_dict(), "od": od_split.state_dict()}}, {str(ckpt_path)!r})
for t in range(6, 12):
    od_full.record.ema_margin = m_seq[t]
    od_full.record.ema_push_res = pr_seq[t]
    for p, g in zip(d_full.parameters(), d_grads_seq[t]):
        p.grad = g.clone()
    od_full.step()
torch.save([p.detach().clone() for p in d_full.parameters()], {str(ref_path)!r})
"""
    phase2 = common + f"""
_, d_res, _, od_res = make_pair()
saved = torch.load({str(ckpt_path)!r}, weights_only=False)
d_res.load_state_dict(saved["d"])
od_res.load_state_dict(saved["od"])
for t in range(6, 12):
    od_res.record.ema_margin = m_seq[t]
    od_res.record.ema_push_res = pr_seq[t]
    for p, g in zip(d_res.parameters(), d_grads_seq[t]):
        p.grad = g.clone()
    od_res.step()
torch.save([p.detach().clone() for p in d_res.parameters()], {str(res_path)!r})
"""
    subprocess.run([sys.executable, "-c", phase1], check=True)
    subprocess.run([sys.executable, "-c", phase2], check=True)
    ref = torch.load(ref_path, weights_only=False)
    res = torch.load(res_path, weights_only=False)
    for pa, pb in zip(ref, res):
        assert torch.equal(pa, pb), "fresh-process checkpoint continuation across deep-Nash boundary diverged"


# ---------------------------------------------------------------------------
# D-04: C^2 _band_scale, Verified Backtracking & Mode-Matched Probes
# ---------------------------------------------------------------------------

def test_d04_c2_band_scale_verified_backtracking_and_zero_extra_deadband_forwards() -> None:
    """_band_scale must be C^2 at both boundaries, 0 extra forwards in deadband, and 0 nonlinear overshoots."""
    torch.set_num_threads(1)
    eps_fd = 1e-5
    d_hi_l = (_band_scale(0.20, 0.0, 0.20) - _band_scale(0.20 - eps_fd, 0.0, 0.20)) / eps_fd
    d_hi_r = (_band_scale(0.20 + eps_fd, 0.0, 0.20) - _band_scale(0.20, 0.0, 0.20)) / eps_fd
    d_lo_l = (_band_scale(0.05, 0.05, 0.20) - _band_scale(0.05 - eps_fd, 0.05, 0.20)) / eps_fd
    d_lo_r = (_band_scale(0.05 + eps_fd, 0.05, 0.20) - _band_scale(0.05, 0.05, 0.20)) / eps_fd
    assert abs(d_hi_l - d_hi_r) < 1e-3
    assert abs(d_lo_l - d_lo_r) < 1e-3
    assert _band_scale(0.10, 0.05, 0.20) == 1.0

    class _SatTanh(nn.Module):
        def __init__(self, w0: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([[w0, 0.0], [0.0, w0]], dtype=torch.float32))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return 2.0 * torch.tanh(z @ self.w.T)

    for w0, lr_t in ((0.0, 10.0), (1.0, 5.0)):
        gm = _SatTanh(w0)
        _, _, og, od = _build_v17_pair(gm, nn.Linear(2, 1), smoothing=0.0)
        rec_o = od.record
        og._unified_v11_record = rec_o
        rec_o.ema_data_scale = math.sqrt(2.0)
        rec_o.ema_push_res = 0.0
        rec_o._thermal_scale = 1.0
        zp = torch.ones((16, 2))
        yp = gm(zp)
        record_unified_v17_generator_probe(gm, (zp,), {}, yp, rec_o, require_module_training=True)
        og.param_groups[0]["lr"] = lr_t
        _step_gen_loss(og, (-gm.w).sum())
        with torch.no_grad():
            ypost = gm(zp)
        realized = float((ypost - yp.detach()).square().mean().sqrt().item())
        assert realized <= 1.10 * 0.045

    gm_bn = nn.Sequential(nn.Linear(2, 2, bias=False), nn.BatchNorm1d(2))
    with torch.no_grad():
        gm_bn[0].weight.copy_(torch.eye(2))
    gm_bn.train()
    _, _, ogb, odb = _build_v17_pair(gm_bn, nn.Linear(2, 1), smoothing=0.0)
    rec_b = odb.record
    ogb._unified_v11_record = rec_b
    rec_b.ema_data_scale = math.sqrt(2.0)
    rec_b.ema_push_res = 0.0
    rec_b._thermal_scale = 1.0
    zp_b = torch.randn((16, 2), generator=torch.Generator().manual_seed(405))
    yp_b = gm_bn(zp_b)
    record_unified_v17_generator_probe(gm_bn, (zp_b,), {}, yp_b, rec_b, require_module_training=True)
    calls = {"n": 0}
    orig_fwd = gm_bn.forward

    def _counted_fwd(*a: Any, **kw: Any) -> torch.Tensor:
        calls["n"] += 1
        return orig_fwd(*a, **kw)

    gm_bn.forward = _counted_fwd  # type: ignore[method-assign]
    ogb.param_groups[0]["lr"] = 0.005
    _step_gen_loss(ogb, gm_bn[0].weight.sum())
    assert ogb.last_step_gain == 1.0
    assert calls["n"] == 1


def test_d04_mode_matched_eval_probe_and_1e5_scale_homogeneity() -> None:
    """Custom training-masked generator must not crush ema_func_gain; no step-count cliff in bind_origin_sample."""
    torch.set_num_threads(1)

    class _MaskedGen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 16, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            out = torch.tanh(self.lin(z))
            if self.training:
                mask = torch.zeros_like(out)
                mask[:, 0] = 1.0
                return out * mask
            return out

    gm = _MaskedGen()
    _, _, og, od = _build_v17_pair(gm, nn.Linear(16, 1), smoothing=0.0)
    rec_o = od.record
    og._unified_v11_record = rec_o
    rec_o.ema_data_scale = 2.0
    rec_o.ema_push_res = 0.0
    rec_o._thermal_scale = 1.0
    z = torch.randn((16, 4), generator=torch.Generator().manual_seed(410))
    y_train = gm(z)
    record_unified_v17_generator_probe(gm, (z,), {}, y_train, rec_o, require_module_training=True)
    og.param_groups[0]["lr"] = 0.002
    _step_gen_loss(og, (gm.lin.weight * 0.01).sum())
    assert og._ema_func_gain == 1.0

    g1 = nn.Linear(4, 2, bias=False)
    g2 = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        g2.weight.copy_(g1.weight)
    _, _, og1, od1 = _build_v17_pair(g1, nn.Linear(2, 1), smoothing=0.0)
    _, _, og2, od2 = _build_v17_pair(g2, nn.Linear(2, 1), smoothing=0.0)
    og1._unified_v11_record = od1.record
    og2._unified_v11_record = od2.record
    od1.record.ema_data_scale = 1.0
    od2.record.ema_data_scale = 1e-5
    og1.state[g1.weight]["step"] = 10
    og2.state[g2.weight]["step"] = 100
    og1.bind_origin_sample(torch.ones((16, 2)) * 1.0)
    og2.bind_origin_sample(torch.ones((16, 2)) * 1e-5)
    grad_t = torch.randn((2, 4), generator=torch.Generator().manual_seed(411))
    _step_gen_loss(og1, (g1.weight * grad_t).sum())
    _step_gen_loss(og2, (g2.weight * (grad_t * 1e-5)).sum())
    assert torch.allclose(g1.weight, g2.weight, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# D-05 & Law 4.2: 24-Decade Degree-0, 1e9x Spike Immunity & Covariant Scale Transport
# ---------------------------------------------------------------------------

def test_d05_defects_a_b_f_ceiling_free_spike_immune_and_prior_live() -> None:
    """Verify exact 24-decade degree-0 (A), 1-step 1e4x & 2-step 1e9x spike immunity (B), and live prior (F)."""
    torch.set_num_threads(1)

    g_seq = [
        torch.randn(8, 8, generator=torch.Generator().manual_seed(510 + t)) * (0.2 ** (t // 3))
        for t in range(8)
    ]

    def _run_net_scale(scale: float) -> torch.Tensor:
        gm = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            gm.weight.copy_(torch.eye(8))
        _, _, og, _ = _build_v17_pair(gm, nn.Linear(8, 1))
        for gt in g_seq:
            _step_gen_loss(og, (gm.weight * (gt * scale)).sum())
        return gm.weight.detach().clone()

    w_ref = _run_net_scale(1.0)
    for sc in (1e-12, 1e-6, 1e4, 1e12):
        assert float((_run_net_scale(sc) - w_ref).abs().max().item()) < 1e-4

    bg = torch.randn(8, 8, generator=torch.Generator().manual_seed(520))
    for spike_mult, n_spikes, base_sc in ((1e4, 1, 1e-6), (1e4, 1, 1.0), (1e9, 2, 1.0)):
        gm = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            gm.weight.copy_(torch.eye(8))
        _, _, og, _ = _build_v17_pair(gm, nn.Linear(8, 1))
        for _ in range(3):
            _step_gen_loss(og, (gm.weight * (bg * base_sc)).sum())
        w_pre = gm.weight.detach().clone()
        _step_gen_loss(og, (gm.weight * (bg * base_sc)).sum())
        pre_step = float((gm.weight.detach() - w_pre).norm().item())
        for _ in range(n_spikes):
            _step_gen_loss(og, (gm.weight * (bg * (base_sc * spike_mult))).sum())
        w_b = gm.weight.detach().clone()
        _step_gen_loss(og, (gm.weight * (bg * base_sc)).sum())
        post_step = float((gm.weight.detach() - w_b).norm().item())
        assert post_step / max(pre_step, 1e-12) >= 0.85

    rec = get_recipe("unified_v17", num_particles=256, z_dim=16, batch_size=128)
    prior = MoGParticlePrior(256, 16, sigma=0.1, standardize=False, learnable=True)
    init.deterministic_orthogonal_(prior, seed=0)
    og_p, _ = rec.make_optimizers(nn.Linear(16, 16), nn.Linear(16, 1), prior)
    z0 = prior.z.detach().clone()
    rows = torch.arange(256, dtype=torch.long)
    gt = torch.randn(256, 16, generator=torch.Generator().manual_seed(501)) * 1e-5
    og_p.set_sampled_rows(prior.z, rows)
    _step_gen_loss(og_p, (prior.z * gt).sum())
    assert float((prior.z.detach() - z0).norm(dim=1).mean().item()) >= 0.01

    z_a = prior.z.detach().clone()
    og_p.set_sampled_rows(prior.z, rows)
    _step_gen_loss(og_p, (prior.z * (gt * 0.1)).sum())
    disp_norm = float((prior.z.detach() - z_a).norm(dim=1).mean().item())

    with torch.no_grad():
        prior.z.copy_(z_a)
        og_p.state[prior.z]["peak_rms"].fill_(1e-2)
    og_p.set_sampled_rows(prior.z, rows)
    _step_gen_loss(og_p, (prior.z * (gt * 0.1)).sum())
    disp_mut = float((prior.z.detach() - z_a).norm(dim=1).mean().item())
    assert abs(disp_norm - disp_mut) > 1e-3


def test_covariant_scale_gauge_transport_shock_vs_stationary_and_spike() -> None:
    """Covariant transport must be 0 identically on stationary/1-step-spike runs and homothetic on sustained drops."""
    torch.set_num_threads(1)

    def _make_relu_pair():
        g_mod = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
        d_mod = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
        init.deterministic_orthogonal_(g_mod, seed=621)
        init.deterministic_orthogonal_(d_mod, seed=622)
        with torch.no_grad():
            for p in g_mod.parameters():
                if p.ndim == 1:
                    p.fill_(0.5)
            for p in d_mod.parameters():
                if p.ndim == 1:
                    p.fill_(1.0)
        _, _, og, od = _build_v17_pair(g_mod, d_mod, smoothing=0.0)
        og._unified_v11_record = od.record
        od.record._thermal_scale = 1.0
        for grp in og.param_groups:
            grp["lr"] = 0.0
        for grp in od.param_groups:
            grp["lr"] = 0.0
        return g_mod, d_mod, og, od

    g_s, d_s, og_s, od_s = _make_relu_pair()
    g0 = [p.detach().clone() for p in g_s.parameters()]
    d0 = [p.detach().clone() for p in d_s.parameters()]
    for ds_val in (10.0, 10.0, 11.5, 10.0, 9.8, 10.1):
        od_s.record.ema_data_scale = ds_val
        _step_gen_loss(og_s, sum((p * 0.01).sum() for p in g_s.parameters()))
        for p in d_s.parameters():
            p.grad = torch.ones_like(p) * 0.01
        od_s.step()
    for pa, pb in zip(g0, g_s.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(d0, d_s.parameters()):
        assert torch.equal(pa, pb)

    g_k, d_k, og_k, od_k = _make_relu_pair()
    z_test = torch.randn((32, 4), generator=torch.Generator().manual_seed(623))
    with torch.no_grad():
        y_before = g_k(z_test).clone()
        dw_before = [p.detach().clone() for p in d_k.parameters() if p.ndim >= 2]
        db_before = [p.detach().clone() for p in d_k.parameters() if p.ndim == 1]

    ds_cur = 10.0
    for s in range(140):
        if s >= 5:
            ds_cur = max(0.1, ds_cur * 0.95)
        od_k.record.ema_data_scale = ds_cur
        _step_gen_loss(og_k, sum((p * 0.01).sum() for p in g_k.parameters()))
        for p in d_k.parameters():
            p.grad = torch.ones_like(p) * 0.01
        od_k.step()

    with torch.no_grad():
        y_after = g_k(z_test)
        dw_after = [p.detach().clone() for p in d_k.parameters() if p.ndim >= 2]
        db_after = [p.detach().clone() for p in d_k.parameters() if p.ndim == 1]

    cos_y = float(
        (y_after * y_before).sum().item()
        / max(float(y_after.norm().item() * y_before.norm().item()), 1e-12)
    )
    ratio_y = float(y_after.norm().item() / max(float(y_before.norm().item()), 1e-12))
    assert cos_y > 0.9999
    assert 0.005 < ratio_y < 0.05
    for wa, wb in zip(dw_before, dw_after):
        assert torch.equal(wa, wb)
    for ba, bb in zip(db_before, db_after):
        assert 0.005 < float(bb.norm().item() / max(float(ba.norm().item()), 1e-12)) < 0.05


# ---------------------------------------------------------------------------
# Clock-Free Invariance, Fresh-Process Continuation & Checkpoint Integrity
# ---------------------------------------------------------------------------

def test_clock_free_invariance_v17() -> None:
    """Changing total_steps / max_steps (40 vs 4000) must not alter early unified_v17 updates."""
    torch.set_num_threads(1)

    def _run(horizon: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = get_recipe(
            "unified_v17",
            num_particles=32,
            z_dim=4,
            batch_size=32,
            prior_kind="mog",
            standardize=False,
            total_steps=horizon,
        )
        g_mod = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        d_mod = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))
        prior = MoGParticlePrior(32, 4, sigma=0.1, standardize=False, learnable=True)
        init.deterministic_orthogonal_(g_mod, seed=10)
        init.deterministic_orthogonal_(d_mod, seed=20)
        init.deterministic_orthogonal_(prior, seed=30)
        tr = GANTrainer(rec, g_mod, d_mod, prior=prior, seed=0, max_steps=horizon)
        rng = torch.Generator().manual_seed(1234)
        for _ in range(6):
            tr.step(torch.randn((32, 2), generator=rng))
        return (
            torch.cat([p.detach().reshape(-1) for p in g_mod.parameters()]),
            torch.cat([p.detach().reshape(-1) for p in d_mod.parameters()]),
            unwrap_prior(tr.prior).z.detach().clone(),
        )

    gs, ds, zs = _run(40)
    gl, dl, zl = _run(4000)
    assert torch.allclose(gs, gl, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ds, dl, atol=1e-6, rtol=1e-6)
    assert torch.allclose(zs, zl, atol=1e-6, rtol=1e-6)


def test_fresh_process_checkpoint_continuation_across_shock_boundary(tmp_path: Path) -> None:
    """Saving and resuming in a fresh subprocess across a downward scale-shock boundary must be bit-exact."""
    ckpt_path = tmp_path / "v17_ckpt.pt"
    ref_path = tmp_path / "v17_ref.pt"
    resumed_path = tmp_path / "v17_resumed.pt"

    script = """
import torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior

torch.set_num_threads(1)

def make_tr():
    rec = get_recipe("unified_v17", num_particles=32, z_dim=4, batch_size=32, prior_kind="mog", standardize=False)
    g = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
    d = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))
    pr = MoGParticlePrior(32, 4, sigma=0.1, standardize=False, learnable=True)
    init.deterministic_orthogonal_(g, seed=11)
    init.deterministic_orthogonal_(d, seed=21)
    init.deterministic_orthogonal_(pr, seed=31)
    return GANTrainer(rec, g, d, prior=pr, seed=0, max_steps=120)

rng = torch.Generator().manual_seed(5678)
batches = [torch.randn((32, 2), generator=rng) * (10.0 if i < 25 else 0.1) for i in range(45)]
"""
    phase1 = script + f"""
tr_full = make_tr()
tr_split = make_tr()
for i in range(32):
    tr_full.step(batches[i])
    tr_split.step(batches[i])
torch.save(tr_split.state_dict(), {str(ckpt_path)!r})
for i in range(32, 45):
    tr_full.step(batches[i])
torch.save({{
    "g": [p.detach().clone() for p in tr_full.G.parameters()],
    "d": [p.detach().clone() for p in tr_full.D.parameters()],
    "z": unwrap_prior(tr_full.prior).z.detach().clone(),
}}, {str(ref_path)!r})
"""
    phase2 = script + f"""
tr_res = make_tr()
tr_res.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))
for i in range(32, 45):
    tr_res.step(batches[i])
torch.save({{
    "g": [p.detach().clone() for p in tr_res.G.parameters()],
    "d": [p.detach().clone() for p in tr_res.D.parameters()],
    "z": unwrap_prior(tr_res.prior).z.detach().clone(),
}}, {str(resumed_path)!r})
"""
    subprocess.run([sys.executable, "-c", phase1], check=True)
    subprocess.run([sys.executable, "-c", phase2], check=True)

    ref = torch.load(ref_path, weights_only=False)
    res = torch.load(resumed_path, weights_only=False)
    for pa, pb in zip(ref["g"], res["g"]):
        assert torch.equal(pa, pb)
    for pa, pb in zip(ref["d"], res["d"]):
        assert torch.equal(pa, pb)
    assert torch.equal(ref["z"], res["z"])


def test_checkpoint_cross_family_and_tamper_rejection() -> None:
    """UnifiedV17Optimizer must reject v11..v16 checkpoints and tampered schema-2 metadata/state."""
    torch.set_num_threads(1)
    g17, d17 = nn.Linear(4, 2), nn.Linear(2, 1)
    _, _, og17, od17 = _build_v17_pair(g17, d17)
    _step_gen_loss(og17, g17.weight.sum())
    d17.weight.grad = torch.ones_like(d17.weight)
    od17.step()
    valid_g_sd = og17.state_dict()
    assert valid_g_sd["unified_v17_equil"]["schema"] == 2

    for old_name in ("unified_v11", "unified_v12", "unified_v14", "unified_v15", "unified_v16"):
        rec_old = get_recipe(old_name, num_particles=64, z_dim=4, batch_size=32)
        pr_old = rec_old.make_prior()
        og_old, od_old = rec_old.make_optimizers(nn.Linear(4, 2), nn.Linear(2, 1), pr_old)
        with pytest.raises(ValueError):
            og17.load_state_dict(og_old.state_dict())
        with pytest.raises(ValueError):
            od17.load_state_dict(od_old.state_dict())

    for bad_schema_v in (1, 99, "2", True):
        bad_schema = copy.deepcopy(valid_g_sd)
        bad_schema["unified_v17_equil"]["schema"] = bad_schema_v
        with pytest.raises(ValueError):
            og17.load_state_dict(bad_schema)

    for key, bad_vals in (
        ("ema_func_gain", (0.0, 1.5, float("nan"), True)),
        ("ema_flip_cos", (1.5, -1.5, float("inf"))),
        ("g_peak_ref", (-1.0, float("nan"), float("inf"), True, "1.0")),
        ("ema_ref_data_scale", (-1.0, float("nan"), True)),
        ("prev_data_scale", (-1.0, float("inf"), True)),
        ("peak_data_scale", (-0.1, float("nan"), True)),
        ("ds_drop", (0.0, -0.5, 1.5, float("nan"), True)),
    ):
        for bv in bad_vals:
            bad = copy.deepcopy(valid_g_sd)
            bad["unified_v17_equil"][key] = bv
            with pytest.raises(ValueError):
                og17.load_state_dict(bad)
        missing = copy.deepcopy(valid_g_sd)
        del missing["unified_v17_equil"][key]
        with pytest.raises(ValueError):
            og17.load_state_dict(missing)

    for f_key in ("peak_rms_val", "fast_rms_val"):
        bad_st = copy.deepcopy(valid_g_sd)
        first_k = next(iter(bad_st["state"]))
        bad_st["state"][first_k][f_key] = -1.0
        with pytest.raises(ValueError):
            og17.load_state_dict(bad_st)


def test_zero_forbidden_primitives_and_frob_smoothing_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnifiedV17Optimizer must never invoke svd/eigh/pinv/autograd.grad across shallow, deep-D & gen-free paths."""
    torch.set_num_threads(1)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("forbidden primitive called inside UnifiedV17Optimizer")

    monkeypatch.setattr(torch.linalg, "svd", _forbid)
    monkeypatch.setattr(torch.linalg, "svdvals", _forbid)
    monkeypatch.setattr(torch, "svd", _forbid)
    monkeypatch.setattr(torch.linalg, "eigh", _forbid)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _forbid)
    monkeypatch.setattr(torch.linalg, "pinv", _forbid)
    monkeypatch.setattr(torch, "pinverse", _forbid)
    monkeypatch.setattr(torch.autograd, "grad", _forbid)

    g_mod = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 8))
    d_mod = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), *[nn.Linear(64, 64) for _ in range(8)], nn.Linear(64, 1))
    _, prior, opt_g, opt_d = _build_v17_pair(g_mod, d_mod)
    gen = torch.Generator().manual_seed(777)

    with torch.no_grad():
        d_mod[0].weight.mul_(5.0)
    z_rows = torch.arange(16)
    opt_g.set_sampled_rows(prior.z, z_rows)
    w_g = [torch.randn(p.shape, generator=gen) * 1e-2 for p in g_mod.parameters()]
    w_p = torch.randn((16, prior.z.shape[1]), generator=gen) * 1e-3
    loss_g = sum((p * w).sum() for p, w in zip(g_mod.parameters(), w_g)) + (prior.z[z_rows] * w_p).sum()
    _step_gen_loss(opt_g, loss_g)
    for p in d_mod.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 1e-2
    opt_d.step()
    assert opt_g.ns_5step_calls >= 2
    assert opt_d.critic_ns_calls >= 8

    d_gf = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))
    _, _, _, opt_d_gf = _build_v17_pair(nn.Identity(), d_gf)
    for p in d_gf.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * 1e-2
    opt_d_gf.step()
    assert opt_d_gf.critic_ns_calls >= 1


def test_two_player_s_mean_degree0_invariance_and_1e25_slow_path() -> None:
    """Two-player S_mean (G + D + scalar 1D bias + prior) must be degree-0 across 1e-25..1e+4."""
    torch.set_num_threads(1)

    def _run_two_player(scale: float) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float]:
        g_mod = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
        d_mod = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        init.deterministic_orthogonal_(g_mod, seed=101)
        init.deterministic_orthogonal_(d_mod, seed=102)
        _, prior, opt_g, opt_d = _build_v17_pair(g_mod, d_mod, num_particles=32, z_dim=8, batch_size=16)
        init.deterministic_orthogonal_(prior, seed=103)
        gen = torch.Generator().manual_seed(909)
        rows = torch.arange(16, dtype=torch.long)
        for _ in range(4):
            opt_g.set_sampled_rows(prior.z, rows)
            loss_g = sum(
                (p * (torch.randn(p.shape, generator=gen) * scale)).sum()
                for p in g_mod.parameters()
            ) + (prior.z[rows] * (torch.randn((16, 8), generator=gen) * (0.2 * scale))).sum()
            _step_gen_loss(opt_g, loss_g)
            for p in d_mod.parameters():
                p.grad = torch.randn(p.shape, generator=gen) * (0.1 * scale)
            opt_d.step()
        return (
            [p.detach().clone() for p in g_mod.parameters()],
            [p.detach().clone() for p in d_mod.parameters()],
            prior.z.detach().clone(),
            float(opt_g.state_dict()["unified_v17_equil"]["g_peak_ref"]),
        )

    g_ref, d_ref, z_ref, gref_1 = _run_two_player(1.0)
    assert gref_1 > 0.0
    for sc in (1e-6, 1e+4, 1e-25):
        g_s, d_s, z_s, gref_s = _run_two_player(sc)
        assert abs(gref_s / (gref_1 * sc) - 1.0) < 1e-4
        for pa, pb in zip(g_ref, g_s):
            assert float((pa - pb).abs().max().item()) < 2e-5
        for pa, pb in zip(d_ref, d_s):
            assert float((pa - pb).abs().max().item()) < 2e-5
        assert float((z_ref - z_s).abs().max().item()) < 2e-5


def test_two_player_g_peak_ref_checkpoint_load_order_and_decay() -> None:
    """g_peak_ref must restore bit-exactly regardless of opt_g/opt_d load order and decay on two-obj cond steps."""
    torch.set_num_threads(1)

    def _make_pair():
        g_mod = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4))
        d_mod = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        init.deterministic_orthogonal_(g_mod, seed=201)
        init.deterministic_orthogonal_(d_mod, seed=202)
        _, prior, opt_g, opt_d = _build_v17_pair(g_mod, d_mod, num_particles=32, z_dim=8, batch_size=16)
        return g_mod, d_mod, prior, opt_g, opt_d

    g0, d0, _, og0, od0 = _make_pair()
    gen = torch.Generator().manual_seed(303)
    for s in range(3):
        for p in d0.parameters():
            p.grad = torch.randn(p.shape, generator=gen) * 0.05
        od0.step()
        mult = 1.0 if s < 2 else 2.5
        loss_g = sum((p * (torch.randn(p.shape, generator=gen) * mult)).sum() for p in g0.parameters())
        _step_gen_loss(og0, loss_g)

    sd_g = og0.state_dict()
    sd_d = od0.state_dict()
    gref_latest = sd_g["unified_v17_equil"]["g_peak_ref"]
    assert gref_latest > sd_d["unified_v17_equil"]["g_peak_ref"] > 0.0

    rec0 = og0._active_record()
    assert rec0 is not None
    rec0.ema_push_res = 0.0
    p_first = next(iter(g0.parameters()))
    peak_before = float(og0.state[p_first]["peak_rms_val"])
    loss_tiny = sum((p * 1e-6).sum() for p in g0.parameters())
    _step_gen_loss(og0, loss_tiny)
    assert float(og0.state[p_first]["peak_rms_val"]) == peak_before

    rec0.t1c_cond_initialized = True
    rec0._thermal_scale = 1.0
    og0.zero_grad(set_to_none=True)
    l_a = sum((p * 1e-6).sum() for p in g0.parameters())
    l_b = sum((p * 2e-6).sum() for p in g0.parameters())
    constraint_geometry_backward(l_a + l_b, og0, (l_a, l_b))
    og0.step()
    peak_after = float(og0.state[p_first]["peak_rms_val"])
    assert abs(peak_after - peak_before * 0.9995) < 1e-6 * peak_before

    d_grads = [torch.randn(p.shape, generator=gen) * 0.02 for p in d0.parameters()]
    outs = []
    for order in ("g_first", "d_first"):
        _, d_r, _, og_r, od_r = _make_pair()
        if order == "g_first":
            og_r.load_state_dict(copy.deepcopy(sd_g))
            od_r.load_state_dict(copy.deepcopy(sd_d))
        else:
            od_r.load_state_dict(copy.deepcopy(sd_d))
            og_r.load_state_dict(copy.deepcopy(sd_g))
        assert float(getattr(od_r._active_record(), "_v17_g_peak_ref", 0.0)) == gref_latest
        for p, dg in zip(d_r.parameters(), d_grads):
            p.grad = dg.clone()
        od_r.step()
        outs.append([p.detach().clone() for p in d_r.parameters()])
    for pa, pb in zip(outs[0], outs[1]):
        assert torch.equal(pa, pb)


def test_bf16_checkpoint_roundtrip_preserves_fp32_state_peak_rms_and_protected() -> None:
    """BF16 load_state_dict must preserve FP32 moments, peak_rms & fast_rms and restore _protected on device."""
    torch.set_num_threads(1)

    def _make_bf16_pair():
        g_mod = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 4)).to(torch.bfloat16)
        d_mod = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1)).to(torch.bfloat16)
        init.deterministic_orthogonal_(g_mod, seed=701)
        init.deterministic_orthogonal_(d_mod, seed=702)
        prior = MoGParticlePrior(32, 8, sigma=0.05, standardize=False, learnable=True).to(torch.bfloat16)
        init.deterministic_orthogonal_(prior, seed=703)
        rec = get_recipe("unified_v17", num_particles=32, z_dim=8, batch_size=16)
        opt_g, opt_d = rec.make_optimizers(g_mod, d_mod, prior)
        return g_mod, d_mod, prior, opt_g, opt_d

    g_ref, d_ref, pr_ref, og_ref, od_ref = _make_bf16_pair()
    g_sp, d_sp, pr_sp, og_sp, od_sp = _make_bf16_pair()
    gen = torch.Generator().manual_seed(704)
    rows = torch.arange(16, dtype=torch.long)

    def _step_pair(gm, dm, pr, og, od, g_w, p_w, d_w):
        og.set_sampled_rows(pr.z, rows)
        lg = sum((p * gw.to(torch.bfloat16)).sum() for p, gw in zip(gm.parameters(), g_w)) + (
            pr.z[rows] * p_w.to(torch.bfloat16)
        ).sum()
        _step_gen_loss(og, lg)
        for p, dw in zip(dm.parameters(), d_w):
            p.grad = dw.to(torch.bfloat16).clone()
        od.step()

    steps = [
        (
            [torch.randn(p.shape, generator=gen) * 0.1 for p in g_ref.parameters()],
            torch.randn((16, 8), generator=gen) * 0.1,
            [torch.randn(p.shape, generator=gen) * 0.1 for p in d_ref.parameters()],
        )
        for _ in range(6)
    ]

    for g_w, p_w, d_w in steps[:3]:
        _step_pair(g_ref, d_ref, pr_ref, og_ref, od_ref, g_w, p_w, d_w)
        _step_pair(g_sp, d_sp, pr_sp, og_sp, od_sp, g_w, p_w, d_w)

    og_sp.set_sampled_rows(pr_sp.z, rows)
    l_pend = sum((p * 0.05).sum() for p in g_sp.parameters()) + (pr_sp.z[rows] * 0.05).sum()
    og_sp.bind_protected_losses((l_pend,))
    assert og_sp._protected is not None

    sd_g = copy.deepcopy(og_sp.state_dict())
    sd_d = copy.deepcopy(od_sp.state_dict())
    sd_gm = copy.deepcopy(g_sp.state_dict())
    sd_dm = copy.deepcopy(d_sp.state_dict())
    sd_pr = copy.deepcopy(pr_sp.state_dict())

    g_res, d_res, pr_res, og_res, od_res = _make_bf16_pair()
    g_res.load_state_dict(sd_gm)
    d_res.load_state_dict(sd_dm)
    pr_res.load_state_dict(sd_pr)
    og_res.load_state_dict(sd_g)
    od_res.load_state_dict(sd_d)

    fp32_keys = {"m_unit", "m_scale", "v_rms", "v_scale", "m_prior", "peak_rms", "fast_rms"}
    for opt_check in (og_res, od_res):
        for p, st in opt_check.state.items():
            assert p.dtype == torch.bfloat16
            for k in fp32_keys:
                if k in st and isinstance(st[k], torch.Tensor):
                    assert st[k].dtype == torch.float32
    assert og_res._protected is not None
    assert og_res._protected.device == next(g_res.parameters()).device

    og_res._protected = None
    for g_w, p_w, d_w in steps[3:]:
        _step_pair(g_ref, d_ref, pr_ref, og_ref, od_ref, g_w, p_w, d_w)
        _step_pair(g_res, d_res, pr_res, og_res, od_res, g_w, p_w, d_w)

    for pa, pb in zip(g_ref.parameters(), g_res.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(d_ref.parameters(), d_res.parameters()):
        assert torch.equal(pa, pb)
    assert torch.equal(pr_ref.z, pr_res.z)


def test_direction_blend_single_loss_enforces_non_ascent_and_no_dead_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """direction_blend=True with len(losses)==1 must enforce non-ascent projection."""
    torch.set_num_threads(1)

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("forbidden primitive called in single-loss direction_blend")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)
    monkeypatch.setattr(torch.linalg, "pinv", _forbid)

    opt_src = (Path(__file__).resolve().parents[1] / "particlegan" / "_unified_v17" / "optimizer.py").read_text()
    assert "zero_pinv_common_descent" not in opt_src

    g_mod = nn.Linear(8, 4, bias=False)
    init.deterministic_orthogonal_(g_mod, seed=801)
    _, _, og, _ = _build_v17_pair(g_mod, nn.Linear(4, 1), smoothing=0.0)
    assert og.direction_blend is True

    u_main = torch.randn((4, 8), generator=torch.Generator().manual_seed(802))
    u_prot = -u_main + 0.35 * torch.randn((4, 8), generator=torch.Generator().manual_seed(803))
    w_before = g_mod.weight.detach().clone()

    og.zero_grad(set_to_none=True)
    loss_main = (g_mod.weight * u_main).sum()
    loss_prot = (g_mod.weight * u_prot).sum()
    constraint_geometry_backward(loss_main, og, (loss_prot,))
    assert og._protected is not None and og._protected.shape[0] == 1
    og.step()

    applied = g_mod.weight.detach() - w_before
    assert og.constraint_geometry_stats["projected_steps"] >= 1
    assert float((u_prot * applied).sum().item()) <= 1e-6

    g_mod2 = nn.Linear(8, 4, bias=False)
    init.deterministic_orthogonal_(g_mod2, seed=804)
    _, _, og2, _ = _build_v17_pair(g_mod2, nn.Linear(4, 1), smoothing=0.0)
    for _ in range(4):
        _step_gen_loss(og2, (g_mod2.weight * (-u_main)).sum())
    w_b2 = g_mod2.weight.detach().clone()
    og2.zero_grad(set_to_none=True)
    ((g_mod2.weight * u_main).sum()).backward()
    og2.bind_protected_from_grads()
    assert og2._protected is not None and og2._protected.shape[0] == 1
    og2.step()
    applied2 = g_mod2.weight.detach() - w_b2
    assert float((u_main * applied2).sum().item()) <= 1e-6
