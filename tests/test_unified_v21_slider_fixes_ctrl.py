"""CPU-only unit, semantic-control, schema-rejection, and fresh-process continuation tests for Phase-3 Gaps 2, 3, and 5."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from typing import Any

import pytest
import torch
from torch import nn

import particlegan._unified_v21.critic as c21
from benchmarks.toy_audit.api_bn_dcgan_rgb32 import sample_continuous_rgb32
from particlegan import (
    MoGParticlePrior,
    UnifiedV20StepRecord,
    UnifiedV21StepRecord,
    bind_formulation_records,
    get_recipe,
    init,
)
from particlegan._unified_v21.obs_metric import compute_spatial_contrast_confidence
from particlegan.optim.constraint_geometry import constraint_geometry_backward

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_state_equal(a: dict[str, Any], b: dict[str, Any], path: str = "") -> None:
    assert set(a.keys()) == set(b.keys()), f"key mismatch at {path}: {set(a)} != {set(b)}"
    for key in a:
        va, vb = a[key], b[key]
        sub = f"{path}.{key}" if path else str(key)
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"type mismatch at {sub}"
            assert va.dtype == vb.dtype and va.shape == vb.shape, f"meta mismatch at {sub}"
            assert torch.equal(va, vb), f"tensor mismatch at {sub}: max_diff={(va - vb).abs().max().item()}"
        elif isinstance(va, dict):
            assert isinstance(vb, dict), f"type mismatch at {sub}"
            _assert_state_equal(va, vb, sub)
        elif isinstance(va, list):
            assert isinstance(vb, list) and len(va) == len(vb), f"list mismatch at {sub}"
            for i, (xa, xb) in enumerate(zip(va, vb)):
                if isinstance(xa, torch.Tensor):
                    assert torch.equal(xa, xb), f"list tensor mismatch at {sub}[{i}]"
                elif isinstance(xa, dict):
                    _assert_state_equal(xa, xb, f"{sub}[{i}]")
                else:
                    assert xa == xb, f"list item mismatch at {sub}[{i}]: {xa!r} != {xb!r}"
        else:
            assert va == vb, f"value mismatch at {sub}: {va!r} != {vb!r}"


def test_observe_scale_small_b_debiasing_symmetries_and_carrier_guard() -> None:
    """Gap 2 & 3A: unbiased small-B push_res, degree-0/O(d) invariance, B=1 safety, and carrier-residual guard."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Small-B excess-variance debiasing on real RGB32 across B in {2, 4, 8, 16, 64}
    #    Every B must clear _MEM_PUSH_LO=0.17 while B>=64 preserves calibrated plug-in floor (> _CRITIC_EQ_PUSH_HI=0.042).
    for b_sz in (2, 4, 8, 16, 64):
        rec = UnifiedV21StepRecord()
        g = torch.Generator().manual_seed(100 + b_sz)
        prs: list[float] = []
        for step in range(260):
            rec.observed_steps = step
            xr = sample_continuous_rgb32(b_sz, g)
            xf = sample_continuous_rgb32(b_sz, g)
            rec.observe_scale(xr, xf)
            if step >= 100:
                prs.append(float(rec.ema_push_res))
        prs_t = torch.tensor(prs)
        med_v = float(prs_t.median().item())
        assert med_v < 0.17, f"B={b_sz} median push_res too high: {med_v:.3f}"
        if b_sz >= 4:
            assert float((prs_t > 0.22).float().mean().item()) == 0.0, f"B={b_sz} breached 0.22"
        else:
            assert float(prs_t.quantile(0.9).item()) < 0.22, f"B=2 p90 too high: {prs_t.quantile(0.9):.3f}"
        if b_sz >= 64:
            assert med_v > 0.10, f"B={b_sz} broke calibrated B>=64 Nash floor: {med_v:.3f}"

    # B=128 N(0, I_2) must stay above _CRITIC_EQ_PUSH_HI=0.042 (matching calibrated ~0.125 floor)
    rec_128 = UnifiedV21StepRecord()
    g128 = torch.Generator().manual_seed(128)
    for step in range(120):
        rec_128.observed_steps = step
        rec_128.observe_scale(torch.randn(128, 2, generator=g128), torch.randn(128, 2, generator=g128))
    assert 0.08 < rec_128.ema_push_res < 0.17, f"B=128 Nash floor drifted: {rec_128.ema_push_res:.4f}"

    # 2. Off-manifold collapsed fake must remain strongly above 0.22 (blocking false ADA)
    rec_off = UnifiedV21StepRecord()
    g_off = torch.Generator().manual_seed(202)
    for step in range(40):
        rec_off.observed_steps = step
        xr = torch.randn(8, 3, 16, 16, generator=g_off)
        xf = torch.zeros_like(xr)
        rec_off.observe_scale(xr, xf)
    assert rec_off.ema_push_res > 0.45

    # 3. Exact degree-0 scale homogeneity and O(d) rotation invariance
    g_sym = torch.Generator().manual_seed(303)
    xr0 = torch.randn(8, 12, generator=g_sym)
    xf0 = torch.randn(8, 12, generator=g_sym) * 0.6 + 0.3
    q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g_sym))
    rec_base = UnifiedV21StepRecord()
    rec_sc = UnifiedV21StepRecord()
    rec_rot = UnifiedV21StepRecord()
    rec_base.observe_scale(xr0, xf0)
    rec_sc.observe_scale(xr0 * 1e-4, xf0 * 1e-4)
    rec_rot.observe_scale(xr0 @ q.T, xf0 @ q.T)
    assert math.isclose(rec_base.ema_push_res, rec_sc.ema_push_res, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(rec_base.ema_push_res, rec_rot.ema_push_res, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(rec_base.ema_push_sq, rec_rot.ema_push_sq, rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(rec_base.ema_var_gap, rec_rot.ema_var_gap, rel_tol=1e-4, abs_tol=1e-5)

    # 4. High-SNR carrier-residual guard (||delta|| = 0.05 ||c||):
    #    - Zero-init adapter (delta_hat=0) must stay > 0.45 for BOTH nonzero-mean and zero-mean deltas
    #    - Converged adapter (delta_hat ~ delta) must drop < 0.17 to unlock genuine memorization ADA
    #    - Independent same-shape c must NOT trigger false carrier subtraction
    g_car = torch.Generator().manual_seed(404)
    for zero_mean_delta in (False, True):
        rec_z = UnifiedV21StepRecord()
        for step in range(40):
            rec_z.observed_steps = step
            c = torch.randn(8, 3, 16, 16, generator=g_car)
            delta = (
                torch.randn(8, 3, 16, 16, generator=g_car) * 0.05
                if zero_mean_delta
                else torch.full((8, 3, 16, 16), 0.05) + torch.randn(8, 3, 16, 16, generator=g_car) * 0.01
            )
            xr = c + delta
            xf_zero = c.clone()
            rec_z.observe_margin_and_scale(
                torch.full((8, 1), 0.5),
                torch.full((8, 1), -0.5),
                xr,
                xf_zero,
                c_cond=c,
            )
        assert rec_z.ema_push_res > 0.45, f"carrier zero-init (zero_mean={zero_mean_delta}) leaked: {rec_z.ema_push_res}"
        assert rec_z.p_mem == 0.0, f"carrier zero-init falsely latched p_mem={rec_z.p_mem}"
        assert rec_z.ema_data_scale > 20.0, "ema_data_scale must still track full carrier scale"

        # Now converge adapter on same carrier law -> push_res drops < 0.17 and memorizing logits raise p_mem > 0.3
        for step in range(40, 140):
            rec_z.observed_steps = step
            c = torch.randn(8, 3, 16, 16, generator=g_car)
            if zero_mean_delta:
                delta_r = torch.randn(8, 3, 16, 16, generator=g_car) * 0.05
                delta_f = torch.randn(8, 3, 16, 16, generator=g_car) * 0.05
            else:
                delta_r = torch.full((8, 3, 16, 16), 0.05) + torch.randn(8, 3, 16, 16, generator=g_car) * 0.01
                delta_f = torch.full((8, 3, 16, 16), 0.05) + torch.randn(8, 3, 16, 16, generator=g_car) * 0.01
            rec_z.observe_margin_and_scale(
                torch.full((8, 1), 0.4),
                torch.full((8, 1), -0.4),
                c + delta_r,
                c + delta_f,
                c_cond=c,
            )
        assert rec_z.ema_push_res < 0.17, f"converged carrier stayed locked: {rec_z.ema_push_res}"
        assert rec_z.p_mem > 0.30, f"converged carrier failed to detect memorization: p_mem={rec_z.p_mem}"

    # 5. B=1 safe fallback and ema_push_res setter synchronization
    rec_b1 = UnifiedV21StepRecord()
    rec_b1.observe_scale(torch.randn(1, 8, generator=g_sym), torch.randn(1, 8, generator=g_sym))
    assert math.isfinite(rec_b1.ema_push_res) and rec_b1.ema_push_res >= 0.0
    rec_b1.ema_push_res = 0.14
    assert math.isclose(rec_b1.ema_push_sq, 0.14 * 0.14, rel_tol=1e-6)
    assert rec_b1.ema_var_gap == 0.0

    # 6. Conditional BN eval probe passes c_cond without mutating BN buffers or RNG
    class _CondBNCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(6, 8, 3, padding=1)
            self.bn = nn.BatchNorm2d(8)
            self.head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            h = self.bn(self.conv(torch.cat((x, c), dim=1)))
            return self.head(h.mean(dim=(-2, -1)))

    cond_bn_d = _CondBNCritic()
    rec_cbn = UnifiedV21StepRecord()
    c21._attach_unified_v21_critic_hook(cond_bn_d, rec_cbn)
    rec_cbn.ema_push_res = 0.12
    eval_calls: list[int] = [0]
    orig_eval = c21._eval_v21_probe_forward

    def _spy_eval(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], rec: Any) -> Any:
        if mod is cond_bn_d:
            assert len(args) == 2, "conditional BN eval probe must forward c_cond"
            eval_calls[0] += 1
        return orig_eval(mod, args, kwargs, rec)

    c21._eval_v21_probe_forward = _spy_eval  # type: ignore[assignment]
    try:
        x_r = torch.randn(4, 3, 8, 8, generator=g_sym)
        x_f = x_r + 0.02 * torch.randn(4, 3, 8, 8, generator=g_sym)
        c_b = torch.randn(4, 3, 8, 8, generator=g_sym)
        cond_bn_d.train()
        rm_before = cond_bn_d.bn.running_mean.clone()
        rv_before = cond_bn_d.bn.running_var.clone()
        nbt_before = int(cond_bn_d.bn.num_batches_tracked.item())
        cpu_rng_before = torch.get_rng_state()
        rec_cbn.observe_margin_and_scale(
            torch.full((4, 1), 0.3),
            torch.full((4, 1), -0.3),
            x_r,
            x_f,
            c_cond=c_b,
        )
        assert eval_calls[0] == 1
        assert torch.equal(cond_bn_d.bn.running_mean, rm_before)
        assert torch.equal(cond_bn_d.bn.running_var, rv_before)
        assert int(cond_bn_d.bn.num_batches_tracked.item()) == nbt_before
        assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    finally:
        c21._eval_v21_probe_forward = orig_eval  # type: ignore[assignment]


def test_small_b_etc_ring_activation_and_conditional_safety() -> None:
    """Gap 3B: B<6 ETC FIFO ring activates at N>=6, perturbs uncond D(x) with 0 RNG, and never corrupts D(x, c)."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    disc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 16), nn.SiLU(), nn.Linear(16, 1))
    init.deterministic_orthogonal_(disc, seed=0)
    rec = UnifiedV21StepRecord()
    c21._attach_unified_v21_critic_hook(disc, rec)
    rec.ema_push_res = 0.10
    rec.p_mem = 0.80

    # B >= 6 keeps _etc_ring strictly None (zero extra state on standard models)
    g = torch.Generator().manual_seed(505)
    x_b8 = torch.randn(8, 3, 8, 8, generator=g)
    rec.prepare_step_etc(x_b8)
    assert rec._etc_ring is None
    assert rec._etc_active is True

    # B = 2 builds ring: inactive at N=2,4; active at N>=6; perturbs D(x) with 0 RNG mutation
    rec2 = UnifiedV21StepRecord()
    c21._attach_unified_v21_critic_hook(disc, rec2)
    rec2.ema_push_res = 0.10
    rec2.p_mem = 0.80
    for step_i in range(1, 5):
        xb = torch.randn(2, 3, 8, 8, generator=g)
        rec2.prepare_step_etc(xb)
        assert rec2._etc_ring is not None
        assert int(rec2._etc_ring["data"].shape[0]) == 2 * step_i
        if step_i < 3:
            assert rec2._etc_active is False
        else:
            assert rec2._etc_active is True
            assert rec2._etc_eff_rho is not None and float(rec2._etc_eff_rho.item()) > 0.0

    # Ring stays capped at 64 (_ETC_RING_MAX_SAMPLES)
    for _ in range(40):
        rec2.prepare_step_etc(torch.randn(2, 3, 8, 8, generator=g))
    assert rec2._etc_ring is not None and int(rec2._etc_ring["data"].shape[0]) == 64
    assert rec2._etc_active is True

    x_probe = torch.randn(2, 3, 8, 8, generator=g)
    with torch.no_grad():
        y_clean = disc(x_probe).clone()
    cpu_rng_b = torch.get_rng_state()
    py_rng_b = random.getstate()
    y_etc = disc(x_probe)
    assert not torch.allclose(y_etc, y_clean), "B=2 ETC must perturb unconditioned D(x) training logits"
    assert torch.equal(cpu_rng_b, torch.get_rng_state())
    assert py_rng_b == random.getstate()

    # Multi-arg conditional critic D(x, c) must NEVER be perturbed by x-only ETC
    class _CondCritic2Arg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(3 * 8 * 8 + 4, 1)

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.fc(torch.cat((x.flatten(1), c), dim=1))

    cd = _CondCritic2Arg()
    init.deterministic_orthogonal_(cd, seed=1)
    c21._attach_unified_v21_critic_hook(cd, rec2)
    c_probe = torch.randn(2, 4, generator=g)
    with torch.no_grad():
        yc_clean = cd(x_probe, c_probe).clone()
    yc_train = cd(x_probe, c_probe)
    assert torch.equal(yc_train, yc_clean), "x-only ETC must never perturb multi-arg conditional D(x, c)"

    # elem_dim > 16384 skips ring allocation cleanly
    rec_huge = UnifiedV21StepRecord()
    rec_huge.ema_push_res = 0.10
    rec_huge.p_mem = 0.80
    rec_huge.prepare_step_etc(torch.randn(2, 3, 96, 96, generator=g))
    assert rec_huge._etc_ring is None
    assert rec_huge._etc_active is False


def test_obs_metric_small_b_contrast_fix_and_ring_guards() -> None:
    """Gap 3C: compute_spatial_contrast_confidence returns 0.0 for b_n<4; contrast ring accumulates cleanly & obeys guards."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    g = torch.Generator().manual_seed(606)
    for b_n in (1, 2, 3):
        val = compute_spatial_contrast_confidence(torch.randn(b_n, 192, generator=g))
        assert val == 0.0, f"b_n={b_n} must return 0.0, got {val}"

    # B >= 8 returns untouched tensor and leaves _contrast_ring=None
    rec = UnifiedV21StepRecord()
    feat8 = torch.randn(8, 192, generator=g)
    out8 = rec.observe_spatial_contrast_features(feat8)
    assert out8 is feat8
    assert rec._contrast_ring is None

    # B = 2 accumulates up to 16 rows and stays low-contrast (< 0.05) on continuous RGB32
    from particlegan._unified_v21.charts import project_transport_features

    disc = nn.Sequential(nn.Flatten(), nn.Linear(3072, 1))
    c21._attach_unified_v21_critic_hook(disc, rec)
    disc.train()
    for step in range(10):
        imgs = sample_continuous_rgb32(2, g)
        feat = project_transport_features(imgs, max_spatial=8)
        acc = rec.observe_spatial_contrast_features(feat)
        expected_n = min(16, 2 * (step + 1))
        assert int(acc.shape[0]) == expected_n
        k_val = compute_spatial_contrast_confidence(acc)
        assert k_val < 0.05, f"step={step} B=2 continuous RGB32 falsely triggered high contrast: {k_val}"

    # Mutation guards: _in_probe, _in_protected_probe, _in_penalty, and critic.eval() must NOT mutate ring,
    # AND must return the cached multi-sample ring (read-only) so critic_g_step_mode(D) during g_loss stays accurate.
    snap = rec._contrast_ring["data"].clone()  # type: ignore[index]
    probe_feat = torch.ones(2, int(snap.shape[1])) * 99.0
    for flag in ("_in_probe", "_in_protected_probe", "_in_penalty"):
        setattr(rec, flag, True)
        ret = rec.observe_spatial_contrast_features(probe_feat)
        setattr(rec, flag, False)
        assert torch.equal(ret, snap), f"{flag} must return read-only cached ring when available"
        assert torch.equal(rec._contrast_ring["data"], snap), f"{flag} failed to block _contrast_ring mutation"
    disc.eval()
    ret_ev = rec.observe_spatial_contrast_features(probe_feat)
    assert torch.equal(ret_ev, snap), "critic.eval() must return read-only cached ring"
    assert torch.equal(rec._contrast_ring["data"], snap), "critic.eval() failed to block _contrast_ring mutation"

    # Live g_loss inside critic_g_step_mode(D) at B=2 on a genuinely high-contrast bimodal spatial target:
    # must read the accumulated ring (kappa >= 0.5) instead of falling back to raw b_n=2 -> 0.0!
    from particlegan import critic_g_step_mode
    from particlegan._unified_v21.loss import UnifiedV21GANLoss

    rec_hc = UnifiedV21StepRecord()
    disc_hc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 1))
    c21._attach_unified_v21_critic_hook(disc_hc, rec_hc)
    disc_hc.train()
    for step in range(8):
        # High-contrast 2-cluster sprites (tight intra-cluster variance, large inter-cluster separation)
        signs = torch.tensor([1.0, -1.0]).view(2, 1, 1, 1)
        x_hc = signs + 0.01 * torch.randn(2, 3, 16, 16, generator=g)
        UnifiedV21GANLoss._cached_spatial_contrast(x_hc, max_spatial=8, record=rec_hc)
    hc_snap = rec_hc._contrast_ring["data"].clone()  # type: ignore[index]
    with critic_g_step_mode(disc_hc):
        fresh_g_real = torch.tensor([1.0, -1.0]).view(2, 1, 1, 1) + 0.01 * torch.randn(2, 3, 16, 16, generator=g)
        k_g_step = UnifiedV21GANLoss._cached_spatial_contrast(fresh_g_real, max_spatial=8, record=rec_hc)
    assert k_g_step > 0.50, f"g_loss under critic_g_step_mode lost accumulated contrast ring at B=2: {k_g_step}"
    assert torch.equal(rec_hc._contrast_ring["data"], hc_snap), "critic_g_step_mode must not mutate _contrast_ring"


def test_secant_cond_fiber_multi_arg_hook_adapter_and_critic_dom_gate() -> None:
    """Gap 5 & Gap 2 critic_dom_gate: cond multi-arg secant, delta_g_min==0, automatic hook-adapter capture, & zero overhead."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Multi-arg conditional G(z, c) consumes secant probes on is_cond_fiber=True & contracts stiff gain
    class _StiffCondG2Arg(nn.Module):
        def __init__(self, gamma: float = 22.0) -> None:
            super().__init__()
            self.gamma = gamma
            self.fc1 = nn.Linear(6, 32)
            self.fc2 = nn.Linear(32, 2)

        def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.nn.functional.silu(self.fc1(torch.cat((z, c), dim=-1)))) * self.gamma

    class _CondD2Arg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat((x, c), dim=-1))

    g_mod = _StiffCondG2Arg(gamma=22.0)
    d_mod = _CondD2Arg()
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_mod, seed=0)
    init.deterministic_orthogonal_(d_mod, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )
    opt_g, opt_d = recipe.make_optimizers(g_mod, d_mod, prior)
    loss_fn = recipe.make_loss()
    bind_formulation_records(opt_d, opt_g, loss_fn)
    assert getattr(g_mod, "_unified_v21_allow_multi_input", False) is True

    rng = torch.Generator().manual_seed(707)
    for _ in range(25):
        c = torch.randn(32, 2, generator=rng)
        x_r = c + 0.2 * torch.randn(32, 2, generator=rng)
        z = torch.randn(32, 4, generator=rng)
        opt_d.zero_grad()
        with torch.no_grad():
            x_fd = g_mod(z, c)
        dl = loss_fn.d_loss(d_mod(x_r, c), d_mod(x_fd, c))
        dl.backward()
        opt_d.step()

        opt_g.zero_grad()
        x_fg = g_mod(z, c)
        # Root forward hook must keep leaf fallback empty on standard direct-called models
        assert len(opt_d.record._g_submod_probes) == 0
        gl = loss_fn.g_loss(d_mod(x_fg, c), d_mod(x_r, c).detach())
        constraint_geometry_backward(gl, opt_g, (gl,))
        opt_g.step()

    assert opt_d.record.t1c_cond_initialized is True
    assert opt_g.probe_consumptions == 25
    assert float(opt_g._ema_func_gain) < 0.60

    # 2. Small-edit conditional residual adapter must NEVER be amplified (delta_g_min==0, alpha<=1.0)
    class _SmallEditCondG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(6, 2)
            with torch.no_grad():
                self.fc.weight.mul_(0.001)
                self.fc.bias.zero_()

        def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return c + 0.001 * self.fc(torch.cat((z, c), dim=-1))

    g_sm = _SmallEditCondG()
    d_sm = _CondD2Arg()
    prior_sm = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(d_sm, seed=3)
    opt_gs, opt_ds = recipe.make_optimizers(g_sm, d_sm, prior_sm)
    loss_sm = recipe.make_loss()
    bind_formulation_records(opt_ds, opt_gs, loss_sm)
    opt_ds.record.t1c_cond_initialized = True
    opt_ds.record.ema_push_res = 0.80  # Would trigger delta_g_min wakeup on unconditioned models!
    c_sm = torch.randn(16, 2, generator=rng)
    z_sm = torch.randn(16, 4, generator=rng)
    opt_gs.zero_grad()
    x_sm = g_sm(z_sm, c_sm)
    gl_sm = loss_sm.g_loss(d_sm(x_sm, c_sm), d_sm(c_sm, c_sm).detach())
    constraint_geometry_backward(gl_sm, opt_gs, (gl_sm,))
    opt_gs.step()
    assert opt_gs.probe_consumptions == 1
    assert opt_gs.last_step_gain <= 1.0 + 1e-12, f"cond fiber amplified small edit: gain={opt_gs.last_step_gain}"

    # 3. Hook-injected frozen-backbone adapter (adapter.forward() NEVER called): automatic leaf secant probe
    class _FrozenBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(4, 16)
            self.out_proj = nn.Linear(16, 2)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.base(z)) * 40.0

    class _BypassedAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 32)
            self.fc2 = nn.Linear(32, 16)

        def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.nn.functional.silu(self.fc1(h)))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            raise AssertionError("bypassed adapter.forward() must not be called")

    bb = _FrozenBB()
    ad = _BypassedAdapter()
    disc_h = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
    prior_h = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(bb, seed=10)
    for p in bb.parameters():
        p.requires_grad_(False)
    init.deterministic_orthogonal_(ad, seed=11)
    init.deterministic_orthogonal_(disc_h, seed=12)
    init.deterministic_orthogonal_(prior_h, seed=13)
    bb.base.register_forward_hook(lambda _m, _in, out: out + ad.compute_delta(out))

    opt_gh, opt_dh = recipe.make_optimizers(ad, disc_h, prior_h)
    loss_h = recipe.make_loss()
    bind_formulation_records(opt_dh, opt_gh, loss_h)

    for _ in range(30):
        xr = torch.randn(32, 2, generator=rng)
        z = torch.randn(32, 4, generator=rng)
        opt_dh.zero_grad()
        with torch.no_grad():
            xfd = bb(z)
        loss_h.d_loss(disc_h(xr), disc_h(xfd)).backward()
        opt_dh.step()

        opt_gh.zero_grad()
        xfg = bb(z)
        assert len(opt_dh.record._g_submod_probes) == 2
        gl_h = loss_h.g_loss(disc_h(xfg), disc_h(xr).detach())
        constraint_geometry_backward(gl_h, opt_gh, (gl_h,))
        assert opt_dh.record._g_xfake_grad_box is not None and opt_dh.record._g_xfake_grad_box[0] is not None
        opt_gh.step()
        # Transient captures must be completely cleared after opt_g.step()
        assert opt_dh.record._g_root_in_flight is False
        assert len(opt_dh.record._g_submod_probes) == 0
        assert opt_dh.record._g_xfake_grad_box is None
        assert opt_dh.record._g_xfake_meta is None

    assert opt_gh.probe_consumptions == 30
    assert float(opt_gh._ema_func_gain) < 0.70

    # 4. Wide conditional Conv2d critic activates critic_dom_gate when memorizing (p_mem>0.25) and stays 0 when p_mem==0
    wide_d = nn.Sequential(
        nn.Conv2d(3, 128, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(128, 128, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1),
    )
    init.deterministic_orthogonal_(wide_d, seed=20)
    dummy_g = nn.Linear(4, 2)
    _, opt_dw_mem = recipe.make_optimizers(dummy_g, wide_d, prior_h)
    wide_d_stream = copy.deepcopy(wide_d)
    _, opt_dw_str = recipe.make_optimizers(copy.deepcopy(dummy_g), wide_d_stream, prior_h)
    for opt_cur, pm in ((opt_dw_mem, 0.85), (opt_dw_str, 0.0)):
        opt_cur.record.t1c_cond_initialized = True
        opt_cur.record.margin_initialized = True
        opt_cur.record.ema_margin = 0.45
        opt_cur.record.ema_push_res = 0.10
        opt_cur.record.p_mem = pm
    x_img = torch.randn(4, 3, 8, 8, generator=rng)
    w_before = wide_d[2].weight.detach().clone()
    opt_dw_mem.zero_grad()
    wide_d(x_img).mean().backward()
    opt_dw_mem.step()
    opt_dw_str.zero_grad()
    wide_d_stream(x_img).mean().backward()
    opt_dw_str.step()
    disp_mem = float((wide_d[2].weight - w_before).norm().item())
    disp_str = float((wide_d_stream[2].weight - w_before).norm().item())
    assert disp_mem < disp_str * 0.90, (
        f"critic_dom_gate did not damp memorizing cond wide spatial critic: {disp_mem:.4e} vs {disp_str:.4e}"
    )


def test_checkpoint_schema_strict_rejection_and_fresh_process_continuation() -> None:
    """Strict rejection of pre-Phase-3/malformed packets + exact fresh-object & fresh-process continuation across boundaries."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    rec = UnifiedV21StepRecord()
    with pytest.raises(ValueError):
        rec.load_state_dict(UnifiedV20StepRecord().state_dict())
    valid = rec.state_dict()
    pkt = valid["unified_v21"]
    for key in ("ema_push_sq", "ema_var_gap", "etc_ring", "contrast_ring", "ema_batch_size"):
        assert key in pkt, f"missing new checkpoint key {key}"
        pre_phase3 = copy.deepcopy(valid)
        del pre_phase3["unified_v21"][key]
        with pytest.raises(ValueError):
            rec.load_state_dict(pre_phase3)

    bad_cases: list[tuple[str, Any]] = [
        ("ema_push_sq", -5.0),
        ("ema_push_sq", 101.0),
        ("ema_push_sq", float("nan")),
        ("ema_push_sq", True),
        ("ema_var_gap", -5.0),
        ("ema_var_gap", 101.0),
        ("ema_var_gap", float("inf")),
        ("ema_var_gap", False),
        ("ema_batch_size", -1.0),
        ("ema_batch_size", float("nan")),
        ("ema_batch_size", float("inf")),
        ("ema_batch_size", True),
        ("etc_ring", {"shape": (3, 4, 4)}),
        ("etc_ring", {"shape": (3, 4, 4), "data": torch.zeros(65, 3, 4, 4)}),
        ("etc_ring", {"shape": (3, 4, 4), "data": torch.zeros(2, 3, 4, 5)}),
        ("etc_ring", {"shape": (3, 4, 4), "data": torch.full((2, 3, 4, 4), float("nan"))}),
        ("etc_ring", {"shape": (3, 4, 4), "data": torch.zeros(2, 3, 4, 4, dtype=torch.int32)}),
        ("contrast_ring", {"dim": 8}),
        ("contrast_ring", {"dim": 8, "data": torch.zeros(17, 8)}),
        ("contrast_ring", {"dim": 8, "data": torch.zeros(4, 9)}),
        ("contrast_ring", {"dim": 8, "data": torch.full((4, 8), float("inf"))}),
        ("contrast_ring", {"dim": 8, "data": torch.zeros(4, 8, dtype=torch.float16)}),
    ]
    for bad_key, bad_val in bad_cases:
        tampered = copy.deepcopy(valid)
        tampered["unified_v21"][bad_key] = bad_val
        with pytest.raises(ValueError):
            rec.load_state_dict(tampered)

    # Fresh-object & fresh-process continuation across:
    #   (A) B=2 small-batch spatial trainer crossing etc_ring N=4 -> N>=6 and contrast_ring N=4 -> N>=8
    #   (B) Hook-injected frozen-backbone adapter crossing secant contraction boundary
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        batches_a = tmp / "batches_a.pt"
        ckpt_a = tmp / "ckpt_a.pt"
        ref_a = tmp / "ref_a.pt"
        res_a = tmp / "res_a.pt"

        bg = torch.Generator().manual_seed(202699)
        img_batches = [torch.randn(2, 3, 16, 16, generator=bg) for _ in range(6)]
        torch.save(img_batches, batches_a)

        driver_a = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def mk(seed):
    g_m = nn.Sequential(
        nn.Linear(4, 16),
        nn.Unflatten(1, (1, 4, 4)),
        nn.ConvTranspose2d(1, 4, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.ConvTranspose2d(4, 3, 4, stride=2, padding=1),
    )
    d_m = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, stride=2, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    )
    pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(r, g_m, d_m, prior=pr, seed=seed)

bs = torch.load({str(batches_a)!r}, weights_only=True)
if sys.argv[1] == "ref":
    tr = mk(0)
    etc_seen = [0]
    tr.D.register_forward_hook(lambda _m, _i, _o: etc_seen.__setitem__(0, etc_seen[0] + int(bool(tr.opt_d.record._etc_active))))
    for i in range(2):
        tr.step(bs[i])
    rec = tr.opt_d.record
    rec.ema_push_res = 0.10
    rec.ema_margin = 0.45
    rec.margin_initialized = True
    rec.ema_rt = 0.55
    rec.p_mem = 0.80
    assert rec._etc_ring is not None and int(rec._etc_ring["data"].shape[0]) == 4
    assert rec._contrast_ring is not None and int(rec._contrast_ring["data"].shape[0]) == 4
    assert etc_seen[0] == 0
    torch.save(tr.state_dict(), {str(ckpt_a)!r})
    for i in range(2, 6):
        tr.step(bs[i])
    assert tr.opt_d.record._etc_ring is not None and int(tr.opt_d.record._etc_ring["data"].shape[0]) == 12
    assert tr.opt_d.record._contrast_ring is not None and int(tr.opt_d.record._contrast_ring["data"].shape[0]) == 12
    assert etc_seen[0] > 0, "small-B ETC did not activate after crossing N>=6"
    torch.save(
        {{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
          "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}},
        {str(ref_a)!r},
    )
else:
    tr = mk(99)
    tr.load_state_dict(torch.load({str(ckpt_a)!r}, weights_only=False))
    assert tr.opt_d.record._etc_ring is not None and int(tr.opt_d.record._etc_ring["data"].shape[0]) == 4
    assert tr.opt_d.record._contrast_ring is not None and int(tr.opt_d.record._contrast_ring["data"].shape[0]) == 4
    for i in range(2, 6):
        tr.step(bs[i])
    torch.save(
        {{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
          "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}},
        {str(res_a)!r},
    )
"""
        p1 = subprocess.run([sys.executable, "-c", driver_a, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"small-B ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver_a, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"small-B resume failed:\n{p2.stdout}\n{p2.stderr}"
        ra, rb = torch.load(ref_a, weights_only=False), torch.load(res_a, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"small_b_rings.{k}")

        # (B) Hook-injected adapter fresh-process continuation across secant contraction
        batches_b = tmp / "batches_b.pt"
        ckpt_b = tmp / "ckpt_b.pt"
        ref_b = tmp / "ref_b.pt"
        res_b = tmp / "res_b.pt"
        hook_data = [(torch.randn(16, 2, generator=bg), torch.randn(16, 4, generator=bg)) for _ in range(24)]
        torch.save(hook_data, batches_b)

        driver_b = f"""
import sys, torch
from torch import nn
from particlegan import MoGParticlePrior, bind_formulation_records, get_recipe, init
from particlegan.optim.constraint_geometry import constraint_geometry_backward

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

class BB(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(4, 16)
        self.out_proj = nn.Linear(16, 2)
    def forward(self, z):
        return self.out_proj(self.base(z)) * 40.0

class AD(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 16)
    def compute_delta(self, h):
        return self.fc2(torch.nn.functional.silu(self.fc1(h)))

def mk(seed):
    bb, ad = BB(), AD()
    d_m = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
    pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(bb, seed=10)
    for p in bb.parameters():
        p.requires_grad_(False)
    init.deterministic_orthogonal_(ad, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    bb.base.register_forward_hook(lambda _m, _in, out: out + ad.compute_delta(out))
    r = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    og, od = r.make_optimizers(ad, d_m, pr)
    lf = r.make_loss()
    bind_formulation_records(od, og, lf)
    return bb, ad, d_m, pr, og, od, lf

def run_step(bb, d_m, og, od, lf, xr, z):
    od.zero_grad()
    with torch.no_grad():
        xfd = bb(z)
    lf.d_loss(d_m(xr), d_m(xfd)).backward()
    od.step()
    og.zero_grad()
    xfg = bb(z)
    gl = lf.g_loss(d_m(xfg), d_m(xr).detach())
    constraint_geometry_backward(gl, og, (gl,))
    og.step()

data = torch.load({str(batches_b)!r}, weights_only=True)
if sys.argv[1] == "ref":
    bb, ad, d_m, pr, og, od, lf = mk(0)
    for i in range(12):
        run_step(bb, d_m, og, od, lf, *data[i])
    assert og.probe_consumptions == 12
    torch.save({{"ad": ad.state_dict(), "d": d_m.state_dict(), "pr": pr.state_dict(),
                 "og": og.state_dict(), "od": od.state_dict()}}, {str(ckpt_b)!r})
    for i in range(12, 24):
        run_step(bb, d_m, og, od, lf, *data[i])
    assert og.probe_consumptions == 24 and float(og._ema_func_gain) < 0.85
    torch.save({{"ad": ad.state_dict(), "d": d_m.state_dict(), "pr": pr.state_dict(),
                 "og": og.state_dict(), "od": od.state_dict()}}, {str(ref_b)!r})
else:
    bb, ad, d_m, pr, og, od, lf = mk(99)
    ck = torch.load({str(ckpt_b)!r}, weights_only=False)
    ad.load_state_dict(ck["ad"])
    d_m.load_state_dict(ck["d"])
    pr.load_state_dict(ck["pr"])
    og.load_state_dict(ck["og"])
    od.load_state_dict(ck["od"])
    for i in range(12, 24):
        run_step(bb, d_m, og, od, lf, *data[i])
    torch.save({{"ad": ad.state_dict(), "d": d_m.state_dict(), "pr": pr.state_dict(),
                 "og": og.state_dict(), "od": od.state_dict()}}, {str(res_b)!r})
"""
        p3 = subprocess.run([sys.executable, "-c", driver_b, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p3.returncode == 0, f"hook ref failed:\n{p3.stdout}\n{p3.stderr}"
        p4 = subprocess.run([sys.executable, "-c", driver_b, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p4.returncode == 0, f"hook resume failed:\n{p4.stdout}\n{p4.stderr}"
        rha, rhb = torch.load(ref_b, weights_only=False), torch.load(res_b, weights_only=False)
        for k in ("ad", "d", "pr", "og", "od"):
            _assert_state_equal(rha[k], rhb[k], f"hook_adapter.{k}")

    # Fresh-object deepcopy preserves rings and unbiased EMAs identically
    rec_cp = UnifiedV21StepRecord()
    rec_cp.ema_push_res = 0.15
    rec_cp.ema_push_sq = -0.02
    rec_cp.ema_var_gap = 0.08
    rec_cp.ema_batch_size = 4.0
    rec_cp.observe_spatial_contrast_features(torch.randn(2, 16, generator=bg))
    rec_cp.prepare_step_etc(torch.randn(2, 3, 4, 4, generator=bg))
    dup = copy.deepcopy(rec_cp)
    _assert_state_equal(rec_cp.state_dict(), dup.state_dict(), "deepcopy")


def test_hook_adapter_secant_replay_under_bf16_autocast() -> None:
    """Gap 5.3 under BF16 autocast: leaf-submodule capture & replay must stay dtype-safe and contract stiff gain."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    class _FrozenBB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(4, 16)
            self.out_proj = nn.Linear(16, 2)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.base(z)) * 40.0

    class _BypassedAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 32)
            self.fc2 = nn.Linear(32, 16)

        def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.nn.functional.silu(self.fc1(h)))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            raise AssertionError("bypassed adapter.forward() must not be called")

    bb = _FrozenBB()
    ad = _BypassedAdapter()
    disc_h = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
    prior_h = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(bb, seed=30)
    for p in bb.parameters():
        p.requires_grad_(False)
    init.deterministic_orthogonal_(ad, seed=31)
    init.deterministic_orthogonal_(disc_h, seed=32)
    init.deterministic_orthogonal_(prior_h, seed=33)
    bb.base.register_forward_hook(lambda _m, _in, out: out + ad.compute_delta(out))

    recipe = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )
    opt_g, opt_d = recipe.make_optimizers(ad, disc_h, prior_h)
    loss_fn = recipe.make_loss()
    bind_formulation_records(opt_d, opt_g, loss_fn)

    rng = torch.Generator().manual_seed(808)
    for _ in range(25):
        xr = torch.randn(32, 2, generator=rng)
        z = torch.randn(32, 4, generator=rng)
        opt_d.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.no_grad():
                xfd = bb(z)
            dl = loss_fn.d_loss(disc_h(xr), disc_h(xfd))
        dl.backward()
        opt_d.step()

        opt_g.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            xfg = bb(z)
            assert len(opt_d.record._g_submod_probes) == 2
            # Captured leaf inputs must match FP32 parameter dtype so replay outside autocast never hits BFloat16/Float mismatch
            for entry in opt_d.record._g_submod_probes:
                assert entry[1].dtype == torch.float32
                assert entry[2].dtype == torch.float32
            gl = loss_fn.g_loss(disc_h(xfg), disc_h(xr).detach())
        constraint_geometry_backward(gl, opt_g, (gl,))
        opt_g.step()

    assert opt_g.probe_consumptions == 25
    assert float(opt_g._ema_func_gain) < 0.85


def test_phase31_dim_gt_4096_observe_scale_and_checkpoint_continuation() -> None:
    """Blocker 1: dim>4096 (48x48x3, dim=6912) must update ema_data_scale & ema_push_res via penalty fallback + ckpt parity."""
    from particlegan import GANTrainer

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    def _make_48_trainer(seed: int = 0) -> GANTrainer:
        g_m = nn.Sequential(
            nn.Linear(4, 3 * 12 * 12),
            nn.Unflatten(1, (3, 12, 12)),
            nn.ConvTranspose2d(3, 3, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(3, 3, 4, stride=2, padding=1),
        )
        d_m = nn.Sequential(
            nn.Conv2d(3, 8, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 8, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        )
        pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
        init.deterministic_orthogonal_(g_m, seed=seed)
        init.deterministic_orthogonal_(d_m, seed=seed + 1)
        init.deterministic_orthogonal_(pr, seed=seed + 2)
        recipe = get_recipe("unified_v21").replace(
            z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
        )
        return GANTrainer(recipe, g_m, d_m, prior=pr, seed=seed)

    rng = torch.Generator().manual_seed(3101)
    for b_sz in (2, 16):
        tr = _make_48_trainer(seed=0)
        for _ in range(3):
            x_real = torch.randn(b_sz, 3, 48, 48, generator=rng) * 0.5
            tr.step(x_real)
        rec = tr.opt_d.record
        expected_rms = float(x_real.reshape(b_sz, -1).square().sum(dim=-1).mean().sqrt().item())
        assert rec.ema_data_scale != 1.0 and abs(rec.ema_data_scale - expected_rms) / expected_rms < 0.25
        assert rec.ema_push_res != 1.0 and math.isfinite(rec.ema_push_res) and rec.ema_push_res > 0.25
        assert rec._step_scale_observed is False  # Cleared cleanly after each step

    # Exact fresh-process checkpoint continuation on 48x48x3 (dim=6912 > 4096)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp, cp, rp, sp = tmp / "b48.pt", tmp / "c48.pt", tmp / "r48.pt", tmp / "s48.pt"
        bs = [torch.randn(2, 3, 48, 48, generator=rng) * 0.5 for _ in range(4)]
        torch.save(bs, bp)
        driver = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def mk(seed):
    g_m = nn.Sequential(
        nn.Linear(4, 3 * 12 * 12),
        nn.Unflatten(1, (3, 12, 12)),
        nn.ConvTranspose2d(3, 3, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.ConvTranspose2d(3, 3, 4, stride=2, padding=1),
    )
    d_m = nn.Sequential(
        nn.Conv2d(3, 8, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(8, 8, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 1),
    )
    pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(r, g_m, d_m, prior=pr, seed=seed)

bs = torch.load({str(bp)!r}, weights_only=True)
if sys.argv[1] == "ref":
    tr = mk(0)
    for i in range(2):
        tr.step(bs[i])
    assert tr.opt_d.record.ema_data_scale > 10.0
    torch.save(tr.state_dict(), {str(cp)!r})
    for i in range(2, 4):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(rp)!r})
else:
    tr = mk(99)
    tr.load_state_dict(torch.load({str(cp)!r}, weights_only=False))
    for i in range(2, 4):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(sp)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"48x48 ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"48x48 resume failed:\n{p2.stdout}\n{p2.stderr}"
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"rgb48.{k}")


def test_phase31_last_observe_scale_key_index5_and_single_call_per_gantrainer_step() -> None:
    """Blocker 2: _last_observe_scale_key[5] must stay bool(xf is not None) so prior.py runs observe_scale once/step."""
    from particlegan import GANTrainer

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    g_m = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2))
    d_m = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
    pr = MoGParticlePrior(num_particles=32, z_dim=2, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=0)
    init.deterministic_orthogonal_(d_m, seed=1)
    init.deterministic_orthogonal_(pr, seed=2)
    recipe = get_recipe("unified_v21").replace(
        z_dim=2, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=50
    )
    tr = GANTrainer(recipe, g_m, d_m, prior=pr, seed=0)
    rec = tr.opt_d.record

    scale_updates: list[int] = [0]
    orig_observe_scale = rec.observe_scale

    def _counting_observe_scale(x_real: torch.Tensor, x_fake: Any = None, *, c_cond: Any = None) -> None:
        was_obs = bool(getattr(rec, "_step_scale_observed", False))
        orig_observe_scale(x_real, x_fake, c_cond=c_cond)
        if not was_obs and bool(getattr(rec, "_step_scale_observed", False)):
            scale_updates[0] += 1

    rec.observe_scale = _counting_observe_scale  # type: ignore[method-assign]
    rng = torch.Generator().manual_seed(3102)
    for step_i in range(1, 7):
        tr.step(torch.randn(64, 2, generator=rng))
        lk = rec._last_observe_scale_key
        assert lk is not None and len(lk) == 8
        assert lk[5] is True, f"step {step_i}: _last_observe_scale_key[5] must be True, got {lk[5]!r}"
        assert scale_updates[0] == step_i, f"step {step_i}: expected 1 observe_scale/step, got {scale_updates[0]}"

    # Also verify penalty()'s mid-step clear_transient_captures() does NOT wipe _step_scale_observed
    # and overwrite a carrier-aware observe_scale(x_r, x_f, c_cond=c) with a c_cond=None fallback!
    rec_c = UnifiedV21StepRecord()
    c_car = torch.randn(8, 3, 8, 8, generator=rng)
    xr_car = c_car + 0.05 * torch.randn(8, 3, 8, 8, generator=rng)
    rec_c.observe_scale(xr_car, c_car.clone(), c_cond=c_car)
    pr_carrier = rec_c.ema_push_res
    assert pr_carrier > 0.45 and rec_c._step_scale_observed is True
    rec_c.clear_transient_captures()
    assert rec_c._step_scale_observed is True, "clear_transient_captures() must not wipe _step_scale_observed mid-step"
    rec_c.record_step(tr.opt_d)
    assert rec_c._step_scale_observed is False, "record_step() must reset _step_scale_observed for the next step"


def test_phase31_cond_fiber_p_mem_guard_and_contrast_ring_dedup() -> None:
    """Polish 3 & 4: unconverged t1c_cond_ema blocks false p_mem=1.0; finite-pool duplicate rows never blip t1c_ot."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # Polish 3 (Phase 3.2): 0.30*cema knee in [0.57, 0.73] — unconverged exp7 (cema=0.78 -> 0.234 > 0.22)
    # blocks/unwinds p_mem, while 2C at s=200 (cema=0.52 -> 0.156 < 0.17) permits full ADA activation.
    rec_unconv = UnifiedV21StepRecord()
    rec_unconv.t1c_cond_initialized = True
    rec_unconv.t1c_cond_ema = 0.78
    rec_unconv.ema_push_res = 0.08
    rec_unconv.margin_initialized = True
    rec_unconv.ema_margin = 0.40
    rec_unconv.p_mem = 0.50  # Must unwind toward 0.0 while conditionally unconverged
    rl = torch.full((16, 1), 0.5)
    fl = torch.full((16, 1), -0.5)
    for _ in range(40):
        rec_unconv.observe_margin_and_scale(rl, fl)
    assert rec_unconv.p_mem < 0.40, f"unconverged cond fiber failed to unwind p_mem: {rec_unconv.p_mem}"

    rec_zero = UnifiedV21StepRecord()
    rec_zero.t1c_cond_initialized = True
    rec_zero.t1c_cond_ema = 0.78
    rec_zero.ema_push_res = 0.08
    for _ in range(40):
        rec_zero.observe_margin_and_scale(rl, fl)
    assert rec_zero.p_mem == 0.0, f"unconverged cond fiber falsely raised p_mem: {rec_zero.p_mem}"

    # 2C-regime conditional fiber (t1c_cond_ema=0.52 -> 0.30*cema=0.156 < 0.17) allows genuine memorization p_mem > 0.40
    rec_conv = UnifiedV21StepRecord()
    rec_conv.t1c_cond_initialized = True
    rec_conv.t1c_cond_ema = 0.52
    rec_conv.ema_push_res = 0.08
    for _ in range(40):
        rec_conv.observe_margin_and_scale(rl, fl)
    assert rec_conv.p_mem > 0.40, f"2C-regime cond fiber failed to raise p_mem: {rec_conv.p_mem}"

    # Polish 4: finite-pool N=20 continuous RGB32 repeats at B=2 & B=4 never produce d_nn==0 or t1c_ot blips
    from particlegan._unified_v21.charts import project_transport_features

    rng = torch.Generator().manual_seed(3104)
    pool_imgs = sample_continuous_rgb32(20, rng)
    pool_feats = project_transport_features(pool_imgs, max_spatial=8)
    for b_sz in (2, 4):
        rec_dup = UnifiedV21StepRecord()
        for step in range(80):
            idx = torch.randint(0, 20, (b_sz,), generator=rng)
            # Inject explicit intra-batch duplicate on every 5th step
            if step % 5 == 0 and b_sz >= 2:
                idx[1] = idx[0]
            acc = rec_dup.observe_spatial_contrast_features(pool_feats[idx])
            if int(acc.shape[0]) >= 2:
                d_mat = torch.cdist(acc, acc, p=2.0)
                d_mat.fill_diagonal_(float("inf"))
                assert float(d_mat.min().item()) > 1e-4, f"duplicate row leaked into _contrast_ring at step {step}"
            k_val = compute_spatial_contrast_confidence(acc)
            assert k_val < 0.05, f"B={b_sz} finite-pool repeat caused spurious contrast spike: {k_val}"

    # Scale-invariance of deduplication at 1e-5 scale: distinct scaled rows are preserved, exact repeats are dropped
    rec_tiny = UnifiedV21StepRecord()
    tiny_feats = pool_feats[:6] * 1e-5
    out_t1 = rec_tiny.observe_spatial_contrast_features(tiny_feats[:2])
    assert int(out_t1.shape[0]) == 2
    out_t2 = rec_tiny.observe_spatial_contrast_features(torch.stack((tiny_feats[0], tiny_feats[2]), dim=0))
    assert int(out_t2.shape[0]) == 3


def test_fresh_process_import_order_does_not_mutate_nn_defaults() -> None:
    """Importing unified_v21 must never replace shared torch.nn classes or change constructor defaults."""
    code = """
import inspect, torch
from torch import nn
lin_before = nn.Linear
sig_before = inspect.signature(nn.Linear.__init__)
import particlegan
from particlegan._unified_v21 import critic, obs_metric, optimizer, penalty
assert nn.Linear is lin_before
assert inspect.signature(nn.Linear.__init__) == sig_before
assert particlegan.DEFAULT_RECIPE == "unified_v20"
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"import-order check failed:\n{proc.stdout}\n{proc.stderr}"


def test_stage_b_cond_critic_dom_head_stage2_r1_and_d_couple_f() -> None:
    """Stage B Exp 2: non-spatial head/cond_proj damping, conditional no-ETC Stage-2 R1 boost, and d_couple_f gate."""
    from particlegan._unified_v21.optimizer import _compute_d_couple_f

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. critic_dom_gate damps BOTH Conv2d AND non-spatial head/cond_proj when is_cond_fiber=True & p_mem>0.25,
    #    while keeping unconditioned (is_cond_fiber=False) head/Conv2d bit-exact identical to unified_v20!
    class _WideCondSpatialD(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, 128, 3, padding=1)
            self.c2 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.head = nn.Linear(128, 1)
            self.cond_proj = nn.Linear(4, 128, bias=False)

        def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
            h = torch.nn.functional.silu(self.c2(torch.nn.functional.silu(self.c1(x)))).mean(dim=(-2, -1))
            out = self.head(h)
            if c is not None:
                out = out + (h * self.cond_proj(c)).sum(dim=1, keepdim=True)
            return out

    rng = torch.Generator().manual_seed(4201)
    x_img = torch.randn(4, 3, 8, 8, generator=rng)
    c_vec = torch.randn(4, 4, generator=rng)
    prior_h = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(prior_h, seed=21)
    r21 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )
    r20 = get_recipe("unified_v20").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )

    d_base = _WideCondSpatialD()
    init.deterministic_orthogonal_(d_base, seed=22)
    dummy_g = nn.Linear(4, 2)

    d_cmem = copy.deepcopy(d_base)
    d_cstr = copy.deepcopy(d_base)
    _, opt_cmem = r21.make_optimizers(copy.deepcopy(dummy_g), d_cmem, copy.deepcopy(prior_h))
    _, opt_cstr = r21.make_optimizers(copy.deepcopy(dummy_g), d_cstr, copy.deepcopy(prior_h))
    for opt_c, pm in ((opt_cmem, 0.85), (opt_cstr, 0.0)):
        opt_c.record.t1c_cond_initialized = True
        opt_c.record.margin_initialized = True
        opt_c.record.ema_margin = 0.45
        opt_c.record.ema_push_res = 0.10
        opt_c.record.p_mem = pm
        opt_c.record.ema_batch_size = 64.0
    for d_m, opt_c in ((d_cmem, opt_cmem), (d_cstr, opt_cstr)):
        opt_c.zero_grad()
        d_m(x_img, c_vec).mean().backward()
        opt_c.step()

    head_disp_mem = float((d_cmem.head.weight - d_base.head.weight).norm().item())
    head_disp_str = float((d_cstr.head.weight - d_base.head.weight).norm().item())
    proj_disp_mem = float((d_cmem.cond_proj.weight - d_base.cond_proj.weight).norm().item())
    proj_disp_str = float((d_cstr.cond_proj.weight - d_base.cond_proj.weight).norm().item())
    assert head_disp_mem < head_disp_str * 0.90, (
        f"critic_dom_head_mult failed to damp linear head: {head_disp_mem:.4e} vs {head_disp_str:.4e}"
    )
    assert proj_disp_mem < proj_disp_str * 0.90, (
        f"critic_dom_head_mult failed to damp cond_proj: {proj_disp_mem:.4e} vs {proj_disp_str:.4e}"
    )

    # Unconditioned wide spatial critic must stay 0.00e+00 identical to stock unified_v20
    d_u20 = copy.deepcopy(d_base)
    d_u21 = copy.deepcopy(d_base)
    _, opt_u20 = r20.make_optimizers(copy.deepcopy(dummy_g), d_u20, copy.deepcopy(prior_h))
    _, opt_u21 = r21.make_optimizers(copy.deepcopy(dummy_g), d_u21, copy.deepcopy(prior_h))
    for opt_u in (opt_u20, opt_u21):
        opt_u.record.margin_initialized = True
        opt_u.record.ema_margin = 0.45
        opt_u.record.ema_push_res = 0.10
        opt_u.record.p_mem = 0.85
    opt_u21.record.ema_batch_size = 64.0
    for d_m, opt_u in ((d_u20, opt_u20), (d_u21, opt_u21)):
        opt_u.zero_grad()
        d_m(x_img, None).mean().backward()
        opt_u.step()
    for p20, p21 in zip(d_u20.parameters(), d_u21.parameters()):
        assert torch.equal(p20, p21), "unconditioned wide spatial critic drifted from unified_v20"

    # 2. Conditional Stage-2 R1 no-ETC 1.25x boost vs exact unconditioned parity with unified_v20
    def _eval_stage2_lam(recipe_obj: Any, *, is_cond: bool, etc_active: bool) -> torch.Tensor:
        d_tmp = _WideCondSpatialD()
        _, od_tmp = recipe_obj.make_optimizers(copy.deepcopy(dummy_g), d_tmp, copy.deepcopy(prior_h))
        pen_k = recipe_obj.make_critic_penalty(od_tmp)
        rec = od_tmp.record
        rec._critic_spatial_cap = 1.0
        rec.margin_initialized = True
        rec.grad_sq_initialized = True
        rec.ema_margin = 0.40
        rec.ema_push_res = 0.10
        rec.p_mem = 0.85
        rec.ema_grad_sq = 0.25
        rec._etc_active = etc_active
        kw: dict[str, Any] = dict(
            img_floor=0.05,
            coord_var=torch.tensor(0.35),
            has_batchnorm=False,
        )
        if recipe_obj.name == "unified_v21":
            kw["is_conditioned"] = is_cond
        return pen_k.regularizer._compute_zero_jensen_hill_lambda(torch.tensor(0.25), **kw)

    lam_u20 = _eval_stage2_lam(r20, is_cond=False, etc_active=False)
    lam_u21 = _eval_stage2_lam(r21, is_cond=False, etc_active=False)
    lam_c21 = _eval_stage2_lam(r21, is_cond=True, etc_active=False)
    lam_c21_etc = _eval_stage2_lam(r21, is_cond=True, etc_active=True)
    assert torch.equal(lam_u20, lam_u21), "unconditioned Stage-2 R1 lambda drifted from unified_v20"
    assert float(lam_c21.item()) > float(lam_u21.item()) * 1.10, (
        f"conditional no-ETC Stage-2 boost did not raise lam_eff: {float(lam_c21.item())} vs {float(lam_u21.item())}"
    )
    assert torch.equal(lam_c21_etc, lam_u21), "conditional Stage-2 boost must turn off when _etc_active is True"

    # 3. _compute_d_couple_f on-manifold upper gate: preserves stock uncond B>=16 while coupling cond/small-B
    rec_dc = UnifiedV21StepRecord()
    rec_dc.margin_initialized = True
    rec_dc.ema_margin = 1.60
    rec_dc.ema_push_res = 0.14
    f_stock = _compute_d_couple_f(rec_dc, 0.60, is_cond_fiber=False, is_small_b=False)
    f_cond = _compute_d_couple_f(rec_dc, 0.60, is_cond_fiber=True, is_small_b=False)
    f_small_b = _compute_d_couple_f(rec_dc, 0.60, is_cond_fiber=False, is_small_b=True)
    assert f_stock == 1.0, f"stock uncond B>=16 d_couple_f must stay 1.0 at m=1.6, got {f_stock}"
    assert f_cond < 0.70, f"cond on-manifold d_couple_f did not engage at m=1.6, pr=0.14: {f_cond}"
    assert f_small_b < 0.70, f"small-B on-manifold d_couple_f did not engage at m=1.6, pr=0.14: {f_small_b}"
    # Off-manifold (pr=0.50) must release back to 1.0
    rec_dc.ema_push_res = 0.50
    assert _compute_d_couple_f(rec_dc, 0.60, is_cond_fiber=True, is_small_b=True) == 1.0


def test_stage_b_small_b_etc_dedup_sb_m_pacing_and_fresh_continuation() -> None:
    """Stage B Exp 3: _etc_ring dedup, sb_m G direction EMA (fast/dense/slow + strict ckpt), D pacing, & B=4 continuation."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. _etc_ring scale-invariant deduplication: finite-pool repeats never trigger dup_2 > 0.05 ETC kill
    rng = torch.Generator().manual_seed(4301)
    pool = torch.randn(12, 3, 8, 8, generator=rng)
    rec_etc = UnifiedV21StepRecord()
    rec_etc.ema_push_res = 0.10
    rec_etc.p_mem = 0.85
    for step in range(40):
        idx = torch.randint(0, 12, (4,), generator=rng)
        if step % 3 == 0:
            idx[1] = idx[0]
        rec_etc.prepare_step_etc(pool[idx])
        assert rec_etc._etc_ring is not None
        buf = rec_etc._etc_ring["data"].float().flatten(1)
        if int(buf.shape[0]) >= 2:
            d_mat = torch.cdist(buf, buf, p=2.0)
            d_mat.fill_diagonal_(float("inf"))
            assert float(d_mat.min().item()) > 1e-4, f"duplicate row entered _etc_ring at step {step}"
        if int(buf.shape[0]) >= 6:
            assert rec_etc._etc_active is True, f"finite-pool repeats killed ETC at step {step}"

    # Scale-invariance of _etc_ring deduplication at 1e-5 scale
    rec_tiny = UnifiedV21StepRecord()
    rec_tiny.ema_push_res = 0.10
    rec_tiny.p_mem = 0.85
    tiny_pool = pool[:6] * 1e-5
    rec_tiny.prepare_step_etc(tiny_pool[:2])
    assert rec_tiny._etc_ring is not None and int(rec_tiny._etc_ring["data"].shape[0]) == 2
    rec_tiny.prepare_step_etc(torch.stack((tiny_pool[0], tiny_pool[2]), dim=0))
    assert int(rec_tiny._etc_ring["data"].shape[0]) == 3

    # 2. Small-B G unit-direction EMA sb_m: active for 0 < ema_batch_size < 16 on GN critics (where H1 is off)
    #    across fast/dense/slow paths, exact degree-0 scale invariance on extreme 1e-25 grads, zero allocation at B>=16.
    class _MixedG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)  # 2D weight (dense2d_ready) + 1D bias (fast_ready)
            self.conv = nn.Conv2d(2, 2, 3, padding=1)  # 4D weight (fast_ready)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.lin(z).view(-1, 2, 2, 2)
            return self.conv(h).flatten(1)

    r21 = get_recipe("unified_v21").replace(
        z_dim=8, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )
    prior_b = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)
    init.deterministic_orthogonal_(prior_b, seed=31)
    d_gn = nn.Sequential(
        nn.Conv2d(2, 16, 3, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    )
    init.deterministic_orthogonal_(d_gn, seed=32)
    d_dummy = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    init.deterministic_orthogonal_(d_dummy, seed=32)

    g_b2 = _MixedG()
    init.deterministic_orthogonal_(g_b2, seed=30)
    g_b4 = copy.deepcopy(g_b2)
    g_b64 = copy.deepcopy(g_b2)
    g_tiny = copy.deepcopy(g_b2)
    opt_g2, opt_d2 = r21.make_optimizers(g_b2, copy.deepcopy(d_gn), copy.deepcopy(prior_b))
    opt_g4, opt_d4 = r21.make_optimizers(g_b4, copy.deepcopy(d_gn), copy.deepcopy(prior_b))
    opt_g64, opt_d64 = r21.make_optimizers(g_b64, copy.deepcopy(d_gn), copy.deepcopy(prior_b))
    opt_gt, opt_dt = r21.make_optimizers(g_tiny, copy.deepcopy(d_gn), copy.deepcopy(prior_b))
    assert opt_g2._active_record() is opt_d2.record
    opt_d2.record.ema_batch_size = 2.0
    opt_d4.record.ema_batch_size = 4.0
    opt_d64.record.ema_batch_size = 64.0
    opt_dt.record.ema_batch_size = 2.0

    # Two steps with flipping gradient signs: B=2 sb_m smooths direction while B=4 and B=64 allocate 0 sb_m buffers
    for step_sign in (1.0, -0.5):
        g_in = torch.randn(4, 8, generator=rng)
        for g_m, opt_g, sc in (
            (g_b2, opt_g2, 1.0),
            (g_b4, opt_g4, 1.0),
            (g_b64, opt_g64, 1.0),
            (g_tiny, opt_gt, 1e-25),
        ):
            opt_g.zero_grad()
            loss = (g_m(g_in) * (step_sign * sc)).sum()
            constraint_geometry_backward(loss, opt_g, (loss,))
            opt_g.step()

    assert all("sb_m" in opt_g2.state[p] for p in g_b2.parameters()), "B=2 must allocate sb_m on all G params"
    assert all("sb_m" not in opt_g4.state[p] for p in g_b4.parameters()), "B=4 must allocate 0 sb_m buffers (C1b)"
    assert all("sb_m" not in opt_g64.state[p] for p in g_b64.parameters()), "B=64 must allocate 0 sb_m buffers"
    assert all("sb_m" in opt_gt.state[p] for p in g_tiny.parameters()), "slow _apply_param path must allocate sb_m"
    # Degree-0 scale invariance: 1e-25 scaled grads produce identical unit sb_m & identical parameter updates
    for p2, pt in zip(g_b2.parameters(), g_tiny.parameters()):
        assert torch.allclose(opt_g2.state[p2]["sb_m"], opt_gt.state[pt]["sb_m"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(p2, pt, rtol=1e-4, atol=1e-5)

    # Strict sb_m validation in validate_state_dict (reject wrong shape, wrong dtype, NaN/Inf)
    sd_ok = opt_g2.state_dict()
    p0_id = sd_ok["param_groups"][0]["params"][0]
    for bad_sbm in (
        torch.zeros(1, dtype=torch.float32),
        sd_ok["state"][p0_id]["sb_m"].to(dtype=torch.bfloat16),
        sd_ok["state"][p0_id]["sb_m"].to(dtype=torch.float16),
        torch.full_like(sd_ok["state"][p0_id]["sb_m"], float("nan")),
        torch.full_like(sd_ok["state"][p0_id]["sb_m"], float("inf")),
    ):
        bad_sd = copy.deepcopy(sd_ok)
        bad_sd["state"][p0_id]["sb_m"] = bad_sbm
        with pytest.raises(ValueError):
            opt_g2.validate_state_dict(bad_sd)

    # 3. Small-B on-manifold D margin brake: active when pr<0.35 & m>1.0 on uncond small-B, ZERO braking off-manifold (pr>=0.35),
    #    AND strictly inactive (0.00e+00) on non-spatial conditional MLPs (4A/4B) while remaining active on spatial Conv2d cond critics!
    for pr_val, expect_damped in ((0.12, True), (0.50, False)):
        d_s = copy.deepcopy(d_dummy)
        d_l = copy.deepcopy(d_dummy)
        _, od_s = r21.make_optimizers(copy.deepcopy(g_b4), d_s, copy.deepcopy(prior_b))
        _, od_l = r21.make_optimizers(copy.deepcopy(g_b4), d_l, copy.deepcopy(prior_b))
        for od, b_val in ((od_s, 4.0), (od_l, 64.0)):
            od.record.ema_batch_size = b_val
            od.record.margin_initialized = True
            od.record.ema_margin = 2.20
            od.record.ema_push_res = pr_val
        x_d = torch.randn(4, 8, generator=rng)
        w0 = d_s[0].weight.detach().clone()
        for d_m, od in ((d_s, od_s), (d_l, od_l)):
            od.zero_grad()
            d_m(x_d).mean().backward()
            od.step()
        disp_s = float((d_s[0].weight - w0).norm().item())
        disp_l = float((d_l[0].weight - w0).norm().item())
        if expect_damped:
            assert disp_s < disp_l * 0.55, f"small-B on-manifold D brake too weak: {disp_s:.4e} vs {disp_l:.4e}"
        else:
            assert math.isclose(disp_s, disp_l, rel_tol=1e-6, abs_tol=1e-7), (
                f"small-B D brake leaked off-manifold (pr={pr_val}): {disp_s:.4e} vs {disp_l:.4e}"
            )

    # Non-spatial conditional MLP (4A/4B) must NOT allocate sb_m or fire small-B D brake / cond d_couple_f upper gate,
    # keeping exact 1:1 G:D balance at B=2, B=4, and B=64 (while B3-4 applies 1:1 sqrt(0.5) SDE scaling on uncond B=2).
    g_cmlp = copy.deepcopy(g_b4)
    d_cmlp_b4 = copy.deepcopy(d_dummy)
    d_cmlp_b2 = copy.deepcopy(d_dummy)
    d_cmlp_b64 = copy.deepcopy(d_dummy)
    og_c2, od_c2 = r21.make_optimizers(g_cmlp, d_cmlp_b2, copy.deepcopy(prior_b))
    _, od_c4 = r21.make_optimizers(copy.deepcopy(g_b4), d_cmlp_b4, copy.deepcopy(prior_b))
    _, od_c64 = r21.make_optimizers(copy.deepcopy(g_b4), d_cmlp_b64, copy.deepcopy(prior_b))
    for od_c, b_val in ((od_c2, 2.0), (od_c4, 4.0), (od_c64, 64.0)):
        od_c.record.t1c_cond_initialized = True
        od_c.record.ema_batch_size = b_val
        od_c.record.margin_initialized = True
        od_c.record.ema_margin = 2.20
        od_c.record.ema_push_res = 0.12
        od_c.record._g_func_gain = 0.50
    x_cmlp = torch.randn(4, 8, generator=rng)
    for d_m, od_c in ((d_cmlp_b2, od_c2), (d_cmlp_b4, od_c4), (d_cmlp_b64, od_c64)):
        od_c.zero_grad()
        d_m(x_cmlp).mean().backward()
        od_c.step()
    for p2, p4, p64 in zip(d_cmlp_b2.parameters(), d_cmlp_b4.parameters(), d_cmlp_b64.parameters()):
        assert torch.equal(p2, p64), "non-spatial conditional MLP D drifted at B=2 vs B=64"
        assert torch.equal(p4, p64), "non-spatial conditional MLP D drifted at B=4 vs B=64"
    og_c2.zero_grad()
    loss_cmlp = g_cmlp(x_cmlp).sum()
    constraint_geometry_backward(loss_cmlp, og_c2, (loss_cmlp,))
    og_c2.step()
    assert all("sb_m" not in st for st in og_c2.state.values()), "sb_m leaked onto conditional fiber G"

    # 4. Fresh-process B=2 checkpoint continuation across sb_m + _etc_ring dedup + small-B D margin brake
    #    (and verify B=4 keeps 0 sb_m buffers while deduped _etc_ring activates).
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp, cp, rp, sp = tmp / "b2_pool.pt", tmp / "c2.pt", tmp / "r2.pt", tmp / "s2.pt"
        pool_b2 = torch.randn(8, 3, 16, 16, generator=rng)
        idx_seq = [
            torch.tensor([0, 1]),
            torch.tensor([1, 2]),  # overlaps with step 0
            torch.tensor([3, 4]),
            torch.tensor([5, 6]),  # reaches N=7 >= 6 in deduped ring
            torch.tensor([6, 7]),  # reaches N=8
            torch.tensor([0, 0]),  # intra-batch + ring repeat
            torch.tensor([2, 5]),
        ]
        torch.save({"pool": pool_b2, "idx": idx_seq}, bp)
        driver = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def mk(seed):
    g_m = nn.Sequential(
        nn.Linear(4, 16),
        nn.Unflatten(1, (1, 4, 4)),
        nn.ConvTranspose2d(1, 4, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.ConvTranspose2d(4, 3, 4, stride=2, padding=1),
    )
    d_m = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, stride=2, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    )
    pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(r, g_m, d_m, prior=pr, seed=seed)

payload = torch.load({str(bp)!r}, weights_only=True)
pool, idx_seq = payload["pool"], payload["idx"]
if sys.argv[1] == "ref":
    tr = mk(0)
    etc_seen = [0]
    tr.D.register_forward_hook(lambda _m, _i, _o: etc_seen.__setitem__(0, etc_seen[0] + int(bool(tr.opt_d.record._etc_active))))
    for i in range(3):
        tr.step(pool[idx_seq[i]])
    rec = tr.opt_d.record
    assert rec.ema_batch_size == 2.0
    assert all("sb_m" in tr.opt_g.state[p] for p in tr.G.parameters())
    assert rec._etc_ring is not None and int(rec._etc_ring["data"].shape[0]) == 5
    rec.ema_push_res = 0.12
    rec.ema_margin = 1.80
    rec.margin_initialized = True
    rec.p_mem = 0.80
    torch.save(tr.state_dict(), {str(cp)!r})
    for i in range(3, 7):
        tr.step(pool[idx_seq[i]])
    assert etc_seen[0] > 0, "deduped B=2 ETC ring did not activate"
    assert tr.opt_d.record._etc_ring is not None and int(tr.opt_d.record._etc_ring["data"].shape[0]) == 8
    torch.save(
        {{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
          "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}},
        {str(rp)!r},
    )
else:
    tr = mk(99)
    tr.load_state_dict(torch.load({str(cp)!r}, weights_only=False))
    assert tr.opt_d.record.ema_batch_size == 2.0
    assert all("sb_m" in tr.opt_g.state[p] for p in tr.G.parameters())
    for i in range(3, 7):
        tr.step(pool[idx_seq[i]])
    torch.save(
        {{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
          "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}},
        {str(sp)!r},
    )
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"B=2 ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"B=2 resume failed:\n{p2.stdout}\n{p2.stderr}"
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"small_b_stage_b.{k}")


def test_stage_b_leaf_secant_triangle_bound_and_b64_bit_exact_v20_parity() -> None:
    """Stage B Exp 5B triangle bound for K>1 leaf adapters + 0.00e+00 unified_v20 parity on B>=64 uncond controls."""
    from particlegan import GANTrainer

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. K=3 chained leaf-submodule hook-injected adapter contracts gain tightly via triangle perp_sum
    class _FrozenBB3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(4, 16)
            self.out_proj = nn.Linear(16, 2)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.base(z)) * 45.0

    class _DeepBypassedAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 24)
            self.fc2 = nn.Linear(24, 24)
            self.fc3 = nn.Linear(24, 16)

        def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc3(torch.nn.functional.silu(self.fc2(torch.nn.functional.silu(self.fc1(h)))))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            raise AssertionError("bypassed adapter.forward() must not be called")

    rng = torch.Generator().manual_seed(4401)
    bb = _FrozenBB3()
    ad = _DeepBypassedAdapter()
    disc = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(bb, seed=40)
    for p in bb.parameters():
        p.requires_grad_(False)
    init.deterministic_orthogonal_(ad, seed=41)
    init.deterministic_orthogonal_(disc, seed=42)
    init.deterministic_orthogonal_(prior, seed=43)
    bb.base.register_forward_hook(lambda _m, _i, out: out + ad.compute_delta(out))
    r21 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=100
    )
    opt_g, opt_d = r21.make_optimizers(ad, disc, prior)
    loss_fn = r21.make_loss()
    bind_formulation_records(opt_d, opt_g, loss_fn)
    for _ in range(25):
        xr = torch.randn(32, 2, generator=rng)
        z = torch.randn(32, 4, generator=rng)
        opt_d.zero_grad()
        with torch.no_grad():
            xfd = bb(z)
        loss_fn.d_loss(disc(xr), disc(xfd)).backward()
        opt_d.step()
        opt_g.zero_grad()
        xfg = bb(z)
        assert len(opt_d.record._g_submod_probes) == 3
        gl = loss_fn.g_loss(disc(xfg), disc(xr).detach())
        constraint_geometry_backward(gl, opt_g, (gl,))
        opt_g.step()
    assert opt_g.probe_consumptions == 25
    assert float(opt_g._ema_func_gain) < 0.80

    # 2. Strict 0.00e+00 bit-exact unified_v20 parity on B=64 unconditioned controls (16x16, 48x48, and 2D MLP)
    def _run_uncond_b64(recipe_name: str, kind: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        if kind == "mlp":
            g_m: nn.Module = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 2))
            d_m: nn.Module = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
            z_d = 4
        else:
            sz = int(kind)
            g_m = nn.Sequential(
                nn.Linear(8, 3 * (sz // 4) * (sz // 4)),
                nn.Unflatten(1, (3, sz // 4, sz // 4)),
                nn.ConvTranspose2d(3, 8, 4, stride=2, padding=1),
                nn.GroupNorm(4, 8),
                nn.SiLU(),
                nn.ConvTranspose2d(8, 3, 4, stride=2, padding=1),
            )
            d_m = nn.Sequential(
                nn.Conv2d(3, 16, 4, stride=2, padding=1),
                nn.GroupNorm(4, 16),
                nn.SiLU(),
                nn.Conv2d(16, 16, 4, stride=2, padding=1),
                nn.GroupNorm(4, 16),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 1),
            )
            z_d = 8
        pr = MoGParticlePrior(num_particles=16, z_dim=z_d, sigma=0.25)
        init.deterministic_orthogonal_(g_m, seed=0)
        init.deterministic_orthogonal_(d_m, seed=1)
        init.deterministic_orthogonal_(pr, seed=2)
        cfg = get_recipe(recipe_name).replace(
            z_dim=z_d, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
        )
        tr = GANTrainer(cfg, g_m, d_m, prior=pr, seed=0)
        data_g = torch.Generator().manual_seed(4402)
        for _ in range(4):
            if kind == "mlp":
                xb = torch.randn(64, 2, generator=data_g)
            else:
                sz = int(kind)
                xb = torch.randn(64, 3, sz, sz, generator=data_g)
            tr.step(xb)
        if recipe_name == "unified_v21":
            assert all("sb_m" not in st for st in tr.opt_g.state.values()), f"sb_m leaked on B=64 {kind}"
            assert tr.opt_d.record.ema_batch_size == 64.0
        return (
            {k: v.clone() for k, v in tr.G.state_dict().items()},
            {k: v.clone() for k, v in tr.D.state_dict().items()},
            copy.deepcopy(tr.prior.state_dict()),
        )

    for kind in ("mlp", "16", "48"):
        g20, d20, p20 = _run_uncond_b64("unified_v20", kind)
        g21, d21, p21 = _run_uncond_b64("unified_v21", kind)
        _assert_state_equal(g20, g21, f"b64_parity_{kind}.G")
        _assert_state_equal(d20, d21, f"b64_parity_{kind}.D")
        _assert_state_equal(p20, p21, f"b64_parity_{kind}.prior")


def test_stage_b2_c1_var_term_collapse_guard_small_b_pacing_and_eval_thermal_fix() -> None:
    """Stage B2 C1a/C1b/C1c + D.eval() thermal-hook Jacobian fix (degree-0, O(d), zero training drift)."""
    from particlegan.training import critic_g_step_mode

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. C1a: Small-B high-D var_term eliminates 55x phantom push_res bias on mean-matched small std jitter
    #    while smooth collapse guard preserves push_res > 0.45 for collapsed zero-mean fakes; exact scale & O(d) invariance.
    rng = torch.Generator().manual_seed(5101)
    dim_hi = 3072
    rec_match = UnifiedV21StepRecord()
    for _ in range(40):
        xr = torch.randn(4, dim_hi, generator=rng)
        xm = xr.mean(dim=0, keepdim=True)
        xf = xm + (xr - xm) * 1.15
        rec_match.observe_scale(xr, xf)
    assert rec_match.ema_push_res < 0.005, f"C1a mean-matched small-B RGB32 var_term too large: {rec_match.ema_push_res:.4f}"

    rec_col = UnifiedV21StepRecord()
    for _ in range(25):
        xr = torch.randn(4, dim_hi, generator=rng)
        rec_col.observe_scale(xr, torch.zeros_like(xr))
    assert rec_col.ema_push_res > 0.45, f"C1a collapse guard failed on zero-mean fake: {rec_col.ema_push_res:.4f}"

    # Scale (1e-12, 1e12) and orthogonal rotation invariance of C1a observe_scale
    rec_s0, rec_s1, rec_s2, rec_rot = (UnifiedV21StepRecord() for _ in range(4))
    q_rot, _ = torch.linalg.qr(torch.randn(64, 64, generator=rng))
    for _ in range(8):
        xr = torch.randn(4, 64, generator=rng)
        xf = torch.randn(4, 64, generator=rng) * 1.15
        rec_s0.observe_scale(xr, xf)
        rec_s1.observe_scale(xr * 1e-12, xf * 1e-12)
        rec_s2.observe_scale(xr * 1e12, xf * 1e12)
        rec_rot.observe_scale(xr @ q_rot, xf @ q_rot)
    assert math.isclose(rec_s0.ema_push_res, rec_s1.ema_push_res, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(rec_s0.ema_push_res, rec_s2.ema_push_res, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(rec_s0.ema_push_res, rec_rot.ema_push_res, rel_tol=1e-4, abs_tol=1e-5)

    # 2. C1c + B4-3: Ultra-small-B (B<=4) on-manifold D margin brake knee=0.75/temp=0.30 while B>=6 (e.g. B=8) retains knee=1.0/temp=0.70
    r21 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    g_d = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 8))
    d_base = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    pr_d = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_d, seed=51)
    init.deterministic_orthogonal_(d_base, seed=52)
    init.deterministic_orthogonal_(pr_d, seed=53)
    x_probe = torch.randn(4, 8, generator=rng)
    for b_test, m_val, expect_brake in (
        (4.0, 0.70, False),
        (4.0, 0.80, True),
        (4.0, 0.95, True),
        (8.0, 0.95, False),
        (4.0, 1.50, True),
    ):
        ds, dl = copy.deepcopy(d_base), copy.deepcopy(d_base)
        _, ods = r21.make_optimizers(copy.deepcopy(g_d), ds, copy.deepcopy(pr_d))
        _, odl = r21.make_optimizers(copy.deepcopy(g_d), dl, copy.deepcopy(pr_d))
        for od, b_val in ((ods, b_test), (odl, 64.0)):
            od.record.ema_batch_size = b_val
            od.record.margin_initialized = True
            od.record.ema_margin = m_val
            od.record.ema_push_res = 0.10
        w0 = ds[0].weight.detach().clone()
        for dm, od in ((ds, ods), (dl, odl)):
            od.zero_grad()
            dm(x_probe).mean().backward()
            od.step()
        disp_s = float((ds[0].weight - w0).norm().item())
        disp_l = float((dl[0].weight - w0).norm().item())
        if expect_brake:
            ratio_max = 0.65 if m_val >= 1.4 else 0.98
            assert disp_s < disp_l * ratio_max, f"C1c brake too weak at B={b_test}, m={m_val}: {disp_s:.4e} vs {disp_l:.4e}"
        else:
            assert math.isclose(disp_s, disp_l, rel_tol=1e-6, abs_tol=1e-7), (
                f"C1c brake leaked below knee at B={b_test}, m={m_val}: {disp_s:.4e} vs {disp_l:.4e}"
            )

    # 3. Thermal-eval hook fix: D.eval() leaf Jacobian probe returns true unscaled grad_x D even when _thermal_scale=1e-6,
    #    while D.train() (D-step) and critic_g_step_mode(D) (G-step) still scale gradients strictly by _thermal_scale!
    g_th = copy.deepcopy(g_d)
    d_th = copy.deepcopy(d_base)
    og_th, od_th = r21.make_optimizers(g_th, d_th, copy.deepcopy(pr_d))
    loss_th = r21.make_loss()
    bind_formulation_records(r21, od_th, loss_th, generator=g_th)
    x_ev = torch.randn(8, 8, generator=rng)
    z_ev = torch.randn(8, 4, generator=rng)

    od_th.record._thermal_scale = 1.0
    d_th.eval()
    x1 = x_ev.clone().requires_grad_(True)
    gx_ref = torch.autograd.grad(d_th(x1).sum(), x1)[0]

    od_th.record._thermal_scale = 1e-6
    x2 = x_ev.clone().requires_grad_(True)
    gx_eval = torch.autograd.grad(d_th(x2).sum(), x2)[0]
    assert torch.equal(gx_ref, gx_eval), "D.eval() leaf Jacobian probe was corrupted by _thermal_scale"

    # D-step (D.train()) must still scale parameter gradients by 1e-6
    d_th.train()
    od_th.record._thermal_scale = 1.0
    d_th.zero_grad()
    d_th(x_ev).sum().backward()
    gw_hot = d_th[0].weight.grad.detach().clone()
    od_th.record._thermal_scale = 1e-6
    d_th.zero_grad()
    d_th(x_ev).sum().backward()
    gw_cool = d_th[0].weight.grad.detach().clone()
    assert torch.allclose(gw_cool, gw_hot * 1e-6, rtol=1e-5, atol=1e-11)

    # G-step (critic_g_step_mode(D)) must still scale input/G gradients by 1e-6
    od_th.record._thermal_scale = 1.0
    with critic_g_step_mode(d_th):
        g_th.zero_grad()
        d_th(g_th(z_ev)).sum().backward()
        gg_hot = g_th[0].weight.grad.detach().clone()
    od_th.record._thermal_scale = 1e-6
    with critic_g_step_mode(d_th):
        g_th.zero_grad()
        d_th(g_th(z_ev)).sum().backward()
        gg_cool = g_th[0].weight.grad.detach().clone()
    assert torch.allclose(gg_cool, gg_hot * 1e-6, rtol=1e-5, atol=1e-11)


def test_stage_b2_c2_nondegen_critic_slope_floor_invariants_and_shock_guard() -> None:
    """Stage B2 C2 (#130 Condition 1): zero when uninit/uncond/BN/healthy/p_mem>=0.25, pointwise <=0.005 shock guard, scale invariance."""
    from particlegan._unified_v21.penalty import _NONDEGEN_E_CAP, _UnifiedV21PenaltyKernel

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    def _mk_kernel(*, grad_init: bool = True, ema_gsq: float = 1e-4, p_mem: float = 0.0, b_ema: float = 16.0):
        rec = UnifiedV21StepRecord()
        rec.grad_sq_initialized = grad_init
        rec.ema_grad_sq = ema_gsq
        rec.p_mem = p_mem
        rec.ema_batch_size = b_ema
        return _UnifiedV21PenaltyKernel(record=rec, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=False)

    cv = torch.tensor(1.0, dtype=torch.float64)
    s_ref = torch.tensor(1e-4, dtype=torch.float64)
    s_det = torch.tensor(1e-4, dtype=torch.float64)

    # 1. Strictly 0.0 on uninitialized step 0 (s_ref == 0 must NEVER divide by 1e-10 -> 4e7!)
    k_uninit = _mk_kernel(grad_init=False, ema_gsq=0.0, p_mem=0.0)
    lam0 = k_uninit._compute_nondegen_lam_up(
        torch.tensor(0.0, dtype=torch.float64),
        s_det,
        torch.tensor(False),
        torch.tensor(True),
        cv,
    )
    assert float(lam0.item()) == 0.0

    # 2. Strictly 0.0 when healthy slope (lip_unb >= 0.030) or memorizing (p_mem >= 0.25)
    k_ok = _mk_kernel(grad_init=True, ema_gsq=1e-4, p_mem=0.0)
    lam_healthy = k_ok._compute_nondegen_lam_up(
        torch.tensor(0.01, dtype=torch.float64),  # sqrt(0.01) = 0.10 >= 0.030
        torch.tensor(0.01, dtype=torch.float64),
        torch.tensor(True),
        torch.tensor(True),
        cv,
    )
    assert float(lam_healthy.item()) == 0.0

    k_mem = _mk_kernel(grad_init=True, ema_gsq=1e-4, p_mem=0.30)
    lam_mem = k_mem._compute_nondegen_lam_up(s_ref, s_det, torch.tensor(True), torch.tensor(True), cv)
    assert float(lam_mem.item()) == 0.0

    # 3. Active when degenerate & non-memorizing, AND strictly bounded |lam_up * s_probe| <= _NONDEGEN_E_CAP under 1e4x shock spike!
    lam_deg = k_ok._compute_nondegen_lam_up(s_ref, s_det, torch.tensor(True), torch.tensor(True), cv)
    assert float(lam_deg.item()) > 0.0
    assert float((lam_deg * s_det).item()) <= _NONDEGEN_E_CAP + 1e-12

    s_spike = s_ref * 1e4
    lam_spike = k_ok._compute_nondegen_lam_up(s_ref, s_spike, torch.tensor(True), torch.tensor(True), cv)
    assert math.isfinite(float(lam_spike.item()))
    assert float((lam_spike * s_spike).item()) <= _NONDEGEN_E_CAP + 1e-12, (
        f"C2 pointwise shock bound violated: {float((lam_spike * s_spike).item()):.6f} > {_NONDEGEN_E_CAP}"
    )

    # 4. Exact degree-0 scale invariance: x -> alpha*x scales coord_var by alpha^2 and grad_sq by 1/alpha^2 -> invariant energy!
    e_ref = float((lam_deg * s_det).item())
    for alpha in (1e-3, 1e3):
        s_a = s_ref / (alpha * alpha)
        cv_a = cv * (alpha * alpha)
        lam_a = k_ok._compute_nondegen_lam_up(s_a, s_a, torch.tensor(True), torch.tensor(True), cv_a)
        assert math.isclose(float((lam_a * s_a).item()), e_ref, rel_tol=1e-5, abs_tol=1e-8)

    # 5. Image Hill lambda path: strictly active ONLY for conditioned non-BN critics (exact 0 delta for uncond or BN)
    s_b = torch.tensor(1e-4, dtype=torch.float32)
    lam_uncond = _mk_kernel()._compute_zero_jensen_hill_lambda(
        s_b, img_floor=0.005, coord_var=cv, has_batchnorm=False, is_conditioned=False
    )
    lam_bn = _mk_kernel()._compute_zero_jensen_hill_lambda(
        s_b, img_floor=0.005, coord_var=cv, has_batchnorm=True, is_conditioned=True
    )
    lam_cond = _mk_kernel()._compute_zero_jensen_hill_lambda(
        s_b, img_floor=0.005, coord_var=cv, has_batchnorm=False, is_conditioned=True
    )
    assert math.isclose(float(lam_uncond.item()), float(lam_bn.item()), rel_tol=1e-6, abs_tol=1e-7)
    assert float(lam_cond.item()) < float(lam_uncond.item()) - 1e-3

    # 6. Vector penalty path (_finish_vector_penalty, dim > 16): lowers total on conditioned degenerate critic, 0 delta when uncond!
    rng = torch.Generator().manual_seed(5202)
    xr_64 = torch.randn(16, 64, generator=rng)
    dr = torch.zeros(16, 1)
    sq_low = torch.full((16,), 1e-4)
    k_vu = _mk_kernel(grad_init=True, ema_gsq=1e-4, p_mem=0.0)
    k_vu.record.t1c_cond_initialized = False
    pen_vu, _ = k_vu._finish_vector_penalty(xr_64, dr, dr, sq_low, sq_low, None, coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased")
    k_vc = _mk_kernel(grad_init=True, ema_gsq=1e-4, p_mem=0.0)
    k_vc.record.t1c_cond_initialized = True
    pen_vc, _ = k_vc._finish_vector_penalty(xr_64, dr, dr, sq_low, sq_low, None, coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased")
    assert float(pen_vc.item()) < float(pen_vu.item()) - 1e-4


def test_stage_b2_c3_cond_secant_and_stiff_cooling_floor() -> None:
    """Stage B2 C3 (#130 Condition 3): stiff cond cooling floor (0.22 stiff vs 0.15 thermal/uncond) & cema-aware secant cap."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    r21 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    g_base = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
    d_base = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
    pr_base = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_base, seed=61)
    init.deterministic_orthogonal_(d_base, seed=62)
    init.deterministic_orthogonal_(pr_base, seed=63)
    rng = torch.Generator().manual_seed(5303)
    z_in = torch.randn(8, 4, generator=rng)

    def _one_g_step(*, is_cond: bool, ema_fg: float, step_scale: float = 0.15) -> float:
        gm = copy.deepcopy(g_base)
        dm = copy.deepcopy(d_base)
        og, od = r21.make_optimizers(gm, dm, copy.deepcopy(pr_base))
        od.record.t1c_cond_initialized = is_cond
        od.record._step_scale = step_scale
        od.record.ema_batch_size = 64.0
        od.record._enable_secant_probe = False
        og._ema_func_gain = ema_fg
        w0 = gm[0].weight.detach().clone()
        og.zero_grad()
        loss = gm(z_in).square().mean()
        constraint_geometry_backward(loss, og, (loss,))
        og.step()
        return float((gm[0].weight - w0).norm().item())

    # Stiff conditional (ema_fg=0.20 <= 0.30) lifts cooling floor from 0.15 -> 0.55 (exact 3.6667x step),
    # while well-conditioned conditional (thermal ema_fg=0.97 >= 0.60) and unconditioned stay identically at 0.15!
    disp_stiff_cond = _one_g_step(is_cond=True, ema_fg=0.20, step_scale=0.15)
    disp_stiff_uncond = _one_g_step(is_cond=False, ema_fg=0.20, step_scale=0.15)
    disp_therm_cond = _one_g_step(is_cond=True, ema_fg=0.97, step_scale=0.15)
    disp_therm_uncond = _one_g_step(is_cond=False, ema_fg=0.97, step_scale=0.15)
    assert math.isclose(disp_therm_cond, disp_therm_uncond, rel_tol=1e-6, abs_tol=1e-7), (
        f"C3 stiff floor leaked onto well-conditioned thermal task: {disp_therm_cond:.6e} vs {disp_therm_uncond:.6e}"
    )
    ratio_stiff = disp_stiff_cond / max(disp_stiff_uncond, 1e-12)
    assert math.isclose(ratio_stiff, 0.55 / 0.15, rel_tol=1e-4, abs_tol=1e-4), (
        f"C3 stiff conditional floor ratio unexpected: {ratio_stiff:.4f}"
    )

    # C3b: Condition-aware direct secant trust band keeps strict 1.35x cap on stochastic fibers (seed_gate=0, Exp 5)
    # while smoothly tracking true dg_cond on proven deterministic conditional edits (seed_gate=1, CARRIER RES).
    def _one_secant_disp(*, cema: float, sg: float = 0.0) -> float:
        gm = copy.deepcopy(g_base)
        dm = copy.deepcopy(d_base)
        og, od = r21.make_optimizers(gm, dm, copy.deepcopy(pr_base))
        od.record.t1c_cond_initialized = True
        od.record.t1c_cond_ema = cema
        od.record._t1c_cond_seed_gate = sg
        od.record.ema_push_res = 0.0
        od.record.ema_data_scale = 0.20  # small coord_scale so direct secant actively contracts to delta_g_max
        od.record._step_scale = 1.0
        od.record.ema_batch_size = 64.0
        bind_formulation_records(r21, od, r21.make_loss(), generator=gm)
        w0 = gm[0].weight.detach().clone()
        og.zero_grad()
        y_g = gm(z_in)
        loss = y_g.square().mean()
        constraint_geometry_backward(loss, og, (loss,))
        og.step()
        return float((gm[0].weight - w0).norm().item())

    disp_c0 = _one_secant_disp(cema=0.0, sg=0.0)
    disp_c_hi_stoch = _one_secant_disp(cema=0.80, sg=0.0)
    disp_c_hi_det = _one_secant_disp(cema=0.80, sg=1.0)
    assert disp_c_hi_stoch > disp_c0 * 1.20, f"C3b stochastic secant band did not expand: {disp_c_hi_stoch:.4e} vs {disp_c0:.4e}"
    assert disp_c_hi_stoch <= disp_c0 * 1.42, f"C3b stochastic secant band exceeded 1.35x cap: {disp_c_hi_stoch:.4e} vs {disp_c0:.4e}"
    assert disp_c_hi_det > disp_c_hi_stoch * 1.50, f"C3b deterministic secant band stayed strangled: {disp_c_hi_det:.4e} vs {disp_c_hi_stoch:.4e}"


def test_stage_b2_c4_det_cond_frob_blend_checkpoint_and_uncond_parity() -> None:
    """Stage B2 C4 (#141): cond_seed_gate validation, B=16/64 Frobenius+sb_m blend, scale/O(d) invariance, continuation & v20 parity."""
    from particlegan import GANTrainer

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Strict cond_seed_gate serialization, deepcopy, and fail-closed validation in UnifiedV21StepRecord
    rec_sg = UnifiedV21StepRecord()
    rec_sg._t1c_cond_seed_gate = 0.725
    dup_sg = copy.deepcopy(rec_sg)
    assert dup_sg._t1c_cond_seed_gate == pytest.approx(0.725)
    sd_sg = rec_sg.state_dict()
    assert sd_sg["unified_v21"]["cond_seed_gate"] == pytest.approx(0.725)
    rec_restored = UnifiedV21StepRecord()
    rec_restored.load_state_dict(sd_sg)
    assert rec_restored._t1c_cond_seed_gate == pytest.approx(0.725)

    for bad_sg in (True, False, -0.01, 1.01, float("nan"), float("inf"), "0.5", None):
        bad_sd = copy.deepcopy(sd_sg)
        bad_sd["unified_v21"]["cond_seed_gate"] = bad_sg
        with pytest.raises(ValueError):
            UnifiedV21StepRecord().load_state_dict(bad_sd)
    missing_sd = copy.deepcopy(sd_sg)
    del missing_sd["unified_v21"]["cond_seed_gate"]
    with pytest.raises(ValueError):
        UnifiedV21StepRecord().load_state_dict(missing_sd)

    # 2. Clean C4 gating, 50-decade degree-0 scale invariance, and B=16 & B=64 activation (no upper B cap)
    r21 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    rng = torch.Generator().manual_seed(5404)
    g0 = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 16))
    d0 = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 1))
    p0 = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g0, seed=71)
    init.deterministic_orthogonal_(d0, seed=72)
    init.deterministic_orthogonal_(p0, seed=73)
    x_in = torch.randn(16, 8, generator=rng)

    def _run_two_g_steps(*, is_cond: bool, b_ema: float, sg: float, g_scale: float = 1.0) -> tuple[nn.Module, Any]:
        gm = copy.deepcopy(g0)
        dm = copy.deepcopy(d0)
        og, od = r21.make_optimizers(gm, dm, copy.deepcopy(p0))
        od.record.t1c_cond_initialized = is_cond
        od.record.ema_batch_size = b_ema
        od.record._t1c_cond_seed_gate = sg
        od.record._enable_secant_probe = False
        for sign in (1.0, 0.7):
            og.zero_grad()
            loss = (gm(x_in) * (sign * g_scale)).sum()
            constraint_geometry_backward(loss, og, (loss,))
            og.step()
        return gm, og

    # 2a. Zero-gate invariance: sg=0.0 (4B stochastic fiber) or B=4 (4A/COMB) stays bit-identical to uncond Polar NS5
    g_u16, og_u16 = _run_two_g_steps(is_cond=False, b_ema=16.0, sg=0.0)
    g_c16_sg0, og_c16_sg0 = _run_two_g_steps(is_cond=True, b_ema=16.0, sg=0.0)
    g_c4_sg1, og_c4_sg1 = _run_two_g_steps(is_cond=True, b_ema=4.0, sg=1.0)
    for pu, pc0, pc4 in zip(g_u16.parameters(), g_c16_sg0.parameters(), g_c4_sg1.parameters()):
        assert torch.equal(pu, pc0), "C4 leaked onto stochastic cond fiber (seed_gate==0)"
        assert torch.equal(pu, pc4), "C4 leaked onto B<=4 cond fiber"
    assert all("sb_m" not in st for st in og_c16_sg0.state.values())
    assert all("sb_m" not in st for st in og_c4_sg1.state.values())

    # 2b. Active at BOTH B=16 AND B=64 (no upper B cap) with exact 50-decade degree-0 scale invariance (1e-25)
    #     and exact O(r) x O(c) orthogonal equivariance of the blended update.
    for bs_act in (16.0, 64.0):
        g_act, og_act = _run_two_g_steps(is_cond=True, b_ema=bs_act, sg=0.85, g_scale=1.0)
        g_tiny, og_tiny = _run_two_g_steps(is_cond=True, b_ema=bs_act, sg=0.85, g_scale=1e-25)
        assert all("sb_m" in og_act.state[p] for p in g_act.parameters())
        assert all("sb_m" in og_tiny.state[p] for p in g_tiny.parameters())
        assert not torch.equal(g_act[0].weight, g_u16[0].weight), f"C4 failed to activate at B={bs_act}"
        for pa, pt in zip(g_act.parameters(), g_tiny.parameters()):
            assert torch.allclose(pa, pt, rtol=1e-4, atol=1e-5), f"C4 broke 50-decade scale invariance at B={bs_act}"

    # 2c. Exact O(r) x O(c) orthogonal equivariance of the blended dense Frobenius + NS5 update
    og_rng = torch.Generator().manual_seed(919)
    q_r, _ = torch.linalg.qr(torch.randn(16, 16, generator=og_rng))
    q_c, _ = torch.linalg.qr(torch.randn(12, 12, generator=og_rng))
    grad_a = torch.randn(16, 12, generator=og_rng)
    grad_b = torch.randn(16, 12, generator=og_rng)

    def _run_linear_c4(g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        lin = nn.Linear(12, 16, bias=False)
        with torch.no_grad():
            lin.weight.zero_()
        dm_o = copy.deepcopy(d0)
        og_o, od_o = r21.make_optimizers(lin, dm_o, copy.deepcopy(p0))
        od_o.record.t1c_cond_initialized = True
        od_o.record.ema_batch_size = 16.0
        od_o.record._t1c_cond_seed_gate = 0.72
        od_o.record._enable_secant_probe = False
        for g_mat in (g1, g2):
            og_o.zero_grad()
            loss_o = (lin.weight * g_mat).sum()
            constraint_geometry_backward(loss_o, og_o, (loss_o,))
            og_o.step()
        return lin.weight.detach().clone()

    w_base = _run_linear_c4(grad_a, grad_b)
    w_rot = _run_linear_c4(q_r @ grad_a @ q_c.T, q_r @ grad_b @ q_c.T)
    assert torch.allclose(w_rot, q_r @ w_base @ q_c.T, rtol=1e-4, atol=1e-5), "C4 broke O(r)xO(c) equivariance"

    # 3. Fresh-process checkpoint continuation across cond_seed_gate > 0 activation boundary (B=16 nonlinear cond MLP)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cp, rp, sp = tmp / "c4_ckpt.pt", tmp / "c4_ref.pt", tmp / "c4_res.pt"
        driver = f"""
import math, sys, torch
from torch import nn
from particlegan import MoGParticlePrior, bind_formulation_records, get_recipe, init
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.training import critic_g_step_mode

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

class _CG(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(40, 32), nn.SiLU(), nn.Linear(32, 36))
    def forward(self, c, z):
        return self.net(torch.cat((c, z), dim=-1))

class _CD(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(72, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
    def forward(self, x, c):
        return self.net(torch.cat((x, c), dim=-1))

def mk(seed):
    gm, dm = _CG(), _CD()
    pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gm, seed=seed)
    init.deterministic_orthogonal_(dm, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v21").replace(z_dim=4, num_particles=16, batch_size=16, prior_kind="mog", training_precision="float32", total_steps=60)
    og, od = r.make_optimizers(gm, dm, pr)
    lf = r.make_loss()
    pen = r.make_critic_penalty(od, collect_stats=False)
    bind_formulation_records(r, od, lf, generator=gm)
    return gm, dm, pr, og, od, lf, pen

data_rng = torch.Generator().manual_seed(777)
w_law = torch.randn(36, 2, generator=data_rng) / math.sqrt(36.0)
w_out = torch.randn(2, 36, generator=data_rng)
def _nl_y(c):
    h = c @ w_law
    return (h + 0.8 * (h.square() - 1.0)) @ w_out
batches = []
for _ in range(12):
    c_d = torch.randn(16, 36, generator=data_rng)
    y_d = _nl_y(c_d)
    z_d = torch.randn(16, 4, generator=data_rng)
    c_g = torch.randn(16, 36, generator=data_rng)
    y_g = _nl_y(c_g)
    z_g = torch.randn(16, 4, generator=data_rng)
    batches.append((c_d, y_d, z_d, c_g, y_g, z_g))

def do_step(mods, b):
    gm, dm, pr, og, od, lf, pen = mods
    c_d, y_d, z_d, c_g, y_g, z_g = b
    og.zero_grad(); od.zero_grad()
    with torch.no_grad():
        xf_d = gm(c_d, z_d)
    od.record.observe_scale(y_d, xf_d)
    dl = lf.d_loss(dm(y_d, c_d), dm(xf_d, c_d)) + pen(dm, y_d, xf_d, c_d)
    dl.backward(); od.step()
    og.zero_grad()
    with critic_g_step_mode(dm):
        xf_g = gm(c_g, z_g)
        gl = lf.g_loss(dm(xf_g, c_g), dm(y_g, c_g).detach())
    constraint_geometry_backward(gl, og, (gl,))
    og.step()

if sys.argv[1] == "ref":
    mods = mk(0)
    for i in range(8):
        do_step(mods, batches[i])
    gm, dm, pr, og, od, _, _ = mods
    assert float(od.record._t1c_cond_seed_gate) > 0.0, f"expected active seed_gate>0, got {{od.record._t1c_cond_seed_gate}}"
    assert all("sb_m" in og.state[p] for p in gm.parameters())
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(cp)!r})
    for i in range(8, 12):
        do_step(mods, batches[i])
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(rp)!r})
else:
    mods = mk(99)
    ck = torch.load({str(cp)!r}, weights_only=False)
    gm, dm, pr, og, od, _, _ = mods
    gm.load_state_dict(ck["G"]); dm.load_state_dict(ck["D"]); pr.load_state_dict(ck["prior"])
    og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"])
    assert float(od.record._t1c_cond_seed_gate) > 0.0
    for i in range(8, 12):
        do_step(mods, batches[i])
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(sp)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"C4 ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"C4 resume failed:\n{p2.stdout}\n{p2.stderr}"
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"c4_seed_gate.{k}")

    # 4. Strict 0.00e+00 bit-exact unified_v20 parity on unconditioned rev-26 batch sizes (B=8, 16, 32, 64)
    for bs in (8, 16, 32, 64):
        outs = []
        for rname in ("unified_v20", "unified_v21"):
            gm = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 4))
            dm = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
            pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.25)
            init.deterministic_orthogonal_(gm, seed=0)
            init.deterministic_orthogonal_(dm, seed=1)
            init.deterministic_orthogonal_(pr, seed=2)
            cfg = get_recipe(rname).replace(z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50)
            tr = GANTrainer(cfg, gm, dm, prior=pr, seed=0)
            dg = torch.Generator().manual_seed(5405 + bs)
            for _ in range(5):
                tr.step(torch.randn(bs, 4, generator=dg))
            outs.append((
                {k: v.clone() for k, v in tr.G.state_dict().items()},
                {k: v.clone() for k, v in tr.D.state_dict().items()},
            ))
        _assert_state_equal(outs[0][0], outs[1][0], f"uncond_b{bs}_parity.G")
        _assert_state_equal(outs[0][1], outs[1][1], f"uncond_b{bs}_parity.D")


def test_stage_b3_sde_b2_constant_sample_ada_spatial_c4_guard_and_continuation() -> None:
    """Stage B3 (#158/#159): B3-2 spatial C4 parity guard, B3-3 B<8 constant-160-sample ADA/alpha_q, B3-4 B<4 SDE scaling & B3-5 E_CAP."""
    from particlegan._unified_v21.penalty import _NONDEGEN_E_CAP

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(5801)

    # 1. B3-2: Non-BN GN spatial critic (use_spatial_polar=False) must keep cond_det_g == 0 and allocate 0 sb_m buffers
    #    even when t1c_cond_initialized=True, ema_batch_size=64, and _t1c_cond_seed_gate=0.85 (exact 3E-M1 parity).
    r21 = get_recipe("unified_v21").replace(
        z_dim=8, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    g_sp = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 16))
    d_gn = nn.Sequential(
        nn.Conv2d(2, 16, 3, padding=1),
        nn.GroupNorm(4, 16),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 1),
    )
    p0 = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)
    init.deterministic_orthogonal_(g_sp, seed=81)
    init.deterministic_orthogonal_(d_gn, seed=82)
    init.deterministic_orthogonal_(p0, seed=83)
    z_in = torch.randn(8, 8, generator=rng)

    def _run_gn_cond(*, sg: float) -> tuple[nn.Module, Any]:
        gm = copy.deepcopy(g_sp)
        dm = copy.deepcopy(d_gn)
        og, od = r21.make_optimizers(gm, dm, copy.deepcopy(p0))
        assert not og._use_spatial_polar(od.record)
        od.record.t1c_cond_initialized = True
        od.record.ema_batch_size = 64.0
        od.record._t1c_cond_seed_gate = sg
        od.record._enable_secant_probe = False
        for sgn in (1.0, 0.6):
            og.zero_grad()
            loss = (gm(z_in) * sgn).sum()
            constraint_geometry_backward(loss, og, (loss,))
            og.step()
        return gm, og

    g_sg0, og_sg0 = _run_gn_cond(sg=0.0)
    g_sg1, og_sg1 = _run_gn_cond(sg=0.85)
    for pa, pb in zip(g_sg0.parameters(), g_sg1.parameters()):
        assert torch.equal(pa, pb), "B3-2 failed: C4 leaked onto non-BN GN spatial critic generator"
    assert all("sb_m" not in st for st in og_sg1.state.values())

    # 2. B3-3: Constant-160-sample B < 8 ADA scaling (direct from r_vec.shape[0], zero lag on step 0, exact B>=8 parity)
    def _step_ada(bs: int, steps: int = 35, init_rt: float = 0.0) -> tuple[float, float]:
        rec = UnifiedV21StepRecord()
        rec.ema_push_res = 0.08
        rec.margin_initialized = True
        rec.ema_margin = 0.40
        rec.ema_rt = init_rt
        rec.p_mem = 0.0
        dr = torch.full((bs,), 0.40)
        df = torch.full((bs,), 0.0)
        for _ in range(steps):
            rec.observe_margin_and_scale(dr, df)
        return float(rec.ema_rt), float(rec.p_mem)

    rt_b2, pm_b2 = _step_ada(2, steps=35)
    rt_b4, pm_b4 = _step_ada(4, steps=35)
    rt_b8, pm_b8 = _step_ada(8, steps=35)
    rt_b16, pm_b16 = _step_ada(16, steps=35)
    assert math.isclose(rt_b8, rt_b16, rel_tol=0.0, abs_tol=0.0), "B3-3 drifted at B=8 vs B=16"
    assert math.isclose(pm_b8, pm_b16, rel_tol=0.0, abs_tol=0.0), "B3-3 p_mem drifted at B=8 vs B=16"
    assert 0.0 < rt_b2 < rt_b4 < rt_b8, f"B3-3 B<8 ema_rt ordering unexpected: {rt_b2:.4f}, {rt_b4:.4f}, {rt_b8:.4f}"
    assert 0.0 < pm_b2 < pm_b4 < pm_b8, f"B3-3 B<8 p_mem damping ordering unexpected: {pm_b2:.4f}, {pm_b4:.4f}, {pm_b8:.4f}"
    # Verify observe_scale alpha_q = 0.08 * (B/8)^1.5 suppresses B=2 Jensen noise floor while B=8 stays exact 0.08
    rec_q2, rec_q8 = UnifiedV21StepRecord(), UnifiedV21StepRecord()
    rec_q2.observed_steps = 1
    rec_q8.observed_steps = 1
    rec_q2.ema_push_sq = 0.0
    rec_q8.ema_push_sq = 0.0
    xr_q = torch.randn(8, 32, generator=rng)
    xf_q = xr_q + 2.0
    rec_q2.observe_scale(xr_q[:2], xf_q[:2])
    rec_q8.observe_scale(xr_q, xf_q)
    assert rec_q2.ema_push_sq < rec_q8.ema_push_sq * 0.25, (
        f"B3-3 alpha_q not tightened at B=2: {rec_q2.ema_push_sq:.4f} vs {rec_q8.ema_push_sq:.4f}"
    )

    # 3. B3-4: Ultra-small-B (B < 4) SDE noise-temperature scaling (0.7071 at B=2 on uncond G, exact 1.0 at B>=4;
    #    conditional B=2 G remains unscaled so 4A/COMB keep full conditional bank speed).
    def _single_g_disp(*, is_cond: bool, b_ema: float) -> float:
        gm = copy.deepcopy(g_sp)
        dm = copy.deepcopy(d_gn)
        og, od = r21.make_optimizers(gm, dm, copy.deepcopy(p0))
        od.record.t1c_cond_initialized = is_cond
        od.record.ema_batch_size = b_ema
        od.record._enable_secant_probe = False
        w0 = gm[0].weight.detach().clone()
        og.zero_grad()
        loss = gm(z_in).square().mean()
        constraint_geometry_backward(loss, og, (loss,))
        og.step()
        return float((gm[0].weight - w0).norm().item())

    du_b2 = _single_g_disp(is_cond=False, b_ema=2.0)
    du_b4 = _single_g_disp(is_cond=False, b_ema=4.0)
    du_b64 = _single_g_disp(is_cond=False, b_ema=64.0)
    dc_b2 = _single_g_disp(is_cond=True, b_ema=2.0)
    assert math.isclose(du_b4, du_b64, rel_tol=0.0, abs_tol=0.0), "B3-4 leaked onto B=4 uncond G"
    assert math.isclose(du_b2 / du_b4, math.sqrt(0.5), rel_tol=1e-4, abs_tol=1e-4), (
        f"B3-4 uncond B=2 SDE scale mismatch: {du_b2 / du_b4:.5f}"
    )
    assert math.isclose(dc_b2, du_b4, rel_tol=1e-6, abs_tol=1e-7), "B3-4 erroneously slowed cond B=2 G"

    # Uncond B=2 D also gets exact sqrt(0.5) SDE scaling (1:1 matched with uncond G), exact 1.0 for B>=4
    x_gn = torch.randn(4, 2, 4, 4, generator=rng)

    def _single_d_disp(*, is_cond: bool, b_ema: float) -> float:
        dm = copy.deepcopy(d_gn)
        _, od = r21.make_optimizers(copy.deepcopy(g_sp), dm, copy.deepcopy(p0))
        od.record.t1c_cond_initialized = is_cond
        od.record.ema_batch_size = b_ema
        od.record.margin_initialized = True
        od.record.ema_margin = 0.20
        od.record.ema_push_res = 0.50
        w0 = dm[0].weight.detach().clone()
        od.zero_grad()
        dm(x_gn).mean().backward()
        od.step()
        return float((dm[0].weight - w0).norm().item())

    ddu_b2 = _single_d_disp(is_cond=False, b_ema=2.0)
    ddu_b4 = _single_d_disp(is_cond=False, b_ema=4.0)
    ddc_b2 = _single_d_disp(is_cond=True, b_ema=2.0)
    assert math.isclose(ddu_b2 / ddu_b4, math.sqrt(0.5), rel_tol=1e-4, abs_tol=1e-4), (
        f"B3-4 uncond B=2 D SDE scale mismatch: {ddu_b2 / ddu_b4:.5f}"
    )
    assert math.isclose(ddc_b2, ddu_b4, rel_tol=1e-6, abs_tol=1e-7), "B3-4 erroneously slowed cond B=2 D"

    # 4. B3-5: Variance-matched H5 cadence (B<8 -> 0 skips at B=2, exact bit-parity at B>=8) & H5-cadence-invariant
    #    symmetric C2 thermostat (_NONDEGEN_LIP_HI=0.0155, _NONDEGEN_LIP_WIDTH=0.0055, _NONDEGEN_E_CAP=0.0010, p_mem>=0.14 off)
    from particlegan._unified_v21.penalty import (
        _NONDEGEN_LIP_HI,
        _NONDEGEN_LIP_WIDTH,
        _UnifiedV21PenaltyKernel,
    )
    assert math.isclose(_NONDEGEN_E_CAP, 0.0010, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(_NONDEGEN_LIP_HI, 0.0155, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(_NONDEGEN_LIP_WIDTH, 0.0055, rel_tol=0.0, abs_tol=1e-12)
    rec_nd = UnifiedV21StepRecord()
    rec_nd.grad_sq_initialized = True
    rec_nd.ema_grad_sq = 1e-4
    rec_nd.ema_batch_size = 64.0
    rec_nd.p_mem = 0.15  # >= 0.04 + 0.10 -> strictly 0.0
    k_nd = _UnifiedV21PenaltyKernel(record=rec_nd, kappa=1.0, real_weight=1.0, fake_weight=1.0, lambda_floor=0.005)
    assert float(
        k_nd._compute_nondegen_lam_up(
            torch.tensor(1e-4, dtype=torch.float64),
            torch.tensor(1e-4, dtype=torch.float64),
            torch.tensor(True),
            torch.tensor(True),
            torch.tensor(1.0, dtype=torch.float64),
        ).item()
    ) == 0.0
    # Thermostat shuts off cleanly at lip >= 0.0155 (no over-pumping on COMB) while full strength at lip <= 0.010
    rec_nd.p_mem = 0.0
    assert float(
        k_nd._compute_nondegen_lam_up(
            torch.tensor(0.016 * 0.016, dtype=torch.float64),
            torch.tensor(0.016 * 0.016, dtype=torch.float64),
            torch.tensor(True),
            torch.tensor(True),
            torch.tensor(1.0, dtype=torch.float64),
        ).item()
    ) == 0.0
    # Spatial & vector paths both scale lam_up by w_acc / w_sum so time-averaged energy == _NONDEGEN_E_CAP per step!
    lam_sp_u = k_nd._compute_zero_jensen_hill_lambda(
        torch.tensor(1e-4, dtype=torch.float32),
        img_floor=0.005,
        coord_var=torch.tensor(1.0, dtype=torch.float64),
        has_batchnorm=False,
        is_conditioned=False,
        w_acc=4.0,
    )
    rec_nd.grad_sq_initialized = True
    rec_nd.ema_grad_sq = 1e-4
    lam_sp_c = k_nd._compute_zero_jensen_hill_lambda(
        torch.tensor(1e-4, dtype=torch.float32),
        img_floor=0.005,
        coord_var=torch.tensor(1.0, dtype=torch.float64),
        has_batchnorm=False,
        is_conditioned=True,
        w_acc=4.0,
    )
    e_spatial_delta_per_step = (float((lam_sp_u - lam_sp_c).item()) * 2.0 * 1e-4) / 4.0
    assert e_spatial_delta_per_step <= _NONDEGEN_E_CAP + 1e-9
    assert e_spatial_delta_per_step > 0.90 * _NONDEGEN_E_CAP

    # Variance-matched H5 gate: B=2 fires every step (w_acc == 1.0), while B=8 and B=64 skip identically!
    def _h5_trace(b_val: float) -> list[tuple[bool, float]]:
        rec_h = UnifiedV21StepRecord()
        rec_h.grad_sq_initialized = True
        rec_h.ema_grad_sq = 1e-4
        rec_h.ema_batch_size = b_val
        rec_h.p_mem = 0.0
        rec_h.ema_push_res = 0.05
        rec_h.d_couple_f = 1.0
        kh = _UnifiedV21PenaltyKernel(
            record=rec_h, kappa=1.0, real_weight=1.0, fake_weight=1.0, lambda_floor=0.005, h5_amort=True
        )
        xr_h = torch.zeros(2, 32)
        out = []
        for _ in range(6):
            fired, w_a, _, _, _ = kh._step_h5_amort_gate(xr_h, xr_h, (), False)
            out.append((bool(fired), float(w_a)))
        return out

    tr_b2 = _h5_trace(2.0)
    tr_b8 = _h5_trace(8.0)
    tr_b64 = _h5_trace(64.0)
    assert all(f and w == 1.0 for f, w in tr_b2), f"VM-H5 skipped at B=2: {tr_b2}"
    assert tr_b8 == tr_b64, f"VM-H5 drifted at B=8 vs B=64: {tr_b8} vs {tr_b64}"
    assert any(not f for f, _ in tr_b8), f"VM-H5 failed to amortize at B>=8: {tr_b8}"


def test_stage_b4_carrier_chord_narrow_cov_r1_and_small_b_stability() -> None:
    """Stage B4 (#187/#188): B4-1 Charbonnier carrier-chord gauge + D pacing + C2 headroom, B4-2 narrow cond Cov-R1,
    B4-3 64-sample ETC ring + small-B stability, fresh-process continuation, and 0.00e+00 B>=8 parity."""
    from particlegan import GANTrainer
    from particlegan._unified_v21.critic import _ETC_RING_MAX_SAMPLES
    from particlegan._unified_v21.penalty import (
        _NONDEGEN_E_CAP,
        _UnifiedV21PenaltyKernel,
        UnifiedV21CriticPenalty,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(6401)

    # 1. B4-1: Charbonnier paired same-sign gauge + deterministic (1/3, 2/3) live_mix carrier-chord guardrails
    rec1 = UnifiedV21StepRecord()
    rec1._critic_spatial_cap = 1.0
    rec1.t1c_cond_initialized = True
    rec1.margin_initialized = True
    rec1.ema_margin = 0.05
    k1 = _UnifiedV21PenaltyKernel(record=rec1, kappa=1.0, gamma_gauge=0.03, lambda_floor=0.005)
    xr2 = torch.randn(2, 4, 4, 4, generator=rng)
    xf2 = torch.randn(2, 4, 4, 4, generator=rng)
    z0 = torch.zeros((), dtype=torch.float32)

    # 1a. Opposite-sign logits (dr > 0 > df) give w == 0 -> exact 0 paired Charbonnier contribution; same-sign > 0!
    dr_opp = torch.tensor([[0.25], [-0.25]])
    df_opp = torch.tensor([[-0.25], [0.25]])
    out_opp = k1._add_small_b_cond_carrier_gauge(
        z0, dr_opp, df_opp, xr2, xf2, is_conditioned=True, has_batchnorm=False, live_mix=None
    )
    assert float(out_opp.item()) == 0.0, f"Opposite-sign logits leaked into same-sign Charbonnier gauge: {out_opp.item()}"

    dr_same = torch.tensor([[0.20], [-0.15]])
    df_same = torch.tensor([[0.10], [-0.05]])
    out_same = k1._add_small_b_cond_carrier_gauge(
        z0, dr_same, df_same, xr2, xf2, is_conditioned=True, has_batchnorm=False, live_mix=None
    )
    assert float(out_same.item()) > 0.0
    # Strictly 0.0 when unconditioned, BN, spatial_cap==0, or B>=8
    assert float(
        k1._add_small_b_cond_carrier_gauge(
            z0, dr_same, df_same, xr2, xf2, is_conditioned=False, has_batchnorm=False, live_mix=None
        ).item()
    ) == 0.0
    assert float(
        k1._add_small_b_cond_carrier_gauge(
            z0, dr_same, df_same, xr2, xf2, is_conditioned=True, has_batchnorm=True, live_mix=None
        ).item()
    ) == 0.0
    dr8 = dr_same.repeat(4, 1)
    assert float(
        k1._add_small_b_cond_carrier_gauge(
            z0, dr8, dr8, xr2.repeat(4, 1, 1, 1), xf2.repeat(4, 1, 1, 1),
            is_conditioned=True, has_batchnorm=False, live_mix=None,
        ).item()
    ) == 0.0
    # Exact degree-0 scale invariance in x (logits unchanged -> exact same Charbonnier gauge)
    out_scaled = k1._add_small_b_cond_carrier_gauge(
        z0, dr_same, df_same, xr2 * 1e4, xf2 * 1e4, is_conditioned=True, has_batchnorm=False, live_mix=None
    )
    assert math.isclose(float(out_same.item()), float(out_scaled.item()), rel_tol=0.0, abs_tol=0.0)

    # 1b. live_mix restores rec._in_penalty on exception AND UnifiedV21CriticPenalty skips discrete/non-tensor/mismatched conds!
    rec1._in_penalty = False

    def _boom_mix(_x: torch.Tensor) -> torch.Tensor:
        assert rec1._in_penalty is True
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        k1._add_small_b_cond_carrier_gauge(
            z0, dr_same, df_same, xr2, xf2, is_conditioned=True, has_batchnorm=False, live_mix=_boom_mix
        )
    assert rec1._in_penalty is False, "B4-1 live_mix leaked _in_penalty=True on exception"

    class _WideCondConvCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(4, 128, 3, padding=1)
            self.c2 = nn.Conv2d(128, 128, 3, padding=1)
            self.head = nn.Linear(128, 1)
            self.mix_calls = 0

        def forward(self, x: torch.Tensor, c: Any = None) -> torch.Tensor:
            if isinstance(c, torch.Tensor) and c.shape == x.shape:
                h = x + 0.25 * c
            else:
                h = x
            y = torch.nn.functional.silu(self.c2(torch.nn.functional.silu(self.c1(h)))).mean(dim=(2, 3))
            return self.head(y)

    r21_b2 = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=16, batch_size=2, prior_kind="mog", training_precision="float32", total_steps=50
    )
    d_wc = _WideCondConvCritic()
    g_wc = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
    p_wc = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(d_wc, seed=91)
    init.deterministic_orthogonal_(g_wc, seed=92)
    init.deterministic_orthogonal_(p_wc, seed=93)
    _, od_wc = r21_b2.make_optimizers(g_wc, d_wc, p_wc)
    assert od_wc.record._critic_spatial_cap == 1.0
    od_wc.record.t1c_cond_initialized = True
    od_wc.record.margin_initialized = True
    od_wc.record.ema_margin = 0.05
    od_wc.record.ema_batch_size = 2.0
    pen_wc = UnifiedV21CriticPenalty(r21_b2, od_wc, collect_stats=False)
    # Discrete LongTensor label, non-tensor arg, and mismatched-batch tensor must cleanly skip live_mix without error:
    c_int = torch.tensor([0, 1], dtype=torch.long)
    c_bad_b = torch.randn(3, 4, 4, 4, generator=rng)
    for bad_c in (c_int, c_bad_b, "label_tag"):
        out_p = pen_wc(d_wc, xr2, xf2, bad_c)
        assert torch.isfinite(out_p)
    # Floating-point matched-batch condition runs live_mix cleanly and produces finite gradient wrt D:
    c_flt = torch.randn(2, 4, 4, 4, generator=rng)
    out_flt = pen_wc(d_wc, xr2, xf2, c_flt)
    assert torch.isfinite(out_flt) and float(out_flt.item()) > 0.0

    # 1c. Small-B spatial-cond D pacing (0.50x at B=2, 1.0x at B=8) and C2 small-B headroom
    def _step_wc_d(*, is_cond: bool, b_ema: float) -> float:
        dm = copy.deepcopy(d_wc)
        _, od = r21_b2.make_optimizers(copy.deepcopy(g_wc), dm, copy.deepcopy(p_wc))
        od.record.t1c_cond_initialized = is_cond
        od.record.ema_batch_size = b_ema
        od.record.margin_initialized = True
        od.record.ema_margin = 0.05
        od.record.ema_push_res = 0.50
        w0 = dm.c1.weight.detach().clone()
        od.zero_grad()
        dm(xr2, c_flt).mean().backward()
        od.step()
        return float((dm.c1.weight - w0).norm().item())

    disp_c_b2 = _step_wc_d(is_cond=True, b_ema=2.0)
    disp_c_b8 = _step_wc_d(is_cond=True, b_ema=8.0)
    disp_c_b64 = _step_wc_d(is_cond=True, b_ema=64.0)
    assert math.isclose(disp_c_b8, disp_c_b64, rel_tol=0.0, abs_tol=0.0), "B4-1 D pacing leaked at B=8"
    assert math.isclose(disp_c_b2 / disp_c_b8, 0.50, rel_tol=1e-4, abs_tol=1e-4), (
        f"B4-1 spatial cond B=2 D pacing mismatch: {disp_c_b2 / disp_c_b8:.5f}"
    )

    rec_nd2 = UnifiedV21StepRecord()
    rec_nd2._critic_spatial_cap = 1.0
    rec_nd2.grad_sq_initialized = True
    rec_nd2.ema_grad_sq = 0.017 * 0.017
    rec_nd2.ema_batch_size = 2.0
    rec_nd2.p_mem = 0.0
    k_nd2 = _UnifiedV21PenaltyKernel(record=rec_nd2, kappa=1.0, lambda_floor=0.005)
    # At B=2 spatial_cap=1.0, lip_hi=0.022 -> s_sb=0.012^2 gives lip_unb=0.017 < 0.022 -> active!
    s_sb = torch.tensor(0.012 * 0.012, dtype=torch.float64)
    lam_sb = k_nd2._compute_nondegen_lam_up(s_sb, s_sb, torch.tensor(True), torch.tensor(True), torch.tensor(1.0, dtype=torch.float64))
    assert float(lam_sb.item()) > 0.0
    assert float((lam_sb * s_sb).item()) <= 2.0 * _NONDEGEN_E_CAP + 1e-12
    rec_nd2.ema_batch_size = 8.0
    s_hi8 = torch.tensor(0.016 * 0.016, dtype=torch.float64)
    lam_b8 = k_nd2._compute_nondegen_lam_up(s_hi8, s_hi8, torch.tensor(True), torch.tensor(True), torch.tensor(1.0, dtype=torch.float64))
    assert float(lam_b8.item()) == 0.0

    # 2. B4-2: Narrow conditioned non-BN spatial critic gentle Stage-2 Cov-R1 (0.00e+00 on uncond/wide/BN/MLP/non-PSN)
    def _eval_cov(*, sp_cap: float, is_cond: bool, has_bn: bool, has_psn: bool, lip: float, img_floor: float = 0.005, b_ema: float = 64.0) -> float:
        r = UnifiedV21StepRecord()
        r._critic_spatial_cap = sp_cap
        r._critic_has_per_sample_norm = has_psn
        r._critic_has_batchnorm = has_bn
        r.grad_sq_initialized = True
        r.ema_grad_sq = lip * lip
        r.margin_initialized = True
        r.ema_margin = 0.80
        r.ema_push_res = 0.10
        r.p_mem = 1.0
        r.ema_batch_size = b_ema
        k = _UnifiedV21PenaltyKernel(record=r, kappa=1.0, lambda_floor=img_floor)
        lam = k._compute_zero_jensen_hill_lambda(
            torch.tensor(lip * lip, dtype=torch.float32),
            img_floor=img_floor,
            coord_var=torch.tensor(1.0, dtype=torch.float64),
            has_batchnorm=has_bn,
            is_conditioned=is_cond,
        )
        return float(lam.item())

    lam_nb_act = _eval_cov(sp_cap=0.0, is_cond=True, has_bn=False, has_psn=True, lip=0.25)
    lam_nb_lo = _eval_cov(sp_cap=0.0, is_cond=True, has_bn=False, has_psn=True, lip=0.07)  # below lip_lo=0.08 -> 0 Cov-R1
    lam_nb_uncond = _eval_cov(sp_cap=0.0, is_cond=False, has_bn=False, has_psn=True, lip=0.25)
    lam_nb_bn = _eval_cov(sp_cap=0.0, is_cond=True, has_bn=True, has_psn=True, lip=0.25)
    lam_nb_nopsn = _eval_cov(sp_cap=0.0, is_cond=True, has_bn=False, has_psn=False, lip=0.25)
    lam_nb_mlp = _eval_cov(sp_cap=0.0, is_cond=True, has_bn=False, has_psn=True, lip=0.25, img_floor=0.0)
    assert lam_nb_act > lam_nb_uncond + 0.1, f"B4-2 failed to activate on narrow cond GN critic: {lam_nb_act} vs {lam_nb_uncond}"
    assert math.isclose(lam_nb_lo, 0.005, rel_tol=1e-6, abs_tol=1e-7), f"B4-2 leaked below lip_lo=0.08: {lam_nb_lo}"
    assert math.isclose(lam_nb_uncond, 0.005, rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(lam_nb_bn, 0.005, rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(lam_nb_nopsn, 0.005, rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(lam_nb_mlp, 0.0, rel_tol=0.0, abs_tol=0.0)

    # 3. B4-3: 64-sample ETC ring validation (0 schema key changes), uncond small-B ema_margin/alpha_q/pr & smooth Cov-R1
    assert _ETC_RING_MAX_SAMPLES == 64
    rec64 = UnifiedV21StepRecord()
    sd64 = rec64.state_dict()
    sd64["unified_v21"]["etc_ring"] = {"shape": (3, 4, 4), "data": torch.zeros(64, 3, 4, 4)}
    UnifiedV21StepRecord().load_state_dict(sd64)
    sd65 = copy.deepcopy(sd64)
    sd65["unified_v21"]["etc_ring"] = {"shape": (3, 4, 4), "data": torch.zeros(65, 3, 4, 4)}
    with pytest.raises(ValueError):
        UnifiedV21StepRecord().load_state_dict(sd65)

    # Uncond B=4 slows ema_margin by s_rt=0.5 & offsets pr by -0.03 (holds p_mem at pr=0.23), while cond B=4 stays stock!
    ru4, rc4 = UnifiedV21StepRecord(), UnifiedV21StepRecord()
    rc4.t1c_cond_initialized = True
    for r in (ru4, rc4):
        r.margin_initialized = True
        r.ema_margin = 0.20
        r.ema_rt = 0.50
        r.ema_push_res = 0.23  # above 0.22 cliff -> stock drains, uncond B=4 holds!
        r.p_mem = 0.50
    ru4.observe_margin_and_scale(torch.full((4,), 1.0), torch.zeros(4))
    rc4.observe_margin_and_scale(torch.full((4,), 1.0), torch.zeros(4))
    assert math.isclose(ru4.ema_margin, 0.20 * 0.95 + 1.0 * 0.05, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(rc4.ema_margin, 0.20 * 0.90 + 1.0 * 0.10, rel_tol=1e-5, abs_tol=1e-6)
    assert ru4.p_mem > rc4.p_mem, f"B4-3 uncond B=4 pr Jensen offset failed: {ru4.p_mem:.4f} vs {rc4.p_mem:.4f}"

    # Smooth small-B Cov-R1 scaling: strictly reduced at uncond B=2,4 and exact 1.0 at B>=8 & conditioned!
    lam_u2 = _eval_cov(sp_cap=1.0, is_cond=False, has_bn=False, has_psn=True, lip=0.10, b_ema=2.0)
    lam_u4 = _eval_cov(sp_cap=1.0, is_cond=False, has_bn=False, has_psn=True, lip=0.10, b_ema=4.0)
    lam_u8 = _eval_cov(sp_cap=1.0, is_cond=False, has_bn=False, has_psn=True, lip=0.10, b_ema=8.0)
    lam_u64 = _eval_cov(sp_cap=1.0, is_cond=False, has_bn=False, has_psn=True, lip=0.10, b_ema=64.0)
    assert math.isclose(lam_u8, lam_u64, rel_tol=0.0, abs_tol=0.0), "B4-3 Cov-R1 leaked at B=8"
    assert lam_u2 < lam_u4 < lam_u8, f"B4-3 small-B Cov-R1 ordering unexpected: {lam_u2}, {lam_u4}, {lam_u8}"

    # 4. Fresh-process checkpoint continuation across B4-1 (B=2 wide spatial cond + live_mix + D pacing) & B4-3 (B=4 uncond)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cp, rp, sp = tmp / "b4_ckpt.pt", tmp / "b4_ref.pt", tmp / "b4_res.pt"
        driver = f"""
import sys, torch
from torch import nn
from particlegan import MoGParticlePrior, bind_formulation_records, get_recipe, init
from particlegan.optim.constraint_geometry import constraint_geometry_backward
from particlegan.training import critic_g_step_mode

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

class _SG(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 4, 3, padding=1))
    def forward(self, c, z):
        zm = z.view(z.shape[0], 4, 1, 1).expand(-1, -1, c.shape[2], c.shape[3])
        return c + 0.1 * self.net(torch.cat((c, zm), dim=1))

class _SD(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(8, 128, 3, padding=1)
        self.c2 = nn.Conv2d(128, 128, 3, padding=1)
        self.head = nn.Linear(128, 1)
    def forward(self, x, c):
        h = torch.nn.functional.silu(self.c2(torch.nn.functional.silu(self.c1(torch.cat((x, c), dim=1))))).mean(dim=(2, 3))
        return self.head(h)

def mk(seed):
    gm, dm = _SG(), _SD()
    pr = MoGParticlePrior(num_particles=8, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gm, seed=seed)
    init.deterministic_orthogonal_(dm, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v21").replace(z_dim=4, num_particles=8, batch_size=2, prior_kind="mog", training_precision="float32", total_steps=40)
    og, od = r.make_optimizers(gm, dm, pr)
    lf = r.make_loss()
    pen = r.make_critic_penalty(od, collect_stats=False)
    bind_formulation_records(r, od, lf, generator=gm)
    return gm, dm, pr, og, od, lf, pen

dg = torch.Generator().manual_seed(6409)
batches = []
for _ in range(8):
    c_d = torch.randn(2, 4, 4, 4, generator=dg)
    x_d = c_d + 0.2 * torch.tanh(c_d)
    z_d = torch.randn(2, 4, generator=dg)
    c_g = torch.randn(2, 4, 4, 4, generator=dg)
    x_g = c_g + 0.2 * torch.tanh(c_g)
    z_g = torch.randn(2, 4, generator=dg)
    batches.append((c_d, x_d, z_d, c_g, x_g, z_g))

def do_step(mods, b):
    gm, dm, pr, og, od, lf, pen = mods
    c_d, x_d, z_d, c_g, x_g, z_g = b
    og.zero_grad(); od.zero_grad()
    with torch.no_grad():
        xf_d = gm(c_d, z_d)
    od.record.observe_scale(x_d, xf_d, c_cond=c_d)
    dl = lf.d_loss(dm(x_d, c_d), dm(xf_d, c_d)) + pen(dm, x_d, xf_d, c_d)
    dl.backward(); od.step()
    og.zero_grad()
    with critic_g_step_mode(dm):
        xf_g = gm(c_g, z_g)
        gl = lf.g_loss(dm(xf_g, c_g), dm(x_g, c_g).detach())
    constraint_geometry_backward(gl, og, (gl,))
    og.step()

if sys.argv[1] == "ref":
    mods = mk(0)
    for i in range(4):
        do_step(mods, batches[i])
    gm, dm, pr, og, od, _, _ = mods
    assert od.record._critic_spatial_cap == 1.0 and od.record.t1c_cond_initialized
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(cp)!r})
    for i in range(4, 8):
        do_step(mods, batches[i])
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(rp)!r})
else:
    mods = mk(77)
    ck = torch.load({str(cp)!r}, weights_only=False)
    gm, dm, pr, og, od, _, _ = mods
    gm.load_state_dict(ck["G"]); dm.load_state_dict(ck["D"]); pr.load_state_dict(ck["prior"])
    og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"])
    for i in range(4, 8):
        do_step(mods, batches[i])
    torch.save({{"G": gm.state_dict(), "D": dm.state_dict(), "prior": pr.state_dict(), "og": og.state_dict(), "od": od.state_dict()}}, {str(sp)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"B4 ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"B4 resume failed:\n{p2.stdout}\n{p2.stderr}"
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"b4_carrier_chord.{k}")

    # 5. Strict 0.00e+00 bit-exact unified_v20 parity on unconditioned spatial (Conv2d+GN) trainers at B=16, 64
    class _UncondConvG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3 * 4 * 4)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.fc(z).view(-1, 3, 4, 4)

    class _UncondConvD(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, 16, 3, padding=1)
            self.gn = nn.GroupNorm(4, 16)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(torch.nn.functional.silu(self.gn(self.c1(x))).mean(dim=(2, 3)))

    for bs in (16, 64):
        outs = []
        for rname in ("unified_v20", "unified_v21"):
            gm, dm = _UncondConvG(), _UncondConvD()
            pr = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.25)
            init.deterministic_orthogonal_(gm, seed=0)
            init.deterministic_orthogonal_(dm, seed=1)
            init.deterministic_orthogonal_(pr, seed=2)
            cfg = get_recipe(rname).replace(z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50)
            tr = GANTrainer(cfg, gm, dm, prior=pr, seed=0)
            dg = torch.Generator().manual_seed(6415 + bs)
            for _ in range(5):
                tr.step(torch.randn(bs, 3, 4, 4, generator=dg))
            outs.append((
                {k: v.clone() for k, v in tr.G.state_dict().items()},
                {k: v.clone() for k, v in tr.D.state_dict().items()},
            ))
        _assert_state_equal(outs[0][0], outs[1][0], f"b4_uncond_spatial_b{bs}_parity.G")
        _assert_state_equal(outs[0][1], outs[1][1], f"b4_uncond_spatial_b{bs}_parity.D")

