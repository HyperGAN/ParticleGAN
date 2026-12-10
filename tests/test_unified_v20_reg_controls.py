"""CPU-only invariant and semantic control tests for unified_v20 regression fixes (R-A1b, R-A2) and Spec P (H2, H5)."""
from __future__ import annotations

import copy
import math
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from particlegan import GANTrainer, MoGParticlePrior, UnifiedV20StepRecord, get_recipe, init
from particlegan._unified_v20.optimizer import (
    _CRITIC_WHOLE_FLIP_FLOOR,
    _CRITIC_WHOLE_SEVERE_FLOOR,
    _critic_frob_equil_mult,
    _critic_frob_equil_mult_t,
    _schatten32_inv_ratio_t,
)
from particlegan._unified_v20.penalty import (
    _UnifiedV20PenaltyKernel,
    _apply_exact_signal_exempt_floor,
    _build_signal_exempt_basis,
    _project_probes_signal_exempt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_v20_critic_opt(
    d_mod: nn.Module,
    *,
    lr: float = 0.014,
    d_lr_mult: float = 1.5,
    smoothing: float = 0.0,
):
    g_dummy = nn.Linear(4, 4, bias=False)
    recipe = get_recipe(
        "unified_v20",
        lr=lr,
        d_lr_mult=d_lr_mult,
        optimizer_smoothing=smoothing,
        num_particles=64,
        z_dim=4,
        batch_size=32,
    )
    _, opt_d = recipe.make_optimizers(g_dummy, d_mod, recipe.make_prior())
    return opt_d.record, opt_d


def _opt_tensor_state_bytes(opt: torch.optim.Optimizer) -> int:
    return sum(
        v.numel() * v.element_size()
        for st in opt.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )


def test_critic_frob_equil_rank1_width_taper_and_bounce_retreat() -> None:
    """R-A1b: rank-1 exact 1.0x, narrow MLP sqrt(m), wide ViT spectral ceiling, severe-bounce retreat, 0 B state."""
    torch.set_num_threads(1)
    lr_d = 0.021
    gen = torch.Generator().manual_seed(2026)

    # 1. Rank-1 gradients (ViT [CLS] regime): exact 1.0x ceiling across narrow, tall, and wide matrices.
    for out_d, in_d in ((64, 64), (128, 64), (256, 128), (384, 384)):
        d_mod = nn.Linear(in_d, out_d, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(d_mod.weight, gain=0.05)
        w0 = d_mod.weight.detach().clone()
        u = torch.randn((out_d, 1), generator=gen)
        v = torch.randn((1, in_d), generator=gen)
        _, od = _make_v20_critic_opt(d_mod, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        d_mod.weight.grad = u @ v
        od.step()
        dw = d_mod.weight.detach() - w0
        expected = lr_d * math.sqrt(float(out_d) / float(in_d))
        assert od.critic_ns_calls == 0
        assert _opt_tensor_state_bytes(od) == 0
        assert math.isclose(float(dw.norm().item()), expected, rel_tol=1e-5), (
            f"rank-1 ({out_d},{in_d}): got {float(dw.norm().item())}, expected {expected}"
        )

    # 2. Healthy narrow multi-rank MLP (m <= 128): exact per-neuron RMS-to-RMS sqrt(m) equilibration.
    for out_d, in_d in ((64, 15), (64, 64), (128, 128)):
        m_dim = min(out_d, in_d)
        d_mod = nn.Linear(in_d, out_d, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(d_mod.weight, gain=0.05)
        w0 = d_mod.weight.detach().clone()
        g_full = torch.randn((out_d, in_d), generator=gen)
        _, od = _make_v20_critic_opt(d_mod, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        d_mod.weight.grad = g_full
        od.step()
        dw = d_mod.weight.detach() - w0
        expected = lr_d * math.sqrt(float(out_d) / float(in_d)) * math.sqrt(float(m_dim))
        assert _opt_tensor_state_bytes(od) == 0
        assert math.isclose(float(dw.norm().item()), expected, rel_tol=1e-4), (
            f"narrow ({out_d},{in_d}): got {float(dw.norm().item())}, expected {expected}"
        )

    # 3. Wide full-rank critic (m=384 >= 256): strict spectral ceiling ||dW||_2 <= lr_d * aspect.
    d_wide = nn.Linear(384, 384, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(d_wide.weight, gain=0.05)
    w_w0 = d_wide.weight.detach().clone()
    _, od_w = _make_v20_critic_opt(d_wide, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    d_wide.weight.grad = torch.randn((384, 384), generator=gen)
    od_w.step()
    dw_w = d_wide.weight.detach() - w_w0
    spec_dw = float(torch.linalg.matrix_norm(dw_w, ord=2).item())
    assert _opt_tensor_state_bytes(od_w) == 0
    assert spec_dw <= lr_d * (1.0 + 1e-4), f"wide 384x384 spectral ceiling violated: {spec_dw} > {lr_d}"

    # 4. Smooth width taper m=128 -> 192 -> 256 and severe antipodal bounce retreat on narrow 64x64.
    r_test = 2.5
    m128 = _critic_frob_equil_mult(r_test, 128, 1.0, 0.0)
    m192 = _critic_frob_equil_mult(r_test, 192, 1.0, 0.0)
    m256 = _critic_frob_equil_mult(r_test, 256, 1.0, 0.0)
    assert math.isclose(m128, math.sqrt(128.0), rel_tol=1e-6)
    assert r_test < m192 < math.sqrt(192.0)
    assert math.isclose(m256, r_test, rel_tol=1e-6)

    d_bnc = nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(d_bnc.weight, gain=0.05)
    w_b0 = d_bnc.weight.detach().clone()
    _, od_b = _make_v20_critic_opt(d_bnc, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    od_b._ema_flip_cos = -0.99
    od_b._critic_flip_gain = _CRITIC_WHOLE_SEVERE_FLOOR
    d_bnc.weight.grad = torch.randn((64, 64), generator=gen)
    od_b.step()
    dw_b = d_bnc.weight.detach() - w_b0
    spec_b = float(torch.linalg.matrix_norm(dw_b, ord=2).item())
    assert _opt_tensor_state_bytes(od_b) == 0
    assert spec_b <= _CRITIC_WHOLE_SEVERE_FLOOR * lr_d * (1.0 + 1e-4), (
        f"severe bounce spectral retreat violated: {spec_b} > {_CRITIC_WHOLE_SEVERE_FLOOR * lr_d}"
    )


def test_critic_frob_equil_50_decade_fast_slow_parity_and_symmetries() -> None:
    """R-A1b: 50-decade (1e-25..1e+25) fast==slow parity, O(r)xO(c) invariance, and 1x1 Conv2d==Linear parity."""
    torch.set_num_threads(1)
    lr_d = 0.021
    gen = torch.Generator().manual_seed(303)

    # 1. Exact fast-path (1.0, 1e+25) vs slow-path (1e-25) parity in healthy AND bounce regimes.
    for out_d, in_d in ((64, 64), (192, 192), (384, 384)):
        g_raw = torch.randn((out_d, in_d), generator=gen)
        r_t = _schatten32_inv_ratio_t(g_raw / g_raw.norm())
        for cfg, efc in ((1.0, 0.0), (0.30, -0.95), (_CRITIC_WHOLE_SEVERE_FLOOR, -0.99)):
            f_val = _critic_frob_equil_mult(float(r_t.item()), min(out_d, in_d), cfg, efc)
            t_val = float(_critic_frob_equil_mult_t(r_t, min(out_d, in_d), cfg, efc).item())
            assert math.isclose(f_val, t_val, rel_tol=1e-6), f"scalar/tensor mismatch: {f_val} vs {t_val}"

        w0 = torch.randn((out_d, in_d), generator=gen) * 0.02
        dws = {}
        for scale in (1e-25, 1.0, 1e25):
            d_m = nn.Linear(in_d, out_d, bias=False)
            with torch.no_grad():
                d_m.weight.copy_(w0)
            _, od = _make_v20_critic_opt(d_m, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
            od._critic_flip_gain = _CRITIC_WHOLE_FLIP_FLOOR
            od._ema_flip_cos = -0.94
            d_m.weight.grad = g_raw * scale
            od.step()
            dws[scale] = d_m.weight.detach() - w0
        ref_n = float(dws[1.0].norm().item())
        for scale in (1e-25, 1e25):
            rel = float((dws[scale] - dws[1.0]).norm().item() / max(ref_n, 1e-12))
            assert rel < 1e-5, f"50-decade parity ({out_d},{in_d}) scale={scale}: rel={rel}"

    # 2. Exact O(r) x O(c) orthogonal invariance and 1x1 Conv2d == Linear parity.
    for out_d, in_d in ((64, 64), (384, 768)):
        w0 = torch.randn((out_d, in_d), generator=gen) * 0.02
        g0 = torch.randn((out_d, in_d), generator=gen)
        dl = nn.Linear(in_d, out_d, bias=False)
        dc = nn.Conv2d(in_d, out_d, 1, bias=False)
        with torch.no_grad():
            dl.weight.copy_(w0)
            dc.weight.copy_(w0.view(out_d, in_d, 1, 1))
        _, odl = _make_v20_critic_opt(dl, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        _, odc = _make_v20_critic_opt(dc, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        dl.weight.grad = g0.clone()
        dc.weight.grad = g0.view(out_d, in_d, 1, 1).clone()
        odl.step()
        odc.step()
        dw_l = dl.weight.detach() - w0
        dw_c = dc.weight.detach().view(out_d, in_d) - w0
        assert float((dw_c - dw_l).norm().item() / max(float(dw_l.norm().item()), 1e-12)) < 1e-5

    q_r, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen))
    q_c, _ = torch.linalg.qr(torch.randn((64, 64), generator=gen))
    w_o = torch.randn((64, 64), generator=gen) * 0.02
    g_o = torch.randn((64, 64), generator=gen)
    d1, d2 = nn.Linear(64, 64, bias=False), nn.Linear(64, 64, bias=False)
    with torch.no_grad():
        d1.weight.copy_(w_o)
        d2.weight.copy_(q_r @ w_o @ q_c.T)
    _, od1 = _make_v20_critic_opt(d1, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    _, od2 = _make_v20_critic_opt(d2, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    d1.weight.grad = g_o
    d2.weight.grad = q_r @ g_o @ q_c.T
    od1.step()
    od2.step()
    dw1 = q_r @ (d1.weight.detach() - w_o) @ q_c.T
    dw2 = d2.weight.detach() - (q_r @ w_o @ q_c.T)
    assert float((dw2 - dw1).norm().item() / max(float(dw1.norm().item()), 1e-12)) < 1e-4


def test_scalar_bias_live_tracking_and_wide_rms_norm_readout_breakout() -> None:
    """R-A2 semantic controls: live scalar bias tracking near Nash + wide rms_norm breakout + fresh-process ckpt parity."""
    torch.set_num_threads(1)

    # 1. Near-Nash scalar logit bias keeps live tracking authority (coh >= 0.35 floor) rather than freezing dead,
    #    while a non-bias scalar parameter stays unclamped.
    class _CriticWithAuxScalar(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = nn.Linear(64, 1, bias=True)
            self.aux_scalar = nn.Parameter(torch.zeros(()))

    d_mod = _CriticWithAuxScalar()
    with torch.no_grad():
        d_mod.head.weight.zero_()
        d_mod.head.bias.zero_()
    _, od = _make_v20_critic_opt(d_mod, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
    assert od._resolve_scalar_geometry(d_mod.head.bias)[0] is True
    assert od._resolve_scalar_geometry(d_mod.aux_scalar)[0] is False

    # Alternating signs with small +0.02 net drift (classic near-Nash logit bias offset):
    for t in range(40):
        g_val = 1.02 if (t % 2 == 0) else -0.98
        d_mod.head.weight.grad = torch.zeros_like(d_mod.head.weight)
        d_mod.head.bias.grad = torch.tensor([g_val])
        d_mod.aux_scalar.grad = torch.tensor(g_val)
        od.step()
    bias_move = abs(float(d_mod.head.bias.detach().item()))
    aux_move = abs(float(d_mod.aux_scalar.detach().item()))
    assert bias_move > 0.012, f"scalar logit bias froze near Nash: |bias|={bias_move}"
    assert bias_move > aux_move * 2.0, f"expected bias live floor > unclamped scalar: {bias_move} vs {aux_move}"

    # 1b. Cross-layer ref_t smoothing capped at 0.50*peak_new still keeps d_score.bias un-crushed under 50x conv gradients.
    d_conv = nn.Sequential(nn.Conv2d(3, 16, 4, stride=2, padding=1, bias=False), nn.Flatten(), nn.Linear(64, 1, bias=True))
    with torch.no_grad():
        nn.init.orthogonal_(d_conv[0].weight.view(16, -1), gain=10.0)
        d_conv[2].weight.fill_(3.5 / math.sqrt(64.0))
        d_conv[2].bias.zero_()
    g_c = torch.Generator().manual_seed(909)
    _, od_c = _make_v20_critic_opt(d_conv, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
    d_conv[0].weight.grad = torch.randn(d_conv[0].weight.shape, generator=g_c) * 50.0
    d_conv[2].weight.grad = torch.randn(d_conv[2].weight.shape, generator=g_c)
    d_conv[2].bias.grad = torch.tensor([0.35])
    od_c.step()
    assert abs(float(d_conv[2].bias.detach().item())) > 0.5 * 0.021

    # 2. Wide rms_norm -> Linear(384, 1, bias=True) readout still breaks out of period-2 bang-bang cleanly.
    d = 384
    gen = torch.Generator().manual_seed(404)
    common = torch.randn((1, d), generator=gen)
    signal = torch.randn((1, d), generator=gen)
    signal = signal - (signal @ common.T) / (common.norm().square()) * common
    h_real = F.rms_norm(common + 0.005 * signal + 0.005 * torch.randn((32, d), generator=gen), (d,), eps=1e-8)
    h_fake = F.rms_norm(common - 0.005 * signal + 0.005 * torch.randn((32, d), generator=gen), (d,), eps=1e-8)

    head = nn.Linear(d, 1, bias=True)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(0.05)
    rec, opt_d = _make_v20_critic_opt(head, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
    dr_seq, margins = [], []
    for _ in range(120):
        opt_d.zero_grad(set_to_none=True)
        dr = head(h_real)
        df = head(h_fake)
        (F.softplus(-dr).mean() + F.softplus(df).mean()).backward()
        rec.margin_initialized = True
        rec.ema_margin = 0.9 * float(rec.ema_margin) + 0.1 * float((dr.mean() - df.mean()).item())
        opt_d.step()
        with torch.no_grad():
            dr_m = float(head(h_real).mean().item())
            df_m = float(head(h_fake).mean().item())
            dr_seq.append(dr_m)
            margins.append(dr_m - df_m)
    tail = dr_seq[60:]
    alt = sum(1 for a, b in zip(tail[:-1], tail[1:]) if a * b < 0.0) / float(len(tail) - 1)
    med_abs_dr = float(sorted(abs(x) for x in tail)[len(tail) // 2])
    mean_m = float(sum(margins[-20:]) / 20.0)
    assert alt < 0.25 and med_abs_dr < 0.025 and mean_m > 0.015 and float(opt_d._ema_func_gain) < 0.10, (
        f"readout breakout regressed: alt={alt}, |dr|={med_abs_dr}, m={mean_m}, ro_gain={opt_d._ema_func_gain}"
    )

    # 3. Fresh-process exact checkpoint continuation across severe antipodal bounce boundary (0 B/param D state).
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        driver = tmp / "run_bounce_ckpt.py"
        driver.write_text(
            f"""
import sys, torch
from torch import nn
sys.path.insert(0, {str(REPO_ROOT)!r})
from particlegan import get_recipe

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
mode = sys.argv[1]
ckpt = sys.argv[2]
out_path = sys.argv[3]

def make_pair():
    torch.manual_seed(77)
    d = nn.Sequential(nn.Linear(64, 64, bias=True), nn.SiLU(), nn.Linear(64, 1, bias=True))
    g = nn.Linear(4, 4, bias=False)
    r = get_recipe("unified_v20", lr=0.014, d_lr_mult=1.5, optimizer_smoothing=0.0061, num_particles=64, z_dim=4, batch_size=32)
    _, od = r.make_optimizers(g, d, r.make_prior())
    return d, od

gen = torch.Generator().manual_seed(1234)
x = torch.randn((32, 64), generator=gen)

if mode == "full":
    d, od = make_pair()
    for t in range(18):
        od.zero_grad(set_to_none=True)
        ((1.0 if t % 2 == 0 else -1.0) * d(x).mean()).backward()
        od.step()
    torch.save({{"d": d.state_dict(), "od": od.state_dict()}}, out_path)
elif mode == "part1":
    d, od = make_pair()
    for t in range(9):
        od.zero_grad(set_to_none=True)
        ((1.0 if t % 2 == 0 else -1.0) * d(x).mean()).backward()
        od.step()
    torch.save({{"d": d.state_dict(), "od": od.state_dict()}}, ckpt)
else:
    d, od = make_pair()
    pkg = torch.load(ckpt, weights_only=False)
    d.load_state_dict(pkg["d"])
    od.load_state_dict(pkg["od"])
    for t in range(9, 18):
        od.zero_grad(set_to_none=True)
        ((1.0 if t % 2 == 0 else -1.0) * d(x).mean()).backward()
        od.step()
    torch.save({{"d": d.state_dict(), "od": od.state_dict()}}, out_path)
""",
            encoding="utf-8",
        )
        ckpt_p = str(tmp / "ckpt.pt")
        full_p = str(tmp / "full.pt")
        res_p = str(tmp / "res.pt")
        env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PATH": ""}
        for m in ("full", "part1", "part2"):
            subprocess.run(
                [sys.executable, str(driver), m, ckpt_p, full_p if m == "full" else res_p],
                check=True,
                env=env,
            )
        p_full = torch.load(full_p, weights_only=False)
        p_res = torch.load(res_p, weights_only=False)
        for k in p_full["d"]:
            assert torch.equal(p_full["d"][k], p_res["d"][k]), f"param mismatch at {k}"
        assert p_full["od"]["unified_v20_equil"] == p_res["od"]["unified_v20_equil"]
        assert p_full["od"]["unified_v20_equil"]["critic_flip_gain"] < 0.50


def test_spatial_critic_1x1_skip_conv_equilibrated_with_spatial_convs() -> None:
    """Inside spatial-conv ResNet critics (e.g. LeanGNResCritic32 Arm B/C), 1x1 skip convs stay 1.0x (not sqrt(m))."""
    torch.set_num_threads(1)
    lr_d = 0.021
    gen = torch.Generator().manual_seed(707)

    for base_ch in (24, 128):
        class _MiniResCritic(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.c1 = nn.Conv2d(base_ch, 2 * base_ch, 3, stride=2, padding=1, bias=False)
                self.skip = nn.Conv2d(base_ch, 2 * base_ch, 1, stride=2, bias=False)
                self.head = nn.Linear(2 * base_ch, 1, bias=True)

        d_fast = _MiniResCritic()
        d_slow = _MiniResCritic()
        with torch.no_grad():
            nn.init.orthogonal_(d_fast.c1.weight.view(2 * base_ch, -1), gain=0.05)
            nn.init.orthogonal_(d_fast.skip.weight.view(2 * base_ch, -1), gain=0.05)
            d_fast.head.weight.zero_()
            d_fast.head.bias.zero_()
            d_slow.load_state_dict(d_fast.state_dict())

        w_skip0 = d_fast.skip.weight.detach().clone()
        g_c1 = torch.randn(d_fast.c1.weight.shape, generator=gen)
        g_skip = torch.randn(d_fast.skip.weight.shape, generator=gen)
        g_hw = torch.randn(d_fast.head.weight.shape, generator=gen)
        g_hb = torch.tensor([0.35])

        _, od_f = _make_v20_critic_opt(d_fast, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        _, od_s = _make_v20_critic_opt(d_slow, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        d_fast.c1.weight.grad, d_fast.skip.weight.grad = g_c1.clone(), g_skip.clone()
        d_fast.head.weight.grad, d_fast.head.bias.grad = g_hw.clone(), g_hb.clone()
        d_slow.c1.weight.grad, d_slow.skip.weight.grad = g_c1 * 1e-25, g_skip * 1e-25
        d_slow.head.weight.grad, d_slow.head.bias.grad = g_hw * 1e-25, g_hb * 1e-25
        od_f.step()
        od_s.step()

        dw_f = d_fast.skip.weight.detach() - w_skip0
        dw_s = d_slow.skip.weight.detach() - w_skip0
        expected = lr_d * math.sqrt(2.0)  # Exact 1.0x aspect, NOT sqrt(base_ch) = 4.90x / 11.31x!
        for p_multi in (d_fast.c1.weight, d_fast.skip.weight, d_fast.head.weight):
            assert all(not isinstance(v, torch.Tensor) for v in od_f.state[p_multi].values())
        assert math.isclose(float(dw_f.norm().item()), expected, rel_tol=1e-5), (
            f"base_ch={base_ch} 1x1 skip blew up: got {float(dw_f.norm().item())}, expected {expected}"
        )
        assert float((dw_s - dw_f).norm().item() / max(expected, 1e-12)) < 1e-5


def test_spec_p_record_persistence_and_fail_closed_validation() -> None:
    """Spec P: d_action_acc / d_amort_count persistence, init values, deepcopy cleanup, and fail-closed restore."""
    rec = UnifiedV20StepRecord()
    assert rec.d_action_acc == 4.0
    assert rec.d_amort_count == 0.0

    sd = rec.state_dict()
    pkt = sd["unified_v20"]
    assert pkt["d_action_acc"] == 4.0
    assert pkt["d_amort_count"] == 0.0

    # Roundtrip non-default values
    rec.d_action_acc = 2.25
    rec.d_amort_count = 3.0
    rec._step_margin_jump_t = torch.tensor(0.75, dtype=torch.float64)
    rec._step_scale_shock_t = torch.tensor(1.0, dtype=torch.float64)
    rec._step_margin_observed = True
    snap = rec.state_dict()
    assert snap["unified_v20"]["d_action_acc"] == 2.25
    assert snap["unified_v20"]["d_amort_count"] == 3.0

    dup = copy.deepcopy(rec)
    assert dup.d_action_acc == 2.25
    assert dup.d_amort_count == 3.0
    assert dup._step_margin_jump_t is None
    assert dup._step_scale_shock_t is None
    assert dup._step_margin_observed is False

    rec2 = UnifiedV20StepRecord()
    rec2.load_state_dict(snap)
    assert rec2.d_action_acc == 2.25
    assert rec2.d_amort_count == 3.0
    assert rec2._step_margin_jump_t is None
    assert rec2._step_scale_shock_t is None

    # Fail-closed validation rejects out-of-range, non-finite, bool, string, or missing keys
    for bad_key, bad_vals in (
        ("d_action_acc", (-0.01, float("nan"), float("inf"), float("-inf"), True, "4.0")),
        ("d_amort_count", (-0.01, 4.01, float("nan"), float("inf"), True, "1.0")),
    ):
        for bad_val in bad_vals:
            tampered = copy.deepcopy(snap)
            tampered["unified_v20"][bad_key] = bad_val
            try:
                rec2.load_state_dict(tampered)
            except ValueError:
                pass
            else:
                raise AssertionError(f"UnifiedV20StepRecord must reject {bad_key}={bad_val!r}")

    for missing_key in ("d_action_acc", "d_amort_count"):
        tampered = copy.deepcopy(snap)
        del tampered["unified_v20"][missing_key]
        try:
            rec2.load_state_dict(tampered)
        except ValueError:
            pass
        else:
            raise AssertionError(f"UnifiedV20StepRecord must reject missing {missing_key}")

    # Penalty ablation switch validation
    for bad_opt in ({"h2_hill": 1}, {"h5_amort": "yes"}):
        try:
            _UnifiedV20PenaltyKernel(**bad_opt)
        except ValueError:
            pass
        else:
            raise AssertionError(f"_UnifiedV20PenaltyKernel must reject {bad_opt!r}")

    # Non-recursive _verify_critic (#25 §1): zero closure ref-cycle -> immediate refcount free on del (no gc.collect!)
    def _build_and_release_critic() -> weakref.ReferenceType:
        d_local = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 1))
        g_local = nn.Linear(4, 4)
        rec_local = get_recipe("unified_v20", num_particles=8, z_dim=4, batch_size=8)
        _, od_local = rec_local.make_optimizers(g_local, d_local, rec_local.make_prior())
        pen_local = rec_local.make_critic_penalty(od_local)
        x_a = torch.randn(8, 4)
        x_b = torch.randn(8, 4)
        pen_val = pen_local(d_local, x_a, x_b)
        assert torch.isfinite(pen_val)
        # Unrelated critic must still raise TypeError
        try:
            pen_local(nn.Linear(4, 1), x_a, x_b)
        except TypeError:
            pass
        else:
            raise AssertionError("_verify_critic must reject unrelated critic module")
        return weakref.ref(d_local)

    d_ref = _build_and_release_critic()
    assert d_ref() is None, "UnifiedV20CriticPenalty._verify_critic leaked critic via closure cycle"


def test_spec_p_h2_hill_cap_and_signal_exempt_normal_bundle() -> None:
    """Spec P1/H2: causal Hill-Cap + soft outlier guard + normal-bundle/transport-ray floor exemption & invariants."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(202617)

    # 1. Causal Hill-Cap + soft outlier guard on low-D linear critic:
    #    - Below 0.85*kappa: lam_cap == 0 (pure gentle floor + tiny smooth outlier tail)
    #    - Above 0.85*kappa: smooth causal Hill ramp ex^2/(ex^2 + (0.30*kappa)^2), NEVER weakened by signal exemption!
    #    - At norm=1.0*kappa: much gentler than Pillar A's stiff beta=12..28 softplus wall.
    x_r = torch.randn((32, 2), generator=gen)
    x_f = x_r + torch.tensor([[3.0, 0.0]])  # Pure separation along e_1 = (1, 0)
    lin = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, 0.0]]))

    rec_h2 = UnifiedV20StepRecord()
    rec_h2.ema_push_res = 0.60
    rec_h2.ema_grad_sq = 0.70 ** 2  # < 0.85 * kappa -> lam_cap == 0
    rec_h2.grad_sq_initialized = True
    kern_h2 = _UnifiedV20PenaltyKernel(
        record=rec_h2, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    rec_old = UnifiedV20StepRecord()
    rec_old.ema_push_res = 0.60
    kern_old = _UnifiedV20PenaltyKernel(
        record=rec_old, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=False, h5_amort=False
    )
    p_h2, _ = kern_h2.penalty(lin, x_r, x_f, step=1)
    p_old, _ = kern_old.penalty(lin, x_r, x_f, step=1)
    # 3M (no_h2_exempt_lowd): Low-D (dim <= 16) uses exact isotropic R1 floor + 1.0*kappa kink guard
    # (matching legacy at lam_cap == 0, then engaging causal Hill-Cap cleanly above 0.85*kappa!).
    assert abs(float(p_h2.item()) - float(p_old.item())) < 1e-5, (
        f"3M low-D lam_cap==0 should match exact isotropic R1 floor + kink guard: {p_h2.item()} vs {p_old.item()}"
    )

    # Now set pre-update r_bar = 1.15 > 0.85 * kappa: Hill-Cap MUST engage at FULL isotropic strength even along e_1!
    rec_h2.ema_grad_sq = 1.15 ** 2
    rec_h2.grad_sq_initialized = True
    lin.zero_grad()
    p_cap, _ = kern_h2.penalty(lin, x_r, x_f, step=2)
    p_cap.backward()
    ex = 1.15 - 0.85
    lam_cap_expected = (ex * ex) / (ex * ex + 0.30 * 0.30)
    expected_cap_part = 0.5 * lam_cap_expected * 2.0
    assert float(p_cap.item()) >= expected_cap_part * 0.99, (
        f"lam_cap weakened by signal exemption: got {p_cap.item()}, expected >= {expected_cap_part}"
    )
    assert float(lin.weight.grad[0, 0].item()) > 0.45, "lam_cap gradient along e_1 must stay full isotropic!"

    # High-D image critic also retains Zero-Jensen Causal Hill-Cap (lam_cap) untouched above 0.85 * kappa!
    img_lin = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 1, bias=False))
    with torch.no_grad():
        img_lin[1].weight.zero_()
        img_lin[1].weight[0, 0] = 1.0
    xr_img = torch.randn((8, 3, 8, 8), generator=gen)
    xf_img = torch.randn((8, 3, 8, 8), generator=gen)
    rec_img = UnifiedV20StepRecord()
    rec_img.ema_push_res = 0.60
    rec_img.ema_grad_sq = 1.15 ** 2
    rec_img.grad_sq_initialized = True
    kern_img = _UnifiedV20PenaltyKernel(
        record=rec_img, coeff=1.0, kappa=1.0, lambda_floor=0.0, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    p_img, _ = kern_img.penalty(img_lin, xr_img, xf_img, step=1)
    assert torch.isfinite(p_img) and float(p_img.item()) > 0.05, f"high-D image Hill-Cap failed: {p_img.item()}"

    # 2. Signal-Exempt Normal-Bundle Projection exact controls across d=1, 2, 3, 6:
    # 2a. d == 2 off-equilibrium (g_off=1): zero floor drag along transport ray e_1, full floor along normal e_2!
    xr_sep = torch.zeros((32, 2))
    xr_sep[:, 1] = torch.linspace(-0.2, 0.2, 32)
    xf_sep = xr_sep + torch.tensor([[5.0, 0.0]])  # Exact ray e_i = (-1, 0) for all pairs
    basis_off = _build_signal_exempt_basis(
        xr_sep, xf_sep, ema_push_res_t=torch.tensor(0.50), is_conditioned=False, max_rank=1
    )
    g_ray = torch.tensor([[[1.0, 0.0]]]).expand(32, 1, 2)
    g_nrm = torch.tensor([[[0.0, 1.0]]]).expand(32, 1, 2)
    fl_ray = _apply_exact_signal_exempt_floor(g_ray, torch.ones(32), basis_off["q1_r"], basis_off["a1_r"])
    fl_nrm = _apply_exact_signal_exempt_floor(g_nrm, torch.ones(32), basis_off["q1_r"], basis_off["a1_r"])
    assert float(fl_ray.mean().item()) < 1e-4, f"d=2 off-eq transport ray not exempted: {fl_ray.mean().item()}"
    assert float(fl_nrm.mean().item()) > 0.999, f"d=2 off-eq normal floor weakened: {fl_nrm.mean().item()}"

    # 2b. d == 2 at equilibrium on continuous circle S^1 (g_off=0, g_cont=1):
    #     normal (radial) critic keeps ~100% floor, tangent component is exempted!
    th = torch.linspace(0.0, 2.0 * math.pi, 65)[:-1]
    x_ring = torch.stack((torch.cos(th), torch.sin(th)), dim=1)
    basis_ring = _build_signal_exempt_basis(
        x_ring, x_ring + 0.01 * torch.randn(x_ring.shape, generator=gen), ema_push_res_t=torch.tensor(0.05),
        is_conditioned=False, max_rank=1
    )
    g_rad = x_ring.unsqueeze(1)  # Unit radial normal to S^1
    g_tan = torch.stack((-torch.sin(th), torch.cos(th)), dim=1).unsqueeze(1)  # Unit tangent to S^1
    fl_rad = _apply_exact_signal_exempt_floor(g_rad, torch.ones(64), basis_ring["q1_r"], basis_ring["a1_r"])
    fl_tan = _apply_exact_signal_exempt_floor(g_tan, torch.ones(64), basis_ring["q1_r"], basis_ring["a1_r"])
    assert float(fl_rad.mean().item()) > 0.99, f"S^1 normal-bundle dissipation lost: {fl_rad.mean().item()}"
    assert float(fl_tan.mean().item()) < 0.01, f"S^1 tangent not exempted: {fl_tan.mean().item()}"

    # 2c. d == 2 at equilibrium on 0D/Dirac discrete atoms (dup_frac -> 1 -> g_cont == 0, g_off == 0): 100% isotropic!
    atoms = torch.tensor([[-1.0, 0.0], [1.0, 0.0]]).repeat(16, 1)
    basis_dirac = _build_signal_exempt_basis(
        atoms, atoms.clone(), ema_push_res_t=torch.tensor(0.05), is_conditioned=False, max_rank=1
    )
    assert float(basis_dirac["g_cont"].item()) == 0.0
    assert float(basis_dirac["a1_r"].abs().max().item()) == 0.0, "0D/Dirac equilibrium must stay 100% isotropic"

    # 2d. d == 1 stays 100% isotropic
    x1_r = torch.randn((16, 1), generator=gen)
    x1_f = x1_r + 3.0
    lin1 = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        lin1.weight.fill_(0.5)
    rec1 = UnifiedV20StepRecord()
    rec1.ema_push_res = 0.60
    rec1.ema_grad_sq = 0.25
    rec1.grad_sq_initialized = True
    k1 = _UnifiedV20PenaltyKernel(
        record=rec1, coeff=1.0, kappa=1.0, lambda_floor=0.05, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    p1, _ = k1.penalty(lin1, x1_r, x1_f, step=1)
    # Pure isotropic floor = 0.5 * 1.0 * 0.05 * (1.0 * 0.25 + 1.0 * 0.25) = 0.0125 (plus tiny outlier tail)
    assert float(p1.item()) >= 0.0125, f"d=1 must remain 100% isotropic: got {p1.item()}"

    # 2e. d == 6 (4 <= d <= 16) Gram-Schmidt rank <= 2 exempts span(t_i, e_i) while keeping full 4D normal complement
    x6_r = torch.zeros((32, 6))
    x6_r[:, 0] = torch.linspace(-1.0, 1.0, 32)  # tangent along axis 0
    x6_f = x6_r.clone()
    x6_f[:, 1] += 4.0  # transport ray along axis 1
    b6 = _build_signal_exempt_basis(
        x6_r, x6_f, ema_push_res_t=torch.tensor(0.60), is_conditioned=False, max_rank=2
    )
    e0 = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]).expand(32, 1, 6)
    e1 = torch.tensor([[[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]]).expand(32, 1, 6)
    e2 = torch.tensor([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]]).expand(32, 1, 6)
    assert float(_apply_exact_signal_exempt_floor(e0, torch.ones(32), b6["q1_r"], b6["a1_r"], b6["q2_r"], b6["a2_r"]).mean()) < 1e-4
    assert float(_apply_exact_signal_exempt_floor(e1, torch.ones(32), b6["q1_r"], b6["a1_r"], b6["q2_r"], b6["a2_r"]).mean()) < 1e-4
    assert float(_apply_exact_signal_exempt_floor(e2, torch.ones(32), b6["q1_r"], b6["a1_r"], b6["q2_r"], b6["a2_r"]).mean()) > 0.999

    # 2f. 50-decade scale safety & O(d) + translation invariance of signal-exempt basis
    xr_s = torch.randn((24, 4), generator=gen)
    xf_s = torch.randn((24, 4), generator=gen) + 2.0
    q_orth, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen))
    shift_4 = torch.randn((1, 4), generator=gen) * 50.0
    b_ref = _build_signal_exempt_basis(xr_s, xf_s, ema_push_res_t=torch.tensor(0.30), is_conditioned=False, max_rank=2)
    b_rot = _build_signal_exempt_basis(
        xr_s @ q_orth.T + shift_4, xf_s @ q_orth.T + shift_4, ema_push_res_t=torch.tensor(0.30), is_conditioned=False, max_rank=2
    )
    g_test = torch.randn((24, 1, 4), generator=gen)
    sq_t = g_test.square().sum(dim=-1).mean(dim=-1)
    fl_ref = _apply_exact_signal_exempt_floor(g_test, sq_t, b_ref["q1_r"], b_ref["a1_r"], b_ref["q2_r"], b_ref["a2_r"])
    fl_rot = _apply_exact_signal_exempt_floor(
        g_test @ q_orth.T, sq_t, b_rot["q1_r"], b_rot["a1_r"], b_rot["q2_r"], b_rot["a2_r"]
    )
    assert torch.allclose(fl_ref, fl_rot, atol=1e-4, rtol=1e-4), "signal-exempt floor broke O(d)/translation invariance"
    for sc in (1e-20, 1e20):
        b_sc = _build_signal_exempt_basis(
            xr_s * sc, xf_s * sc, ema_push_res_t=torch.tensor(0.30), is_conditioned=False, max_rank=2
        )
        fl_sc = _apply_exact_signal_exempt_floor(g_test, sq_t, b_sc["q1_r"], b_sc["a1_r"], b_sc["q2_r"], b_sc["a2_r"])
        assert torch.allclose(fl_ref, fl_sc, atol=1e-4, rtol=1e-4), f"50-decade scale parity failed at {sc}"

    # 3. High-D (d > 16) probe projection:
    #    - Strictly orthogonal to v_i when lam_cap == 0 and p_mem < 0.15
    #    - Free secant observer wakes up lam_cap > 0 on the next step for a steep ray-aligned linear critic!
    #    - Full isotropic whenever lam_cap > 0 or p_mem >= 0.15 (Stage-2 cov_floor NEVER weakened!).
    d_hi = 32
    xhi_r = torch.randn((16, d_hi), generator=gen) * 0.05
    xhi_f = xhi_r.clone()
    xhi_f[:, 0] -= 4.0  # Strong transport ray along axis 0
    lin_hi = nn.Linear(d_hi, 1, bias=False)
    with torch.no_grad():
        lin_hi.weight.zero_()
        lin_hi.weight[0, 0] = 5.0  # Steep gradient aligned purely with transport ray e_0!

    rec_hi = UnifiedV20StepRecord()
    rec_hi.ema_push_res = 0.60
    rec_hi.ema_grad_sq = 0.10
    rec_hi.grad_sq_initialized = True
    rec_hi.p_mem = 0.0
    k_hi = _UnifiedV20PenaltyKernel(
        record=rec_hi, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    # Step 1 (pre-update r_bar = 0.316 < 0.85, p_mem = 0): pure floor regime exempts ray e_0,
    # YET free secant observer detects ||grad|| = 5.0 along e_0 and raises ema_grad_sq above (0.85*kappa)^2!
    p_s1, _ = k_hi.penalty(lin_hi, xhi_r, xhi_f, step=1)
    assert math.sqrt(rec_hi.ema_grad_sq) > 0.85, (
        f"free secant observer failed to detect ray-aligned high-D slope: r_bar={math.sqrt(rec_hi.ema_grad_sq)}"
    )
    # Step 2 (pre-update r_bar > 0.85 -> lam_cap > 0): MUST switch to 100% full isotropic and cap ||grad|| = 5.0!
    p_s2, _ = k_hi.penalty(lin_hi, xhi_r, xhi_f, step=2)
    assert float(p_s2.item()) > 10.0 * float(p_s1.item()) and float(p_s2.item()) > 1.0, (
        f"High-D lam_cap failed to switch back to full isotropic: s1={p_s1.item()}, s2={p_s2.item()}"
    )

    # Verify p_mem >= 0.15 keeps probes 100% full isotropic even when lam_cap == 0!
    rec_hi_pm = UnifiedV20StepRecord()
    rec_hi_pm.ema_push_res = 0.60
    rec_hi_pm.ema_grad_sq = 0.10
    rec_hi_pm.grad_sq_initialized = True
    rec_hi_pm.p_mem = 0.30  # >= 0.15 -> MUST stay isotropic!
    k_hi_pm = _UnifiedV20PenaltyKernel(
        record=rec_hi_pm, coeff=1.0, kappa=1.0, lambda_floor=0.05, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    p_pm, _ = k_hi_pm.penalty(lin_hi, xhi_r, xhi_f, step=1)
    assert float(p_pm.item()) > 0.5, f"p_mem >= 0.15 weakened High-D isotropic floor: {p_pm.item()}"

    # Direct probe projection orthogonality check
    u_raw = [F.normalize(torch.randn((8, 32), generator=gen), dim=1)]
    q1_u = torch.zeros((8, 32))
    q1_u[:, 0] = 1.0
    u_proj, eff_d = _project_probes_signal_exempt(u_raw, q1=q1_u, a1=torch.ones(8))
    assert float((u_proj[0] * q1_u).sum(dim=1).abs().max().item()) < 1e-6
    assert torch.allclose(eff_d, torch.full((8,), 31.0))


def test_spec_p_h5_clockfree_amortization_bypass_kprobes_and_k2(monkeypatch) -> None:
    """Spec P2/H5: arc-length amortization, free gauge on skips, overrides, chord bypass, BN k_probes=2, low-D K=2."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(202618)

    # 1. Step 1 always fires -> settled interior skips 3 steps with FREE exact logit gauge & 0 D forwards -> step 5 fires w_acc=4!
    disc = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
    with torch.no_grad():
        for p in disc.parameters():
            p.mul_(0.15)  # Small gradient norm (< 0.55 * kappa) so h_lip = 1.0 in settled interior
        disc[-1].bias.fill_(0.80)  # Nonzero mean logit to verify exact free gauge gradient!
    recipe = get_recipe("unified_v20", num_particles=16, z_dim=2, batch_size=16)
    g_dummy = nn.Linear(2, 2)
    _, opt_d = recipe.make_optimizers(g_dummy, disc, recipe.make_prior())
    pen_fn = recipe.make_critic_penalty(opt_d, collect_stats=True)
    rec = opt_d.record

    xr = torch.randn((16, 2), generator=gen)
    xf = xr + 0.02 * torch.randn((16, 2), generator=gen)

    # Step 1: d_action_acc=4.0 forces immediate fire (w_acc=1.0), resets accumulators to 0
    dr1, df1 = disc(xr), disc(xf)
    rec.observe_margin_and_scale(dr1, df1, xr, xf)
    p1 = pen_fn(disc, xr, xf)
    assert torch.isfinite(p1)
    assert pen_fn.last_stats["fwad_skipped"] is False
    assert pen_fn.last_stats["w_acc"] == 1.0
    assert rec.d_action_acc == 0.0 and rec.d_amort_count == 0.0
    assert math.sqrt(rec.ema_grad_sq) < 0.55

    # Put record into settled safe interior: r_bar < 0.55*kappa, p_mem=0, ema_push_res=0.05 -> h_lip=1.0 -> threshold=4.0
    rec.ema_push_res = 0.05
    rec.p_mem = 0.0
    rec.ema_margin = 0.0
    rec.margin_initialized = True
    rec.observed_steps = 1

    # Steps 2, 3, 4 MUST skip fwAD with ZERO extra critic forward passes and exact FREE logit gauge!
    d_calls = [0]
    def _count_d(_m, _a, _o):
        d_calls[0] += 1
    hd = disc.register_forward_hook(_count_d)
    try:
        for expected_cnt in (1.0, 2.0, 3.0):
            disc.zero_grad(set_to_none=True)
            d_calls[0] = 0
            dr = disc(xr)
            df = disc(xf)
            rec.observe_margin_and_scale(dr, df, xr, xf)
            rec.ema_push_res = 0.05
            rec.p_mem = 0.0
            assert d_calls[0] == 2
            p_sk = pen_fn(disc, xr, xf)
            assert d_calls[0] == 2, f"H5 skipped step ran unexpected extra D.fwd calls: {d_calls[0] - 2}"
            assert pen_fn.last_stats["fwad_skipped"] is True
            assert pen_fn.last_stats["grad_mode"] == "fwad_amort_skip"
            assert pen_fn.last_stats["live_endpoints_reused"] is True
            assert rec.d_amort_count == expected_cnt
            assert math.isclose(rec.d_action_acc, expected_cnt, abs_tol=1e-9)
            expected_gauge = 0.5 * pen_fn.coefficient * pen_fn.regularizer.gamma_gauge * (
                0.5 * (dr.detach().float().mean() + df.detach().float().mean())
            ).square()
            assert math.isclose(float(p_sk.item()), float(expected_gauge.item()), rel_tol=1e-5)
            p_sk.backward()
            assert disc[-1].bias.grad is not None and abs(float(disc[-1].bias.grad.item())) > 1e-4

        # Step 5: cnt_new == 4.0 -> MUST fire with w_acc == 4.0 and reset d_action_acc = d_amort_count = 0.0!
        disc.zero_grad(set_to_none=True)
        dr = disc(xr)
        df = disc(xf)
        rec.observe_margin_and_scale(dr, df, xr, xf)
        rec.ema_push_res = 0.05
        rec.p_mem = 0.0
        p_fire = pen_fn(disc, xr, xf)
        assert pen_fn.last_stats["fwad_skipped"] is False
        assert pen_fn.last_stats["w_acc"] == 4.0
        assert rec.d_action_acc == 0.0 and rec.d_amort_count == 0.0
        p_fire.backward()
    finally:
        hd.remove()

    # 2. Immediate-fire overrides: |m_cur - ema_margin| > 0.50, shock_gate > 0, and scale shock!
    for override_name in ("margin_jump", "shock_gate", "scale_shock", "d_amort_cap_small_deff"):
        rec.d_action_acc = 0.0
        rec.d_amort_count = 0.0
        rec.ema_grad_sq = 0.04
        rec.grad_sq_initialized = True
        rec.ema_push_res = 0.05
        rec.p_mem = 0.0
        rec.ema_margin = 0.0
        rec.margin_initialized = True
        rec.ema_data_scale = 1.0
        rec.observed_steps = 5
        if hasattr(rec, "shock_gate"):
            delattr(rec, "shock_gate")
        if hasattr(rec, "d_couple_f"):
            delattr(rec, "d_couple_f")

        if override_name == "margin_jump":
            rec.observe_margin_and_scale(torch.full((16, 1), 1.0), torch.full((16, 1), 0.0), xr, xf)
            rec.ema_push_res = 0.05
            pen_fn(disc, xr, xf)
            assert pen_fn.last_stats["fwad_skipped"] is False, "margin jump > 0.50 must force immediate fwAD fire"
        elif override_name == "shock_gate":
            rec.shock_gate = 0.5
            pen_fn(disc, xr, xf)
            assert pen_fn.last_stats["fwad_skipped"] is False, "shock_gate > 0 must force immediate fwAD fire"
            delattr(rec, "shock_gate")
        elif override_name == "scale_shock":
            rec.observe_margin_and_scale(torch.zeros((16, 1)), torch.zeros((16, 1)), xr * 10.0, xf * 10.0)
            rec.ema_push_res = 0.05
            pen_fn(disc, xr * 10.0, xf * 10.0)
            assert pen_fn.last_stats["fwad_skipped"] is False, "10x scale shock must force immediate fwAD fire"
        else:
            rec.d_couple_f = 0.10
            rec.d_amort_count = 3.0
            rec.d_action_acc = 0.30
            pen_fn(disc, xr, xf)
            assert pen_fn.last_stats["fwad_skipped"] is False, "d_amort_count >= 4 must force fire even for tiny d_couple_f"
            assert pen_fn.last_stats["w_acc"] == 4.0
            delattr(rec, "d_couple_f")

    # 3. Deadband chord-Sinkhorn bypass when r_bar < 0.78*kappa and ema_push_res < 0.30
    chord_calls = [0]
    orig_chord = pen_fn.regularizer._build_geodesic_chord
    def _spy_chord(*args, **kwargs):
        chord_calls[0] += 1
        return orig_chord(*args, **kwargs)
    monkeypatch.setattr(pen_fn.regularizer, "_build_geodesic_chord", _spy_chord)

    rec.d_action_acc = 4.0
    rec.d_amort_count = 0.0
    rec.ema_grad_sq = 0.50 ** 2  # < 0.78
    rec.grad_sq_initialized = True
    rec.ema_push_res = 0.15  # < 0.30
    pen_fn(disc, xr, xf)
    assert chord_calls[0] == 0, "chord-Sinkhorn must bypass when r_bar < 0.78*kappa and ema_push_res < 0.30"

    rec.d_action_acc = 4.0
    rec.ema_grad_sq = 0.85 ** 2  # >= 0.78
    rec.ema_push_res = 0.15
    pen_fn(disc, xr, xf)
    assert chord_calls[0] == 1, "chord-Sinkhorn must engage when r_bar >= 0.78*kappa"

    # 4. BN k_probes cap: k=2 when has_batchnorm and b_r+b_f >= 32 (4 pen D.fwd), k=8 on small-batch b_r+b_f <= 16!
    bn_disc = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 1),
    )
    _, od_bn = recipe.make_optimizers(nn.Linear(4, 4), bn_disc, recipe.make_prior())
    pen_bn_on = recipe.make_critic_penalty(od_bn, collect_stats=True, h5_amort=True)
    pen_bn_off = recipe.make_critic_penalty(od_bn, collect_stats=True, h5_amort=False)
    x_img_16 = torch.randn((16, 3, 16, 16), generator=gen)
    xf_img_16 = torch.randn((16, 3, 16, 16), generator=gen)
    x_img_8 = x_img_16[:8]
    xf_img_8 = xf_img_16[:8]

    bn_fwds = [0]
    hb = bn_disc.register_forward_hook(lambda _m, _a, _o: bn_fwds.__setitem__(0, bn_fwds[0] + 1))
    try:
        # b_r + b_f = 32 >= 32 with live endpoints cached: 2 (live) + 2*2 (fwAD) = 6 total (4 pen fwds vs 16 when off!)
        od_bn.record.d_action_acc = 4.0
        bn_fwds[0] = 0
        _ = bn_disc(x_img_16), bn_disc(xf_img_16)
        pen_bn_on(bn_disc, x_img_16, xf_img_16)
        assert bn_fwds[0] - 2 == 4, f"expected 4 BN penalty D.fwd at b=16+16 (k=2), got {bn_fwds[0] - 2}"

        bn_fwds[0] = 0
        _ = bn_disc(x_img_16), bn_disc(xf_img_16)
        pen_bn_off(bn_disc, x_img_16, xf_img_16)
        assert bn_fwds[0] - 2 == 16, f"expected 16 BN penalty D.fwd with h5_amort=False (k=8), got {bn_fwds[0] - 2}"

        # Small-batch b_r + b_f = 16 <= 16 (smooth_vit regime): keeps k=8 (16 penalty fwds)
        od_bn.record.d_action_acc = 4.0
        bn_fwds[0] = 0
        _ = bn_disc(x_img_8), bn_disc(xf_img_8)
        pen_bn_on(bn_disc, x_img_8, xf_img_8)
        assert bn_fwds[0] - 2 == 16, f"expected 16 BN penalty D.fwd at small b=8+8 (k=8), got {bn_fwds[0] - 2}"
    finally:
        hb.remove()

    # 5. 3H-3: Low-D 4 < d <= 16 keeps exact GPU-vectorized eye(d) ("fwad_exact", use_lowd_k2=False) across all r_bar!
    disc8 = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    _, od8 = recipe.make_optimizers(nn.Linear(4, 4), disc8, recipe.make_prior())
    pen8 = recipe.make_critic_penalty(od8, collect_stats=True)
    x8_r = torch.randn((16, 8), generator=gen)
    x8_f = torch.randn((16, 8), generator=gen)

    # First step (grad_sq_initialized=False): uses exact eye(8)
    pen8(disc8, x8_r, x8_f)
    assert pen8.last_stats["grad_mode"] == "fwad_exact"

    # Settled r_bar < 0.78*kappa: 3H-3 keeps noise-free exact eye(8) ("fwad_exact")
    od8.record.d_action_acc = 4.0
    od8.record.ema_grad_sq = 0.40 ** 2
    od8.record.grad_sq_initialized = True
    pen8(disc8, x8_r, x8_f)
    assert pen8.last_stats["grad_mode"] == "fwad_exact"

    # Above boundary r_bar >= 0.78*kappa: stays on exact eye(8) ("fwad_exact")
    od8.record.d_action_acc = 4.0
    od8.record.ema_grad_sq = 0.82 ** 2
    pen8(disc8, x8_r, x8_f)
    assert pen8.last_stats["grad_mode"] == "fwad_exact"


def test_spec_p_fresh_process_checkpoint_continuation_across_h5_skip_fire_and_clockfree() -> None:
    """Exact fresh-process checkpoint continuation RIGHT ACROSS an H5 skip/fire boundary + clock-free invariance."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # 1. Fresh-process continuation across H5 skip -> skip -> fire(w_acc=4) -> skip boundary
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp, cp, rp, sp = tmp / "batches.pt", tmp / "ckpt.pt", tmp / "ref.pt", tmp / "res.pt"
        bg = torch.Generator().manual_seed(202620)
        # Compact 2D batches so settled interior triggers skips reliably
        batches = [torch.randn((32, 2), generator=bg) * 0.25 for _ in range(12)]
        torch.save(batches, bp)
        driver = f"""
import sys, torch
from torch import nn
sys.path.insert(0, {str(REPO_ROOT)!r})
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def make_tr(seed):
    g = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))
    d = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
    pr = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)
    init.deterministic_orthogonal_(g, seed=seed)
    init.deterministic_orthogonal_(d, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    with torch.no_grad():
        for p in d.parameters():
            p.mul_(0.25)
    r = get_recipe("unified_v20").replace(
        z_dim=2, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(r, g, d, prior=pr, seed=seed)

bs = torch.load({str(bp)!r}, weights_only=True)
if sys.argv[1] == "ref":
    tr = make_tr(0)
    # Step 0 fires (init d_action_acc=4.0), then enter settled interior so steps 1..2 skip!
    out0 = tr.step(bs[0], collect_stats=True)
    assert out0["penalty_stats"]["fwad_skipped"] is False
    rec = tr.opt_d.record
    rec.ema_push_res = 0.05
    rec.p_mem = 0.0
    rec.ema_grad_sq = 0.16
    rec.grad_sq_initialized = True
    out1 = tr.step(bs[1], collect_stats=True)
    rec.ema_push_res = 0.05
    out2 = tr.step(bs[2], collect_stats=True)
    assert out1["penalty_stats"]["fwad_skipped"] is True
    assert out2["penalty_stats"]["fwad_skipped"] is True
    assert rec.d_amort_count == 2.0, f"expected mid-cycle d_amort_count=2.0, got {{rec.d_amort_count}}"
    torch.save(tr.state_dict(), {str(cp)!r})

    modes = []
    w_accs = []
    for i in range(3, 10):
        tr.opt_d.record.ema_push_res = 0.05
        out_i = tr.step(bs[i], collect_stats=True)
        modes.append(out_i["penalty_stats"]["grad_mode"])
        w_accs.append(out_i["penalty_stats"]["w_acc"])
    assert "fwad_amort_skip" in modes, f"expected skips post-checkpoint: {{modes}}"
    assert any(w >= 2.0 for w in w_accs), f"expected amortized w_acc >= 2 fire post-checkpoint: {{w_accs}}"
    torch.save(
        {{
            "G": tr.G.state_dict(),
            "D": tr.D.state_dict(),
            "prior": tr.prior.state_dict(),
            "opt_g": tr.opt_g.state_dict(),
            "opt_d": tr.opt_d.state_dict(),
            "modes": modes,
            "w_accs": w_accs,
        }},
        {str(rp)!r},
    )
else:
    tr = make_tr(99)
    tr.load_state_dict(torch.load({str(cp)!r}, weights_only=False))
    assert tr.opt_d.record.d_amort_count == 2.0
    modes = []
    w_accs = []
    for i in range(3, 10):
        tr.opt_d.record.ema_push_res = 0.05
        out_i = tr.step(bs[i], collect_stats=True)
        modes.append(out_i["penalty_stats"]["grad_mode"])
        w_accs.append(out_i["penalty_stats"]["w_acc"])
    torch.save(
        {{
            "G": tr.G.state_dict(),
            "D": tr.D.state_dict(),
            "prior": tr.prior.state_dict(),
            "opt_g": tr.opt_g.state_dict(),
            "opt_d": tr.opt_d.state_dict(),
            "modes": modes,
            "w_accs": w_accs,
        }},
        {str(sp)!r},
    )
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"ref failed:\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"res failed:\n{p2.stderr}"
        ra = torch.load(rp, weights_only=False)
        rb = torch.load(sp, weights_only=False)
        assert ra["modes"] == rb["modes"]
        assert ra["w_accs"] == rb["w_accs"]

        def _assert_nested_eq(a, b, path=""):
            if isinstance(a, torch.Tensor):
                assert isinstance(b, torch.Tensor) and torch.equal(a, b), f"tensor mismatch at {path}"
            elif isinstance(a, dict):
                assert isinstance(b, dict) and set(a.keys()) == set(b.keys()), f"keys mismatch at {path}"
                for kk in a:
                    _assert_nested_eq(a[kk], b[kk], f"{path}.{kk}")
            elif isinstance(a, (list, tuple)):
                assert type(a) is type(b) and len(a) == len(b), f"seq mismatch at {path}"
                for idx, (xa, xb) in enumerate(zip(a, b)):
                    _assert_nested_eq(xa, xb, f"{path}[{idx}]")
            else:
                assert a == b, f"value mismatch at {path}: {a!r} != {b!r}"

        for k in ("G", "D", "prior", "opt_g", "opt_d"):
            _assert_nested_eq(ra[k], rb[k], k)

    # 2. Clock-free horizon invariance (total_steps=50 vs 5000) across H5 skip/fire boundaries (bit-exact!)
    def _mk_cf(total_steps: int) -> GANTrainer:
        g = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2))
        d = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        pr = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)
        init.deterministic_orthogonal_(g, seed=0)
        init.deterministic_orthogonal_(d, seed=1)
        init.deterministic_orthogonal_(pr, seed=2)
        with torch.no_grad():
            for p in d.parameters():
                p.mul_(0.25)
        r = get_recipe("unified_v20").replace(
            z_dim=2, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=total_steps
        )
        return GANTrainer(r, g, d, prior=pr, seed=0)

    t50, t5000 = _mk_cf(50), _mk_cf(5000)
    cg = torch.Generator().manual_seed(999)
    seen_skip = False
    for step_idx in range(8):
        batch = torch.randn((32, 2), generator=cg) * 0.25
        if step_idx >= 1:
            t50.opt_d.record.ema_push_res = 0.05
            t5000.opt_d.record.ema_push_res = 0.05
        o50 = t50.step(batch, collect_stats=True)
        o5000 = t5000.step(batch, collect_stats=True)
        assert o50["penalty_stats"]["grad_mode"] == o5000["penalty_stats"]["grad_mode"]
        if o50["penalty_stats"]["fwad_skipped"]:
            seen_skip = True
    assert seen_skip, "clock-free test must traverse at least one H5 skip step"
    for k in t50.D.state_dict():
        assert torch.equal(t50.D.state_dict()[k], t5000.D.state_dict()[k])
    for k in t50.G.state_dict():
        assert torch.equal(t50.G.state_dict()[k], t5000.G.state_dict()[k])
    assert t50.opt_d.record.d_action_acc == t5000.opt_d.record.d_action_acc
    assert t50.opt_d.record.d_amort_count == t5000.opt_d.record.d_amort_count


def test_phase3b_r4_codim_g_thin_tiling_and_r3_off_manifold_h5_floor() -> None:
    """Phase 3B R4 + R3 #4: codim-0 vs S^1 g_thin gate, b_r>512 tiled 2-NN/1-NN exactness, & off-manifold H5 floor."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(202639)

    # 1. R4.1 g_thin codimension gate: ~1.0 on thin S^1_R curve, 0.0 on codim-0 Gaussian clusters / 2D square / 8D Gaussian!
    th = torch.linspace(0.0, 2.0 * math.pi, 129)[:-1]
    x_s1 = torch.stack((torch.cos(th), torch.sin(th)), dim=1)
    b_s1 = _build_signal_exempt_basis(
        x_s1, x_s1 + 0.01 * torch.randn(x_s1.shape, generator=gen),
        ema_push_res_t=torch.tensor(0.05), is_conditioned=False, max_rank=1,
    )
    assert float(b_s1["g_thin"].item()) > 0.99, f"S^1_R must keep g_thin~1.0: {b_s1['g_thin'].item()}"
    assert float(b_s1["a1_r"].mean().item()) > 0.99

    # 16-cluster 2D Gaussian blobs (ring16-like codim-0): MUST stay 100% isotropic at equilibrium!
    ang16 = (torch.randint(0, 16, (512,), generator=gen).float() / 16.0) * (2.0 * math.pi)
    x_ring16 = torch.stack((torch.cos(ang16), torch.sin(ang16)), dim=-1) * 4.0 + 0.15 * torch.randn((512, 2), generator=gen)
    b_ring16 = _build_signal_exempt_basis(
        x_ring16, x_ring16 + 0.05 * torch.randn((512, 2), generator=gen),
        ema_push_res_t=torch.tensor(0.05), is_conditioned=False, max_rank=1,
    )
    assert float(b_ring16["g_thin"].item()) == 0.0, f"ring16 2D Gaussian blobs must have g_thin==0, got {b_ring16['g_thin'].item()}"
    assert float(b_ring16["a1_r"].abs().max().item()) == 0.0, "codim-0 blobs at equilibrium must stay 100% isotropic"

    # 2D uniform square & 8D isotropic Gaussian: g_thin == 0.0!
    for x_codim0, label in (
        (torch.empty((256, 2)).uniform_(-1.0, 1.0, generator=gen), "2D square"),
        (torch.randn((256, 8), generator=gen), "8D Gaussian"),
    ):
        b_c0 = _build_signal_exempt_basis(
            x_codim0, x_codim0 + 0.02 * torch.randn(x_codim0.shape, generator=gen),
            ema_push_res_t=torch.tensor(0.05), is_conditioned=False, max_rank=(2 if x_codim0.shape[1] >= 4 else 1),
        )
        assert float(b_c0["g_thin"].item()) == 0.0, f"{label} must have g_thin==0, got {b_c0['g_thin'].item()}"
        assert float(b_c0["a1_r"].abs().max().item()) == 0.0, f"{label} must stay 100% isotropic at equilibrium"

    # Off-manifold 2D Gaussian blobs still keep 100% g_off transport-ray exemption even when g_thin == 0.0!
    x_blob_r = 0.2 * torch.randn((128, 2), generator=gen)
    x_blob_f = x_blob_r + torch.tensor([[6.0, 0.0]])
    b_blob_off = _build_signal_exempt_basis(
        x_blob_r, x_blob_f, ema_push_res_t=torch.tensor(0.50), is_conditioned=False, max_rank=1,
    )
    assert float(b_blob_off["g_thin"].item()) == 0.0
    g_ray = torch.tensor([[[1.0, 0.0]]]).expand(128, 1, 2)
    g_nrm = torch.tensor([[[0.0, 1.0]]]).expand(128, 1, 2)
    assert float(_apply_exact_signal_exempt_floor(g_ray, torch.ones(128), b_blob_off["q1_r"], b_blob_off["a1_r"]).mean()) < 1e-2
    assert float(_apply_exact_signal_exempt_floor(g_nrm, torch.ones(128), b_blob_off["q1_r"], b_blob_off["a1_r"]).mean()) > 0.99

    # 2. R4.2 + C6.2 Tiled b_r = 1200 > 1024 bit-exact parity against untiled torch.cdist reference
    xr_t = torch.randn((1200, 3), generator=gen)
    xf_t = torch.randn((1200, 3), generator=gen) + 1.5
    b_tiled = _build_signal_exempt_basis(
        xr_t, xf_t, ema_push_res_t=torch.tensor(0.40), is_conditioned=False, max_rank=1
    )
    mean_r = xr_t.mean(dim=0, keepdim=True)
    fr_c, ff_c = xr_t - mean_r, xf_t - mean_r
    c_sc = torch.maximum(fr_c.abs().amax(), ff_c.abs().amax()).clamp_min(1e-38)
    fr_u, ff_u = fr_c / c_sc, ff_c / c_sc
    d_rr_ref = torch.cdist(fr_u, fr_u, p=2.0)
    d_rr_ref.fill_diagonal_(float("inf"))
    _, top2_ref = torch.topk(d_rr_ref, k=2, dim=1, largest=False)
    d_rf_ref = torch.cdist(fr_u, ff_u, p=2.0)
    _, nn_rf_ref = d_rf_ref.min(dim=1)
    _, nn_fr_ref = d_rf_ref.min(dim=0)
    assert torch.equal(b_tiled["nn_rr"], top2_ref[:, 0]), "tiled 2-NN nn_rr mismatch"
    assert torch.equal(b_tiled["nn_rf"], nn_rf_ref), "tiled 1-NN nn_rf mismatch"
    assert torch.equal(b_tiled["nn_fr"], nn_fr_ref), "tiled 1-NN nn_fr mismatch"
    assert float(b_tiled["g_thin"].item()) == 0.0

    # 3. R3 #4 Off-manifold H5 headroom floor (ema_push_res=0.50):
    #    skips in flat interior (r_bar < 0.40*k, p_mem=0, m_jump<=0.35), fires IMMEDIATELY on r_bar>=0.55*k / p_mem>=0.05 / m_jump>0.35!
    disc = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
    with torch.no_grad():
        for p in disc.parameters():
            p.mul_(0.10)
    recipe = get_recipe("unified_v20", num_particles=16, z_dim=2, batch_size=16)
    _, opt_d = recipe.make_optimizers(nn.Linear(2, 2), disc, recipe.make_prior())
    pen_fn = recipe.make_critic_penalty(opt_d, collect_stats=True)
    rec = opt_d.record
    xr_h5 = torch.randn((16, 2), generator=gen)
    xf_h5 = xr_h5 + 3.0

    # Flat off-manifold interior -> MUST skip!
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    rec.ema_grad_sq = 0.20 ** 2  # r_bar = 0.20 < 0.40 * kappa -> h_lip_floor = 0.35 -> threshold = 2.05
    rec.grad_sq_initialized = True
    rec.ema_margin = 0.0
    rec.margin_initialized = True
    rec.d_action_acc = 0.0
    rec.d_amort_count = 0.0
    rec.observed_steps = 5
    dr = disc(xr_h5)
    df = disc(xf_h5)
    rec.observe_margin_and_scale(dr, df, xr_h5, xf_h5)
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    pen_fn(disc, xr_h5, xf_h5)
    assert pen_fn.last_stats["fwad_skipped"] is True, "R3 #4 off-manifold flat interior should skip H5"

    # Immediate fire checks: r_bar >= 0.55*k, p_mem >= 0.05, m_jump > 0.35!
    for case_name in ("r_bar_hi", "p_mem_hi", "m_jump_hi"):
        rec.d_action_acc = 0.0
        rec.d_amort_count = 0.0
        rec.ema_push_res = 0.50
        rec.p_mem = 0.0
        rec.ema_grad_sq = 0.20 ** 2
        rec.grad_sq_initialized = True
        rec.ema_margin = 0.0
        rec.margin_initialized = True
        rec.observed_steps = 5
        if case_name == "r_bar_hi":
            rec.ema_grad_sq = 0.85 ** 2
            rec.observe_margin_and_scale(torch.zeros((16, 1)), torch.zeros((16, 1)), xr_h5, xf_h5)
        elif case_name == "p_mem_hi":
            rec.p_mem = 0.06
            rec.observe_margin_and_scale(torch.zeros((16, 1)), torch.zeros((16, 1)), xr_h5, xf_h5)
        else:
            rec.observe_margin_and_scale(torch.full((16, 1), 0.40), torch.zeros((16, 1)), xr_h5, xf_h5)
        rec.ema_push_res = 0.50
        if case_name == "p_mem_hi":
            rec.p_mem = 0.06
        pen_fn(disc, xr_h5, xf_h5)
        assert pen_fn.last_stats["fwad_skipped"] is False, f"R3 #4 failed to immediately fire on {case_name}"


def test_phase3c_c4_fused_probe_proj_c5_jtanh_bn_gauge_and_c6_ema6(monkeypatch) -> None:
    """Phase 3C C4+C5+C6.1: 1-pass probe proj (0 roll for dim>=32), j_tanh saturation/reversal, BN gauge reuse, & _ema6_t."""
    from particlegan._unified_v20.penalty import _project_probes_signal_exempt

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026311)

    # Reference implementation of _project_probes_signal_exempt
    def _ref_proj(probes, q1, a1, q2=None, a2=None):
        b_p, dim = int(q1.shape[0]), int(q1.shape[1])
        full1 = a1 >= 0.9999
        part1 = (a1 > 0.0) & (~full1)
        c1 = torch.where(part1, 1.0 - torch.sqrt((1.0 - a1).clamp_min(0.0)), torch.zeros_like(a1)).unsqueeze(1)
        has_q2 = q2 is not None and a2 is not None
        if has_q2:
            full2 = a2 >= 0.9999
            part2 = (a2 > 0.0) & (~full2)
            c2 = torch.where(part2, 1.0 - torch.sqrt((1.0 - a2).clamp_min(0.0)), torch.zeros_like(a2)).unsqueeze(1)
        else:
            full2 = torch.zeros_like(full1)
            c2 = None
        af = (full1 | full2).unsqueeze(1)
        f1c, f2c = full1.unsqueeze(1), full2.unsqueeze(1)
        pf = []
        for k, pk in enumerate(probes):
            uo = pk.reshape(b_p, dim).float()
            uf = torch.where(f1c, uo - (uo * q1).sum(dim=1, keepdim=True) * q1, uo)
            if has_q2:
                uf = torch.where(f2c, uf - (uf * q2).sum(dim=1, keepdim=True) * q2, uf)
            for prev in pf:
                uf = uf - (uf * prev).sum(dim=1, keepdim=True) * prev
            nf = uf.norm(dim=1, keepdim=True)
            uf = torch.where(nf > 1e-8, uf / nf.clamp_min(1e-8), uo)
            pf.append(torch.where(af, uf, uo))
        out = []
        for u in pf:
            uo = u - c1 * (u * q1).sum(dim=1, keepdim=True) * q1
            if has_q2:
                uo = uo - c2 * (uo * q2).sum(dim=1, keepdim=True) * q2
            out.append(uo.reshape(probes[0].shape))
        return out

    # 1. C4 exact parity across dim=(8, 64, 256), k_eff=(1, 2), has_q2=(False, True), mixed full/part/zero rows, & 0 roll for dim>=32
    for dim in (8, 64, 256):
        b_p = 6
        q1 = torch.randn((b_p, dim), generator=gen)
        q1 = q1 / q1.norm(dim=1, keepdim=True)
        q2 = torch.randn((b_p, dim), generator=gen)
        q2 = q2 - (q2 * q1).sum(dim=1, keepdim=True) * q1
        q2 = q2 / q2.norm(dim=1, keepdim=True)
        a1 = torch.tensor([1.0, 1.0, 0.5, 0.25, 0.0, 0.0])
        a2 = torch.tensor([0.0, 1.0, 1.0, 0.4, 0.6, 0.0])
        for k_eff in (1, 2):
            for use_q2 in (False, True):
                probes = [torch.randn((b_p, dim), generator=gen) for _ in range(k_eff)]
                probes = [p / p.norm(dim=1, keepdim=True) for p in probes]
                probes_snap = [p.clone() for p in probes]
                ref_out = _ref_proj(probes, q1, a1, q2 if use_q2 else None, a2 if use_q2 else None)
                if dim >= 32:
                    orig_roll = torch.roll
                    monkeypatch.setattr(torch, "roll", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("torch.roll must not run for dim>=32")))
                    try:
                        got_out, eff_d = _project_probes_signal_exempt(
                            probes, q1=q1, a1=a1, q2=q2 if use_q2 else None, a2=a2 if use_q2 else None
                        )
                    finally:
                        monkeypatch.setattr(torch, "roll", orig_roll)
                else:
                    got_out, eff_d = _project_probes_signal_exempt(
                        probes, q1=q1, a1=a1, q2=q2 if use_q2 else None, a2=a2 if use_q2 else None
                    )
                for p_after, p_before in zip(probes, probes_snap):
                    assert torch.equal(p_after, p_before), "probes must never be mutated in-place"
                for g_p, r_p in zip(got_out, ref_out):
                    assert torch.allclose(g_p, r_p, atol=1e-5, rtol=1e-4), f"C4 mismatch dim={dim}, k={k_eff}, q2={use_q2}"
                assert eff_d.shape == (b_p,)

    # 2. C5 j_tanh deep saturation skip vs sign-reversal fire + BN/batch-state allow_gauge_reuse (0 extra D fwds!)
    class _BNBatchStateCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, 3, padding=1, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(8, 1),
            )
            self.batch_buf = torch.zeros(8, 1)  # Triggers has_batch_state=True!
            self.fwd_calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.fwd_calls += 1
            return self.net(x)

    disc_bn = _BNBatchStateCritic()
    with torch.no_grad():
        for p in disc_bn.parameters():
            p.mul_(0.10)
    recipe = get_recipe("unified_v20", num_particles=16, z_dim=4, batch_size=8)
    _, opt_d = recipe.make_optimizers(nn.Linear(4, 4), disc_bn, recipe.make_prior())
    pen_fn = recipe.make_critic_penalty(opt_d, collect_stats=True)
    rec = opt_d.record
    xr_bn = torch.randn((8, 3, 8, 8), generator=gen)
    xf_bn = xr_bn + 2.5

    # (a) Deep sigmoid saturation: m_bar=10 -> m=18 gives j_tanh ~ 0.053 < 0.35 -> H5 MUST skip AND reuse live endpoints (0 extra D fwds!)
    data_sc_bn = float(xr_bn.reshape(8, -1).square().sum(dim=-1).mean().sqrt().item())
    rec.ema_data_scale = data_sc_bn
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    rec.ema_grad_sq = 0.20 ** 2
    rec.grad_sq_initialized = True
    rec.ema_margin = 10.0
    rec.margin_initialized = True
    rec.d_action_acc = 0.0
    rec.d_amort_count = 0.0
    rec.observed_steps = 5
    disc_bn.train()
    disc_bn.fwd_calls = 0
    live_pair = (disc_bn(xr_bn), disc_bn(xf_bn))
    assert disc_bn.fwd_calls == 2 and all(t.requires_grad for t in live_pair)
    # Feed saturated logits (margin=18.0 vs ema_margin=10.0)
    rec.observe_margin_and_scale(torch.full((8, 1), 9.0), torch.full((8, 1), -9.0), xr_bn, xf_bn)
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    pen_val = pen_fn(disc_bn, xr_bn, xf_bn)
    assert pen_fn.last_stats["fwad_skipped"] is True, "C5 j_tanh deep saturation (10->18) must skip H5"
    assert pen_fn.last_stats["live_endpoints_reused"] is True, "C5 allow_gauge_reuse must reuse live d_loss endpoints on BN/batch-state skip"
    assert disc_bn.fwd_calls == 2, f"expected 0 extra D forwards on BN H5 skip, got {disc_bn.fwd_calls - 2}"
    assert pen_val.requires_grad

    # (b) Sign reversal (ema_margin=10.0 -> margin=-10.0): j_tanh ~ 7.89 >> 0.50 -> H5 MUST fire immediately!
    rec.d_action_acc = 0.0
    rec.d_amort_count = 0.0
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    rec.ema_grad_sq = 0.20 ** 2
    rec.grad_sq_initialized = True
    rec.ema_margin = 10.0
    rec.margin_initialized = True
    rec.observed_steps = 6
    rec.observe_margin_and_scale(torch.full((8, 1), -5.0), torch.full((8, 1), 5.0), xr_bn, xf_bn)
    rec.ema_push_res = 0.50
    rec.p_mem = 0.0
    pen_fn(disc_bn, xr_bn, xf_bn)
    assert pen_fn.last_stats["fwad_skipped"] is False, "C5 j_tanh sign reversal (+10 -> -10) must fire H5 immediately"

    # 3. C6.1 persistent packed [6] _ema6_t stays alive across observe + flush cycles (0 re-allocations!)
    rec6 = UnifiedV20StepRecord()
    rl6, fl6 = torch.full((8, 1), 0.5), torch.full((8, 1), -0.5)
    x6r, x6f = torch.randn((8, 2), generator=gen), torch.randn((8, 2), generator=gen)
    rec6.observe_margin_and_scale(rl6, fl6, x6r, x6f)
    assert rec6._ema6_t is not None and rec6._ema6_t.shape == (6,)
    assert rec6._ema_push_res_t is not None
    ema6_id_0 = id(rec6._ema6_t)
    rec6._flush_ema_scalars()
    assert rec6._ema_push_res_t is None
    assert rec6._ema6_t is not None and id(rec6._ema6_t) == ema6_id_0
    rec6.observe_margin_and_scale(rl6, fl6, x6r, x6f)
    assert id(rec6._ema6_t) == ema6_id_0, "C6.1 _ema6_t must be reused across steps with 0 re-allocations"


def test_unified_v20_phase3d_m2_stage2_r1_p1_minimax_d1_h5_mid_and_d3_dedup() -> None:
    """Phase 3D 3D-M2 + 3D-P1 + D1 + D3: non-BN vs BN Stage-2 R1, tiled minimax diff=0, H5 mid-band 1-skip cap, observe_scale dedup."""
    from particlegan._unified_v20.loss import _UnifiedV20CouplingBase

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026341)

    # 1. 3D-M2: Restore 8e1c5aed8 has_batchnorm-gated Stage-2 Covariant R1 + packed [4] smoothstep exactness!
    def _ss(u: float) -> float:
        t = max(0.0, min(1.0, u))
        return t * t * (3.0 - 2.0 * t)

    rec_m2 = UnifiedV20StepRecord()
    rec_m2._critic_spatial_cap = 1.0
    rec_m2.ema_push_res = 0.10
    rec_m2.p_mem = 0.45
    rec_m2.ema_margin = 0.05
    rec_m2.margin_initialized = True
    rec_m2.ema_grad_sq = 0.20 ** 2
    rec_m2.grad_sq_initialized = True
    kern_m2 = _UnifiedV20PenaltyKernel(record=rec_m2, coeff=1.0, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=True)
    s_b = torch.tensor(0.20 ** 2)
    cvar = torch.tensor(0.25)

    # (a) Non-BN critic (has_batchnorm=False): strong 52.0 / 0.32 Stage-2 R1 activates cleanly at ema_margin=0.05!
    lam_nonbn = float(
        kern_m2._compute_zero_jensen_hill_lambda(s_b, img_floor=0.005, coord_var=cvar, has_batchnorm=False).item()
    )
    lip_c = math.sqrt((0.20 ** 2) * 0.25)
    raw_ref_nb = (
        52.0 * 1.0 * _ss((0.35 - 0.10) / 0.15) * _ss((0.45 - 0.18) / 0.27)
        * (1.0 - _ss((-0.05 - 0.02) / 0.03)) * _ss((lip_c - 0.0060) / 0.0045) * 0.25
    )
    exp_nonbn = 0.005 + raw_ref_nb / (1.0 + (raw_ref_nb * (0.20 ** 2)) / 0.32)
    assert abs(lam_nonbn - exp_nonbn) < 1e-5, f"3D-M2 non-BN Stage-2 R1 mismatch: got {lam_nonbn}, exp {exp_nonbn}"

    # (b) BN critic (has_batchnorm=True): stays at pure img_floor when ema_margin=0.05 < 0.30, bounded 0.60/0.20 at m=0.50!
    rec_m2.ema_grad_sq = 0.20 ** 2
    lam_bn_lo = float(
        kern_m2._compute_zero_jensen_hill_lambda(s_b, img_floor=0.005, coord_var=cvar, has_batchnorm=True).item()
    )
    assert abs(lam_bn_lo - 0.005) < 1e-6, f"3D-M2 BN Stage-2 R1 must stay 0 when margin<0.30, got {lam_bn_lo}"

    rec_m2.ema_margin = 0.50
    rec_m2.ema_grad_sq = 0.50 ** 2
    s_b2 = torch.tensor(0.50 ** 2)
    lam_bn_hi = float(
        kern_m2._compute_zero_jensen_hill_lambda(s_b2, img_floor=0.005, coord_var=cvar, has_batchnorm=True).item()
    )
    lip_bn = math.sqrt((0.50 ** 2) * 0.25)
    raw_ref_bn = (
        0.60 * 1.0 * _ss((0.35 - 0.10) / 0.15) * _ss((0.45 - 0.25) / 0.40)
        * _ss((0.50 - 0.30) / 0.25) * _ss((lip_bn - 0.12) / 0.12) * 0.25
    )
    exp_bn_hi = 0.005 + raw_ref_bn / (1.0 + (raw_ref_bn * (0.50 ** 2)) / 0.20)
    assert abs(lam_bn_hi - exp_bn_hi) < 1e-5 and lam_bn_hi < 0.25 * lam_nonbn

    # (c) Non-BN starved negative margin (-0.10) shuts Stage-2 off cleanly!
    rec_m2.ema_margin = -0.10
    rec_m2.ema_grad_sq = 0.20 ** 2
    lam_starved = float(
        kern_m2._compute_zero_jensen_hill_lambda(s_b, img_floor=0.005, coord_var=cvar, has_batchnorm=False).item()
    )
    assert abs(lam_starved - 0.005) < 1e-6, f"3D-M2 starved non-BN margin must shut Stage-2 off, got {lam_starved}"

    # 2. 3D-P1: Exact tiled min-max squaring matches Prim MST with diff == 0.0 at n=128, 256, 300!
    def _prim_mst_max(d_mat: torch.Tensor) -> torch.Tensor:
        n_v = int(d_mat.shape[0])
        in_t = torch.zeros(n_v, dtype=torch.bool)
        in_t[0] = True
        min_e = d_mat[0].clone()
        mw = d_mat.new_zeros(())
        for _ in range(n_v - 1):
            w, nxt = min_e.masked_fill(in_t, float("inf")).min(dim=0)
            mw = torch.maximum(mw, w)
            in_t[nxt] = True
            min_e = torch.minimum(min_e, d_mat[nxt])
        return mw

    for n_pts in (128, 256, 300):
        pts = torch.randn((n_pts, 4), generator=gen)
        d_mat = torch.cdist(pts, pts, p=2.0)
        got_m = _UnifiedV20CouplingBase._minimax_persistence_max(d_mat)
        ref_m = _prim_mst_max(d_mat)
        assert float((got_m - ref_m).abs().item()) == 0.0, f"3D-P1 minimax mismatch at n={n_pts}"

    # 3. 3E-D1: Safety-audited spatial-only (dim > 16) H5 mid-band 1-skip/1-fire cap & deep-saturation m_jump guard!
    rec_d1 = UnifiedV20StepRecord()
    kern_d1 = _UnifiedV20PenaltyKernel(record=rec_d1, coeff=1.0, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=True)
    xr1_hi = torch.randn((4, 32), generator=gen)
    xf1_hi = torch.randn((4, 32), generator=gen)
    xr1_lo = torch.randn((4, 8), generator=gen)
    xf1_lo = torch.randn((4, 8), generator=gen)

    # (a) Mid-band r_bar=0.65 in [0.55, 0.82):
    #     - Spatial/high-D (dim=32 > 16): strict 1-skip/1-fire (NEVER 2 consecutive skips!)
    #     - Low-D (dim=8 <= 16): fires immediately (tight 0.55*kappa floor!)
    rec_d1.ema_grad_sq = 0.65 ** 2
    rec_d1.grad_sq_initialized = True
    rec_d1.ema_push_res = 0.30
    rec_d1.p_mem = 0.0
    rec_d1.ema_margin = 0.5
    rec_d1.margin_initialized = True
    rec_d1.d_action_acc = 0.0
    rec_d1.d_amort_count = 0.0
    rec_d1.observed_steps = 10
    f1, _, _, _, _ = kern_d1._step_h5_amort_gate(xr1_hi, xf1_hi, (), allow_live_reuse=False)
    f2, w2, _, _, _ = kern_d1._step_h5_amort_gate(xr1_hi, xf1_hi, (), allow_live_reuse=False)
    assert (f1 is False) and (f2 is True) and (w2 == 2.0), f"3E-D1 spatial mid-band must be strict 1-skip/1-fire, got {(f1, f2, w2)}"

    rec_d1.d_action_acc = 0.0
    rec_d1.d_amort_count = 0.0
    f_lo, w_lo, _, _, _ = kern_d1._step_h5_amort_gate(xr1_lo, xf1_lo, (), allow_live_reuse=False)
    assert (f_lo is True) and (w_lo == 1.0), f"3E-D1 low-D dim<=16 must fire immediately at r_bar=0.65, got {(f_lo, w_lo)}"

    # (b) Above 0.82*kappa OR p_mem >= 0.05: 0% skip (fires every step even for dim=32!)
    for r_hi, pm_hi in ((0.83, 0.0), (0.65, 0.06)):
        rec_d1.ema_grad_sq = r_hi ** 2
        rec_d1.p_mem = pm_hi
        rec_d1.d_action_acc = 0.0
        rec_d1.d_amort_count = 0.0
        fire_now, _, _, _, _ = kern_d1._step_h5_amort_gate(xr1_hi, xf1_hi, (), allow_live_reuse=False)
        assert fire_now is True, f"D1 must fire immediately at r_bar={r_hi}, p_mem={pm_hi}"

    # (c) Deep same-sign saturation m_jump relaxation: skips ONLY when r_bar<0.35*k & |ema_m|>2.0 & same-sign!
    for r_v, em_v, mc_v, exp_fire in (
        (0.20, 3.0, 9.0, False),   # deep same-sign saturation + flat critic -> relaxes m_jump & skips
        (0.20, 1.0, 9.0, True),    # near equilibrium (|ema_m|<=2.0) -> NO relaxation -> fires
        (0.20, 3.0, -9.0, True),   # sign flip -> NO relaxation -> fires
        (0.45, 3.0, 9.0, True),    # r_bar >= 0.35*k -> NO relaxation -> fires
    ):
        rec_d1.ema_grad_sq = r_v ** 2
        rec_d1.grad_sq_initialized = True
        rec_d1.ema_push_res = 0.30
        rec_d1.p_mem = 0.0
        rec_d1.ema_margin = em_v
        rec_d1.margin_initialized = True
        rec_d1._step_margin_observed = True
        rec_d1._step_margin_cur_val = mc_v
        rec_d1._step_margin_jump_val = 0.80  # > 0.50 raw jump!
        rec_d1.d_action_acc = 0.0
        rec_d1.d_amort_count = 0.0
        got_fire, _, _, _, _ = kern_d1._step_h5_amort_gate(xr1_hi, xf1_hi, (), allow_live_reuse=False)
        assert got_fire is exp_fire, f"D1 deep-sat guard mismatch for (r={r_v}, em={em_v}, mc={mc_v}): got {got_fire}"

    # 4. D3: observe_scale weakref+version dedup (skips exact duplicate, re-runs on mutation, 0 tensor retention!)
    rec_d3 = UnifiedV20StepRecord()
    rec_d3.observed_steps = 3
    rec_d3.ema_data_scale = 1.0
    rec_d3.ema_push_res = 0.5
    xa = torch.randn((8, 4), generator=gen)
    xb = torch.randn((8, 4), generator=gen)
    rec_d3.observe_scale(xa, xb)
    sc_after_1 = rec_d3.ema_data_scale
    pr_after_1 = rec_d3.ema_push_res
    # Identical (xa, xb) at same observed_steps -> deduped (0 EMA double-stepping!)
    rec_d3.observe_scale(xa, xb)
    assert rec_d3.ema_data_scale == sc_after_1 and rec_d3.ema_push_res == pr_after_1
    # In-place mutation increments _version -> MUST NOT falsely dedup!
    xa.mul_(3.0)
    rec_d3.observe_scale(xa, xb)
    assert rec_d3.ema_data_scale != sc_after_1, "in-place tensor mutation must invalidate observe_scale dedup"
    # Deepcopy and load_state_dict clear _last_observe_scale_key; weakref holds ZERO strong ref!
    assert copy.deepcopy(rec_d3)._last_observe_scale_key is None
    sd_d3 = rec_d3.state_dict()
    rec_d3_rest = UnifiedV20StepRecord()
    rec_d3_rest._last_observe_scale_key = ("stale",)
    rec_d3_rest.load_state_dict(sd_d3)
    assert rec_d3_rest._last_observe_scale_key is None
    ref_xa = weakref.ref(xa)
    del xa, xb
    assert ref_xa() is None, "observe_scale dedup key must not retain strong tensor references"


def test_unified_v20_phase3f_m1_wide_psn_h5_guard_and_p1_exact_exempt(monkeypatch) -> None:
    """Phase 3F 3F-M1 + 3F-P1: wide non-BN PSN critics never H5-skip (stops Arm C sawtooth); fwad_exact retains signal-exempt basis."""
    import particlegan._unified_v20.penalty as p20

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026361)

    # 1. 3F-M1: Wide non-BN per-sample-norm spatial critic (spatial_cap > 0, has_psn=True, has_bn=False)
    #    MUST fire fwAD every step (w_acc=1.0), even when r_bar=0.02 & p_mem=0.0 & ema_push_res=0.05!
    #    Meanwhile BN, NoNorm, and narrow GN (spatial_cap=0.0, Arm B) still skip cleanly under H5.
    xr_sp = torch.randn((4, 32), generator=gen)
    xf_sp = torch.randn((4, 32), generator=gen)
    for has_psn, has_bn, sp_cap, exp_fire in (
        (True, False, 1.0, True),    # Wide GN ResNet (Arm C) -> 0% H5 skip (always fires!)
        (True, False, 0.0, True),    # 3I-2: Narrow GN/ViT non-BN PSN -> 0% H5 skip (preserves cos_ror!)
        (True, True, 1.0, False),    # BN critic -> H5 skip untouched
        (False, False, 1.0, False),  # NoNorm / DCGAN critic -> H5 skip untouched
        (False, False, 0.0, False),  # MLP critic -> H5 skip untouched
    ):
        rec_f = UnifiedV20StepRecord()
        rec_f._critic_has_per_sample_norm = has_psn
        rec_f._critic_has_batchnorm = has_bn
        rec_f._critic_spatial_cap = sp_cap
        rec_f.ema_grad_sq = 0.02 ** 2
        rec_f.grad_sq_initialized = True
        rec_f.ema_push_res = 0.05
        rec_f.p_mem = 0.0
        rec_f.ema_margin = 0.05
        rec_f.margin_initialized = True
        rec_f.d_action_acc = 0.0
        rec_f.d_amort_count = 0.0
        rec_f.observed_steps = 10
        kern_f = _UnifiedV20PenaltyKernel(
            record=rec_f, coeff=1.0, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=True
        )
        got_fire, got_w, _, _, _ = kern_f._step_h5_amort_gate(xr_sp, xf_sp, (), allow_live_reuse=False)
        assert got_fire is exp_fire, (
            f"3F-M1 H5 guard mismatch for (psn={has_psn}, bn={has_bn}, cap={sp_cap}): got {(got_fire, got_w)}"
        )
        if exp_fire:
            assert got_w == 1.0

    # 2. 3M (no_h2_exempt_lowd): Low-D (dim <= 16) skips _build_signal_exempt_basis completely (exact isotropic R1 floor),
    #    while high-D (dim > 16) retains signal-exemption on BN/NoNorm/MLP critics (protecting five_word & dcgan_r256)!
    calls = [0]
    orig_build = p20._build_signal_exempt_basis

    def _counted_build(*args, **kwargs):
        calls[0] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(p20, "_build_signal_exempt_basis", _counted_build)

    critic_v = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    xr_v = torch.randn((16, 8), generator=gen)
    xf_v = torch.randn((16, 8), generator=gen)
    rec = UnifiedV20StepRecord()
    kern = _UnifiedV20PenaltyKernel(
        record=rec, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    for st_i, r_val in ((1, 1.10), (2, 0.60)):
        rec.ema_grad_sq = r_val ** 2
        rec.grad_sq_initialized = True
        rec.p_mem = 0.0
        calls[0] = 0
        pv, _ = kern.penalty(critic_v, xr_v, xf_v, step=st_i)
        assert torch.isfinite(pv) and calls[0] == 0, f"3M low-D fwad_exact must NOT call _build_signal_exempt_basis at r_bar={r_val}"

    critic_i = nn.Sequential(nn.Flatten(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
    xr_i = torch.randn((8, 1, 4, 4), generator=gen)
    xf_i = torch.randn((8, 1, 4, 4), generator=gen)
    rec.ema_grad_sq = 0.40 ** 2
    calls[0] = 0
    pi, _ = kern.penalty(critic_i, xr_i, xf_i, step=3)
    assert torch.isfinite(pi) and calls[0] == 0, "3M low-D image (dim<=16) must NOT call _build_signal_exempt_basis"

    critic_hi = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    xr_hi32 = torch.randn((16, 32), generator=gen)
    xf_hi32 = torch.randn((16, 32), generator=gen)
    rec.ema_grad_sq = 0.40 ** 2
    rec.p_mem = 0.0
    calls[0] = 0
    phi, _ = kern.penalty(critic_hi, xr_hi32, xf_hi32, step=4)
    assert torch.isfinite(phi) and calls[0] == 1, "3M high-D (dim>16) must KEEP signal-exempt basis active!"


def test_unified_v20_phase3g_m1_wide_psn_signal_exempt_parity() -> None:
    """Phase 3G 3G-M1 (Law 2.4): wide non-BN PSN critics never exempt q1 transport ray in pure floor regime."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for has_psn, has_bn, sp_cap, exp_exempt in (
        (True, False, 1.0, False),  # Wide GN ResNet (Arm A/C) -> full-ray fwAD R1 (NEVER exempt q1!)
        (True, False, 0.0, False),  # 3I-2: Narrow GN/ViT non-BN PSN -> full-ray fwAD R1 (never exempt q1!)
        (True, True, 1.0, True),    # BN DCGAN -> signal-exempt untouched
        (False, False, 1.0, True),  # NoNorm DCGAN -> signal-exempt untouched
        (False, False, 0.0, True),  # MLP -> signal-exempt untouched
    ):
        rec_g = UnifiedV20StepRecord()
        rec_g._critic_has_per_sample_norm = has_psn
        rec_g._critic_has_batchnorm = has_bn
        rec_g._critic_spatial_cap = sp_cap
        rec_g.ema_grad_sq = 0.05 ** 2
        rec_g.grad_sq_initialized = True
        rec_g.p_mem = 0.0
        rec_g.observed_steps = 20
        kern_g = _UnifiedV20PenaltyKernel(
            record=rec_g, coeff=1.0, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=True
        )
        got = kern_g._highd_can_signal_exempt_host()
        assert got is exp_exempt, (
            f"3G-M1 _highd_can_signal_exempt_host mismatch for (psn={has_psn}, bn={has_bn}, cap={sp_cap}): got {got}"
        )


def test_unified_v20_phase3h_3_lowd_geometry_and_convex_kink_guard(monkeypatch) -> None:
    """Phase 3H 3H-3: low-D max_rank=1, convex partition-of-unity kink guard at 1.0*kappa, & high-D 1.45*kappa preservation."""
    import torch.nn.functional as F
    import particlegan._unified_v20.penalty as p20

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026383)

    # 1. 3M (no_h2_exempt_lowd): dim=6 fwad_exact skips _build_signal_exempt_basis completely (0 calls),
    #    while high-D dim=32 retains max_rank=1 signal-exempt basis!
    seen_ranks: list[int] = []
    orig_build = p20._build_signal_exempt_basis

    def _spy_build(*args, **kwargs):
        seen_ranks.append(int(kwargs.get("max_rank", -1)))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(p20, "_build_signal_exempt_basis", _spy_build)
    d6 = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
    rec6 = UnifiedV20StepRecord()
    rec6.ema_grad_sq = 0.40 ** 2
    rec6.grad_sq_initialized = True
    kern6 = _UnifiedV20PenaltyKernel(
        record=rec6, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=True
    )
    xr6 = torch.randn((16, 6), generator=gen)
    xf6 = torch.randn((16, 6), generator=gen)
    p6, stats6 = kern6.penalty(d6, xr6, xf6, step=1, collect_stats=True)
    assert torch.isfinite(p6) and stats6["grad_mode"] == "fwad_exact"
    assert seen_ranks == [], f"3M low-D fwad_exact must skip _build_signal_exempt_basis, got {seen_ranks}"

    d32 = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    rec6.ema_grad_sq = 0.40 ** 2
    rec6.d_action_acc = 4.0
    xr32_s = torch.randn((16, 32), generator=gen)
    xf32_s = torch.randn((16, 32), generator=gen)
    p32, _ = kern6.penalty(d32, xr32_s, xf32_s, step=2, collect_stats=True)
    monkeypatch.undo()
    assert torch.isfinite(p32) and seen_ranks == [1], f"3M high-D dim>16 must keep max_rank=1 signal-exempt, got {seen_ranks}"

    # 2. 3H-3 + 3J-3 (U4_pou_k100_w50): Partition-of-Unity vector kink/outlier guard at 1.0*kappa (beta >= 10.0):
    #    - dim <= 16: w_out = 1.0 - 0.80 * lam_cap (< 5e-4 leakage at norm=0.80, strong clamping at norm=1.30)
    #    - dim > 16:  w_out = 0.50 - 0.30 * lam_cap (0.50 at lam_cap=0, 0.35 at lam_cap=0.50, joining 0.20 as lam_cap->1!)
    rec_c = UnifiedV20StepRecord()
    rec_c.ema_grad_sq = 0.50 ** 2
    rec_c.grad_sq_initialized = True
    kern_c = _UnifiedV20PenaltyKernel(
        record=rec_c, coeff=1.0, kappa=1.0, lambda_floor=0.0, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    d_dummy = torch.zeros((8, 1))
    sq_lo = torch.full((8,), 0.80 ** 2)
    sq_hi = torch.full((8,), 1.30 ** 2)
    xr32 = torch.randn((8, 32), generator=gen)

    # Low-D dim=6 at norm=0.80 (lam_cap == 0): leakage < 5e-4
    p_lo, _ = kern_c._finish_vector_penalty(
        xr6[:8], d_dummy, d_dummy, sq_lo, sq_lo, None,
        coefficient=1.0, eff_beta=4.0, collect_stats=False, grad_mode="fwad_exact",
    )
    exp_lo = float(F.softplus(torch.tensor(0.80 - 1.0), beta=10.0).square().item())
    assert abs(float(p_lo.item()) - exp_lo) < 1e-5 and float(p_lo.item()) < 5e-4

    # Low-D dim=6 at norm=1.30 (lam_cap == 0): full w_out = 1.0 clamping!
    rec_c.ema_grad_sq = 0.50 ** 2
    p_hi, _ = kern_c._finish_vector_penalty(
        xr6[:8], d_dummy, d_dummy, sq_hi, sq_hi, None,
        coefficient=1.0, eff_beta=4.0, collect_stats=False, grad_mode="fwad_exact",
    )
    exp_hi = float(F.softplus(torch.tensor(1.30 - 1.0), beta=10.0).square().item())
    assert abs(float(p_hi.item()) - exp_hi) < 1e-4 and float(p_hi.item()) > 0.08

    # High-D dim=32 at norm=1.30, lam_cap == 0 (r_bar=0.50): w_out = 0.50 at 1.0*kappa, beta >= 10.0!
    rec_c.ema_grad_sq = 0.50 ** 2
    p_hd0, _ = kern_c._finish_vector_penalty(
        xr32, d_dummy, d_dummy, sq_hi, sq_hi, None,
        coefficient=1.0, eff_beta=4.0, collect_stats=False, grad_mode="fwad_debiased",
    )
    exp_hd0 = 0.50 * exp_hi
    assert abs(float(p_hd0.item()) - exp_hd0) < 1e-4, f"3J-3 dim>16 lam=0 mismatch: {p_hd0.item()} vs {exp_hd0}"

    # High-D dim=32 at norm=1.30, lam_cap == 0.50 (r_bar=1.15): lam_cap * sq + (0.50 - 0.30*0.50) * sp(1.30-1.0, b=10)^2!
    rec_c.ema_grad_sq = 1.15 ** 2
    rec_c.grad_sq_initialized = True
    p_hd1, _ = kern_c._finish_vector_penalty(
        xr32, d_dummy, d_dummy, sq_hi, sq_hi, None,
        coefficient=1.0, eff_beta=4.0, collect_stats=False, grad_mode="fwad_debiased",
    )
    exp_hd1 = 0.50 * (1.30 ** 2) + (0.50 - 0.30 * 0.50) * exp_hi
    assert abs(float(p_hd1.item()) - exp_hd1) < 1e-4, f"3J-3 dim>16 PoU continuity mismatch: {p_hd1.item()} vs {exp_hd1}"

    # Verify H2 signal-exempt floor is preserved on _finish_vector_penalty when lambda_floor > 0
    rec_fl = UnifiedV20StepRecord()
    rec_fl.ema_grad_sq = 0.50 ** 2
    rec_fl.grad_sq_initialized = True
    kern_fl = _UnifiedV20PenaltyKernel(
        record=rec_fl, coeff=1.0, kappa=1.0, lambda_floor=0.05, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
    )
    p_fl_ex, _ = kern_fl._finish_vector_penalty(
        xr6[:8], d_dummy, d_dummy, sq_lo, sq_lo, None,
        coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_exact",
        sq_floor_r=torch.zeros_like(sq_lo), sq_floor_f=torch.zeros_like(sq_lo),
    )
    rec_fl.ema_grad_sq = 0.50 ** 2
    p_fl_full, _ = kern_fl._finish_vector_penalty(
        xr6[:8], d_dummy, d_dummy, sq_lo, sq_lo, None,
        coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_exact",
    )
    assert float(p_fl_full.item()) - float(p_fl_ex.item()) > 0.03, "3J-3 must preserve H2 signal-exempt floor"


def test_unified_v20_phase3m_no_h2_exempt_lowd_and_restored_h5_parity(monkeypatch) -> None:
    """Phase 3M (no_h2_exempt_lowd): low-D uses exact isotropic floor (0 basis calls) + restored H5; high-D keeps H2 exempt & 3I-2."""
    import particlegan._unified_v20.penalty as p20

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(20263130)

    # 1. Low-D (dim=2 <= 16) pure transport-ray critic: exact isotropic floor (fl == sq, NEVER exempts e_1)
    #    AND zero _build_signal_exempt_basis calls, while Hill-Cap + 3J-3 PoU + H5 amortization all remain active!
    calls = [0]
    orig_build = p20._build_signal_exempt_basis

    def _spy_build(*args, **kwargs):
        calls[0] += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(p20, "_build_signal_exempt_basis", _spy_build)
    lin2 = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        lin2.weight.copy_(torch.tensor([[0.60, 0.0]]))
    xr2 = torch.randn((16, 2), generator=gen)
    xf2 = xr2 + torch.tensor([[4.0, 0.0]])  # Pure separation along e_1
    rec2 = UnifiedV20StepRecord()
    rec2.ema_push_res = 0.60
    rec2.ema_grad_sq = 0.40 ** 2
    rec2.grad_sq_initialized = True
    kern2 = _UnifiedV20PenaltyKernel(
        record=rec2, coeff=1.0, kappa=1.0, lambda_floor=0.05, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=True
    )
    p2, _ = kern2.penalty(lin2, xr2, xf2, step=1)
    # Exact isotropic floor contribution: 0.5 * 1.0 * 0.05 * (1 + 1) * 0.60^2 = 0.0180 (plus tiny softplus tail)
    assert calls[0] == 0, f"3M low-D must never invoke _build_signal_exempt_basis, got {calls[0]}"
    assert float(p2.item()) >= 0.0175, f"3M low-D isotropic R1 floor weakened: {p2.item()}"

    # 2. Restored 2285feb1 H5 amortization on low-D (dim=8 <= 16): skips 3 steps on-manifold, fires w_acc=4.0 on step 4,
    #    AND skips off-manifold flat interior via h_lip_floor!
    rec_h = UnifiedV20StepRecord()
    kern_h = _UnifiedV20PenaltyKernel(
        record=rec_h, coeff=1.0, kappa=1.0, lambda_floor=0.005, h2_hill=True, h5_amort=True
    )
    xr8 = torch.randn((4, 8), generator=gen)
    xf8 = torch.randn((4, 8), generator=gen)
    rec_h.ema_grad_sq = 0.20 ** 2
    rec_h.grad_sq_initialized = True
    rec_h.ema_push_res = 0.35
    rec_h.p_mem = 0.0
    rec_h.ema_margin = 0.2
    rec_h.margin_initialized = True
    rec_h.d_action_acc = 0.0
    rec_h.d_amort_count = 0.0
    rec_h.observed_steps = 10
    f_off, w_off, _, _, _ = kern_h._step_h5_amort_gate(xr8, xf8, (), allow_live_reuse=False)
    assert f_off is False and w_off == 0.0, f"3M must restore 2285feb1 low-D off-manifold h_lip_floor skip: {(f_off, w_off)}"

    rec_h.ema_push_res = 0.05
    rec_h.d_action_acc = 0.0
    rec_h.d_amort_count = 0.0
    for expected_cnt in (1.0, 2.0, 3.0):
        f_on, w_on, _, _, _ = kern_h._step_h5_amort_gate(xr8, xf8, (), allow_live_reuse=False)
        assert f_on is False and w_on == 0.0 and rec_h.d_amort_count == expected_cnt
    f_on4, w_on4, _, _, _ = kern_h._step_h5_amort_gate(xr8, xf8, (), allow_live_reuse=False)
    assert f_on4 is True and w_on4 == 4.0 and rec_h.d_amort_count == 0.0

    # 3. High-D (dim=32 > 16): keeps signal-exempt floor ON for MLP/BN/NoNorm and OFF for non-BN per-sample-norm (3I-2)!
    d32 = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
    xr32 = torch.randn((16, 32), generator=gen)
    xf32 = torch.randn((16, 32), generator=gen)
    for is_psn, is_bn, exp_calls in ((False, False, 1), (True, True, 1), (True, False, 0)):
        rec32 = UnifiedV20StepRecord()
        rec32._critic_has_per_sample_norm = is_psn
        rec32._critic_has_batchnorm = is_bn
        rec32.ema_grad_sq = 0.40 ** 2
        rec32.grad_sq_initialized = True
        rec32.p_mem = 0.0
        kern32 = _UnifiedV20PenaltyKernel(
            record=rec32, coeff=1.0, kappa=1.0, lambda_floor=0.005, gamma_gauge=0.0, chord_weight=0.0, h2_hill=True, h5_amort=False
        )
        calls[0] = 0
        p32, _ = kern32.penalty(d32, xr32, xf32, step=1)
        assert torch.isfinite(p32) and calls[0] == exp_calls, (
            f"3M high-D signal-exempt mismatch for (psn={is_psn}, bn={is_bn}): got {calls[0]}, exp {exp_calls}"
        )
    monkeypatch.undo()







