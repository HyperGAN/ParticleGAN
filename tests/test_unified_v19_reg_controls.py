"""CPU-only invariant and semantic control tests for unified_v19 regression fixes (R-A1b, R-A2)."""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from particlegan import get_recipe
from particlegan._unified_v19.optimizer import (
    _CRITIC_WHOLE_FLIP_FLOOR,
    _CRITIC_WHOLE_SEVERE_FLOOR,
    _critic_frob_equil_mult,
    _critic_frob_equil_mult_t,
    _schatten32_inv_ratio_t,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_v19_critic_opt(
    d_mod: nn.Module,
    *,
    lr: float = 0.014,
    d_lr_mult: float = 1.5,
    smoothing: float = 0.0,
):
    g_dummy = nn.Linear(4, 4, bias=False)
    recipe = get_recipe(
        "unified_v19",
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
        _, od = _make_v19_critic_opt(d_mod, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
        _, od = _make_v19_critic_opt(d_mod, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
    _, od_w = _make_v19_critic_opt(d_wide, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
    _, od_b = _make_v19_critic_opt(d_bnc, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
            _, od = _make_v19_critic_opt(d_m, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
        _, odl = _make_v19_critic_opt(dl, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        _, odc = _make_v19_critic_opt(dc, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
    _, od1 = _make_v19_critic_opt(d1, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    _, od2 = _make_v19_critic_opt(d2, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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
    _, od = _make_v19_critic_opt(d_mod, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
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
    _, od_c = _make_v19_critic_opt(d_conv, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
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
    rec, opt_d = _make_v19_critic_opt(head, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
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
    r = get_recipe("unified_v19", lr=0.014, d_lr_mult=1.5, optimizer_smoothing=0.0061, num_particles=64, z_dim=4, batch_size=32)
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
        assert p_full["od"]["unified_v19_equil"] == p_res["od"]["unified_v19_equil"]
        assert p_full["od"]["unified_v19_equil"]["critic_flip_gain"] < 0.50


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

        _, od_f = _make_v19_critic_opt(d_fast, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
        _, od_s = _make_v19_critic_opt(d_slow, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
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

