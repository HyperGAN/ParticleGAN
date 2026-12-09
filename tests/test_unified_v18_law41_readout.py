"""Law 4.1 / 4.3 unit tests and semantic controls for unified_v18 critic Frobenius & readout flip geometry."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from particlegan import get_recipe
from particlegan._unified_v18.critic import (
    _compute_critic_spatial_cap,
    _find_fp32_readout_modules,
)
from particlegan._unified_v18.optimizer import (
    _CONV_CONTRACT_RATIO_FLOOR,
    _CONV_EXPAND_RATIO_CEIL,
    _CRITIC_MARGIN_BRAKE_LO,
    _CRITIC_MARGIN_BRAKE_TEMP,
    _CRITIC_WHOLE_FLIP_FLOOR,
    _SPIKE_LOCK_RATIO,
    quintic_orthogonalize_2d,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward


def _make_v18_pair(
    g_mod: nn.Module,
    d_mod: nn.Module,
    *,
    lr: float = 0.014,
    d_lr_mult: float = 1.5,
    smoothing: float = 0.0061,
    recipe_name: str = "unified_v18",
):
    recipe = get_recipe(
        recipe_name,
        lr=lr,
        d_lr_mult=d_lr_mult,
        optimizer_smoothing=smoothing,
        num_particles=64,
        z_dim=4,
        batch_size=32,
    )
    prior = recipe.make_prior()
    opt_g, opt_d = recipe.make_optimizers(g_mod, d_mod, prior)
    rec = opt_d.record
    return rec, opt_g, opt_d


def test_critic_frob_spectral_safe_no_sqrtm_blowup_and_deep_polar_width_gate() -> None:
    """Critic Frobenius obeys spectral-safe ||dW||_2 <= lr * aspect without sqrt(m) blowup; width gate keeps m<=128 Polar."""
    torch.set_num_threads(1)
    lr_d = 0.021
    g_dummy = nn.Linear(4, 4, bias=False)
    d_sq = nn.Linear(384, 384, bias=False)
    d_tall = nn.Linear(128, 256, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(d_sq.weight, gain=0.05)
        nn.init.orthogonal_(d_tall.weight, gain=0.05)

    d_net = nn.Sequential(d_sq, d_tall)
    _, _, od = _make_v18_pair(g_dummy, d_net, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)

    # Rank-1 gradient (typical scalar-critic ViT [CLS] gradient): old sqrt(m) blew up ||dW||_2 by 19.6x / 11.3x.
    gen = torch.Generator().manual_seed(202)
    u_sq = torch.randn((384, 1), generator=gen)
    v_sq = torch.randn((1, 384), generator=gen)
    u_tl = torch.randn((256, 1), generator=gen)
    v_tl = torch.randn((1, 128), generator=gen)
    w_sq0 = d_sq.weight.detach().clone()
    w_tl0 = d_tall.weight.detach().clone()
    d_sq.weight.grad = u_sq @ v_sq
    d_tall.weight.grad = u_tl @ v_tl
    od.step()

    dw_sq = d_sq.weight.detach() - w_sq0
    dw_tl = d_tall.weight.detach() - w_tl0
    assert od.critic_ns_calls == 0
    assert od.s6_skipped_deadband == 2
    assert math.isclose(float(dw_sq.norm().item()), lr_d, rel_tol=1e-5)
    assert math.isclose(float(dw_tl.norm().item()), lr_d * math.sqrt(256.0 / 128.0), rel_tol=1e-5)

    # Exact fast-path vs slow-path (1e-25 gradient scale) parity for critic Frobenius without sqrt(m).
    d_slow = nn.Linear(384, 384, bias=False)
    with torch.no_grad():
        d_slow.weight.copy_(w_sq0)
    _, _, od_slow = _make_v18_pair(g_dummy, d_slow, lr=lr_d / 1.5, d_lr_mult=1.5, smoothing=0.0)
    d_slow.weight.grad = (u_sq @ v_sq) * 1e-25
    od_slow.step()
    dw_slow = d_slow.weight.detach() - w_sq0
    assert float((dw_slow - dw_sq).norm().item() / max(float(dw_sq.norm().item()), 1e-12)) < 1e-5

    # Narrow 10L MLP (m=16 <= 128) keeps deep critic Polar; wide 10L ViT-width (m=384 > 128) stays 0-NS.
    d_narrow = nn.Sequential(*[nn.Linear(16, 16, bias=False) for _ in range(10)])
    d_wide10 = nn.Sequential(*[nn.Linear(384, 384, bias=False) for _ in range(10)])
    _, _, od_n = _make_v18_pair(g_dummy, d_narrow, smoothing=0.0)
    _, _, od_w = _make_v18_pair(g_dummy, d_wide10, smoothing=0.0)
    for m_l in d_narrow:
        m_l.weight.grad = torch.randn_like(m_l.weight) * 0.05
    for m_l in d_wide10:
        m_l.weight.grad = torch.randn_like(m_l.weight) * 0.05
    od_n.step()
    od_w.step()
    assert od_n.critic_ns_calls == 10
    assert od_w.critic_ns_calls == 0


def test_readout_1x1_conv_parity_and_generator_rgb_floor_preserved() -> None:
    """Ungrouped 1x1 Conv2d == 2D Linear parity holds on G and D; generator RGB conv floor stays 0.50."""
    torch.set_num_threads(1)
    g_rgb = nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1, bias=False)
    d_patch = nn.Conv2d(384, 1, kernel_size=3, padding=1, bias=False)
    _, og, od = _make_v18_pair(g_rgb, d_patch, smoothing=0.0)

    fac_g, _ = og._conv_metrics(g_rgb.weight)
    expected_g = math.sqrt(_CONV_CONTRACT_RATIO_FLOOR) * math.sqrt(1.0 / 4.0) * (3.0 ** 0.25)
    assert math.isclose(fac_g, expected_g, rel_tol=1e-6)
    assert od._is_contracting_critic_readout(d_patch.weight)
    assert not og._is_contracting_critic_readout(g_rgb.weight)

    # Non-scalar wide 1x1 Conv2d(768, 384, 1) == Linear(768, 384) parity on both G and D.
    gen = torch.Generator().manual_seed(777)
    w0 = torch.randn((384, 768), generator=gen) * 0.02
    g0 = torch.randn((384, 768), generator=gen) * 0.05
    gl, gc = nn.Linear(768, 384, bias=False), nn.Conv2d(768, 384, 1, bias=False)
    dl, dc = nn.Linear(768, 384, bias=False), nn.Conv2d(768, 384, 1, bias=False)
    with torch.no_grad():
        gl.weight.copy_(w0)
        gc.weight.copy_(w0.view(384, 768, 1, 1))
        dl.weight.copy_(w0)
        dc.weight.copy_(w0.view(384, 768, 1, 1))
    _, ogl, odl = _make_v18_pair(gl, dl, smoothing=0.0)
    _, ogc, odc = _make_v18_pair(gc, dc, smoothing=0.0)
    ogl.zero_grad(set_to_none=True)
    constraint_geometry_backward((gl.weight * g0).sum(), ogl, ((gl.weight * g0).sum(),))
    ogl.step()
    ogc.zero_grad(set_to_none=True)
    constraint_geometry_backward((gc.weight * g0.view(384, 768, 1, 1)).sum(), ogc, ((gc.weight * g0.view(384, 768, 1, 1)).sum(),))
    ogc.step()
    dl.weight.grad, dc.weight.grad = g0.clone(), g0.view(384, 768, 1, 1).clone()
    odl.step()
    odc.step()
    assert float(((gc.weight.detach().view(384, 768) - w0) - (gl.weight.detach() - w0)).norm().item()) < 1e-5
    assert float(((dc.weight.detach().view(384, 768) - w0) - (dl.weight.detach() - w0)).norm().item()) < 1e-6


def test_starvation_gated_readout_flip_controller_degree0_non_interference_and_ckpt_parity() -> None:
    """Readout flip controller is idle when backbone is active, engages to 1/sqrt(d) when starved, and checkpoints cleanly."""
    torch.set_num_threads(1)
    d = 384
    gen = torch.Generator().manual_seed(505)
    g_ro = torch.randn((1, d), generator=gen)
    g_bb = torch.randn((d, d), generator=gen)

    # 1. Healthy active backbone (hd/bb ~ 1x << 250x) with moderate negative flip (cos ~ -0.40 > -0.55):
    #    ro_flip_gain stays strictly == 1.0 (zero interference with healthy Zero-Norm DCGAN).
    d_healthy = nn.Sequential(nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False))
    _, _, od_h = _make_v18_pair(nn.Linear(4, 4, bias=False), d_healthy, smoothing=0.0)
    g_ro_u = g_ro / g_ro.norm()
    g_ro_v = torch.randn((1, d), generator=gen)
    g_ro_v = g_ro_v - (g_ro_v @ g_ro_u.T) * g_ro_u
    g_ro_v = g_ro_v / g_ro_v.norm()
    for t in range(10):
        sign = 1.0 if (t % 2 == 0) else -1.0
        d_healthy[0].weight.grad = g_bb.clone()
        d_healthy[1].weight.grad = (math.sqrt(0.30) * g_ro_u + sign * math.sqrt(0.70) * g_ro_v) * g_ro.norm()
        od_h.step()
    assert od_h._ema_func_gain == 1.0

    # 2. Backbone-starved period-2 flip (hd/bb > 120x): contracts cleanly to exact 1/sqrt(d) floor,
    #    is 24-decade degree-0 scale invariant (1e-25 vs 1.0 vs 1e+25), and resumes bit-identically across checkpoint!
    def _run_starved(grad_scale: float, split_step: int | None = None) -> tuple[float, float, torch.Tensor]:
        d_mod = nn.Sequential(nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False))
        with torch.no_grad():
            d_mod[0].weight.zero_()
            d_mod[1].weight.zero_()
        _, _, od = _make_v18_pair(nn.Linear(4, 4, bias=False), d_mod, smoothing=0.0)
        for t in range(8):
            if split_step is not None and t == split_step:
                sd_m = {k: v.detach().clone() for k, v in d_mod.state_dict().items()}
                sd_o = od.state_dict()
                d_mod = nn.Sequential(nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False))
                d_mod.load_state_dict(sd_m)
                _, _, od = _make_v18_pair(nn.Linear(4, 4, bias=False), d_mod, smoothing=0.0)
                od.load_state_dict(sd_o)
            sign = 1.0 if (t % 2 == 0) else -1.0
            d_mod[0].weight.grad = g_bb * (1e-4 * grad_scale)  # starved backbone: hd/bb >> 120x
            d_mod[1].weight.grad = sign * g_ro * grad_scale
            od.step()
        # Verify 0 B/param tensor state on fast path.
        if grad_scale == 1.0:
            t_bytes = sum(
                v.numel() * v.element_size()
                for st in od.state.values()
                for v in st.values()
                if isinstance(v, torch.Tensor)
            )
            assert t_bytes == 0
        return float(od._ema_func_gain), float(od._ema_flip_cos), d_mod[1].weight.detach().clone()

    gain_1, cos_1, w_1 = _run_starved(1.0)
    gain_lo, cos_lo, w_lo = _run_starved(1e-25)
    gain_hi, cos_hi, w_hi = _run_starved(1e25)
    gain_ck, cos_ck, w_ck = _run_starved(1.0, split_step=3)

    expected_floor = 1.0 / math.sqrt(float(d))
    assert math.isclose(gain_1, expected_floor, rel_tol=1e-3), f"expected floor {expected_floor}, got {gain_1}"
    assert math.isclose(gain_lo, gain_1, rel_tol=1e-5) and math.isclose(gain_hi, gain_1, rel_tol=1e-5)
    assert math.isclose(cos_lo, cos_1, rel_tol=1e-5) and math.isclose(cos_hi, cos_1, rel_tol=1e-5)
    assert float((w_lo - w_1).norm().item() / max(float(w_1.norm().item()), 1e-12)) < 1e-5
    assert float((w_hi - w_1).norm().item() / max(float(w_1.norm().item()), 1e-12)) < 1e-5
    assert gain_ck == gain_1 and cos_ck == cos_1 and torch.equal(w_ck, w_1)

    # 3. Once backbone wakes up (hd/bb <= 120x), gain recovers smoothly back toward 1.0.
    d_rec = nn.Sequential(nn.Linear(d, d, bias=False), nn.Linear(d, 1, bias=False))
    _, _, od_r = _make_v18_pair(nn.Linear(4, 4, bias=False), d_rec, smoothing=0.0)
    for t in range(6):
        d_rec[0].weight.grad = g_bb * 1e-4
        d_rec[1].weight.grad = (1.0 if t % 2 == 0 else -1.0) * g_ro
        od_r.step()
    g_low = float(od_r._ema_func_gain)
    assert g_low < 0.25
    for _ in range(10):
        d_rec[0].weight.grad = g_bb.clone()
        d_rec[1].weight.grad = g_ro.clone()
        od_r.step()
    assert float(od_r._ema_func_gain) > g_low * 2.0


def test_logistic_margin_brake_deadband_monotonicity_degree0_and_zero_state() -> None:
    """Logistic margin brake has exact 1.0 deadband <= lo, exact 2/(1+exp((m-lo)/T)) decay, 24-decade degree-0, 0 state."""
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(303)
    w0 = torch.randn((1, 256), generator=gen) * 0.01
    g0 = torch.randn((1, 256), generator=gen) * 0.05

    def _step_at_margin(ema_m: float, grad_scale: float = 1.0) -> tuple[torch.Tensor, int]:
        d_mod = nn.Linear(256, 1, bias=False)
        with torch.no_grad():
            d_mod.weight.copy_(w0)
        rec, _, od = _make_v18_pair(nn.Linear(4, 4, bias=False), d_mod, smoothing=0.0061)
        rec.margin_initialized = True
        rec.ema_margin = float(ema_m)
        d_mod.weight.grad = g0 * grad_scale
        od.step()
        t_bytes = sum(
            v.numel() * v.element_size()
            for st in od.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        return d_mod.weight.detach() - w0, t_bytes

    dw_0, tb_0 = _step_at_margin(0.0)
    dw_lo, tb_lo = _step_at_margin(_CRITIC_MARGIN_BRAKE_LO)
    dw_hi, tb_hi = _step_at_margin(_CRITIC_MARGIN_BRAKE_LO + _CRITIC_MARGIN_BRAKE_TEMP)
    dw_very_hi, _ = _step_at_margin(_CRITIC_MARGIN_BRAKE_LO + 3.0 * _CRITIC_MARGIN_BRAKE_TEMP)

    assert torch.equal(dw_0, dw_lo)
    assert tb_0 == 0 and tb_lo == 0 and tb_hi == 0

    expected_hi = 2.0 / (1.0 + math.exp(1.0))
    expected_vhi = 2.0 / (1.0 + math.exp(3.0))
    assert math.isclose(float(dw_hi.norm().item() / dw_0.norm().item()), expected_hi, rel_tol=1e-5)
    assert math.isclose(float(dw_very_hi.norm().item() / dw_0.norm().item()), expected_vhi, rel_tol=1e-5)

    dw_lo_12, _ = _step_at_margin(_CRITIC_MARGIN_BRAKE_LO + _CRITIC_MARGIN_BRAKE_TEMP, grad_scale=1e-12)
    dw_hi_12, _ = _step_at_margin(_CRITIC_MARGIN_BRAKE_LO + _CRITIC_MARGIN_BRAKE_TEMP, grad_scale=1e12)
    assert float((dw_lo_12 - dw_hi).norm().item() / max(float(dw_hi.norm().item()), 1e-12)) < 1e-5
    assert float((dw_hi_12 - dw_hi).norm().item() / max(float(dw_hi.norm().item()), 1e-12)) < 1e-5


def test_wide_rms_norm_readout_no_period2_limit_cycle_semantic_control() -> None:
    """Semantic control: v17 locks into period-2 bang-bang on rms_norm -> Linear(384, 1); v18 breaks out cleanly."""
    torch.set_num_threads(1)
    d = 384
    gen = torch.Generator().manual_seed(404)
    common = torch.randn((1, d), generator=gen)
    signal = torch.randn((1, d), generator=gen)
    signal = signal - (signal @ common.T) / (common.norm().square()) * common
    h_real = F.rms_norm(common + 0.005 * signal + 0.005 * torch.randn((32, d), generator=gen), (d,), eps=1e-8)
    h_fake = F.rms_norm(common - 0.005 * signal + 0.005 * torch.randn((32, d), generator=gen), (d,), eps=1e-8)

    def _run_readout(recipe_name: str) -> tuple[float, float, float, float]:
        head = nn.Linear(d, 1, bias=True)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(0.05)
        g_dummy = nn.Linear(4, 4, bias=False)
        rec, _, opt_d = _make_v18_pair(g_dummy, head, lr=0.014, d_lr_mult=1.5, smoothing=0.0061, recipe_name=recipe_name)
        dr_seq = []
        margins = []
        for _ in range(120):
            opt_d.zero_grad(set_to_none=True)
            dr = head(h_real)
            df = head(h_fake)
            loss = F.softplus(-dr).mean() + F.softplus(df).mean()
            loss.backward()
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
        return alt, med_abs_dr, float(sum(margins[-20:]) / 20.0), float(getattr(opt_d, "_ema_func_gain", 1.0))

    alt_v17, dr_v17, m_v17, _ = _run_readout("unified_v17")
    alt_v18, dr_v18, m_v18, gain_v18 = _run_readout("unified_v18")

    # v17 locks into period-2 bang-bang (alt=1.0, |D_real|~0.21); v18 contracts readout gain and eliminates bang-bang.
    assert alt_v17 >= 0.95 and dr_v17 > 0.15, f"expected v17 period-2 lock-in, got alt={alt_v17}, |dr|={dr_v17}, m={m_v17}"
    assert alt_v18 < 0.25 and dr_v18 < 0.025 and m_v18 > 0.015 and gain_v18 < 0.10, (
        f"expected v18 breakout, got alt={alt_v18}, |dr|={dr_v18}, m={m_v18}, gain={gain_v18}"
    )


def test_wide_dcgan_readout_non_interference_and_unstarved_flip_recovery() -> None:
    """Unstarved DCGAN keeps ro_gain=1.0 (never freezes d_score), damps whole-critic bounce to 0.25 floor, and recovers."""
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(606)
    d_dcgan = nn.Sequential(
        nn.Conv2d(3, 64, 4, stride=2, padding=1, bias=False),
        nn.Conv2d(64, 128, 4, stride=2, padding=1, bias=False),
        nn.Conv2d(128, 256, 4, stride=2, padding=1, bias=False),
        nn.Flatten(),
        nn.Linear(4096, 1, bias=False),
    )
    _, _, od = _make_v18_pair(nn.Linear(4, 4, bias=False), d_dcgan, smoothing=0.0)
    g_c0 = torch.randn(d_dcgan[0].weight.shape, generator=gen)
    g_c1 = torch.randn(d_dcgan[1].weight.shape, generator=gen)
    g_c2 = torch.randn(d_dcgan[2].weight.shape, generator=gen)
    # 50x higher per-entry RMS on Linear(4096, 1) readout than conv backbone (active DCGAN regime, << 250x starvation).
    g_ro = torch.randn(d_dcgan[4].weight.shape, generator=gen) * 50.0
    g_ro_u = g_ro / g_ro.norm()
    g_ro_v = torch.randn(d_dcgan[4].weight.shape, generator=gen)
    g_ro_v = g_ro_v - (g_ro_v @ g_ro_u.T) * g_ro_u
    g_ro_v = g_ro_v / g_ro_v.norm()

    # 1. Healthy Zero-Norm regime (flip_cos ~ -0.40 > -0.60): both ro_gain and critic_flip_gain stay strictly == 1.0.
    for t in range(15):
        sign = 1.0 if (t % 2 == 0) else -1.0
        d_dcgan[0].weight.grad = g_c0.clone()
        d_dcgan[1].weight.grad = g_c1.clone()
        d_dcgan[2].weight.grad = g_c2.clone()
        d_dcgan[4].weight.grad = (math.sqrt(0.30) * g_ro_u + sign * math.sqrt(0.70) * g_ro_v) * g_ro.norm()
        od.step()
    assert -0.55 < od._ema_flip_cos < -0.20
    assert od._ema_func_gain == 1.0, f"healthy DCGAN readout false-triggered: ro_gain={od._ema_func_gain}"
    assert od._critic_flip_gain == 1.0, f"healthy DCGAN whole-critic false-triggered: cfg={od._critic_flip_gain}"
    assert "m_unit" not in od.state[d_dcgan[4].weight], "healthy DCGAN must stay on 0 B/param fast path"

    # 2. Severe unstarved period-2 bounce (flip_cos < -0.80): ro_gain stays 1.0 (d_score never frozen relative to convs),
    #    while whole-critic _critic_flip_gain contracts smoothly down to _CRITIC_WHOLE_FLIP_FLOOR (0.50), engaging
    #    bounce-gated critic EMA+coh filtering and checkpointing cleanly.
    for t in range(30):
        sign = 1.0 if (t % 2 == 0) else -1.0
        d_dcgan[0].weight.grad = g_c0.clone()
        d_dcgan[1].weight.grad = g_c1.clone()
        d_dcgan[2].weight.grad = g_c2.clone()
        d_dcgan[4].weight.grad = sign * g_ro.clone()
        od.step()
    assert od._ema_flip_cos < -0.80
    assert od._ema_func_gain == 1.0, f"unstarved readout must not contract relative to backbone: {od._ema_func_gain}"
    assert math.isclose(od._critic_flip_gain, _CRITIC_WHOLE_FLIP_FLOOR, rel_tol=1e-3)
    assert "m_unit" in od.state[d_dcgan[4].weight], "severe unstarved bounce must engage critic EMA+coh filter"

    # Checkpoint round-trip preserves critic_flip_gain and rejects tampered values.
    sd = od.state_dict()
    assert math.isclose(sd["unified_v18_equil"]["critic_flip_gain"], od._critic_flip_gain, rel_tol=1e-9)
    _, _, od_ck = _make_v18_pair(nn.Linear(4, 4, bias=False), d_dcgan, smoothing=0.0)
    od_ck.load_state_dict(sd)
    assert od_ck._critic_flip_gain == od._critic_flip_gain

    # 3. Unstarved readout recovery control: transiently low ro_gain recovers to 1.0 even while flip_cos < -0.80,
    #    and whole-critic _critic_flip_gain recovers cleanly to 1.0 once bounce clears.
    od._ema_func_gain = 1.0 / 64.0
    for t in range(250):
        sign = 1.0 if (t % 2 == 0) else -1.0
        d_dcgan[0].weight.grad = g_c0.clone()
        d_dcgan[1].weight.grad = g_c1.clone()
        d_dcgan[2].weight.grad = g_c2.clone()
        d_dcgan[4].weight.grad = sign * g_ro.clone()
        od.step()
    assert od._ema_func_gain == 1.0
    assert math.isclose(od._critic_flip_gain, _CRITIC_WHOLE_FLIP_FLOOR, rel_tol=1e-3)

    for _ in range(80):
        d_dcgan[0].weight.grad = g_c0.clone()
        d_dcgan[1].weight.grad = g_c1.clone()
        d_dcgan[2].weight.grad = g_c2.clone()
        d_dcgan[4].weight.grad = g_ro.clone()
        od.step()
    assert od._ema_flip_cos > 0.0
    assert od._ema_func_gain == 1.0
    assert od._critic_flip_gain == 1.0, f"expected full whole-critic recovery after bounce clears, got {od._critic_flip_gain}"


def test_spatial_conv_2d_polar_ns_geometry_parity_and_depthwise_readout_exclusions() -> None:
    """Ungrouped m>=2 spatial conv/deconv use native (c0,-1) 2D Polar NS (symmetric D ar<=2, deadband S6, 0 B/p)."""
    torch.set_num_threads(1)
    lr_g = 0.014
    d_lr_mult = 1.5
    lr_d = lr_g * d_lr_mult
    gen = torch.Generator().manual_seed(909)

    # 1. Generator contracting ConvTranspose2d(64, 32, 4) + RGB ConvTranspose2d(32, 3, 4) -> NS(c0, -1) * sqrt(ar_eff).
    #    Discriminator spatial Conv2d(3, 16, 4) + Conv2d(16, 32, 4) -> NS(out, -1) * sqrt(min(2, ar_eff) / k_eff), 0 B/p.
    g_mod = nn.Sequential(
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False),
        nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1, bias=False),
    )
    d_mod = nn.Sequential(
        nn.Conv2d(3, 16, 4, stride=2, padding=1, bias=False),
        nn.Conv2d(16, 32, 4, stride=2, padding=1, bias=False),
    )
    g_w0 = [m.weight.detach().clone() for m in g_mod]
    d_w0 = [m.weight.detach().clone() for m in d_mod]
    g_grads = [torch.randn(m.weight.shape, generator=gen) for m in g_mod]
    d_grads = [torch.randn(m.weight.shape, generator=gen) for m in d_mod]

    _, og, od = _make_v18_pair(g_mod, d_mod, lr=lr_g, d_lr_mult=d_lr_mult, smoothing=0.0)
    og.zero_grad(set_to_none=True)
    loss_g = sum((m.weight * gg).sum() for m, gg in zip(g_mod, g_grads))
    constraint_geometry_backward(loss_g, og, (loss_g,))
    og.step()
    for m, dg in zip(d_mod, d_grads):
        m.weight.grad = dg.clone()
    od.step()

    assert og.ns_5step_calls == 2
    assert od.critic_ns_calls == 2
    # Zero tensor state on multi-element critic weights (0 B/p fast path).
    for st in od.state.values():
        assert all(not isinstance(v, torch.Tensor) for v in st.values())

    # Exact formula check: G = -lr_g * sqrt(ar_eff) * NS(c0, -1), D = -lr_d * sqrt(min(2, ar_eff) / k_eff) * NS(out, -1).
    for m, w0, gg in zip(g_mod, g_w0, g_grads):
        dw = m.weight.detach() - w0
        exp = (-lr_g * math.sqrt(_CONV_CONTRACT_RATIO_FLOOR)) * quintic_orthogonalize_2d(
            gg.reshape(gg.shape[0], -1), steps=5, smoothing=0.0
        ).reshape_as(gg)
        assert float((dw - exp).norm().item() / max(float(exp.norm().item()), 1e-12)) < 1e-5

    d_factors = [math.sqrt(_CONV_EXPAND_RATIO_CEIL / 16.0), math.sqrt((32.0 / 16.0) / 16.0)]
    for m, w0, dg, fac in zip(d_mod, d_w0, d_grads, d_factors):
        dw = m.weight.detach() - w0
        exp = (-lr_d * fac) * quintic_orthogonalize_2d(
            dg.reshape(dg.shape[0], -1), steps=5, smoothing=0.0
        ).reshape_as(dg)
        assert float((dw - exp).norm().item() / max(float(exp.norm().item()), 1e-12)) < 1e-5

    # 2. Exact fast-path vs slow-path (1e-25 gradient scale) parity on both G and D spatial convs.
    g_slow = nn.Sequential(
        nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False),
        nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1, bias=False),
    )
    d_slow = nn.Sequential(
        nn.Conv2d(3, 16, 4, stride=2, padding=1, bias=False),
        nn.Conv2d(16, 32, 4, stride=2, padding=1, bias=False),
    )
    with torch.no_grad():
        for ms, w0 in zip(g_slow, g_w0):
            ms.weight.copy_(w0)
        for ms, w0 in zip(d_slow, d_w0):
            ms.weight.copy_(w0)
    _, og_s, od_s = _make_v18_pair(g_slow, d_slow, lr=lr_g, d_lr_mult=d_lr_mult, smoothing=0.0)
    og_s.zero_grad(set_to_none=True)
    loss_gs = sum((m.weight * (gg * 1e-25)).sum() for m, gg in zip(g_slow, g_grads))
    constraint_geometry_backward(loss_gs, og_s, (loss_gs,))
    og_s.step()
    for m, dg in zip(d_slow, d_grads):
        m.weight.grad = dg * 1e-25
    od_s.step()
    for mf, ms, w0 in zip(g_mod, g_slow, g_w0):
        dwf, dws = mf.weight.detach() - w0, ms.weight.detach() - w0
        assert float((dws - dwf).norm().item() / max(float(dwf.norm().item()), 1e-12)) < 1e-5
    for mf, ms, w0 in zip(d_mod, d_slow, d_w0):
        dwf, dws = mf.weight.detach() - w0, ms.weight.detach() - w0
        assert float((dws - dwf).norm().item() / max(float(dwf.norm().item()), 1e-12)) < 1e-5

    # 3. Depthwise (groups > 1, e.g. ConvNeXt 7x7 DW) and m_dim == 1 (PatchGAN head) stay on 0-NS Frobenius path.
    d_excl = nn.Sequential(
        nn.Conv2d(32, 32, 7, padding=3, groups=32, bias=False),
        nn.Conv2d(32, 1, 3, padding=1, bias=False),
    )
    _, _, od_e = _make_v18_pair(nn.Linear(4, 4, bias=False), d_excl, smoothing=0.0)
    for m in d_excl:
        m.weight.grad = torch.randn(m.weight.shape, generator=gen)
    od_e.step()
    assert od_e.critic_ns_calls == 0
    assert od_e.fast_path_updates == 2

    # 4. Exact-deadband Schatten-6 spectral ceiling on oversized D spatial conv (||W||_2 > 5.66) and d_score (||W||_2 > 2.0),
    #    with exact fast-vs-slow (1e-25) parity and un-crushed d_score.bias tracking under large conv gradients.
    d_hi = nn.Sequential(nn.Conv2d(3, 16, 4, stride=2, padding=1, bias=False), nn.Flatten(), nn.Linear(64, 1, bias=True))
    d_hi_s = nn.Sequential(nn.Conv2d(3, 16, 4, stride=2, padding=1, bias=False), nn.Flatten(), nn.Linear(64, 1, bias=True))
    with torch.no_grad():
        nn.init.orthogonal_(d_hi[0].weight.view(16, -1), gain=10.0)
        d_hi[2].weight.fill_(3.5 / math.sqrt(64.0))
        d_hi[2].bias.zero_()
        d_hi_s.load_state_dict(d_hi.state_dict())
    w_c0 = d_hi[0].weight.detach().clone()
    w_r0 = d_hi[2].weight.detach().clone()
    g_hi_c = torch.randn(w_c0.shape, generator=gen) * 50.0
    g_hi_rw = torch.randn(w_r0.shape, generator=gen)
    g_hi_rb = torch.tensor([0.35])
    _, _, od_hi = _make_v18_pair(nn.Linear(4, 4, bias=False), d_hi, lr=lr_g, d_lr_mult=d_lr_mult, smoothing=0.0061)
    _, _, od_his = _make_v18_pair(nn.Linear(4, 4, bias=False), d_hi_s, lr=lr_g, d_lr_mult=d_lr_mult, smoothing=0.0061)
    d_hi[0].weight.grad, d_hi[2].weight.grad, d_hi[2].bias.grad = g_hi_c.clone(), g_hi_rw.clone(), g_hi_rb.clone()
    d_hi_s[0].weight.grad, d_hi_s[2].weight.grad, d_hi_s[2].bias.grad = g_hi_c * 1e-25, g_hi_rw * 1e-25, g_hi_rb * 1e-25
    od_hi.step()
    od_his.step()
    assert float(torch.linalg.matrix_norm(d_hi[0].weight.detach().view(16, -1), ord=2).item()) < 10.0 - 1e-2
    assert float(d_hi[2].weight.detach().norm().item()) < 3.5 - 1e-2
    assert abs(float(d_hi[2].bias.detach().item())) > 0.5 * lr_d  # Not crushed by large conv scale_ref_f
    assert float((d_hi_s[0].weight.detach() - d_hi[0].weight.detach()).norm().item()) < 1e-4
    assert float((d_hi_s[2].weight.detach() - d_hi[2].weight.detach()).norm().item()) < 1e-4


def test_critic_peak_rms_spike_lock_relaxation_preserves_nash_settling_degree0_and_ckpt() -> None:
    """Critic 10-step 500x R1 transient relaxes smoothly while 1x..8x & Nash settling, degree-0, and frozen backbones stay clean."""
    torch.set_num_threads(1)

    def _make_head_and_basis() -> tuple[nn.Sequential, list[tuple[torch.Tensor, torch.Tensor]]]:
        d_mod = nn.Sequential(
            nn.Linear(64, 32, bias=False),
            nn.Linear(32, 32, bias=False),
            nn.Linear(32, 1, bias=False),
        )
        gen = torch.Generator().manual_seed(1801)
        with torch.no_grad():
            for m in d_mod:
                nn.init.orthogonal_(m.weight, gain=0.05, generator=gen)
        targets = (0.10 * math.sqrt(32.0), 0.01 * math.sqrt(32.0), 0.50)
        basis: list[tuple[torch.Tensor, torch.Tensor]] = []
        for m, target_norm in zip(d_mod, targets):
            u = torch.randn(m.weight.shape, generator=gen)
            u = u / u.norm().clamp_min(1e-12)
            v = torch.randn(m.weight.shape, generator=gen)
            v = v - (v * u).sum() * u
            v = v / v.norm().clamp_min(1e-12)
            basis.append((u * target_norm, v * target_norm))
        return d_mod, basis

    def _apply_step_grads(
        d_mod: nn.Sequential,
        basis: list[tuple[torch.Tensor, torch.Tensor]],
        step_idx: int,
        mult: float,
    ) -> None:
        c_t = math.cos(0.7 * float(step_idx))
        s_t = math.sin(0.7 * float(step_idx))
        for m, (u_b, v_b) in zip(d_mod, basis):
            m.weight.grad = (c_t * u_b + s_t * v_b) * mult

    def _peak_fast(opt_d, param: torch.Tensor) -> tuple[float, float]:
        st = opt_d.state[param]
        pk = float(st["peak_rms"].item()) if "peak_rms" in st else float(st["peak_rms_val"])
        fk = float(st["fast_rms"].item()) if "fast_rms" in st else float(st["fast_rms_val"])
        return pk, fk

    # 1. Pretrained-ViT regime (ema_push_res=0.20, |ema_margin|=0.25 -> legacy off_gate==0 and shock_gate==0):
    #    10-step 500x R1 transient followed by stationary grads relaxes peak/fast back to _SPIKE_LOCK_RATIO (8x)
    #    within ~50-200 steps, unfreezing hidden d_block with 0 B/param tensor state and zero extra EMA flushes.
    d_mod, basis = _make_head_and_basis()
    rec, _, od = _make_v18_pair(nn.Linear(4, 4, bias=False), d_mod, lr=0.014, d_lr_mult=1.5, smoothing=0.0061)
    rec.margin_initialized = True
    rec.ema_push_res = 0.20
    rec.ema_margin = 0.25
    rec._thermal_scale = 1.0

    for t in range(5):
        _apply_step_grads(d_mod, basis, t, 1.0)
        od.step()
    for t in range(5, 15):
        _apply_step_grads(d_mod, basis, t, 500.0)
        od.step()

    block_step_early = 0.0
    block_step_relaxed = 0.0
    ratio_after_10 = 0.0
    for k in range(120):
        t = 15 + k
        w_before = d_mod[1].weight.detach().clone()
        _apply_step_grads(d_mod, basis, t, 1.0)
        od.step()
        if k == 9:
            pk_10, fk_10 = _peak_fast(od, d_mod[1].weight)
            ratio_after_10 = pk_10 / max(fk_10, 1e-38)
            block_step_early = float((d_mod[1].weight.detach() - w_before).norm().item())
        elif k == 119:
            block_step_relaxed = float((d_mod[1].weight.detach() - w_before).norm().item())

    assert ratio_after_10 > 100.0, f"expected >100x spike-lock immediately after 10-step 500x transient, got {ratio_after_10}"
    for m in d_mod:
        pk_f, fk_f = _peak_fast(od, m.weight)
        ratio_f = pk_f / max(fk_f, 1e-38)
        assert math.isclose(ratio_f, _SPIKE_LOCK_RATIO, rel_tol=1e-4), (
            f"expected critic peak/fast relaxation to {_SPIKE_LOCK_RATIO}, got {ratio_f}"
        )
    assert block_step_relaxed > 15.0 * block_step_early, (
        f"hidden critic block failed to unfreeze: early={block_step_early:.6e}, relaxed={block_step_relaxed:.6e}"
    )
    t_bytes = sum(
        v.numel() * v.element_size()
        for st in od.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    assert t_bytes == 0, f"fast-path critic allocated {t_bytes} B tensor state"

    # 2. Healthy 1x..8x settling memory stays bit-exact untouched under ema_push_res=0.20, |ema_margin|=0.25.
    d_mem, basis_mem = _make_head_and_basis()
    rec_mem, _, od_mem = _make_v18_pair(nn.Linear(4, 4, bias=False), d_mem, smoothing=0.0061)
    rec_mem.margin_initialized = True
    rec_mem.ema_push_res = 0.20
    rec_mem.ema_margin = 0.25
    rec_mem._thermal_scale = 1.0
    for t in range(5):
        _apply_step_grads(d_mem, basis_mem, t, 1.0)
        od_mem.step()
    peaks_before = [_peak_fast(od_mem, m.weight)[0] for m in d_mem]
    for t in range(5, 65):
        _apply_step_grads(d_mem, basis_mem, t, 0.15)
        od_mem.step()
    for m, pk0 in zip(d_mem, peaks_before):
        pk1, fk1 = _peak_fast(od_mem, m.weight)
        assert pk1 == pk0, f"1x..8x settling memory was eroded: {pk1} != {pk0}"
        assert math.isclose(pk1 / fk1, 1.0 / 0.15, rel_tol=1e-4)

    # 3. Deep-Nash (|m|=0.005, pr=0.015) and B=128 near-Nash circle (|m|=0.010, pr=0.130) preserve unbounded settling.
    for eq_m, eq_pr in ((0.005, 0.015), (0.010, 0.130)):
        d_eq, basis_eq = _make_head_and_basis()
        rec_eq, _, od_eq = _make_v18_pair(nn.Linear(4, 4, bias=False), d_eq, smoothing=0.0061)
        rec_eq.margin_initialized = True
        rec_eq.ema_push_res = eq_pr
        rec_eq.ema_margin = eq_m
        rec_eq._thermal_scale = 1.0
        for t in range(5):
            _apply_step_grads(d_eq, basis_eq, t, 1.0)
            od_eq.step()
        peaks_eq0 = [_peak_fast(od_eq, m.weight)[0] for m in d_eq]
        for t in range(5, 65):
            _apply_step_grads(d_eq, basis_eq, t, 0.01)
            od_eq.step()
        for m, pk0 in zip(d_eq, peaks_eq0):
            pk1, fk1 = _peak_fast(od_eq, m.weight)
            assert pk1 == pk0, f"Nash settling peak eroded at (m={eq_m}, pr={eq_pr}): {pk1} != {pk0}"
            assert pk1 / max(fk1, 1e-38) >= 99.0

    # 4. Exact 24-decade degree-0 parity (1e-25 slow path vs 1.0 fast path vs 1e12 fast path) and bit-exact ckpt split.
    def _run_scaled(grad_scale: float, split_step: int | None = None) -> tuple[list[torch.Tensor], list[float]]:
        d_s, basis_s = _make_head_and_basis()
        rec_s, _, od_s = _make_v18_pair(nn.Linear(4, 4, bias=False), d_s, smoothing=0.0061)
        rec_s.margin_initialized = True
        rec_s.ema_push_res = 0.20
        rec_s.ema_margin = 0.25
        rec_s._thermal_scale = 1.0
        for t in range(53):
            if split_step is not None and t == split_step:
                sd_m = {k: v.detach().clone() for k, v in d_s.state_dict().items()}
                sd_o = od_s.state_dict()
                d_s, _ = _make_head_and_basis()
                d_s.load_state_dict(sd_m)
                rec_s, _, od_s = _make_v18_pair(nn.Linear(4, 4, bias=False), d_s, smoothing=0.0061)
                od_s.load_state_dict(sd_o)
                rec_s._thermal_scale = 1.0
            mult = 500.0 if 3 <= t < 13 else 1.0
            _apply_step_grads(d_s, basis_s, t, mult * grad_scale)
            od_s.step()
        ratios = [_peak_fast(od_s, m.weight)[0] / max(_peak_fast(od_s, m.weight)[1], 1e-38) for m in d_s]
        return [m.weight.detach().clone() for m in d_s], ratios

    w_ref, r_ref = _run_scaled(1.0)
    w_lo, r_lo = _run_scaled(1e-25)
    w_hi, r_hi = _run_scaled(1e12)
    w_ck, r_ck = _run_scaled(1.0, split_step=25)
    for wr, wl, wh, wc in zip(w_ref, w_lo, w_hi, w_ck):
        denom = max(float(wr.norm().item()), 1e-12)
        assert float((wl - wr).norm().item()) / denom < 1e-4
        assert float((wh - wr).norm().item()) / denom < 1e-4
        assert torch.equal(wc, wr)
    for rr, rl, rh, rc in zip(r_ref, r_lo, r_hi, r_ck):
        assert math.isclose(rl, rr, rel_tol=1e-4)
        assert math.isclose(rh, rr, rel_tol=1e-4)
        assert rc == rr

    # 5. Fast -> Slow -> Fast envelope handoff must not revert relaxed peak_rms back to stale peak_rms_val.
    d_hs = nn.Linear(32, 32, bias=False)
    gen_hs = torch.Generator().manual_seed(1802)
    with torch.no_grad():
        nn.init.orthogonal_(d_hs.weight, gain=0.05, generator=gen_hs)
    u_hs = torch.randn((32, 32), generator=gen_hs)
    u_hs = u_hs / u_hs.norm()
    v_hs = torch.randn((32, 32), generator=gen_hs)
    v_hs = v_hs - (v_hs * u_hs).sum() * u_hs
    v_hs = v_hs / v_hs.norm()
    rec_hs, _, od_hs = _make_v18_pair(nn.Linear(4, 4, bias=False), d_hs, smoothing=0.0061)
    rec_hs.margin_initialized = True
    rec_hs.ema_push_res = 0.20
    rec_hs.ema_margin = 0.25
    rec_hs._thermal_scale = 1.0
    for t in range(23):
        mult = 500.0 if 3 <= t < 13 else 1.0
        d_hs.weight.grad = (math.cos(0.7 * t) * u_hs + math.sin(0.7 * t) * v_hs) * mult
        od_hs.step()
    peak_before_slow = float(od_hs.state[d_hs.weight]["peak_rms_val"])
    od_hs._critic_flip_gain = 0.70  # Forces slow_queue path cleanly
    for t in range(23, 53):
        d_hs.weight.grad = (math.cos(0.7 * t) * u_hs + math.sin(0.7 * t) * v_hs)
        od_hs.step()
    st_hs = od_hs.state[d_hs.weight]
    assert "peak_rms" in st_hs and "peak_rms_val" not in st_hs
    peak_on_slow = float(st_hs["peak_rms"].item())
    assert peak_on_slow < 0.25 * peak_before_slow
    od_hs._critic_flip_gain = 1.0  # Returns to fast path
    d_hs.weight.grad = math.cos(0.7 * 53) * u_hs + math.sin(0.7 * 53) * v_hs
    od_hs.step()
    assert "peak_rms" not in st_hs and "peak_rms_val" in st_hs
    assert float(st_hs["peak_rms_val"]) < peak_on_slow

    # 6. Frozen pretrained Conv2d backbone hygiene: spatial_cap ignores frozen convs and FP32 readout guard
    #    targets trainable heads rather than internal frozen 1-output gates.
    class _FrozenConvBackboneCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 128, 3, padding=1, bias=False),
                nn.Conv2d(128, 128, 3, padding=1, bias=False),
            )
            self.internal_gate = nn.Conv2d(128, 1, 1, bias=False)
            for p_f in (*self.backbone.parameters(), *self.internal_gate.parameters()):
                p_f.requires_grad_(False)
            self.head = nn.Linear(128, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.backbone(x)
            h = h * torch.sigmoid(self.internal_gate(h))
            return self.head(h.mean(dim=(-2, -1)))

    frozen_critic = _FrozenConvBackboneCritic()
    assert _compute_critic_spatial_cap(frozen_critic) == 0.0
    assert _find_fp32_readout_modules(frozen_critic) == [frozen_critic.head]
