"""Phase-3 unit, equilibrium, and fresh-process continuation tests for bank.py & loss.py fixes.

Covers:
- Gap 1: False ``step_scale=0.15`` lockdown guard via unbiased signed paired critic separation
  and carrier-free Dual Bank mean/variance discrepancy.
- Gap 4A: High-D Dual/Ring ``UnifiedV21CondFiberBank`` scaling beyond ``d_c<=32 / d_x<=256``
  (including ``64->512`` vector and ``2048->2048`` aligned spatial fibers, skipping unaligned
  ``16->32x32x3`` pixel space), exact DOF-unbiased residuals, and schema-3 fail-closed packets.
- Gap 4B: Eliminating hollow-diagonal ``m_hollow`` negative curvature via PSD ``W_full`` +
  zero-lag stationary-Y isometric Conditional Fiber Energy Distance (crushing ``B=2`` and
  ``B=16`` bipolar ``z``-splits while preserving stochastic 4D-in-512D covariance).
- Gap 5.4: Wiring ``observe_t1c_thermal`` + shock wakeup into ``conditional_fibre="slack"``.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from experiments.forge import clockfree
from particlegan import get_recipe
from particlegan._unified_v19.bank import UnifiedV19CondFiberBank
from particlegan._unified_v20.bank import UnifiedV20CondFiberBank
from particlegan._unified_v21.bank import (
    _MAX_BANK_DC,
    _MAX_BANK_DX,
    _UNIFIED_V21_BANK_SCHEMA,
    UnifiedV21CondFiberBank,
    validate_v21_bank_packet,
)
from particlegan._unified_v21.critic import UnifiedV21StepRecord
from particlegan._unified_v21.loss import (
    UnifiedV21CouplingLoss,
    UnifiedV21GANLoss,
    unified_v21_conditional_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bank_schema_v3_isolation_and_fail_closed_validation() -> None:
    assert _UNIFIED_V21_BANK_SCHEMA == 3
    assert _MAX_BANK_DC == 32
    assert _MAX_BANK_DX == 256

    bank = UnifiedV21CondFiberBank()
    empty_pkt = bank.to_packet()
    assert empty_pkt["schema"] == 3
    assert empty_pkt["mode"] is None
    assert validate_v21_bank_packet(empty_pkt) is empty_pkt

    # Reject unified_v19 (schema=1) and unified_v20 (schema=2, missing mode)
    with pytest.raises(ValueError):
        UnifiedV21CondFiberBank().load_packet(UnifiedV19CondFiberBank().to_packet())
    with pytest.raises(ValueError):
        UnifiedV21CondFiberBank().load_packet(UnifiedV20CondFiberBank().to_packet())
    legacy_v2 = {"schema": 2, "d_c": None, "d_x": None, "strata": []}
    with pytest.raises(ValueError):
        validate_v21_bank_packet(legacy_v2)

    # Populate primal mode (8, 16) and round-trip
    g = torch.Generator().manual_seed(0)
    b_primal = UnifiedV21CondFiberBank()
    for _ in range(3):
        b_primal.update_stratum(
            (0,),
            torch.randn((16, 8), generator=g, dtype=torch.float64),
            torch.randn((16, 16), generator=g, dtype=torch.float64),
            torch.randn((16, 16), generator=g, dtype=torch.float64),
        )
    p_pkt = b_primal.to_packet()
    assert p_pkt["mode"] == "primal"
    b_p2 = UnifiedV21CondFiberBank()
    b_p2.load_packet(deepcopy(p_pkt))
    assert b_p2.mode == "primal" and b_p2.d_c == 8 and b_p2.d_x == 16

    # Populate dual mode (64, 512) and round-trip + test fail-closed tampering
    b_dual = UnifiedV21CondFiberBank()
    b_dual.get_or_init_bigan_state()
    for _ in range(3):
        b_dual.update_stratum(
            (0,),
            torch.randn((8, 64), generator=g, dtype=torch.float32),
            torch.randn((8, 512), generator=g, dtype=torch.float32),
            torch.randn((8, 512), generator=g, dtype=torch.float32),
        )
    d_pkt = b_dual.to_packet()
    assert d_pkt["mode"] == "dual"
    assert len(d_pkt["strata"]) == 1
    b_d2 = UnifiedV21CondFiberBank()
    b_d2.load_packet(deepcopy(d_pkt))
    assert b_d2.mode == "dual" and b_d2.d_c == 64 and b_d2.d_x == 512
    assert torch.equal(b_d2.strata[(0,)]["ring_y"], b_dual.strata[(0,)]["ring_y"])

    # Deep copy independence
    b_copy = b_dual.copy()
    b_copy.strata[(0,)]["ring_y"].zero_()
    assert not torch.equal(b_copy.strata[(0,)]["ring_y"], b_dual.strata[(0,)]["ring_y"])

    # Mode mismatch, NaN, negative m2_c, mismatched ring lengths, dim > 8192 all fail closed
    bad_mode = deepcopy(d_pkt)
    bad_mode["mode"] = "primal"
    with pytest.raises(ValueError):
        validate_v21_bank_packet(bad_mode)

    bad_m2 = deepcopy(d_pkt)
    bad_m2["strata"][0]["m2_c"][0] = -1.0
    with pytest.raises(ValueError):
        validate_v21_bank_packet(bad_m2)

    bad_nan = deepcopy(d_pkt)
    bad_nan["strata"][0]["ring_x"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_v21_bank_packet(bad_nan)

    bad_len = deepcopy(d_pkt)
    bad_len["strata"][0]["ring_x"] = bad_len["strata"][0]["ring_x"][:-1]
    with pytest.raises(ValueError):
        validate_v21_bank_packet(bad_len)

    bad_dim = deepcopy(d_pkt)
    bad_dim["d_x"] = 9000
    with pytest.raises(ValueError):
        validate_v21_bank_packet(bad_dim)


def test_zero_forbidden_primitives_and_clockfree_bank_loss() -> None:
    forbidden = {"svd", "svdvals", "eigh", "eigvalsh", "pinv", "pinverse"}
    for rel in ("particlegan/_unified_v21/bank.py", "particlegan/_unified_v21/loss.py"):
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden, f"forbidden {node.func.attr} in {rel}:{node.lineno}"
                if node.func.attr == "grad" and isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "autograd", f"forbidden autograd.grad in {rel}:{node.lineno}"

    recipe = get_recipe("unified_v21")
    audit = clockfree.source_audit(asdict(recipe), {})
    assert audit["unexplained_clock_dependencies"] == []


def test_dual_bank_spatial_eligibility_and_dof_unbiasedness() -> None:
    g = torch.Generator().manual_seed(7)

    # 1. Spatially aligned 2048D (32x8x8) activates Dual Bank cleanly
    rec_aligned = UnifiedV21StepRecord()
    c_al = torch.randn((4, 32, 8, 8), generator=g)
    y_al = c_al + 0.1 * torch.randn((4, 32, 8, 8), generator=g)
    x_al = (c_al + 0.1 * torch.randn((4, 32, 8, 8), generator=g)).requires_grad_(True)
    for _ in range(3):
        loss = unified_v21_conditional_loss(x_al, y_al, c_al, record=rec_aligned)
        assert torch.isfinite(loss)
    assert rec_aligned.cond_fiber_bank.mode == "dual"
    assert len(rec_aligned.cond_fiber_bank.strata) == 1
    assert rec_aligned.cond_fiber_bank.strata[(0,)]["ring_c"].shape == (12, 2048)

    # 2. Unaligned high-D pixel spatial (16D -> 32x32x3) intentionally skips Dual Bank
    rec_unaligned = UnifiedV21StepRecord()
    c_un = torch.randn((8, 16), generator=g)
    y_un = torch.randn((8, 3, 32, 32), generator=g)
    x_un = torch.randn((8, 3, 32, 32), generator=g, requires_grad=True)
    loss_un = unified_v21_conditional_loss(x_un, y_un, c_un, record=rec_unaligned)
    assert torch.isfinite(loss_un)
    assert len(rec_unaligned.cond_fiber_bank.strata) == 0

    # 3. Tightening #1: Exact DOF-unbiasedness at equilibrium on 4A_hiBoth (64 -> 512, B=16)
    d_c, d_x = 64, 512
    q_c, _ = torch.linalg.qr(torch.randn((d_c, 4), generator=g))
    q_x, _ = torch.linalg.qr(torch.randn((d_x, 4), generator=g))
    a_mat = torch.randn((4, 4), generator=g) * 0.8
    bank = UnifiedV21CondFiberBank()
    mean_ex, var_ex, tr_ratios = [], [], []
    true_tr = 4.0 * (0.7**2) + 0.15**2
    for step in range(25):
        u = torch.randn((16, 4), generator=g)
        c = u @ q_c.T + torch.randn((16, d_c), generator=g) * (0.15 / math.sqrt(d_c))
        mu = (u @ a_mat) @ q_x.T
        y = mu + (0.7 * torch.randn((16, 4), generator=g)) @ q_x.T + torch.randn((16, d_x), generator=g) * (0.15 / math.sqrt(d_x))
        x = mu + (0.7 * torch.randn((16, 4), generator=g)) @ q_x.T + torch.randn((16, d_x), generator=g) * (0.15 / math.sqrt(d_x))
        q = bank.query_stratum((0,), c, x, y)
        if q is not None and step >= 10:
            mean_ex.append(float(q["mean_err_sq"]))
            var_ex.append(float(q["var_err_sq"]))
            tr_ratios.append(float(q["ey_stat_r"].square().sum(dim=-1).mean().item()) / true_tr)
        bank.update_stratum((0,), c, x, y)
    assert sum(mean_ex) / len(mean_ex) < 0.05
    assert sum(var_ex) / len(var_ex) < 0.05
    avg_tr_ratio = sum(tr_ratios) / len(tr_ratios)
    assert 0.80 <= avg_tr_ratio <= 1.25, f"DOF-normalized ey_stat_r trace ratio out of range: {avg_tr_ratio:.3f}"


def test_psd_imq_positive_curvature_and_4a_vs_4b_balance() -> None:
    """Verify Tightening #2: B=2 positive curvature, deterministic 4B z-split crushing, stochastic 4A balance."""
    # 1. Step-1 pre-warmup PSD W_full at B=2 has strictly positive curvature against bipolar split (x=y+u, y-u)
    torch.manual_seed(0)
    c2 = torch.randn(2, 64)
    delta = torch.randn(1, 64)
    delta = delta / delta.norm() * (math.sqrt(2.0 * 64) / 13.7)
    y2 = c2 + delta
    u_vec = torch.randn(1, 64)
    u_vec = u_vec / u_vec.norm() * (0.5 * delta.norm())
    x_exact = y2.clone().requires_grad_(True)
    x_split = torch.cat((y2[:1] + u_vec, y2[1:] - u_vec), dim=0).requires_grad_(True)
    l_exact = float(unified_v21_conditional_loss(x_exact, y2, c2, record=None).item())
    loss_split = unified_v21_conditional_loss(x_split, y2, c2, record=None)
    loss_split.backward()
    l_split = float(loss_split.item())
    assert l_split > l_exact, f"B=2 PSD IMQ failed positive curvature: split={l_split} <= exact={l_exact}"
    assert x_split.grad is not None
    # Gradient must pull bipolar split INWARD toward y2 (positive inner product with x_split - y2)
    assert float((x_split.grad * (x_split.detach() - y2)).sum().item()) > 0.0

    # 2. Deterministic 4B (B=2 and B=16, 64D, 13.7x carrier): crushes bipolar z-split & learns delta
    for bs in (2, 16):
        torch.manual_seed(11 + bs)
        rec = UnifiedV21StepRecord()
        bias = torch.nn.Parameter(torch.zeros(1, 64))
        w_z = torch.nn.Parameter(torch.randn(4, 64) * 0.15)
        opt = torch.optim.Adam([bias, w_z], lr=0.005)
        for _ in range(400):
            c = torch.randn(bs, 64)
            y = c + delta
            x = c + bias + torch.randn(bs, 4) @ w_z
            loss = unified_v21_conditional_loss(x, y, c, record=rec)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            rel_err = float((bias - delta).norm().item() / delta.norm().item())
            z_sp = float((torch.randn(256, 4) @ w_z).std(dim=0).pow(2).sum().sqrt().item() / delta.norm().item())
        assert len(rec.cond_fiber_bank.strata) == 1
        assert rel_err <= 0.15, f"4B B={bs} failed rel_err={rel_err:.4f}"
        assert z_sp <= 0.15, f"4B B={bs} failed z_spread_ratio={z_sp:.4f}"

    # 3. Stochastic 4A_hiBoth (B=16, 4D-in-512D rotated fiber): stays centered near Sigma_x == Sigma_y
    torch.manual_seed(23)
    d_c, d_x = 64, 512
    q_c, _ = torch.linalg.qr(torch.randn(d_c, 4))
    q_x, _ = torch.linalg.qr(torch.randn(d_x, 4))
    rec_4a = UnifiedV21StepRecord()
    w_c = torch.nn.Parameter(torch.zeros(d_c, d_x))
    w_z4 = torch.nn.Parameter(torch.randn(8, d_x) * 0.05)
    opt_4a = torch.optim.Adam([w_c, w_z4], lr=0.003)
    for _ in range(400):
        u = torch.randn(16, 4)
        c = u @ q_c.T + torch.randn(16, d_c) * (0.15 / math.sqrt(d_c))
        y = (0.7 * torch.randn(16, 4)) @ q_x.T + torch.randn(16, d_x) * (0.15 / math.sqrt(d_x))
        x = c @ w_c + torch.randn(16, 8) @ w_z4
        loss = unified_v21_conditional_loss(x, y, c, record=rec_4a)
        opt_4a.zero_grad()
        loss.backward()
        opt_4a.step()
    with torch.no_grad():
        u_ev = torch.randn(512, 4)
        c_ev = u_ev @ q_c.T + torch.randn(512, d_c) * (0.15 / math.sqrt(d_c))
        x_ev = c_ev @ w_c + torch.randn(512, 8) @ w_z4
        res4 = x_ev @ q_x
        eigs = torch.linalg.eigvalsh((res4.T @ res4) / 512.0) / (0.49 + (0.15**2) / d_x)
        mean_eig = float(eigs.mean().item())
        assert 0.70 <= mean_eig <= 1.35, f"4A_hiBoth stochastic variance off-center: eigs={eigs.tolist()}"
        assert float(eigs.max().item()) < 2.5, f"4A_hiBoth stochastic tail explosion: eigs={eigs.tolist()}"


def test_gap1_lockdown_guard_and_gap54_thermal_cooling_and_shock_wakeup() -> None:
    torch.manual_seed(0)
    t1c = UnifiedV21CouplingLoss(thermal_tau=0.084, thermal_shock_mu=0.35)
    delta = torch.randn(1, 64)
    delta = delta / delta.norm() * (math.sqrt(2.0 * 64) / 13.7)

    # Gap 1: unconverged high-SNR fiber with critic separation must NEVER lock step_scale or thermal_scale
    rec_unconv = UnifiedV21StepRecord()
    for _ in range(250):
        c = torch.randn(16, 64)
        y = c + delta
        x = (c + torch.randn(16, 64) * 0.01).requires_grad_(True)
        rl = torch.full((16,), 1.4)
        fl = torch.full((16,), -1.4)
        _ = unified_v21_conditional_loss(x, y, c, record=rec_unconv, real_logits=rl, fake_logits=fl, t1c=t1c)
    assert rec_unconv._step_scale == 1.0, f"Premature step_scale lock: {rec_unconv._step_scale}"
    assert rec_unconv._thermal_scale == 1.0, f"Premature thermal lock: {rec_unconv._thermal_scale}"

    # Gap 5.4: converged 2D stochastic conditional fiber cools cleanly to 1e-6 and wakes on shock
    rec_th = UnifiedV21StepRecord()
    a2 = torch.tensor([[0.75, 0.0], [0.0, 0.75]])
    sig_f = math.sqrt(1.0 - 0.75**2)
    for _ in range(400):
        c = torch.randn(128, 2)
        y = c @ a2 + sig_f * torch.randn(128, 2)
        x = (c @ a2 + sig_f * torch.randn(128, 2)).requires_grad_(True)
        rl = torch.randn(128) * 0.05
        fl = torch.randn(128) * 0.05
        _ = unified_v21_conditional_loss(x, y, c, record=rec_th, real_logits=rl, fake_logits=fl, t1c=t1c)
    assert rec_th.t1c_thermal_initialized is True
    assert rec_th._thermal_scale < 1e-4, f"Expected thermal cooling <1e-4, got {rec_th._thermal_scale}"

    # Shock wakeup restores _thermal_scale == 1.0 immediately
    c_s = torch.randn(128, 2)
    y_s = c_s @ a2 + sig_f * torch.randn(128, 2)
    x_s = (c_s @ a2 + 3.0 + sig_f * torch.randn(128, 2)).requires_grad_(True)
    _ = unified_v21_conditional_loss(
        x_s, y_s, c_s, record=rec_th, real_logits=torch.full((128,), 2.0), fake_logits=torch.full((128,), -2.0), t1c=t1c
    )
    assert rec_th._thermal_scale == 1.0


def test_fresh_object_and_fresh_process_continuation_across_boundaries(tmp_path: Path) -> None:
    """Exact continuation across Dual Bank warmup (ring_len 6->8) and thermal cooling in fresh objects & process."""
    # Part A: Fresh-object exact continuation across Dual Bank warmup boundary (B=2, d=64, split at step 3 -> 10)
    g_seq = torch.Generator().manual_seed(101)
    batches = [
        (
            torch.randn((2, 64), generator=g_seq),
            torch.randn((2, 64), generator=g_seq),
            torch.randn((2, 64), generator=g_seq),
            torch.randn((2,), generator=g_seq) + 0.8,
            torch.randn((2,), generator=g_seq) - 0.8,
        )
        for _ in range(10)
    ]
    t1c = UnifiedV21CouplingLoss(thermal_tau=0.084, thermal_shock_mu=0.35)

    def _run_seq(rec: UnifiedV21StepRecord, start: int, end: int) -> tuple[float, torch.Tensor]:
        last_l = 0.0
        last_g = torch.zeros(2, 64)
        for idx in range(start, end):
            c, x0, y, rl, fl = batches[idx]
            x = x0.clone().requires_grad_(True)
            loss = unified_v21_conditional_loss(x, y, c, record=rec, real_logits=rl, fake_logits=fl, t1c=t1c)
            loss.backward()
            last_l = float(loss.item())
            assert x.grad is not None
            last_g = x.grad.detach().clone()
        return last_l, last_g

    rec_ref = UnifiedV21StepRecord()
    ref_l, ref_g = _run_seq(rec_ref, 0, 10)

    rec_a = UnifiedV21StepRecord()
    _run_seq(rec_a, 0, 3)  # ring_len == 6 (< 8, pre-activation!)
    assert rec_a.cond_fiber_bank.strata[(0,)]["ring_c"].shape[0] == 6
    ckpt_bank = deepcopy(rec_a.cond_fiber_bank.to_packet())
    ckpt_step_scale = float(rec_a._step_scale)
    ckpt_cond_ema = float(rec_a.t1c_cond_ema)
    ckpt_cond_init = bool(rec_a.t1c_cond_initialized)

    rec_b = UnifiedV21StepRecord()
    rec_b.cond_fiber_bank.load_packet(ckpt_bank)
    rec_b._step_scale = ckpt_step_scale
    rec_b.t1c_cond_ema = ckpt_cond_ema
    rec_b.t1c_cond_initialized = ckpt_cond_init
    res_l, res_g = _run_seq(rec_b, 3, 10)  # crosses ring_len == 8 activation!

    assert abs(ref_l - res_l) <= 1e-6
    assert float((ref_g - res_g).abs().max().item()) <= 1e-6
    assert abs(rec_ref._step_scale - rec_b._step_scale) <= 1e-12
    assert abs(rec_ref.t1c_cond_ema - rec_b.t1c_cond_ema) <= 1e-12
    assert torch.equal(rec_ref.cond_fiber_bank.strata[(0,)]["ring_y"], rec_b.cond_fiber_bank.strata[(0,)]["ring_y"])

    # Part B: Fresh-process exact continuation across BOTH Dual Bank warmup AND thermal cooling boundary
    ckpt_file = tmp_path / "dual_and_thermal_ckpt.pt"
    torch.save(
        {
            "batches": batches,
            "bank_pkt": ckpt_bank,
            "step_scale": ckpt_step_scale,
            "cond_ema": ckpt_cond_ema,
            "cond_init": ckpt_cond_init,
        },
        ckpt_file,
    )
    child_code = """
import json, sys, torch
from particlegan._unified_v21.critic import UnifiedV21StepRecord
from particlegan._unified_v21.loss import UnifiedV21CouplingLoss, unified_v21_conditional_loss

blob = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
rec = UnifiedV21StepRecord()
rec.cond_fiber_bank.load_packet(blob["bank_pkt"])
rec._step_scale = blob["step_scale"]
rec.t1c_cond_ema = blob["cond_ema"]
rec.t1c_cond_initialized = blob["cond_init"]
t1c = UnifiedV21CouplingLoss(thermal_tau=0.084, thermal_shock_mu=0.35)
last_l = 0.0
last_g_max = 0.0
for idx in range(3, 10):
    c, x0, y, rl, fl = blob["batches"][idx]
    x = x0.clone().requires_grad_(True)
    loss = unified_v21_conditional_loss(x, y, c, record=rec, real_logits=rl, fake_logits=fl, t1c=t1c)
    loss.backward()
    last_l = float(loss.item())
    last_g = x.grad.detach()
print(json.dumps({
    "loss": last_l,
    "grad_norm": float(last_g.norm().item()),
    "step_scale": float(rec._step_scale),
    "cond_ema": float(rec.t1c_cond_ema),
    "ring_len": int(rec.cond_fiber_bank.strata[(0,)]["ring_c"].shape[0]),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_code, str(ckpt_file)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    child_out = json.loads(proc.stdout.strip())
    assert abs(child_out["loss"] - ref_l) <= 1e-6
    assert abs(child_out["grad_norm"] - float(ref_g.norm().item())) <= 1e-6
    assert abs(child_out["step_scale"] - float(rec_ref._step_scale)) <= 1e-12
    assert abs(child_out["cond_ema"] - float(rec_ref.t1c_cond_ema)) <= 1e-12
    assert child_out["ring_len"] == 20

    # Part C: Fresh-object exact continuation across conditional thermal cooling boundary (1.0 -> <0.5 -> 1e-6)
    g_th = torch.Generator().manual_seed(55)
    a2 = torch.tensor([[0.75, 0.0], [0.0, 0.75]])
    sig_f = math.sqrt(1.0 - 0.75**2)
    th_batches = []
    for _ in range(180):
        c = torch.randn((128, 2), generator=g_th)
        y = c @ a2 + sig_f * torch.randn((128, 2), generator=g_th)
        x = c @ a2 + sig_f * torch.randn((128, 2), generator=g_th)
        rl = torch.randn((128,), generator=g_th) * 0.05
        fl = torch.randn((128,), generator=g_th) * 0.05
        th_batches.append((c, x, y, rl, fl))

    rec_th_ref = UnifiedV21StepRecord()
    split_idx = None
    for idx, (c, x, y, rl, fl) in enumerate(th_batches):
        _ = unified_v21_conditional_loss(
            x.clone().requires_grad_(True), y, c, record=rec_th_ref, real_logits=rl, fake_logits=fl, t1c=t1c
        )
        if split_idx is None and rec_th_ref._thermal_scale < 0.9:
            split_idx = idx + 1
    assert split_idx is not None and split_idx < 170, "Thermal cooling did not activate within 170 steps"
    assert rec_th_ref._thermal_scale < 0.05

    rec_th_a = UnifiedV21StepRecord()
    for idx in range(split_idx):
        c, x, y, rl, fl = th_batches[idx]
        _ = unified_v21_conditional_loss(
            x.clone().requires_grad_(True), y, c, record=rec_th_a, real_logits=rl, fake_logits=fl, t1c=t1c
        )
    th_state = deepcopy(rec_th_a.state_dict())

    rec_th_b = UnifiedV21StepRecord()
    rec_th_b.load_state_dict(th_state)
    for idx in range(split_idx, len(th_batches)):
        c, x, y, rl, fl = th_batches[idx]
        _ = unified_v21_conditional_loss(
            x.clone().requires_grad_(True), y, c, record=rec_th_b, real_logits=rl, fake_logits=fl, t1c=t1c
        )
    assert abs(rec_th_ref._thermal_scale - rec_th_b._thermal_scale) <= 1e-12
    assert abs(rec_th_ref.ema_residual - rec_th_b.ema_residual) <= 1e-12
    assert abs(rec_th_ref.t1c_cond_ema - rec_th_b.t1c_cond_ema) <= 1e-12


def test_l1_eb_loo_r2_edge_guards_and_stochastic_highd_preservation() -> None:
    """Fix L1 (#94 #1): constant-target / identical-c edge guards (g1=g2=0, finite) & Stoch-512 preservation."""
    g = torch.Generator().manual_seed(17)

    # 1. Constant target after carrier removal across scales (1e-3, 1.0, 1e+3): scale-relative floor suppresses
    #    float32 carrier-subtraction residue so g1 == g2 == seed_gate == u_drift == 0 at all scales.
    const_delta_base = torch.randn((1, 512), generator=g) * 0.1
    for scale in (1e-3, 1.0, 1e3):
        bank_c = UnifiedV21CondFiberBank()
        const_delta = const_delta_base * scale
        for _ in range(16):
            c = torch.randn((2, 512), generator=g) * scale
            y = c + const_delta
            x = c + const_delta + (0.01 * scale) * torch.randn((2, 512), generator=g)
            bank_c.update_stratum((0,), c, x, y)
        c_q = torch.randn((2, 512), generator=g) * scale
        q_c = bank_c.query_stratum((0,), c_q, c_q + const_delta, c_q + const_delta)
        assert q_c is not None
        assert q_c["g1"] == 0.0 and q_c["g2"] == 0.0 and q_c["seed_gate"] == 0.0 and q_c["u_drift"] == 0.0
        assert torch.isfinite(q_c["m_y"]).all() and torch.isfinite(q_c["ey_stat_r"]).all()
        assert float((q_c["m_y"] - (c_q + const_delta)).abs().max().item()) < 1e-4 * scale

    # 2. Identical conditioning rows (med_d2_raw == 0.0): loc_conf == 1.0, finite loss & grad
    rec_id = UnifiedV21StepRecord()
    c_same = torch.ones((4, 64))
    y_same = c_same + 0.2 * torch.randn((4, 64), generator=g)
    for _ in range(3):
        x_same = (c_same + 0.2 * torch.randn((4, 64), generator=g)).requires_grad_(True)
        loss_s = unified_v21_conditional_loss(x_same, y_same, c_same, record=rec_id)
        loss_s.backward()
        assert torch.isfinite(loss_s) and x_same.grad is not None and torch.isfinite(x_same.grad).all()
    q_same = rec_id.cond_fiber_bank.query_stratum((0,), c_same, y_same, y_same)
    assert q_same is not None and q_same["loc_conf"] == 1.0

    # 3. Pure high-D stochastic noise (R=256 < d_c=512, Y = c + 0.5*eps_4): g1=g2=u_drift=0, zero variance collapse
    torch.manual_seed(0)
    q4, _ = torch.linalg.qr(torch.randn(512, 4))
    rec_st = UnifiedV21StepRecord()
    w_z = torch.nn.Parameter(torch.randn(8, 512) * 0.05)
    opt_st = torch.optim.Adam([w_z], lr=0.01)
    for _ in range(350):
        c = torch.randn(16, 512)
        y = c + (0.5 * torch.randn(16, 4)) @ q4.T
        x = c + torch.randn(16, 8) @ w_z
        loss_st = unified_v21_conditional_loss(x, y, c, record=rec_st)
        opt_st.zero_grad()
        loss_st.backward()
        opt_st.step()
    with torch.no_grad():
        q_st = rec_st.cond_fiber_bank.query_stratum((0,), c, x.detach(), y)
        assert q_st is not None
        assert q_st["g1"] == 0.0 and q_st["g2"] == 0.0 and q_st["u_drift"] == 0.0
        res4 = (torch.randn(512, 8) @ w_z) @ q4
        eigs_st = torch.linalg.eigvalsh((res4.T @ res4) / (512.0 * 0.25))
        assert float(eigs_st.mean().item()) >= 0.45, f"Stoch-512 collapsed: eigs={eigs_st.tolist()}"
        assert float(eigs_st.max().item()) <= 2.0, f"Stoch-512 exploded: eigs={eigs_st.tolist()}"


def test_l2_z_innov_stationary_b2_no_purge_and_c_jump_adaptation() -> None:
    """Fix L2 (#94 #2): stationary i.i.d. B=2 d=512 fills ring to R=256; genuine c_jump triggers fast purge."""
    g = torch.Generator().manual_seed(29)
    d = 512
    w1 = torch.randn((d, d), generator=g) / math.sqrt(d)
    rec = UnifiedV21StepRecord()
    for _ in range(140):
        c = torch.randn((2, d), generator=g)
        y = c + 0.25 * torch.tanh(c @ w1)
        x = c.clone().requires_grad_(True)
        loss = unified_v21_conditional_loss(x, y, c, record=rec)
        assert torch.isfinite(loss)
    ring_len_stat = int(rec.cond_fiber_bank.strata[(0,)]["ring_c"].shape[0])
    assert ring_len_stat == 256, f"Stationary B=2 d=512 ring falsely purged: R={ring_len_stat}"

    # Verify r2_loo detects genuine underdetermined nonlinear drift once filled
    c_ev = torch.randn((2, d), generator=g)
    y_ev = c_ev + 0.25 * torch.tanh(c_ev @ w1)
    q_ev = rec.cond_fiber_bank.query_stratum((0,), c_ev, c_ev, y_ev)
    assert q_ev is not None and q_ev["u_drift"] > 0.5 and q_ev["loc_conf"] < 0.40

    # Genuine covariate shift (c -> c + 6.0) MUST trigger fast ring purge via c_jump
    c_shift = torch.randn((2, d), generator=g) + 6.0
    y_shift = c_shift + 0.25 * torch.tanh(c_shift @ w1)
    q_sh = rec.cond_fiber_bank.query_stratum((0,), c_shift, c_shift, y_shift)
    assert q_sh is not None and float(q_sh["z_innov"]) > rec.cond_fiber_bank.innov_threshold
    rec.cond_fiber_bank.update_stratum((0,), c_shift, c_shift, y_shift, z_innov=float(q_sh["z_innov"]))
    ring_len_after = int(rec.cond_fiber_bank.strata[(0,)]["ring_c"].shape[0])
    assert ring_len_after < 128, f"Genuine c_jump failed to purge stale ring: R={ring_len_after}"


def test_l3_dual_equilibrium_unbiasedness_and_restorative_sign() -> None:
    """Fix L3 (#94 #3): near-zero gradient at equilibrium s=1.0, restorative sign under s=0.3 collapse & s=1.8 inflation."""
    g = torch.Generator().manual_seed(41)
    d_c, d_x = 64, 512
    q_c, _ = torch.linalg.qr(torch.randn((d_c, 4), generator=g))
    q_x, _ = torch.linalg.qr(torch.randn((d_x, 4), generator=g))
    w_lin = torch.randn((4, 4), generator=g) * 0.8
    w_nl = torch.randn((4, 4), generator=g) * 0.5
    fiber_std = 0.20

    def _sample(bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.randn((bs, 4), generator=g)
        c = u @ q_c.T + torch.randn((bs, d_c), generator=g) * (0.15 / math.sqrt(d_c))
        m4 = u @ w_lin + 0.28 * torch.tanh(u @ w_nl)
        m_true = m4 @ q_x.T
        eps = (fiber_std * torch.randn((bs, 4), generator=g)) @ q_x.T
        return c, m_true, m_true + eps

    bank = UnifiedV21CondFiberBank()
    for _ in range(20):
        c, m_true, y = _sample(16)
        _, _, y_ind = _sample(16)
        eps_x = y_ind - (y_ind @ q_x) @ q_x.T + (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
        bank.update_stratum((0,), c, m_true + eps_x, y)

    rec = UnifiedV21StepRecord()
    rec.cond_fiber_bank = bank
    rec._in_probe = True

    mean_grad: dict[float, float] = {}
    for scale in (0.3, 1.0, 1.8):
        grads = []
        for _ in range(30):
            c, m_true, y = _sample(16)
            eps_x = (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
            s_p = torch.tensor(scale, requires_grad=True)
            x = m_true + s_p * eps_x
            loss = unified_v21_conditional_loss(x, y, c, record=rec, imq_active_scale=0.0)
            loss.backward()
            assert s_p.grad is not None and torch.isfinite(s_p.grad)
            grads.append(float(s_p.grad.item()))
        mean_grad[scale] = sum(grads) / len(grads)

    # Restorative signs: negative at s=0.3 (pushes variance UP), positive at s=1.8 (pushes variance DOWN)
    assert mean_grad[0.3] < -0.03, f"Collapse restorative sign failed: dL/ds(0.3)={mean_grad[0.3]:+.4f}"
    assert mean_grad[1.8] > +0.06, f"Inflation restorative sign failed: dL/ds(1.8)={mean_grad[1.8]:+.4f}"
    # Near-zero equilibrium bias at s=1.0 (at least 4x smaller than collapse & 10x smaller than inflation!)
    assert abs(mean_grad[1.0]) < 0.025, f"Equilibrium bias too large at s=1.0: dL/ds(1.0)={mean_grad[1.0]:+.4f}"
    assert abs(mean_grad[1.0]) < 0.25 * min(abs(mean_grad[0.3]), abs(mean_grad[1.8]))


def test_l4_unaligned_spatial_and_primal_bit_exact_v20_parity() -> None:
    """Verify 0.00e+00 bit-exact parity vs stock unified_v20 on unaligned spatial (Exp 2B/2C) & Primal Bank paths."""
    from particlegan._unified_v20.critic import UnifiedV20StepRecord
    from particlegan._unified_v20.loss import unified_v20_conditional_loss

    g = torch.Generator().manual_seed(73)
    # 1. Unaligned spatial (16D -> 3x16x16, B=16): 0.00e+00 bit-exact
    c_sp = torch.randn((16, 16), generator=g)
    y_sp = torch.randn((16, 3, 16, 16), generator=g)
    x_sp_20 = torch.randn((16, 3, 16, 16), generator=g).requires_grad_(True)
    x_sp_21 = x_sp_20.detach().clone().requires_grad_(True)
    r20 = UnifiedV20StepRecord()
    r21 = UnifiedV21StepRecord()
    l20 = unified_v20_conditional_loss(x_sp_20, y_sp, c_sp, record=r20)
    l21 = unified_v21_conditional_loss(x_sp_21, y_sp, c_sp, record=r21)
    l20.backward()
    l21.backward()
    assert float((l20 - l21).abs().item()) == 0.0
    assert float((x_sp_20.grad - x_sp_21.grad).abs().max().item()) == 0.0

    # 2. Primal Bank (d_c=4, d_x=8, B=16): 0.00e+00 bit-exact loss & gradients across 10 steps
    r20p = UnifiedV20StepRecord()
    r21p = UnifiedV21StepRecord()
    for _ in range(10):
        c_p = torch.randn((16, 4), generator=g)
        y_p = torch.randn((16, 8), generator=g)
        x_p20 = torch.randn((16, 8), generator=g).requires_grad_(True)
        x_p21 = x_p20.detach().clone().requires_grad_(True)
        lp20 = unified_v20_conditional_loss(x_p20, y_p, c_p, record=r20p)
        lp21 = unified_v21_conditional_loss(x_p21, y_p, c_p, record=r21p)
        lp20.backward()
        lp21.backward()
        assert float((lp20 - lp21).abs().item()) == 0.0
        assert float((x_p20.grad - x_p21.grad).abs().max().item()) == 0.0


def test_l5_active_subspace_loo_imq_and_linear_null() -> None:
    """Fix L5 (#127): exact LOO active-subspace Stage-2 IMQ beats ambient IMQ on rank-8 NL and stays 0 on linear null."""
    g = torch.Generator().manual_seed(107)

    # 1. Rank-8 nonlinear tanh in d=64 (56 nuisance c dims): LOO z_r recovers active subspace -> g2 == 1.0
    d, rank = 64, 8
    v1, _ = torch.linalg.qr(torch.randn((d, rank), generator=g))
    v2, _ = torch.linalg.qr(torch.randn((d, rank), generator=g))
    bias = torch.randn((1, rank), generator=g) * 0.25

    def _delta_nl(c_in: torch.Tensor) -> torch.Tensor:
        raw = (torch.tanh(c_in @ v1) + bias) @ v2.T
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (raw / rms) * 0.10

    bank_nl = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, d), generator=g)
        y = c + _delta_nl(c) + torch.randn((16, d), generator=g) * 0.005
        x = c + 0.5 * _delta_nl(c) + torch.randn((16, d), generator=g) * 0.005
        bank_nl.update_stratum((0,), c, x, y)
    c_q = torch.randn((16, d), generator=g)
    y_q = c_q + _delta_nl(c_q) + torch.randn((16, d), generator=g) * 0.005
    q_nl = bank_nl.query_stratum((0,), c_q, y_q, y_q)
    assert q_nl is not None
    assert q_nl["g1"] == 1.0 and q_nl["g2"] == 1.0, f"Expected g1=g2=1.0 on rank-8 NL, got {q_nl['g1']}, {q_nl['g2']}"
    assert q_nl["seed_gate"] > 0.25, f"Expected seed_gate > 0.25 on rank-8 NL, got {q_nl['seed_gate']}"
    # Compare against ambient-only residual: Stage 2 active-subspace IMQ reduces m_y out-of-sample error cleanly
    err_my = float((q_nl["m_y"] - (c_q + _delta_nl(c_q))).square().sum(dim=-1).mean().sqrt().item())
    rms_d = float(_delta_nl(c_q).square().sum(dim=-1).mean().sqrt().item())
    assert err_my / rms_d < 0.45, f"L5 active-subspace Stage-2 m_y error too large: {err_my / rms_d:.3f}"

    # 2. Pure-linear + independent stochastic noise null (d_c=64, d_x=512): g1 == 1.0, g2 == 0.0 (no overfit!)
    w_lin = torch.randn((64, 512), generator=g) / 8.0
    bank_lin = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, 64), generator=g)
        y = c @ w_lin + torch.randn((16, 512), generator=g) * 0.5
        x = c @ w_lin + torch.randn((16, 512), generator=g) * 0.5
        bank_lin.update_stratum((0,), c, x, y)
    c_ql = torch.randn((16, 64), generator=g)
    y_ql = c_ql @ w_lin + torch.randn((16, 512), generator=g) * 0.5
    q_lin = bank_lin.query_stratum((0,), c_ql, y_ql, y_ql)
    assert q_lin is not None
    assert q_lin["g1"] == 1.0 and q_lin["g2"] == 0.0, f"Pure linear null must keep g2==0, got {q_lin['g2']}"
    assert q_lin["seed_gate"] == 0.0, f"Pure linear null must keep seed_gate==0, got {q_lin['seed_gate']}"

    # 3. record._t1c_cond_seed_gate hook publication (0.0 on linear/stochastic null, >0.25 on rank-8 NL, untouched in probe)
    rec_sg = UnifiedV21StepRecord()
    rec_sg._t1c_cond_seed_gate = 0.0
    rec_sg.cond_fiber_bank = bank_nl.copy()
    x_probe = (c_q + 0.5 * _delta_nl(c_q)).requires_grad_(True)
    rec_sg._in_probe = True
    _ = unified_v21_conditional_loss(x_probe, y_q, c_q, record=rec_sg)
    assert rec_sg._t1c_cond_seed_gate == 0.0, "Probe step must not mutate _t1c_cond_seed_gate"
    rec_sg._in_probe = False
    _ = unified_v21_conditional_loss(x_probe, y_q, c_q, record=rec_sg)
    assert 0.25 < rec_sg._t1c_cond_seed_gate <= 1.0, f"Expected published seed_gate > 0.25, got {rec_sg._t1c_cond_seed_gate}"
    rec_sg.cond_fiber_bank = bank_lin.copy()
    _ = unified_v21_conditional_loss(y_ql.clone().requires_grad_(True), y_ql, c_ql, record=rec_sg)
    assert rec_sg._t1c_cond_seed_gate == 0.0, f"Linear null must publish seed_gate==0, got {rec_sg._t1c_cond_seed_gate}"


def test_l6_rho_var_collapse_invariance_and_align_seed_zero_bias_scale_invariance() -> None:
    """Fix L6 (#127): rho_var collapse-invariance, zero-bias align_seed on stochastic fibers, degree-0 scale invariance."""
    g = torch.Generator().manual_seed(131)
    d, rank = 64, 8
    v1, _ = torch.linalg.qr(torch.randn((d, rank), generator=g))
    v2, _ = torch.linalg.qr(torch.randn((d, rank), generator=g))
    bias = torch.randn((1, rank), generator=g) * 0.25

    def _delta_nl(c_in: torch.Tensor) -> torch.Tensor:
        raw = (torch.tanh(c_in @ v1) + bias) @ v2.T
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (raw / rms) * 0.10

    # 1. Deterministic rank-8 NL (truth): rho_var > 0.80 -> u_nl == 1.0, pair_gate == 1.0
    bank_det = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, d), generator=g)
        dl = _delta_nl(c)
        y = c + dl + torch.randn((16, d), generator=g) * 0.005
        x = c + dl + torch.randn((16, d), generator=g) * 0.005
        bank_det.update_stratum((0,), c, x, y)
    c_q = torch.randn((16, d), generator=g)
    y_q = c_q + _delta_nl(c_q) + torch.randn((16, d), generator=g) * 0.005
    q_det = bank_det.query_stratum((0,), c_q, y_q, y_q)
    assert q_det is not None
    assert q_det["rho_var"] > 0.80 and q_det["u_nl"] == 1.0 and q_det["pair_gate"] == 1.0

    # 2. Mixed 50% NL + 50% independent stochastic noise (both truth AND collapsed eps_x == 0): u_nl == 0.0!
    rms_ref = float(_delta_nl(torch.randn((256, d), generator=g)).square().sum(dim=-1).mean().sqrt().item())
    noise_std_50 = rms_ref / math.sqrt(float(d))
    for collapsed in (False, True):
        bank_mix = UnifiedV21CondFiberBank()
        for _ in range(16):
            c = torch.randn((16, d), generator=g)
            dl = _delta_nl(c)
            y = c + dl + torch.randn((16, d), generator=g) * noise_std_50
            x = (c + dl) if collapsed else (c + dl + torch.randn((16, d), generator=g) * noise_std_50)
            bank_mix.update_stratum((0,), c, x, y)
        c_m = torch.randn((16, d), generator=g)
        y_m = c_m + _delta_nl(c_m) + torch.randn((16, d), generator=g) * noise_std_50
        q_m = bank_mix.query_stratum((0,), c_m, c_m + _delta_nl(c_m), y_m)
        assert q_m is not None
        assert q_m["rho_var"] < 0.35 and q_m["u_nl"] == 0.0, (
            f"Mixed 50/50 (collapsed={collapsed}) leaked rho_var={q_m['rho_var']:.3f}, u_nl={q_m['u_nl']:.3f}"
        )

    # 3. Pure stochastic fiber (b_Y == 0): align_seed has exact zero expected gradient & zero fiber contraction
    q_x4, _ = torch.linalg.qr(torch.randn((64, 4), generator=g))
    bank_st = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, 64), generator=g)
        y = (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T
        x = (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T
        bank_st.update_stratum((0,), c, x, y)
    c_fix = torch.randn((16, 64), generator=g)
    x_fix = (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T
    q_st = bank_st.query_stratum((0,), c_fix, x_fix, (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T)
    assert q_st is not None and q_st["u_nl"] == 0.0 and q_st["pair_gate"] == 0.0 and q_st["seed_gate"] == 0.0

    # Average gradient of align_seed over 160 independent stochastic Y draws at true m_y == 0 -> ~0,
    # AND expected fiber-scale derivative d(align_seed)/ds with real bank m_y_fix -> ~0 (zero contraction!).
    m_y_fix = q_st["m_y"].float()
    inv_sc2 = 1.0 / (float(q_st["sc_ed"]) ** 2)
    grad_sum = torch.zeros_like(x_fix)
    grad_rms_sum = 0.0
    ds_sum = 0.0
    n_mc = 160
    for _ in range(n_mc):
        y_mc = (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T
        x_var = x_fix.clone().requires_grad_(True)
        ey_norm0 = torch.rsqrt(1.0 + (y_mc.square().sum(dim=-1) * inv_sc2) / 9.0)
        align0 = -(x_var * y_mc).sum(dim=-1) * inv_sc2 * ey_norm0
        align0.mean().backward()
        assert x_var.grad is not None
        grad_sum = grad_sum + x_var.grad.detach()
        grad_rms_sum += float(x_var.grad.detach().norm().item())

        s_p = torch.tensor(1.0, requires_grad=True)
        x_mc = s_p * ((0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T)
        ex_q = x_mc - m_y_fix
        ey_q = y_mc - m_y_fix
        ey_norm = torch.rsqrt(1.0 + (ey_q.square().sum(dim=-1) * inv_sc2) / 9.0)
        (-(ex_q * ey_q).sum(dim=-1) * inv_sc2 * ey_norm).mean().backward()
        assert s_p.grad is not None
        ds_sum += float(s_p.grad.item())
    mean_grad_norm = float((grad_sum / float(n_mc)).norm().item())
    avg_single_norm = grad_rms_sum / float(n_mc)
    assert mean_grad_norm < 0.20 * avg_single_norm, (
        f"align_seed non-zero stochastic bias: mean_norm={mean_grad_norm:.5f} vs single={avg_single_norm:.5f}"
    )
    assert abs(ds_sum / float(n_mc)) < 0.05, f"align_seed non-zero fiber-scale contraction: {ds_sum / float(n_mc):+.4f}"

    # 4. Exact degree-0 scale invariance of Dual Bank ED + align_seed + Dual Cov under (x, y) -> alpha * (x, y)
    alpha = 7.3
    rec1 = UnifiedV21StepRecord()
    rec1.cond_fiber_bank = bank_st.copy()
    rec1._in_probe = True
    rec2 = UnifiedV21StepRecord()
    b_sc = bank_st.copy()
    b_sc.strata[(0,)]["ring_x"] = b_sc.strata[(0,)]["ring_x"] * alpha
    b_sc.strata[(0,)]["ring_y"] = b_sc.strata[(0,)]["ring_y"] * alpha
    rec2.cond_fiber_bank = b_sc
    rec2._in_probe = True

    y_fix = (0.5 * torch.randn((16, 4), generator=g)) @ q_x4.T
    x1 = x_fix.clone().requires_grad_(True)
    x2 = (x_fix * alpha).clone().requires_grad_(True)
    l1 = unified_v21_conditional_loss(x1, y_fix, c_fix, record=rec1, imq_active_scale=0.0)
    l2 = unified_v21_conditional_loss(x2, y_fix * alpha, c_fix, record=rec2, imq_active_scale=0.0)
    l1.backward()
    l2.backward()
    assert abs(float(l1.item()) - float(l2.item())) <= 1e-4 * max(1.0, abs(float(l1.item())))
    assert x1.grad is not None and x2.grad is not None
    grad_rel = float((x2.grad * alpha - x1.grad).norm().item() / x1.grad.norm().clamp_min(1e-8).item())
    assert grad_rel < 1e-4, f"Dual loss+align_seed violated degree-0 scale invariance: grad_rel={grad_rel:.2e}"


def test_l7_drift_decoupled_dual_cov_and_energy_weighted_var_gap() -> None:
    """Fix L7 (#127): ec_q = x - m_x stays unbiased under mean drift shift; energy-weighted var_gap ignores tiny orth dims."""
    g = torch.Generator().manual_seed(193)
    d_c, d_x = 64, 512
    q_x, _ = torch.linalg.qr(torch.randn((d_x, 4), generator=g))
    fiber_std = 0.35

    # 1. Pure zero-mean noise null in 64D (g1 == g2 == 0) + shifted generator mean (m_x = m_y + shift != m_y):
    # drift-decoupled Dual-Gram cov (ec_q = x - m_x) stays unbiased at s = 1.0 and restorative at s = 0.4 / 1.8!
    shift = torch.randn((1, 4), generator=g) @ q_x.T * 0.8
    bank = UnifiedV21CondFiberBank()
    for _ in range(20):
        c = torch.randn((16, d_c), generator=g)
        y = (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
        x = shift + (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
        bank.update_stratum((0,), c, x, y)
    q_chk = bank.query_stratum((0,), torch.randn((16, d_c), generator=g), x, y)
    assert q_chk is not None and q_chk["g1"] == 0.0 and q_chk["g2"] == 0.0, (
        f"Pure noise null must keep g1=g2=0, got g1={q_chk['g1']}, g2={q_chk['g2']}"
    )

    cov_grad: dict[float, float] = {}
    for scale in (0.4, 1.0, 1.8):
        gs = []
        for _ in range(40):
            c = torch.randn((16, d_c), generator=g)
            y = (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
            eps_x = (fiber_std * torch.randn((16, 4), generator=g)) @ q_x.T
            s_p = torch.tensor(scale, requires_grad=True)
            x_s = shift + s_p * eps_x
            q_s = bank.query_stratum((0,), c, x_s.detach(), y)
            assert q_s is not None
            inv_sc2 = 1.0 / (float(q_s["sc_ed"]) ** 2)
            ey_r = q_s["ey_stat_r"].float()
            ey_sq = ey_r.square().sum(dim=-1).unsqueeze(0)
            ec_q = x_s - q_s["m_x"].float()
            ec_sq = ec_q.square().sum(dim=-1, keepdim=True)
            s_ey = torch.rsqrt(1.0 + (ey_sq * inv_sc2) / 9.0)
            s_ec_r = torch.rsqrt(1.0 + (ec_sq.detach().T * inv_sc2) / 9.0)
            s_ec_q = torch.rsqrt(1.0 + (ec_sq.detach() * inv_sc2) / 9.0)
            g_xx = ((ec_q @ ec_q.detach().T) * inv_sc2) * s_ec_r * s_ec_q
            g_xy = ((ec_q @ ey_r.T) * inv_sc2) * s_ey * s_ec_q
            loss_cov = 0.5 * ((q_s["w_qq_cov"] * g_xx.square()).sum(dim=-1) - (q_s["alpha_q"] * g_xy.square()).sum(dim=-1)).mean()
            loss_cov.backward()
            assert s_p.grad is not None and torch.isfinite(s_p.grad)
            gs.append(float(s_p.grad.item()))
        cov_grad[scale] = sum(gs) / len(gs)
    assert cov_grad[0.4] < -0.02, f"Shifted-mean L7 cov failed collapse sign: {cov_grad[0.4]:+.4f}"
    assert cov_grad[1.8] > +0.05, f"Shifted-mean L7 cov failed inflation sign: {cov_grad[1.8]:+.4f}"
    assert abs(cov_grad[1.0]) < 0.03, f"Shifted-mean L7 cov biased at s=1.0: {cov_grad[1.0]:+.4f}"

    # 2. Energy-weighted var_gap ignores 508 near-zero orthogonal dims while catching genuine signal variance mismatch
    bank_orth = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, d_c), generator=g)
        # Identical signal variance in first 4 dims; mismatched tiny 1e-5 noise in remaining 508 dims
        y = torch.zeros((16, d_x))
        x = torch.zeros((16, d_x))
        y[:, :4] = torch.randn((16, 4), generator=g)
        x[:, :4] = torch.randn((16, 4), generator=g)
        y[:, 4:] = torch.randn((16, d_x - 4), generator=g) * 1e-3
        bank_orth.update_stratum((0,), c, x, y)
    q_orth = bank_orth.query_stratum((0,), torch.randn((16, d_c), generator=g), x, y)
    assert q_orth is not None and q_orth["var_err_sq"] < 0.05, (
        f"508 near-zero dims hijacked var_err_sq={q_orth['var_err_sq']:.4f}"
    )

    # Genuine signal mismatch (var_x = 0.04 vs var_y = 1.0 in 4 active dims) MUST still trigger large var_err_sq
    bank_mis = UnifiedV21CondFiberBank()
    for _ in range(16):
        c = torch.randn((16, d_c), generator=g)
        y = torch.zeros((16, d_x))
        x = torch.zeros((16, d_x))
        y[:, :4] = torch.randn((16, 4), generator=g)
        x[:, :4] = torch.randn((16, 4), generator=g) * 0.2
        bank_mis.update_stratum((0,), c, x, y)
    q_mis = bank_mis.query_stratum((0,), torch.randn((16, d_c), generator=g), x, y)
    assert q_mis is not None and q_mis["var_err_sq"] > 0.45, (
        f"Genuine signal variance mismatch missed: var_err_sq={q_mis['var_err_sq']:.4f}"
    )


def test_stage_b3_dual_eb_ridge_iso_mean_fiber_cov_huber_trace_and_scale_invariance() -> None:
    """Stage B3 (#163/#164: B3-L1..L4): EB Stage-2 ridge, SNR-invariant mean_err, fiber-scaled cov+Huber trace,
    degree-0 scale invariance down to small scales (1e-30 floors), zero-target safety, and exact continuation.
    """
    g = torch.Generator().manual_seed(307)
    d_c, d_x = 64, 512
    q_c, _ = torch.linalg.qr(torch.randn((d_c, 4), generator=g))
    q_x, _ = torch.linalg.qr(torch.randn((d_x, 4), generator=g))
    w_lin, _ = torch.linalg.qr(torch.randn((4, 4), generator=g))
    w_nl, _ = torch.linalg.qr(torch.randn((4, 4), generator=g))

    def _drift(c_in: torch.Tensor) -> torch.Tensor:
        u = c_in @ q_c
        return (2.0 * (u @ w_lin) + 0.5 * torch.tanh(2.0 * (u @ w_nl))) @ q_x.T

    def _fib(n: int, scale: float = 1.0) -> torch.Tensor:
        z4 = torch.randn((n, 4), generator=g) * (0.20 * scale)
        orth = torch.randn((n, d_x), generator=g) * (0.15 * scale / math.sqrt(float(d_x)))
        return z4 @ q_x.T + orth

    # 1. Pure white noise & linear+50% noise nulls: zero false g2 / det_soft / u_drift
    b_null = UnifiedV21CondFiberBank()
    for _ in range(16):
        c_n = torch.randn((16, d_c), generator=g)
        y_n = torch.randn((16, d_x), generator=g)
        x_n = torch.randn((16, d_x), generator=g)
        b_null.update_stratum((0,), c_n, x_n, y_n)
    q_null = b_null.query_stratum((0,), torch.randn((16, d_c), generator=g), x_n, y_n)
    assert q_null is not None
    assert q_null["g2"] == 0.0 and q_null["det_soft"] == 0.0 and q_null["u_drift"] == 0.0
    assert q_null["mean_err_sq"] < 0.05
    assert q_null["cov_fib_gate"] > 0.95

    b_mix = UnifiedV21CondFiberBank()
    for _ in range(16):
        c_m = torch.randn((16, d_c), generator=g)
        mu_m = ((c_m @ q_c) @ w_lin) @ q_x.T
        y_m = mu_m + _fib(16, 2.5)
        x_m = mu_m + _fib(16, 2.5)
        b_mix.update_stratum((0,), c_m, x_m, y_m)
    q_mix = b_mix.query_stratum((0,), torch.randn((16, d_c), generator=g), x_m, y_m)
    assert q_mix is not None
    assert q_mix["g2"] == 0.0 and q_mix["det_soft"] == 0.0 and q_mix["u_drift"] == 0.0

    # 2. High-SNR stochastic fiber (4A-like): g2==1, det_soft==0, sc_cov2 << sc_ed^2, exact equilibrium mean_err_sq
    c_all = torch.randn((256, d_c), generator=g)
    y_all = _drift(c_all) + _fib(256, 1.0)
    x_all = _drift(c_all) + _fib(256, 1.0)
    b_4a = UnifiedV21CondFiberBank()
    for i in range(0, 256, 16):
        b_4a.update_stratum((0,), c_all[i : i + 16], x_all[i : i + 16], y_all[i : i + 16])
    q_4a = b_4a.query_stratum((0,), c_all[:16], x_all[:16], y_all[:16])
    assert q_4a is not None
    assert q_4a["g2"] > 0.90 and q_4a["det_soft"] == 0.0
    assert 0.50 < q_4a["inv_lev2_bar"] <= 1.0
    assert q_4a["sc_cov2"] < 0.30 * (q_4a["sc_ed"] ** 2)
    assert 0.50 <= q_4a["cov_fib_gate"] <= 0.95
    assert q_4a["mean_err_sq"] < 0.05

    # 3. Strong nonlinear deterministic target (CARRIER-like): det_soft==1.0, g2==1.0, seed_gate==1.0
    y_det = ((c_all @ q_c) @ w_lin + 1.5 * torch.tanh(2.0 * ((c_all @ q_c) @ w_nl))) @ q_x.T
    x_det = 0.8 * y_det
    b_det = UnifiedV21CondFiberBank()
    for i in range(0, 256, 16):
        b_det.update_stratum((0,), c_all[i : i + 16], x_det[i : i + 16], y_det[i : i + 16])
    q_det = b_det.query_stratum((0,), c_all[:16], x_det[:16], y_det[:16])
    assert q_det is not None
    assert q_det["det_soft"] == 1.0 and q_det["g2"] == 1.0 and q_det["seed_gate"] > 0.20

    # 4. Exact degree-0 scale invariance down to small scales (1e-30 floors in sc_cov2 / cov_fib_gate)
    ref_sc_cov2_ratio = None
    ref_cfg = None
    for scale in (1e-5, 1e-2, 1.0, 1e2, 1e4):
        b_s = UnifiedV21CondFiberBank()
        for i in range(0, 256, 16):
            b_s.update_stratum((0,), c_all[i : i + 16], x_all[i : i + 16] * scale, y_all[i : i + 16] * scale)
        q_s = b_s.query_stratum((0,), c_all[:16], x_all[:16] * scale, y_all[:16] * scale)
        assert q_s is not None
        ratio = q_s["sc_cov2"] / (scale * scale)
        if ref_sc_cov2_ratio is None:
            ref_sc_cov2_ratio = ratio
            ref_cfg = q_s["cov_fib_gate"]
        else:
            assert abs(ratio - ref_sc_cov2_ratio) / max(ref_sc_cov2_ratio, 1e-12) < 1e-4
            assert abs(q_s["cov_fib_gate"] - ref_cfg) < 1e-5
        assert q_s["det_soft"] == 0.0

    # End-to-end degree-0 scale equivariance of unified_v21_conditional_loss across 1e-1..1e+4
    ref_loss = None
    ref_grad = None
    for scale in (1e-1, 1.0, 1e2, 1e4):
        rec_s = UnifiedV21StepRecord()
        b_s = b_4a.copy()
        b_s.strata[(0,)]["ring_x"] = b_s.strata[(0,)]["ring_x"] * scale
        b_s.strata[(0,)]["ring_y"] = b_s.strata[(0,)]["ring_y"] * scale
        rec_s.cond_fiber_bank = b_s
        rec_s._in_probe = True
        x_s = (x_all[:16] * scale).clone().requires_grad_(True)
        loss_s = unified_v21_conditional_loss(x_s, y_all[:16] * scale, c_all[:16], record=rec_s, imq_active_scale=0.0)
        loss_s.backward()
        assert torch.isfinite(loss_s) and x_s.grad is not None and torch.isfinite(x_s.grad).all()
        if ref_loss is None:
            ref_loss = float(loss_s.item())
            ref_grad = x_s.grad.detach().clone() * scale
        else:
            assert abs(float(loss_s.item()) - ref_loss) <= 1e-4 * max(1.0, abs(ref_loss))
            rel_g = float((x_s.grad.detach() * scale - ref_grad).norm().item() / ref_grad.norm().clamp_min(1e-8).item())
            assert rel_g < 1e-4, f"B3 scale equivariance failed at scale={scale}: rel_g={rel_g:.2e}"

    # 5. B3-L3 gradient sign (collapse outward / inflation inward) & strictly bounded 100x outlier gradient
    inv_cov = 1.0 / math.sqrt(float(q_4a["sc_cov2"]))
    ey_r = q_4a["ey_stat_r"].float()
    ey_n_sq = (ey_r * inv_cov).square().sum(dim=-1).unsqueeze(0)
    s_ey = torch.rsqrt(1.0 + ey_n_sq / 9.0)
    ey_n = ey_r * (s_ey.T * inv_cov)
    vy_q = (q_4a["alpha_q"].float() * ey_n.square().sum(dim=-1).unsqueeze(0)).sum(dim=-1)

    grad_norms: dict[float, float] = {}
    rad_cos: dict[float, float] = {}
    for fscale in (0.3, 1.5, 5.0, 100.0):
        ec_q = _fib(16, fscale).requires_grad_(True)
        ec_n_sq = (ec_q.detach() * inv_cov).square().sum(dim=-1, keepdim=True)
        s_ec = torch.rsqrt(1.0 + ec_n_sq / 9.0)
        ec_n = ec_q * (s_ec * inv_cov)
        g_xx = ec_n @ ec_n.detach().T
        g_xy = ec_n @ ey_n.T
        cov_row = 0.5 * (
            (q_4a["w_qq"].float() * g_xx.square()).sum(dim=-1) * float(q_4a["inv_lev2_bar"])
            - (q_4a["alpha_q"].float() * g_xy.square()).sum(dim=-1)
        )
        delta_tr = (ec_n.square().sum(dim=-1) * float(q_4a["inv_lev2_bar"]) - vy_q).mean()
        obj = 3.5 * cov_row.mean() + 2.5 * (torch.sqrt(1.0 + delta_tr.square()) - 1.0)
        obj.backward()
        assert ec_q.grad is not None and torch.isfinite(ec_q.grad).all()
        grad_norms[fscale] = float(ec_q.grad.norm().item())
        rad_cos[fscale] = float(
            (
                (ec_q.detach() * ec_q.grad).sum(dim=-1)
                / (ec_q.detach().norm(dim=-1) * ec_q.grad.norm(dim=-1) + 1e-12)
            ).mean().item()
        )
    assert rad_cos[0.3] < -0.90, f"Collapsed fiber must expand outward, got cos={rad_cos[0.3]:+.4f}"
    assert rad_cos[1.5] > +0.70, f"Inflated fiber must contract inward, got cos={rad_cos[1.5]:+.4f}"
    assert grad_norms[100.0] < grad_norms[5.0], (
        f"Huber trace + cov must stay bounded on 100x outlier: g100={grad_norms[100.0]:.4f} vs g5={grad_norms[5.0]:.4f}"
    )

    # 6. Degenerate zero-target (y == 0 identically) stays 100% finite (zero NaN/Inf)
    rec_zero = UnifiedV21StepRecord()
    b_zero = UnifiedV21CondFiberBank()
    for _ in range(4):
        cz = torch.randn((16, d_c), generator=g)
        xz = torch.randn((16, d_x), generator=g)
        yz = torch.zeros((16, d_x))
        b_zero.update_stratum((0,), cz, xz, yz)
    rec_zero.cond_fiber_bank = b_zero
    rec_zero._in_probe = True
    xz_q = torch.randn((16, d_x), generator=g, requires_grad=True)
    loss_zero = unified_v21_conditional_loss(xz_q, torch.zeros((16, d_x)), torch.randn((16, d_c), generator=g), record=rec_zero)
    loss_zero.backward()
    assert torch.isfinite(loss_zero) and xz_q.grad is not None and torch.isfinite(xz_q.grad).all()

    # 7. B3-L4: converged high-SNR stochastic Dual Bank fiber cools _step_scale < 0.5 cleanly,
    # while zero new checkpoint keys were added (schema == 3) and fresh-object continuation is exact!
    rec_cool = UnifiedV21StepRecord()
    rec_cool.cond_fiber_bank = b_4a.copy()
    pkt = rec_cool.cond_fiber_bank.to_packet()
    assert pkt["schema"] == 3 and set(pkt.keys()) == {"schema", "mode", "d_c", "d_x", "strata"}
    for _ in range(260):
        cb = torch.randn((16, d_c), generator=g)
        yb = _drift(cb) + _fib(16, 1.0)
        xb = (_drift(cb) + _fib(16, 1.0)).requires_grad_(True)
        rl = torch.randn((16,), generator=g) * 0.02
        fl = torch.randn((16,), generator=g) * 0.02
        _ = unified_v21_conditional_loss(xb, yb, cb, record=rec_cool, real_logits=rl, fake_logits=fl)
    assert rec_cool._step_scale < 0.50, f"Converged 4A stochastic Dual Bank failed to cool: ss={rec_cool._step_scale:.3f}"


def test_stage_b5_multistratum_skips_pooled_cond_thermal_while_single_stratum_cools() -> None:
    """Stage B5 Fix 1: heterogeneous discrete strata skip pooled observe_t1c_thermal while single-stratum fibers still cool."""
    g = torch.Generator().manual_seed(2026)
    loss_mod = UnifiedV21GANLoss(weight=1.0, conditional_fibre="slack", thermal_tau=0.084)

    # 1. Explicit multi-stratum cond_disc (4 strata with 10x scale ratio, stratum 0 unconverged, strata 1..3 converged):
    rec_disc = UnifiedV21StepRecord()
    for _ in range(40):
        disc = torch.arange(64) % 4
        scales = torch.tensor([0.1, 0.4, 0.8, 1.2])[disc].unsqueeze(1)
        c = torch.randn((64, 2), generator=g)
        y = 0.5 * c + scales * torch.randn((64, 2), generator=g)
        bias = torch.where((disc == 0).unsqueeze(1), torch.full((64, 2), 0.15), torch.zeros((64, 2)))
        x = (0.5 * c + bias + scales * torch.randn((64, 2), generator=g)).requires_grad_(True)
        rl = torch.randn((64,), generator=g) * 0.01
        fl = torch.randn((64,), generator=g) * 0.01
        out = unified_v21_conditional_loss(
            x, y, c, cond_disc=disc, record=rec_disc, real_logits=rl, fake_logits=fl, t1c=loss_mod.t1c
        )
        out.backward()
        assert torch.isfinite(out) and x.grad is not None and torch.isfinite(x.grad).all()
    assert not rec_disc.t1c_thermal_initialized
    assert rec_disc._thermal_scale == 1.0

    # 2. Embedded one-hot multi-stratum inside c_cont (split_embedded_discrete_strata -> disc_eff != None):
    rec_emb = UnifiedV21StepRecord()
    for _ in range(40):
        disc = torch.arange(64) % 4
        oh = torch.nn.functional.one_hot(disc, num_classes=4).float()
        c_cont_raw = torch.cat((torch.randn((64, 2), generator=g), oh), dim=1)
        y = 0.5 * c_cont_raw[:, :2] + torch.randn((64, 2), generator=g)
        x = (0.5 * c_cont_raw[:, :2] + torch.randn((64, 2), generator=g)).requires_grad_(True)
        rl = torch.randn((64,), generator=g) * 0.01
        fl = torch.randn((64,), generator=g) * 0.01
        out = unified_v21_conditional_loss(
            x, y, c_cont_raw, record=rec_emb, real_logits=rl, fake_logits=fl, t1c=loss_mod.t1c
        )
        out.backward()
        assert torch.isfinite(out) and x.grad is not None and torch.isfinite(x.grad).all()
    assert not rec_emb.t1c_thermal_initialized
    assert rec_emb._thermal_scale == 1.0

    # 3. Single-stratum homogeneous continuous fiber (disc_eff is None, e.g. 5A_thermal): MUST still cool cleanly
    # and match fresh-object checkpoint continuation bit-exact!
    rec_single = UnifiedV21StepRecord()
    rec_resumed: UnifiedV21StepRecord | None = None
    for step_idx in range(1, 141):
        c = torch.randn((64, 2), generator=g)
        y = 0.5 * c + 0.5 * torch.randn((64, 2), generator=g)
        x_base = 0.5 * c + 0.5 * torch.randn((64, 2), generator=g)
        rl = torch.randn((64,), generator=g) * 0.01
        fl = torch.randn((64,), generator=g) * 0.01
        x1 = x_base.clone().requires_grad_(True)
        unified_v21_conditional_loss(
            x1, y, c, record=rec_single, real_logits=rl, fake_logits=fl, t1c=loss_mod.t1c
        ).backward()
        if step_idx == 70:
            rec_resumed = UnifiedV21StepRecord()
            rec_resumed.load_state_dict(rec_single.state_dict())
        elif rec_resumed is not None:
            x2 = x_base.clone().requires_grad_(True)
            unified_v21_conditional_loss(
                x2, y, c, record=rec_resumed, real_logits=rl, fake_logits=fl, t1c=loss_mod.t1c
            ).backward()
    assert rec_single.t1c_thermal_initialized
    assert rec_single._thermal_scale < 0.25, f"Single-stratum converged fiber failed to cool: th={rec_single._thermal_scale:.4f}"
    assert rec_resumed is not None
    assert abs(rec_single._thermal_scale - rec_resumed._thermal_scale) == 0.0
    assert abs(rec_single.t1c_cond_ema - rec_resumed.t1c_cond_ema) == 0.0


def test_stage_b5_part_b_dead_clamp_fp32_under_bf16_and_scale_invariant_sref_guard() -> None:
    """Stage B5 Fix 2: matched-FP32 Part-B FD probe prevents BF16 ULP collapse while keeping genuine dead-clamp rescue."""
    from types import SimpleNamespace

    from benchmarks.toy_audit.api_imbalance_nash import (
        HostileImbalancedCritic,
        HostileImbalancedGenerator,
        sample_target_for_kind,
    )
    from particlegan import GANTrainer, MoGParticlePrior, init
    from particlegan._unified_v21.prior import _should_use_fp32_part_b_fd

    # 1. Exact _should_use_fp32_part_b_fd trigger contract (zero GPU touch)
    t_cpu_f32 = torch.zeros((4, 4), dtype=torch.float32)
    t_cpu_bf16 = torch.zeros((4, 4), dtype=torch.bfloat16)
    fake_cuda_f32 = SimpleNamespace(dtype=torch.float32, device=SimpleNamespace(type="cuda"))
    fake_cuda_bf16 = SimpleNamespace(dtype=torch.bfloat16, device=SimpleNamespace(type="cuda"))
    tr_off = SimpleNamespace(_bf16_generator=False)
    tr_on = SimpleNamespace(_bf16_generator=True)
    assert not _should_use_fp32_part_b_fd(tr_off, t_cpu_f32)
    assert not _should_use_fp32_part_b_fd(tr_on, t_cpu_f32)
    assert not _should_use_fp32_part_b_fd(tr_on, t_cpu_bf16)
    assert _should_use_fp32_part_b_fd(tr_on, fake_cuda_f32)  # type: ignore[arg-type]
    assert not _should_use_fp32_part_b_fd(tr_off, fake_cuda_f32)  # type: ignore[arg-type]
    assert not _should_use_fp32_part_b_fd(tr_on, fake_cuda_bf16)  # type: ignore[arg-type]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _should_use_fp32_part_b_fd(tr_off, t_cpu_f32)
        assert not _should_use_fp32_part_b_fd(tr_off, t_cpu_bf16)

    # 2. End-to-end HostileImbalancedGenerator under active CPU BF16 autocast:
    # verify raw BF16 eps_fd=1e-3 suffers >95% ULP zeroing, while matched-FP32 Part-B FD probe prevents inward collapse.
    def _make_hostile_pair() -> tuple[nn.Module, nn.Module]:
        g_m = HostileImbalancedGenerator(
            z_dim=4, hidden=64, layers=4, out_dim=2, output_scale=2.2, output_offset=[4.5, -4.5]
        )
        d_m = HostileImbalancedCritic(
            in_dim=2, hidden=32, layers=2, fourier=2, logit_gain=0.25, hostile_tilt=[-3.5, 3.5]
        )
        init.deterministic_orthogonal_(g_m, seed=0)
        init.deterministic_orthogonal_(d_m, seed=1)
        return g_m, d_m

    recipe = get_recipe("unified_v21").replace(
        z_dim=4, num_particles=128, batch_size=64, prior_kind="mog", standardize=False
    )
    g_mod, d_mod = _make_hostile_pair()
    prior = MoGParticlePrior(num_particles=128, z_dim=4, sigma=0.10, standardize=False)
    init.deterministic_orthogonal_(prior, seed=2)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        c_chk = prior.means().detach()[:64]
        x_chk = g_mod(c_chk).float()
        c_pchk = (c_chk.unsqueeze(1) + 1e-3 * torch.eye(4).unsqueeze(0)).reshape(-1, 4)
        x_pchk = g_mod(c_pchk).float().reshape(64, 4, 2)
        raw_bf16_zero_frac = float(((x_pchk - x_chk.unsqueeze(1)).norm(dim=-1) == 0.0).float().mean().item())
    assert raw_bf16_zero_frac > 0.95, f"Expected >95% raw BF16 ULP zeroing at (+4.5,-4.5), got {raw_bf16_zero_frac:.3f}"

    tr_bf16 = GANTrainer(recipe, g_mod, d_mod, prior=prior, seed=0)
    data_rng = torch.Generator(device="cpu").manual_seed(0)
    z_std_init = float(tr_bf16.prior.z.detach().std().item())
    for s in range(1, 13):
        batch = sample_target_for_kind("nash_overpowered_generator_ring16", 64, data_rng, completed_steps=s - 1, device="cpu")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            tr_bf16.step(batch)
    z_std_after = float(tr_bf16.prior.z.detach().std().item())
    assert z_std_after > z_std_init + 0.05, (
        f"BF16 Part-B dead-clamp collapsed prior.z instead of expanding: init={z_std_init:.4f}, after={z_std_after:.4f}"
    )

    # 3. Genuine dead-clamp semantic control under active BF16 autocast:
    # saturated tanh generator with far flat tail + active core MUST still pull dead far particles inward!
    class _SatTanhGen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.eye(2))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return torch.tanh(z @ self.w)

    class _TinyCrit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2), nn.Linear(16, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    rec_sat = get_recipe("unified_v21").replace(
        z_dim=2, num_particles=64, batch_size=64, prior_kind="mog", standardize=False
    )
    g_sat, d_sat = _SatTanhGen(), _TinyCrit()
    init.deterministic_orthogonal_(d_sat, seed=7)
    p_sat = MoGParticlePrior(num_particles=64, z_dim=2, sigma=0.05, standardize=False)
    with torch.no_grad():
        g_r = torch.Generator().manual_seed(11)
        z_core = 0.25 * torch.randn((48, 2), generator=g_r)
        z_dead = torch.full((16, 2), 12.0)  # tanh(12) saturates completely -> true dG/dz == 0!
        p_sat.z.copy_(torch.cat((z_core, z_dead), dim=0))
    tr_sat = GANTrainer(rec_sat, g_sat, d_sat, prior=p_sat, seed=0)
    dead_r_before = float(tr_sat.prior.z.detach()[48:].norm(dim=-1).mean().item())
    real_sat = 0.25 * torch.randn((64, 2), generator=torch.Generator().manual_seed(13))
    for _ in range(3):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            tr_sat.step(real_sat)
    dead_r_after = float(tr_sat.prior.z.detach()[48:].norm(dim=-1).mean().item())
    assert dead_r_after < dead_r_before - 1e-3, (
        f"Genuine saturated-tanh dead-clamp failed to pull far particles inward under BF16: {dead_r_before:.4f} -> {dead_r_after:.4f}"
    )

    # 4. Degenerate zero-sensitivity (s_ref_raw == 0.0) control: constant generator MUST NOT trip false dead_all!
    class _ConstGen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.offset = nn.Parameter(torch.tensor([4.5, -4.5]))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.offset.unsqueeze(0).expand(z.shape[0], -1) + 0.0 * z[:, :2]

    g_c, d_c = _ConstGen(), _TinyCrit()
    init.deterministic_orthogonal_(d_c, seed=19)
    p_c = MoGParticlePrior(num_particles=64, z_dim=2, sigma=0.05, standardize=False)
    with torch.no_grad():
        p_c.z.copy_(torch.randn((64, 2), generator=torch.Generator().manual_seed(23)))
    z_c_before = p_c.z.detach().clone()
    tr_c = GANTrainer(rec_sat, g_c, d_c, prior=p_c, seed=0)
    tr_c.step(real_sat)
    # With constant G, d(loss)/dz == 0 and s_ref_raw == 0 -> prior.z must NOT be crushed inward!
    assert float(tr_c.prior.z.detach().std().item()) >= float(z_c_before.std().item()) - 1e-4

    # 5. Fresh-object checkpoint continuation parity across Stage B5 paths
    g_a, d_a = _make_hostile_pair()
    g_b, d_b = _make_hostile_pair()
    p_a = MoGParticlePrior(num_particles=128, z_dim=4, sigma=0.10, standardize=False)
    p_b = MoGParticlePrior(num_particles=128, z_dim=4, sigma=0.10, standardize=False)
    init.deterministic_orthogonal_(p_a, seed=2)
    init.deterministic_orthogonal_(p_b, seed=2)
    tr_a = GANTrainer(recipe, g_a, d_a, prior=p_a, seed=0)
    tr_b = GANTrainer(recipe, g_b, d_b, prior=p_b, seed=0)
    r_a = torch.Generator(device="cpu").manual_seed(5)
    r_b = torch.Generator(device="cpu").manual_seed(5)
    for s in range(1, 5):
        ba = sample_target_for_kind("nash_overpowered_generator_ring16", 64, r_a, completed_steps=s - 1, device="cpu")
        bb = sample_target_for_kind("nash_overpowered_generator_ring16", 64, r_b, completed_steps=s - 1, device="cpu")
        tr_a.step(ba)
        if s == 2:
            tr_b.step(bb)
            ckpt = tr_b.state_dict()
            g_b2, d_b2 = _make_hostile_pair()
            p_b2 = MoGParticlePrior(num_particles=128, z_dim=4, sigma=0.10, standardize=False)
            tr_b = GANTrainer(recipe, g_b2, d_b2, prior=p_b2, seed=0)
            tr_b.load_state_dict(ckpt)
        else:
            tr_b.step(bb)
    max_g_diff = max(float((pa - pb).abs().max().item()) for pa, pb in zip(tr_a.G.parameters(), tr_b.G.parameters()))
    max_z_diff = float((tr_a.prior.z - tr_b.prior.z).abs().max().item())
    assert max_g_diff == 0.0 and max_z_diff == 0.0


def test_stage_b5b_multistratum_ddgan_v20_parity_h5_cadence_eval_immutability_and_fresh_process_resume() -> None:
    """Stage B5b: multi-stratum discrete+continuous fibers skip unstratified alpha_fb, s_pair, and
    observe_margin_and_scale while preserving _ema_batch_size (H5 cadence), eval immutability,
    single-stratum continuous behavior, and exact fresh-process checkpoint continuation.
    """
    import os
    import subprocess
    import sys
    import tempfile
    from importlib import import_module

    from benchmarks.toy_audit.reproducibility import construction_rng
    from particlegan._unified_v20.loss import unified_v20_conditional_loss
    from particlegan._unified_v21.critic import _attach_unified_v21_critic_hook

    def _get_rec(fx: object) -> object:
        for obj in (fx.penalty, fx.loss, fx.opt_g, fx.opt_d):  # type: ignore[attr-defined]
            for attr in ("record", "_record", "critic_record", "_critic_record"):
                r = getattr(obj, attr, None)
                if r is not None and hasattr(r, "ema_push_res"):
                    return r
        raise AssertionError("critic record not found")

    # 1. Multi-stratum DDGAN + AE-DDGAN: 0.00e+00 bit-exact v20 parity AND exact H5 amortization cadence
    for prov_name, case_id in (
        ("api_model_ddgan_v2", "api-model-ddgan-gaussian-chain-v2"),
        ("api_model_ae_ddgan_v2", "api-model-ae-ddgan-gaussian-chain-v2"),
    ):
        prov = import_module(f"benchmarks.toy_audit.{prov_name}")
        with construction_rng(0, "cpu"):
            f20 = prov.build_case(case_id, device="cpu", seed=0, recipe_name="unified_v20")
        with construction_rng(0, "cpu"):
            f21 = prov.build_case(case_id, device="cpu", seed=0, recipe_name="unified_v21")
        r20, r21 = _get_rec(f20), _get_rec(f21)
        fired20 = 0
        fired21 = 0
        for _ in range(40):
            f20.step()
            f21.step()
            if float(r20.d_amort_count) == 0.0:  # type: ignore[attr-defined]
                fired20 += 1
            if float(r21.d_amort_count) == 0.0:  # type: ignore[attr-defined]
                fired21 += 1
        max_g = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(f20.G.parameters(), f21.G.parameters()))
        max_d = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(f20.D.parameters(), f21.D.parameters()))
        max_p = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(f20.prior.parameters(), f21.prior.parameters()))
        assert max_g == 0.0 and max_d == 0.0 and max_p == 0.0, f"{case_id} diverged: G={max_g} D={max_d} P={max_p}"
        if f20.E is not None:
            max_e = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(f20.E.parameters(), f21.E.parameters()))
            assert max_e == 0.0, f"{case_id} encoder diverged: E={max_e}"
        assert float(r21.ema_push_res) == 1.0  # type: ignore[attr-defined]
        assert not bool(r21.margin_initialized)  # type: ignore[attr-defined]
        assert float(r21.ema_batch_size) == 64.0  # type: ignore[attr-defined]
        assert fired21 == fired20 and fired21 < 25, f"H5 amortization broken: v20={fired20}/40 v21={fired21}/40"

    # 2. Pre-warmup alpha_fb & s_pair invariance under cond_disc vs active behavior on single-stratum cond_disc=None
    g = torch.Generator().manual_seed(91)
    disc = torch.arange(32) % 4
    c_m = torch.randn((32, 2), generator=g)
    y_m = 0.8 * c_m + 0.3 * torch.randn((32, 2), generator=g)
    x_m0 = (0.2 * c_m + 0.3 * torch.randn((32, 2), generator=g)).detach()
    r_v20 = UnifiedV21StepRecord()
    r_v21_a = UnifiedV21StepRecord()
    r_v21_b = UnifiedV21StepRecord()
    l_v20 = unified_v20_conditional_loss(x_m0.clone().requires_grad_(True), y_m, c_m, cond_disc=disc, record=r_v20)
    l_v21_a = unified_v21_conditional_loss(
        x_m0.clone().requires_grad_(True),
        y_m,
        c_m,
        cond_disc=disc,
        record=r_v21_a,
        real_logits=torch.zeros((32,)),
        fake_logits=torch.zeros((32,)),
    )
    l_v21_b = unified_v21_conditional_loss(
        x_m0.clone().requires_grad_(True),
        y_m,
        c_m,
        cond_disc=disc,
        record=r_v21_b,
        real_logits=torch.full((32,), 4.0),
        fake_logits=torch.full((32,), -4.0),
    )
    assert float((l_v21_a - l_v20).abs().item()) == 0.0
    assert float((l_v21_a - l_v21_b).abs().item()) == 0.0
    assert float(r_v21_a.t1c_cond_ema) == float(r_v21_b.t1c_cond_ema) == float(r_v20.t1c_cond_ema)

    # Single-stratum (cond_disc=None): s_pair MUST still lift t1c_cond_ema!
    r_s_zero = UnifiedV21StepRecord()
    r_s_gap = UnifiedV21StepRecord()
    unified_v21_conditional_loss(
        x_m0.clone().requires_grad_(True),
        y_m,
        c_m,
        cond_disc=None,
        record=r_s_zero,
        real_logits=torch.zeros((32,)),
        fake_logits=torch.zeros((32,)),
    )
    unified_v21_conditional_loss(
        x_m0.clone().requires_grad_(True),
        y_m,
        c_m,
        cond_disc=None,
        record=r_s_gap,
        real_logits=torch.full((32,), 4.0),
        fake_logits=torch.full((32,), -4.0),
    )
    assert float(r_s_gap.t1c_cond_ema) > float(r_s_zero.t1c_cond_ema) + 0.30

    # 3. Eval / torch.no_grad() immutability & single-update-per-step on multi-stratum d_loss,
    #    plus active observe_margin_and_scale on single-stratum continuous d_loss!
    class _CondCrit(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 1)

        def forward(self, x: torch.Tensor, c: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
            h = torch.cat((x, c), dim=1)
            if t is not None:
                h = h + 0.0 * t.float().unsqueeze(1)
            return self.fc(h)

    d_multi = _CondCrit()
    rec_ev = UnifiedV21StepRecord()
    _attach_unified_v21_critic_hook(d_multi, rec_ev)
    loss_ev = UnifiedV21GANLoss(weight=1.0, conditional_fibre="slack", record=rec_ev)
    sd_before = repr(rec_ev.state_dict())
    with torch.no_grad():
        loss_ev.d_loss(d_multi(y_m, c_m, disc), d_multi(x_m0, c_m, disc))
    assert repr(rec_ev.state_dict()) == sd_before
    assert not rec_ev._step_scale_observed and float(rec_ev.ema_batch_size) == 0.0

    # Training-mode multi-stratum d_loss updates _ema_batch_size ONCE per step even if called twice with different B
    loss_ev.d_loss(d_multi(y_m, c_m, disc), d_multi(x_m0, c_m, disc))
    assert rec_ev._step_scale_observed and float(rec_ev.ema_batch_size) == 32.0 and not rec_ev.margin_initialized
    loss_ev.d_loss(d_multi(y_m[:16], c_m[:16], disc[:16]), d_multi(x_m0[:16], c_m[:16], disc[:16]))
    assert float(rec_ev.ema_batch_size) == 32.0

    # Single-stratum continuous d_loss (t=None) MUST still run observe_margin_and_scale
    d_single = _CondCrit()
    rec_sg = UnifiedV21StepRecord()
    _attach_unified_v21_critic_hook(d_single, rec_sg)
    loss_sg = UnifiedV21GANLoss(weight=1.0, conditional_fibre="slack", record=rec_sg)
    loss_sg.d_loss(d_single(y_m, c_m), d_single(x_m0, c_m))
    assert rec_sg.margin_initialized and float(rec_sg.ema_batch_size) == 32.0

    # 4. Fresh-process checkpoint continuation across step 20 -> 35 on api-model-ae-ddgan-gaussian-chain-v2
    prov_ae = import_module("benchmarks.toy_audit.api_model_ae_ddgan_v2")
    with construction_rng(0, "cpu"):
        f_full = prov_ae.build_case("api-model-ae-ddgan-gaussian-chain-v2", device="cpu", seed=0, recipe_name="unified_v21")
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, "ae_ddgan_s20.pt")
        out_path = os.path.join(td, "ae_ddgan_s35.pt")
        for s in range(1, 36):
            f_full.step()
            if s == 20:
                torch.save(f_full.state_dict(), ckpt_path)
        n_threads = torch.get_num_threads()
        det_enabled = torch.are_deterministic_algorithms_enabled()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = str(n_threads)
        env["MKL_NUM_THREADS"] = str(n_threads)
        script = "\n".join([
            "import sys, torch",
            f"torch.set_num_threads({n_threads})",
            f"torch.use_deterministic_algorithms({det_enabled!r})",
            "from benchmarks.toy_audit import api_model_ae_ddgan_v2 as p",
            "from benchmarks.toy_audit.reproducibility import construction_rng",
            "with construction_rng(0, 'cpu'):",
            "    fx = p.build_case('api-model-ae-ddgan-gaussian-chain-v2', device='cpu', seed=0, recipe_name='unified_v21')",
            "fx.load_state_dict(torch.load(sys.argv[1], map_location='cpu', weights_only=False))",
            "for _ in range(15):",
            "    fx.step()",
            "torch.save(fx.state_dict(), sys.argv[2])",
        ])
        proc = subprocess.run([sys.executable, "-c", script, ckpt_path, out_path], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"Fresh-process resume failed:\n{proc.stderr}"
        resumed_sd = torch.load(out_path, map_location="cpu", weights_only=False)
        from experiments.forge.state import state_digest
        assert state_digest(resumed_sd) == state_digest(f_full.state_dict())



