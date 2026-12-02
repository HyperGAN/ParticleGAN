"""Unit, semantic-control, and fresh-subprocess continuation tests for Unified-v16 Law 3.3a/3.3b fibers."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch

from particlegan._unified_v16.bank import UnifiedV16CondFiberBank, validate_v16_bank_packet
from particlegan._unified_v16.critic import UnifiedV16StepRecord
from particlegan._unified_v16.fibers import (
    _radial_bend_design,
    _stein_kl_cov,
    bounded_radial_slope_ortho,
    cholesky_whitener,
    compute_eb_cond_fiber_loss,
    continuous_bigan_fiber_loss,
    discrete_cond_fiber_energy_loss,
    evaluate_eb_cond_fiber_stratum,
    fit_eb_pt_frame,
    fit_oos_radial_drift_hat,
    ring_ref_cov_match,
    same_class_ell_quantile,
    split_embedded_discrete_strata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fibers_ast_and_runtime_zero_forbidden_ops(monkeypatch):
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv"}
    for rel in (
        "particlegan/_unified_v16/fibers.py",
        "particlegan/_unified_v16/bank.py",
        "particlegan/_unified_v16/loss.py",
    ):
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, f"forbidden {node.func.attr} in {rel}:{node.lineno}"
                if node.func.attr == "grad" and isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "autograd", f"forbidden autograd.grad in {rel}:{node.lineno}"

    def _boom(*_args, **_kwargs):
        raise AssertionError("forbidden spectral or autograd.grad primitive called at runtime")

    for name in forbidden_attrs:
        monkeypatch.setattr(torch.linalg, name, _boom)
    monkeypatch.setattr(torch.autograd, "grad", _boom)

    g = torch.Generator().manual_seed(0)
    c = torch.randn(128, 2, generator=g)
    y = 2.0 * c + 0.25 * torch.randn(128, 2, generator=g)
    x = (2.0 * c + 0.25 * torch.randn(128, 2, generator=g)).requires_grad_(True)
    mu_c, inv_c = cholesky_whitener(c)
    uc = (c - mu_c) @ inv_c.T
    mu_q, inv_l, r2, jg, jc = fit_eb_pt_frame(uc[:16], uc, y, return_stats=True)
    assert r2 > 0.85 and jg < 0.1 and jc < 0.1
    zf = torch.bmm((x[:16] - mu_q).unsqueeze(1), inv_l.transpose(1, 2)).squeeze(1)
    zr = torch.bmm((y[:16] - mu_q).unsqueeze(1), inv_l.transpose(1, 2)).squeeze(1)
    l_cond = bounded_radial_slope_ortho(zf, uc[:16]) + ring_ref_cov_match(zf, zr, uc[:16], uc[:16])
    l_cond.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    jf = torch.randn(32, 4, generator=g, requires_grad=True)
    jr = torch.randn(32, 4, generator=g, requires_grad=True)
    rec = UnifiedV16StepRecord()
    l_bg = continuous_bigan_fiber_loss(jf, jr, record=rec, allow_state_update=True)
    l_bg.backward()
    assert jf.grad is not None and jr.grad is not None
    assert torch.isfinite(jf.grad).all() and torch.isfinite(jr.grad).all()

    lbl = torch.arange(32) % 4
    xf_c = torch.randn(32, 2, generator=g, requires_grad=True)
    yr_c = torch.randn(32, 2, generator=g)
    l_dc, res_dc = discrete_cond_fiber_energy_loss(xf_c, yr_c, lbl, lbl)
    l_dc.backward()
    assert res_dc is not None and xf_c.grad is not None and torch.isfinite(xf_c.grad).all()


def test_split_embedded_discrete_strata_representation_and_mask_safety():
    g = torch.Generator().manual_seed(11)
    c_real = torch.randn(64, 2, generator=g)
    strata = torch.arange(64) % 4
    oh = torch.nn.functional.one_hot(strata, num_classes=4).float()

    # Trailing one-hot block
    c_pure, disc = split_embedded_discrete_strata(torch.cat((c_real, oh), dim=1), None)
    assert torch.equal(c_pure, c_real)
    assert disc is not None and torch.equal(disc.squeeze(1), strata)

    # Leading / interleaved one-hot columns
    perm_in = torch.cat((oh[:, :2], c_real[:, :1], oh[:, 2:], c_real[:, 1:]), dim=1)
    c_pure_p, disc_p = split_embedded_discrete_strata(perm_in, None)
    assert torch.equal(c_pure_p, c_real)
    assert disc_p is not None and torch.equal(disc_p.squeeze(1), strata)

    # Pure continuous untouched
    c_only, d_none = split_embedded_discrete_strata(c_real, None)
    assert torch.equal(c_only, c_real) and d_none is None

    # All-binary tensor untouched
    c_bin, d_bin = split_embedded_discrete_strata(oh, None)
    assert torch.equal(c_bin, oh) and d_bin is None

    # Masked-observation 4-of-8 binary mask (row sums == 4, NOT a one-hot partition of unity) untouched!
    masks = torch.zeros(64, 8)
    for i in range(64):
        masks[i, (i % 4) : (i % 4) + 4] = 1.0
    obs_concat = torch.cat((torch.randn(64, 8, generator=g) * masks, masks), dim=1)
    c_obs, d_obs = split_embedded_discrete_strata(obs_concat, None)
    assert torch.equal(c_obs, obs_concat) and d_obs is None


def test_eb_cond_fiber_gate_equivariance_and_damage_control():
    g = torch.Generator().manual_seed(23)
    n_ring = 256
    c_ring = torch.randn(n_ring, 2, generator=g)
    a_mat = torch.tensor([[1.6, -0.7], [0.5, 1.4]])
    l_mat = torch.tensor([[0.22, 0.0], [0.08, 0.18]])
    y_ring = c_ring @ a_mat.T + torch.randn(n_ring, 2, generator=g) @ l_mat.T
    x_ring = c_ring @ a_mat.T + torch.randn(n_ring, 2, generator=g) @ l_mat.T
    st_lin = {"ring_c": c_ring, "ring_x": x_ring, "ring_y": y_ring}

    c_q = torch.randn(32, 2, generator=g)
    y_q = c_q @ a_mat.T + torch.randn(32, 2, generator=g) @ l_mat.T
    idx_d = torch.arange(32)

    info = evaluate_eb_cond_fiber_stratum(st_lin, idx_d, c_q, y_q, b_n=32)
    assert info is not None and info["g_drift"] > 0.95

    # Exact scale invariance (100x scaling of both c and y)
    st_scaled = {"ring_c": 100.0 * c_ring, "ring_x": 100.0 * x_ring, "ring_y": 100.0 * y_ring}
    info_sc = evaluate_eb_cond_fiber_stratum(st_scaled, idx_d, 100.0 * c_q, 100.0 * y_q, b_n=32)
    assert info_sc is not None and abs(info_sc["g_drift"] - info["g_drift"]) < 1e-4
    assert torch.allclose(info_sc["e_hat_f"], info["e_hat_f"], atol=1e-3, rtol=1e-2)

    # Outer-tail radial-bend fake ring produces aligned non-zero drift target without self-shrinkage
    r_ring = c_ring.norm(dim=1, keepdim=True)
    x_bent = x_ring - 0.55 * (r_ring - 1.2).clamp_min(0.0) * (c_ring @ a_mat.T)
    st_bent = {"ring_c": c_ring, "ring_x": x_bent, "ring_y": y_ring}
    info_bent = evaluate_eb_cond_fiber_stratum(st_bent, idx_d, c_q, y_q, b_n=32)
    assert info_bent is not None
    assert float(info_bent["e_hat_f"].norm().item()) > 3.0 * max(0.05, float(info["e_hat_f"].norm().item()))

    # Undersized ring (< 224) defers until OOS heteroscedasticity test has statistical power
    st_small = {"ring_c": c_ring[:128], "ring_x": x_ring[:128], "ring_y": y_ring[:128]}
    assert evaluate_eb_cond_fiber_stratum(st_small, idx_d, c_q, y_q, b_n=32) is None

    # Deliberate damage separation: equilibrium vs outer-tail slope bend + variance collapse
    x_eq = (c_q @ a_mat.T + torch.randn(32, 2, generator=g) @ l_mat.T).requires_grad_(True)
    x_bad = (0.55 * (c_q @ a_mat.T) + 0.30 * torch.randn(32, 2, generator=g) @ l_mat.T).requires_grad_(True)
    l_eq = compute_eb_cond_fiber_loss(x_eq, [info])
    l_bad = compute_eb_cond_fiber_loss(x_bad, [info])
    assert float(l_bad.item()) > 2.5 * float(l_eq.item())

    # Low-drift pure-noise stratum short-circuits cleanly (g_drift == 0)
    y_low = 0.05 * c_ring + torch.randn(n_ring, 2, generator=g)
    st_low = {"ring_c": c_ring, "ring_x": y_low, "ring_y": y_low}
    assert evaluate_eb_cond_fiber_stratum(st_low, idx_d, c_q, y_low[:32], b_n=32) is None

    # Strongly nonlinear heteroscedastic bimodal stratum short-circuits cleanly (g_drift == 0)
    sign_b = torch.where(torch.rand(n_ring, 1, generator=g) < torch.sigmoid(2.5 * c_ring[:, :1]), 1.0, -1.0)
    y_bi = torch.cat((2.5 * sign_b + 0.15 * torch.randn(n_ring, 1, generator=g), 0.2 * torch.randn(n_ring, 1, generator=g)), dim=1)
    st_bi = {"ring_c": c_ring, "ring_x": y_bi, "ring_y": y_bi}
    assert evaluate_eb_cond_fiber_stratum(st_bi, idx_d, c_q, y_bi[:32], b_n=32) is None


def test_stein_kl_cov_invariance_dim_parity_and_linear_outlier_tail():
    g = torch.Generator().manual_seed(29)
    # 1. Exact closed-form dx==2 vs Cholesky reference parity + general dx in {1, 2, 4} finite grads
    for dx in (1, 2, 4):
        zf = torch.randn(24, dx, generator=g, requires_grad=True)
        zr = torch.randn(96, dx, generator=g)
        uc_f = torch.randn(24, 2, generator=g)
        uc_r = torch.randn(96, 2, generator=g)
        loss = ring_ref_cov_match(zf, zr, uc_f, uc_r)
        assert float(loss.item()) >= 0.0
        loss.backward()
        assert zf.grad is not None and torch.isfinite(zf.grad).all()
        assert float(zf.grad.abs().sum().item()) > 0.0

    # Verify closed-form dx==2 matches exact Cholesky logdet/trace formula to 1e-6
    a_f = torch.randn(16, 2, generator=g)
    a_r = torch.randn(64, 2, generator=g)
    cf = (a_f.T @ a_f) / 15.0
    cr = (a_r.T @ a_r) / 63.0
    v_fast = _stein_kl_cov(cf, cr, 16.0, ridge_rel=0.10)
    eye2 = torch.eye(2, dtype=torch.float64)
    reg = 0.10 * cr.double().diagonal().mean() * eye2
    cr_reg = 0.5 * (cr.double() + cr.double().T) + reg
    cf_reg = 0.5 * (cf.double() + cf.double().T) + reg
    chol_r = torch.linalg.cholesky(cr_reg)
    chol_f = torch.linalg.cholesky(cf_reg)
    inv_cr = torch.cholesky_inverse(chol_r, upper=False)
    nu = 15.0
    alpha = nu / (nu + 1.0)
    logdet_r = 2.0 * chol_r.diagonal().log().sum()
    logdet_f = 2.0 * chol_f.diagonal().log().sum()
    v_ref = 0.5 * ((inv_cr * cf_reg).sum() - alpha * (logdet_f - logdet_r) - 2.0 * alpha * (1.0 - float(torch.tensor(alpha).log()))) / 2.0
    assert abs(float(v_fast.item()) - float(v_ref.item())) < 1e-6

    # 2. Exact isotropic scale invariance (100x scaling of both zf and zr_ref)
    zf_base = torch.randn(24, 2, generator=g)
    zr_base = torch.randn(96, 2, generator=g)
    uc_f = torch.randn(24, 2, generator=g)
    uc_r = torch.randn(96, 2, generator=g)
    l_base = ring_ref_cov_match(zf_base, zr_base, uc_f, uc_r)
    l_scaled = ring_ref_cov_match(100.0 * zf_base, 100.0 * zr_base, uc_f, uc_r)
    assert abs(float(l_base.item()) - float(l_scaled.item())) < 1e-5

    # 3. Collapse and inflation damage separation + linear (non-cubic) outlier tail growth
    l_eq = float(ring_ref_cov_match(zf_base, zr_base, uc_f, uc_r).item())
    l_col = float(ring_ref_cov_match(0.20 * zf_base, zr_base, uc_f, uc_r).item())
    l_inf = float(ring_ref_cov_match(3.00 * zf_base, zr_base, uc_f, uc_r).item())
    assert l_col > l_eq + 0.15 and l_inf > l_eq + 0.50

    z1 = (2.0 * zf_base).detach().requires_grad_(True)
    z5 = (10.0 * zf_base).detach().requires_grad_(True)
    ring_ref_cov_match(z1, zr_base, uc_f, uc_r).backward()
    ring_ref_cov_match(z5, zr_base, uc_f, uc_r).backward()
    assert z1.grad is not None and z5.grad is not None
    grad_ratio = float(z5.grad.norm().item()) / max(1e-8, float(z1.grad.norm().item()))
    # Linear O(||z||) tail: 5x amplitude produces ~5x gradient (vs ~125x for cubic Frobenius)
    assert 3.0 < grad_ratio < 10.0


def test_eb_cond_fiber_even_quadratic_tail_drift_detection():
    g = torch.Generator().manual_seed(37)
    n_ring = 256
    c_ring = torch.randn(n_ring, 2, generator=g)
    a_mat = torch.tensor([[1.5, -0.6], [0.4, 1.3]])
    l_mat = torch.tensor([[0.22, 0.0], [0.06, 0.20]])
    y_ring = c_ring @ a_mat.T + torch.randn(n_ring, 2, generator=g) @ l_mat.T
    x_eq = c_ring @ a_mat.T + torch.randn(n_ring, 2, generator=g) @ l_mat.T
    # Purely even degree-2 quadratic drift (zero linear correlation with c!)
    quad_err_ring = 0.55 * (c_ring.square() - 1.0)
    x_quad = x_eq + quad_err_ring

    c_q = torch.randn(48, 2, generator=g)
    y_q = c_q @ a_mat.T + torch.randn(48, 2, generator=g) @ l_mat.T
    idx_d = torch.arange(48)

    info_eq = evaluate_eb_cond_fiber_stratum({"ring_c": c_ring, "ring_x": x_eq, "ring_y": y_ring}, idx_d, c_q, y_q, b_n=48)
    info_qd = evaluate_eb_cond_fiber_stratum({"ring_c": c_ring, "ring_x": x_quad, "ring_y": y_ring}, idx_d, c_q, y_q, b_n=48)
    assert info_eq is not None and info_qd is not None
    assert float(info_qd["e_hat_f"].norm().item()) > 3.0 * max(0.05, float(info_eq["e_hat_f"].norm().item()))

    # Positive cosine alignment between predicted drift and true whitened quadratic residual
    true_q_w = torch.bmm((0.55 * (c_q.square() - 1.0)).unsqueeze(1), info_qd["inv_l_eb"].transpose(1, 2)).squeeze(1)
    cos = float(torch.nn.functional.cosine_similarity(info_qd["e_hat_f"].reshape(-1), true_q_w.reshape(-1), dim=0).item())
    assert cos > 0.70

    # High-dimensional context branch (d_c > 8 uses diagonal quadratic features)
    uc_hi = torch.randn(64, 10, generator=g)
    des_hi = _radial_bend_design(uc_hi)
    assert des_hi.shape == (64, 1 + 10 + 10 + 10)
    zx_hi = torch.randn(64, 4, generator=g)
    eh_hi = fit_oos_radial_drift_hat(uc_hi, zx_hi, uc_hi[:12])
    assert eh_hi.shape == (12, 4) and torch.isfinite(eh_hi).all()


def test_discrete_cond_same_class_ell_and_energy_damage_control():
    g = torch.Generator().manual_seed(31)
    lbl = torch.arange(64) % 4
    centers_near = torch.tensor([[-0.5, 0.0], [0.5, 0.0], [0.0, -0.5], [0.0, 0.5]])
    centers_far = centers_near * 500.0
    noise = 0.2 * torch.randn(64, 2, generator=g)
    y_near = centers_near[lbl] + noise
    y_far = centers_far[lbl] + noise

    ell_near = same_class_ell_quantile(y_near, lbl)
    ell_far = same_class_ell_quantile(y_far, lbl)
    assert ell_near is not None and ell_far is not None
    assert abs(float(ell_near.item()) - float(ell_far.item())) / float(ell_near.item()) < 1e-4

    x_eq = (centers_near[lbl] + 0.2 * torch.randn(64, 2, generator=g)).requires_grad_(True)
    x_collapsed = (centers_near[lbl] + 0.01 * torch.randn(64, 2, generator=g)).requires_grad_(True)
    l_eq, r_eq = discrete_cond_fiber_energy_loss(x_eq, y_near, lbl, lbl)
    l_col, r_col = discrete_cond_fiber_energy_loss(x_collapsed, y_near, lbl, lbl)
    assert r_eq is not None and r_col is not None
    assert r_col[0] > r_eq[0] + 0.15
    assert float(l_col.item()) > float(l_eq.item())


def test_continuous_bigan_gating_gradients_and_hysteretic_settling():
    g = torch.Generator().manual_seed(41)
    rec = UnifiedV16StepRecord()

    # 1. Strictly zero on discrete atomic codebook (repeated exact atoms -> zero mutation!)
    atoms = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    jr_atom = atoms[torch.arange(64) % 4].clone().requires_grad_(True)
    jf_atom = (jr_atom.detach() + 0.05 * torch.randn(64, 4, generator=g)).requires_grad_(True)
    l_atom = continuous_bigan_fiber_loss(jf_atom, jr_atom, record=rec, allow_state_update=True)
    assert float(l_atom.item()) == 0.0
    assert rec.cond_fiber_bank.bigan_state is None
    assert rec.t1c_cond_initialized is False

    # 2. Continuous joint BiGAN: equilibrium vs centroid-snapping encoder damage
    z = torch.randn(64, 2, generator=g)
    x_true = 1.5 * torch.sign(z) + 0.15 * z
    jf_c = torch.cat((x_true, z), dim=1).requires_grad_(True)
    jr_good = torch.cat((x_true, z), dim=1).requires_grad_(True)
    jr_snap = torch.cat((x_true, torch.sign(z)), dim=1).requires_grad_(True)
    l_good = continuous_bigan_fiber_loss(jf_c, jr_good, record=rec, allow_state_update=False)
    l_snap = continuous_bigan_fiber_loss(jf_c, jr_snap, record=rec, allow_state_update=False)
    assert float(l_snap.item()) > float(l_good.item()) + 0.02

    # Both G and E receive finite non-zero gradients
    l_snap.backward()
    assert jf_c.grad is not None and jr_snap.grad is not None
    assert float(jf_c.grad.abs().sum().item()) > 0.0 and float(jr_snap.grad.abs().sum().item()) > 0.0

    # 3. Period-2 bounce triggers cooling WITHOUT setting t1c_cond_initialized
    for step in range(25):
        shift = 0.0 if (step % 2 == 0) else 2.5
        jf_b = (torch.cat((x_true + shift, z), dim=1)).requires_grad_(True)
        jr_b = torch.cat((x_true, z), dim=1).requires_grad_(True)
        _ = continuous_bigan_fiber_loss(jf_b, jr_b, record=rec, allow_state_update=True)
    assert rec.t1c_cond_initialized is False
    assert rec.cond_fiber_bank.bigan_state is not None
    assert rec.cond_fiber_bank.bigan_state["flip_ema"] > 0.35
    assert rec._step_scale < 0.90


def test_bank_bigan_state_packet_roundtrip_and_tamper_rejection():
    bank = UnifiedV16CondFiberBank()
    pkt_clean = bank.to_packet()
    assert set(pkt_clean.keys()) == {"schema", "d_c", "d_x", "strata"}
    validate_v16_bank_packet(pkt_clean)

    st = bank.get_or_init_bigan_state()
    st.update({"phase": 0.618, "prev_r": 0.12, "prev_dr": -0.04, "flip_ema": 0.42, "min_ema": 0.07, "step_scale": 0.48})
    pkt = bank.to_packet()
    assert "bigan_state" in pkt
    validate_v16_bank_packet(pkt)

    bank2 = UnifiedV16CondFiberBank()
    bank2.load_packet(copy.deepcopy(pkt))
    assert bank2.bigan_state == pkt["bigan_state"]

    # Tamper rejection matrix
    bad_mutations = [
        lambda b: b.pop("phase"),
        lambda b: b.__setitem__("extra", 1.0),
        lambda b: b.__setitem__("phase", 1.0),
        lambda b: b.__setitem__("phase", -0.1),
        lambda b: b.__setitem__("phase", True),
        lambda b: b.__setitem__("prev_r", float("nan")),
        lambda b: b.__setitem__("flip_ema", 1.5),
        lambda b: b.__setitem__("min_ema", -0.01),
        lambda b: b.__setitem__("step_scale", 0.0),
        lambda b: b.__setitem__("step_scale", 1.2),
    ]
    for mutate in bad_mutations:
        bad = copy.deepcopy(pkt)
        mutate(bad["bigan_state"])
        with pytest.raises(ValueError):
            validate_v16_bank_packet(bad)


@pytest.mark.parametrize("task_id", ["fl_law3_cond_fiber_tail", "fl_law3_bigan_continuous_inv"])
def test_fresh_subprocess_checkpoint_continuation_bit_exact(task_id):
    """Exact fresh-process checkpoint/resume continuation across active Law 3.3a & 3.3b states."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / f"{task_id}.pt"
        ref_out = Path(tmpdir) / "ref.json"
        res_out = Path(tmpdir) / "res.json"

        code_ref = f"""
import json, torch
from benchmarks.toy_audit.api_aligned_laws_123 import FiberCondAndBiGANFixture
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
fx = FiberCondAndBiGANFixture(task_id={task_id!r}, device='cpu', seed=0, recipe_name='unified_v16')
for _ in range(32):
    fx.step()
torch.save(fx.state_dict(), {str(ckpt_path)!r})
for _ in range(8):
    fx.step()
obs = fx.observe()
arm = fx.cond_arm if {task_id!r} == 'fl_law3_cond_fiber_tail' else fx.bigan_arm
rec_st = arm.opt_d.record.state_dict()['unified_v16']
bank_pkt = rec_st['cond_fiber_bank']
g_sum = float(sum(p.double().abs().sum().item() for p in arm.G.parameters()))
payload = {{
    'metrics': obs['metrics'],
    'g_sum': g_sum,
    'has_strata': len(bank_pkt['strata']) > 0,
    'bigan_state': bank_pkt.get('bigan_state'),
    'step_scale': rec_st['step_scale'],
}}
open({str(ref_out)!r}, 'w').write(json.dumps(payload, sort_keys=True))
"""
        code_res = f"""
import json, torch
from benchmarks.toy_audit.api_aligned_laws_123 import FiberCondAndBiGANFixture
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
fx = FiberCondAndBiGANFixture(task_id={task_id!r}, device='cpu', seed=0, recipe_name='unified_v16')
fx.load_state_dict(torch.load({str(ckpt_path)!r}, map_location='cpu', weights_only=False))
for _ in range(8):
    fx.step()
obs = fx.observe()
arm = fx.cond_arm if {task_id!r} == 'fl_law3_cond_fiber_tail' else fx.bigan_arm
rec_st = arm.opt_d.record.state_dict()['unified_v16']
bank_pkt = rec_st['cond_fiber_bank']
g_sum = float(sum(p.double().abs().sum().item() for p in arm.G.parameters()))
payload = {{
    'metrics': obs['metrics'],
    'g_sum': g_sum,
    'has_strata': len(bank_pkt['strata']) > 0,
    'bigan_state': bank_pkt.get('bigan_state'),
    'step_scale': rec_st['step_scale'],
}}
open({str(res_out)!r}, 'w').write(json.dumps(payload, sort_keys=True))
"""
        p1 = subprocess.run([sys.executable, "-c", code_ref], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert p1.returncode == 0, f"ref failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", code_res], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert p2.returncode == 0, f"res failed:\n{p2.stdout}\n{p2.stderr}"

        d_ref = json.loads(ref_out.read_text())
        d_res = json.loads(res_out.read_text())
        assert d_ref == d_res, f"fresh-process continuation mismatch:\nref={d_ref}\nres={d_res}"
        if task_id == "fl_law3_cond_fiber_tail":
            assert d_ref["has_strata"] is True
        else:
            assert d_ref["bigan_state"] is not None
