"""Focused tests for Unified-v22 core conditional/bank fixes (Item 3A).

Covers:
1. Primal Bank (`d_c <= 32`) zero-variance / rank-0 Dirac singularity guard,
   rank-starvation shrinkage, factored covariance parity, OpenMP CPU thread cap,
   and CUDA device-aware primal bank parity/checkpointing.
2. High-dim `d_c` Dual Bank (`32 < d_c <= 8192`, `cond_disc=None`, `d_c >> ring_len`)
   multimodal Nash equilibrium guard vs legacy L2-regression collapse control,
   plus backward compatibility on low/med-dim, `B=2`, deterministic `u_nl=1`, and `Stoch-512`.
3. Opt-in conditional discrete/atomic engine (`cond_discrete_weight > 0.0`,
   `cond_discrete_subspace_split`) on `has_cont_cond == True` (both critic-captured
   and explicit `transport_inputs`), activating Born-Infeld transport, Persistent
   Laguerre Chart Atlas (`g_atom=1.0`), `feydy_atomic_v22` atomic ledger, and Law 3.2
   subspace-split (strictly when `g_atom <= 0.5`), with bit-identical default compat.
4. Strict pure-adversarial invariants, `< 1e-10` fp64 `fwAD` parity, deterministic
   reproducibility, and fresh-object `state_dict` checkpoint continuation.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from particlegan import bind_formulation_records, critic_g_step_mode, get_recipe
from particlegan._unified_v22 import (
    UnifiedV22CondFiberBank,
    UnifiedV22GANLoss,
    UnifiedV22StepRecord,
    unified_v22_conditional_loss,
)
from particlegan._unified_v22.bank import (
    _cpu_linalg_thread_cap,
    _sym_inv_sqrt_zero_eigh,
    _weighted_cov_diff_factored,
)
from particlegan._unified_v22.critic import _attach_unified_v22_critic_hook
from particlegan._unified_v22.loss import ConditionalTransportInputs
from particlegan.optim.constraint_geometry import constraint_geometry_backward


class _CondCriticMLP(nn.Module):
    _fwad_path_is_attn_free = True

    def __init__(self, d_x: int, d_c: int, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_x + d_c, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, c), dim=-1)).squeeze(-1)


class _CondGenMLP(nn.Module):
    def __init__(self, z_dim: int, d_c: int, d_x: int, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + d_c, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_x),
        )

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((z, c), dim=-1))


class _DummyGen(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))


# ---------------------------------------------------------------------------
# 1. Primal Bank: Dirac / Rank-0 Singularity, Rank-Starvation, Thread Cap & Device
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_x", [1, 2, 16, 136])
@pytest.mark.parametrize("mode", ["zero_exact", "const_exact", "const_noisy_x"])
def test_primal_bank_dirac_stability_bounded_whitener_and_no_ring_purge(d_x: int, mode: str) -> None:
    """Zero-variance Dirac targets keep `w_mat_norm` bounded, ring intact, and gradients finite."""
    d_c, b_n = 8, 32
    g = torch.Generator().manual_seed(100 + d_x)
    y0 = torch.randn((1, d_x), generator=g, dtype=torch.float64) * 2.5
    bank = UnifiedV22CondFiberBank()
    rec = UnifiedV22StepRecord()

    max_w_norm = 0.0
    prev_ring = 0
    for _ in range(8):
        c = torch.randn((b_n, d_c), generator=g, dtype=torch.float64)
        if mode == "zero_exact":
            y = torch.zeros((b_n, d_x), dtype=torch.float64)
            x = y.clone()
        elif mode == "const_exact":
            y = y0.expand(b_n, d_x).clone()
            x = y.clone()
        else:
            y = y0.expand(b_n, d_x).clone()
            x = y + 1e-2 * torch.randn((b_n, d_x), generator=g, dtype=torch.float64)

        q = bank.query_stratum((0,), c, x, y, return_whitened_cov=True)
        z = 0.0
        if q is not None:
            wn = float(q["w_mat"].norm().item())
            max_w_norm = max(max_w_norm, wn)
            z = float(q["z_innov"])
            cur_ring = int(q["ring_len"])
            assert torch.isfinite(q["w_mat"]).all()
            assert torch.isfinite(q["delta_cov_w"]).all()
            assert cur_ring >= prev_ring, f"Dirac target caused false ring purge: {prev_ring} -> {cur_ring}"
            prev_ring = cur_ring
        bank.update_stratum((0,), c, x, y, z_innov=z)

        x_f32 = x.float().requires_grad_(True)
        loss = unified_v22_conditional_loss(x_f32, y.float(), c.float(), record=rec)
        gx = torch.autograd.grad(loss, x_f32)[0]
        assert torch.isfinite(loss) and torch.isfinite(gx).all()

    # Legacy rank-0 singularity blew up w_mat.norm() to 1000 * sqrt(d_x) (~5,755..11,662).
    assert max_w_norm > 0.0
    assert max_w_norm <= 2.5 * math.sqrt(float(d_x)) + 1e-3, (
        f"Dirac w_mat norm exploded for d_x={d_x}, mode={mode}: {max_w_norm:.2f}"
    )


def test_primal_bank_dirac_invariances_nondegen_preservation_and_rank0_contract() -> None:
    """Dirac guard preserves swap/rotation/translation invariance, non-degenerate scaling, and `_sym_inv_sqrt` default."""
    # 1. `_sym_inv_sqrt_zero_eigh` default preserves legacy 1000*I contract; `rank0_identity=True` returns I.
    z12 = torch.zeros((12, 12), dtype=torch.float64)
    w_legacy = _sym_inv_sqrt_zero_eigh(z12)
    w_id = _sym_inv_sqrt_zero_eigh(z12, rank0_identity=True)
    torch.testing.assert_close(w_legacy, 1000.0 * torch.eye(12, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(w_id, torch.eye(12, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    # 2. Exact swap invariance (X <-> Y) on asymmetric Dirac and non-degenerate batches
    for label, make_xy in (
        ("dirac_asym", lambda g: (torch.zeros((32, 16), dtype=torch.float64), torch.randn((32, 16), generator=g, dtype=torch.float64) * 0.05)),
        ("nondegen", lambda g: (torch.randn((32, 16), generator=g, dtype=torch.float64), torch.randn((32, 16), generator=g, dtype=torch.float64) * 0.5)),
    ):
        g = torch.Generator().manual_seed(7)
        b1, b2 = UnifiedV22CondFiberBank(), UnifiedV22CondFiberBank()
        for _ in range(4):
            c = torch.randn((32, 8), generator=g, dtype=torch.float64)
            x, y = make_xy(g)
            q1 = b1.query_stratum((0,), c, x, y, return_whitened_cov=True)
            q2 = b2.query_stratum((0,), c, y, x, return_whitened_cov=True)
            if q1 is not None and q2 is not None:
                assert float((q1["w_mat"] - q2["w_mat"]).abs().max().item()) < 1e-11, label
                assert float((q1["delta_cov_w"] + q2["delta_cov_w"]).abs().max().item()) < 1e-5, label
            b1.update_stratum((0,), c, x, y, z_innov=0.0 if q1 is None else float(q1["z_innov"]))
            b2.update_stratum((0,), c, y, x, z_innov=0.0 if q2 is None else float(q2["z_innov"]))

    # 3. Rotation and translation invariance of Dirac w_mat norm
    g = torch.Generator().manual_seed(19)
    q_orth, _ = torch.linalg.qr(torch.randn((16, 16), generator=g, dtype=torch.float64))
    shift = torch.randn((1, 16), generator=g, dtype=torch.float64) * 100.0
    b_raw, b_rot, b_tr = UnifiedV22CondFiberBank(), UnifiedV22CondFiberBank(), UnifiedV22CondFiberBank()
    y_const = torch.randn((1, 16), generator=g, dtype=torch.float64).expand(32, 16).clone()
    for _ in range(4):
        c = torch.randn((32, 8), generator=g, dtype=torch.float64)
        dx_noise = 5e-3 * torch.randn((32, 16), generator=g, dtype=torch.float64)
        x = y_const + dx_noise
        for b, xb, yb in (
            (b_raw, x, y_const),
            (b_rot, x @ q_orth, y_const @ q_orth),
            (b_tr, x + shift, y_const + shift),
        ):
            q = b.query_stratum((0,), c, xb, yb, return_whitened_cov=True)
            b.update_stratum((0,), c, xb, yb, z_innov=0.0 if q is None else float(q["z_innov"]))
    c_ev = torch.randn((32, 8), generator=g, dtype=torch.float64)
    q_r = b_raw.query_stratum((0,), c_ev, y_const, y_const, return_whitened_cov=True)
    q_o = b_rot.query_stratum((0,), c_ev, y_const @ q_orth, y_const @ q_orth, return_whitened_cov=True)
    q_t = b_tr.query_stratum((0,), c_ev, y_const + shift, y_const + shift, return_whitened_cov=True)
    assert q_r is not None and q_o is not None and q_t is not None
    assert abs(float(q_r["w_mat"].norm().item()) - float(q_o["w_mat"].norm().item())) < 1e-4
    assert abs(float(q_r["w_mat"].norm().item()) - float(q_t["w_mat"].norm().item())) < 1e-3

    # 4. Non-degenerate small-scale (0.01x) Gaussian 136D preserves exact 100x inverse-sqrt scaling
    b_unit, b_small = UnifiedV22CondFiberBank(), UnifiedV22CondFiberBank()
    g_sc = torch.Generator().manual_seed(33)
    for _ in range(6):
        c = torch.randn((32, 8), generator=g_sc, dtype=torch.float64)
        x = torch.randn((32, 136), generator=g_sc, dtype=torch.float64)
        y = torch.randn((32, 136), generator=g_sc, dtype=torch.float64)
        qu = b_unit.query_stratum((0,), c, x, y, return_whitened_cov=True)
        qs = b_small.query_stratum((0,), c, x * 0.01, y * 0.01, return_whitened_cov=True)
        b_unit.update_stratum((0,), c, x, y, z_innov=0.0 if qu is None else float(qu["z_innov"]))
        b_small.update_stratum((0,), c, x * 0.01, y * 0.01, z_innov=0.0 if qs is None else float(qs["z_innov"]))
    c_ev = torch.randn((32, 8), generator=g_sc, dtype=torch.float64)
    x_ev = torch.randn((32, 136), generator=g_sc, dtype=torch.float64)
    y_ev = torch.randn((32, 136), generator=g_sc, dtype=torch.float64)
    qu = b_unit.query_stratum((0,), c_ev, x_ev, y_ev, return_whitened_cov=True)
    qs = b_small.query_stratum((0,), c_ev, x_ev * 0.01, y_ev * 0.01, return_whitened_cov=True)
    assert qu is not None and qs is not None
    ratio = float(qs["w_mat"].norm().item()) / float(qu["w_mat"].norm().item())
    assert abs(ratio - 100.0) < 1e-3, f"Non-degenerate scale equivariance distorted: ratio={ratio:.4f}"


def test_primal_bank_factored_cov_parity_and_cpu_thread_cap_restoration() -> None:
    """Factored covariance matches naive `[R, d, d]` einsum (chunked & unchunked); CPU thread cap always restores."""
    g = torch.Generator().manual_seed(55)
    for n_g in (24, 96):  # exercises both direct and chunked (chunk_rows=64) paths
        ring_len, d_x = 128, 48
        alpha = torch.softmax(torch.randn((n_g, ring_len), generator=g, dtype=torch.float64), dim=1)
        ux = torch.randn((ring_len, d_x), generator=g, dtype=torch.float64)
        uy = torch.randn((ring_len, d_x), generator=g, dtype=torch.float64)
        ref = torch.einsum("nr,ri,rj->nij", alpha, ux, ux) - torch.einsum("nr,ri,rj->nij", alpha, uy, uy)
        got64 = _weighted_cov_diff_factored(alpha, ux, uy, chunk_rows=64)
        torch.testing.assert_close(got64, ref, rtol=1e-12, atol=1e-12)
        got32 = _weighted_cov_diff_factored(alpha.float(), ux.float(), uy.float(), chunk_rows=64)
        torch.testing.assert_close(got32, ref.float(), rtol=1e-4, atol=1e-4)

    # Thread cap bounds CPU thread count inside context and restores on both normal return and exception.
    orig_threads = int(torch.get_num_threads())
    try:
        torch.set_num_threads(max(4, orig_threads))
        before = int(torch.get_num_threads())
        with _cpu_linalg_thread_cap(torch.device("cpu"), 2):
            assert int(torch.get_num_threads()) <= 2
        assert int(torch.get_num_threads()) == before

        with pytest.raises(RuntimeError, match="boom"):
            with _cpu_linalg_thread_cap(torch.device("cpu"), 1):
                assert int(torch.get_num_threads()) == 1
                raise RuntimeError("boom")
        assert int(torch.get_num_threads()) == before

        # CUDA device leaves CPU thread count untouched
        with _cpu_linalg_thread_cap(torch.device("cuda", 0), 1):
            assert int(torch.get_num_threads()) == before
    finally:
        torch.set_num_threads(orig_threads)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for device-aware Primal Bank test")
def test_primal_bank_cuda_device_routing_parity_and_checkpoint_roundtrip() -> None:
    """`primal_bank_device='auto'` keeps `dim > 16` primal bank on CUDA, matches CPU, and resumes cleanly."""
    devices = [torch.device("cuda:0")]
    if torch.cuda.device_count() >= 2:
        devices.append(torch.device("cuda:1"))

    for dev in devices:
        g = torch.Generator().manual_seed(71)
        rec_cpu = UnifiedV22StepRecord()
        rec_gpu = UnifiedV22StepRecord()
        rec_small = UnifiedV22StepRecord()
        for step in range(4):
            c_cpu = torch.randn((32, 16), generator=g)
            y_cpu = torch.randn((32, 136), generator=g)
            x_cpu = torch.randn((32, 136), generator=g).requires_grad_(True)
            x_gpu = x_cpu.detach().to(dev).requires_grad_(True)
            l_cpu = unified_v22_conditional_loss(x_cpu, y_cpu, c_cpu, record=rec_cpu, primal_bank_device="cpu")
            l_gpu = unified_v22_conditional_loss(
                x_gpu, y_cpu.to(dev), c_cpu.to(dev), record=rec_gpu, primal_bank_device="auto"
            )
            g_cpu = torch.autograd.grad(l_cpu, x_cpu)[0]
            g_gpu = torch.autograd.grad(l_gpu, x_gpu)[0].cpu()
            assert torch.isfinite(l_gpu) and torch.isfinite(g_gpu).all()
            if step == 3:
                assert abs(float(l_cpu.item()) - float(l_gpu.item())) < 1e-5
                assert float((g_cpu - g_gpu).abs().max().item()) < 1e-5

            # Small dim <= 16 stays on CPU under 'auto'
            xs = torch.randn((32, 8), generator=g).to(dev).requires_grad_(True)
            ys = torch.randn((32, 8), generator=g).to(dev)
            _ = unified_v22_conditional_loss(xs, ys, c_cpu[:, :4].to(dev), record=rec_small)

        assert rec_gpu.cond_fiber_bank.strata[(0,)]["ring_c"].device == dev
        assert rec_small.cond_fiber_bank.strata[(0,)]["ring_c"].device.type == "cpu"

        # Checkpoint round-trip: CUDA -> CPU packet -> fresh record resumed on CUDA
        pkt = deepcopy(rec_gpu.state_dict())
        rec_resumed = UnifiedV22StepRecord()
        rec_resumed.load_state_dict(pkt)
        c_next = torch.randn((32, 16), generator=g).to(dev)
        y_next = torch.randn((32, 136), generator=g).to(dev)
        x_a = torch.randn((32, 136), generator=g).to(dev).requires_grad_(True)
        x_b = x_a.detach().clone().requires_grad_(True)
        la = unified_v22_conditional_loss(x_a, y_next, c_next, record=rec_gpu, primal_bank_device="auto")
        lb = unified_v22_conditional_loss(x_b, y_next, c_next, record=rec_resumed, primal_bank_device="auto")
        ga = torch.autograd.grad(la, x_a)[0]
        gb = torch.autograd.grad(lb, x_b)[0]
        assert torch.equal(la.detach(), lb.detach())
        assert torch.equal(ga, gb)


# ---------------------------------------------------------------------------
# 2. High-Dim d_c Dual Bank: Multimodal Nash Guard vs Legacy Collapse Control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_c", [256, 1024, 1929])
def test_high_dim_dual_bank_multimodal_nash_and_legacy_collapse_control(d_c: int) -> None:
    """High-dim `d_c >> ring_len` preserves `ed_gate=1`, zero L2-collapse bias at Nash, and restorative signs."""
    d_x, b_n, n_states, n_branches = 48, 32, 32, 8
    g_cfg = torch.Generator().manual_seed(300 + d_c)
    state_c = torch.randn((n_states, d_c), generator=g_cfg)
    state_m = torch.randn((n_states, d_x), generator=g_cfg) * 3.0
    state_off = torch.randn((n_states, n_branches, d_x), generator=g_cfg) * 1.5
    state_off = state_off - state_off.mean(dim=1, keepdim=True)

    def _sample(gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        st = torch.randint(0, n_states, (b_n,), generator=gen)
        by = torch.randint(0, n_branches, (b_n,), generator=gen)
        bx = torch.randint(0, n_branches, (b_n,), generator=gen)
        c = state_c[st] + 0.02 * torch.randn((b_n, d_c), generator=gen)
        m = state_m[st]
        return c, m + state_off[st, by], m + state_off[st, bx], m

    results: Dict[bool, Dict[str, float]] = {}
    for guard in (True, False):
        g = torch.Generator().manual_seed(900 + d_c)
        rec = UnifiedV22StepRecord()
        for _ in range(6):
            c, y, x, _ = _sample(g)
            _ = unified_v22_conditional_loss(x, y, c, record=rec, dual_multimodal_guard=guard)

        q_chk = None
        dl_ds: Dict[float, float] = {}
        cos_list: List[float] = []
        for s_val in (0.3, 1.0, 1.8):
            acc = 0.0
            for _ in range(8):
                c, y, x0, m_true = _sample(g)
                if q_chk is None:
                    q_chk = rec.cond_fiber_bank.query_stratum((0,), c, x0, y, multimodal_guard=guard)
                s_t = torch.tensor(s_val, requires_grad=True)
                x_s = m_true + s_t * (x0 - m_true)
                rec._in_probe = True
                loss_v = unified_v22_conditional_loss(x_s, y, c, record=rec, dual_multimodal_guard=guard)
                rec._in_probe = False
                acc += float(torch.autograd.grad(loss_v, s_t)[0].item())
                if s_val == 1.0:
                    x_leaf = x0.clone().requires_grad_(True)
                    rec._in_probe = True
                    lv2 = unified_v22_conditional_loss(x_leaf, y, c, record=rec, dual_multimodal_guard=guard)
                    rec._in_probe = False
                    gx = torch.autograd.grad(lv2, x_leaf)[0]
                    cos_list.append(
                        float(F.cosine_similarity((-gx).reshape(-1), (y - x0).reshape(-1), dim=0).item())
                    )
            dl_ds[s_val] = acc / 8.0
        assert q_chk is not None
        results[guard] = {
            "u_under": float(q_chk["u_under"]),
            "ed_gate": float(q_chk["ed_gate"]),
            "pair_gate": float(q_chk["pair_gate"]),
            "mm_guard": float(q_chk["mm_guard"]),
            "dl_03": dl_ds[0.3],
            "dl_10": dl_ds[1.0],
            "dl_18": dl_ds[1.8],
            "cos": sum(cos_list) / float(len(cos_list)),
        }

    # Fixed path (default guard=True): repulsion active, no L2 regression, restorative Nash equilibrium
    r_on = results[True]
    assert r_on["ed_gate"] > 0.95, f"ed_gate collapsed at d_c={d_c}: {r_on}"
    assert r_on["pair_gate"] < 0.05, f"pair_gate leaked at d_c={d_c}: {r_on}"
    assert r_on["mm_guard"] > 0.95, f"mm_guard inactive at d_c={d_c}: {r_on}"
    assert r_on["dl_03"] < -0.08, f"Missing outward collapse repulsion at d_c={d_c}: {r_on}"
    assert abs(r_on["dl_10"]) < 0.06, f"Non-zero Nash radial bias at d_c={d_c}: {r_on}"
    assert r_on["dl_18"] > 0.30, f"Missing inward inflation restoring force at d_c={d_c}: {r_on}"
    assert abs(r_on["cos"]) < 0.20, f"Gradient still aligns with y-x L2 regression at d_c={d_c}: {r_on}"

    # Semantic control (legacy guard=False): when d_c > ring_len (1024, 1929), legacy bug collapses!
    if d_c >= 1024:
        r_off = results[False]
        assert r_off["u_under"] > 0.95 and r_off["ed_gate"] < 0.05, f"Legacy control did not trigger: {r_off}"
        assert r_off["pair_gate"] > 0.50 and r_off["cos"] > 0.85, f"Legacy L2 regression control missed: {r_off}"
        assert r_off["dl_10"] > 0.25 and r_off["dl_03"] > 0.0, f"Legacy inward collapse control missed: {r_off}"


def test_high_dim_dual_bank_multimodal_training_preserves_branch_dispersion() -> None:
    """End-to-end optimization on `d_c=1929, ring_len=128`: guard preserves diversity while legacy collapses."""
    g0 = torch.Generator().manual_seed(1)
    d_c, d_x = 1929, 32
    state_c = torch.randn((32, d_c), generator=g0)
    state_m = torch.randn((32, d_x), generator=g0) * 3.0
    state_off = torch.randn((32, 8, d_x), generator=g0) * 1.5
    state_off = state_off - state_off.mean(dim=1, keepdim=True)

    ratios: Dict[bool, float] = {}
    for guard in (True, False):
        particles = nn.Parameter((state_m.unsqueeze(1) + state_off).clone())
        opt = torch.optim.Adam([particles], lr=0.05)
        rec = UnifiedV22StepRecord()
        g_tr = torch.Generator().manual_seed(88)
        init_disp = float((particles.detach() - particles.detach().mean(dim=1, keepdim=True)).norm(dim=-1).mean().item())
        for _ in range(70):
            st = torch.randint(0, 32, (32,), generator=g_tr)
            by = torch.randint(0, 8, (32,), generator=g_tr)
            bx = torch.randint(0, 8, (32,), generator=g_tr)
            c = state_c[st] + 0.02 * torch.randn((32, d_c), generator=g_tr)
            y = state_m[st] + state_off[st, by]
            x = particles[st, bx]
            loss = unified_v22_conditional_loss(x, y, c, record=rec, dual_multimodal_guard=guard)
            opt.zero_grad()
            loss.backward()
            opt.step()
        final_disp = float((particles.detach() - particles.detach().mean(dim=1, keepdim=True)).norm(dim=-1).mean().item())
        ratios[guard] = final_disp / init_disp

    assert ratios[True] >= 0.90, f"Guarded high-dim Dual Bank lost dispersion: ratio={ratios[True]:.3f}"
    assert ratios[False] <= 0.78, f"Legacy control failed to collapse: ratio={ratios[False]:.3f}"


def test_high_dim_dual_bank_backward_compatibility_and_deterministic_regimes() -> None:
    """Guard is bit-exact 0.0 on low/med-dim (`d_c <= 0.5*ring_len`), `B < 8`, deterministic `u_nl=1`, and Stoch-512."""
    # 1. Low/med-dim Dual Bank (`d_c=64, d_x=512, ring_len=256`): bit-exact 0.00e+00 parity
    g = torch.Generator().manual_seed(999)
    rec_a, rec_b = UnifiedV22StepRecord(), UnifiedV22StepRecord()
    for step in range(9):
        c = torch.randn((32, 64), generator=g)
        y = torch.randn((32, 512), generator=g)
        xa = torch.randn((32, 512), generator=g).requires_grad_(True)
        xb = xa.detach().clone().requires_grad_(True)
        la = unified_v22_conditional_loss(xa, y, c, record=rec_a, dual_multimodal_guard=True)
        lb = unified_v22_conditional_loss(xb, y, c, record=rec_b, dual_multimodal_guard=False)
        ga = torch.autograd.grad(la, xa)[0]
        gb = torch.autograd.grad(lb, xb)[0]
        if step == 8:
            assert torch.equal(la.detach(), lb.detach())
            assert torch.equal(ga, gb)

    # 2. Small-batch (`B=2 < 8`) underdetermined high-dim `d_c=512`: `mm_guard == 0.0`, `u_drift > 0.5` preserved
    g2 = torch.Generator().manual_seed(29)
    w1 = torch.randn((512, 512), generator=g2) / math.sqrt(512.0)
    b_small = UnifiedV22CondFiberBank()
    for _ in range(130):
        c2 = torch.randn((2, 512), generator=g2)
        y2 = c2 + 0.25 * torch.tanh(c2 @ w1)
        b_small.update_stratum((0,), c2, c2, y2)
    c_ev = torch.randn((2, 512), generator=g2)
    y_ev = c_ev + 0.25 * torch.tanh(c_ev @ w1)
    q_ev = b_small.query_stratum((0,), c_ev, c_ev, y_ev, multimodal_guard=True)
    assert q_ev is not None and q_ev["mm_guard"] == 0.0 and q_ev["u_drift"] > 0.5

    # 3. Deterministic shared nonlinear residual (`u_nl == 1.0`, `d_c=512, B=16`): `mm_guard == 0.0, pair_gate == 1.0`
    g3 = torch.Generator().manual_seed(131)
    v1, _ = torch.linalg.qr(torch.randn((512, 8), generator=g3))
    v2, _ = torch.linalg.qr(torch.randn((512, 8), generator=g3))
    b_det = UnifiedV22CondFiberBank()
    for _ in range(16):
        c3 = torch.randn((16, 512), generator=g3)
        dl3 = torch.tanh(c3 @ v1) @ v2.T
        y3 = c3 + dl3 + 0.005 * torch.randn((16, 512), generator=g3)
        x3 = c3 + dl3 + 0.005 * torch.randn((16, 512), generator=g3)
        b_det.update_stratum((0,), c3, x3, y3)
    c3 = torch.randn((16, 512), generator=g3)
    dl3 = torch.tanh(c3 @ v1) @ v2.T
    y3 = c3 + dl3 + 0.005 * torch.randn((16, 512), generator=g3)
    q_det = b_det.query_stratum((0,), c3, y3, y3, multimodal_guard=True)
    assert q_det is not None and q_det["u_nl"] == 1.0 and q_det["mm_guard"] == 0.0 and q_det["pair_gate"] == 1.0


# ---------------------------------------------------------------------------
# 3. Opt-In Conditional Discrete / Atomic Engine & Backward Compatibility
# ---------------------------------------------------------------------------


def test_conditional_discrete_engine_opt_in_default_compat_and_validation() -> None:
    """Default `cond_discrete_weight=0.0` preserves legacy bypass; opt-in activates Born-Infeld + Laguerre + atomic + subspace."""
    # 1. Constructor validation for `# conditional / bank controls`
    with pytest.raises(ValueError, match="cond_discrete_weight"):
        UnifiedV22GANLoss(cond_discrete_weight=-0.1)
    with pytest.raises(ValueError, match="cond_discrete_weight"):
        UnifiedV22GANLoss(cond_discrete_weight=float("nan"))
    with pytest.raises(ValueError, match="cond_discrete_weight"):
        UnifiedV22GANLoss(cond_discrete_weight=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cond_discrete_subspace_split"):
        UnifiedV22GANLoss(cond_discrete_subspace_split=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dual_multimodal_guard"):
        UnifiedV22GANLoss(dual_multimodal_guard=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="primal_bank_device"):
        UnifiedV22GANLoss(primal_bank_device="mps")

    # 2. Captured critic path with skewed-PC discrete codebook:
    #    - default (`cond_discrete_weight=0.0`): bypasses charts (`chart_initialized == False`)
    #    - opt-in (`cond_discrete_weight=1.0`): activates Laguerre Charts (`g_atom == 1.0`, `chart_initialized == True`),
    #      does NOT divert skewed-PC discrete atoms into subspace_split, and does NOT double-count critic logit grads.
    torch.manual_seed(0)
    d_def = _CondCriticMLP(16, 8)
    d_opt = _CondCriticMLP(16, 8)
    d_opt.load_state_dict(d_def.state_dict())
    rec_def = UnifiedV22StepRecord()
    rec_opt = UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(d_def, rec_def)
    _attach_unified_v22_critic_hook(d_opt, rec_opt)
    loss_def = UnifiedV22GANLoss(record=rec_def)
    loss_opt = UnifiedV22GANLoss(record=rec_opt, cond_discrete_weight=1.0)
    assert loss_def.cond_discrete_weight == 0.0

    g = torch.Generator().manual_seed(123)
    atoms = torch.randn((8, 16), generator=g)
    atoms[:, 0] *= 10.0  # skewed PC variance to verify g_atom > 0.5 blocks subspace_split diversion
    for _ in range(4):
        c = torch.randn((64, 8), generator=g)
        y = atoms[torch.randint(0, 8, (64,), generator=g)]
        x_def = (atoms[torch.randint(0, 8, (64,), generator=g)] + 0.1 * torch.randn((64, 16), generator=g)).requires_grad_(True)
        x_opt = x_def.detach().clone().requires_grad_(True)
        rl_d = d_def(y, c)
        fl_d = d_def(x_def, c)
        gl_d = loss_def.g_loss(fl_d, rl_d)
        rl_o = d_opt(y, c)
        fl_o = d_opt(x_opt, c)
        gl_o = loss_opt.g_loss(fl_o, rl_o)
        gd = torch.autograd.grad(gl_d, x_def)[0]
        go = torch.autograd.grad(gl_o, x_opt)[0]
        assert torch.isfinite(gd).all() and torch.isfinite(go).all()
        assert float((go - gd).abs().max().item()) > 1e-4

    assert rec_def.chart_initialized is False and rec_def._t1c_disc_gate == 0.0
    assert rec_opt.chart_initialized is True and rec_opt._t1c_disc_gate > 0.99
    assert rec_opt.chart_count is not None and int((rec_opt.chart_count > 0).sum().item()) >= 8

    # Verify outer relativistic term owns 100% of fake_logits gradient (no double-counting in t1c)
    rec_ti_a, rec_ti_b = UnifiedV22StepRecord(), UnifiedV22StepRecord()
    gan_ti_a = UnifiedV22GANLoss(record=rec_ti_a, cond_ot_weight=0.0, cond_discrete_weight=0.0)
    gan_ti_b = UnifiedV22GANLoss(record=rec_ti_b, cond_ot_weight=0.0, cond_discrete_weight=1.0)
    c_t = torch.randn((64, 8), generator=g)
    y_t = atoms[torch.randint(0, 8, (64,), generator=g)]
    x_t = (atoms[torch.randint(0, 8, (64,), generator=g)] + 0.1 * torch.randn((64, 16), generator=g)).requires_grad_(True)
    rl_t = torch.randn((64,), generator=g)
    fl_a = torch.randn((64,), generator=g).requires_grad_(True)
    fl_b = fl_a.detach().clone().requires_grad_(True)
    y_rg = y_t.clone().requires_grad_(True)
    c_rg = c_t.clone().requires_grad_(True)
    la = gan_ti_a.g_loss(fl_a, rl_t, transport_inputs=ConditionalTransportInputs(x_t, y_rg, c_rg))
    lb = gan_ti_b.g_loss(fl_b, rl_t, transport_inputs=ConditionalTransportInputs(x_t, y_rg, c_rg))
    gfl_a = torch.autograd.grad(la, fl_a)[0]
    gfl_b, gx_b, gy_b, gc_b = torch.autograd.grad(lb, (fl_b, x_t, y_rg, c_rg), allow_unused=True)
    assert gfl_b is not None and torch.allclose(gfl_a, gfl_b, atol=1e-7, rtol=1e-6)
    assert gx_b is not None and torch.isfinite(gx_b).all() and float(gx_b.norm().item()) > 0.0
    assert gy_b is None and gc_b is None
    assert rec_ti_b.chart_initialized is True and rec_ti_b._t1c_disc_gate > 0.99

    # 3. Full unified_v22 recipe with ParticlePrior activates `feydy_atomic_v22` atomic ledger under `has_cont_cond=True`
    recipe = get_recipe("unified_v22", batch_size=64, z_dim=4, num_particles=64, prior_kind="particles")
    torch.manual_seed(0)
    gen_m = _CondGenMLP(4, 8, 16)
    disc_m = _CondCriticMLP(16, 8)
    prior = recipe.make_prior()
    gan = recipe.make_loss()
    gan.cond_discrete_weight = 1.0
    opt_g, opt_d = recipe.make_optimizers(gen_m, disc_m, prior)
    spread = recipe.make_prior_regularizer(prior=prior)
    pen = recipe.make_critic_penalty(opt_d)
    bind_formulation_records(recipe, opt_d, gan, spread, generator=gen_m)
    for _ in range(3):
        c_p = torch.randn((64, 8), generator=g)
        y_p = atoms[torch.randint(0, 8, (64,), generator=g)]
        z_p, pids = prior.sample(64, generator=g)
        x_p = gen_m(z_p, c_p)
        opt_d.zero_grad(set_to_none=True)
        dl = gan.d_loss(disc_m(y_p, c_p), disc_m(x_p.detach(), c_p)) + pen(disc_m, y_p, x_p.detach(), c_p)
        dl.backward()
        opt_d.step()
        with critic_g_step_mode(disc_m):
            opt_g.zero_grad(set_to_none=True)
            opt_g.set_sampled_rows(prior.z, pids)
            gl = gan.g_loss(disc_m(x_p, c_p), disc_m(y_p, c_p).detach())
            tot_g = gl + spread(prior.z[pids.unique()])
            constraint_geometry_backward(tot_g, opt_g, (gl,))
            opt_g.step()
    assert opt_d.record.chart_initialized is True
    assert opt_d.record.atomic_ledger_initialized is True
    assert opt_d.record.atomic_row_target is not None
    assert opt_d.record._t1c_disc_gate > 0.99

    # 4. Continuous low-rank manifold (`g_atom == 0.0, g_sub > 0.5`): subspace_split flag toggles cleanly
    q_sub, _ = torch.linalg.qr(torch.randn((32, 3), generator=g))
    d_s1, d_s2 = _CondCriticMLP(32, 8), _CondCriticMLP(32, 8)
    d_s2.load_state_dict(d_s1.state_dict())
    r_s1, r_s2 = UnifiedV22StepRecord(), UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(d_s1, r_s1)
    _attach_unified_v22_critic_hook(d_s2, r_s2)
    l_s1 = UnifiedV22GANLoss(record=r_s1, cond_discrete_weight=1.0, cond_discrete_subspace_split=True)
    l_s2 = UnifiedV22GANLoss(record=r_s2, cond_discrete_weight=1.0, cond_discrete_subspace_split=False)
    c_sub = torch.randn((64, 8), generator=g)
    y_sub = torch.randn((64, 3), generator=g) @ q_sub.T
    x_s1 = (torch.randn((64, 3), generator=g) @ q_sub.T + 0.5 * torch.randn((64, 32), generator=g)).requires_grad_(True)
    x_s2 = x_s1.detach().clone().requires_grad_(True)
    g_s1 = torch.autograd.grad(l_s1.g_loss(d_s1(x_s1, c_sub), d_s1(y_sub, c_sub)), x_s1)[0]
    g_s2 = torch.autograd.grad(l_s2.g_loss(d_s2(x_s2, c_sub), d_s2(y_sub, c_sub)), x_s2)[0]
    assert torch.isfinite(g_s1).all() and torch.isfinite(g_s2).all()
    assert float((g_s1 - g_s2).abs().max().item()) > 1e-4
    assert r_s1.chart_initialized is False and r_s2.chart_initialized is True


# ---------------------------------------------------------------------------
# 4. FP64 fwAD Parity (< 1e-10), Pure-Adversarial Invariants & Continuation
# ---------------------------------------------------------------------------


def test_fp64_fwad_parity_and_static_pure_adversarial_invariants() -> None:
    """Verify `< 1e-10` fp64 `fwAD` parity across Dirac Primal Bank, High-Dim Dual Bank, and CriticPenalty."""
    g = torch.Generator().manual_seed(5)
    torch.manual_seed(0)
    d64 = _CondCriticMLP(16, 8).double()
    y_dirac = torch.zeros((16, 16), dtype=torch.float64)
    c64 = torch.randn((16, 8), dtype=torch.float64, generator=g)
    v64 = torch.randn((16, 16), dtype=torch.float64, generator=g)

    # 1. Conditional critic JVP fp64 fwAD vs reverse-mode on Dirac target
    with torch.autograd.forward_ad.dual_level():
        dx_dual = torch.autograd.forward_ad.make_dual(y_dirac, v64)
        _, jvp_fwad = torch.autograd.forward_ad.unpack_dual(d64(dx_dual, c64))
    y_req = y_dirac.clone().requires_grad_(True)
    gx_d = torch.autograd.grad(d64(y_req, c64).sum(), y_req)[0]
    err_jvp = float((jvp_fwad - (gx_d * v64).sum(dim=-1)).abs().max().item())
    assert err_jvp < 1e-10, f"CondDisc Dirac JVP fwAD err={err_jvp:.2e}"

    # 2. UnifiedV22CriticPenalty `_run_fwad_call` param-grad parity vs double-backward on Dirac target
    recipe64 = get_recipe("unified_v22", batch_size=16, z_dim=4, num_particles=16, prior_kind="particles")
    prior64 = recipe64.make_prior()
    _, opt_d64 = recipe64.make_optimizers(_DummyGen(), d64, prior64)
    reg = recipe64.make_critic_penalty(opt_d64).regularizer
    y_req2 = y_dirac.clone().requires_grad_(True)
    gx2 = torch.autograd.grad(d64(y_req2, c64).sum(), y_req2, create_graph=True)[0]
    g_rev = torch.autograd.grad((gx2 * v64).sum(dim=-1).square().mean(), list(d64.parameters()), allow_unused=True)
    _, jvp_reg = reg._run_fwad_call(lambda z: d64(z, c64), y_dirac, v64, critic_module=d64, use_attn_mode=False)
    g_fw = torch.autograd.grad(jvp_reg.square().mean(), list(d64.parameters()), allow_unused=True)
    err_pen = max(
        0.0 if (a is None and b is None) else float((a - b).abs().max().item())
        for a, b in zip(g_rev, g_fw, strict=True)
    )
    assert err_pen < 1e-10, f"CriticPenalty fp64 fwAD param-grad err={err_pen:.2e}"

    # 3. Primal Bank Dirac `unified_v22_conditional_loss` fp64 fwAD vs reverse-mode
    rec_p = UnifiedV22StepRecord()
    for _ in range(3):
        xl = (torch.randn((16, 16), dtype=torch.float64, generator=g) * 1e-2).requires_grad_(True)
        _ = torch.autograd.grad(unified_v22_conditional_loss(xl, y_dirac, c64, record=rec_p), xl)[0]
    rec_p._in_probe = True
    xl = (torch.randn((16, 16), dtype=torch.float64, generator=g) * 1e-2).requires_grad_(True)
    gx_p = torch.autograd.grad(unified_v22_conditional_loss(xl, y_dirac, c64, record=rec_p), xl)[0]
    with torch.autograd.forward_ad.dual_level():
        xd = torch.autograd.forward_ad.make_dual(xl.detach(), v64)
        _, jvp_p = torch.autograd.forward_ad.unpack_dual(
            unified_v22_conditional_loss(xd, y_dirac, c64, record=rec_p)
        )
    err_p = abs(float(jvp_p.item()) - float((gx_p * v64).sum().item()))
    assert err_p < 1e-10, f"Primal Bank Dirac fp64 fwAD err={err_p:.2e}"

    # 4. High-dim Dual Bank (`d_c=256, d_x=32`) fp64 fwAD vs reverse-mode (both guard=True and guard=False)
    for guard in (True, False):
        rec_d = UnifiedV22StepRecord()
        for _ in range(5):
            cd = torch.randn((32, 256), dtype=torch.float64, generator=g)
            yd = torch.randn((32, 32), dtype=torch.float64, generator=g)
            xd_in = torch.randn((32, 32), dtype=torch.float64, generator=g).requires_grad_(True)
            _ = torch.autograd.grad(
                unified_v22_conditional_loss(xd_in, yd, cd, record=rec_d, dual_multimodal_guard=guard), xd_in
            )[0]
        rec_d._in_probe = True
        vd = torch.randn((32, 32), dtype=torch.float64, generator=g)
        gd_rev = torch.autograd.grad(
            unified_v22_conditional_loss(xd_in, yd, cd, record=rec_d, dual_multimodal_guard=guard), xd_in
        )[0]
        with torch.autograd.forward_ad.dual_level():
            xdd = torch.autograd.forward_ad.make_dual(xd_in.detach(), vd)
            _, jvp_d = torch.autograd.forward_ad.unpack_dual(
                unified_v22_conditional_loss(xdd, yd, cd, record=rec_d, dual_multimodal_guard=guard)
            )
        err_d = abs(float(jvp_d.item()) - float((gd_rev * vd).sum().item()))
        assert err_d < 1e-10, f"Dual Bank (guard={guard}) fp64 fwAD err={err_d:.2e}"

    # 5. Static AST check on bank.py & loss.py: 0 forbidden linear-algebra/autograd/CE/KL/MSE/L1 calls
    root = Path(__file__).resolve().parents[1] / "particlegan" / "_unified_v22"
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
    for fname in ("bank.py", "loss.py"):
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, f"Forbidden op .{node.func.attr} in {fname}"
                if node.func.attr == "grad" and isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "autograd", f"Forbidden autograd.grad in {fname}"


def test_checkpoint_continuation_and_determinism_all_three_paths() -> None:
    """Fresh-object `state_dict` continuation and independent-run determinism are bit-exact across all 3 fixes."""

    def _verify_continuation(
        step_fn: Callable[[UnifiedV22StepRecord, int], Tuple[torch.Tensor, torch.Tensor]],
        total_steps: int = 6,
        split_step: int = 3,
    ) -> None:
        # Uninterrupted reference run A & independent determinism run A2
        rec_a, rec_a2 = UnifiedV22StepRecord(), UnifiedV22StepRecord()
        outs_a: List[Tuple[torch.Tensor, torch.Tensor]] = []
        ckpt: Dict[str, Any] = {}
        for i in range(total_steps):
            la, ga = step_fn(rec_a, i)
            la2, ga2 = step_fn(rec_a2, i)
            assert torch.equal(la, la2) and torch.equal(ga, ga2)
            outs_a.append((la, ga))
            if i == split_step - 1:
                ckpt = deepcopy(rec_a.state_dict())

        # Fresh-object resumed run B from step `split_step`
        rec_b = UnifiedV22StepRecord()
        rec_b.load_state_dict(ckpt)
        for i in range(split_step, total_steps):
            lb, gb = step_fn(rec_b, i)
            assert torch.equal(lb, outs_a[i][0]), f"loss mismatch at resumed step {i}"
            assert torch.equal(gb, outs_a[i][1]), f"grad mismatch at resumed step {i}"

    # Path 1: Dirac Primal Bank
    g1 = torch.Generator().manual_seed(11)
    y0_p = torch.randn((1, 64), generator=g1).expand(32, 64).clone()
    batches_p = [
        (
            torch.randn((32, 8), generator=g1),
            y0_p + 1e-2 * torch.randn((32, 64), generator=g1),
        )
        for _ in range(6)
    ]

    def _step_primal(rec: UnifiedV22StepRecord, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c, x0 = batches_p[i]
        x = x0.clone().requires_grad_(True)
        loss = unified_v22_conditional_loss(x, y0_p, c, record=rec)
        gx = torch.autograd.grad(loss, x)[0]
        return loss.detach().clone(), gx.detach().clone()

    _verify_continuation(_step_primal)

    # Path 2: High-dim Dual Bank (`d_c=256, d_x=32, mm_guard=1.0`)
    g2 = torch.Generator().manual_seed(22)
    batches_d = [
        (
            torch.randn((32, 256), generator=g2),
            torch.randn((32, 32), generator=g2),
            torch.randn((32, 32), generator=g2),
        )
        for _ in range(8)
    ]

    def _step_dual(rec: UnifiedV22StepRecord, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        c, y, x0 = batches_d[i]
        x = x0.clone().requires_grad_(True)
        loss = unified_v22_conditional_loss(x, y, c, record=rec, dual_multimodal_guard=True)
        gx = torch.autograd.grad(loss, x)[0]
        return loss.detach().clone(), gx.detach().clone()

    _verify_continuation(_step_dual, total_steps=8, split_step=5)

    # Path 3: Opt-in Conditional Discrete (`cond_discrete_weight=1.0`) with active Laguerre Charts
    g3 = torch.Generator().manual_seed(33)
    atoms = torch.randn((8, 16), generator=g3)
    atoms[:, 0] *= 8.0
    torch.manual_seed(0)
    d_base = _CondCriticMLP(16, 8)
    batches_cd = [
        (
            torch.randn((64, 8), generator=g3),
            atoms[torch.randint(0, 8, (64,), generator=g3)],
            atoms[torch.randint(0, 8, (64,), generator=g3)] + 0.1 * torch.randn((64, 16), generator=g3),
        )
        for _ in range(6)
    ]

    def _step_cd(rec: UnifiedV22StepRecord, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d_m = deepcopy(d_base)
        _attach_unified_v22_critic_hook(d_m, rec)
        gan = UnifiedV22GANLoss(record=rec, cond_discrete_weight=1.0)
        c, y, x0 = batches_cd[i]
        x = x0.clone().requires_grad_(True)
        loss = gan.g_loss(d_m(x, c), d_m(y, c))
        gx = torch.autograd.grad(loss, x)[0]
        return loss.detach().clone(), gx.detach().clone()

    _verify_continuation(_step_cd)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Dual Bank + conditional discrete GPU check")
def test_cuda_dual_bank_and_conditional_discrete_parity() -> None:
    """High-dim Dual Bank multimodal guard and opt-in conditional discrete charts run cleanly and match CPU on CUDA."""
    dev = torch.device("cuda:0")
    g = torch.Generator().manual_seed(707)

    # 1. High-dim Dual Bank (d_c=512, ring_len=128) CPU vs CUDA parity
    rec_cpu, rec_gpu = UnifiedV22StepRecord(), UnifiedV22StepRecord()
    for step in range(5):
        c = torch.randn((32, 512), generator=g)
        y = torch.randn((32, 32), generator=g)
        xc = torch.randn((32, 32), generator=g).requires_grad_(True)
        xg = xc.detach().to(dev).requires_grad_(True)
        lc = unified_v22_conditional_loss(xc, y, c, record=rec_cpu, dual_multimodal_guard=True)
        lg = unified_v22_conditional_loss(xg, y.to(dev), c.to(dev), record=rec_gpu, dual_multimodal_guard=True)
        gc = torch.autograd.grad(lc, xc)[0]
        gg = torch.autograd.grad(lg, xg)[0].cpu()
        assert torch.isfinite(lg) and torch.isfinite(gg).all()
        if step == 4:
            assert abs(float(lc.item()) - float(lg.item())) < 1e-4
            assert float((gc - gg).abs().max().item()) < 1e-4

    # 2. Opt-in conditional discrete engine on CUDA activates Laguerre Chart Atlas cleanly
    torch.manual_seed(0)
    d_gpu = _CondCriticMLP(16, 8).to(dev)
    rec_cd = UnifiedV22StepRecord()
    _attach_unified_v22_critic_hook(d_gpu, rec_cd)
    gan_cd = UnifiedV22GANLoss(record=rec_cd, cond_discrete_weight=1.0)
    atoms = torch.randn((8, 16), generator=g).to(dev)
    atoms[:, 0] *= 8.0
    for _ in range(3):
        c_cd = torch.randn((64, 8), generator=g).to(dev)
        y_cd = atoms[torch.randint(0, 8, (64,), generator=g).to(dev)]
        x_cd = (atoms[torch.randint(0, 8, (64,), generator=g).to(dev)] + 0.1 * torch.randn((64, 16), generator=g).to(dev)).requires_grad_(True)
        gl = gan_cd.g_loss(d_gpu(x_cd, c_cd), d_gpu(y_cd, c_cd))
        gx = torch.autograd.grad(gl, x_cd)[0]
        assert torch.isfinite(gl) and torch.isfinite(gx).all()
    assert rec_cd.chart_initialized is True and rec_cd._t1c_disc_gate > 0.99

