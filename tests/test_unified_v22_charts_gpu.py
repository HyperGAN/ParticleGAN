"""GPU-native Laguerre hard commitment parity, zero-D2H, determinism, and fp64 fwAD tests."""
from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from experiments.forge.clockfree import source_audit
from particlegan._stats import pairwise_sq_dist
from particlegan._unified_v21 import charts as v21_charts
from particlegan._unified_v22 import (
    UnifiedV22GANLoss,
    charts as v22_charts,
)
from particlegan._unified_v22.charts import (
    _PHI1,
    _greedy_quota_assign_cpu,
    _greedy_quota_assign_device_torch,
    _greedy_quota_assign_triton,
    deconflicted_chart_routing,
    laguerre_hard_commitment,
    simplicial_debiased_vertex_ot,
)
from particlegan import MoGParticlePrior, bind_formulation_records, get_recipe

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARTS_V22_PATH = REPO_ROOT / "particlegan" / "_unified_v22" / "charts.py"


@torch.no_grad()
def _reference_laguerre_hard_commitment_numpy(
    x_feat: torch.Tensor,
    charts: torch.Tensor,
    weights: torch.Tensor,
    chart_radii: torch.Tensor,
    ell_chart: torch.Tensor,
    *,
    eps_chart: float = 0.08,
    iters: int = 8,
    _d_xc_u: torch.Tensor | None = None,
    _scale: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verbatim pre-port CPU/NumPy reference implementation of ``laguerre_hard_commitment``."""
    xf = x_feat.detach().float()
    cf = charts.detach().float()
    b_f = int(xf.shape[0])
    k = int(cf.shape[0])
    w = weights.detach().float().clamp_min(1e-12)
    w = w / w.sum().clamp_min(1e-12)

    if _d_xc_u is not None and _scale is not None:
        scale = _scale
        d2_u = _d_xc_u.square()
    else:
        scale = torch.maximum(
            torch.maximum(xf.abs().amax(), cf.abs().amax()),
            ell_chart.detach().float(),
        ).clamp_min(1e-12)
        d2_u = pairwise_sq_dist(xf / scale, cf / scale)
    ell_u = (ell_chart.detach().float() / scale).clamp_min(1e-6)

    eps_val = max(1e-3, float(eps_chart))
    if b_f >= 2 and k >= 2:
        packed_np = (
            torch.cat((w.unsqueeze(0), ell_u.reshape(1, 1).expand(1, k), d2_u), dim=0)
            .detach()
            .cpu()
            .numpy()
        )
        w_np = packed_np[0]
        ell_f32 = np.float32(packed_np[1, 0])
        d2_np = packed_np[2:]
        bi_np = np.sqrt(ell_f32 * ell_f32 + d2_np) - ell_f32
        bi_flat = np.sort(bi_np.ravel())
        med_bi = np.float32(max(float(bi_flat[(bi_flat.size - 1) // 2]), 1e-8))
        norm_cost = np.minimum(bi_np / med_bi, np.float32(200.0))
        log_a = np.float32(-math.log(max(1, b_f)))
        log_b = np.log(np.maximum(w_np, np.float32(1e-12)))[None, :]
        log_k = -norm_cost / np.float32(eps_val)
        u_np = np.zeros((b_f, 1), dtype=np.float32)
        v_np = np.zeros((1, k), dtype=np.float32)
        for _ in range(int(iters)):
            s0 = log_k + u_np
            m0 = s0.max(axis=0, keepdims=True)
            m0_safe = np.where(np.isfinite(m0), m0, np.float32(0.0))
            v_np = log_b - (m0_safe + np.log(np.exp(s0 - m0_safe).sum(axis=0, keepdims=True)))
            s1 = log_k + v_np
            m1 = s1.max(axis=1, keepdims=True)
            m1_safe = np.where(np.isfinite(m1), m1, np.float32(0.0))
            u_np = log_a - (m1_safe + np.log(np.exp(s1 - m1_safe).sum(axis=1, keepdims=True)))
        s_np = log_k + u_np + v_np
        prox_k = np.exp(-norm_cost.min(axis=0))
        raw_q = w_np * np.float32(b_f)
        quotas = np.floor(raw_q).astype(np.int64)
        rem = int(b_f - int(quotas.sum()))
        if rem > 0:
            frac = raw_q - quotas.astype(np.float32)
            weyl_k = np.remainder(
                (np.arange(k, dtype=np.float32) + np.float32(0.5)) * np.float32(_PHI1),
                np.float32(1.0),
            ).astype(np.float32)
            rem_score = frac + np.float32(1e-4) * prox_k + np.float32(1e-7) * weyl_k
            top_rem = np.argsort(-rem_score, kind="stable")[: min(rem, k)]
            quotas[top_rem] += 1
        row_order = np.argsort(-s_np, axis=1, kind="stable")
        rows_ar = np.arange(b_f)
        weyl_b = np.remainder(
            (np.arange(b_f, dtype=np.float32) + np.float32(0.5)) * np.float32(_PHI1),
            np.float32(1.0),
        ).astype(np.float32)
        margins = s_np[rows_ar, row_order[:, 0]] - s_np[rows_ar, row_order[:, 1]] + np.float32(1e-7) * weyl_b
        order = np.argsort(-margins, kind="stable")
        q_list = quotas.tolist()
        row_order_list = row_order.tolist()
        win_list = [0] * b_f
        for idx_i in order.tolist():
            for c_win in row_order_list[idx_i]:
                if q_list[c_win] > 0:
                    win_list[idx_i] = c_win
                    q_list[c_win] -= 1
                    break
        win_idx = torch.as_tensor(win_list, dtype=torch.long, device=xf.device)
    else:
        bi_u = torch.sqrt(ell_u.square() + d2_u) - ell_u
        med_bi = bi_u.median().clamp_min(1e-8)
        norm_cost = (bi_u / med_bi).clamp_max(200.0)
        log_a = xf.new_full((b_f,), -math.log(max(1, b_f)))
        log_b = torch.log(w)
        log_kernel = -norm_cost / eps_val
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        for _ in range(int(iters)):
            v = log_b - torch.logsumexp(log_kernel + u.unsqueeze(1), dim=0)
            u = log_a - torch.logsumexp(log_kernel + v.unsqueeze(0), dim=1)
        log_pi = log_kernel + u.unsqueeze(1) + v.unsqueeze(0)
        win_idx = log_pi.argmax(dim=1)
    return cf[win_idx], chart_radii.detach().float()[win_idx], win_idx


def _available_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            devs.append(torch.device(f"cuda:{i}"))
    return devs


def _make_problem(
    bf: int,
    k: int,
    dim: int,
    weight_mode: str,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(bf, dim, generator=g, dtype=dtype).to(device)
    c = torch.randn(k, dim, generator=g, dtype=dtype).to(device)
    if weight_mode == "nonuniform":
        w = (torch.rand(k, generator=g, dtype=dtype) + 0.05).to(device)
    elif weight_mode == "zipf":
        w = torch.arange(1, k + 1, dtype=dtype, device=device).pow(-1.2)
    elif weight_mode == "uniform":
        w = torch.full((k,), 1.0 / float(k), dtype=dtype, device=device)
    elif weight_mode == "dirac_first":
        w = torch.zeros(k, dtype=dtype, device=device)
        w[0] = 1.0
    elif weight_mode == "dirac_last":
        w = torch.zeros(k, dtype=dtype, device=device)
        w[-1] = 1.0
    elif weight_mode == "dirac_mid":
        w = torch.zeros(k, dtype=dtype, device=device)
        w[k // 2] = 1.0
    elif weight_mode == "zeros":
        w = torch.zeros(k, dtype=dtype, device=device)
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")
    r = (torch.rand(k, generator=g, dtype=dtype) + 0.1).to(device)
    ell = torch.tensor(0.5, dtype=dtype, device=device)
    return x, c, w, r, ell


@pytest.mark.parametrize(
    "bf,k,dim",
    [
        (32, 16, 8),
        (128, 64, 32),
        (64, 64, 16),
        (32, 64, 8),
        (64, 100, 4),
        (256, 2048, 96),
        (512, 1024, 96),
    ],
)
@pytest.mark.parametrize("weight_mode", ["nonuniform", "uniform", "dirac_mid", "zipf"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_parity_against_numpy_reference(
    bf: int, k: int, dim: int, weight_mode: str, dtype: torch.dtype
) -> None:
    """Bit-exact index and output parity against the original CPU/NumPy reference on CPU and CUDA."""
    for dev in _available_devices():
        x, c, w, r, ell = _make_problem(bf, k, dim, weight_mode, dtype, dev, seed=101 + bf + k)
        out_c, out_r, out_idx = laguerre_hard_commitment(x, c, w, r, ell)
        ref_c, ref_r, ref_idx = _reference_laguerre_hard_commitment_numpy(x, c, w, r, ell)

        assert out_idx.device == dev and out_c.device == dev and out_r.device == dev
        assert out_idx.dtype == torch.long
        assert out_c.dtype == torch.float32 and out_r.dtype == torch.float32
        assert torch.equal(out_idx, ref_idx), f"idx mismatch vs numpy ref on {dev} ({bf},{k},{weight_mode},{dtype})"
        assert torch.equal(out_c, ref_c) and torch.equal(out_r, ref_r)

        if dev.type == "cpu":
            v21_c, v21_r, v21_idx = v21_charts.laguerre_hard_commitment(x, c, w, r, ell)
            assert torch.equal(out_idx, v21_idx), f"idx mismatch vs v21 ref on {dev} ({bf},{k},{weight_mode},{dtype})"
            assert torch.equal(out_c, v21_c) and torch.equal(out_r, v21_r)

        # Exact mass conservation check: counts sum to B_f, and Dirac places 100% mass on the Dirac chart.
        counts = torch.bincount(out_idx, minlength=k)
        assert int(counts.sum().item()) == bf
        if weight_mode == "dirac_mid":
            assert int(counts[k // 2].item()) == bf


def test_edge_cases_ties_small_shapes_precomputed_and_d06() -> None:
    """Verify exact parity on tiny shapes, ties, zero weights, extreme scales, _d_xc_u reuse, and D-06."""
    for dev in _available_devices():
        # 1. Tiny shapes including B_f == 1, K == 1, B_f == 2, K == 2
        for bf, k in [(1, 1), (1, 16), (16, 1), (2, 2), (2, 5), (5, 2)]:
            for wm in ["nonuniform", "uniform", "dirac_first", "dirac_last", "zeros"]:
                x, c, w, r, ell = _make_problem(bf, k, 6, wm, torch.float32, dev, seed=7 + bf * 13 + k)
                _, _, idx = laguerre_hard_commitment(x, c, w, r, ell)
                _, _, ref_idx = _reference_laguerre_hard_commitment_numpy(x, c, w, r, ell)
                assert torch.equal(idx, ref_idx), f"tiny edge mismatch on {dev} ({bf},{k},{wm})"

        # 2. Exact all-zero / symmetric ties (tests smallest-index stable tie breaking & Weyl margins)
        for bf, k in [(16, 16), (32, 64), (64, 32), (64, 64)]:
            x_zero = torch.zeros(bf, 8, device=dev, dtype=torch.float32)
            c_zero = torch.zeros(k, 8, device=dev, dtype=torch.float32)
            w_unif = torch.full((k,), 1.0 / k, device=dev, dtype=torch.float32)
            r_unif = torch.ones(k, device=dev, dtype=torch.float32)
            for ell_v in (0.0, 0.25):
                ell_t = torch.tensor(ell_v, device=dev, dtype=torch.float32)
                _, _, idx = laguerre_hard_commitment(x_zero, c_zero, w_unif, r_unif, ell_t)
                _, _, ref_idx = _reference_laguerre_hard_commitment_numpy(x_zero, c_zero, w_unif, r_unif, ell_t)
                assert torch.equal(idx, ref_idx), f"all-tie mismatch on {dev} ({bf},{k},ell={ell_v})"

        # 3. Partial ties (duplicate rows and duplicate charts) + non-contiguous slices + iters/eps variants
        g = torch.Generator().manual_seed(33)
        x_base = torch.randn(40, 12, generator=g).to(dev)
        x_base[10:20] = x_base[0]
        c_base = torch.randn(30, 12, generator=g).to(dev)
        c_base[5:12] = c_base[2]
        w_base = (torch.rand(30, generator=g) + 0.05).to(dev)
        r_base = (torch.rand(30, generator=g) + 0.1).to(dev)
        ell_base = torch.tensor(0.3, device=dev)
        for iters_v, eps_v in [(0, 0.08), (1, 0.08), (8, 1e-4), (12, 1.0)]:
            _, _, idx = laguerre_hard_commitment(
                x_base[::2], c_base[::2], w_base[::2], r_base[::2], ell_base, eps_chart=eps_v, iters=iters_v
            )
            _, _, ref_idx = _reference_laguerre_hard_commitment_numpy(
                x_base[::2], c_base[::2], w_base[::2], r_base[::2], ell_base, eps_chart=eps_v, iters=iters_v
            )
            assert torch.equal(idx, ref_idx)

        # 4. Extreme coordinate scales (1e-5 and 1e5)
        for scale_mult in (1e-5, 1e5):
            x, c, w, r, ell = _make_problem(48, 96, 8, "nonuniform", torch.float32, dev, seed=88)
            _, _, idx = laguerre_hard_commitment(x * scale_mult, c * scale_mult, w, r * scale_mult, ell * scale_mult)
            _, _, ref_idx = _reference_laguerre_hard_commitment_numpy(
                x * scale_mult, c * scale_mult, w, r * scale_mult, ell * scale_mult
            )
            assert torch.equal(idx, ref_idx)

        # 5. Precomputed _d_xc_u / _scale reuse path matches direct path and reference
        x, c, w, r, ell = _make_problem(64, 128, 16, "nonuniform", torch.float32, dev, seed=99)
        sc = torch.maximum(torch.maximum(x.abs().amax(), c.abs().amax()), ell).clamp_min(1e-12)
        d_xc_u = torch.cdist(x / sc, c / sc, p=2.0)
        c_re, r_re, idx_re = laguerre_hard_commitment(x, c, w, r, ell, _d_xc_u=d_xc_u, _scale=sc)
        c_ref, r_ref, idx_ref = _reference_laguerre_hard_commitment_numpy(x, c, w, r, ell, _d_xc_u=d_xc_u, _scale=sc)
        assert torch.equal(idx_re, idx_ref) and torch.equal(c_re, c_ref) and torch.equal(r_re, r_ref)

        # 6. D-06 zero-eviction index-unbiasedness control (B_f < K on high-index charts)
        grid = torch.linspace(-4.5, 4.5, 10, device=dev)
        gx, gy = torch.meshgrid(grid, grid, indexing="ij")
        charts_100 = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=1)
        w_100 = torch.full((100,), 0.01, device=dev)
        r_100 = torch.full((100,), 0.10, device=dev)
        ell_100 = torch.tensor(0.20, device=dev)
        _, _, win_hi = laguerre_hard_commitment(charts_100[36:100].clone(), charts_100, w_100, r_100, ell_100)
        assert win_hi.cpu().tolist() == list(range(36, 100))


def _sequential_greedy_ref(s_active: torch.Tensor, q_active: torch.Tensor) -> torch.Tensor:
    s_cpu = s_active.detach().cpu()
    q_list = q_active.detach().cpu().tolist()
    b_f, m = s_cpu.shape
    out = []
    for t in range(b_f):
        row = s_cpu[t]
        best_v = -float("inf")
        best_j = 0
        for j in range(m):
            if q_list[j] > 0:
                val = float(row[j].item())
                if val > best_v:
                    best_v = val
                    best_j = j
        out.append(best_j)
        if q_list[best_j] > 0:
            q_list[best_j] -= 1
    return torch.tensor(out, dtype=torch.long)


def test_greedy_backends_exact_parity_cpu() -> None:
    """Verify CPU prefix and CPU pure-Torch greedy quota backends agree with the sequential reference."""
    g = torch.Generator().manual_seed(555)
    s_cpu = torch.randn(96, 64, generator=g)
    # Inject exact ties across columns
    s_cpu[:20, 7] = 3.5
    s_cpu[:20, 42] = 3.5
    q_cpu = torch.ones(64, dtype=torch.long)
    q_cpu[:32] += 1
    ref_out = _sequential_greedy_ref(s_cpu, q_cpu)
    assert torch.equal(_greedy_quota_assign_cpu(s_cpu, q_cpu), ref_out)
    assert torch.equal(_greedy_quota_assign_device_torch(s_cpu, q_cpu), ref_out)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton/CUDA greedy quota backend tests")
def test_greedy_backends_exact_parity_cuda_including_tiled_large_m(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDA Triton register, CUDA Triton tiled (M>4096), and CUDA pure-Torch fallback all agree."""
    g = torch.Generator().manual_seed(555)
    s_cpu = torch.randn(96, 64, generator=g)
    # Inject exact ties across columns
    s_cpu[:20, 7] = 3.5
    s_cpu[:20, 42] = 3.5
    q_cpu = torch.ones(64, dtype=torch.long)
    q_cpu[:32] += 1
    ref_out = _sequential_greedy_ref(s_cpu, q_cpu)

    dev = torch.device("cuda:0")
    s_gpu = s_cpu.to(dev)
    q_gpu = q_cpu.to(dev)
    tri_out = _greedy_quota_assign_triton(s_gpu, q_gpu)
    assert tri_out is not None
    assert torch.equal(tri_out.cpu(), ref_out)
    assert torch.equal(_greedy_quota_assign_device_torch(s_gpu, q_gpu).cpu(), ref_out)

    # Test M > 4096 tiled Triton kernel (active quotas spanning last tile + cross-tile exact ties!)
    m_large = 4200
    b_large = 64
    s_big = torch.randn(b_large, m_large, generator=g).to(dev)
    s_big[:24, 10] = 5.0
    s_big[:24, 2100] = 5.0  # crosses 2048 tile boundary; 10 must win before 2100!
    s_big[:24, 4150] = 5.0  # crosses 4096 tile boundary!
    q_big = torch.zeros(m_large, dtype=torch.long, device=dev)
    q_big[10] = 10
    q_big[2100] = 10
    q_big[4150] = 10
    q_big[4166:4200] = 1  # remaining 34 slots in last tile
    tri_big = _greedy_quota_assign_triton(s_big, q_big)
    assert tri_big is not None
    ref_big = _sequential_greedy_ref(s_big, q_big)
    assert torch.equal(tri_big.cpu(), ref_big)
    assert tri_big[:10].cpu().tolist() == [10] * 10
    assert tri_big[10:20].cpu().tolist() == [2100] * 10
    assert tri_big[20:24].cpu().tolist() == [4150] * 4

    # Verify end-to-end pure-PyTorch CUDA fallback when Triton is forced off
    x, c, w, r, ell = _make_problem(64, 128, 16, "nonuniform", torch.float32, dev, seed=77)
    _, _, idx_triton = laguerre_hard_commitment(x, c, w, r, ell)
    monkeypatch.setattr(v22_charts, "_get_triton_greedy_kernels", lambda: None)
    _, _, idx_fallback = laguerre_hard_commitment(x, c, w, r, ell)
    assert idx_fallback.device == dev
    assert torch.equal(idx_fallback, idx_triton)


def test_zero_d2h_static_ast() -> None:
    """Prove zero numpy imports and zero D2H calls in charts.py GPU helpers via static AST inspection."""
    src = CHARTS_V22_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CHARTS_V22_PATH))

    # Static check: zero numpy import in charts.py, zero .cpu/.numpy/.tolist/.item in laguerre_hard_commitment & GPU helpers
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "numpy", "numpy import must not remain in _unified_v22/charts.py"
        if isinstance(node, ast.ImportFrom):
            assert node.module != "numpy", "numpy import must not remain in _unified_v22/charts.py"

    gpu_fns = {
        "laguerre_hard_commitment",
        "_greedy_quota_assign",
        "_greedy_quota_assign_triton",
        "_greedy_quota_assign_device_torch",
        "_cached_weyl",
    }
    forbidden_d2h = {"cpu", "numpy", "tolist", "item"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in gpu_fns:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in forbidden_d2h, (
                        f"forbidden D2H call .{sub.func.attr}() in {node.name}:{sub.lineno}"
                    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for runtime zero-D2H and CUDAGraph verification")
def test_zero_d2h_cuda_runtime_and_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove zero D2H transfers on CUDA via runtime D2H traps and CUDAGraph capture."""
    # Runtime D2H trap across all CUDA devices and shapes (both Triton and pure-PyTorch CUDA fallback)
    orig_ops = {
        "cpu": torch.Tensor.cpu,
        "numpy": torch.Tensor.numpy,
        "item": torch.Tensor.item,
        "tolist": torch.Tensor.tolist,
    }
    orig_to = torch.Tensor.to

    def _forbid_d2h(name: str):
        orig_fn = orig_ops[name]

        def _boom(self, *args, **kwargs):
            if self.device.type == "cuda":
                raise AssertionError(f"Forbidden CUDA D2H call Tensor.{name}() triggered!")
            return orig_fn(self, *args, **kwargs)

        return _boom

    def _guarded_to(self, *args, **kwargs):
        if self.device.type == "cuda":
            target = kwargs.get("device", None)
            if target is None and args:
                first = args[0]
                if isinstance(first, (torch.device, str)):
                    target = first
                elif isinstance(first, torch.Tensor):
                    target = first.device
            if target is not None and torch.device(target).type == "cpu":
                raise AssertionError("Forbidden CUDA->CPU Tensor.to('cpu') triggered!")
        return orig_to(self, *args, **kwargs)

    # Pre-warm Triton kernels before trapping (compilation itself does not do tensor D2H, but warmup isolates hot path)
    cuda_devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    for dev in cuda_devs:
        x_w, c_w, w_w, r_w, ell_w = _make_problem(32, 16, 8, "nonuniform", torch.float32, dev, seed=1)
        laguerre_hard_commitment(x_w, c_w, w_w, r_w, ell_w)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "cpu", _forbid_d2h("cpu"))
            mp.setattr(torch.Tensor, "numpy", _forbid_d2h("numpy"))
            mp.setattr(torch.Tensor, "item", _forbid_d2h("item"))
            mp.setattr(torch.Tensor, "tolist", _forbid_d2h("tolist"))
            mp.setattr(torch.Tensor, "to", _guarded_to)

            for dev in cuda_devs:
                for bf, k, dim in [(32, 16, 8), (128, 64, 32), (256, 2048, 96), (512, 1024, 96)]:
                    x, c, w, r, ell = _make_problem(bf, k, dim, "nonuniform", torch.float32, dev, seed=17 + bf)
                    oc, orad, oidx = laguerre_hard_commitment(x, c, w, r, ell)
                    assert oc.device == dev and orad.device == dev and oidx.device == dev

                # Also verify zero D2H when Triton is disabled (pure-PyTorch CUDA fallback)
                mp.setattr(v22_charts, "_get_triton_greedy_kernels", lambda: None)
                x_fb, c_fb, w_fb, r_fb, ell_fb = _make_problem(32, 64, 8, "uniform", torch.float32, dev, seed=19)
                oc_fb, orad_fb, oidx_fb = laguerre_hard_commitment(x_fb, c_fb, w_fb, r_fb, ell_fb)
                assert oc_fb.device == dev and orad_fb.device == dev and oidx_fb.device == dev
                mp.undo()
                mp.setattr(torch.Tensor, "cpu", _forbid_d2h("cpu"))
                mp.setattr(torch.Tensor, "numpy", _forbid_d2h("numpy"))
                mp.setattr(torch.Tensor, "item", _forbid_d2h("item"))
                mp.setattr(torch.Tensor, "tolist", _forbid_d2h("tolist"))
                mp.setattr(torch.Tensor, "to", _guarded_to)

    triton_fp_warns = [str(w.message) for w in caught if "TRITON_DEFAULT_FP_FUSION" in str(w.message)]
    assert triton_fp_warns == [], f"Unexpected Triton FP fusion warnings: {triton_fp_warns}"

    # 3. Hardware-level zero-sync proof: CUDAGraph capture + replay at (256, 2048)
    dev0 = torch.device("cuda:0")
    x_g, c_g, w_g, r_g, ell_g = _make_problem(256, 2048, 32, "nonuniform", torch.float32, dev0, seed=42)
    stream = torch.cuda.Stream(device=dev0)
    stream.wait_stream(torch.cuda.current_stream(dev0))
    with torch.cuda.stream(stream):
        laguerre_hard_commitment(x_g, c_g, w_g, r_g, ell_g)
    torch.cuda.current_stream(dev0).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gc_out, gr_out, gidx_out = laguerre_hard_commitment(x_g, c_g, w_g, r_g, ell_g)

    x_new, _, _, _, _ = _make_problem(256, 2048, 32, "nonuniform", torch.float32, dev0, seed=43)
    x_g.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize(dev0)

    ec_out, er_out, eidx_out = laguerre_hard_commitment(x_g, c_g, w_g, r_g, ell_g)
    assert torch.equal(gidx_out, eidx_out)
    assert torch.equal(gc_out, ec_out) and torch.equal(gr_out, er_out)


def test_determinism_cpu_and_multi_gpu_and_non_default_stream() -> None:
    """Verify bit-exact deterministic reproducibility on CPU, cuda:0, cuda:1, and custom CUDA streams."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        devs = _available_devices()
        for bf, k, dim, wm in [
            (32, 16, 8, "nonuniform"),
            (256, 2048, 64, "uniform"),
            (512, 1024, 64, "zipf"),
            (64, 64, 8, "dirac_mid"),
        ]:
            x0, c0, w0, r0, ell0 = _make_problem(bf, k, dim, wm, torch.float32, torch.device("cpu"), seed=202 + bf)
            _, _, cpu_idx_a = laguerre_hard_commitment(x0, c0, w0, r0, ell0)
            _, _, cpu_idx_b = laguerre_hard_commitment(x0, c0, w0, r0, ell0)
            assert torch.equal(cpu_idx_a, cpu_idx_b)

            for dev in devs:
                if dev.type != "cuda":
                    continue
                xd, cd, wd, rd, elld = x0.to(dev), c0.to(dev), w0.to(dev), r0.to(dev), ell0.to(dev)
                _, _, idx_a = laguerre_hard_commitment(xd, cd, wd, rd, elld)
                _, _, idx_b = laguerre_hard_commitment(xd, cd, wd, rd, elld)
                assert torch.equal(idx_a, idx_b), f"non-deterministic repeat on {dev}"
                assert torch.equal(idx_a.cpu(), cpu_idx_a), f"cross-device mismatch {dev} vs cpu"

        # Multi-GPU interleaving (cuda:0 -> cuda:1 -> cuda:0) + custom CUDA stream
        if torch.cuda.is_available():
            for idx_dev in ([0, 1, 0] if torch.cuda.device_count() >= 2 else [0]):
                dev = torch.device(f"cuda:{idx_dev}")
                x, c, w, r, ell = _make_problem(128, 256, 16, "nonuniform", torch.float32, dev, seed=303)
                _, _, idx_def = laguerre_hard_commitment(x, c, w, r, ell)
                custom_stream = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(custom_stream):
                    _, _, idx_stream = laguerre_hard_commitment(x, c, w, r, ell)
                custom_stream.synchronize()
                assert torch.equal(idx_def, idx_stream)
    finally:
        torch.use_deterministic_algorithms(prev_det)


class _ZeroNormAttnFreeCritic(nn.Module):
    """Pure-adversarial zero-norm attention-free critic (0 norms, 0 softmax, _fwad_path_is_attn_free=True)."""

    def __init__(self, dim: int, hidden: int = 32) -> None:
        super().__init__()
        self._fwad_path_is_attn_free = True
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x))).squeeze(-1)


def test_deconflicted_chart_routing_v22_loss_and_fp64_fwad_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deconflicted_chart_routing parity, UnifiedV22GANLoss integration, and <1e-10 fp64 fwAD parity."""
    for dev in _available_devices():
        # 1. deconflicted_chart_routing bit-exact parity vs unified_v21 on active Laguerre path
        g = torch.Generator().manual_seed(404)
        xf = torch.randn(64, 16, generator=g).to(dev)
        cf = torch.randn(32, 16, generator=g).to(dev) * 2.5
        w_real = (torch.rand(32, generator=g) + 0.1).to(dev)
        w_real = w_real / w_real.sum()
        radii = torch.full((32,), 0.15, device=dev)
        batch_cnt = (torch.randint(0, 4, (32,), generator=g).float()).to(dev)
        cur_fm = (torch.rand(32, generator=g) + 0.05).to(dev)
        cur_fm = cur_fm / cur_fm.sum()
        ell = torch.tensor(0.3, device=dev)

        out_v22 = deconflicted_chart_routing(
            xf, cf, w_real, radii, batch_cnt, cur_fm, ell, w_valley=0.85, s_thermal=1.0, allow_update=True
        )
        out_v21 = v21_charts.deconflicted_chart_routing(
            xf, cf, w_real, radii, batch_cnt, cur_fm, ell, w_valley=0.85, s_thermal=1.0, allow_update=True
        )
        for t22, t21 in zip(out_v22, out_v21, strict=True):
            assert t22.device == dev
            torch.testing.assert_close(t22, t21, rtol=1e-6, atol=1e-6)
        # Ensure chart routing is actually active (not vacuously zero!)
        assert float(out_v22[2].sum().item()) > 0.0

        # 2. fp64 fwAD parity (< 1e-10) for differentiable Laguerre halo commitment energy
        #    (exact formula used in UnifiedV22CouplingLoss when chart_targets come from laguerre_hard_commitment)
        g64 = torch.Generator().manual_seed(505)
        x64 = torch.randn(16, 6, generator=g64, dtype=torch.float64).to(dev)
        c64 = torch.randn(8, 6, generator=g64, dtype=torch.float64).to(dev) * 3.0
        w64 = (torch.rand(8, generator=g64, dtype=torch.float64) + 0.1).to(dev)
        r64 = torch.full((8,), 0.05, dtype=torch.float64, device=dev)
        ell64 = torch.tensor(0.4, dtype=torch.float64, device=dev)
        tgt_c, tgt_r, _ = laguerre_hard_commitment(x64, c64, w64, r64, ell64)
        # Keep detached targets in fp64 for exact fp64 fwAD derivative check on live x64
        tgt_c64 = tgt_c.to(dtype=torch.float64)
        tgt_r64 = tgt_r.to(dtype=torch.float64)
        route_w64 = torch.full((16,), 0.75, dtype=torch.float64, device=dev)

        def _halo_commitment_energy(
            x_in: torch.Tensor,
            _tc: torch.Tensor = tgt_c64,
            _tr: torch.Tensor = tgt_r64,
            _ell: torch.Tensor = ell64,
            _rw: torch.Tensor = route_w64,
        ) -> torch.Tensor:
            diff = x_in - _tc
            sc = torch.maximum(diff.detach().abs().amax(), _ell).clamp_min(1.0)
            dist = torch.sqrt((diff / sc).square().sum(dim=-1) + 1e-12) * sc
            u_halo = F.relu(dist - _tr)
            rad_halo = torch.sqrt(_ell.square() + u_halo.square())
            bi_halo = u_halo.square() / (rad_halo + _ell).clamp_min(1e-30)
            return ((_rw / float(x_in.shape[0])) * bi_halo).sum()

        tangent = torch.randn(16, 6, generator=g64, dtype=torch.float64).to(dev)
        with fwAD.dual_level():
            x_dual = fwAD.make_dual(x64, tangent)
            y_dual = _halo_commitment_energy(x_dual)
            jvp_fwad = fwAD.unpack_dual(y_dual).tangent

        eps_fd = 1e-6
        jvp_fd = (_halo_commitment_energy(x64 + eps_fd * tangent) - _halo_commitment_energy(x64 - eps_fd * tangent)) / (
            2.0 * eps_fd
        )
        x_req = x64.clone().requires_grad_(True)
        _halo_commitment_energy(x_req).backward()
        jvp_rev = (x_req.grad * tangent).sum()
        assert abs(float((jvp_fwad - jvp_fd).item())) < 1e-10
        assert abs(float((jvp_fwad - jvp_rev).item())) < 1e-12

        # Semantic control: shifting target charts must change the halo energy and gradient
        e_shifted = _halo_commitment_energy(x64, _tc=tgt_c64 + 10.0)
        assert abs(float((e_shifted - _halo_commitment_energy(x64)).item())) > 1.0

        # 3. fp64 fwAD parity (< 1e-10) on charts.simplicial_debiased_vertex_ot
        v64 = torch.randn(8, 4, generator=g64, dtype=torch.float64).to(dev)
        y64 = torch.randn(12, 4, generator=g64, dtype=torch.float64).to(dev)
        v_tan = torch.randn(8, 4, generator=g64, dtype=torch.float64).to(dev)

        def _ot_energy(v_in: torch.Tensor, _y: torch.Tensor = y64) -> torch.Tensor:
            c_vy = torch.sqrt(((v_in.unsqueeze(1) - _y.unsqueeze(0)).square().sum(dim=-1)) + 1e-4)
            c_vv = torch.sqrt(((v_in.unsqueeze(1) - v_in.unsqueeze(0)).square().sum(dim=-1)) + 1e-4)
            val, _ = simplicial_debiased_vertex_ot(c_vy, c_vv, 8, 12, eps_rel=0.08, iters=10)
            return val

        with fwAD.dual_level():
            v_dual = fwAD.make_dual(v64, v_tan)
            ot_dual = _ot_energy(v_dual)
            ot_jvp_fwad = fwAD.unpack_dual(ot_dual).tangent
        v_req = v64.clone().requires_grad_(True)
        _ot_energy(v_req).backward()
        ot_jvp_rev = (v_req.grad * v_tan).sum()
        assert abs(float((ot_jvp_fwad - ot_jvp_rev).item())) < 1e-12

        # 4. End-to-end UnifiedV22GANLoss + UnifiedV22CriticPenalty (_fwad_path_is_attn_free=True, fp64 fwAD < 1e-10)
        torch.manual_seed(0)
        dim_e2e = 4
        b_e2e = 32
        gen_e2e = nn.Linear(4, dim_e2e).to(dev)
        disc_e2e = _ZeroNormAttnFreeCritic(dim_e2e, hidden=16).to(dev)
        prior_e2e = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.1).to(dev)
        recipe = get_recipe("unified_v22", batch_size=b_e2e)
        _, opt_d = recipe.make_optimizers(gen_e2e, disc_e2e, prior_e2e)
        loss_fn = recipe.make_loss()
        assert isinstance(loss_fn, UnifiedV22GANLoss)
        bind_formulation_records(recipe, opt_d, loss_fn)

        # Build 4 well-separated modes so w_valley > 0 and K >= 3 activates laguerre_hard_commitment inside loss_fn.g_loss
        centers = torch.tensor([[-4.0, -4.0, 0.0, 0.0], [-4.0, 4.0, 0.0, 0.0], [4.0, -4.0, 0.0, 0.0], [4.0, 4.0, 0.0, 0.0]], device=dev)
        real_e2e = centers.repeat(b_e2e // 4, 1) + 0.05 * torch.randn(b_e2e, dim_e2e, generator=g).to(dev)
        z_e2e = torch.randn(b_e2e, 4, generator=g).to(dev)
        fake_e2e = gen_e2e(z_e2e)
        d_r = disc_e2e(real_e2e)
        d_f_det = disc_e2e(fake_e2e.detach())
        d_loss = loss_fn.d_loss(d_r, d_f_det)
        assert torch.isfinite(d_loss)

        d_f = disc_e2e(fake_e2e)
        # Semantic control: verify laguerre_hard_commitment is actually invoked inside UnifiedV22GANLoss.g_loss
        calls = [0]
        orig_lag = v22_charts.laguerre_hard_commitment

        def _counting_lag(*args, _calls=calls, _orig=orig_lag, **kwargs):
            _calls[0] += 1
            return _orig(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(v22_charts, "laguerre_hard_commitment", _counting_lag)
            g_loss = loss_fn.g_loss(d_f, d_r.detach())
        assert calls[0] >= 1, f"Expected laguerre_hard_commitment to execute inside g_loss on {dev}"
        assert torch.isfinite(g_loss)
        g_loss.backward()
        assert gen_e2e.weight.grad is not None and torch.isfinite(gen_e2e.weight.grad).all()

        # Verify fp64 fwAD JVP parity (< 1e-10) on the zero-norm attention-free critic
        disc64 = _ZeroNormAttnFreeCritic(dim_e2e, hidden=16).to(device=dev, dtype=torch.float64)
        opt64 = recipe.make_critic_optimizer(disc64)
        pen = recipe.make_critic_penalty(opt64)
        assert pen.regularizer._should_use_fwad_attn_mode(disc64) is False
        x_p64 = torch.randn(16, dim_e2e, generator=g64, dtype=torch.float64).to(dev)
        u_p64 = torch.randn(16, dim_e2e, generator=g64, dtype=torch.float64).to(dev)
        _, jvp_pen = pen.regularizer._run_fwad_call(disc64, x_p64, u_p64, critic_module=disc64, use_attn_mode=False)
        jvp_pen_fd = (disc64(x_p64 + 1e-6 * u_p64) - disc64(x_p64 - 1e-6 * u_p64)) / 2e-6
        assert float((jvp_pen - jvp_pen_fd).abs().max().item()) < 1e-10


def test_clockfree_and_pure_adversarial_audit_on_charts() -> None:
    """Confirm charts.py passes clock-free source_audit and contains zero forbidden ops/losses/norms."""
    recipe = get_recipe("unified_v22")
    audit = source_audit(recipe.to_dict(), {})
    assert audit["unexplained_clock_dependencies"] == []
    assert "particlegan/_unified_v22/charts.py" in audit["source_sha256"]

    src = CHARTS_V22_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(CHARTS_V22_PATH))
    forbidden_attrs = {
        "svd",
        "svdvals",
        "eigh",
        "eigvalsh",
        "pinv",
        "compile",
        "cross_entropy",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "softmax",
        "log_softmax",
        "LayerNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "GroupNorm",
        "RMSNorm",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in forbidden_attrs, f"forbidden op {node.func.attr} in charts.py:{node.lineno}"
            if (
                node.func.attr == "grad"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "autograd"
            ):
                raise AssertionError(f"forbidden autograd.grad in charts.py:{node.lineno}")
