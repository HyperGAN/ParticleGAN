"""Tests for O(B_r^2) exact MST persistence and smooth Born-Infeld horizon controls in unified_v22."""
from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator, List

import pytest
import torch
from torch import nn

from particlegan import (
    UnifiedV22GANLoss,
    UnifiedV22StepRecord,
    bind_formulation_records,
    get_recipe,
    init,
)
from particlegan._unified_v21.loss import UnifiedV21CouplingLoss
from particlegan._unified_v22.loss import (
    HORIZON_K_MODES,
    UnifiedV22CouplingLoss,
    _UnifiedV22CouplingBase,
    _boruvka_contracting_mst_max,
    _prim_mst_max_cpu,
    batch_ell_quantile_tensor,
    minimax_persistence_max,
)
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode


def _devices() -> List[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


@contextmanager
def _deterministic_algorithms_scope() -> Iterator[None]:
    """Enable deterministic algorithms strictly for the enclosed block and restore prior global flags."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


@torch.no_grad()
def _naive_minimax_closure_max(d_sym: torch.Tensor) -> torch.Tensor:
    """Reference O(n^3 log n) all-pairs minimax path closure max."""
    n = int(d_sym.shape[0])
    if n <= 1:
        return d_sym.new_zeros(())
    m_path = d_sym.clone()
    m_path.fill_diagonal_(0.0)
    n_steps = max(1, (n - 1).bit_length())
    chunk = 128
    for _ in range(n_steps):
        if n <= chunk:
            m_path = torch.minimum(
                m_path, torch.maximum(m_path.unsqueeze(2), m_path.unsqueeze(0)).amin(dim=1)
            )
        else:
            m_next = torch.empty_like(m_path)
            for i0 in range(0, n, chunk):
                i1 = min(i0 + chunk, n)
                m_next[i0:i1] = torch.minimum(
                    m_path[i0:i1],
                    torch.maximum(m_path[i0:i1].unsqueeze(2), m_path.unsqueeze(0)).amin(dim=1),
                )
            m_path = m_next
    return m_path.amax()


@torch.no_grad()
def _reference_prim_mst_max(d_sym: torch.Tensor) -> torch.Tensor:
    """Reference O(n^2) pure-PyTorch Prim MST bottleneck edge weight."""
    n = int(d_sym.shape[0])
    if n <= 1:
        return d_sym.new_zeros(())
    in_tree = torch.zeros(n, dtype=torch.bool, device=d_sym.device)
    in_tree[0] = True
    min_edge = d_sym[0].clone()
    max_w = d_sym.new_zeros(())
    for _ in range(n - 1):
        cand = min_edge.masked_fill(in_tree, float("inf"))
        w, nxt = cand.min(dim=0)
        max_w = torch.maximum(max_w, w)
        in_tree[nxt] = True
        min_edge = torch.minimum(min_edge, d_sym[nxt])
    return max_w


def _make_symmetric_graphs(n: int, seed: int) -> List[tuple[str, torch.Tensor]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    graphs: List[tuple[str, torch.Tensor]] = []

    pts_euc = torch.randn(n, 8, generator=g)
    graphs.append(("euclid_8d", torch.cdist(pts_euc, pts_euc)))

    pts_hi = torch.randn(n, 96, generator=g)
    graphs.append(("euclid_96d", torch.cdist(pts_hi, pts_hi)))

    clusters = torch.randn(n, 4, generator=g) * 0.1 + (
        torch.randint(0, 3, (n, 1), generator=g).float() * 10.0
    )
    graphs.append(("clusters", torch.cdist(clusters, clusters)))

    ties = torch.randint(0, 3, (n, 2), generator=g).float()
    graphs.append(("heavy_ties", torch.cdist(ties, ties)))

    graphs.append(("zeros", torch.zeros(n, n)))

    chain = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    graphs.append(("chain_1d", torch.cdist(chain, chain)))

    star = torch.full((n, n), 5.0)
    star[0, :] = 1.25
    star[:, 0] = 1.25
    graphs.append(("star", star))

    clique = torch.full((n, n), 2.5)
    graphs.append(("equal_clique", clique))

    rand_w = torch.rand(n, n, generator=g)
    graphs.append(("rand_sym", 0.5 * (rand_w + rand_w.T)))

    out: List[tuple[str, torch.Tensor]] = []
    for name, mat in graphs:
        d_sym = torch.minimum(mat, mat.T)
        d_sym.fill_diagonal_(0.0)
        out.append((name, d_sym))
    return out


class _ZeroNormCritic(nn.Module):
    """Pure zero-norm, zero-softmax critic declaring `_fwad_path_is_attn_free = True`."""

    _fwad_path_is_attn_free = True

    def __init__(self, in_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def test_minimax_persistence_exact_parity_vs_naive_and_prim_cpu_and_cuda() -> None:
    """Exact bit-for-bit MST parity across small, boundary, and large B_r up to 1024 on CPU & CUDA."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    with _deterministic_algorithms_scope():
        devs = _devices()

        # Edge cases n=0 and n=1
        for dev in devs:
            for n_edge in (0, 1):
                d_edge = torch.zeros((n_edge, n_edge), device=dev)
                got = _UnifiedV22CouplingBase._minimax_persistence_max(d_edge)
                assert got.device == dev and got.dtype == d_edge.dtype
                assert float(got.item()) == 0.0

        # Exact bit-for-bit parity vs naive O(n^3 log n) minimax closure on n <= 256 (CPU & CUDA)
        for n in (2, 3, 7, 16, 64, 127, 128, 129, 255, 256):
            for name, d_cpu in _make_symmetric_graphs(n, seed=42 + n):
                ref_naive = _naive_minimax_closure_max(d_cpu)
                ref_prim = _reference_prim_mst_max(d_cpu)
                assert torch.equal(ref_naive, ref_prim), f"ref mismatch {name} n={n}"
                got_cpu = _UnifiedV22CouplingBase._minimax_persistence_max(d_cpu)
                assert torch.equal(got_cpu, ref_naive), f"CPU mismatch {name} n={n}: {got_cpu} vs {ref_naive}"
                # Also exercise Contracting Boruvka directly on CPU for n > 128
                if n > 128:
                    got_bor_cpu = _boruvka_contracting_mst_max(d_cpu, finish_sq_n=128)
                    assert torch.equal(got_bor_cpu, ref_naive), f"CPU Boruvka mismatch {name} n={n}"
                if torch.cuda.is_available():
                    d_gpu = d_cpu.to("cuda:0")
                    got_gpu = _UnifiedV22CouplingBase._minimax_persistence_max(d_gpu)
                    assert got_gpu.device.type == "cuda"
                    assert torch.equal(got_gpu.cpu(), ref_naive), f"CUDA mismatch {name} n={n}"

        # Large B_r: exact bit-for-bit parity across n=384, 512, 768, 1024 (including naive O(n^3 log n) at n=512 on CUDA!)
        for n in (384, 512, 768, 1024):
            for name, d_cpu in _make_symmetric_graphs(n, seed=1000 + n):
                ref_prim = _reference_prim_mst_max(d_cpu)
                got_cpu = minimax_persistence_max(d_cpu)
                assert torch.equal(got_cpu, ref_prim), f"CPU large mismatch {name} n={n}"
                if torch.cuda.is_available():
                    d_gpu = d_cpu.to("cuda:0")
                    got_gpu = minimax_persistence_max(d_gpu)
                    assert torch.equal(got_gpu.cpu(), ref_prim), f"CUDA large mismatch {name} n={n}"
                    if n == 512 and name in ("euclid_96d", "clusters", "heavy_ties", "chain_1d"):
                        ref_naive_512 = _naive_minimax_closure_max(d_gpu)
                        assert torch.equal(got_gpu, ref_naive_512), f"n=512 naive mismatch {name}"
                        assert torch.equal(got_cpu, ref_naive_512.cpu()), f"n=512 CPU vs naive mismatch {name}"

        # Disconnected (+inf) graphs: 2 large components & isolated vertex
        for dev in devs:
            for n_disc in (16, 200, 400):
                g = torch.Generator(device="cpu").manual_seed(700 + n_disc)
                pts = torch.randn(n_disc, 4, generator=g)
                d_base = torch.cdist(pts, pts)
                d_base = torch.minimum(d_base, d_base.T)
                d_base.fill_diagonal_(0.0)

                d_two = d_base.clone()
                half = n_disc // 2
                d_two[:half, half:] = float("inf")
                d_two[half:, :half] = float("inf")
                got_two = minimax_persistence_max(d_two.to(dev))
                assert math.isinf(float(got_two.item())) and float(got_two.item()) > 0.0

                d_iso = d_base.clone()
                d_iso[-1, :-1] = float("inf")
                d_iso[:-1, -1] = float("inf")
                got_iso = minimax_persistence_max(d_iso.to(dev))
                assert math.isinf(float(got_iso.item())) and float(got_iso.item()) > 0.0

        # Dtypes (fp32, fp64, fp16, bf16) and zero RNG consumption
        for dev in devs:
            for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
                g = torch.Generator(device="cpu").manual_seed(33)
                pts = torch.randn(200, 6, generator=g)
                d_dt = torch.cdist(pts, pts).to(device=dev, dtype=dt)
                d_dt = torch.minimum(d_dt, d_dt.T)
                d_dt.fill_diagonal_(0.0)
                cpu_rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state(dev).clone() if dev.type == "cuda" else None
                got = minimax_persistence_max(d_dt)
                assert got.dtype == dt and got.device == dev
                ref = _prim_mst_max_cpu(d_dt.cpu())
                assert torch.equal(got.cpu(), ref), f"dtype {dt} on {dev} mismatch: {got.cpu()} vs {ref}"
                assert torch.equal(cpu_rng, torch.get_rng_state())
                if cuda_rng is not None:
                    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(dev))
    assert torch.are_deterministic_algorithms_enabled() == prev_det


def test_minimax_persistence_cdist_symmetry_and_determinism() -> None:
    """Raw cdist inputs with 1-ULP GEMM asymmetry resolve identically and deterministically on CPU & CUDA."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    with _deterministic_algorithms_scope():
        g = torch.Generator(device="cpu").manual_seed(42 + 64)
        _ = torch.randn(64, 8, generator=g)
        pts_shifted = torch.randn(64, 4, generator=g) * 0.1 + (
            torch.randint(0, 3, (64, 1), generator=g).float() * 10.0
        )
        d_raw = torch.cdist(pts_shifted, pts_shifted)
        d_sym = torch.minimum(d_raw, d_raw.T)
        d_sym.fill_diagonal_(0.0)

        r_cpu_1 = minimax_persistence_max(d_raw)
        r_cpu_2 = minimax_persistence_max(d_raw)
        assert torch.equal(r_cpu_1, r_cpu_2)
        assert torch.equal(r_cpu_1, _naive_minimax_closure_max(d_sym))
        assert float((r_cpu_1 - _naive_minimax_closure_max(d_raw)).abs().item()) < 1e-5

        if torch.cuda.is_available():
            d_raw_g = d_raw.to("cuda:0")
            r_gpu_1 = minimax_persistence_max(d_raw_g)
            r_gpu_2 = minimax_persistence_max(d_raw_g)
            assert torch.equal(r_gpu_1, r_gpu_2)
            assert torch.equal(r_gpu_1.cpu(), r_cpu_1)

            # Determinism on n=512 CUDA
            pts_512 = torch.randn(512, 96, generator=torch.Generator().manual_seed(512))
            d_512 = torch.cdist(pts_512, pts_512)
            d_512 = torch.minimum(d_512, d_512.T)
            d_512.fill_diagonal_(0.0)
            g1 = minimax_persistence_max(d_512.to("cuda:0"))
            g2 = minimax_persistence_max(d_512.to("cuda:0"))
            assert torch.equal(g1, g2)
            assert torch.equal(g1.cpu(), minimax_persistence_max(d_512))
    assert torch.are_deterministic_algorithms_enabled() == prev_det


def test_horizon_smooth_continuity_across_br_64_to_1024_no_jump_at_400() -> None:
    """Default smooth_1nn eliminates the legacy B_r=400 cliff across discrete, 1D, 2D, and 96D regimes."""
    # 1. Clustered discrete 96D vocabulary (50% Zipf + 50% unique, reproducing LM D_man)
    g0 = torch.Generator().manual_seed(0)
    sem_c = torch.randn(200, 32, generator=g0) * 1.2
    vocab = torch.cat(
        [
            sem_c[torch.randint(0, 200, (4000,), generator=g0)] + 0.35 * torch.randn(4000, 32, generator=g0),
            0.55 * torch.randn(4000, 64, generator=g0),
        ],
        dim=1,
    )
    probs = torch.arange(1, 4001, dtype=torch.float32).pow(-0.85)
    probs = probs / probs.sum()
    g_lm = torch.Generator().manual_seed(777)
    idx_s_pool = torch.multinomial(probs, 1024, replacement=True, generator=g_lm)
    idx_u_pool = torch.randperm(4000, generator=g_lm)[:1024]

    def _lm_batch(br: int) -> torch.Tensor:
        n_s = br // 2
        n_u = br - n_s
        return vocab[torch.cat([idx_s_pool[:n_s], idx_u_pool[:n_u]])]

    # Check exact jump at B_r=399 -> 400: legacy jumps sharply (>1.09x), smooth_1nn stays continuous (<1.02x)
    y399, y400, y401 = _lm_batch(399), _lm_batch(400), _lm_batch(401)
    leg_399 = float(batch_ell_quantile_tensor(y399, horizon_k_mode="legacy").item())
    leg_400 = float(batch_ell_quantile_tensor(y400, horizon_k_mode="legacy").item())
    sm_399 = float(batch_ell_quantile_tensor(y399).item())
    sm_400 = float(batch_ell_quantile_tensor(y400).item())
    sm_401 = float(batch_ell_quantile_tensor(y401).item())
    assert leg_400 / leg_399 > 1.09, f"Expected legacy B_r=400 jump on LM vocab, got {leg_400 / leg_399:.3f}x"
    assert abs(sm_400 / sm_399 - 1.0) < 0.02, f"smooth_1nn jumped at 399->400: {sm_399} -> {sm_400}"
    assert abs(sm_401 / sm_400 - 1.0) < 0.02, f"smooth_1nn jumped at 400->401: {sm_400} -> {sm_401}"

    # At B_r=768..1024 (>25% exact 96D duplicates), exact 1-NN refinement prevents FP32 GEMM
    # cancellation collapse (~0.005) and yields the true discrete tie_base (~0.15 * pos_min > 0.5).
    sm_768 = float(batch_ell_quantile_tensor(_lm_batch(768)).item())
    sm_1024 = float(batch_ell_quantile_tensor(_lm_batch(1024)).item())
    assert 0.5 < sm_768 < 1.5, f"Expected clean discrete tie_base at B_r=768, got {sm_768}"
    assert 0.5 < sm_1024 < 1.5, f"Expected clean discrete tie_base at B_r=1024, got {sm_1024}"

    # Tight discrete-pair stress: ~24% duplicate tokens + separated cluster pairs (reproduces ~1.7x legacy jump!)
    g_tight = torch.Generator().manual_seed(2026)
    base_atoms = torch.randn(600, 96, generator=g_tight) * 0.45
    # Create exact duplicate pairs for first 96 items (24% of 400 -> d1=0, d2=inter-word!) + unique rest
    y_pair_pool = torch.cat(
        [base_atoms[:96], base_atoms[:96], base_atoms[96:]], dim=0
    )
    perm_t = torch.randperm(y_pair_pool.shape[0], generator=g_tight)
    y_pair_pool = y_pair_pool[perm_t]
    # Ensure exact 22% duplicates in prefix 400
    dups = base_atoms[:44].repeat(2, 1)  # 88 rows with d_1 = 0, d_2 = inter-atom
    uniqs = base_atoms[44 : 44 + 424]
    y_stress_512 = torch.cat([dups, uniqs], dim=0)
    leg_s399 = float(batch_ell_quantile_tensor(y_stress_512[:399], horizon_k_mode="legacy").item())
    leg_s400 = float(batch_ell_quantile_tensor(y_stress_512[:400], horizon_k_mode="legacy").item())
    sm_s399 = float(batch_ell_quantile_tensor(y_stress_512[:399]).item())
    sm_s400 = float(batch_ell_quantile_tensor(y_stress_512[:400]).item())
    sm_s512 = float(batch_ell_quantile_tensor(y_stress_512[:512]).item())
    assert leg_s400 / leg_s399 > 1.05
    assert abs(sm_s400 / sm_s399 - 1.0) < 0.02
    assert sm_s512 < leg_s400  # No discrete vertex blur inflation at B_r=512

    # 2. Continuous 2D Gaussian sweep across B_r=64..1024
    g2_pool = torch.randn(1024, 2, generator=torch.Generator().manual_seed(12))
    leg_2d_399 = float(batch_ell_quantile_tensor(g2_pool[:399], horizon_k_mode="legacy").item())
    leg_2d_400 = float(batch_ell_quantile_tensor(g2_pool[:400], horizon_k_mode="legacy").item())
    assert leg_2d_400 / leg_2d_399 > 1.50, "Expected >=1.5x legacy jump on 2D Gaussian at B_r=400"

    br_sweep = (64, 128, 256, 320, 384, 399, 400, 401, 450, 512, 600, 768, 1024)
    vals_2d = [float(batch_ell_quantile_tensor(g2_pool[:br]).item()) for br in br_sweep]
    idx_399, idx_400, idx_401 = br_sweep.index(399), br_sweep.index(400), br_sweep.index(401)
    assert abs(vals_2d[idx_400] / vals_2d[idx_399] - 1.0) < 0.03
    assert abs(vals_2d[idx_401] / vals_2d[idx_400] - 1.0) < 0.03
    # Batch-size invariance for B_r in [256, 1024]
    vals_2d_large = vals_2d[br_sweep.index(256) :]
    assert max(vals_2d_large) / min(vals_2d_large) < 1.25

    # 3. 100-mode 2D grid (grid100 geometry across B_r=64..2048)
    xs = torch.linspace(-1.0, 1.0, 10)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    grid_c = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    g_gr = torch.Generator().manual_seed(11)
    grid_pool = grid_c[torch.randint(0, 100, (2048,), generator=g_gr)] + 0.025 * torch.randn(
        2048, 2, generator=g_gr
    )
    leg_g399 = float(batch_ell_quantile_tensor(grid_pool[:399], horizon_k_mode="legacy").item())
    leg_g400 = float(batch_ell_quantile_tensor(grid_pool[:400], horizon_k_mode="legacy").item())
    assert leg_g400 / leg_g399 > 1.50
    sm_grid = [float(batch_ell_quantile_tensor(grid_pool[:br]).item()) for br in (*br_sweep, 2048)]
    assert abs(sm_grid[idx_400] / sm_grid[idx_399] - 1.0) < 0.03
    sm_grid_large = sm_grid[br_sweep.index(256) :]
    assert max(sm_grid_large) / min(sm_grid_large) < 1.25  # Stable all the way to B_r=2048!

    # 4. Continuous 1D Gaussian (AKT Weibull & sqrt): no 3x jump at B_r=400, exact AKT ratio at B_r=512
    g1_pool = torch.randn(1024, 1, generator=torch.Generator().manual_seed(13))
    leg_1d_399 = float(batch_ell_quantile_tensor(g1_pool[:399], horizon_k_mode="legacy").item())
    leg_1d_400 = float(batch_ell_quantile_tensor(g1_pool[:400], horizon_k_mode="legacy").item())
    assert leg_1d_400 / leg_1d_399 > 2.0
    sm_1d_399 = float(batch_ell_quantile_tensor(g1_pool[:399]).item())
    sm_1d_400 = float(batch_ell_quantile_tensor(g1_pool[:400]).item())
    sm_1d_1024 = float(batch_ell_quantile_tensor(g1_pool[:1024]).item())
    assert abs(sm_1d_400 / sm_1d_399 - 1.0) < 0.05
    assert sm_1d_1024 < sm_1d_400  # Decays cleanly as B_r^{-1/2} instead of diverging

    # Exact AKT scaling ratio preserved at B_r=512
    q_off_512 = batch_ell_quantile_tensor(g1_pool[:512], 0.25, akt_horizon=False)
    q_sq_512 = batch_ell_quantile_tensor(g1_pool[:512], 0.25, akt_horizon=True, akt_mode="sqrt")
    q_wb_512 = batch_ell_quantile_tensor(g1_pool[:512], 0.25, akt_horizon=True, akt_mode="weibull")
    assert float((q_sq_512 - 1e-6) / (q_off_512 - 1e-6)) == pytest.approx(math.sqrt(512.0), rel=1e-5)
    expected_wb = math.sqrt((2.0 * math.e * 512.0) / (-math.log(0.75)))
    assert float((q_wb_512 - 1e-6) / (q_off_512 - 1e-6)) == pytest.approx(expected_wb, rel=1e-5)

    # 5. Continuous 96D Gaussian & Dirac constant stream
    g96_pool = torch.randn(1024, 96, generator=torch.Generator().manual_seed(14))
    sm_96_399 = float(batch_ell_quantile_tensor(g96_pool[:399]).item())
    sm_96_400 = float(batch_ell_quantile_tensor(g96_pool[:400]).item())
    assert abs(sm_96_400 / sm_96_399 - 1.0) < 0.01

    dirac = torch.full((1024, 96), 1.5)
    for br in (64, 256, 399, 400, 512, 1024):
        assert float(batch_ell_quantile_tensor(dirac[:br]).item()) == pytest.approx(0.075001, rel=1e-5)


def test_horizon_exact_backward_compatibility_for_br_le_256() -> None:
    """Default smooth_1nn is bit-for-bit identical to legacy and v21 on all B_r <= 256."""
    for br in (1, 2, 4, 16, 32, 64, 128, 256):
        g = torch.Generator().manual_seed(500 + br)
        for shape in ((br, 1), (br, 2), (br, 16), (br, 96)):
            y = torch.randn(shape, generator=g)
            e_def = _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y)
            e_leg = _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y, horizon_k_mode="legacy")
            assert torch.equal(e_def, e_leg), f"B_r={br} shape={shape} drift: {e_def} vs {e_leg}"
        # Spatial 4D image tensor
        if br <= 64:
            y_img = torch.randn(br, 3, 12, 12, generator=g)
            assert torch.equal(
                _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y_img),
                _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y_img, horizon_k_mode="legacy"),
            )
        # Exact duplicates + Dirac
        if br >= 8:
            y_dup = torch.randn(2, 8, generator=g).repeat(br // 2 + 1, 1)[:br]
            assert torch.equal(
                _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y_dup),
                _UnifiedV22CouplingBase._batch_ell_quantile_tensor(y_dup, horizon_k_mode="legacy"),
            )

    # Full UnifiedV22GANLoss forward + backward exact parity on B_r in (32, 64, 128, 256)
    for br in (32, 64, 128, 256):
        g = torch.Generator().manual_seed(800 + br)
        x_r = torch.randn(br, 8, generator=g)
        x_f_base = torch.randn(br, 8, generator=g)
        d_def = _ZeroNormCritic(8, 24)
        d_leg = _ZeroNormCritic(8, 24)
        init.deterministic_orthogonal_(d_def, seed=19)
        init.deterministic_orthogonal_(d_leg, seed=19)

        rec_def = UnifiedV22StepRecord()
        rec_leg = UnifiedV22StepRecord()
        l_def = UnifiedV22GANLoss(self_coupling="feydy_atomic_v22", horizon_k_mode="smooth_1nn", record=rec_def)
        l_leg = UnifiedV22GANLoss(self_coupling="feydy_atomic_v22", horizon_k_mode="legacy", record=rec_leg)
        rec_v22 = get_recipe("unified_v22", batch_size=br)
        opt_def = rec_v22.make_critic_optimizer(d_def)
        opt_leg = rec_v22.make_critic_optimizer(d_leg)
        bind_formulation_records(rec_v22, opt_def, l_def)
        bind_formulation_records(rec_v22, opt_leg, l_leg)

        xf1 = x_f_base.clone().requires_grad_(True)
        xf2 = x_f_base.clone().requires_grad_(True)
        g1 = l_def.g_loss(d_def(xf1), d_def(x_r))
        g2 = l_leg.g_loss(d_leg(xf2), d_leg(x_r))
        g1.backward()
        g2.backward()
        assert torch.equal(g1, g2), f"g_loss drift at B_r={br}: {g1} vs {g2}"
        assert torch.equal(xf1.grad, xf2.grad), f"grad drift at B_r={br}"
        assert opt_def.record.t1c_ell_ema == opt_leg.record.t1c_ell_ema

    # Exact bit-for-bit parity vs UnifiedV21CouplingLoss on unconditional B_r <= 256
    g_v21 = torch.Generator().manual_seed(91)
    xf_u = torch.randn(64, 16, generator=g_v21, requires_grad=True)
    yr_u = torch.randn(64, 16, generator=g_v21)
    z0 = torch.zeros(64)
    c22 = UnifiedV22CouplingLoss(self_coupling="feydy_atomic_v22")
    c21 = UnifiedV21CouplingLoss(self_coupling="feydy_atomic_v21")
    l22, _ = c22(xf_u, yr_u, z0, z0, allow_ell_update=True)
    l21, _ = c21(xf_u, yr_u, z0, z0, allow_ell_update=True)
    assert float((l22 - l21).abs().item()) == 0.0
    assert torch.equal(c22.ell_ema, c21.ell_ema)


def test_horizon_controls_configurability_invariance_and_validation() -> None:
    """All horizon_k_mode/horizon_k_ref/horizon_k options work deterministically on CPU & CUDA."""
    assert HORIZON_K_MODES == ("smooth_1nn", "fixed_1nn", "smooth_knn", "legacy")
    g = torch.Generator().manual_seed(404)
    y512 = torch.randn(512, 2, generator=g)

    # All modes finite, positive, and properly ordered on 2D Gaussian at B_r=512
    e_f1 = float(batch_ell_quantile_tensor(y512, horizon_k_mode="fixed_1nn").item())
    e_s1 = float(batch_ell_quantile_tensor(y512, horizon_k_mode="smooth_1nn", horizon_k_ref=256).item())
    e_sk = float(batch_ell_quantile_tensor(y512, horizon_k_mode="smooth_knn", horizon_k_ref=256).item())
    e_leg = float(batch_ell_quantile_tensor(y512, horizon_k_mode="legacy").item())
    e_k1 = float(batch_ell_quantile_tensor(y512, horizon_k=1).item())
    e_k2 = float(batch_ell_quantile_tensor(y512, horizon_k=2).item())
    assert e_f1 == pytest.approx(e_k1, rel=0.0, abs=0.0)
    assert e_leg == pytest.approx(e_k2, rel=0.0, abs=0.0)
    assert e_sk == pytest.approx(e_k2, rel=0.0, abs=0.0)  # 512 / 256 == 2.0 exact
    assert e_s1 == pytest.approx((e_f1 - 1e-6) * math.sqrt(511.0 / 255.0) + 1e-6, rel=1e-5)

    # Duplicate-safe guard in smooth_knn: >25% exact duplicates must NOT spike into q_hi!
    y_dups = torch.cat([torch.zeros(200, 16), torch.randn(312, 16, generator=g) + 10.0], dim=0)
    e_sk_dup = float(batch_ell_quantile_tensor(y_dups, horizon_k_mode="smooth_knn", horizon_k_ref=200).item())
    e_f1_dup = float(batch_ell_quantile_tensor(y_dups, horizon_k_mode="fixed_1nn").item())
    assert e_sk_dup == pytest.approx(e_f1_dup, rel=1e-4)

    # Scale equivariance, permutation invariance, and _precomputed_d_yy exact parity
    perm = torch.randperm(512, generator=g)
    e_orig = batch_ell_quantile_tensor(y512)
    e_perm = batch_ell_quantile_tensor(y512[perm])
    assert torch.allclose(e_orig, e_perm, rtol=1e-6, atol=1e-7)

    e_scaled = batch_ell_quantile_tensor(7.5 * y512)
    assert float((e_scaled - 1e-6) / (e_orig - 1e-6)) == pytest.approx(7.5, rel=1e-5)

    sc = y512.abs().amax().clamp_min(1.0)
    d_yy_scaled = torch.cdist(y512 / sc, y512 / sc, p=2.0) * sc
    e_pre = batch_ell_quantile_tensor(y512, _precomputed_d_yy=d_yy_scaled)
    assert torch.allclose(e_orig, e_pre, rtol=1e-6, atol=1e-7)
    d_yy_raw = torch.cdist(y512, y512, p=2.0)
    e_pre_raw = batch_ell_quantile_tensor(y512, _precomputed_d_yy=d_yy_raw)
    assert torch.allclose(e_orig, e_pre_raw, rtol=1e-4, atol=1e-5)

    # Determinism on CPU & CUDA + zero RNG consumption
    for dev in _devices():
        y_dev = y512.to(dev)
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(dev).clone() if dev.type == "cuda" else None
        a = batch_ell_quantile_tensor(y_dev)
        b = batch_ell_quantile_tensor(y_dev)
        assert torch.equal(a, b)
        assert torch.allclose(a.cpu(), e_orig, rtol=1e-5, atol=1e-6)
        assert torch.equal(cpu_rng, torch.get_rng_state())
        if cuda_rng is not None:
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state(dev))

    # UnifiedV22GANLoss forwards controls to self.t1c and _update_ell
    gan_f1 = UnifiedV22GANLoss(horizon_k_mode="fixed_1nn", horizon_k_ref=128, horizon_k=3)
    assert gan_f1.t1c.horizon_k_mode == "fixed_1nn"
    assert gan_f1.t1c.horizon_k_ref == 128
    assert gan_f1.t1c.horizon_k == 3
    ell_k3 = gan_f1.t1c._update_ell(y512)
    assert torch.equal(ell_k3, batch_ell_quantile_tensor(y512, horizon_k=3))

    # Validation errors
    with pytest.raises(ValueError, match="horizon_k_mode"):
        UnifiedV22GANLoss(horizon_k_mode="invalid_mode")
    with pytest.raises(ValueError, match="horizon_k_ref"):
        UnifiedV22GANLoss(horizon_k_ref=1)
    with pytest.raises(ValueError, match="horizon_k_ref"):
        UnifiedV22GANLoss(horizon_k_ref=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon_k"):
        UnifiedV22GANLoss(horizon_k=0)
    with pytest.raises(ValueError, match="horizon_k"):
        UnifiedV22GANLoss(horizon_k=False)  # type: ignore[arg-type]


def test_pure_adversarial_invariants_fp64_fwad_and_large_batch_v22_step() -> None:
    """Verify <1e-10 fp64 fwAD parity, zero-norm/zero-softmax invariants, state_dict compat, and B_r=512 step."""
    # 1. Pure-adversarial & state_dict invariants on UnifiedV22GANLoss.t1c
    loss_default = UnifiedV22GANLoss()
    loss_legacy = UnifiedV22GANLoss(horizon_k_mode="legacy")
    assert list(loss_default.t1c.parameters()) == []
    assert set(loss_default.t1c.state_dict().keys()) == set(loss_legacy.t1c.state_dict().keys())
    for m in loss_default.t1c.modules():
        assert not isinstance(
            m,
            (
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.LayerNorm,
                nn.GroupNorm,
                nn.Softmax,
                nn.LogSoftmax,
                nn.CrossEntropyLoss,
                nn.KLDivLoss,
                nn.MSELoss,
                nn.L1Loss,
            ),
        )

    # 2. fp64 fwAD parity (< 1e-10) on zero-norm _fwad_path_is_attn_free=True critic across B_r=64..512
    for dev in _devices():
        for br in (64, 256, 400, 512):
            D = _ZeroNormCritic(16, 32).to(device=dev, dtype=torch.float64)
            init.deterministic_orthogonal_(D, seed=7)
            rec = get_recipe("unified_v22", batch_size=br)
            opt_d = rec.make_critic_optimizer(D)
            pen = rec.make_critic_penalty(opt_d)
            assert _critic_needs_fwad_attn_mode(D) is False
            assert pen.regularizer._should_use_fwad_attn_mode(D) is False

            g = torch.Generator(device="cpu").manual_seed(100 + br)
            x = torch.randn(br, 16, generator=g, dtype=torch.float64).to(dev)
            u = torch.randn(br, 16, generator=g, dtype=torch.float64).to(dev)
            _, jvp_fw = pen.regularizer._run_fwad_call(D, x, u, critic_module=D, use_attn_mode=False)

            x_req = x.clone().requires_grad_(True)
            grad_x = torch.autograd.grad(D(x_req).sum(), x_req, create_graph=True)[0]
            jvp_rev = (grad_x * u).sum(dim=-1)
            jvp_err = float((jvp_fw - jvp_rev).abs().max().item())
            assert jvp_err < 1e-10, f"fp64 fwAD JVP err {jvp_err:.3e} >= 1e-10 on {dev} B_r={br}"

            D.zero_grad(set_to_none=True)
            (0.5 * jvp_fw.square().mean()).backward()
            grads_fw = [None if p.grad is None else p.grad.detach().clone() for p in D.parameters()]

            D.zero_grad(set_to_none=True)
            x_req2 = x.clone().requires_grad_(True)
            grad_x2 = torch.autograd.grad(D(x_req2).sum(), x_req2, create_graph=True)[0]
            (0.5 * (grad_x2 * u).sum(dim=-1).square().mean()).backward()
            grads_rev = [None if p.grad is None else p.grad.detach().clone() for p in D.parameters()]
            pgrad_err = max(
                0.0 if (a is None and b is None) else float((a - b).abs().max().item())
                for a, b in zip(grads_fw, grads_rev, strict=True)
            )
            assert pgrad_err < 1e-10, f"fp64 fwAD 2nd-order err {pgrad_err:.3e} >= 1e-10 on {dev} B_r={br}"

    # 3. End-to-end UnifiedV22GANLoss d_loss + g_loss + backward at B_r=512 on CPU & CUDA (deterministic)
    prev_det = torch.are_deterministic_algorithms_enabled()
    with _deterministic_algorithms_scope():
        for dev in _devices():
            g = torch.Generator(device="cpu").manual_seed(512)
            x_r = torch.randn(512, 32, generator=g).to(dev)
            x_f_base = (x_r.cpu() + 0.15 * torch.randn(512, 32, generator=g)).to(dev)

            losses_out = []
            grads_out = []
            ells_out = []
            for _ in range(2):
                D32 = _ZeroNormCritic(32, 48).to(dev)
                init.deterministic_orthogonal_(D32, seed=13)
                rec = get_recipe("unified_v22", batch_size=512)
                opt_d = rec.make_critic_optimizer(D32)
                loss_fn = rec.make_loss()
                bind_formulation_records(rec, opt_d, loss_fn)

                x_f = x_f_base.clone().requires_grad_(True)
                d_l = loss_fn.d_loss(D32(x_r), D32(x_f.detach()))
                g_l = loss_fn.g_loss(D32(x_f), D32(x_r))
                g_l.backward()
                assert torch.isfinite(d_l) and torch.isfinite(g_l)
                assert x_f.grad is not None and torch.isfinite(x_f.grad).all()
                assert opt_d.record.t1c_ell_initialized and opt_d.record.t1c_ell_ema > 0.0
                losses_out.append(g_l.detach().clone())
                grads_out.append(x_f.grad.detach().clone())
                ells_out.append(float(opt_d.record.t1c_ell_ema))

            assert torch.equal(losses_out[0], losses_out[1])
            assert torch.equal(grads_out[0], grads_out[1])
            assert ells_out[0] == ells_out[1]
    assert torch.are_deterministic_algorithms_enabled() == prev_det
