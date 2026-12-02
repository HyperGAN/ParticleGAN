"""Unit, mathematical-invariant, and fresh-subprocess continuation tests for unified-v16 Law 1."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    UnifiedV16PriorRegularizer,
    get_recipe,
    init,
)
from particlegan._unified_v16.charts import simplicial_debiased_vertex_ot
from particlegan._unified_v16.prior import (
    _compute_pythagorean_smoothed_cells_v16,
    _cov_shrink_mp,
    _is_masked_observation_pair,
    _whitened_burg_pullback_v16,
    should_use_unified_v16_pullback,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_forbidden_ops_in_v16_law1_modules():
    """Law 1 & Law 5 contract: zero svd/eigh/eigvalsh/pinv/autograd.grad/torch.compile."""
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv", "compile"}
    for rel in (
        "particlegan/_unified_v16/prior.py",
        "particlegan/_unified_v16/charts.py",
        "particlegan/_unified_v16/atomic.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"forbidden attr {node.attr!r} in {rel}:{node.lineno}"
                if (
                    node.attr == "grad"
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "autograd"
                ):
                    raise AssertionError(f"forbidden torch.autograd.grad in {rel}:{node.lineno}")


def test_pullback_routing_dim64_and_masked_exclusion():
    """Pullback handles full-rank d<=64 vectors & (B,D,1,1) twins, excludes d>64/rank-deficient/spatial/masked."""
    from types import SimpleNamespace

    gen = torch.Generator().manual_seed(0)
    recipe = get_recipe("unified_v16").replace(z_dim=4, num_particles=32, prior_kind="mog")
    prior = MoGParticlePrior(num_particles=32, z_dim=4, sigma=0.05)
    stub = SimpleNamespace(recipe=recipe, prior=prior, prior_regularizer=None)
    lat = torch.zeros(32, 4)
    lat32 = torch.zeros(32, 32)
    lat64 = torch.zeros(32, 64)
    idx32 = torch.arange(32, dtype=torch.long)

    assert should_use_unified_v16_pullback(stub, torch.randn(32, 2, generator=gen), lat, idx32)
    assert should_use_unified_v16_pullback(stub, torch.randn(32, 32, generator=gen), lat32, idx32)
    assert should_use_unified_v16_pullback(stub, torch.randn(32, 32, 1, 1, generator=gen), lat32, idx32)
    assert should_use_unified_v16_pullback(stub, torch.randn(32, 64, generator=gen), lat64, idx32)
    # Rank-deficient high-D immersion (d_x > 16, d_z < d_x) routes to Law 3.2 subspace-split transport.
    assert not should_use_unified_v16_pullback(stub, torch.randn(32, 64, generator=gen), lat, idx32)
    assert not should_use_unified_v16_pullback(stub, torch.randn(32, 65, generator=gen), lat64, idx32)
    assert not should_use_unified_v16_pullback(stub, torch.randn(8, 1, 8, 8, generator=gen), lat[:8], idx32[:8])

    # Masked observation pair [x * m, m] must be excluded for Law 3.1 masked-observation loss.
    x_cont = torch.randn(64, 8, generator=gen)
    mask = (torch.rand(64, 8, generator=gen) > 0.35).float()
    masked_pair = torch.cat((x_cont * mask, mask), dim=1)
    assert _is_masked_observation_pair(masked_pair)
    assert not should_use_unified_v16_pullback(stub, masked_pair, lat, idx32)

    # Purely binary hypercube/codebook vectors must NOT be misclassified as masked continuous observations.
    binary_vec = (torch.rand(64, 16, generator=gen) > 0.5).float()
    assert not _is_masked_observation_pair(binary_vec)
    assert should_use_unified_v16_pullback(stub, binary_vec, lat, idx32)


def test_highd_cov_shrink_mp_and_fisher_coalescence_equivariance():
    """MP shrinkage is SPD & O(d)-equivariant; Fisher coalescence finds exact 5 modes in Haar-rotated R^32."""
    torch.manual_seed(0)
    d = 32
    # Rank-deficient sample covariance (n=8 < d=32) must become strictly SPD via MP shrinkage.
    z = torch.randn(4, 8, d)
    raw_cov = torch.bmm(z.transpose(1, 2), z) / 8.0
    n_eff = torch.full((4,), 8.0)
    shrunk = _cov_shrink_mp(raw_cov, n_eff)
    # Cholesky succeeds iff strictly SPD (no eigh needed).
    chol = torch.linalg.cholesky(shrunk)
    assert torch.isfinite(chol).all()

    # Exact O(d) equivariance under a random orthogonal rotation Q.
    q, _ = torch.linalg.qr(torch.randn(d, d))
    raw_rot = q.unsqueeze(0) @ raw_cov @ q.T.unsqueeze(0)
    shrunk_rot = _cov_shrink_mp(raw_rot, n_eff)
    expected_rot = q.unsqueeze(0) @ shrunk @ q.T.unsqueeze(0)
    assert torch.allclose(shrunk_rot, expected_rot, atol=1e-5, rtol=1e-4)

    # 5 Haar-rotated clusters with 4 prototypes each -> exact 5 coalesced isolated components.
    centers_2d = torch.tensor([[-2.2, -2.2], [-2.2, 2.2], [2.2, -2.2], [2.2, 2.2], [7.5, 0.0]])
    sigmas = torch.tensor([0.05, 0.09, 0.15, 0.22, 0.08])
    centers = torch.zeros(5, d)
    centers[:, :2] = centers_2d
    centers = centers @ q.T

    proto_c = []
    proto_cov = []
    proto_w = []
    proto_hits = []
    for m in range(5):
        for _ in range(4):
            jitter = 0.25 * sigmas[m] * torch.randn(d)
            proto_c.append(centers[m] + jitter)
            proto_cov.append((sigmas[m] ** 2) * torch.eye(d))
            proto_w.append(1.0 / 20.0)
            proto_hits.append(40.0)
    proto_c_t = torch.stack(proto_c)
    proto_cov_t = torch.stack(proto_cov)
    proto_w_t = torch.tensor(proto_w)
    proto_hits_t = torch.tensor(proto_hits)

    c_bar, cov_bar, _, w_mat, iso_coal, _ = _compute_pythagorean_smoothed_cells_v16(
        proto_c_t, proto_cov_t, proto_w_t, proto_hits=proto_hits_t
    )
    assert bool(iso_coal.all()), f"expected all prototypes isolated, got {iso_coal.float().mean().item():.2f}"
    comp_rep = (w_mat > 0.0).float().argmax(dim=1)
    assert len(torch.unique(comp_rep)) == 5
    # Verify rotation equivariance of c_bar and cov_bar under a second rotation Q2.
    q2, _ = torch.linalg.qr(torch.randn(d, d))
    c_bar2, cov_bar2, _, w_mat2, iso_coal2, _ = _compute_pythagorean_smoothed_cells_v16(
        proto_c_t @ q2.T,
        q2.unsqueeze(0) @ proto_cov_t @ q2.T.unsqueeze(0),
        proto_w_t,
        proto_hits=proto_hits_t,
    )
    assert torch.equal(iso_coal, iso_coal2)
    assert torch.allclose(w_mat, w_mat2, atol=1e-5)
    assert torch.allclose(c_bar2, c_bar @ q2.T, atol=1e-4)
    assert torch.allclose(cov_bar2, q2.unsqueeze(0) @ cov_bar @ q2.T.unsqueeze(0), atol=1e-4)


def test_whitened_burg_pullback_rank_restoration_equivariance_and_curvature():
    """Whitened Burg pullback is O(d)-equivariant, restores rank, handles d_x>d_z and d_z>d_x, and compensates curvature."""
    torch.manual_seed(0)
    d = 16
    sigma_z = 0.05
    q, _ = torch.linalg.qr(torch.randn(d, d))
    eigs_tgt = torch.linspace(0.04, 0.25, d)
    tgt_cov = (q * eigs_tgt.unsqueeze(0)) @ q.T
    # Rank-deficient linear generator (last 4 directions shrunk to 0.05x).
    scale_init = torch.ones(d)
    scale_init[-4:] = 0.05
    w_mat = nn.Parameter(((q * (eigs_tgt.sqrt() * scale_init / sigma_z).unsqueeze(0)) @ q.T).clone())
    mu_det = torch.randn(32, d)
    row_w = torch.ones(32)
    tgt_batch = tgt_cov.unsqueeze(0).expand(32, d, d)

    loss0, err0 = _whitened_burg_pullback_v16(lambda z: z @ w_mat.T, mu_det, sigma_z, tgt_batch, row_w)
    assert float(loss0.item()) > 0.5
    assert float(err0.mean().item()) > 0.2

    # Verify exact O(d) equivariance.
    q2, _ = torch.linalg.qr(torch.randn(d, d))
    w_rot = (q2 @ w_mat.detach()).clone().requires_grad_(True)
    tgt_rot = (q2 @ tgt_cov @ q2.T).unsqueeze(0).expand(32, d, d)
    loss_rot, err_rot = _whitened_burg_pullback_v16(lambda z: z @ w_rot.T, mu_det, sigma_z, tgt_rot, row_w)
    assert torch.allclose(loss0.detach(), loss_rot.detach(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(err0, err_rot, atol=1e-4, rtol=1e-4)

    # One GD step strictly reduces Burg loss and increases whitened minimum singular direction.
    loss0.backward()
    assert w_mat.grad is not None and torch.isfinite(w_mat.grad).all()
    with torch.no_grad():
        w_next = w_mat - 0.05 * w_mat.grad
    loss1, _ = _whitened_burg_pullback_v16(lambda z: z @ w_next.T, mu_det, sigma_z, tgt_batch, row_w)
    assert float(loss1.item()) < float(loss0.item())

    # Exact optimum (W = sigma_z^{-1} tgt_cov^{1/2}) achieves near-zero Burg loss and err.
    w_opt = (q * (eigs_tgt.sqrt() / sigma_z).unsqueeze(0)) @ q.T
    loss_opt, err_opt = _whitened_burg_pullback_v16(lambda z: z @ w_opt.T, mu_det, sigma_z, tgt_batch, row_w)
    assert float(loss_opt.item()) < 1e-3
    assert float(err_opt.mean().item()) < 1e-3

    # Curvature compensation: when actual dx has 0.5x variance of tangent J@eps, target scales up
    # so loss increases strictly above the uncompensated optimum.
    eps_g = torch.randn(32, d)
    dx_shrunk = 0.7 * (sigma_z * (eps_g @ w_opt.T))
    loss_curv, _ = _whitened_burg_pullback_v16(
        lambda z: z @ w_opt.T,
        mu_det,
        sigma_z,
        tgt_batch,
        row_w,
        eps_g=eps_g,
        dx_det=dx_shrunk,
        comp_id=torch.zeros(32, dtype=torch.long),
        num_comp=1,
    )
    assert float(loss_curv.item()) > 0.2

    # Rectangular d_x > d_z (total-variance conservation) and d_z > max(d_x, 16) (Weyl-Rademacher sketch).
    w_tall = torch.randn(32, 8, requires_grad=True)
    loss_tall, err_tall = _whitened_burg_pullback_v16(
        lambda z: z @ w_tall.T,
        torch.randn(16, 8),
        sigma_z,
        torch.eye(32).unsqueeze(0).expand(16, 32, 32),
        torch.ones(16),
    )
    loss_tall.backward()
    assert torch.isfinite(loss_tall) and torch.isfinite(err_tall).all() and torch.isfinite(w_tall.grad).all()

    w_wide = torch.randn(8, 24, requires_grad=True)
    loss_wide, err_wide = _whitened_burg_pullback_v16(
        lambda z: z @ w_wide.T,
        torch.randn(16, 24),
        sigma_z,
        torch.eye(8).unsqueeze(0).expand(16, 8, 8),
        torch.ones(16),
        phase=0.37,
    )
    loss_wide.backward()
    assert torch.isfinite(loss_wide) and torch.isfinite(err_wide).all() and torch.isfinite(w_wide.grad).all()


def test_prior_regularizer_continuous_thermal_freeze():
    """Continuous thermal scaling freezes UnifiedV16PriorRegularizer gradients smoothly as s_th -> 0."""
    torch.manual_seed(0)

    class _ThermalBox:
        def __init__(self, s: float) -> None:
            self._thermal_scale = s

    reg = UnifiedV16PriorRegularizer(torch.randn(32, 2), weight=0.05)
    z0 = torch.randn(32, 2)

    # Full thermal (s = 1.0): nonzero gradient.
    reg.thermal_source = _ThermalBox(1.0)
    z_full = z0.clone().requires_grad_(True)
    reg(z_full).backward()
    g_full = z_full.grad.clone()
    assert float(g_full.norm().item()) > 1e-4

    # Partial thermal (s = 0.25): exact 0.25x gradient scaling.
    reg.thermal_source = _ThermalBox(0.25)
    z_half = z0.clone().requires_grad_(True)
    reg(z_half).backward()
    assert torch.allclose(z_half.grad, 0.25 * g_full, atol=1e-6, rtol=1e-5)

    # Frozen thermal (s = 0.0): exact zero gradient (zero post-settlement latent drift).
    reg.thermal_source = _ThermalBox(0.0)
    z_zero = z0.clone().requires_grad_(True)
    reg(z_zero).backward()
    assert torch.equal(z_zero.grad, torch.zeros_like(z0))


def test_simplicial_debiased_vertex_ot_anti_collapse_and_equilibrium_turnoff():
    """Debiased vertex OT pushes collapsed sparse vertices outward and turns off at matched spread."""
    torch.manual_seed(0)
    # 16 orthogonal sparse patches in R^64 (norm 1 each).
    y = torch.eye(16, 64)
    c_yy = torch.cdist(y, y, p=2.0)

    # Collapsed vertices near 0 (radius 0.05): debiased OT must push radius outward (dL/dr < 0).
    r_col = torch.tensor(0.05, requires_grad=True)
    v_col = r_col * y
    c_vy = torch.cdist(v_col, y, p=2.0)
    c_vv = torch.cdist(v_col, v_col, p=2.0)
    loss_col, p_vy = simplicial_debiased_vertex_ot(c_vy, c_vv, 16, 16, c_phys_yy=c_yy)
    loss_col.backward()
    assert float(r_col.grad.item()) < -0.05, f"expected outward radial gradient on collapse, got {r_col.grad.item()}"
    assert torch.allclose(p_vy.sum(dim=1), torch.full((16,), 1.0 / 16.0), atol=1e-3)

    # Matched spread (v == y): spread_ratio == 1.0 >= 0.92 -> w_self == 0 -> matches pure cross_ot.
    v_eq = y.clone().requires_grad_(True)
    c_vy_eq = torch.cdist(v_eq, y, p=2.0)
    c_vv_eq = torch.cdist(v_eq, v_eq, p=2.0)
    loss_eq, p_vy_eq = simplicial_debiased_vertex_ot(c_vy_eq, c_vv_eq, 16, 16, c_phys_yy=c_yy)
    cross_only = (p_vy_eq.detach() * c_vy_eq).sum()
    assert torch.allclose(loss_eq, cross_only, atol=1e-6)


def test_degenerate_axis_floor_and_downward_scale_drop_contraction():
    """2D degenerate axis stays finite (no 1e9 blowup) and 1000x downward scale drop contracts cleanly."""
    torch.manual_seed(0)
    # 1. Degenerate rank-1 2D data (x[:, 1] == 0 identically, matching Arm B cold-wakeup regime).
    gen = SimpleMLPGenerator(z_dim=2, hidden_dim=32, n_hidden=2, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=32, n_hidden=2, fourier=2)
    prior = MoGParticlePrior(num_particles=32, z_dim=2, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=0)
    init.deterministic_orthogonal_(disc, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v16").replace(z_dim=2, num_particles=32, prior_kind="mog", total_steps=50)
    trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    for _ in range(5):
        x_deg = torch.zeros(32, 2)
        x_deg[:, 0] = torch.randn(32)
        out = trainer.step(x_deg)
        assert torch.isfinite(out["loss_g"]) and torch.isfinite(out["loss_d"])
        for p in trainer.G.parameters():
            assert torch.isfinite(p).all()

    # 2. 1000x downward scale drop (10.0 -> 0.01) contracts quantizer geometry within 10 steps
    #    without injecting stale (0.01 - 10.0)^2 covariance pollution.
    reg = UnifiedV16PriorRegularizer(torch.randn(32, 2), weight=0.02)
    for _ in range(15):
        reg.update_quantizer(10.0 * torch.randn(64, 2))
    r_before = float(reg.proto_c.norm(dim=-1).median().item())
    v_before = float(reg.proto_var.median().item())
    assert r_before > 3.0 and v_before > 1.0

    for _ in range(10):
        reg.update_quantizer(0.01 * torch.randn(64, 2))
    r_after = float(reg.proto_c.norm(dim=-1).median().item())
    v_after = float(reg.proto_var.median().item())
    assert r_after < 0.05 * r_before, f"proto_c failed to contract on 1000x drop: {r_before} -> {r_after}"
    assert v_after < 0.01 * v_before, f"proto_var failed to contract on 1000x drop: {v_before} -> {v_after}"
    assert torch.isfinite(reg.proto_cov).all() and torch.isfinite(reg.push_cov).all()

    # Stationary two-scale mixture (10% at scale 10.0, 90% at scale 0.1) must NOT trigger drop reset.
    reg_ms = UnifiedV16PriorRegularizer(torch.randn(32, 2), weight=0.02)
    for _ in range(20):
        x_ms = torch.cat((10.0 * torch.randn(16, 2), 0.1 * torch.randn(112, 2)), dim=0)
        reg_ms.update_quantizer(x_ms)
    assert float(reg_ms.proto_c.norm(dim=-1).amax().item()) > 5.0


@pytest.mark.parametrize("mode", ["highd_d32", "sigma0_simplicial"])
def test_fresh_subprocess_checkpoint_resume_law1_paths(tmp_path: Path, mode: str):
    """Bit-exact fresh-subprocess checkpoint/resume across d=32 Burg pullback and sigma=0 simplicial OT."""
    script = f"""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from lib.toy_models import SimpleMLPGenerator, SimpleMLPDiscriminator
from particlegan import GANTrainer, MoGParticlePrior, ParticlePrior, get_recipe, init, unwrap_prior

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
mode = {mode!r}
out_dir = Path({str(tmp_path)!r})
phase = sys.argv[1]

def build(seed):
    if mode == "highd_d32":
        gen = SimpleMLPGenerator(z_dim=32, hidden_dim=64, n_hidden=2, out_dim=32)
        disc = SimpleMLPDiscriminator(in_dim=32, hidden_dim=64, n_hidden=2, fourier=0)
        prior = MoGParticlePrior(num_particles=64, z_dim=32, sigma=0.05)
        rec = get_recipe("unified_v16").replace(z_dim=32, num_particles=64, prior_kind="mog", total_steps=50)
    else:
        gen = SimpleMLPGenerator(z_dim=2, hidden_dim=32, n_hidden=2, out_dim=3)
        disc = SimpleMLPDiscriminator(in_dim=3, hidden_dim=32, n_hidden=2, fourier=2)
        prior = ParticlePrior(num_particles=16, z_dim=2)
        rec = get_recipe("unified_v16").replace(z_dim=2, num_particles=16, prior_kind="particles", total_steps=50)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    return GANTrainer(rec, gen, disc, prior=prior, seed=seed)

rng = torch.Generator().manual_seed(777)
dim = 32 if mode == "highd_d32" else 3
batches = [torch.randn(32, dim, generator=rng) for _ in range(6)]

if phase == "full":
    tr = build(0)
    for i in range(6):
        if i == 3:
            torch.save(tr.state_dict(), out_dir / "ckpt.pt")
        tr.step(batches[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "z": unwrap_prior(tr.prior).z.detach().clone()}}, out_dir / "full.pt")
else:
    tr = build(99)
    tr.load_state_dict(torch.load(out_dir / "ckpt.pt", weights_only=False))
    for i in range(3, 6):
        tr.step(batches[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "z": unwrap_prior(tr.prior).z.detach().clone()}}, out_dir / "resumed.pt")
"""
    script_path = tmp_path / "run_ckpt.py"
    script_path.write_text(script)
    for phase in ("full", "resume"):
        proc = subprocess.run(
            [sys.executable, str(script_path), phase],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mode}/{phase} failed:\n{proc.stderr}\n{proc.stdout}"

    full = torch.load(tmp_path / "full.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resumed.pt", weights_only=False)
    for key in full["G"]:
        assert torch.equal(full["G"][key], resumed["G"][key]), f"G mismatch on {key}"
    for key in full["D"]:
        assert torch.equal(full["D"][key], resumed["D"][key]), f"D mismatch on {key}"
    assert torch.equal(full["z"], resumed["z"]), "prior table z mismatch after fresh-process resume"
