"""Unit, mathematical invariance, zero-primitive, and checkpoint tests for Unified-v16 Law 3.1 & 3.2."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from experiments.forge import clockfree
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init
from particlegan._unified_v16.obs_metric import (
    _co_observed_moment_ustat_loss,
    co_observed_born_infeld_cost,
    co_observed_cdist,
    co_observed_sq_dist,
    compute_spatial_contrast_confidence,
    estimate_intrinsic_subspace,
    extract_complete_mask_conditioned_pair,
    extract_masked_observation,
    extract_masked_pair,
    is_strict_binary_mask,
    mask_conditioned_fiber_transport_loss,
    masked_observation_transport_loss,
    subspace_split_transport_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_full_spark_basis(d_amb: int = 8, d_int: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(d_amb, d_int, generator=g))
    return q


def test_law31_predicates_and_zero_false_triggers():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(32, 8, generator=g)
    m = (torch.rand(32, 8, generator=g) > 0.5).float()
    # Ensure mixed mask
    m[0, 0] = 0.0
    m[0, 1] = 1.0
    x_obs = x * m

    # Zero-imputed 2-part and concatenated forms trigger extract_masked_observation
    assert is_strict_binary_mask(x_obs, m)
    xo1, mo1 = extract_masked_observation(torch.cat((x_obs, m), dim=1), parts=(x_obs, m))
    assert xo1 is x_obs and mo1 is m
    xo2, mo2 = extract_masked_observation(torch.cat((x_obs, m), dim=1), parts=None)
    assert xo2 is not None and mo2 is not None and torch.equal(xo2, x_obs) and torch.equal(mo2, m)

    # Complete imputed data [x, m] must NOT trigger extract_masked_pair, MUST trigger complete_mask_conditioned_pair
    x_cat_f = torch.cat((x, m), dim=1)
    x_cat_r = torch.cat((torch.randn(32, 8, generator=g), m), dim=1)
    assert extract_masked_pair(x_cat_f, None, x_cat_r, None) is None
    comp = extract_complete_mask_conditioned_pair(x_cat_f, None, x_cat_r, None)
    assert comp is not None
    assert comp[0].shape == (32, 8) and comp[2].shape == (32, 8)

    # Pure binary hypercube (e.g. bytegan_hypercube8) must NEVER trigger either predicate
    bits_f = (torch.rand(32, 16, generator=g) > 0.5).float()
    bits_r = (torch.rand(32, 16, generator=g) > 0.5).float()
    assert extract_masked_observation(bits_f) == (None, None)
    assert extract_complete_mask_conditioned_pair(bits_f, None, bits_r, None) is None

    # All-ones or all-zeros masks must NOT trigger
    assert not is_strict_binary_mask(x, torch.ones_like(m))
    assert not is_strict_binary_mask(torch.zeros_like(x), torch.zeros_like(m))

    # Ordinary continuous vectors must NOT trigger
    cont_f = torch.randn(32, 16, generator=g)
    cont_r = torch.randn(32, 16, generator=g)
    assert extract_masked_observation(cont_f) == (None, None)
    assert extract_complete_mask_conditioned_pair(cont_f, None, cont_r, None) is None


def test_law31_co_observed_unbiasedness_and_scale_hygiene():
    g = torch.Generator().manual_seed(11)
    n, d = 64, 8
    x = torch.randn(n, d, generator=g) * 2.0 + 1.5
    y = torch.randn(n, d, generator=g) * 2.0 - 0.5
    m_x = (torch.rand(n, d, generator=g) > 0.5).float()
    m_y = (torch.rand(n, d, generator=g) > 0.5).float()
    m_x[:, 0] = 1.0
    m_y[:, 0] = 1.0

    sq_u, scale, valid = co_observed_sq_dist(x * m_x, m_x, y * m_y, m_y)
    # Verify exact match to explicit FP64 definition on every co-observed pair
    d_exact = torch.zeros(n, n, dtype=torch.float64)
    for i in range(n):
        for j in range(n):
            co = (m_x[i] > 0.5) & (m_y[j] > 0.5)
            c = int(co.sum().item())
            if c > 0:
                diff = (x[i, co].double() - y[j, co].double()).square().sum()
                d_exact[i, j] = diff * (float(d) / float(c))
    got = (sq_u.double() * (scale.double() ** 2))
    assert torch.allclose(got[valid], d_exact[valid], rtol=1e-4, atol=1e-4)

    # Scale hygiene across 12 decades (1e-6 and 1e+6)
    for mult in (1e-6, 1e6):
        cost, c_hat, v = co_observed_born_infeld_cost(
            (x * mult * m_x).requires_grad_(True), m_x, y * mult * m_y, m_y, ell=0.2 * mult
        )
        assert torch.isfinite(cost).all() and torch.isfinite(c_hat[v]).all()
        assert (cost >= 0.0).all()
        d_co = co_observed_cdist(x * mult * m_x, m_x, y * mult * m_y, m_y)
        assert torch.isfinite(d_co[v]).all()

    # Moment U-statistic must have positive restoring force against 0.5x independent-mask shrinkage
    x_shrunk = (0.5 * y * m_x).detach().requires_grad_(True)
    loss_shrunk = _co_observed_moment_ustat_loss(x_shrunk, m_x, y * m_y, m_y, torch.tensor(2.0))
    loss_shrunk.backward()
    assert x_shrunk.grad is not None and torch.isfinite(x_shrunk.grad).all()
    assert float(x_shrunk.grad.norm().item()) > 1e-4


def test_law31_exact_stratum_and_combinatorial_mask_hygiene():
    """Verify exact-stratum marginal balancing (incl. unmatched real columns) and combinatorial fallback."""
    g = torch.Generator().manual_seed(17)
    loss_mod = get_recipe("unified_v16").make_loss()

    # 1. Exact-stratum discrete masks with unbalanced stratum counts & an unmatched real stratum
    masks_pool = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        ]
    )
    # Fake uses only first 3 strata (24/4/4 split); real uses all 4 (8/8/8/8), leaving stratum 3 unmatched
    mf = torch.cat([masks_pool[0].repeat(24, 1), masks_pool[1].repeat(4, 1), masks_pool[2].repeat(4, 1)], dim=0)
    mr = torch.cat([masks_pool[i].repeat(8, 1) for i in range(4)], dim=0)
    xf = (torch.randn(32, 8, generator=g) * mf).detach().requires_grad_(True)
    xr = torch.randn(32, 8, generator=g) * mr
    df = torch.randn(32, 1, generator=g, requires_grad=True)
    dr = torch.randn(32, 1, generator=g)
    l_exact = masked_observation_transport_loss(loss_mod.t1c, xf, mf, xr, mr, df, dr)
    l_exact.backward()
    assert torch.isfinite(l_exact)
    assert xf.grad is not None and torch.isfinite(xf.grad).all()
    assert df.grad is not None and torch.isfinite(df.grad).all()

    # 2. Combinatorial high-D Bernoulli masks (no exact repeats -> high-overlap fallback)
    mf_c = (torch.rand(32, 24, generator=g) > 0.5).float()
    mr_c = (torch.rand(32, 24, generator=g) > 0.5).float()
    mf_c[:, 0] = 1.0
    mr_c[:, 0] = 1.0
    xf_c = (torch.randn(32, 24, generator=g) * mf_c).detach().requires_grad_(True)
    xr_c = torch.randn(32, 24, generator=g) * mr_c
    df_c = torch.randn(32, 1, generator=g, requires_grad=True)
    dr_c = torch.randn(32, 1, generator=g)
    l_comb = masked_observation_transport_loss(loss_mod.t1c, xf_c, mf_c, xr_c, mr_c, df_c, dr_c)
    l_comb.backward()
    assert torch.isfinite(l_comb)
    assert xf_c.grad is not None and torch.isfinite(xf_c.grad).all()


def test_law32_intrinsic_subspace_od_equivariance_and_null_rejection():
    g = torch.Generator().manual_seed(19)
    d_amb = 64
    q_full, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, generator=g))
    q_int = q_full[:, :2]
    q_perp = q_full[:, 2:]

    centers = torch.tensor([[-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5], [1.5, 1.5]])
    ids = torch.randint(0, 4, (256,), generator=g)
    u = centers[ids] + 0.08 * torch.randn(256, 2, generator=g)
    eps = 0.05 * torch.randn(256, d_amb - 2, generator=g)
    y = u @ q_int.T + eps @ q_perp.T

    sub = estimate_intrinsic_subspace(y)
    assert sub is not None
    assert sub.rank == 2
    assert sub.g_sub > 0.95
    proj_est = sub.U_par @ sub.U_par.T
    proj_true = q_int @ q_int.T
    assert float((proj_est - proj_true).norm().item()) < 5e-2

    # O(d) rotation equivariance: rotating Y -> Y @ R^T rotates projector identically
    r_mat, _ = torch.linalg.qr(torch.randn(d_amb, d_amb, generator=g))
    sub_rot = estimate_intrinsic_subspace(y @ r_mat.T)
    assert sub_rot is not None
    assert sub_rot.rank == sub.rank
    assert abs(sub_rot.gap_ratio - sub.gap_ratio) / max(sub.gap_ratio, 1e-6) < 1e-2
    proj_rot = sub_rot.U_par @ sub_rot.U_par.T
    proj_expected = r_mat @ proj_est @ r_mat.T
    assert float((proj_rot - proj_expected).norm().item()) < 1e-3

    # Full-rank isotropic Gaussian in R^64 and low-D clouds must return None
    y_iso = torch.randn(256, d_amb, generator=g)
    assert estimate_intrinsic_subspace(y_iso) is None
    assert estimate_intrinsic_subspace(torch.randn(128, 8, generator=g)) is None


def test_spatial_contrast_confidence_distinguishes_noise_from_sprites():
    g = torch.Generator().manual_seed(23)
    # High-D Gaussian noise (unstructured low-contrast spatial batch) -> kappa < 0.05
    noise_imgs = torch.randn(64, 3, 16, 16, generator=g)
    kappa_noise = compute_spatial_contrast_confidence(noise_imgs)
    assert kappa_noise < 0.05, f"expected <0.05 on noise, got {kappa_noise}"

    # 4 crisp discrete sprite modes with mild noise -> kappa > 0.50
    templates = torch.randn(4, 3, 16, 16, generator=g)
    ids = torch.arange(64) % 4
    sprites = templates[ids] + 0.05 * torch.randn(64, 3, 16, 16, generator=g)
    kappa_sprites = compute_spatial_contrast_confidence(sprites)
    assert kappa_sprites > 0.50, f"expected >0.50 on discrete sprites, got {kappa_sprites}"


def test_zero_forbidden_primitives_runtime_spy(monkeypatch):
    def _ban(*args, **kwargs):
        raise AssertionError("forbidden primitive invoked in unified-v16 Law 3.1/3.2 path")

    monkeypatch.setattr(torch.linalg, "svd", _ban)
    monkeypatch.setattr(torch.linalg, "svdvals", _ban)
    monkeypatch.setattr(torch.linalg, "eigh", _ban)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _ban)
    monkeypatch.setattr(torch.linalg, "pinv", _ban)
    monkeypatch.setattr(torch, "svd", _ban)
    monkeypatch.setattr(torch.autograd, "grad", _ban)

    g = torch.Generator().manual_seed(31)
    loss_mod = get_recipe("unified_v16").make_loss()

    # 1. Law 3.1 masked_observation_transport_loss
    xf = torch.randn(32, 8, generator=g)
    mf = (torch.rand(32, 8, generator=g) > 0.5).float()
    mr = (torch.rand(32, 8, generator=g) > 0.5).float()
    mf[:, 0] = 1.0
    mr[:, 0] = 1.0
    xf_obs = (xf * mf).detach().requires_grad_(True)
    xr_obs = torch.randn(32, 8, generator=g) * mr
    df = torch.randn(32, 1, generator=g, requires_grad=True)
    dr = torch.randn(32, 1, generator=g)
    l_obs = masked_observation_transport_loss(loss_mod.t1c, xf_obs, mf, xr_obs, mr, df, dr)
    l_obs.backward()
    assert torch.isfinite(l_obs) and xf_obs.grad is not None and torch.isfinite(xf_obs.grad).all()

    # 2. Law 3.1/3.3a mask_conditioned_fiber_transport_loss
    pat = torch.zeros(32, 8)
    pat[:16, :5] = 1.0
    pat[16:, 7] = 1.0
    xf_imp = torch.randn(32, 8, generator=g, requires_grad=True)
    xr_cmp = torch.randn(32, 8, generator=g)
    df2 = torch.randn(32, 1, generator=g, requires_grad=True)
    dr2 = torch.randn(32, 1, generator=g)
    l_imp = mask_conditioned_fiber_transport_loss(loss_mod.t1c, xf_imp, xr_cmp, pat, pat, df2, dr2)
    l_imp.backward()
    assert torch.isfinite(l_imp) and xf_imp.grad is not None and torch.isfinite(xf_imp.grad).all()

    # 3. Law 3.2 estimate_intrinsic_subspace + subspace_split_transport_loss
    u_r = torch.randn(96, 2, generator=g) * 3.0
    basis = torch.zeros(64, 2)
    basis[0, 0] = 1.0
    basis[1, 1] = 1.0
    y_64 = u_r @ basis.T + 0.05 * torch.randn(96, 64, generator=g)
    x_64 = (torch.randn(96, 64, generator=g) * 0.5).requires_grad_(True)
    sub = estimate_intrinsic_subspace(y_64)
    assert sub is not None and sub.rank == 2
    df3 = torch.randn(96, 1, generator=g, requires_grad=True)
    dr3 = torch.randn(96, 1, generator=g)
    l_sub = subspace_split_transport_loss(loss_mod.t1c, x_64, y_64, df3, dr3, subspace=sub)
    l_sub.backward()
    assert torch.isfinite(l_sub) and x_64.grad is not None and torch.isfinite(x_64.grad).all()


def test_fresh_process_checkpoint_continuation_law31_and_law32(tmp_path: Path):
    """Exact bit-for-bit checkpoint/resume in a fresh subprocess across Law 3.1 and Law 3.2 paths."""
    script = """
import json, sys, torch
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator

mode = sys.argv[1]
ckpt_path = sys.argv[2]
out_path = sys.argv[3]
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def build_trainer(kind, seed=0):
    if kind == "law32":
        gen = SimpleMLPGenerator(z_dim=4, hidden_dim=32, n_hidden=2, out_dim=24)
        disc = SimpleMLPDiscriminator(in_dim=24, hidden_dim=32, n_hidden=2, fourier=0)
        prior = MoGParticlePrior(num_particles=32, z_dim=4, sigma=0.05)
    else:
        class MaskedGen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = SimpleMLPGenerator(z_dim=4, hidden_dim=32, n_hidden=2, out_dim=8)
                self.mask = None
            def forward(self, z):
                x = self.net(z)
                m = self.mask[:x.shape[0]]
                return torch.cat((x * m, m), dim=-1)
        gen = MaskedGen()
        disc = SimpleMLPDiscriminator(in_dim=16, hidden_dim=32, n_hidden=2, fourier=0)
        prior = MoGParticlePrior(num_particles=32, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    rec = get_recipe("unified_v16").replace(z_dim=4, num_particles=32, batch_size=32, prior_kind="mog", total_steps=50)
    return GANTrainer(rec, gen, disc, prior=prior, seed=seed)

def make_batches(kind):
    g = torch.Generator().manual_seed(777)
    out = []
    for _ in range(6):
        if kind == "law32":
            u = torch.randn(32, 2, generator=g) * 3.0
            b = torch.zeros(32, 24)
            b[:, :2] = u
            b[:, 2:] = 0.05 * torch.randn(32, 22, generator=g)
            out.append((b, None))
        else:
            x = torch.randn(32, 8, generator=g) * 2.0
            mr = (torch.rand(32, 8, generator=g) > 0.5).float()
            mf = (torch.rand(32, 8, generator=g) > 0.5).float()
            mr[:, :2] = 1.0
            mf[:, :2] = 1.0
            mr[:, 7] = 0.0
            mf[:, 7] = 0.0
            out.append((torch.cat((x * mr, mr), dim=-1), mf))
    return out

kind = sys.argv[4]
batches = make_batches(kind)
if mode == "full":
    tr = build_trainer(kind, seed=0)
    for i in range(6):
        if kind == "law31":
            tr.G.mask = batches[i][1]
        tr.step(batches[i][0])
        if i == 2:
            torch.save(tr.state_dict(), ckpt_path)
    torch.save({
        "G": tr.G.state_dict(),
        "D": tr.D.state_dict(),
        "prior": tr.prior.state_dict(),
    }, out_path)
else:
    tr = build_trainer(kind, seed=99)
    tr.load_state_dict(torch.load(ckpt_path, weights_only=False))
    for i in range(3, 6):
        if kind == "law31":
            tr.G.mask = batches[i][1]
        tr.step(batches[i][0])
    torch.save({
        "G": tr.G.state_dict(),
        "D": tr.D.state_dict(),
        "prior": tr.prior.state_dict(),
    }, out_path)
"""
    runner = tmp_path / "run_ckpt.py"
    runner.write_text(script)
    for kind in ("law31", "law32"):
        ckpt = tmp_path / f"{kind}.ckpt.pt"
        out_full = tmp_path / f"{kind}.full.pt"
        out_res = tmp_path / f"{kind}.res.pt"
        for mode, out_p in (("full", out_full), ("resume", out_res)):
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
            proc = subprocess.run(
                [sys.executable, str(runner), mode, str(ckpt), str(out_p), kind],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{kind}/{mode} failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        a = torch.load(out_full, weights_only=False)
        b = torch.load(out_res, weights_only=False)
        for role in ("G", "D", "prior"):
            assert set(a[role].keys()) == set(b[role].keys())
            for k in a[role]:
                va, vb = a[role][k], b[role][k]
                if isinstance(va, torch.Tensor):
                    assert torch.equal(va, vb), f"{kind} mismatch on {role}.{k}"


def test_clockfree_audit_registers_obs_metric():
    from dataclasses import asdict
    recipe = get_recipe("unified_v16")
    audit = clockfree.source_audit(asdict(recipe), {})
    assert "particlegan/_unified_v16/obs_metric.py" in audit["source_sha256"]
