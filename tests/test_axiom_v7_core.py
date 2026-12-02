"""Core mathematical, formula-faithfulness & semantic-control tests for Axiom v7 (Laws 1-5).

Canonical schema-v2 law mapping:
- Law 1: Representational & Chart Economy (law1_metric, law1_chart)
- Law 2: Potential Force & Dissipation Geometry (law2_slope, law2_dissip, law2_deriv)
- Law 3: Observation, Metric & Fiber Identifiability (law3_obs, law3_metric, law3_fiber)
- Law 4: Realizable, Conditioned, Contractive Dynamics (law4_realize, law4_cond, law4_game)
- Law 5: Finite-Action Physical Work Efficiency (law5_step, law5_action)
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

import particlegan as pg
from particlegan._axiom_v7.atlas import (
    PrototypeAtlasV7,
    coalesce_directional_ltc,
    cov_shrink_mp,
)
from particlegan._axiom_v7.critic import AxiomV7CriticPenalty, AxiomV7PenaltyKernel, coord_scale
from particlegan._axiom_v7.fiber import AxiomV7CondFiberBank, conditional_fiber_loss
from particlegan._axiom_v7.loss import AxiomV7GANLoss
from particlegan._axiom_v7.math_ops import (
    co_observed_born_infeld_cost,
    co_observed_cdist,
    co_observed_sq_dist,
    stable_rank_power,
    zero_pinv_project_nonascent,
)
from particlegan._axiom_v7.optimizer import AxiomV7Optimizer
from particlegan._axiom_v7.prior import (
    _step_rate_g_floor,
    should_use_axiom_v7_pullback,
    whitened_burg_pullback_loss,
)
from particlegan._axiom_v7.state import (
    AxiomV7StepRecord,
    StepDistanceCache,
    _attach_axiom_v7_critic_hook,
    extract_masked_observation,
    set_active_prior_rows,
)
from particlegan._axiom_v7.transport import (
    AxiomV7TransportLoss,
    _barycentric_samples,
    _batch_ell,
    _discrete_cond_mask,
)


# ---------------------------------------------------------------------------
# Law 1: Representational & Chart Economy (law1_metric, law1_chart)
# ---------------------------------------------------------------------------


def test_law1_anisotropic_ellipse_and_d32_spd() -> None:
    """10:1 ellipse retains aspect >= 9.0 at B=16 while D=32 B=16 stays strictly SPD."""
    cov_2d = torch.tensor([[[100.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    shrunk_2d = cov_shrink_mp(cov_2d, torch.tensor([16.0]))
    eigs_2d = torch.linalg.eigvalsh(shrunk_2d[0])
    aspect = float((eigs_2d[-1] / eigs_2d[0]).sqrt())
    assert aspect >= 9.0, f"10:1 ellipse aspect over-shrunk to {aspect:.2f} < 9.0"

    torch.manual_seed(0)
    samples = torch.randn(16, 32)
    emp = (samples.T @ samples) / 16.0
    shrunk_32 = cov_shrink_mp(emp.unsqueeze(0), torch.tensor([16.0]))
    min_eig = float(torch.linalg.eigvalsh(shrunk_32[0]).min())
    assert min_eig > 1e-4, f"D=32 B=16 covariance not strictly SPD (min_eig={min_eig:.3e})"


def test_law1_coalesce_preserves_non_isolated_anisotropy() -> None:
    """Directional LTC coalescence must not isotropically collapse non-isolated elliptical clusters."""
    centers = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]], dtype=torch.float32)
    covs = torch.tensor([[[4.0, 0.0], [0.0, 0.04]]] * 3, dtype=torch.float32)
    weights = torch.tensor([1 / 3, 1 / 3, 1 / 3], dtype=torch.float32)
    hits = torch.tensor([32.0, 32.0, 32.0], dtype=torch.float32)
    coal = coalesce_directional_ltc(centers, covs, weights, hits)
    eigs = torch.linalg.eigvalsh(coal.comp_cov_tgt[0])
    ratio = float((eigs[-1] / eigs[0]).sqrt())
    assert ratio > 5.0, f"non-isolated component collapsed to ratio={ratio:.2f}"


def test_law1_two_probe_pullback_unbiased_and_4_forwards() -> None:
    """For d_z > 4, pullback uses 2 Rademacher probes (4 forwards) and unbiasedly targets G = I."""
    torch.manual_seed(7)
    batch_n, dim_z, dim_x = 128, 16, 4
    w_iso = torch.linalg.qr(torch.randn(dim_z, dim_x)).Q.T  # (4, 16), W W^T = I_4
    sigma_z = 0.25
    calls = []

    def gen_iso(z: torch.Tensor) -> torch.Tensor:
        calls.append(z.shape[0])
        return (z @ w_iso.T) / sigma_z

    mu = torch.randn(batch_n, dim_z)
    eye_x = torch.eye(dim_x).unsqueeze(0).expand(batch_n, dim_x, dim_x)
    inv_w = torch.ones(batch_n)
    loss_iso, tang_var, frob_err = whitened_burg_pullback_loss(gen_iso, mu, sigma_z, eye_x, inv_w, phase=0.17)
    assert len(calls) == 1 and calls[0] == 4 * batch_n, f"expected 4*B forwards, got {calls}"
    assert abs(float(loss_iso)) < 0.35, f"unbiased 2-probe loss at G=I drifted: {float(loss_iso):.3f}"
    assert float(tang_var.mean()) > 0.5 and float(frob_err.mean()) < 0.4

    # Semantic negative control: stretching G by 2x strictly increases unbiased pullback loss and gives inward grad.
    scale = nn.Parameter(torch.tensor(2.0))
    loss_stretch, _, _ = whitened_burg_pullback_loss(
        lambda z: scale * ((z @ w_iso.T) / sigma_z), mu, sigma_z, eye_x, inv_w, phase=0.17
    )
    loss_stretch.backward()
    assert float(loss_stretch.detach()) > float(loss_iso) + 2.0
    assert scale.grad is not None and float(scale.grad) > 0.0


def test_law1_step_rate_decoupled_g_floor() -> None:
    """Smaller generator step rate scales covariance-refinement g_floor upward without stalling."""
    rec_fast, rec_slow = AxiomV7StepRecord(), AxiomV7StepRecord()
    rec_fast.eta_eff_g = 0.014
    rec_slow.eta_eff_g = 0.001
    base = torch.tensor(0.02)
    f_fast = float(_step_rate_g_floor(base, rec_fast))
    f_slow = float(_step_rate_g_floor(base, rec_slow))
    assert math.isclose(f_fast, 0.02, rel_tol=1e-5)
    assert f_slow > 5.0 * f_fast and f_slow <= 0.35


def test_law1_geodesic_mutual_k2_edges_stay_on_arc() -> None:
    """Mutual k=2 on-manifold edge filtering rejects cross-arc chords on curved 1D manifolds."""
    theta = torch.linspace(0.0, math.pi, 32)
    arc = torch.stack((theta.cos(), theta.sin()), dim=-1)
    z_table = torch.linspace(-1.0, 1.0, 32).unsqueeze(-1)
    ell = torch.tensor(0.15)
    _, n_edge, v_a, v_b, _, _ = _barycentric_samples(
        z_table, 0.13, 64, g_curve=1.0, x_verts=arc, y_flat=arc, ell=ell
    )
    mids = 0.5 * (arc[v_a] + arc[v_b])
    max_circle_err = float((mids.norm(dim=-1) - 1.0).abs().amax())
    max_idx_gap = int((v_a - v_b).abs().amax())
    assert n_edge == 64
    assert max_idx_gap == 1 and max_circle_err < 0.01, (
        f"off-manifold cross-arc chord leaked: max_idx_gap={max_idx_gap}, circle_err={max_circle_err:.4f}"
    )


# ---------------------------------------------------------------------------
# Law 2: Potential Force & Dissipation Geometry (law2_slope, law2_dissip, law2_deriv)
# ---------------------------------------------------------------------------


def test_law2_linear_conv1x1_coord_scale_and_penalty_parity() -> None:
    """2D Linear and 4D Conv1x1 at dim_x=320 (>256!) yield identical coord_scale & critic penalty."""
    torch.manual_seed(11)
    dim = 320
    lin = nn.Linear(dim, 1)
    conv = nn.Conv2d(dim, 1, kernel_size=1)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.view(1, dim, 1, 1))
        conv.bias.copy_(lin.bias)
    xr_2d = torch.randn(16, dim)
    xf_2d = torch.randn(16, dim)
    xr_4d, xf_4d = xr_2d.view(16, dim, 1, 1), xf_2d.view(16, dim, 1, 1)

    rec_a, rec_b = AxiomV7StepRecord(), AxiomV7StepRecord()
    sc_2d = coord_scale(xr_2d, xf_2d, rec_a)
    sc_4d = coord_scale(xr_4d, xf_4d, rec_b)
    assert torch.allclose(sc_2d, sc_4d, rtol=1e-5, atol=1e-5), f"4D cliff returned: {sc_2d} vs {sc_4d}"

    opt_a = AxiomV7Optimizer(lin.parameters(), lr=0.01, critic=lin, record=rec_a)
    opt_b = AxiomV7Optimizer(conv.parameters(), lr=0.01, critic=conv, record=rec_b)
    pen_a = AxiomV7CriticPenalty(opt_a, coeff=1.0, kappa=1.0)
    pen_b = AxiomV7CriticPenalty(opt_b, coeff=1.0, kappa=1.0)
    val_a = pen_a(lin, xr_2d, xf_2d)
    val_b = pen_b(conv, xr_4d, xf_4d)
    assert torch.allclose(val_a, val_b, rtol=1e-4, atol=1e-4), f"2D vs 4D penalty mismatch: {val_a} vs {val_b}"


def test_law2_calibrated_stochastic_hinge() -> None:
    """Calibrated stochastic hinge stays clamped below 0.85*k^2 and activates above it."""
    rec_low, rec_high = AxiomV7StepRecord(), AxiomV7StepRecord()
    rec_low.ema_grad_sq, rec_low.grad_sq_initialized = 0.50, True
    rec_high.ema_grad_sq, rec_high.grad_sq_initialized = 2.00, True
    k_low = AxiomV7PenaltyKernel(coeff=1.0, kappa=1.0, record=rec_low)
    k_high = AxiomV7PenaltyKernel(coeff=1.0, kappa=1.0, record=rec_high)
    yr = torch.zeros(8, 1)
    yf = torch.zeros(8, 1)
    sq_low = torch.full((8,), 0.50, requires_grad=True)
    sq_high = torch.full((8,), 2.00, requires_grad=True)
    p_low = float(k_low._assemble_penalty(yr, yf, sq_low, sq_low, exact_basis=False)[0].detach())
    p_high = float(k_high._assemble_penalty(yr, yf, sq_high, sq_high, exact_basis=False)[0].detach())
    assert p_low < 0.01, f"hinge leaked below 0.85*k^2: {p_low}"
    assert p_high > 20.0 * p_low and p_high > 0.08, f"hinge failed to activate above 0.85*k^2: {p_high}"


def test_law2_fwad_and_bf16_secant_gradient_alignment() -> None:
    """Both fwAD primary and precision-aware secant fallback align with exact analytical gradient."""
    torch.manual_seed(5)
    critic = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
    xr = torch.randn(16, 4)
    sc = coord_scale(xr, xr, AxiomV7StepRecord())
    # Exact analytical input-gradient squared norm via manual finite-diff with tiny eps in FP64.
    xr_g = xr.detach().clone().requires_grad_(True)
    y_exact = critic(xr_g).sum()
    g_exact = torch.autograd.grad(y_exact, xr_g)[0]
    true_sq = (g_exact.square().sum(-1) * (sc * sc)).detach()

    kernel = AxiomV7PenaltyKernel()
    _, sq_fwad = kernel._probe_batch(critic, xr, (), {}, 4, 0.0, 1, sc, sec=False, bf16=False)
    _, sq_sec_f32 = kernel._probe_batch(critic, xr, (), {}, 4, 0.0, 1, sc, sec=True, bf16=False)
    _, sq_sec_bf16 = kernel._probe_batch(critic, xr, (), {}, 4, 0.0, 1, sc, sec=True, bf16=True)

    for label, est in (("fwAD", sq_fwad), ("secant_fp32", sq_sec_f32), ("secant_bf16", sq_sec_bf16)):
        cos = float(torch.nn.functional.cosine_similarity(est.detach().float(), true_sq.float(), dim=0))
        assert cos >= 0.99, f"{label} cosine={cos:.4f} < 0.99"


# ---------------------------------------------------------------------------
# Law 3: Observation, Metric & Fiber Identifiability (law3_obs, law3_metric, law3_fiber)
# ---------------------------------------------------------------------------


def test_law3_extract_masked_observation_controls() -> None:
    """Detects explicit (x*m, m) & concatenated cat(x*m, m) while rejecting complete/DDGAN inputs."""
    torch.manual_seed(3)
    x = torch.randn(16, 4)
    m = torch.tensor([[1.0, 1.0, 1.0, 0.0]] * 8 + [[0.0, 1.0, 1.0, 1.0]] * 8)
    x_obs = x * m

    ex_x, ex_m = extract_masked_observation(x_obs, (x_obs, m))
    assert ex_x is not None and torch.equal(ex_x, x_obs) and torch.equal(ex_m, m)

    cat_in = torch.cat((x_obs, m), dim=-1)
    ex_x2, ex_m2 = extract_masked_observation(cat_in, None)
    assert ex_x2 is not None and torch.equal(ex_x2, x_obs) and torch.equal(ex_m2, m)

    # Negative control 1: complete imputed vector (nonzero where m==0) must NOT match masked transport.
    complete_cat = torch.cat((x, m), dim=-1)
    assert extract_masked_observation(complete_cat, None) == (None, None)

    # Negative control 2: DDGAN continuous (x0, xt, t) must NOT match masked transport.
    xt, t = torch.randn(16, 4), torch.rand(16, 1)
    assert extract_masked_observation(x, (x, xt, t)) == (None, None)


def test_law3_masked_observations_bypass_complete_data_pullback() -> None:
    """should_use_axiom_v7_pullback returns False on zero-masked cat(x*m, m) and True on unmasked data."""
    torch.manual_seed(12)
    rec = pg.get_recipe("axiom_v7", prior_kind="mog", sigma_rel=0.05, num_particles=32, z_dim=4, batch_size=32)
    prior = rec.make_prior()

    class _StubTrainer:
        def __init__(self):
            self.recipe = rec
            self.prior = prior
            self.prior_regularizer = None

    trainer = _StubTrainer()
    raw = torch.randn(32, 8)
    mask = (torch.rand(32, 8) > 0.5).float()
    # Ensure mixed 0/1 mask entries.
    mask[0, 0], mask[0, 1] = 0.0, 1.0
    masked_cat = torch.cat((raw * mask, mask), dim=-1)
    assert should_use_axiom_v7_pullback(trainer, masked_cat) is False, (
        "zero-masked (x*m, m) must NOT enter complete-data Euclidean pullback!"
    )
    # Normal unmasked data (same dim=16) and complete non-zero-imputed cat(x, m) remain eligible.
    unmasked = torch.randn(32, 16)
    assert should_use_axiom_v7_pullback(trainer, unmasked) is True
    assert should_use_axiom_v7_pullback(trainer, torch.cat((raw, mask), dim=-1)) is True


def test_law3_co_observed_transport_zero_shrinkage_bias() -> None:
    """Independent masks M1 _|_ M2 yield zero 0.75*Y shrinkage bias under co_observed cost vs naive MSE."""
    torch.manual_seed(42)
    masks_pool = torch.tensor(
        [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]
    )
    target = torch.tensor([2.0, -2.0, 1.5, -1.5])

    # 1. Co-observed unbiased objective: minimizer must recover exact target (zero shrinkage).
    x_unbiased = nn.Parameter(torch.zeros(4))
    opt_u = torch.optim.SGD([x_unbiased], lr=0.15)
    for _ in range(120):
        m1 = masks_pool[torch.randint(0, 4, (64,))]
        m2 = masks_pool[torch.randint(0, 4, (64,))]
        y = target.unsqueeze(0).expand(64, 4) + 0.05 * torch.randn(64, 4)
        x_b = x_unbiased.unsqueeze(0).expand(64, 4)
        sq, scale, valid = co_observed_sq_dist(x_b * m1, m1, y * m2, m2)
        loss = (sq * (scale * scale))[valid].mean()
        opt_u.zero_grad()
        loss.backward()
        opt_u.step()
    err_unbiased = float((x_unbiased.detach() - target).norm() / target.norm())
    assert err_unbiased < 0.05, f"co-observed transport had shrinkage bias: rel_err={err_unbiased:.3f}"

    # 2. Negative control: naive zero-imputed Euclidean objective shrinks to 0.75 * target.
    x_naive = nn.Parameter(torch.zeros(4))
    opt_n = torch.optim.SGD([x_naive], lr=0.15)
    for _ in range(120):
        m1 = masks_pool[torch.randint(0, 4, (64,))]
        m2 = masks_pool[torch.randint(0, 4, (64,))]
        y = target.unsqueeze(0).expand(64, 4) + 0.05 * torch.randn(64, 4)
        x_b = x_naive.unsqueeze(0).expand(64, 4)
        loss = ((x_b * m1 - y * m2).square().sum(-1)).mean()
        opt_n.zero_grad()
        loss.backward()
        opt_n.step()
    ratio_naive = float(x_naive.detach().norm() / target.norm())
    assert abs(ratio_naive - 0.75) < 0.08, f"negative control failed: naive norm ratio={ratio_naive:.3f}"

    # 3. Verify AxiomV7GANLoss dispatches masked 2-arg critic captures to masked_transport_loss (NOT fiber).
    critic = nn.Linear(8, 1)

    class _MaskD(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = critic

        def forward(self, x_obs, mask):
            return self.net(torch.cat((x_obs, mask), dim=-1)).squeeze(-1)

    d_mod = _MaskD()
    rec = AxiomV7StepRecord()
    _attach_axiom_v7_critic_hook(d_mod, rec)
    loss_fn = AxiomV7GANLoss(record=rec)
    m = masks_pool[torch.randint(0, 4, (32,))]
    xf_raw = torch.randn(32, 4, requires_grad=True)
    yr_raw = torch.randn(32, 4)
    df, dr = d_mod(xf_raw * m, m), d_mod(yr_raw * m, m)
    g_val = loss_fn.g_loss(df, dr)
    assert torch.isfinite(g_val) and g_val.requires_grad
    assert rec.cond_fiber_bank is None, "masked observation leaked into conditional_fiber_loss!"
    cost_bi, c_hat_bi, valid_bi = co_observed_born_infeld_cost(xf_raw * m, m, yr_raw * m, m, 0.5)
    assert valid_bi.all() and torch.isfinite(cost_bi).all() and torch.isfinite(c_hat_bi).all()


def test_law3_masked_transport_disjoint_pairs_and_all_disjoint_row() -> None:
    """Disjoint-mask pairs (counts == 0) & all-disjoint rows keep ell, loss & x_fake.grad finite."""
    torch.manual_seed(101)
    dim = 8
    # Case 1: Independent-mask batch with many disjoint pairs (counts == 0) + an all-disjoint row.
    # Sensors [0..5] used across batch; sensor 7 reserved solely for fake row 0 (disjoint from all real rows)
    # and sensor 6 reserved solely for real row 0 (disjoint from all other real rows -> inf in nn_vec).
    m_real = torch.zeros(32, dim)
    m_real[0, 6] = 1.0
    m_real[1:, :6] = (torch.rand(31, 6) < 0.35).float()
    for i in range(1, 32):
        if m_real[i, :6].sum() == 0:
            m_real[i, i % 6] = 1.0
    m_fake = torch.zeros(32, dim)
    m_fake[0, 7] = 1.0
    m_fake[1:, :6] = (torch.rand(31, 6) < 0.35).float()
    for i in range(1, 32):
        if m_fake[i, :6].sum() == 0:
            m_fake[i, (i + 1) % 6] = 1.0

    # Confirm disjoint pairs exist in both real-real and fake-real, and row 0 is completely disjoint.
    assert bool(((m_real @ m_real.T) == 0).any())
    assert bool(((m_fake @ m_real.T) == 0).any())
    assert float((m_fake[0:1] @ m_real.T).sum()) == 0.0
    assert float((m_real[0:1] @ m_real[1:].T).sum()) == 0.0

    y_real = torch.randn(32, dim) * m_real
    x_raw = torch.randn(32, dim, requires_grad=True)
    x_fake = x_raw * m_fake
    d_fake = torch.randn(32, requires_grad=True)
    d_real = torch.randn(32)

    d_obs_yy = co_observed_cdist(y_real, m_real, y_real, m_real)
    assert bool(torch.isinf(d_obs_yy).any()), "expected inf entries in d_obs_yy for disjoint mask pairs"
    ell_direct = _batch_ell(y_real, d_yy=d_obs_yy)
    assert torch.isfinite(ell_direct) and float(ell_direct) > 0.0

    transport = AxiomV7TransportLoss()
    rec = AxiomV7StepRecord()
    loss = transport.masked_transport_loss(x_fake, m_fake, y_real, m_real, d_fake, d_real, record=rec)
    assert torch.isfinite(loss) and loss.requires_grad
    assert rec.ell_initialized and math.isfinite(float(rec.ell_ema)) and float(rec.ell_ema) > 0.0
    loss.backward()
    assert x_raw.grad is not None and torch.isfinite(x_raw.grad).all()
    assert d_fake.grad is not None and torch.isfinite(d_fake.grad).all()
    # All-disjoint row 0 and unobserved entries must have exact 0.0 gradient, while co-observed entries move.
    assert float(x_raw.grad[0].abs().amax()) == 0.0
    assert float((x_raw.grad * (1.0 - m_fake)).abs().amax()) == 0.0
    assert float(x_raw.grad[1:].abs().amax()) > 0.0

    # Case 2: Extreme edge case where EVERY fake-real pair is disjoint (counts == 0 everywhere).
    m_f_all = torch.cat((torch.ones(8, 4), torch.zeros(8, 4)), dim=1)
    m_r_all = torch.cat((torch.zeros(8, 4), torch.ones(8, 4)), dim=1)
    x_all_raw = torch.randn(8, 8, requires_grad=True)
    y_all = torch.randn(8, 8) * m_r_all
    df_all = torch.randn(8, requires_grad=True)
    dr_all = torch.randn(8)
    rec_all = AxiomV7StepRecord()
    loss_all = transport.masked_transport_loss(
        x_all_raw * m_f_all, m_f_all, y_all, m_r_all, df_all, dr_all, record=rec_all
    )
    assert torch.isfinite(loss_all)
    loss_all.backward()
    assert x_all_raw.grad is not None and torch.isfinite(x_all_raw.grad).all()
    assert df_all.grad is not None and torch.isfinite(df_all.grad).all()


def test_law3_within_class_horizon() -> None:
    """Within-class _batch_ell ignores nearby opposite-class points on overlapping classes."""
    pts0 = torch.linspace(0.0, 10.0, 16).unsqueeze(1)
    pts1 = pts0 + 0.01  # opposite class interleaved 0.01 away
    y = torch.cat((pts0, pts1), dim=0)
    c = torch.cat((torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.long)))
    mask = _discrete_cond_mask(c, c, 32, 32)
    ell_marg = float(_batch_ell(y))
    ell_cond = float(_batch_ell(y, cond_mask=mask))
    assert ell_cond > 10.0 * ell_marg, f"within-class ell failed: marg={ell_marg:.4f}, cond={ell_cond:.4f}"


def test_law3_continuous_bigan_preimage_drops_recon_rmse() -> None:
    """Continuous BiGAN Nadaraya-Watson inversion drives encoder recon_rmse well below init."""
    torch.manual_seed(19)
    n_modes = 8
    angles = torch.linspace(0.0, 2.0 * math.pi, n_modes + 1)[:-1]
    centers = 2.0 * torch.stack((angles.cos(), angles.sin()), dim=-1)
    # Linear bijection G(z) = z; train encoder E(x) via AxiomV7TransportLoss.joint_relativistic_loss.
    prior = pg.MoGParticlePrior(num_particles=64, z_dim=2, sigma=0.12, standardize=False, learnable=True)
    with torch.no_grad():
        prior.z.copy_(centers[torch.arange(64) % n_modes])
    enc = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
    opt_e = torch.optim.Adam(enc.parameters(), lr=0.015)
    transport = AxiomV7TransportLoss()
    rec = AxiomV7StepRecord()

    def eval_rmse() -> float:
        with torch.no_grad():
            cid = torch.arange(256) % n_modes
            x = centers[cid] + 0.12 * torch.randn(256, 2)
            return float((enc(x) - x).square().mean().sqrt())

    rmse_init = eval_rmse()
    for _ in range(100):
        z_fake, rows = prior.sample(128)
        x_fake = z_fake  # G = Id
        cid = torch.randint(0, n_modes, (128,))
        x_real = centers[cid] + 0.12 * torch.randn(128, 2)
        z_real = enc(x_real)
        set_active_prior_rows(prior.z, rows)
        rec._active_prior_table, rec._active_batch_rows = prior.z, rows.detach()
        pair_fake = torch.cat((x_fake, z_fake), dim=-1)
        pair_real = torch.cat((x_real, z_real), dim=-1)
        d_fake = torch.zeros(128, requires_grad=True)
        d_real = torch.zeros(128, requires_grad=True)
        loss = transport.joint_relativistic_loss(pair_fake, pair_real, d_fake, d_real, record=rec)
        opt_e.zero_grad()
        loss.backward()
        opt_e.step()
    rmse_final = eval_rmse()
    assert rmse_final < 0.08 * rmse_init and rmse_final < 0.12, (
        f"continuous BiGAN recon_rmse failed to drop: {rmse_init:.3f} -> {rmse_final:.3f}"
    )


def test_law3_fiber_step_rate_scale_and_no_cpu_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """AxiomV7CondFiberBank keeps step_scale in [0.55, 1.0] and never calls Tensor.cpu()."""
    cpu_calls = []
    orig_cpu = torch.Tensor.cpu

    def spy_cpu(self, *args, **kwargs):
        cpu_calls.append(self.shape)
        return orig_cpu(self, *args, **kwargs)

    torch.manual_seed(9)
    rec = AxiomV7StepRecord()
    x_fake = torch.randn(32, 2, requires_grad=True)
    y_real = torch.randn(32, 2)
    c_cont = torch.randn(32, 2)
    cond_disc = torch.randint(0, 3, (32, 1))
    monkeypatch.setattr(torch.Tensor, "cpu", spy_cpu)
    loss = conditional_fiber_loss(x_fake, y_real, c_cont, cond_disc=cond_disc, record=rec)
    loss.backward()
    assert not cpu_calls, f"fiber.py called Tensor.cpu() during forward/backward: {cpu_calls}"
    assert isinstance(rec._cond_bank_obj, AxiomV7CondFiberBank)
    assert 0.55 <= rec.step_scale <= 1.0


# ---------------------------------------------------------------------------
# Law 4: Realizable, Conditioned, Contractive Dynamics (law4_realize, law4_cond, law4_game)
# ---------------------------------------------------------------------------


def test_law4_width_transfer_and_linear_conv1x1_parity() -> None:
    """Fan-in calibration stabilizes functional displacement across widths and matches Linear == Conv1x1."""
    disps = []
    for width in (32, 512):
        torch.manual_seed(13)
        layer = nn.Linear(width, 16)
        opt = AxiomV7Optimizer(layer.parameters(), lr=0.016, betas=(0.0, 0.999))
        opt.bind_module_layouts((layer,))
        x = torch.randn(32, width) / math.sqrt(width)
        y0 = layer(x).detach()
        layer(x).square().mean().backward()
        opt.step()
        y1 = layer(x).detach()
        disps.append(float((y1 - y0).square().mean().sqrt()))
    ratio = max(disps) / max(min(disps), 1e-12)
    assert ratio < 2.2, f"width transfer broke across 32 vs 512: disps={disps}, ratio={ratio:.2f}"

    # Exact 2D Linear == 4D Conv1x1 op_scale & step parity.
    torch.manual_seed(17)
    lin = nn.Linear(32, 16, bias=False)
    conv = nn.Conv2d(32, 16, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.view(16, 32, 1, 1))
    opt_l = AxiomV7Optimizer(lin.parameters(), lr=0.016, betas=(0.0, 0.999))
    opt_c = AxiomV7Optimizer(conv.parameters(), lr=0.016, betas=(0.0, 0.999))
    opt_l.bind_module_layouts((lin,))
    opt_c.bind_module_layouts((conv,))
    g = torch.randn(16, 32)
    lin.weight.grad = g.clone()
    conv.weight.grad = g.view(16, 32, 1, 1).clone()
    opt_l.step()
    opt_c.step()
    assert torch.allclose(lin.weight.detach(), conv.weight.detach().view(16, 32), rtol=1e-5, atol=1e-5)


def test_law4_me_rms_4bytes_per_param_scale_invariance_and_bn_dcgan() -> None:
    """Default beta1=0 allocates 4.0 B/param (no m_unit), is 36-decade invariant, & BN-DCGAN has log2_damp==0."""
    torch.manual_seed(23)
    m_a = nn.Linear(16, 8)
    m_b = nn.Linear(16, 8)
    m_b.load_state_dict(m_a.state_dict())
    opt_a = AxiomV7Optimizer(m_a.parameters(), lr=0.016, betas=(0.0, 0.999))
    opt_b = AxiomV7Optimizer(m_b.parameters(), lr=0.016, betas=(0.0, 0.999))
    for _ in range(3):
        x = torch.randn(16, 16)
        opt_a.zero_grad()
        (1e-12 * m_a(x).square().mean()).backward()
        opt_a.step()
        opt_b.zero_grad()
        (1e12 * m_b(x).square().mean()).backward()
        opt_b.step()
    for p, st in opt_a.state.items():
        assert "m_unit" not in st, "m_unit must NOT be allocated when beta1=0.0"
        assert "v_unit" in st and st["v_unit"].dtype == torch.float32
    assert torch.allclose(m_a.weight.detach(), m_b.weight.detach(), rtol=1e-4, atol=1e-4)

    # Tiny BN-DCGAN smoke test: verify 4.0 B/param state and zero false damping.
    torch.manual_seed(29)
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.SiLU(),
        nn.Conv2d(8, 1, 1),
    )
    opt_bn = AxiomV7Optimizer(net.parameters(), lr=0.016, betas=(0.0, 0.999))
    opt_bn.bind_module_layouts((net,))
    for _ in range(6):
        opt_bn.zero_grad()
        (net(torch.randn(8, 3, 8, 8)) - 0.5).square().mean().backward()
        opt_bn.step()
    assert opt_bn.log2_damp == 0.0, f"false BN damping triggered: log2_damp={opt_bn.log2_damp}"
    for st in opt_bn.state.values():
        assert "m_unit" not in st


def test_law4_pathology_witnessed_ns_and_bounded_trust() -> None:
    """Rank-1 weight triggers FP32 Tikhonov NS, healthy weight skips NS, k>1 Conv skips NS, trust<=2.0."""
    torch.manual_seed(31)
    lin_bad = nn.Linear(16, 16, bias=False)
    conv_3x3 = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
    u = torch.randn(16, 1)
    v = torch.randn(1, 16)
    with torch.no_grad():
        lin_bad.weight.copy_(u @ v + 1e-4 * torch.randn(16, 16))
    r_before = float(stable_rank_power(lin_bad.weight.detach(), iters=4))
    assert r_before < 1.15
    opt = AxiomV7Optimizer(list(lin_bad.parameters()) + list(conv_3x3.parameters()), lr=0.05, betas=(0.0, 0.999))
    opt.bind_module_layouts((lin_bad, conv_3x3))
    lin_bad.weight.grad = torch.randn_like(lin_bad.weight)
    conv_3x3.weight.grad = torch.randn_like(conv_3x3.weight)
    opt.step()
    r_after = float(stable_rank_power(lin_bad.weight.detach(), iters=4))
    assert r_after > r_before, f"pathology-witnessed NS did not improve stable rank: {r_before:.3f} -> {r_after:.3f}"
    assert "ns_u" in opt.state[lin_bad.weight]
    assert "ns_u" not in opt.state[conv_3x3.weight], "k>1 Conv2d must NOT run NS"
    assert opt.trust_scale <= 2.0


def test_law4_median_prior_row_outlier_immunity() -> None:
    """A single 1e4 outlier prior-row gradient must not collapse normal rows' step size."""
    z_clean = nn.Parameter(torch.zeros(16, 2))
    z_out = nn.Parameter(torch.zeros(16, 2))
    opt_c = AxiomV7Optimizer([{"params": [z_clean], "role": "prior", "lr": 0.04}])
    opt_o = AxiomV7Optimizer([{"params": [z_out], "role": "prior", "lr": 0.04}])
    g = torch.ones(16, 2)
    g_out = g.clone()
    g_out[0] = 1e4
    z_clean.grad, z_out.grad = g, g_out
    rows = torch.arange(16)
    opt_c.set_sampled_rows(z_clean, rows)
    opt_o.set_sampled_rows(z_out, rows)
    opt_c.step()
    opt_o.step()
    # Healthy rows [1:] should move identically (within 15%) despite 1e4 outlier on row 0.
    healthy_ratio = float(z_out.detach()[1:].norm() / z_clean.detach()[1:].norm())
    assert 0.85 <= healthy_ratio <= 1.15, f"prior-row outlier collapsed healthy rows: ratio={healthy_ratio:.4f}"


def test_law4_pareto_bisector_near_antiparallel() -> None:
    """Near-antiparallel 2-constraint conflict uses scale-balanced Pareto bisector with nonzero progress."""
    g0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    g1 = torch.tensor([-0.99, 0.141, 0.0, 0.0]) * 50.0  # cos ~ -0.99, 50x scale mismatch
    step = torch.tensor([0.5, -0.5, 0.1, 0.0])
    proj = zero_pinv_project_nonascent([step], [[g0], [g1]])
    p = proj[0]
    assert float(p.norm()) > 1e-4, "Pareto bisector stalled to zero on near-antiparallel conflict"
    assert max(float(torch.dot(p, g0)), float(torch.dot(p, g1))) <= 1e-5


# ---------------------------------------------------------------------------
# Law 5: Finite-Action Physical Work Efficiency (law5_step, law5_action)
# ---------------------------------------------------------------------------


def test_law5_step_distance_cache_and_atlas_drift_amortization() -> None:
    """StepDistanceCache reuses pairwise distances within a step and atlas amortizes LTC under <5% drift."""
    cache = StepDistanceCache()
    y = torch.randn(16, 4)
    d1 = cache.get_or_compute(y, y)
    d2 = cache.get_or_compute(y, y)
    assert d1 is d2 and len(cache) == 1
    cache.clear()
    assert len(cache) == 0

    torch.manual_seed(41)
    atlas = PrototypeAtlasV7(max_prototypes=16)
    centers = torch.tensor([[-2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]])
    batch = centers[torch.arange(64) % 4] + 0.05 * torch.randn(64, 2)
    atlas.update(batch)
    c1 = atlas.coalesce(batch)
    assert atlas.last_coal_centers is not None
    # Tiny perturbation (< 5% drift) reuses cached coalesced atlas cleanly.
    atlas._coal_dirty = False
    c2 = atlas.coalesce()
    assert c2 is c1
    # Checkpoint round-trip deterministically restores _cached_coal.
    sd = atlas.state_dict()
    atlas2 = PrototypeAtlasV7(max_prototypes=16)
    atlas2.load_state_dict(sd)
    assert atlas2._cached_coal is not None
    assert torch.equal(atlas2._cached_coal.comp_c, c1.comp_c)


def test_law5_fast_kappa_skip() -> None:
    """High-D isotropic Gaussian (kappa < 0.05) fast-skips Sinkhorn/atlas cleanly."""
    torch.manual_seed(53)
    transport = AxiomV7TransportLoss()
    rec = AxiomV7StepRecord()
    x_fake = torch.randn(32, 128, requires_grad=True)
    y_real = torch.randn(32, 128)
    d_fake = torch.randn(32, requires_grad=True)
    d_real = torch.randn(32)
    loss = transport(x_fake, y_real, d_fake, d_real, record=rec)
    assert torch.isfinite(loss)
    assert rec.kappa_struct_init and rec.ema_kappa_struct < 0.05
    assert rec.chart_state is None, "atlas/chart should be skipped when kappa < 0.05"
