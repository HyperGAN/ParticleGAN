"""Unit, invariance, negative-control, and checkpoint-continuation tests for unified_v17 Law 2.

Covers:
- Law 2.1 Exact BCE Half-Curvature-Thresholded Logit Gauge Anchor:
  * Causal ``1 + (0.25 / 0.03) * tanh^2(relu(|ema_margin| - Delta_half) / 4)`` with analytical
    ``Delta_half = 4 * ln(1 + sqrt(2))`` (``sech^2(Delta/4) = 1/2``) uniformly across vector and
    spatial critics, exact ``gamma_gauge * mean_logit^2`` for ``|ema_margin| <= Delta_half`` or
    uninitialized margin, exact symmetry in ``+-ema_margin``, bounded saturation cap ``1 + 0.25/0.03``,
    and ``gamma_gauge=0.0`` negative control.
  * Exact zero gauge gradient at ``mean_logit == 0.0`` even under saturated ``|ema_margin| = 8.0``,
    preserving unbiased mixed-AD RoR cosine alignment.
  * 24-decade coordinate scale equivariance (``1e-8..1e+8``) of logit gauge, ``ema_margin``, and
    amax-factored central-secant step size.
- Law 2.3 Causal Margin-Coupled Zero-Jensen Anticipatory C^1 Hill-Cap & Element-Budgeted Probes:
  * Exact RoR parameter-gradient cosine (``>= 0.94``) on GroupNorm + SDPA ViT critics (16x16 & 32x32)
    across ``||grad_x D|| in {0.2, 0.5, 0.8, 1.0, 1.5, 3.0}`` with zero ``autograd.grad``.
  * Strict deadzone below ``0.85 * kappa`` for ``|ema_margin| <= 1.50``, smooth causal contraction
    ``k_eff = kappa / (1 + 0.40 * relu(|ema_margin| - 1.50))`` above ``1.50``, and strict causality
    (current batch ``s_batch`` never feeds back into ``lam_eff``).
  * Element-budgeted orthogonal probe schedule (``dim <= 1024 -> 8``, ``3x32x32 B=4 -> 8``,
    ``B=32 -> 4``, ``B=256 -> 2``, ``dim > 8192 -> 1``).
- Law 2.2 / D-09 Dimension-independent image dissipation floor across 16x16 & 256x256 + negative control.
- Zero forbidden primitives runtime spy (``autograd.grad``, ``svd``, ``svdvals``, ``eigh``, ``eigvalsh``,
  ``pinv``) across MLP, GN, LN, BN, high-res interleaved BN, EmulatedLinear, and SDPA/MHA/Transformer/Softmax
  critics in both FP32 and BF16.
- Strict checkpoint validation, fresh-object and fresh-subprocess bit-exact continuation across active
  ``ema_grad_sq`` and saturated ``ema_margin`` boundaries (both GN-Conv2d and SDPA-ViT critics), and
  clock-free horizon invariance.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior
from particlegan._unified_v17.critic import UnifiedV17StepRecord
from particlegan._unified_v17.penalty import _secant_step_size
from particlegan.low_precision import emulate_linear_training_


class _LinearImgCritic(nn.Module):
    def __init__(self, shape: tuple[int, int, int] = (3, 16, 16), norm_val: float = 0.80) -> None:
        super().__init__()
        d = shape[0] * shape[1] * shape[2]
        u = torch.randn(d, generator=torch.Generator().manual_seed(777))
        self.w = nn.Parameter(u / u.norm() * float(norm_val))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1) @ self.w


class _PureConvDCGAN128Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 4, stride=4, padding=0),
            nn.LeakyReLU(0.2),
            nn.Conv2d(8, 16, 4, stride=4, padding=0),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 1, 8, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1).squeeze(-1)


class _BNDCGAN128Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 4, stride=4, padding=0)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, 4, stride=4, padding=0)
        self.bn2 = nn.BatchNorm2d(16)
        self.head = nn.Conv2d(16, 1, 8, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.bn1(self.conv1(x)), 0.2)
        h = F.leaky_relu(self.bn2(self.conv2(h)), 0.2)
        return self.head(h).flatten(1).squeeze(-1)


class _GroupNormSDPACritic(nn.Module):
    def __init__(self, img_size: int = 16, patch: int = 4, d_model: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, d_model, patch, stride=patch)
        self.gn = nn.GroupNorm(4, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gn(F.silu(self.stem(x))).flatten(2).transpose(1, 2)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q, k, v)
        h = h + self.proj(attn)
        return self.head(h.mean(dim=1)).squeeze(-1)


def _make_opt_pair(g_mod: nn.Module, d_mod: nn.Module, *, batch_size: int = 16, z_dim: int = 4):
    rec = get_recipe("unified_v17", num_particles=32, z_dim=z_dim, batch_size=batch_size)
    prior = rec.make_prior()
    opt_g, opt_d = rec.make_optimizers(g_mod, d_mod, prior)
    return rec, prior, opt_g, opt_d


def _exact_ror_param_grad(disc: nn.Module, xr: torch.Tensor, xf: torch.Tensor) -> torch.Tensor:
    """Test-only oracle computing exact RoR parameter gradient using PyTorch math SDPA."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    d_ref = copy.deepcopy(disc)
    d_ref.eval()
    d_ref.zero_grad(set_to_none=True)
    with sdpa_kernel(SDPBackend.MATH):
        xr_g = xr.detach().clone().requires_grad_(True)
        xf_g = xf.detach().clone().requires_grad_(True)
        dr = d_ref(xr_g)
        df = d_ref(xf_g)
        gr = torch.autograd.grad(dr.sum(), xr_g, create_graph=True)[0]
        gf = torch.autograd.grad(df.sum(), xf_g, create_graph=True)[0]
        ror = 0.5 * (gr.flatten(1).square().sum(dim=1).mean() + gf.flatten(1).square().sum(dim=1).mean())
        ror.backward()
    return torch.cat(
        [(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)) for p in d_ref.parameters()]
    )


def _avg_penalty_param_grad(
    disc: nn.Module,
    pen,
    xr: torch.Tensor,
    xf: torch.Tensor,
    *,
    num_probes: int = 24,
) -> torch.Tensor:
    """Average parameter gradient of unified_v17 penalty over independent phase probes (read-only clone)."""
    d_clone, p_clone = copy.deepcopy((disc, pen))
    d_clone.eval()
    p_clone.critic = d_clone
    p_clone.optimizer.critic = d_clone
    p_clone._names = {id(m): n for n, m in d_clone.named_modules()}
    p_clone._verified_critics.clear()
    rec = p_clone.regularizer.record
    rec_snap = copy.deepcopy(rec.__dict__)
    base_phase = float(getattr(rec, "t1c_chord_phase", 0.0))
    phi_step = 0.6180339887498949

    acc = None
    for idx in range(num_probes):
        rec.__dict__.clear()
        rec.__dict__.update(copy.deepcopy(rec_snap))
        rec.t1c_chord_phase = (base_phase + idx * phi_step) % 1.0
        d_clone.zero_grad(set_to_none=True)
        loss = p_clone(d_clone, xr, xf)
        if loss.requires_grad:
            loss.backward()
        vec = torch.cat(
            [(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)) for p in d_clone.parameters()]
        )
        acc = vec if acc is None else (acc + vec)
    assert acc is not None
    return acc / float(num_probes)


# ---------------------------------------------------------------------------
# Law 2.1: Exact Inverse-BCE-Curvature Logit Gauge Anchor & Scale Equivariance
# ---------------------------------------------------------------------------


def test_law21_inverse_bce_curvature_gauge_scaling_vector_and_spatial() -> None:
    """Gauge penalty must scale by exact 1 + (0.25/0.03)*tanh^2(relu(|m| - 4*ln(1+sqrt(2)))/4) on vector & spatial."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(2027)
    xr_img = torch.randn((4, 3, 16, 16), generator=rng)
    xf_img = torch.randn((4, 3, 16, 16), generator=rng)
    xr_vec = torch.randn((4, 4), generator=rng)
    xf_vec = torch.randn((4, 4), generator=rng)

    gn_crit = _GroupNormSDPACritic(img_size=16, patch=4, d_model=16)
    vec_crit = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 1))
    with torch.no_grad():
        gn_crit.head.weight.zero_()
        gn_crit.head.bias.fill_(2.0)  # zero input grad, pure mean_logit = 2.0
        vec_crit[2].weight.zero_()
        vec_crit[2].bias.fill_(2.0)

    half_curv = 4.0 * math.log(1.0 + math.sqrt(2.0))
    for crit, xr, xf, label in (
        (gn_crit, xr_img, xf_img, "spatial_gn_sdpa"),
        (vec_crit, xr_vec, xf_vec, "vector_mlp"),
    ):
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=4)
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        gamma = float(pen.regularizer.gamma_gauge)
        coeff = float(pen.coefficient)

        # Uninitialized margin must yield exact scale = 1.0 even if ema_margin holds a stale value
        opt_d.record.ema_margin = 6.0
        opt_d.record.margin_initialized = False
        val_uninit = float(pen(crit, xr, xf).detach().item())
        expected_base = 0.5 * coeff * gamma * 4.0
        assert abs(val_uninit - expected_base) < 1e-5, f"{label} uninit gauge mismatch: {val_uninit} vs {expected_base}"

        # Initialized margin: exact scale = 1.0 below BCE half-curvature threshold, C^1 tanh^2 conservation above
        for m_val in (0.0, 1.5, -3.5, 4.0, -8.0, 20.0):
            opt_d.record.ema_margin = m_val
            opt_d.record.margin_initialized = True
            val = float(pen(crit, xr, xf).detach().item())
            e = max(0.0, abs(m_val) - half_curv) * 0.25
            scale = 1.0 + (0.25 / 0.03) * (math.tanh(e) ** 2)
            expected = 0.5 * coeff * gamma * scale * 4.0
            assert abs(val - expected) < 1e-4, f"{label} m={m_val}: got {val:.6f}, expected {expected:.6f}"

        # Exact negative control: gamma_gauge=0.0 disables gauge completely even at saturated margin
        pen0 = rec.make_critic_penalty(opt_d, gamma_gauge=0.0)
        opt_d.record.ema_margin = 10.0
        opt_d.record.margin_initialized = True
        val0_bias2 = float(pen0(crit, xr, xf).detach().item())
        head_bias = gn_crit.head.bias if label == "spatial_gn_sdpa" else vec_crit[2].bias
        with torch.no_grad():
            head_bias.zero_()
        val0_bias0 = float(pen0(crit, xr, xf).detach().item())
        with torch.no_grad():
            head_bias.fill_(2.0)
        assert val0_bias2 == val0_bias0, f"{label} gamma_gauge=0 must be shift-invariant: {val0_bias2} vs {val0_bias0}"
        assert val0_bias2 < 1e-11, f"{label} gamma_gauge=0 residual too large: {val0_bias2}"
        if label == "spatial_gn_sdpa":
            assert val0_bias2 == 0.0


def test_law21_scale_equivariance_gauge_and_secant_step() -> None:
    """Coordinate rescaling x -> s*x with D_s(s*x) = D(x) preserves gauge, ema_margin, and whitened secants across 1e-8..1e+8."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(111)
    x0 = torch.randn((4, 8), generator=rng)
    xf0 = torch.randn((4, 8), generator=rng)
    w0 = torch.randn(8, generator=rng)
    b0 = 0.75

    # 1. Tiny-scale secant step size has zero 1e-12 underflow
    x_tiny = x0 * 1e-10
    h_tiny = _secant_step_size(x_tiny, is_bf16=False, quantized_fprop=False)
    true_scale = float(x_tiny.norm(dim=1).mean().item())
    assert abs(h_tiny - 1e-3 * true_scale) / (1e-3 * true_scale) < 1e-5

    # 2. Exact coordinate rescaling invariance across 16 decades (1e-8 .. 1e+8)
    gauge_vals: list[float] = []
    secant_whitened_vals: list[float] = []
    for scale in (1e-8, 1.0, 1e8):
        lin = nn.Linear(8, 1, bias=True)
        with torch.no_grad():
            lin.weight.copy_((w0 / scale).unsqueeze(0))
            lin.bias.fill_(b0)
        xr_s = x0 * scale
        xf_s = xf0 * scale
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 8), lin, batch_size=4)
        opt_d.record.ema_margin = 4.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d)

        dr = lin(xr_s)
        df = lin(xf_s)
        _, g_pen = pen.regularizer._compute_gauge_penalty(dr, df, xr_s)
        gauge_vals.append(float(g_pen.detach().item()))

        _, sq = pen.regularizer._eval_secant_debiased_sq(
            lambda z, _m=lin: _m(z),
            None,
            xr_s,
            0.25,
            salt=3,
            dim=8,
            k_probes=8,
            exact_basis=True,
            can_stack_probes=True,
            has_batchnorm=False,
            critic_module=lin,
            quantized_fprop=False,
        )
        # Whitened squared norm s^2 * ||grad_x D_s(s*x)||^2 == ||w0||^2
        secant_whitened_vals.append(float((sq.double() * (scale * scale)).mean().item()))

    ref_g = gauge_vals[1]
    for g_val in gauge_vals:
        assert abs(g_val - ref_g) / max(1e-12, abs(ref_g)) < 1e-5
    true_w_sq = float(w0.square().sum().item())
    for sw in secant_whitened_vals:
        assert abs(sw - true_w_sq) / true_w_sq < 2e-2


# ---------------------------------------------------------------------------
# Law 2.3: Zero-Jensen Exact RoR Alignment, Margin-Coupled Hill-Cap & Probes
# ---------------------------------------------------------------------------


def test_law23_zero_jensen_ror_cosine_norm_sweep_and_saturated_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """On GroupNorm+SDPA critics (16x16 & 32x32), penalty gradient stays >= 0.94 cosine to exact RoR even at ema_margin=8."""
    torch.set_num_threads(1)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rng = torch.Generator().manual_seed(2026)
    xr = torch.randn((4, 3, 16, 16), generator=rng)
    xf = torch.randn((4, 3, 16, 16), generator=rng)

    base_crit = _GroupNormSDPACritic(img_size=16, patch=4, d_model=16)
    init.deterministic_orthogonal_(base_crit, seed=17)
    with torch.no_grad():
        mean_l = 0.5 * (base_crit(xr).mean() + base_crit(xf).mean())
        base_crit.head.bias.sub_(mean_l)

    with sdpa_kernel(SDPBackend.MATH):
        xr_t = xr.clone().requires_grad_(True)
        g0 = torch.autograd.grad(base_crit(xr_t).sum(), xr_t)[0]
        base_gnorm = float(g0.flatten(1).norm(dim=1).mean().item())
    assert base_gnorm > 1e-4

    oracles = {}
    scaled_critics = {}
    for target_norm in (0.2, 0.5, 0.8, 1.0, 1.5, 3.0):
        c = copy.deepcopy(base_crit)
        with torch.no_grad():
            scale = target_norm / base_gnorm
            c.head.weight.mul_(scale)
            c.head.bias.mul_(scale)
            mean_l = 0.5 * (c(xr).mean() + c(xf).mean())
            c.head.bias.sub_(mean_l)
        oracles[target_norm] = _exact_ror_param_grad(c, xr, xf)
        scaled_critics[target_norm] = c

    # Also build a 32x32 (dim=3072) GroupNorm+SDPA critic exercising element-budgeted probes at B=4
    xr32 = torch.randn((4, 3, 32, 32), generator=rng)
    xf32 = torch.randn((4, 3, 32, 32), generator=rng)
    crit32 = _GroupNormSDPACritic(img_size=32, patch=4, d_model=16)
    init.deterministic_orthogonal_(crit32, seed=19)
    with torch.no_grad():
        ml32 = 0.5 * (crit32(xr32).mean() + crit32(xf32).mean())
        crit32.head.bias.sub_(ml32)
    oracle32 = _exact_ror_param_grad(crit32, xr32, xf32)

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("autograd.grad called inside unified_v17 penalty!")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)

    for target_norm, crit in scaled_critics.items():
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=4)
        opt_d.record.ema_grad_sq = float(target_norm * target_norm)
        opt_d.record.grad_sq_initialized = True
        # Saturated ema_margin=8.0 verifies zero gauge contamination at mean_logit == 0
        opt_d.record.ema_margin = 8.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        g_pen = _avg_penalty_param_grad(crit, pen, xr, xf, num_probes=24)
        g_ror = oracles[target_norm]
        cos = float(F.cosine_similarity(g_pen.unsqueeze(0), g_ror.unsqueeze(0)).item())
        assert cos >= 0.94, f"Law 2.3 cosine dropped at ||g||={target_norm}: cos={cos:.4f} < 0.94"

    # 32x32 SDPA critic check with saturated margin
    rec32, _, _, opt_d32 = _make_opt_pair(nn.Linear(4, 4), crit32, batch_size=4)
    opt_d32.record.ema_grad_sq = 0.5
    opt_d32.record.grad_sq_initialized = True
    opt_d32.record.ema_margin = 6.0
    opt_d32.record.margin_initialized = True
    pen32 = rec32.make_critic_penalty(opt_d32, collect_stats=True)
    g_pen32 = _avg_penalty_param_grad(crit32, pen32, xr32, xf32, num_probes=24)
    cos32 = float(F.cosine_similarity(g_pen32.unsqueeze(0), oracle32.unsqueeze(0)).item())
    assert cos32 >= 0.94, f"32x32 SDPA cosine dropped: cos={cos32:.4f} < 0.94"

    # Negative control: coeff=0 must produce exact zero penalty gradient
    crit0 = scaled_critics[1.0]
    rec0, _, _, opt_d0 = _make_opt_pair(nn.Linear(4, 4), crit0, batch_size=4)
    pen0 = rec0.make_critic_penalty(opt_d0, coeff=0.0)
    g0_pen = _avg_penalty_param_grad(crit0, pen0, xr, xf, num_probes=4)
    assert float(g0_pen.norm().item()) == 0.0


def test_law23_margin_coupled_hill_cap_causality_deadzone_and_probe_budget() -> None:
    """Hill-Cap preserves exact deadzone for |ema_margin|<=1.5, contracts causally above 1.5, and budgets probes."""
    torch.set_num_threads(1)
    crit = _LinearImgCritic((3, 16, 16), norm_val=0.80)
    rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=8)
    pen = rec.make_critic_penalty(opt_d, collect_stats=True)
    reg = pen.regularizer

    # 1. Exact deadzone below 0.85 * kappa when |ema_margin| <= 1.50 (or uninitialized)
    opt_d.record.ema_margin = 1.25
    opt_d.record.margin_initialized = True
    for r_val, expected_lo, expected_hi in (
        (0.0, 0.0, 0.0),
        (0.50, 0.0, 0.0),
        (0.80, 0.0, 0.0),
        (0.85, 0.0, 0.0),
        (1.00, 0.19, 0.21),  # 0.15^2 / (0.15^2 + 0.30^2) = 0.20
        (1.50, 0.81, 0.84),  # 0.65^2 / (0.65^2 + 0.30^2) = 0.8244
    ):
        opt_d.record.ema_grad_sq = r_val * r_val
        opt_d.record.grad_sq_initialized = True
        lam = float(reg._compute_zero_jensen_hill_lambda(torch.tensor(99.0), img_floor=0.0).item())
        assert expected_lo <= lam <= expected_hi, f"lam_cap({r_val})={lam:.4f} outside [{expected_lo}, {expected_hi}]"
        # Strict causality: current batch s_batch=99.0 updates ema_grad_sq AFTER computing lam_eff
        expected_ema = 0.65 * (r_val * r_val) + 0.35 * 99.0
        assert abs(opt_d.record.ema_grad_sq - expected_ema) < 1e-5

    # 2. Margin-invariant deadzone on Hill-Cap (margin conservation lives purely in _compute_gauge_penalty)
    for m_val in (4.0, -4.0):
        opt_d.record.ema_margin = m_val
        opt_d.record.margin_initialized = True
        opt_d.record.ema_grad_sq = 0.60 * 0.60
        opt_d.record.grad_sq_initialized = True
        lam_m = float(reg._compute_zero_jensen_hill_lambda(torch.tensor(0.0), img_floor=0.0).item())
        assert lam_m == 0.0, f"margin={m_val}: expected exact deadzone 0.0 below 0.85*kappa, got {lam_m:.6f}"

    # 3. Below-kappa (||g|| = 0.80) penalty stays strictly on the linear floor (no Jensen blowup)
    crit_80 = _LinearImgCritic((3, 16, 16), norm_val=0.80)
    rec80, _, _, opt80 = _make_opt_pair(nn.Linear(4, 4), crit_80, batch_size=8)
    pen80 = rec80.make_critic_penalty(opt80, collect_stats=True)
    g = torch.Generator().manual_seed(778)
    xr = torch.randn((8, 3, 16, 16), generator=g)
    xf = torch.randn((8, 3, 16, 16), generator=g)
    xr = xr - xr.mean(dim=0, keepdim=True)
    xf = xf - xf.mean(dim=0, keepdim=True)
    obs = [float(pen80(crit_80, xr, xf).detach().item()) for _ in range(16)]
    mean_pen = sum(obs) / len(obs)
    assert pen80.last_stats["grad_mode"] == "fwad_debiased"
    exact_floor = 0.5 * float(pen80.coefficient) * 2.0 * float(reg.lambda_floor) * (0.80 ** 2)
    ratio = mean_pen / exact_floor
    assert 0.70 <= ratio <= 1.50, f"Below-kappa Jensen ratio={ratio:.2f} drifted from exact floor"

    # 4. Element-budgeted probe counts on 3x32x32 (B=4 -> 8, B=32 -> 4, B=256 -> 2)
    seen_k: list[int] = []
    crit32 = _LinearImgCritic((3, 32, 32), norm_val=0.50)
    rec_k, _, _, opt_k = _make_opt_pair(nn.Linear(4, 4), crit32, batch_size=4)
    pen_k = rec_k.make_critic_penalty(opt_k)
    orig_fw = pen_k.regularizer._eval_fwad_debiased_sq

    def _spy_fw(*a, **kw):
        seen_k.append(int(kw["k_probes"]))
        return orig_fw(*a, **kw)

    pen_k.regularizer._eval_fwad_debiased_sq = _spy_fw  # type: ignore[method-assign]
    for b_sz, expected_k in ((4, 8), (32, 4), (256, 2)):
        seen_k.clear()
        xb = torch.randn((b_sz, 3, 32, 32), generator=g)
        _ = pen_k(crit32, xb, xb * 0.9)
        assert seen_k and all(k == expected_k for k in seen_k), f"B={b_sz}: got k={seen_k}, expected {expected_k}"


# ---------------------------------------------------------------------------
# D-09: Dimension-Independent Image Dissipation Floor & Negative Control
# ---------------------------------------------------------------------------


def test_d09_dimension_independent_image_floor_and_negative_control_v17() -> None:
    """Image floor must equal declared recipe lambda_floor across 16x16 & 256x256, and vanish at lambda_floor=0."""
    torch.set_num_threads(1)

    def _measure_floor_pen(shape: tuple[int, int, int], *, lambda_floor: float | None = None) -> float:
        crit = _LinearImgCritic(shape, norm_val=0.05)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=8)
        ov = {"lambda_floor": lambda_floor} if lambda_floor is not None else {}
        pen = rec.make_critic_penalty(opt_d, **ov)
        g = torch.Generator().manual_seed(909)
        xr = torch.randn((8, *shape), generator=g)
        xf = torch.randn((8, *shape), generator=g)
        xr = xr - xr.mean(dim=0, keepdim=True)
        xf = xf - xf.mean(dim=0, keepdim=True)
        return sum(float(pen(crit, xr, xf).detach().item()) for _ in range(12)) / 12.0

    p_16 = _measure_floor_pen((3, 16, 16))
    p_256 = _measure_floor_pen((3, 256, 256))
    expected_floor = 0.5 * 1.0 * 2.0 * 0.005 * (0.05 ** 2)
    assert 0.70 * expected_floor <= p_16 <= 1.35 * expected_floor
    assert p_256 >= 0.30 * p_16, f"D-09 floor vanished on r256: p_256={p_256:.3e} vs p_16={p_16:.3e}"

    p_zero = _measure_floor_pen((3, 16, 16), lambda_floor=0.0)
    assert p_zero < 1e-6 * p_16, f"Negative control failed: lambda_floor=0 still gave {p_zero:.3e}"


# ---------------------------------------------------------------------------
# Zero Forbidden Primitives & High-Res Interleaved BN Eval Safety (FP32 & BF16)
# ---------------------------------------------------------------------------


def test_zero_forbidden_ops_and_highres_interleaved_bn_safety_fp32_bf16_v17(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime spy forbidding autograd.grad/svd/eigh/pinv across all critic families & high-res interleaved BN."""
    torch.set_num_threads(1)

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("forbidden primitive invoked inside unified_v17 Law 2")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)
    monkeypatch.setattr(torch.linalg, "eigvalsh", _forbid)
    monkeypatch.setattr(torch.linalg, "eigh", _forbid)
    monkeypatch.setattr(torch.linalg, "svd", _forbid)
    monkeypatch.setattr(torch.linalg, "svdvals", _forbid)
    monkeypatch.setattr(torch.linalg, "pinv", _forbid)
    monkeypatch.setattr(torch, "svd", _forbid)

    class _MHACritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mha = nn.MultiheadAttention(8, 2, batch_first=True)
            self.head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x.view(x.shape[0], 4, 8)
            out, _ = self.mha(h, h, h, need_weights=False)
            return self.head(out.mean(dim=1)).squeeze(-1)

    class _TransformerCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True)
            self.head = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.enc(x.view(x.shape[0], 4, 8))
            return self.head(h.mean(dim=1)).squeeze(-1)

    class _SoftmaxCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 16)
            self.sm = nn.Softmax(dim=-1)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.sm(self.proj(x))).squeeze(-1)

    class _NoFwADOp(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            ctx.save_for_backward(x)
            return torch.tanh(x)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            (x,) = ctx.saved_tensors
            t = torch.tanh(x)
            return grad_out * (1.0 - t * t)

    class _NoFwADCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(32, 16)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(_NoFwADOp.apply(self.fc1(x))).squeeze(-1)

    rng = torch.Generator().manual_seed(2027)

    for dtype in (torch.float32, torch.bfloat16):
        # 1. Low-D MLP (d=8) -> fwad_exact
        mlp8 = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1)).to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 8), mlp8, batch_size=6)
        opt_d.record.ema_margin = 5.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        xr = torch.randn((6, 8), generator=rng).to(dtype)
        xf = torch.randn((6, 8), generator=rng).to(dtype)
        val = pen(mlp8, xr, xf)
        val.backward()
        assert pen.last_stats["grad_mode"] == "fwad_exact"
        assert torch.isfinite(val) and all(torch.isfinite(p.grad).all() for p in mlp8.parameters() if p.grad is not None)

        # 2. High-D MLP (d=64) -> fwad_debiased
        mlp64 = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)).to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 64), mlp64, batch_size=6)
        opt_d.record.ema_margin = 5.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        xr64 = torch.randn((6, 64), generator=rng).to(dtype)
        xf64 = torch.randn((6, 64), generator=rng).to(dtype)
        val = pen(mlp64, xr64, xf64)
        val.backward()
        assert pen.last_stats["grad_mode"] == "fwad_debiased"
        assert torch.isfinite(val) and all(torch.isfinite(p.grad).all() for p in mlp64.parameters() if p.grad is not None)

        # 3. GroupNorm + Conv2d (3x16x16) -> fwad_debiased
        gn_c = nn.Sequential(
            nn.Conv2d(3, 8, 4, stride=2, padding=1),
            nn.GroupNorm(2, 8),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        ).to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), gn_c, batch_size=4)
        opt_d.record.ema_margin = 5.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        xr_i = torch.randn((4, 3, 16, 16), generator=rng).to(dtype)
        xf_i = torch.randn((4, 3, 16, 16), generator=rng).to(dtype)
        val = pen(gn_c, xr_i, xf_i)
        val.backward()
        assert pen.last_stats["grad_mode"] == "fwad_debiased"
        assert opt_d.record.grad_sq_initialized is True
        assert torch.isfinite(val) and all(torch.isfinite(p.grad).all() for p in gn_c.parameters() if p.grad is not None)

        # 4. High-res 3x128x128 BN DCGAN -> 1-pass interleaved fwAD under BN.eval()
        bn128 = _BNDCGAN128Critic().to(dtype)
        bn128.train()
        xr128 = torch.randn((4, 3, 128, 128), generator=rng).to(dtype)
        xf128 = torch.randn((4, 3, 128, 128), generator=rng).to(dtype)
        _ = bn128(xr128)
        tracked_before = int(bn128.bn1.num_batches_tracked.item())
        rm_before = bn128.bn1.running_mean.detach().clone()
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), bn128, batch_size=4)
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        val_bn = pen(bn128, xr128, xf128 + 5.0)
        val_bn.backward()
        assert pen.last_stats["grad_mode"] == "fwad_debiased"
        assert bn128.bn1.training is True and bn128.bn2.training is True
        assert int(bn128.bn1.num_batches_tracked.item()) == tracked_before
        assert torch.equal(bn128.bn1.running_mean, rm_before)
        assert torch.isfinite(val_bn) and all(torch.isfinite(p.grad).all() for p in bn128.parameters() if p.grad is not None)

        # 5. Pure Conv2d 128x128 -> interleaved fwad_debiased
        dc128 = _PureConvDCGAN128Critic().to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), dc128, batch_size=4)
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        val_dc = pen(dc128, xr128, xf128)
        val_dc.backward()
        assert pen.last_stats["grad_mode"] == "fwad_debiased"
        assert torch.isfinite(val_dc) and all(torch.isfinite(p.grad).all() for p in dc128.parameters() if p.grad is not None)

        # 6. EmulatedLinear critic -> strictly zero autograd.grad
        xr32 = torch.randn((6, 32), generator=rng).to(dtype)
        xf32 = torch.randn((6, 32), generator=rng).to(dtype)
        emu_c = emulate_linear_training_(
            nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)).to(dtype),
            "mxfp8",
        )
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 32), emu_c, batch_size=6)
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        val_emu = pen(emu_c, xr32, xf32)
        val_emu.backward()
        assert pen.last_stats["grad_mode"] in ("fwad_debiased", "secant_debiased")
        assert torch.isfinite(val_emu) and all(torch.isfinite(p.grad).all() for p in emu_c.parameters() if p.grad is not None)

        # 7. Attention / SDPA / Softmax critics -> exact fwad_debiased via _FwADSafeAttentionMode
        for att_c, x_a in (
            (_GroupNormSDPACritic().to(dtype), xr_i),
            (_MHACritic().to(dtype), xr32),
            (_TransformerCritic().to(dtype), xr32),
            (_SoftmaxCritic().to(dtype), xr32),
        ):
            rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), att_c, batch_size=x_a.shape[0])
            opt_d.record.ema_margin = 5.0
            opt_d.record.margin_initialized = True
            pen = rec.make_critic_penalty(opt_d, collect_stats=True)
            val_a = pen(att_c, x_a, x_a * 0.9)
            val_a.backward()
            assert pen.last_stats["grad_mode"] == "fwad_debiased"
            assert torch.isfinite(val_a) and all(torch.isfinite(p.grad).all() for p in att_c.parameters() if p.grad is not None)

        # 8. Genuinely fwAD-unsupported custom op -> clean secant_debiased fallback
        nofwad_c = _NoFwADCritic().to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), nofwad_c, batch_size=xr32.shape[0])
        opt_d.record.ema_margin = 5.0
        opt_d.record.margin_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        val_nf = pen(nofwad_c, xr32, xr32 * 0.9)
        val_nf.backward()
        assert pen.last_stats["grad_mode"] == "secant_debiased"
        assert torch.isfinite(val_nf) and all(torch.isfinite(p.grad).all() for p in nofwad_c.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# Checkpoint Validation, Fresh-Process Resume Across Margin/EMA Activation & Clock-Free
# ---------------------------------------------------------------------------


def test_checkpoint_rejects_invalid_v17_law2_fields() -> None:
    """Strict checkpoint validation must reject missing/corrupted Law 2 fields and wrong formulation tags."""
    torch.set_num_threads(1)
    rec = UnifiedV17StepRecord()
    sd = rec.state_dict()
    for key in ("ema_grad_sq", "grad_sq_initialized", "ema_margin", "margin_initialized"):
        assert key in sd["unified_v17"]
        bad = copy.deepcopy(sd)
        del bad["unified_v17"][key]
        with pytest.raises(ValueError):
            UnifiedV17StepRecord().load_state_dict(bad)

    for key in ("ema_grad_sq", "ema_margin"):
        for val in (float("nan"), float("inf"), True):
            bad = copy.deepcopy(sd)
            bad["unified_v17"][key] = val
            with pytest.raises(ValueError):
                UnifiedV17StepRecord().load_state_dict(bad)

    bad_neg = copy.deepcopy(sd)
    bad_neg["unified_v17"]["ema_grad_sq"] = -0.1
    with pytest.raises(ValueError):
        UnifiedV17StepRecord().load_state_dict(bad_neg)

    for key in ("grad_sq_initialized", "margin_initialized"):
        bad_flag = copy.deepcopy(sd)
        bad_flag["unified_v17"][key] = 1
        with pytest.raises(ValueError):
            UnifiedV17StepRecord().load_state_dict(bad_flag)

    for old_form in ("unified_v16", "unified_v15"):
        bad_form = copy.deepcopy(sd)
        bad_form["formulation"] = old_form
        with pytest.raises(ValueError):
            UnifiedV17StepRecord().load_state_dict(bad_form)


def _make_spatial_trainer(*, use_vit: bool = False, horizon: int = 40) -> GANTrainer:
    if use_vit:
        gen = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Unflatten(1, (4, 4, 4)),
            nn.ConvTranspose2d(4, 4, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(4, 3, 4, stride=2, padding=1),  # 16x16
        )
        disc: nn.Module = _GroupNormSDPACritic(img_size=16, patch=4, d_model=16)
    else:
        gen = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Unflatten(1, (4, 4, 4)),
            nn.ConvTranspose2d(4, 3, 4, stride=2, padding=1),  # 8x8
        )
        disc = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.GroupNorm(2, 8),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 1),
        )
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=31)
    init.deterministic_orthogonal_(disc, seed=32)
    init.deterministic_orthogonal_(prior, seed=33)
    rec = get_recipe("unified_v17").replace(
        z_dim=4,
        num_particles=16,
        prior_kind="mog",
        training_precision="float32",
        total_steps=horizon,
    )
    return GANTrainer(rec, gen, disc, prior=prior, seed=0, max_steps=horizon)


def test_spatial_fresh_object_subprocess_checkpoint_and_clock_free_v17() -> None:
    """Fresh-object & fresh-subprocess resume across active ema_grad_sq & saturated ema_margin must be bit-exact and clock-free."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    rng = torch.Generator().manual_seed(7777)
    batches_8 = [torch.randn((8, 3, 8, 8), generator=rng) * 3.0 + 4.0 for _ in range(6)]
    batches_16 = [torch.randn((4, 3, 16, 16), generator=rng) * 3.0 + 4.0 for _ in range(6)]

    # 1. GN-Conv2d trainer (fwad_debiased) + fresh-object + fresh-subprocess + clock-free
    tr_full = _make_spatial_trainer(use_vit=False, horizon=40)
    tr_split = _make_spatial_trainer(use_vit=False, horizon=40)
    for b in batches_8[:3]:
        tr_full.step(b)
        tr_split.step(b)

    assert tr_split.opt_d.record.grad_sq_initialized is True
    assert tr_split.opt_d.record.margin_initialized is True
    assert tr_split.opt_d.record.ema_grad_sq > 0.0

    # Force a saturated margin across checkpoint boundary so BOTH k_eff contraction & cosh^2 gauge are exercised
    tr_full.opt_d.record.ema_margin = 4.5
    tr_split.opt_d.record.ema_margin = 4.5

    saved = copy.deepcopy(tr_split.state_dict())
    tr_resumed = _make_spatial_trainer(use_vit=False, horizon=40)
    tr_resumed.load_state_dict(saved)
    for b in batches_8[3:]:
        tr_full.step(b)
        tr_resumed.step(b)

    for pa, pb in zip(tr_full.G.parameters(), tr_resumed.G.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(tr_full.D.parameters(), tr_resumed.D.parameters()):
        assert torch.equal(pa, pb)
    assert torch.equal(unwrap_prior(tr_full.prior).z, unwrap_prior(tr_resumed.prior).z)
    assert tr_full.opt_d.record.ema_grad_sq == tr_resumed.opt_d.record.ema_grad_sq
    assert tr_full.opt_d.record.ema_margin == tr_resumed.opt_d.record.ema_margin

    # 2. Fresh-subprocess resume
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "ckpt.pt"
        batch_path = Path(td) / "batches.pt"
        out_path = Path(td) / "out.pt"
        torch.save(saved, ckpt_path)
        torch.save(batches_8[3:], batch_path)

        script = (
            "import torch\n"
            "from torch import nn\n"
            "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior\n"
            "torch.use_deterministic_algorithms(True)\n"
            "torch.set_num_threads(1)\n"
            "gen = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Unflatten(1, (4, 4, 4)), nn.ConvTranspose2d(4, 3, 4, stride=2, padding=1))\n"
            "disc = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(2, 8), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 1))\n"
            "prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)\n"
            "init.deterministic_orthogonal_(gen, seed=31)\n"
            "init.deterministic_orthogonal_(disc, seed=32)\n"
            "init.deterministic_orthogonal_(prior, seed=33)\n"
            "rec = get_recipe('unified_v17').replace(z_dim=4, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=40)\n"
            "tr = GANTrainer(rec, gen, disc, prior=prior, seed=0, max_steps=40)\n"
            f"tr.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))\n"
            f"for b in torch.load({str(batch_path)!r}, weights_only=False):\n"
            "    tr.step(b)\n"
            "torch.save({\n"
            "    'g': [p.detach().clone() for p in tr.G.parameters()],\n"
            "    'd': [p.detach().clone() for p in tr.D.parameters()],\n"
            "    'z': unwrap_prior(tr.prior).z.detach().clone(),\n"
            "    'ema_grad_sq': float(tr.opt_d.record.ema_grad_sq),\n"
            "    'ema_margin': float(tr.opt_d.record.ema_margin),\n"
            f"}}, {str(out_path)!r})\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
        res = torch.load(out_path, weights_only=False)
        for pa, pb in zip(tr_full.G.parameters(), res["g"]):
            assert torch.equal(pa.detach(), pb)
        for pa, pb in zip(tr_full.D.parameters(), res["d"]):
            assert torch.equal(pa.detach(), pb)
        assert torch.equal(unwrap_prior(tr_full.prior).z.detach(), res["z"])
        assert tr_full.opt_d.record.ema_grad_sq == res["ema_grad_sq"]
        assert tr_full.opt_d.record.ema_margin == res["ema_margin"]

    # 3. SDPA ViT critic (secant_debiased) fresh-object resume across active margin & EMA boundary
    vit_full = _make_spatial_trainer(use_vit=True, horizon=40)
    vit_split = _make_spatial_trainer(use_vit=True, horizon=40)
    for b in batches_16[:3]:
        vit_full.step(b)
        vit_split.step(b)
    vit_full.opt_d.record.ema_margin = 5.0
    vit_split.opt_d.record.ema_margin = 5.0
    vit_saved = copy.deepcopy(vit_split.state_dict())
    vit_resumed = _make_spatial_trainer(use_vit=True, horizon=40)
    vit_resumed.load_state_dict(vit_saved)
    for b in batches_16[3:]:
        vit_full.step(b)
        vit_resumed.step(b)
    for pa, pb in zip(vit_full.D.parameters(), vit_resumed.D.parameters()):
        assert torch.equal(pa, pb)
    assert vit_full.opt_d.record.ema_grad_sq == vit_resumed.opt_d.record.ema_grad_sq
    assert vit_full.opt_d.record.ema_margin == vit_resumed.opt_d.record.ema_margin

    # 4. Clock-free horizon invariance (total_steps=40 vs 4000)
    tr_short = _make_spatial_trainer(use_vit=False, horizon=40)
    tr_long = _make_spatial_trainer(use_vit=False, horizon=4000)
    for b in batches_8:
        tr_short.step(b)
        tr_long.step(b)
    for pa, pb in zip(tr_short.G.parameters(), tr_long.G.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(tr_short.D.parameters(), tr_long.D.parameters()):
        assert torch.equal(pa, pb)
    assert tr_short.opt_d.record.ema_grad_sq == tr_long.opt_d.record.ema_grad_sq
    assert tr_short.opt_d.record.ema_margin == tr_long.opt_d.record.ema_margin
