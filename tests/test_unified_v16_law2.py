"""Unit, invariance, negative-control, and checkpoint-continuation tests for unified_v16 Law 2.

Covers:
- Law 2.3 Zero-Jensen Anticipatory C^1 Hill-Cap:
  * Exact RoR parameter-gradient cosine (>= 0.94) on a GroupNorm + SDPA ViT critic across
    ||grad_x D|| in {0.2, 0.5, 0.8, 1.0, 1.5, 3.0} with zero autograd.grad inside the recipe.
  * Strict below-onset zero cap (r_bar <= 0.85 * kappa -> lam_cap == 0.0) eliminating
    below-kappa Jensen false triggering.
  * Strict causality: lam_eff is determined solely by pre-update ema_grad_sq (independent of
    current probe direction u), and ema_grad_sq updates symmetrically afterward.
  * Removal of architectural special-casing: uniform recipe lambda_floor and gamma_gauge across
    pure Conv2d, GroupNorm, and SDPA/Attention spatial critics.
- Law 2.2 / D-09 Dimension-independent normal-axis dissipation floor across 16x16 and 256x256
  plus lambda_floor=0.0 negative control.
- Law 2.1 24-decade scale hygiene: amax-factored secant step size and step_len at 1e-10 scale.
- Law 5 high-resolution (dim > 8192) interleaved 1-pass fwAD safety: BN eval preservation,
  running-stats invariance, and shifted-fake (xf + 5.0) stability on 3x128x128 BN Conv2d.
- Zero forbidden primitives runtime spy (autograd.grad, eigvalsh, eigh, svd, svdvals, pinv)
  across MLP, GN, LN, BN, high-res BN, EmulatedLinear, and SDPA/MHA/Transformer/Softmax
  critics in both FP32 and BF16.
- Strict checkpoint schema validation for ema_grad_sq / grad_sq_initialized, fresh-object and
  fresh-subprocess bit-exact continuation on a spatial Conv2d+GroupNorm critic across EMA
  activation, and clock-free horizon invariance.
"""
from __future__ import annotations

import copy
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init, unwrap_prior
from particlegan._unified_v16.critic import UnifiedV16StepRecord
from particlegan._unified_v16.penalty import _secant_step_size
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
    rec = get_recipe("unified_v16", num_particles=32, z_dim=z_dim, batch_size=batch_size)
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
    return torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)) for p in d_ref.parameters()])


def _avg_penalty_param_grad(
    disc: nn.Module,
    pen,
    xr: torch.Tensor,
    xf: torch.Tensor,
    *,
    num_probes: int = 24,
) -> torch.Tensor:
    """Average parameter gradient of unified_v16 penalty over independent phase probes (read-only clone)."""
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
        vec = torch.cat([(p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)) for p in d_clone.parameters()])
        acc = vec if acc is None else (acc + vec)
    assert acc is not None
    return acc / float(num_probes)


# ---------------------------------------------------------------------------
# Law 2.3: Zero-Jensen Exact RoR Alignment & Anticipatory Hill-Cap Contract
# ---------------------------------------------------------------------------


def test_law23_zero_jensen_ror_cosine_across_norm_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a GroupNorm+SDPA critic, unified_v16 penalty gradient stays >= 0.94 cosine to exact RoR across [0.2..3.0]."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(2026)
    xr = torch.randn((4, 3, 16, 16), generator=rng)
    xf = torch.randn((4, 3, 16, 16), generator=rng)

    base_crit = _GroupNormSDPACritic(img_size=16, patch=4, d_model=16)
    init.deterministic_orthogonal_(base_crit, seed=17)
    # Zero mean logit gauge so slope faithfulness is isolated
    with torch.no_grad():
        mean_l = 0.5 * (base_crit(xr).mean() + base_crit(xf).mean())
        base_crit.head.bias.sub_(mean_l)

    # Measure base exact input gradient norm so we can rescale the final linear head exactly
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        xr_t = xr.clone().requires_grad_(True)
        g0 = torch.autograd.grad(base_crit(xr_t).sum(), xr_t)[0]
        base_gnorm = float(g0.flatten(1).norm(dim=1).mean().item())
    assert base_gnorm > 1e-4

    # Compute exact RoR reference first (before forbidding autograd.grad for the recipe probe)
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

    # Forbid autograd.grad during unified_v16 penalty evaluation
    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("autograd.grad called inside unified_v16 penalty!")

    monkeypatch.setattr(torch.autograd, "grad", _forbid)

    for target_norm, crit in scaled_critics.items():
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=4)
        # Prime ema_grad_sq to the current squared norm (representing a trained step)
        opt_d.record.ema_grad_sq = float(target_norm * target_norm)
        opt_d.record.grad_sq_initialized = True
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        g_pen = _avg_penalty_param_grad(crit, pen, xr, xf, num_probes=24)
        g_ror = oracles[target_norm]
        cos = float(F.cosine_similarity(g_pen.unsqueeze(0), g_ror.unsqueeze(0)).item())
        assert cos >= 0.94, f"Law 2.3 cosine dropped at ||g||={target_norm}: cos={cos:.4f} < 0.94"

    # Negative control: coeff=0 must produce exact zero penalty gradient (probe detects missing slope)
    crit0 = scaled_critics[1.0]
    rec0, _, _, opt_d0 = _make_opt_pair(nn.Linear(4, 4), crit0, batch_size=4)
    pen0 = rec0.make_critic_penalty(opt_d0, coeff=0.0)
    g0_pen = _avg_penalty_param_grad(crit0, pen0, xr, xf, num_probes=4)
    assert float(g0_pen.norm().item()) == 0.0


def test_law23_hill_cap_causality_deadzone_and_uniform_floor() -> None:
    """Hill-Cap must have exact zero cap for r_bar <= 0.85*kappa, strict causality, and uniform floor across layers."""
    torch.set_num_threads(1)
    crit = _LinearImgCritic((3, 16, 16), norm_val=0.80)
    rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), crit, batch_size=8)
    pen = rec.make_critic_penalty(opt_d, collect_stats=True)
    reg = pen.regularizer

    # 1. Exact deadzone below 0.85 * kappa and smooth C^1 ramp above
    for r_val, expected_lo, expected_hi in (
        (0.0, 0.0, 0.0),
        (0.50, 0.0, 0.0),
        (0.80, 0.0, 0.0),
        (0.85, 0.0, 0.0),
        (1.00, 0.19, 0.21),  # 0.15^2 / (0.15^2 + 0.30^2) = 0.20 exactly
        (1.50, 0.81, 0.84),  # 0.65^2 / (0.65^2 + 0.30^2) = 0.8244
    ):
        opt_d.record.ema_grad_sq = r_val * r_val
        opt_d.record.grad_sq_initialized = True
        lam = float(reg._compute_zero_jensen_hill_lambda(torch.tensor(99.0), img_floor=0.0).item())
        assert expected_lo <= lam <= expected_hi, f"lam_cap({r_val})={lam:.4f} outside [{expected_lo}, {expected_hi}]"
        # Strict causality: current batch s_batch=99.0 must NOT affect lam_eff, only post-update ema_grad_sq!
        expected_ema = 0.65 * (r_val * r_val) + 0.35 * 99.0
        assert abs(opt_d.record.ema_grad_sq - expected_ema) < 1e-5

    # 2. Below-kappa (||g|| = 0.80) penalty on 3x16x16 must stay strictly on the linear floor (no Jensen blowup)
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

    # 3. Uniform recipe floor & gauge across GroupNorm/Attention vs pure Conv2d (no architectural special-casing)
    gn_crit = _GroupNormSDPACritic(img_size=16, patch=4, d_model=16)
    with torch.no_grad():
        gn_crit.head.weight.zero_()
        gn_crit.head.bias.fill_(2.0)  # zero input grad, pure logit gauge = 2.0
    rec_g, _, _, opt_g_d = _make_opt_pair(nn.Linear(4, 4), gn_crit, batch_size=4)
    pen_g = rec_g.make_critic_penalty(opt_g_d, collect_stats=True)
    val_gauge = float(pen_g(gn_crit, xr[:4], xf[:4]).detach().item())
    # Expected gauge penalty = 0.5 * coeff(1.0) * gamma_gauge(0.03) * 2.0^2 = 0.06
    expected_gauge = 0.5 * float(pen_g.coefficient) * float(pen_g.regularizer.gamma_gauge) * 4.0
    assert abs(val_gauge - expected_gauge) < 1e-4, f"GN/SDPA gauge throttled: {val_gauge:.5f} vs {expected_gauge:.5f}"


# ---------------------------------------------------------------------------
# D-09: Dimension-Independent Image Dissipation Floor & Negative Control
# ---------------------------------------------------------------------------


def test_d09_dimension_independent_image_floor_and_negative_control_v16() -> None:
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

    # Semantic negative control: disabling lambda_floor gives exact zero below onset
    p_zero = _measure_floor_pen((3, 16, 16), lambda_floor=0.0)
    assert p_zero < 1e-6 * p_16, f"Negative control failed: lambda_floor=0 still gave {p_zero:.3e}"


# ---------------------------------------------------------------------------
# Law 2.1: 24-Decade Scale Hygiene for Central-Secant Step Size
# ---------------------------------------------------------------------------


def test_law21_tiny_scale_secant_step_no_1e12_clamp_underflow() -> None:
    """At 1e-10 input scale, _secant_step_size and _eval_secant_debiased_sq must stay scale-equivariant."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(111)
    x = torch.randn((4, 8), generator=rng) * 1e-10
    h = _secant_step_size(x, is_bf16=False, quantized_fprop=False)
    true_scale = float(x.norm(dim=1).mean().item())
    assert abs(h - 1e-3 * true_scale) / (1e-3 * true_scale) < 1e-5

    w = torch.randn(8, generator=rng)
    lin = nn.Linear(8, 1, bias=False)
    with torch.no_grad():
        lin.weight.copy_(w.unsqueeze(0))
    rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 8), lin, batch_size=4)
    pen = rec.make_critic_penalty(opt_d)
    _, sq = pen.regularizer._eval_secant_debiased_sq(
        lambda z: lin(z),
        None,
        x,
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
    true_sq = float(w.square().sum().item())
    assert torch.allclose(sq, torch.full_like(sq, true_sq), rtol=1e-2, atol=1e-4)


# ---------------------------------------------------------------------------
# Zero Forbidden Primitives & High-Res Interleaved BN Eval Safety (FP32 & BF16)
# ---------------------------------------------------------------------------


def test_zero_forbidden_ops_and_highres_interleaved_bn_safety_fp32_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime spy forbidding autograd.grad/svd/eigh/pinv across all critic families & high-res interleaved BN."""
    torch.set_num_threads(1)

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("forbidden primitive invoked inside unified_v16 Law 2")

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

    rng = torch.Generator().manual_seed(2026)

    for dtype in (torch.float32, torch.bfloat16):
        # 1. Low-D MLP (d=8) -> fwad_exact
        mlp8 = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1)).to(dtype)
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 8), mlp8, batch_size=6)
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
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        xr_i = torch.randn((4, 3, 16, 16), generator=rng).to(dtype)
        xf_i = torch.randn((4, 3, 16, 16), generator=rng).to(dtype)
        val = pen(gn_c, xr_i, xf_i)
        val.backward()
        assert pen.last_stats["grad_mode"] == "fwad_debiased"
        assert opt_d.record.grad_sq_initialized is True
        assert torch.isfinite(val) and all(torch.isfinite(p.grad).all() for p in gn_c.parameters() if p.grad is not None)

        # 4. High-res 3x128x128 (dim=49152 > 8192) BN DCGAN -> 1-pass interleaved fwAD under BN.eval()
        bn128 = _BNDCGAN128Critic().to(dtype)
        bn128.train()
        xr128 = torch.randn((4, 3, 128, 128), generator=rng).to(dtype)
        xf128 = torch.randn((4, 3, 128, 128), generator=rng).to(dtype)
        _ = bn128(xr128)  # prime running stats
        tracked_before = int(bn128.bn1.num_batches_tracked.item())
        rm_before = bn128.bn1.running_mean.detach().clone()
        rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), bn128, batch_size=4)
        pen = rec.make_critic_penalty(opt_d, collect_stats=True)
        # Shifted fake batch (mean +5) verifies zero mixed-batch BN contamination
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

        # 7. Attention / SDPA / Softmax critics -> secant_debiased
        for att_c, x_a in (
            (_GroupNormSDPACritic().to(dtype), xr_i),
            (_MHACritic().to(dtype), xr32),
            (_TransformerCritic().to(dtype), xr32),
            (_SoftmaxCritic().to(dtype), xr32),
        ):
            rec, _, _, opt_d = _make_opt_pair(nn.Linear(4, 4), att_c, batch_size=x_a.shape[0])
            pen = rec.make_critic_penalty(opt_d, collect_stats=True)
            val_a = pen(att_c, x_a, x_a * 0.9)
            val_a.backward()
            assert pen.last_stats["grad_mode"] == "secant_debiased"
            assert torch.isfinite(val_a) and all(torch.isfinite(p.grad).all() for p in att_c.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# Checkpoint Strict Validation, Bit-Exact Spatial Continuation & Clock-Free
# ---------------------------------------------------------------------------


def test_checkpoint_rejects_invalid_v16_law2_fields() -> None:
    """Strict checkpoint validation must reject missing/extra/corrupted ema_grad_sq and grad_sq_initialized."""
    torch.set_num_threads(1)
    rec = UnifiedV16StepRecord()
    sd = rec.state_dict()
    assert "ema_grad_sq" in sd["unified_v16"]
    assert "grad_sq_initialized" in sd["unified_v16"]

    # Missing ema_grad_sq or grad_sq_initialized
    for key in ("ema_grad_sq", "grad_sq_initialized"):
        bad = copy.deepcopy(sd)
        del bad["unified_v16"][key]
        with pytest.raises(ValueError):
            UnifiedV16StepRecord().load_state_dict(bad)

    # Invalid ema_grad_sq values (NaN, Inf, negative, bool)
    for val in (float("nan"), float("inf"), -0.1, True):
        bad = copy.deepcopy(sd)
        bad["unified_v16"]["ema_grad_sq"] = val
        with pytest.raises(ValueError):
            UnifiedV16StepRecord().load_state_dict(bad)

    # Invalid grad_sq_initialized type (int instead of bool)
    bad_init = copy.deepcopy(sd)
    bad_init["unified_v16"]["grad_sq_initialized"] = 1
    with pytest.raises(ValueError):
        UnifiedV16StepRecord().load_state_dict(bad_init)

    # Wrong formulation tag (unified_v15 packet must be rejected)
    bad_form = copy.deepcopy(sd)
    bad_form["formulation"] = "unified_v15"
    with pytest.raises(ValueError):
        UnifiedV16StepRecord().load_state_dict(bad_form)


def _make_spatial_gn_trainer(horizon: int = 40) -> GANTrainer:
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
    rec = get_recipe("unified_v16").replace(
        z_dim=4,
        num_particles=16,
        prior_kind="mog",
        training_precision="float32",
        total_steps=horizon,
    )
    return GANTrainer(rec, gen, disc, prior=prior, seed=0, max_steps=horizon)


def test_spatial_fresh_object_subprocess_checkpoint_and_clock_free() -> None:
    """Fresh-object & fresh-subprocess resume across ema_grad_sq activation must be bit-exact and clock-free."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    rng = torch.Generator().manual_seed(7777)
    batches = [torch.randn((8, 3, 8, 8), generator=rng) for _ in range(6)]

    tr_full = _make_spatial_gn_trainer(horizon=40)
    tr_split = _make_spatial_gn_trainer(horizon=40)
    for b in batches[:3]:
        tr_full.step(b)
        tr_split.step(b)

    assert tr_split.opt_d.record.grad_sq_initialized is True
    assert tr_split.opt_d.record.ema_grad_sq > 0.0

    # 1. Fresh-object resume
    saved = copy.deepcopy(tr_split.state_dict())
    tr_resumed = _make_spatial_gn_trainer(horizon=40)
    tr_resumed.load_state_dict(saved)
    for b in batches[3:]:
        tr_full.step(b)
        tr_resumed.step(b)

    for pa, pb in zip(tr_full.G.parameters(), tr_resumed.G.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(tr_full.D.parameters(), tr_resumed.D.parameters()):
        assert torch.equal(pa, pb)
    assert torch.equal(unwrap_prior(tr_full.prior).z, unwrap_prior(tr_resumed.prior).z)
    assert tr_full.opt_d.record.ema_grad_sq == tr_resumed.opt_d.record.ema_grad_sq

    # 2. Fresh-subprocess resume
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "ckpt.pt"
        batch_path = Path(td) / "batches.pt"
        out_path = Path(td) / "out.pt"
        torch.save(saved, ckpt_path)
        torch.save(batches[3:], batch_path)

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
            "rec = get_recipe('unified_v16').replace(z_dim=4, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=40)\n"
            "tr = GANTrainer(rec, gen, disc, prior=prior, seed=0, max_steps=40)\n"
            f"tr.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))\n"
            f"for b in torch.load({str(batch_path)!r}, weights_only=False):\n"
            "    tr.step(b)\n"
            "torch.save({\n"
            "    'g': [p.detach().clone() for p in tr.G.parameters()],\n"
            "    'd': [p.detach().clone() for p in tr.D.parameters()],\n"
            "    'z': unwrap_prior(tr.prior).z.detach().clone(),\n"
            "    'ema_grad_sq': float(tr.opt_d.record.ema_grad_sq),\n"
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

    # 3. Clock-free horizon invariance (total_steps=40 vs 4000)
    tr_long = _make_spatial_gn_trainer(horizon=4000)
    for b in batches:
        tr_long.step(b)
    for pa, pb in zip(tr_full.G.parameters(), tr_long.G.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(tr_full.D.parameters(), tr_long.D.parameters()):
        assert torch.equal(pa, pb)
    assert tr_full.opt_d.record.ema_grad_sq == tr_long.opt_d.record.ema_grad_sq
