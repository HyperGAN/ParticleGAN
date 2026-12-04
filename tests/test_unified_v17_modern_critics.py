"""Unit and CUDA (FP32 + BF16) tests for modern critics under ``unified_v17``.

Covers three failure modes of deep modern critics (ConvNeXt-V2 + GRN + scalar LayerScale +
SAGAN / SDPA / MHA / ViT self-attention, zero spectral norm, constant LR) while verifying
all Four-Laws invariants:

1. Exact ``fwAD + backward()`` through ``F.softmax``, ``Tensor.softmax``, ``F.log_softmax``,
   ``F.scaled_dot_product_attention`` (plain, causal, bool/float masks, scale, dropout, GQA),
   ``nn.MultiheadAttention``, ``nn.TransformerEncoderLayer``, and manual SAGAN attention in
   both FP32 and BF16, with zero ``autograd.grad`` and zero mode overhead on non-attention critics.
2. BF16 critic readout precision under large canceling mean offsets (``|w @ E[h]| >= 32``,
   ``|b| >= 32``, true margin ``~0.01``) on both ``Linear(C, 1)`` and ``Conv2d(C, 1, k)`` heads,
   plus ``deepcopy``/``pickle``/``state_dict`` integrity and ``EmulatedLinear`` non-interference.
3. Pullback Euclidean step geometry (``1 / sqrt(C_local)``), un-floored coherence, broadcast-1D
   GRN vector parity, exact 24-decade degree-0 invariance, exact-deadband critic scalar Schatten-6
   ceiling, checkpoint/resume bit-exactness, and extended constant-LR FP32/BF16 stability on a
   deep residual ConvNeXt-V2 + GRN + scalar LayerScale + SAGAN critic & generator.
"""
from __future__ import annotations

import contextlib
import copy
import math
import pickle
from typing import Callable, Tuple

import pytest
import torch
from torch import nn
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F

from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    configure_bf16_autocast,
    get_recipe,
    init,
)
from particlegan._unified_v17.critic import _FP32ReadoutForward
from particlegan._unified_v17.optimizer import _schatten6_spectral_decay_scalar
from particlegan._unified_v17.penalty import (
    _critic_needs_fwad_attn_mode,
    _fwad_dual_context,
)
from particlegan.low_precision import emulate_linear_training_

CUDA_AVAILABLE = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Shared Modern Critic / Generator Building Blocks
# ---------------------------------------------------------------------------


class _GRN(nn.Module):
    def __init__(self, dim: int, shape_kind: str = "nchw") -> None:
        super().__init__()
        if shape_kind == "nchw":
            shp: Tuple[int, ...] = (1, dim, 1, 1)
        elif shape_kind == "nhwc":
            shp = (1, 1, 1, dim)
        elif shape_kind == "chw":
            shp = (dim, 1, 1)
        else:
            shp = (dim,)
        self.gamma = nn.Parameter(torch.zeros(shp))
        self.beta = nn.Parameter(torch.zeros(shp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class _ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int, init_ls: float = 0.1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm = nn.GroupNorm(1, dim, affine=False)
        self.pw1 = nn.Conv2d(dim, 2 * dim, 1)
        self.grn = _GRN(2 * dim)
        self.pw2 = nn.Conv2d(2 * dim, dim, 1)
        self.gamma = nn.Parameter(torch.full((1,), init_ls))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.grn(h)
        h = self.pw2(h)
        return x + self.gamma * h


class _SAGANBlock(nn.Module):
    """Manual ``F.softmax`` / ``F.scaled_dot_product_attention`` self-attention with scalar gate ``gamma``."""

    def __init__(self, dim: int, *, use_sdpa: bool = True) -> None:
        super().__init__()
        self.use_sdpa = use_sdpa
        self.q = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.k = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.v = nn.Conv2d(dim, dim // 2, 1, bias=False)
        self.o = nn.Conv2d(dim // 2, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)
        k = self.k(x).flatten(2).transpose(1, 2)
        v = self.v(x).flatten(2).transpose(1, 2)
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(q.shape[-1])))
            out = torch.matmul(F.softmax(scores, dim=-1), v)
        out = out.transpose(1, 2).reshape(b, c // 2, h, w)
        return x + self.gamma * self.o(out)


class _ModernConvNeXtV2Critic(nn.Module):
    def __init__(self, dim: int = 48, *, use_sdpa: bool = True) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, dim, 4, stride=2, padding=1)
        self.blocks = nn.Sequential(
            _ConvNeXtV2Block(dim),
            _ConvNeXtV2Block(dim),
            _SAGANBlock(dim, use_sdpa=use_sdpa),
            _ConvNeXtV2Block(dim),
            _ConvNeXtV2Block(dim),
        )
        self.norm = nn.GroupNorm(1, dim, affine=False)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.norm(h).mean(dim=(2, 3))
        return self.head(h)


class _ModernConvNeXtV2Gen(nn.Module):
    def __init__(self, z_dim: int = 16, dim: int = 48) -> None:
        super().__init__()
        self.fc = nn.Linear(z_dim, dim * 4 * 4)
        self.up = nn.ConvTranspose2d(dim, dim, 4, stride=2, padding=1)
        self.blocks = nn.Sequential(
            _ConvNeXtV2Block(dim),
            _SAGANBlock(dim, use_sdpa=True),
            _ConvNeXtV2Block(dim),
        )
        self.out = nn.Conv2d(dim, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).reshape(z.shape[0], -1, 4, 4)
        h = self.blocks(F.silu(self.up(h)))
        return torch.tanh(self.out(h))


def _fwad_vs_double_backward_grads(
    model: nn.Module,
    x: torch.Tensor,
    v: torch.Tensor,
    *,
    autocast_bf16: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compare ``_fwad_dual_context(True)`` tangent-sq gradients against exact math-SDPA double backward."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    m_fw = copy.deepcopy(model)
    m_ref = copy.deepcopy(model)
    m_fw.zero_grad(set_to_none=True)
    m_ref.zero_grad(set_to_none=True)

    ctx_ac = (
        (lambda: torch.autocast(x.device.type, dtype=torch.bfloat16))
        if autocast_bf16
        else contextlib.nullcontext
    )

    with ctx_ac():
        with _fwad_dual_context(True):
            dual_x = fwAD.make_dual(x.detach(), v.detach())
            out_fw = m_fw(dual_x)
            _, tang_fw = fwAD.unpack_dual(out_fw)
        loss_fw = (tang_fw.float() ** 2).mean()
    loss_fw.backward()
    g_fw = torch.cat(
        [
            (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1))
            for p in m_fw.parameters()
        ]
    )

    # Exact reference in FP32 via double backward (math SDPA)
    x_ref = x.detach().float().clone().requires_grad_(True)
    v_ref = v.detach().float()
    m_ref.float()
    with sdpa_kernel(SDPBackend.MATH):
        out_ref = m_ref(x_ref)
        grad_x = torch.autograd.grad(out_ref.sum(), x_ref, create_graph=True)[0]
        tang_ref = (grad_x * v_ref).flatten(1).sum(dim=1)
        loss_ref = (tang_ref.float() ** 2).mean()
        loss_ref.backward()
    g_ref = torch.cat(
        [
            (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32).reshape(-1))
            for p in m_ref.parameters()
        ]
    )
    return tang_fw.detach().float().reshape(-1), tang_ref.detach().float().reshape(-1), g_fw, g_ref


# ---------------------------------------------------------------------------
# 1. Exact fwAD + backward() through F.softmax, SDPA, MHA, Transformer & SAGAN
# ---------------------------------------------------------------------------


def _build_attention_test_cases(device: torch.device):
    torch.manual_seed(1234)

    class _SoftmaxMethodsCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc1(x)
            a = F.softmax(h, dim=-1)
            b = self.fc2(h).softmax(dim=-1)
            c = F.log_softmax(h, dim=-1)
            return self.head(a + b + 0.1 * c).squeeze(-1)

    class _SDPAOptionsCritic(nn.Module):
        def __init__(
            self,
            *,
            is_causal: bool = False,
            mask_kind: str = "none",
            scale: float | None = None,
            enable_gqa: bool = False,
        ) -> None:
            super().__init__()
            self.n_q = 4
            self.n_kv = 2 if enable_gqa else 4
            self.d_h = 8
            self.is_causal = is_causal
            self.mask_kind = mask_kind
            self.scale = scale
            self.enable_gqa = enable_gqa
            self.q_proj = nn.Linear(16, self.n_q * self.d_h)
            self.k_proj = nn.Linear(16, self.n_kv * self.d_h)
            self.v_proj = nn.Linear(16, self.n_kv * self.d_h)
            self.head = nn.Linear(self.n_q * self.d_h, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, _ = x.shape
            q = self.q_proj(x).view(b, t, self.n_q, self.d_h).transpose(1, 2)
            k = self.k_proj(x).view(b, t, self.n_kv, self.d_h).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv, self.d_h).transpose(1, 2)
            mask = None
            if self.mask_kind == "bool":
                mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
            elif self.mask_kind == "float":
                mask = torch.zeros(t, t, device=x.device, dtype=q.dtype)
                mask = mask.masked_fill(torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1), float("-inf"))
            kw = dict(attn_mask=mask, is_causal=self.is_causal, scale=self.scale)
            if self.enable_gqa:
                kw["enable_gqa"] = True
            out = F.scaled_dot_product_attention(q, k, v, **kw)
            return self.head(out.transpose(1, 2).reshape(b, t, -1).mean(dim=1)).squeeze(-1)

    class _MHACritic(nn.Module):
        def __init__(self, need_weights: bool) -> None:
            super().__init__()
            self.need_weights = need_weights
            self.mha = nn.MultiheadAttention(16, 4, dropout=0.0, batch_first=True)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.mha(x, x, x, need_weights=self.need_weights)
            return self.head(out.mean(dim=1)).squeeze(-1)

    class _TransformerCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.TransformerEncoderLayer(
                d_model=16, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True
            )
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.enc(x).mean(dim=1)).squeeze(-1)

    class _ManualSAGANCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, 16, 3, padding=1)
            self.attn = _SAGANBlock(16, use_sdpa=False)
            self.head = nn.Linear(16, 1)
            with torch.no_grad():
                self.attn.gamma.fill_(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.attn(F.silu(self.stem(x)))
            return self.head(h.mean(dim=(2, 3))).squeeze(-1)

    x_vec = torch.randn(4, 16, device=device)
    v_vec = torch.randn_like(x_vec)
    x_seq = torch.randn(4, 6, 16, device=device)
    v_seq = torch.randn_like(x_seq)
    x_img = torch.randn(4, 3, 4, 4, device=device)
    v_img = torch.randn_like(x_img)

    return [
        ("softmax_logsoftmax", _SoftmaxMethodsCritic().to(device), x_vec, v_vec),
        ("sdpa_plain", _SDPAOptionsCritic().to(device), x_seq, v_seq),
        ("sdpa_causal", _SDPAOptionsCritic(is_causal=True, scale=0.35).to(device), x_seq, v_seq),
        ("sdpa_bool_mask", _SDPAOptionsCritic(mask_kind="bool").to(device), x_seq, v_seq),
        ("sdpa_float_mask", _SDPAOptionsCritic(mask_kind="float").to(device), x_seq, v_seq),
        ("sdpa_gqa", _SDPAOptionsCritic(enable_gqa=True, is_causal=True).to(device), x_seq, v_seq),
        ("mha_noweights", _MHACritic(need_weights=False).to(device), x_seq, v_seq),
        ("mha_weights", _MHACritic(need_weights=True).to(device), x_seq, v_seq),
        ("transformer_ln", _TransformerCritic().to(device), x_seq, v_seq),
        ("manual_sagan", _ManualSAGANCritic().to(device), x_img, v_img),
    ]


def test_fwad_exact_gradients_fp32_cpu() -> None:
    """``_FwADSafeAttentionMode`` tangent & parameter gradients must match double-backward to ~1e-5 in FP32."""
    torch.set_num_threads(1)
    for name, mod, x, v in _build_attention_test_cases(torch.device("cpu")):
        mod.eval()
        t_fw, t_ref, g_fw, g_ref = _fwad_vs_double_backward_grads(mod, x, v, autocast_bf16=False)
        t_rel = float((t_fw - t_ref).norm() / t_ref.norm().clamp_min(1e-12))
        g_rel = float((g_fw - g_ref).norm() / g_ref.norm().clamp_min(1e-12))
        g_cos = float(F.cosine_similarity(g_fw.unsqueeze(0), g_ref.unsqueeze(0)).item())
        assert t_rel < 1e-4, f"{name}: tangent rel err {t_rel:.3e}"
        assert g_rel < 1e-4 and g_cos > 0.99999, f"{name}: grad rel={g_rel:.3e} cos={g_cos:.6f}"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for FP32+BF16 attention fwAD verification")
@pytest.mark.parametrize("autocast_bf16", [False, True])
def test_fwad_exact_gradients_cuda_fp32_and_bf16(autocast_bf16: bool) -> None:
    """CUDA FP32 & BF16 autocast ``fwAD + backward()`` must match exact FP32 double-backward."""
    dev = torch.device("cuda")
    t_tol = 3e-2 if autocast_bf16 else 2e-4
    g_tol = 6e-2 if autocast_bf16 else 2e-4
    cos_tol = 0.998 if autocast_bf16 else 0.99999
    for name, mod, x, v in _build_attention_test_cases(dev):
        mod.eval()
        t_fw, t_ref, g_fw, g_ref = _fwad_vs_double_backward_grads(mod, x, v, autocast_bf16=autocast_bf16)
        t_rel = float((t_fw - t_ref).norm() / t_ref.norm().clamp_min(1e-12))
        g_rel = float((g_fw - g_ref).norm() / g_ref.norm().clamp_min(1e-12))
        g_cos = float(F.cosine_similarity(g_fw.unsqueeze(0), g_ref.unsqueeze(0)).item())
        assert t_rel < t_tol, f"{name} (bf16={autocast_bf16}): tangent rel err {t_rel:.3e}"
        assert g_rel < g_tol and g_cos > cos_tol, (
            f"{name} (bf16={autocast_bf16}): grad rel={g_rel:.3e} cos={g_cos:.6f}"
        )


def test_fwad_sdpa_dropout_and_non_attention_fast_bypass() -> None:
    """SDPA ``dropout_p > 0`` must work cleanly in train & eval, and DCGAN critics must bypass the mode."""
    torch.set_num_threads(1)
    q = torch.randn(2, 2, 4, 8, requires_grad=True)
    k = torch.randn(2, 2, 4, 8, requires_grad=True)
    v = torch.randn(2, 2, 4, 8, requires_grad=True)
    vq = torch.randn_like(q)
    with _fwad_dual_context(True):
        dq = fwAD.make_dual(q, vq)
        out = F.scaled_dot_product_attention(dq, k, v, dropout_p=0.25)
        _, tang = fwAD.unpack_dual(out)
    loss = (tang ** 2).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    dcgan = nn.Sequential(
        nn.Conv2d(3, 16, 4, stride=2, padding=1),
        nn.LeakyReLU(0.2),
        nn.Conv2d(16, 1, 4, stride=1, padding=0),
    )
    assert _critic_needs_fwad_attn_mode(dcgan) is False
    assert _critic_needs_fwad_attn_mode(_ModernConvNeXtV2Critic(dim=16, use_sdpa=True)) is True
    assert _critic_needs_fwad_attn_mode(_ModernConvNeXtV2Critic(dim=16, use_sdpa=False)) is True


# ---------------------------------------------------------------------------
# 2. BF16 Critic Readout Catastrophic Cancellation
# ---------------------------------------------------------------------------


class _OffsetCritic(nn.Module):
    """Module-level picklable critic for BF16 readout cancellation & pickle/deepcopy tests."""

    def __init__(self, head_kind: str, dim: int = 64) -> None:
        super().__init__()
        self.head_kind = head_kind
        self.conv = nn.Conv2d(3, dim, 3, padding=1)
        self.norm = nn.GroupNorm(1, dim, affine=False)
        if head_kind == "linear":
            self.head: nn.Module = nn.Linear(dim, 1)
        else:
            self.head = nn.Conv2d(dim, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(F.silu(self.conv(x))).mean(dim=(2, 3), keepdim=(self.head_kind == "conv2d"))
        out = self.head(h)
        return out.reshape(x.shape[0])


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for BF16 critic readout cancellation test")
@pytest.mark.parametrize("head_kind", ["linear", "conv2d"])
def test_bf16_critic_readout_preserves_margin_under_large_canceling_offset(head_kind: str) -> None:
    """Under ``|w @ E[h]| >= 32``, ``|b| >= 32``, true margin ``~0.01``, BF16 readout must not collapse."""
    dev = torch.device("cuda")
    torch.manual_seed(2028)
    dim = 64

    d_base = _OffsetCritic(head_kind=head_kind, dim=dim).to(dev)
    xr = torch.randn(32, 3, 8, 8, device=dev)
    xf = xr + 0.08 * torch.randn_like(xr)

    # Construct a large non-BF16-exact canceling offset (|w @ E[h]| ~= 35.11, b ~= -35.11, margin ~= 0.01)
    with torch.no_grad():
        h_r = d_base.norm(F.silu(d_base.conv(xr))).mean(dim=(2, 3))
        h_f = d_base.norm(F.silu(d_base.conv(xf))).mean(dim=(2, 3))
        mu = 0.5 * (h_r.mean(dim=0) + h_f.mean(dim=0))
        diff = h_r.mean(dim=0) - h_f.mean(dim=0)
        mu_u = mu / mu.norm()
        diff_orth = diff - (diff @ mu_u) * mu_u
        diff_u = diff_orth / diff_orth.norm()
        # Set w so w @ mu == +35.1137 and w @ (mu_r - mu_f) == +0.01 exactly
        alpha_m = 35.1137 / float(mu.norm().item())
        beta_m = (0.01 - alpha_m * float((diff @ mu_u).item())) / float((diff @ diff_u).item())
        w_vec = alpha_m * mu_u + beta_m * diff_u
        if head_kind == "linear":
            d_base.head.weight.copy_(w_vec.view(1, dim))
        else:
            d_base.head.weight.copy_(w_vec.view(1, dim, 1, 1))
        offset_val = float((0.5 * (h_r + h_f) @ w_vec).mean().item())
        d_base.head.bias.fill_(-offset_val)

    d_raw = copy.deepcopy(d_base)
    d_fix = copy.deepcopy(d_base)
    rec = get_recipe("unified_v17")
    opt_d = rec.make_critic_optimizer(d_fix)
    pen_fix = rec.make_critic_penalty(opt_d, collect_stats=True)
    assert isinstance(d_fix.head.forward, _FP32ReadoutForward)

    # Exact FP32 reference scores and penalty
    d_fp32 = copy.deepcopy(d_base)
    opt_fp32 = rec.make_critic_optimizer(d_fp32)
    pen_fp32 = rec.make_critic_penalty(opt_fp32, collect_stats=True)
    with torch.no_grad():
        sr_ref = d_fp32(xr)
        sf_ref = d_fp32(xf)
        margin_ref = float((sr_ref - sf_ref).mean().item())
        mean_ref = float((0.5 * (sr_ref + sf_ref)).mean().item())
        assert abs(offset_val) >= 32.0
        assert abs(margin_ref - 0.01) < 1e-4
        assert abs(mean_ref) < 1e-4

        # Negative control: raw BF16 autocast suffers severe offset/mean quantization (ULP = 0.25 at 32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sr_raw = d_raw(xr)
            sf_raw = d_raw(xf)
            sr_fix = d_fix(xr)
            sf_fix = d_fix(xf)

        raw_err = float((sr_raw.float() - sr_ref).abs().max().item())
        fix_err = float((sr_fix.float() - sr_ref).abs().max().item())
        raw_mean = abs(float((0.5 * (sr_raw.float() + sf_raw.float())).mean().item()))
        fix_mean = abs(float((0.5 * (sr_fix.float() + sf_fix.float())).mean().item()))
        margin_fix = float((sr_fix - sf_fix).mean().item())

        assert sr_fix.dtype == torch.float32 and sf_fix.dtype == torch.float32
        assert raw_mean > 0.05, f"expected raw BF16 offset collapse, got {raw_mean:.4f}"
        assert fix_mean < 0.02 and fix_err < 0.35 * raw_err, (
            f"BF16 readout guard did not prevent cancellation: raw_err={raw_err:.4f} fix_err={fix_err:.4f} "
            f"raw_mean={raw_mean:.4f} fix_mean={fix_mean:.4f}"
        )
        assert abs(margin_fix - margin_ref) < 5e-3, f"margin_fix={margin_fix:.5f} vs ref={margin_ref:.5f}"

    # Verify gradient penalty & backward match FP32 under BF16 autocast with zero quantization blowup
    pen_val_ref = pen_fp32(d_fp32, xr, xf)
    pen_val_ref.backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pen_val_fix = pen_fix(d_fix, xr, xf)
    pen_val_fix.backward()
    assert pen_fix.last_stats["grad_mode"] == "fwad_debiased"
    assert abs(float(pen_val_fix.item()) - float(pen_val_ref.item())) / max(1e-6, abs(float(pen_val_ref.item()))) < 0.05
    assert torch.isfinite(d_fix.head.weight.grad).all() and torch.isfinite(d_fix.head.bias.grad).all()

    # Verify deepcopy, pickle, and state_dict key parity
    d_copy = copy.deepcopy(d_fix)
    d_unpickled = pickle.loads(pickle.dumps(d_copy.cpu()))
    assert list(d_fix.state_dict().keys()) == list(d_base.state_dict().keys())
    assert list(d_unpickled.state_dict().keys()) == list(d_base.state_dict().keys())


def test_fp32_readout_guard_skips_emulated_linear() -> None:
    """Quantized ``EmulatedLinear`` readout heads must remain untouched by the FP32 readout guard."""
    emu = emulate_linear_training_(nn.Sequential(nn.Linear(16, 8), nn.SiLU(), nn.Linear(8, 1)), "mxfp8")
    rec = get_recipe("unified_v17")
    _ = rec.make_critic_optimizer(emu)
    assert not isinstance(emu[-1].forward, _FP32ReadoutForward)


# ---------------------------------------------------------------------------
# 3. Scalar Multiplicative Gain & GRN Broadcast Geometry in UnifiedV17Optimizer
# ---------------------------------------------------------------------------


def test_scalar_pullback_geometry_grn_parity_degree0_and_schatten6() -> None:
    """Verify scalar pullback ``1/sqrt(C)``, GRN broadcast parity, 24-decade degree-0, and S6 ceiling."""
    torch.set_num_threads(1)

    class _ResidualScalarBlock(nn.Module):
        def __init__(self, width: int, gamma_shape: Tuple[int, ...]) -> None:
            super().__init__()
            self.proj = nn.Linear(width, width, bias=False)
            self.gamma = nn.Parameter(torch.full(gamma_shape, 0.1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.gamma * self.proj(x)

    width = 224
    rec_nosmooth = get_recipe("unified_v17").replace(optimizer_smoothing=0.0)
    rec = get_recipe("unified_v17")

    # 3a. Pullback parity: (), (1,), (1, 1, 1, 1) match uniform (C,) vector step = lr / sqrt(C)
    deltas = {}
    for label, shp in (("0d", ()), ("1d", (1,)), ("4d", (1, 1, 1, 1)), ("vecC", (width,))):
        mod = _ResidualScalarBlock(width, shp)
        opt = rec_nosmooth.make_critic_optimizer(mod)
        mod.proj.weight.grad = torch.ones_like(mod.proj.weight)
        mod.gamma.grad = torch.full_like(mod.gamma, -2.5)
        before = mod.gamma.detach().clone()
        opt.step()
        deltas[label] = float((mod.gamma.detach() - before).reshape(-1)[0].item())
        if label != "vecC":
            assert opt._scalar_geometries[id(mod.gamma)] == (False, width)
    expected = 0.021 / math.sqrt(float(width))
    for label in ("0d", "1d", "4d", "vecC"):
        assert abs(deltas[label] - expected) < 1e-7, f"{label}: {deltas[label]} != {expected}"

    # 3b. Standard scalar bias (Linear(C, 1).bias) retains (True, 1) geometry and 0.35 coherence floor
    lin_head = nn.Linear(width, 1, bias=True)
    opt_head = rec_nosmooth.make_critic_optimizer(lin_head)
    assert opt_head._scalar_geometries[id(lin_head.bias)] == (True, 1)
    # Alternating zero-mean gradient: bias keeps 0.35 floor, non-bias scalar damps below 0.35
    mod_osc = _ResidualScalarBlock(width, (1,))
    opt_osc = rec_nosmooth.make_critic_optimizer(mod_osc)
    bias_step_last = 0.0
    gain_step_last = 0.0
    for t in range(40):
        sgn = 1.0 if (t % 2 == 0) else -1.0
        lin_head.weight.grad = torch.ones_like(lin_head.weight)
        lin_head.bias.grad = torch.full_like(lin_head.bias, sgn)
        b_prev = lin_head.bias.item()
        opt_head.step()
        bias_step_last = abs(lin_head.bias.item() - b_prev)

        mod_osc.proj.weight.grad = torch.ones_like(mod_osc.proj.weight)
        mod_osc.gamma.grad = torch.full_like(mod_osc.gamma, sgn)
        g_prev = mod_osc.gamma.item()
        opt_osc.step()
        gain_step_last = abs(mod_osc.gamma.item() - g_prev)
    assert bias_step_last >= 0.34 * 0.021
    assert gain_step_last < 0.15 * expected, f"noisy scalar gain failed to damp: {gain_step_last} vs {expected}"

    # 3c. GRN broadcast-vector parity: (C,) == (1, C, 1, 1) == (1, 1, 1, C) == (C, 1, 1)
    g_vec = torch.linspace(-1.5, 2.5, width)
    grn_out = {}
    for kind in ("1d", "nchw", "nhwc", "chw"):
        grn = _GRN(width, shape_kind=kind)
        opt_g = rec.make_critic_optimizer(grn)
        grn.gamma.grad = g_vec.reshape_as(grn.gamma).clone()
        grn.beta.grad = (-g_vec).reshape_as(grn.beta).clone()
        opt_g.step()
        grn_out[kind] = grn.gamma.detach().reshape(-1)
    for kind in ("nchw", "nhwc", "chw"):
        assert float((grn_out[kind] - grn_out["1d"]).abs().max().item()) < 1e-7

    # 3d. Conv2d(1, C, 1) == Linear(1, C) parity must remain bit-exact (not misclassified as broadcast vec)
    m_lin = nn.Linear(1, width, bias=False)
    m_c1 = nn.Conv2d(1, width, 1, bias=False)
    with torch.no_grad():
        m_c1.weight.copy_(m_lin.weight.view(width, 1, 1, 1))
    o_lin = rec.make_critic_optimizer(m_lin)
    o_c1 = rec.make_critic_optimizer(m_c1)
    m_lin.weight.grad = g_vec.view(width, 1).clone()
    m_c1.weight.grad = g_vec.view(width, 1, 1, 1).clone()
    o_lin.step()
    o_c1.step()
    assert float((m_c1.weight.view(-1) - m_lin.weight.view(-1)).abs().max().item()) < 1e-7

    # 3e. 24-decade degree-0 gradient scale invariance with active scalar Schatten-6
    vals_24 = {}
    for exp_k in (-12, 0, 12):
        sc = 10.0 ** exp_k
        mod = _ResidualScalarBlock(width, (1,))
        with torch.no_grad():
            mod.gamma.fill_(2.35)
        opt = rec.make_critic_optimizer(mod)
        for t in range(6):
            mod.proj.weight.grad = torch.ones_like(mod.proj.weight) * sc
            mod.gamma.grad = torch.full_like(mod.gamma, (-1.0 if t % 2 == 0 else 0.4) * sc)
            opt.step()
        vals_24[exp_k] = mod.gamma.item()
    assert abs(vals_24[-12] - vals_24[0]) < 1e-6 and abs(vals_24[12] - vals_24[0]) < 1e-6

    # 3f. Exact-deadband scalar Schatten-6 (== 0 for |w| <= 2.0, bounded ceiling under constant-sign attack)
    for v_in in (-2.0, -0.5, 0.0, 1.999, 2.0):
        d0 = _schatten6_spectral_decay_scalar(torch.tensor([v_in]), torch.tensor(0.021))
        assert float(d0.item()) == 0.0
    mod_adv = _ResidualScalarBlock(width, (1,))
    opt_adv = rec.make_critic_optimizer(mod_adv)
    for _ in range(3000):
        mod_adv.proj.weight.grad = torch.ones_like(mod_adv.proj.weight)
        mod_adv.gamma.grad = torch.full_like(mod_adv.gamma, -1.0)
        opt_adv.step()
    assert abs(mod_adv.gamma.item()) < 2.35


def test_modern_convnextv2_checkpoint_resume_bit_exact() -> None:
    """Fresh-object checkpoint/resume on ConvNeXt-V2 + GRN + scalar LayerScale + SAGAN must stay bit-exact."""
    torch.set_num_threads(1)

    def _make_trainer() -> GANTrainer:
        gen = _ModernConvNeXtV2Gen(z_dim=8, dim=16)
        disc = _ModernConvNeXtV2Critic(dim=16, use_sdpa=True)
        prior = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)
        init.deterministic_orthogonal_(gen, seed=0, strict=False)
        init.deterministic_orthogonal_(disc, seed=1, strict=False)
        init.deterministic_orthogonal_(prior, seed=2)
        rec = get_recipe("unified_v17").replace(z_dim=8, num_particles=16, prior_kind="mog")
        return GANTrainer(rec, gen, disc, prior=prior, seed=0, penalty_options={"collect_stats": True})

    rng = torch.Generator().manual_seed(99)
    batches = [torch.randn(4, 3, 8, 8, generator=rng) for _ in range(8)]

    tr_full = _make_trainer()
    for b in batches:
        tr_full.step(b)

    tr_a = _make_trainer()
    for b in batches[:4]:
        tr_a.step(b)
    ckpt = copy.deepcopy(tr_a.state_dict())

    tr_b = _make_trainer()
    tr_b.load_state_dict(ckpt)
    for idx_b, b in enumerate(batches[4:]):
        tr_b.step(b, collect_stats=(idx_b == 3))

    assert tr_b.penalty.last_stats["grad_mode"] == "fwad_debiased"
    assert tr_b.penalty.regularizer._last_image_grad_mode == "fwad_debiased"
    for (n1, p1), (n2, p2) in zip(tr_full.D.named_parameters(), tr_b.D.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), f"D resume mismatch on {n1}"
    for (n1, p1), (n2, p2) in zip(tr_full.G.named_parameters(), tr_b.G.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), f"G resume mismatch on {n1}"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for extended FP32 & BF16 ConvNeXt-V2+SAGAN stability test")
@pytest.mark.parametrize("use_bf16", [False, True])
def test_convnextv2_sagan_constant_lr_stability_cuda(use_bf16: bool) -> None:
    """Deep residual ConvNeXt-V2 (GRN + scalar LayerScale + SAGAN) must train stably at constant LR in FP32 & BF16."""
    dev = torch.device("cuda")
    gen = _ModernConvNeXtV2Gen(z_dim=16, dim=48).to(dev)
    disc = _ModernConvNeXtV2Critic(dim=48, use_sdpa=True).to(dev)
    prior = MoGParticlePrior(num_particles=32, z_dim=16, sigma=0.05).to(dev)
    init.deterministic_orthogonal_(gen, seed=0, strict=False)
    init.deterministic_orthogonal_(disc, seed=1, strict=False)
    init.deterministic_orthogonal_(prior, seed=2)
    rec = get_recipe("unified_v17").replace(z_dim=16, num_particles=32, prior_kind="mog")
    configure_bf16_autocast(rec, gen, use_bf16)
    configure_bf16_autocast(rec, disc, use_bf16)
    tr = GANTrainer(rec, gen, disc, prior=prior, seed=0, penalty_options={"collect_stats": True})

    rng = torch.Generator(device=dev).manual_seed(42)
    ctx: Callable[[], contextlib.AbstractContextManager] = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext
    )

    step1_d_ls_jump = 0.0
    max_ls = 0.0
    max_sagan = 0.0
    for step_i in range(150):
        mode = torch.randint(0, 2, (16, 1, 1, 1), generator=rng, device=dev).float() * 2.0 - 1.0
        real = (0.6 * mode + 0.15 * torch.randn(16, 3, 8, 8, generator=rng, device=dev)).clamp(-1.0, 1.0)
        with ctx():
            stats = tr.step(real, collect_stats=(step_i == 149))
        assert math.isfinite(stats["loss_d"]) and math.isfinite(stats["loss_g"]) and math.isfinite(stats["penalty"])
        d_ls = [b.gamma.abs().item() for b in disc.blocks if isinstance(b, _ConvNeXtV2Block)]
        g_ls = [b.gamma.abs().item() for b in gen.blocks if isinstance(b, _ConvNeXtV2Block)]
        d_sg = [b.gamma.abs().item() for b in disc.blocks if isinstance(b, _SAGANBlock)]
        g_sg = [b.gamma.abs().item() for b in gen.blocks if isinstance(b, _SAGANBlock)]
        if step_i == 0:
            step1_d_ls_jump = max(abs(b.gamma.item() - 0.1) for b in disc.blocks if isinstance(b, _ConvNeXtV2Block))
        max_ls = max(max_ls, *d_ls, *g_ls)
        max_sagan = max(max_sagan, *d_sg, *g_sg)

    assert tr.penalty.last_stats["grad_mode"] == "fwad_debiased"
    assert tr.penalty.regularizer._last_image_grad_mode == "fwad_debiased"
    assert step1_d_ls_jump < 0.005, f"step-1 LayerScale jump too large: {step1_d_ls_jump:.5f}"
    assert max_ls < 2.4 and max_sagan < 2.4, f"scalar gains exploded: max_ls={max_ls:.3f}, max_sagan={max_sagan:.3f}"
    assert abs(float(tr.opt_d.record.ema_margin)) < 2.5
    with ctx(), torch.no_grad():
        scores = disc(real)
        assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
