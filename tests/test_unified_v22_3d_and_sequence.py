"""CPU contract, invariance, semantic-control, and continuation tests for unified_v22 (3D tensors & F1-F5)."""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
import subprocess

import pytest
import torch
from torch import nn
import torch.nn.functional as F

import particlegan
from particlegan import (
    DEFAULT_RECIPE,
    GANTrainer,
    MoGParticlePrior,
    UnifiedV22CriticPenalty,
    UnifiedV22GANLoss,
    UnifiedV22Optimizer,
    UnifiedV22PriorRegularizer,
    UnifiedV22StepRecord,
    bind_formulation_records,
    get_recipe,
    init,
)
from particlegan._unified_v22 import (
    UnifiedV22CondFiberBank,
    _compute_critic_cap,
    _is_2d_image_spatial,
    collect_conv1d_layouts,
    collect_conv_layouts,
)
from particlegan._unified_v22.critic import _UnifiedV22ObserverStepRecord
from experiments.forge.clockfree import source_audit


REPO_ROOT = Path(__file__).resolve().parents[1]


class _CompactRoPETransformerCritic(nn.Module):
    """Zero-norm 1D-RoPE Sequence Transformer critic (0 Conv2d, 0 norms, native [B, L, D] or flat [B, D])."""

    def __init__(self, seq_len: int, feat_dim: int, d_model: int = 64, n_heads: int = 4, vocab: int = 32):
        super().__init__()
        self.seq_len = int(seq_len)
        self.feat_dim = int(feat_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.in_proj = nn.Linear(feat_dim, d_model)
        self.ctx_emb = nn.Embedding(vocab, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, 1)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, L, Dh]
        seq_l = x.shape[2]
        half = self.head_dim // 2
        pos = torch.arange(seq_l, device=x.device, dtype=x.dtype).unsqueeze(1)
        freq = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / max(1, half)
        ).unsqueeze(0)
        ang = pos * freq
        cos = ang.cos()[None, None, :, :]
        sin = ang.sin()[None, None, :, :]
        x0, x1 = x[..., :half], x[..., half : 2 * half]
        return torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        b = x.shape[0]
        if x.ndim == 2:
            x = x.view(b, self.seq_len, self.feat_dim)
        h = self.in_proj(x)
        if ctx is not None:
            c_emb = self.ctx_emb(ctx.long().clamp(0, self.ctx_emb.num_embeddings - 1)).mean(dim=1, keepdim=True)
            h = h + c_emb
        qkv = self.qkv(h).view(b, self.seq_len, 3, self.n_heads, self.head_dim)
        q = self._apply_rope(qkv[:, :, 0].transpose(1, 2))
        k = self._apply_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        h = h + self.out_proj(attn.transpose(1, 2).reshape(b, self.seq_len, self.d_model))
        return self.head(F.silu(h).mean(dim=1)).squeeze(-1)


class _LinearOrthogonalCritic(nn.Module):
    """Exact linear critic D(x, ctx) = <w, x> + <e(ctx), 1> whose x-gradient is constant w."""

    def __init__(self, w: torch.Tensor, vocab: int = 256):
        super().__init__()
        self.w = nn.Parameter(w.detach().clone().float())
        self.emb = nn.Embedding(vocab, 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(x.shape[0], -1)
        c_term = self.emb(ctx.long().clamp(0, self.emb.num_embeddings - 1)).mean(dim=1).squeeze(-1)
        return (xf * self.w.unsqueeze(0)).sum(dim=-1) + c_term


class _Isomorphic3DConv1dNet(nn.Module):
    """3D [B, 16, 16] Conv1d(k=1) + RMSNorm + SiLU network (isomorphic to _Isomorphic2DLinearNet)."""

    def __init__(self, seq_len: int = 16, ch: int = 16, hidden: int = 24, out_scalar: bool = False):
        super().__init__()
        self.seq_len = seq_len
        self.ch = ch
        self.out_scalar = out_scalar
        self.c1 = nn.Conv1d(ch, hidden, kernel_size=1)
        self.n1 = nn.RMSNorm(hidden)
        self.c2 = nn.Conv1d(hidden, ch, kernel_size=1)
        self.readout = nn.Linear(seq_len * ch, 1) if out_scalar else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input/output: [B, L, C]; apply Conv1d(k=1) along C by transposing (1, 2).
        h = self.c1(x.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.n1(h))
        y = self.c2(h.transpose(1, 2)).transpose(1, 2)
        if self.readout is not None:
            return self.readout(y.reshape(x.shape[0], -1)).squeeze(-1)
        return y


class _Isomorphic2DLinearNet(nn.Module):
    """Flat [B, 256] Linear + RMSNorm + SiLU twin isomorphic to _Isomorphic3DConv1dNet."""

    def __init__(self, seq_len: int = 16, ch: int = 16, hidden: int = 24, out_scalar: bool = False):
        super().__init__()
        self.seq_len = seq_len
        self.ch = ch
        self.out_scalar = out_scalar
        self.l1 = nn.Linear(ch, hidden)
        self.n1 = nn.RMSNorm(hidden)
        self.l2 = nn.Linear(hidden, ch)
        self.readout = nn.Linear(seq_len * ch, 1) if out_scalar else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = self.l1(x.view(b, self.seq_len, self.ch))
        h = F.silu(self.n1(h))
        y = self.l2(h).reshape(b, self.seq_len * self.ch)
        if self.readout is not None:
            return self.readout(y).squeeze(-1)
        return y


def _sync_isomorphic_weights(net3d: _Isomorphic3DConv1dNet, net2d: _Isomorphic2DLinearNet) -> None:
    with torch.no_grad():
        net2d.l1.weight.copy_(net3d.c1.weight.squeeze(-1))
        net2d.l1.bias.copy_(net3d.c1.bias)
        net2d.n1.weight.copy_(net3d.n1.weight)
        net2d.l2.weight.copy_(net3d.c2.weight.squeeze(-1))
        net2d.l2.bias.copy_(net3d.c2.bias)
        if net3d.readout is not None and net2d.readout is not None:
            net2d.readout.weight.copy_(net3d.readout.weight)
            net2d.readout.bias.copy_(net3d.readout.bias)


def test_v22_isolation_clockfree_and_zero_forbidden_ops():
    assert DEFAULT_RECIPE == "unified_v22"
    recipe = get_recipe("unified_v22")
    assert recipe.critic_formulation == "unified_v22"
    assert recipe.optimizer_family == "unified_v22_equil"
    assert recipe.prior_regularizer == "unified_v22"
    assert recipe.rhbi_self_coupling == "feydy_atomic_v22"

    # Clock-free audit clean and covers all 11 particlegan/_unified_v22/*.py files
    audit = source_audit(recipe.to_dict(), {})
    assert audit["unexplained_clock_dependencies"] == [], f"clockfree audit failed: {audit}"
    v22_dir = REPO_ROOT / "particlegan" / "_unified_v22"
    py_files = sorted(v22_dir.glob("*.py"))
    assert len(py_files) == 11
    for path in py_files:
        rel = f"particlegan/_unified_v22/{path.name}"
        assert rel in audit["source_sha256"], f"missing from clockfree source_audit: {rel}"

    # Zero forbidden autograd.grad / svd / eigh / pinv calls in particlegan/_unified_v22/
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv"}
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in forbidden_attrs:
                    raise AssertionError(f"forbidden op {node.func.attr} in {path.name}:{node.lineno}")
                if node.func.attr == "grad" and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "autograd":
                    raise AssertionError(f"forbidden autograd.grad in {path.name}:{node.lineno}")

    # Byte-identity of _unified_v21 and _unified_v20 against origin/develop when git is available
    res = subprocess.run(
        ["git", "diff", "--name-only", "origin/develop", "--", "particlegan/_unified_v21", "particlegan/_unified_v20"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        assert res.stdout.strip() == "", f"legacy unified packages modified: {res.stdout}"


def test_f1_discrete_multitoken_routing_and_cond_ot_weight_zero():
    torch.manual_seed(0)
    b, seq_len, feat_d = 16, 16, 16
    dim = seq_len * feat_d  # 256 <= 1024

    # Construct real & fake with critic weight w strictly orthogonal to every row diff_flat[i] = fake[i] - real[i]
    real = torch.randn(b, seq_len, feat_d)
    fake_base = torch.randn(b, seq_len, feat_d)
    diff_flat = (fake_base - real).reshape(b, dim)
    q_basis, _ = torch.linalg.qr(diff_flat.T)  # [dim, b] orthonormal basis for span(diff_flat)
    w = torch.randn(dim)
    w = w - q_basis @ (q_basis.T @ w)
    w = w / w.norm()

    # 1. High-cardinality multi-token context_ids: int64[B, 128] (genuinely unique rows -> mask_xx_offdiag == 0)
    ctx_hc = torch.randint(0, 256, (b, 128), dtype=torch.long)
    ctx_hc[:, 0] = torch.arange(b, dtype=torch.long)
    D_hc = _LinearOrthogonalCritic(w, vocab=256)
    recipe_hc = get_recipe("unified_v22", batch_size=b)
    g_dummy = nn.Linear(4, dim)
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.1)
    _, opt_d = recipe_hc.make_optimizers(g_dummy, D_hc, prior)
    loss_fn = recipe_hc.make_loss()
    assert isinstance(loss_fn, UnifiedV22GANLoss)
    bind_formulation_records(recipe_hc, opt_d, loss_fn)

    # d_loss must apply exact 0.50 paired relativistic blend
    d_real_s = D_hc(real, ctx_hc)
    d_fake_s = D_hc(fake_base.detach(), ctx_hc)
    d_loss_val = loss_fn.d_loss(d_real_s, d_fake_s)
    base_d = F.softplus(-d_real_s).mean() + F.softplus(d_fake_s).mean()
    pair_d = F.softplus(d_fake_s - d_real_s).mean()
    expected_d = 0.5 * base_d + 0.5 * pair_d
    assert torch.allclose(d_loss_val, expected_d, atol=1e-5), f"d_loss={d_loss_val} vs expected={expected_d}"

    # g_loss under default cond_ot_weight=1.5 on high-card discrete cond:
    # must NOT hijack into 1-to-1 regression fake[i] -> real[i], and must be STRICTLY invariant to permuting real!
    fake_req = fake_base.clone().requires_grad_(True)
    d_f = D_hc(fake_req, ctx_hc)
    d_r = D_hc(real, ctx_hc)
    g_loss_val = loss_fn.g_loss(d_f, d_r)
    g_loss_val.backward()
    g_grad = fake_req.grad.reshape(b, dim).clone()
    neg_d_grad = (-w).unsqueeze(0).expand(b, dim)
    cos_regress = F.cosine_similarity(g_grad.reshape(-1), diff_flat.reshape(-1), dim=0).item()
    assert abs(cos_regress) < 0.05, f"Regression hijack detected: cos(g_grad, fake-real)={cos_regress}"
    # Verify exact real-permutation invariance of the unmasked marginal energy term (zero 1-to-1 pairing!)
    from particlegan._unified_v22 import unmasked_marginal_energy_loss

    perm_r = torch.roll(torch.arange(b, dtype=torch.long), shifts=3)
    xf_p1 = fake_base.clone().requires_grad_(True)
    xf_p2 = fake_base.clone().requires_grad_(True)
    me1 = unmasked_marginal_energy_loss(xf_p1, real, weight=0.375)
    me2 = unmasked_marginal_energy_loss(xf_p2, real[perm_r], weight=0.375)
    me1.backward()
    me2.backward()
    assert torch.allclose(me1, me2, atol=1e-6, rtol=1e-6), f"unmasked_marginal_energy_loss not perm-invariant: {me1} vs {me2}"
    assert torch.allclose(xf_p1.grad, xf_p2.grad, atol=1e-6, rtol=1e-6), "unmasked_marginal_energy_loss grad not perm-invariant"

    # Also verify high-card discrete cond with rhbi_cond_ot_weight=0.0 produces PURE critic gradient (exact 0 marginal term)
    D_hc0 = _LinearOrthogonalCritic(w, vocab=256)
    recipe_hc0 = get_recipe("unified_v22", batch_size=b, rhbi_cond_ot_weight=0.0)
    _, opt_d_hc0 = recipe_hc0.make_optimizers(g_dummy, D_hc0, prior)
    loss_hc0 = recipe_hc0.make_loss()
    bind_formulation_records(recipe_hc0, opt_d_hc0, loss_hc0)
    fake_hc0 = fake_base.clone().requires_grad_(True)
    df_hc0 = D_hc0(fake_hc0, ctx_hc)
    dr_hc0 = D_hc0(real, ctx_hc)
    g_hc0 = loss_hc0.g_loss(df_hc0, dr_hc0)
    expected_g_hc0 = F.softplus(dr_hc0.detach() - df_hc0).mean()
    assert torch.allclose(g_hc0, expected_g_hc0, atol=1e-6, rtol=1e-6), (
        f"Expected exact 0.0 marginal energy when cond_ot_weight=0: g={g_hc0.item()} vs rel={expected_g_hc0.item()}"
    )
    g_hc0.backward()
    per_row_cos_hc0 = F.cosine_similarity(fake_hc0.grad.reshape(b, dim), neg_d_grad, dim=-1)
    assert float(per_row_cos_hc0.min().item()) > 0.9999, (
        f"Expected pure critic direction on high-card discrete cond when cond_ot_weight=0, got min={per_row_cos_hc0.min().item()}"
    )

    # Verify subspace-split unmasked_marginal_energy_loss on low-rank 128D target (invariance to perm/rot/scale/shift/3D)
    torch.manual_seed(31)
    basis4, _ = torch.linalg.qr(torch.randn(128, 4))
    y_sub = (torch.randn(32, 4) @ basis4.T)
    x_sub = (torch.randn(32, 4) @ basis4.T) + 0.1 * torch.randn(32, 128)
    l_base_sub = unmasked_marginal_energy_loss(x_sub, y_sub)
    l_perm_sub = unmasked_marginal_energy_loss(x_sub, y_sub[torch.randperm(32)])
    l_3d_sub = unmasked_marginal_energy_loss(x_sub.view(32, 16, 8), y_sub.view(32, 16, 8))
    l_shift_sub = unmasked_marginal_energy_loss(x_sub + 50.0, y_sub + 50.0)
    l_scale_sub = unmasked_marginal_energy_loss(x_sub * 17.0, y_sub * 17.0)
    q_rot, _ = torch.linalg.qr(torch.randn(128, 128))
    l_rot_sub = unmasked_marginal_energy_loss(x_sub @ q_rot, y_sub @ q_rot)
    for tag_inv, val_inv in (
        ("perm", l_perm_sub),
        ("3d", l_3d_sub),
        ("shift", l_shift_sub),
        ("scale", l_scale_sub),
        ("rot", l_rot_sub),
    ):
        assert torch.allclose(l_base_sub, val_inv, atol=1e-4, rtol=1e-4), (
            f"subspace unmasked_marginal_energy_loss broke {tag_inv} invariance: {l_base_sub} vs {val_inv}"
        )

    # Semantic control: verify unified_v21 DID suffer the 1-to-1 regression hijack on these exact inputs
    D_v21 = _LinearOrthogonalCritic(w, vocab=256)
    recipe_v21 = get_recipe("unified_v21", batch_size=b)
    _, opt_d_v21 = recipe_v21.make_optimizers(g_dummy, D_v21, prior)
    loss_v21 = recipe_v21.make_loss()
    bind_formulation_records(recipe_v21, opt_d_v21, loss_v21)
    fake_v21 = fake_base.clone().requires_grad_(True)
    loss_v21.g_loss(D_v21(fake_v21, ctx_hc), D_v21(real, ctx_hc)).backward()
    cos_regress_v21 = F.cosine_similarity(fake_v21.grad.reshape(-1), diff_flat.reshape(-1), dim=0).item()
    assert cos_regress_v21 > 0.90, f"Semantic control failed: expected v21 hijack > 0.90, got {cos_regress_v21}"

    # 2. Low-cardinality K=4 discrete cond with rhbi_cond_ot_weight=0.0 MUST also respect cond_ot_weight=0.0!
    ctx_lc = (torch.arange(b, dtype=torch.long) % 4).unsqueeze(1)
    D_zero = _LinearOrthogonalCritic(w, vocab=16)
    recipe_zero = get_recipe("unified_v22", batch_size=b, rhbi_cond_ot_weight=0.0)
    _, opt_d_z = recipe_zero.make_optimizers(g_dummy, D_zero, prior)
    loss_zero = recipe_zero.make_loss()
    bind_formulation_records(recipe_zero, opt_d_z, loss_zero)
    fake_z = fake_base.clone().requires_grad_(True)
    g_loss_z = loss_zero.g_loss(D_zero(fake_z, ctx_lc), D_zero(real, ctx_lc))
    g_loss_z.backward()
    per_row_cos_z = F.cosine_similarity(fake_z.grad.reshape(b, dim), neg_d_grad, dim=-1)
    assert float(per_row_cos_z.min().item()) > 0.9999, f"cond_ot_weight=0.0 ignored on discrete cond: min_cos={per_row_cos_z.min().item()}"

    # 3. Low-cardinality K=4 with default cond_ot_weight=1.5 MUST still exercise non-degenerate intra-class t1c!
    D_lc = _LinearOrthogonalCritic(w, vocab=16)
    recipe_lc = get_recipe("unified_v22", batch_size=b)
    _, opt_d_lc = recipe_lc.make_optimizers(g_dummy, D_lc, prior)
    loss_lc = recipe_lc.make_loss()
    bind_formulation_records(recipe_lc, opt_d_lc, loss_lc)
    fake_lc = fake_base.clone().requires_grad_(True)
    g_loss_lc = loss_lc.g_loss(D_lc(fake_lc, ctx_lc), D_lc(real, ctx_lc))
    g_loss_lc.backward()
    per_row_cos_lc = F.cosine_similarity(fake_lc.grad.reshape(b, dim), neg_d_grad, dim=-1)
    assert float(per_row_cos_lc.min().item()) < 0.99, "Low-cardinality K=4 discrete conditioning unexpectedly bypassed intra-class t1c"

    # 4. Regression control (unconditioned discrete-prior collapsed batch): exact unified_v21 parity (singleton guard checks mask_xx, not eff_mask_xx)
    x_r_unc = torch.randn(b, 16)
    x_f_col = torch.randn(1, 16).expand(b, 16).clone()
    d_f_unc = torch.randn(b)
    d_r_unc = torch.randn(b)
    rec_v21_u = get_recipe("unified_v21", batch_size=b)
    rec_v22_u = get_recipe("unified_v22", batch_size=b)
    l21_u = rec_v21_u.make_loss().t1c
    l22_u = rec_v22_u.make_loss().t1c
    r21_u = particlegan._unified_v21.critic._UnifiedV21ObserverStepRecord()
    r22_u = _UnifiedV22ObserverStepRecord()
    l21_u._discrete_prior_step = True
    l22_u._discrete_prior_step = True
    xf21 = x_f_col.clone().requires_grad_(True)
    xf22 = x_f_col.clone().requires_grad_(True)
    loss21_u, _ = l21_u(xf21, x_r_unc, d_f_unc, d_r_unc, record=r21_u)
    loss22_u, _ = l22_u(xf22, x_r_unc, d_f_unc, d_r_unc, record=r22_u)
    loss21_u.backward()
    loss22_u.backward()
    assert math.isclose(float(loss21_u.item()), float(loss22_u.item()), rel_tol=1e-6, abs_tol=1e-6), (
        f"Unconditioned discrete-prior collapsed batch diverged from v21: v22={loss22_u.item()} vs v21={loss21_u.item()}"
    )
    assert torch.allclose(xf22.grad, xf21.grad, atol=1e-6, rtol=1e-6), (
        f"Unconditioned discrete-prior grad diverged from v21: max_diff={(xf22.grad - xf21.grad).abs().max().item()}"
    )

    # 5. Conditioned t1c 100%-slack high-radius non-blowup (vs v21 unbounded linear blowup) + equilibrium slope parity
    torch.manual_seed(23)
    cls_hr = (torch.arange(b, dtype=torch.long) % 4).unsqueeze(1)
    centers_4 = torch.randn(4, 128) * 3.0  # dim=128 > 64 (discrete_cond_fiber_energy_loss inactive -> pure t1c slack)
    y_hr = centers_4[cls_hr.squeeze(1)] + torch.randn(b, 128) * 0.05  # tight intra-class ell << ||x - y||
    x_hr_far = y_hr + 25.0  # ||x - y|| >> ell -> 100% slack (P_xy_act ~ 0)
    d_r_pos = torch.full((b,), -5.0)
    d_f_pos_21 = torch.full((b,), 5.0, requires_grad=True)  # large positive d_fake_tilde = +5.0
    d_f_pos_22 = torch.full((b,), 5.0, requires_grad=True)
    l21_s = get_recipe("unified_v21", batch_size=b).make_loss().t1c
    l22_s = get_recipe("unified_v22", batch_size=b).make_loss().t1c
    v21_sl, _ = l21_s(x_hr_far.clone().requires_grad_(True), y_hr, d_f_pos_21, d_r_pos, cond_fake=cls_hr, cond_real=cls_hr)
    v22_sl, _ = l22_s(x_hr_far.clone().requires_grad_(True), y_hr, d_f_pos_22, d_r_pos, cond_fake=cls_hr, cond_real=cls_hr)
    v21_sl.backward()
    v22_sl.backward()
    # v21 suffers unbounded negative linear loss and full unattenuated outward gradient even at d_fake_tilde = +5.0
    assert float(v21_sl.item()) < -1.0, f"Expected v21 negative linear slack, got {v21_sl.item()}"
    assert float(v22_sl.item()) >= 0.0, f"Expected v22 non-negative bounded logistic slack, got {v22_sl.item()}"
    g21_mag = float(d_f_pos_21.grad.abs().mean().item())
    g22_mag = float(d_f_pos_22.grad.abs().mean().item())
    assert g22_mag < 0.05 * g21_mag, f"v22 conditioned slack gradient not damped at d_fake=+5: v22={g22_mag} vs v21={g21_mag}"

    # At equilibrium (d_fake_tilde == 0, low-radius cgan_overlapping_classes regime), v22 matches v21 first-order slope
    d_r_eq = torch.zeros(b)
    d_f_eq_21 = torch.zeros(b, requires_grad=True)
    d_f_eq_22 = torch.zeros(b, requires_grad=True)
    l21_s(x_hr_far.clone().requires_grad_(True), y_hr, d_f_eq_21, d_r_eq, cond_fake=cls_hr, cond_real=cls_hr)[0].backward()
    l22_s(x_hr_far.clone().requires_grad_(True), y_hr, d_f_eq_22, d_r_eq, cond_fake=cls_hr, cond_real=cls_hr)[0].backward()
    assert torch.allclose(d_f_eq_22.grad, d_f_eq_21.grad, atol=1e-4, rtol=1e-4), (
        f"Equilibrium conditioned slack slope mismatch: v22={d_f_eq_22.grad.mean()} vs v21={d_f_eq_21.grad.mean()}"
    )


def test_f2_scale_equivariant_saturation_and_critic_cap():
    # 1. _compute_critic_cap architecture checks
    mlp = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 1))
    assert _compute_critic_cap(mlp) == 0.0

    narrow_vit = _CompactRoPETransformerCritic(seq_len=16, feat_dim=16, d_model=32, n_heads=4)
    assert _compute_critic_cap(narrow_vit) == 0.0

    # Singleton [1, 128, 128] positional/mask parameter on a narrow ViT must NOT inflate _compute_critic_cap
    narrow_vit_pos = _CompactRoPETransformerCritic(seq_len=16, feat_dim=16, d_model=32, n_heads=4)
    narrow_vit_pos.pos_bias = nn.Parameter(torch.zeros(1, 128, 128))
    assert _compute_critic_cap(narrow_vit_pos) == 0.0

    wide_tf = _CompactRoPETransformerCritic(seq_len=16, feat_dim=16, d_model=128, n_heads=4)
    assert _compute_critic_cap(wide_tf) == pytest.approx(1.0)

    mid_tf = _CompactRoPETransformerCritic(seq_len=16, feat_dim=16, d_model=64, n_heads=4)
    assert 0.0 < _compute_critic_cap(mid_tf) < 1.0

    conv1d_wide = nn.Sequential(nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.SiLU(), nn.Conv1d(128, 1, kernel_size=1))
    assert _compute_critic_cap(conv1d_wide) == pytest.approx(1.0)

    # 2a. Exact degree-0 scale equivariance across 1e-4 .. 1e4 with FIXED default reg_kappa=1.0 via span_scale_sq
    recipe = get_recipe("unified_v22")
    energies_def = []
    for scale in (1e-4, 1.0, 22.6, 1e4):
        rec = _UnifiedV22ObserverStepRecord()
        rec.ema_data_scale = 23.35 * scale
        rec.ema_margin = 5.0
        rec.margin_initialized = True
        r_bar = 0.20 / scale  # constant normalized slope r_hat = r_bar * (23.35 * scale / 2.5) = 1.868 > 0.85
        rec.ema_grad_sq = r_bar * r_bar
        rec.grad_sq_initialized = True

        opt_d_stub = recipe.make_critic_optimizer(nn.Linear(4, 1))
        opt_d_stub.record = rec
        pen = UnifiedV22CriticPenalty(recipe, opt_d_stub)
        s_batch = torch.tensor(r_bar * r_bar, dtype=torch.float32)
        span_sq = torch.tensor((23.35 * scale / 2.5) ** 2, dtype=torch.float64)
        lam_eff = pen.regularizer._compute_zero_jensen_hill_lambda(
            s_batch, img_floor=0.0, coord_var=None, dim_data=545, span_scale_sq=span_sq
        )
        energies_def.append(float(lam_eff.item()) * (r_bar * r_bar))
    assert energies_def[1] > 0.50, f"Expected active span-normalized Hill energy on 545D high-slope critic, got {energies_def[1]}"
    for idx_s, sc_val in enumerate((1e-4, 1.0, 22.6, 1e4)):
        assert math.isclose(energies_def[idx_s], energies_def[1], rel_tol=1e-5, abs_tol=1e-6), (
            f"Scale equivariance mismatch at s={sc_val}: {energies_def}"
        )

    # 2b. End-to-end 3D [B, 32, 16] (512D) Transformer penalty equivariance:
    #     HR (22.6x) vs UR (1x), translation (x+100), orthogonal rotation (x@Q), and [B,32,16] <-> [B,512] layout!
    torch.manual_seed(41)
    b_eq, l_eq, d_eq = 16, 32, 16
    dim_eq = l_eq * d_eq
    x_ur = torch.randn(b_eq, l_eq, d_eq)
    xf_ur = torch.randn(b_eq, l_eq, d_eq)
    q_eq, _ = torch.linalg.qr(torch.randn(dim_eq, dim_eq))

    class _ScaleShiftRotCritic(nn.Module):
        def __init__(
            self,
            base: nn.Module,
            *,
            scale: float = 1.0,
            shift: float = 0.0,
            rot: torch.Tensor | None = None,
            out_shape: tuple[int, ...] | None = None,
        ):
            super().__init__()
            self.base = base
            self.scale = float(scale)
            self.shift = float(shift)
            self.rot = rot
            self.out_shape = (l_eq, d_eq) if out_shape is None else out_shape

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = (x.reshape(x.shape[0], -1) - self.shift) / self.scale
            if self.rot is not None:
                xf = xf @ self.rot.T
            return self.base(xf.view(x.shape[0], *self.out_shape))

    base_tf = _CompactRoPETransformerCritic(seq_len=l_eq, feat_dim=d_eq, d_model=64, n_heads=4)
    pen_vals_eq = {}
    for tag_eq, xr_c, xf_c, sc_c, sh_c, rot_c in (
        ("ur_3d", x_ur, xf_ur, 1.0, 0.0, None),
        ("hr_22.6x", x_ur * 22.6, xf_ur * 22.6, 22.6, 0.0, None),
        ("shift_100", x_ur + 100.0, xf_ur + 100.0, 1.0, 100.0, None),
        ("rot_Q", (x_ur.reshape(b_eq, dim_eq) @ q_eq).view(b_eq, l_eq, d_eq), (xf_ur.reshape(b_eq, dim_eq) @ q_eq).view(b_eq, l_eq, d_eq), 1.0, 0.0, q_eq),
        ("flat_2d", x_ur.reshape(b_eq, dim_eq), xf_ur.reshape(b_eq, dim_eq), 1.0, 0.0, None),
    ):
        d_wrap = _ScaleShiftRotCritic(copy.deepcopy(base_tf), scale=sc_c, shift=sh_c, rot=rot_c)
        rec_eq = get_recipe("unified_v22", batch_size=b_eq)
        opt_eq = rec_eq.make_critic_optimizer(d_wrap)
        pen_eq = rec_eq.make_critic_penalty(opt_eq)
        pen_eq.regularizer.h5_amort = False
        torch.manual_seed(777)
        _ = d_wrap(xr_c)
        _ = d_wrap(xf_c)
        pv_eq = pen_eq(d_wrap, xr_c, xf_c)
        pen_vals_eq[tag_eq] = float(pv_eq.item())
    # Exact single-draw equivariance for 22.6x scale, +100 translation, and [B,32,16] <-> [B,512] reshape:
    for tag_eq in ("hr_22.6x", "shift_100", "flat_2d"):
        assert math.isclose(pen_vals_eq[tag_eq], pen_vals_eq["ur_3d"], rel_tol=1e-4, abs_tol=1e-5), (
            f"End-to-end 3D Transformer penalty equivariance mismatch ({tag_eq}): {pen_vals_eq}"
        )
    # Exact O(d) rotation invariance of _highd_span_scale_sq_tensor:
    sp_ur, cv_ur = pen_eq.regularizer._highd_span_scale_sq_tensor(x_ur)
    sp_rot, cv_rot = pen_eq.regularizer._highd_span_scale_sq_tensor((x_ur.reshape(b_eq, dim_eq) @ q_eq).view(b_eq, l_eq, d_eq))
    assert torch.allclose(sp_ur, sp_rot, atol=1e-5, rtol=1e-5) and torch.allclose(cv_ur, cv_rot, atol=1e-5, rtol=1e-5)

    # 2c. Multi-step (5 steps, H5 amort ON, active Hill cap) exact HR(22.6x) vs UR(1x) & flat-2D step/weight equivariance
    base_tf_hi = copy.deepcopy(base_tf)
    with torch.no_grad():
        for p_hi in base_tf_hi.parameters():
            p_hi.mul_(2.0)
    x_ur_steps = [torch.randn(b_eq, l_eq, d_eq) for _ in range(5)]
    xf_ur_steps = [torch.randn(b_eq, l_eq, d_eq) for _ in range(5)]
    ms_traces: dict[str, list[tuple[float, bool]]] = {}
    ms_weights: dict[str, list[torch.Tensor]] = {}
    for tag_ms, sc_ms, flat_ms in (("ur_3d", 1.0, False), ("hr_22.6x", 22.6, False), ("flat_2d", 1.0, True)):
        d_ms = _ScaleShiftRotCritic(copy.deepcopy(base_tf_hi), scale=sc_ms, shift=0.0, rot=None)
        rec_ms = get_recipe("unified_v22", batch_size=b_eq)
        opt_ms = rec_ms.make_critic_optimizer(d_ms)
        pen_ms = rec_ms.make_critic_penalty(opt_ms)
        tr_vals: list[tuple[float, bool]] = []
        for st_i in range(5):
            torch.manual_seed(1000 + st_i)
            xr_s = x_ur_steps[st_i] * sc_ms
            xf_s = xf_ur_steps[st_i] * sc_ms
            if flat_ms:
                xr_s = xr_s.reshape(b_eq, dim_eq)
                xf_s = xf_s.reshape(b_eq, dim_eq)
            opt_ms.zero_grad(set_to_none=True)
            d_loss_ms = F.softplus(-d_ms(xr_s)).mean() + F.softplus(d_ms(xf_s)).mean()
            pv_ms = pen_ms(d_ms, xr_s, xf_s)
            (d_loss_ms + pv_ms).backward()
            opt_ms.step()
            tr_vals.append((float(pv_ms.item()), pen_ms.regularizer._last_image_grad_mode == "fwad_amort_skip"))
        ms_traces[tag_ms] = tr_vals
        ms_weights[tag_ms] = [p.detach().clone() for p in d_ms.parameters()]
    assert max(v[0] for v in ms_traces["ur_3d"]) > 0.05, f"Expected active Hill cap in multi-step check: {ms_traces['ur_3d']}"
    for tag_ms in ("hr_22.6x", "flat_2d"):
        assert [v[1] for v in ms_traces[tag_ms]] == [v[1] for v in ms_traces["ur_3d"]], f"H5 skip mismatch ({tag_ms})"
        max_p_ms = max(abs(a[0] - b[0]) for a, b in zip(ms_traces["ur_3d"], ms_traces[tag_ms]))
        max_w_ms = max(float((a - b).abs().max().item()) for a, b in zip(ms_weights["ur_3d"], ms_weights[tag_ms]))
        assert max_p_ms < 1e-5, f"Multi-step penalty equivariance mismatch ({tag_ms}): {max_p_ms}"
        assert max_w_ms < 1e-5, f"Multi-step weight equivariance mismatch ({tag_ms}): {max_w_ms}"

    # 2d. Sparse pm1 (dim=1152, R_centered=7.96, L_span=2.17, m=3.62) stays untouched (no over-damping)
    rec_pm1 = _UnifiedV22ObserverStepRecord()
    r_raw_pm1 = 2.17 / 7.96
    rec_pm1.ema_grad_sq = r_raw_pm1 * r_raw_pm1
    rec_pm1.grad_sq_initialized = True
    rec_pm1.ema_margin = 3.62
    rec_pm1.margin_initialized = True
    opt_pm1 = recipe.make_critic_optimizer(nn.Linear(4, 1))
    opt_pm1.record = rec_pm1
    pen_pm1 = UnifiedV22CriticPenalty(recipe, opt_pm1)
    lam_pm1 = float(
        pen_pm1.regularizer._compute_zero_jensen_hill_lambda(
            torch.tensor(r_raw_pm1 * r_raw_pm1),
            img_floor=0.0,
            coord_var=torch.tensor((7.96 * 7.96) / 1152.0, dtype=torch.float64),
            dim_data=1152,
            span_scale_sq=torch.tensor((7.96 / 2.5) ** 2, dtype=torch.float64),
        ).item()
    )
    assert 0.5 * lam_pm1 * (r_raw_pm1 * r_raw_pm1) < 0.005, f"pm1 over-damped at L_span=2.17: pen={0.5 * lam_pm1 * r_raw_pm1 ** 2}"

    # 3. Exact 0.00e+00 delta vs unified_v21 on dim <= 16 (grid100/rogue) AND 4D is_image_tensor (CIFAR-10)
    recipe_v21 = get_recipe("unified_v21")
    for label, dim_c, cv_c, r_bar_c, margin_c, img_fl_c in (
        ("cifar10_4d", 3072, 0.25, 0.40, 0.50, 0.005),
        ("cifar10_4d_highm", 3072, 0.25, 0.80, 4.00, 0.005),
        ("grid100_2d", 2, 28.125, 0.80, 0.50, 0.0),
        ("rogue_12d", 12, 0.80, 0.90, 2.00, 0.0),
    ):
        rec21 = particlegan._unified_v21.critic._UnifiedV21ObserverStepRecord()
        rec22 = _UnifiedV22ObserverStepRecord()
        for r_obj in (rec21, rec22):
            r_obj.ema_data_scale = math.sqrt(dim_c * cv_c)
            r_obj.ema_margin = margin_c
            r_obj.margin_initialized = True
            r_obj.ema_grad_sq = r_bar_c * r_bar_c
            r_obj.grad_sq_initialized = True
        opt21 = recipe_v21.make_critic_optimizer(nn.Linear(4, 1))
        opt22 = recipe.make_critic_optimizer(nn.Linear(4, 1))
        opt21.record = rec21
        opt22.record = rec22
        pen21 = particlegan.UnifiedV21CriticPenalty(recipe_v21, opt21)
        pen22 = UnifiedV22CriticPenalty(recipe, opt22)
        s_t = torch.tensor(r_bar_c * r_bar_c, dtype=torch.float32)
        cv_t = torch.tensor(cv_c, dtype=torch.float64)
        l21 = float(pen21.regularizer._compute_zero_jensen_hill_lambda(s_t, img_floor=img_fl_c, coord_var=cv_t).item())
        l22 = float(
            pen22.regularizer._compute_zero_jensen_hill_lambda(
                s_t, img_floor=img_fl_c, coord_var=cv_t, dim_data=dim_c, span_scale_sq=None
            ).item()
        )
        assert l22 == l21, f"{label} delta vs v21 non-zero: v22={l22} vs v21={l21}"

    # Full 3-step training parity (exact 0.00e+00 delta vs v21) on dim=2 (grid100 + fl_law44 1e-5/1e4), dim=12 (rogue), and 4D CIFAR-10
    for label_tr, shape_tr, scale_tr in (
        ("dim2_grid100", (16, 2), 1.0),
        ("dim2_fl_law44_1e-5", (16, 2), 1e-5),
        ("dim2_fl_law44_1e4", (16, 2), 1e4),
        ("dim12_rogue", (16, 12), 1.0),
        ("img4d_cifar", (16, 3, 8, 8), 1.0),
    ):
        is_4d = len(shape_tr) == 4
        z_d_tr = 4
        if is_4d:
            g_base = nn.Sequential(nn.Linear(z_d_tr, 3 * 8 * 8), nn.Unflatten(1, (3, 8, 8)))
            d_base = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SiLU(), nn.Flatten(), nn.Linear(8 * 8 * 8, 1))
        else:
            d_in_tr = shape_tr[1]
            g_base = nn.Sequential(nn.Linear(z_d_tr, 32), nn.SiLU(), nn.Linear(32, d_in_tr))
            d_base = nn.Sequential(nn.Linear(d_in_tr, 32), nn.SiLU(), nn.Linear(32, 1))
        init.deterministic_orthogonal_(g_base, seed=11)
        init.deterministic_orthogonal_(d_base, seed=12)
        r21_tr = get_recipe("unified_v21", batch_size=16, num_particles=32, z_dim=z_d_tr, training_precision="float32")
        r22_tr = get_recipe("unified_v22", batch_size=16, num_particles=32, z_dim=z_d_tr, training_precision="float32")
        p21_tr = r21_tr.make_prior()
        init.deterministic_orthogonal_(p21_tr, seed=13)
        p22_tr = copy.deepcopy(p21_tr)
        t21 = GANTrainer(r21_tr, copy.deepcopy(g_base), copy.deepcopy(d_base), prior=p21_tr, seed=0)
        t22 = GANTrainer(r22_tr, copy.deepcopy(g_base), copy.deepcopy(d_base), prior=p22_tr, seed=0)
        rng_tr = torch.Generator().manual_seed(55)
        for _ in range(3):
            xb_tr = torch.randn(shape_tr, generator=rng_tr) * scale_tr
            t21.step(xb_tr)
            t22.step(xb_tr)
        max_w_diff = max(
            float((p1 - p2).abs().max().item())
            for p1, p2 in list(zip(t21.G.parameters(), t22.G.parameters())) + list(zip(t21.D.parameters(), t22.D.parameters()))
        )
        assert max_w_diff == 0.0, f"{label_tr} diverged from unified_v21: max_diff={max_w_diff}"

    # 3b. Translation invariance (Principle A: x -> x + 100) on unconditioned MLP through _finish_vector_penalty
    torch.manual_seed(5)
    x_base = torch.randn(32, 2)
    x_shift = x_base + 100.0
    for margin_ti in (0.5, 5.0):
        vals_ti = []
        for x_cur, ds_cur in ((x_base, float(x_base.square().sum(dim=-1).mean().sqrt().item())),
                              (x_shift, float(x_shift.square().sum(dim=-1).mean().sqrt().item()))):
            rec_ti = _UnifiedV22ObserverStepRecord()
            rec_ti.ema_data_scale = ds_cur
            rec_ti.ema_margin = margin_ti
            rec_ti.margin_initialized = True
            rec_ti.ema_grad_sq = 0.5 * 0.5
            rec_ti.grad_sq_initialized = True
            opt_ti = recipe.make_critic_optimizer(nn.Linear(4, 1))
            opt_ti.record = rec_ti
            pen_ti = UnifiedV22CriticPenalty(recipe, opt_ti)
            d0 = torch.zeros(32, 1)
            sq0 = torch.full((32,), 0.25)
            pv, _ = pen_ti.regularizer._finish_vector_penalty(
                x_cur, d0, d0, sq0, sq0, None,
                coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased",
                is_conditioned=False, has_batchnorm=False,
            )
            vals_ti.append(float(pv.item()))
        assert math.isclose(vals_ti[0], vals_ti[1], rel_tol=1e-6, abs_tol=1e-7), (
            f"Translation invariance broken (x -> x+100, margin={margin_ti}): {vals_ti}"
        )

    # 4. Zero bias on stateless uninitialized mixed-AD call (grad_sq_initialized == False)
    rec_stateless = _UnifiedV22ObserverStepRecord()
    rec_stateless.ema_data_scale = 23.35
    rec_stateless.ema_margin = 10.0
    rec_stateless.margin_initialized = True
    rec_stateless.grad_sq_initialized = False
    opt_sl = recipe.make_critic_optimizer(nn.Linear(4, 1))
    opt_sl.record = rec_stateless
    pen_sl = UnifiedV22CriticPenalty(recipe, opt_sl)
    lam_sl = pen_sl.regularizer._compute_zero_jensen_hill_lambda(
        torch.tensor(0.50), img_floor=0.0, coord_var=None, dim_data=545, seed_on_uninit=False
    )
    assert float(lam_sl.item()) == 0.0

    # 5. Extreme high-scale (s=2e4) high-D attention critic penalty stays strictly positive and finite under span_scale_sq
    rec_big = _UnifiedV22ObserverStepRecord()
    rec_big.ema_data_scale = 2e4
    rec_big.ema_margin = 6.0
    rec_big.margin_initialized = True
    rec_big.ema_grad_sq = (5e-4) ** 2  # r_hat = 10.0 / 2.5 = 4.0 -> active span-normalized Hill cap
    rec_big.grad_sq_initialized = True
    d_big_att = _CompactRoPETransformerCritic(seq_len=4, feat_dim=8, d_model=32, n_heads=4)
    opt_big = recipe.make_critic_optimizer(d_big_att)
    opt_big.record = rec_big
    pen_big = UnifiedV22CriticPenalty(recipe, opt_big)
    x_r = torch.randn(8, 4, 8) * 2e4
    assert pen_big.regularizer._use_highd_span_norm(x_r, d_big_att) is True
    d_r = torch.zeros(8, 1)
    d_f = torch.zeros(8, 1)
    sq_r = torch.full((8,), 4.0)
    sq_f = torch.full((8,), 4.0)
    pen_val, _ = pen_big.regularizer._finish_vector_penalty(
        x_r, d_r, d_f, sq_r, sq_f, None,
        coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased",
        is_conditioned=False, has_batchnorm=False, critic_module=d_big_att,
    )
    assert float(pen_val.item()) > 0.0 and math.isfinite(float(pen_val.item()))

    # 6. Wave-1 F2 architecture scoping:
    #    - Zero-norm Attention critic (att=True, psn=False) & RoPE Transformer (att=True, psn=True) stay
    #      span-normalized with exact degree-0 scale equivariance (1x vs 22.6x).
    #    - Non-attention Branch-RMSNorm/ResBN MLP (psn=True, att=False, fl_law42 family) stays unscaled
    #      (use_span_norm=False) while retaining psn=True for Law 2.4 H5 cadence.
    #    - Plain/BN non-attention high-D MLP (dim=128, psn=False, att=False) matches unified_v21 bit-identically (0.00e+00).
    class _ZeroNormAttnCritic(nn.Module):
        def __init__(self, seq_len: int = 8, feat_dim: int = 8, d_model: int = 32):
            super().__init__()
            self.in_proj = nn.Linear(feat_dim, d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, 1)
            self.seq_len = seq_len
            self.d_model = d_model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x.reshape(x.shape[0], self.seq_len, -1))
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            a = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
            return self.out_proj((h + a).mean(dim=1))

    class _BranchRmsNormMlp(nn.Module):
        def __init__(self, dim: int = 128):
            super().__init__()
            self.stem = nn.Linear(dim, 64)
            self.fc1 = nn.Linear(64, 64)
            self.fc2 = nn.Linear(64, 64)
            self.head = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.stem(x.reshape(x.shape[0], -1)))
            b = F.rms_norm(self.fc2(F.silu(self.fc1(F.rms_norm(h, (h.shape[-1],))))), (h.shape[-1],))
            return self.head(h + 0.125 * b)

    class _LnAttnCritic(nn.Module):
        def __init__(self, seq_len: int = 8, feat_dim: int = 8, d_model: int = 32):
            super().__init__()
            self.in_proj = nn.Linear(feat_dim, d_model)
            self.norm = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out_proj = nn.Linear(d_model, 1)
            self.seq_len = seq_len

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(self.in_proj(x.reshape(x.shape[0], self.seq_len, -1)))
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            a = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
            return self.out_proj((h + a).mean(dim=1))

    for tag_sc, base_m in (
        ("zero_norm_attn", _ZeroNormAttnCritic()),
        ("ln_attn_tf", _LnAttnCritic()),
    ):
        init.deterministic_orthogonal_(base_m, seed=31)
        x_sc_base = torch.randn(16, 8, 8)
        xf_sc_base = torch.randn(16, 8, 8)
        pen_pair = []
        for s_mult in (1.0, 22.6):
            d_m = _ScaleShiftRotCritic(copy.deepcopy(base_m), scale=s_mult, shift=0.0, rot=None, out_shape=(8, 8))
            r_sc = get_recipe("unified_v22", batch_size=16)
            o_sc = r_sc.make_critic_optimizer(d_m)
            p_sc = r_sc.make_critic_penalty(o_sc)
            assert p_sc.regularizer._use_highd_span_norm(x_sc_base * s_mult, d_m) is True
            if tag_sc == "zero_norm_attn":
                assert o_sc.record._critic_has_attention is True and o_sc.record._critic_has_per_sample_norm is False
            else:
                assert o_sc.record._critic_has_attention is True and o_sc.record._critic_has_per_sample_norm is True
            torch.manual_seed(303)
            pv_sc = float(p_sc(d_m, x_sc_base * s_mult, xf_sc_base * s_mult).item())
            pen_pair.append(pv_sc)
        assert math.isclose(pen_pair[0], pen_pair[1], rel_tol=1e-5, abs_tol=1e-6), (
            f"{tag_sc} broke scale equivariance (1x vs 22.6x): {pen_pair}"
        )

    # Branch-RMSNorm / ResBN non-attention MLP (fl_law42): psn=True, att=False -> use_span_norm=False (no false damping!)
    d_resbn = _BranchRmsNormMlp(dim=128)
    r_rb = get_recipe("unified_v22", batch_size=16)
    o_rb = r_rb.make_critic_optimizer(d_resbn)
    p_rb = r_rb.make_critic_penalty(o_rb)
    assert o_rb.record._critic_has_per_sample_norm is True and o_rb.record._critic_has_attention is False
    assert p_rb.regularizer._use_highd_span_norm(torch.randn(16, 128), d_resbn) is False

    # Wide Conv1d(k=3) non-attention critic (dim=128, spatial_cap=1.0) with active Stage-2 Cov-R1 (lam_cap > 1)
    # must keep w_out >= 0.20 > 0 so outlier slopes are strictly penalized, never rewarded!
    d_c1d_wide = nn.Sequential(
        nn.Conv1d(8, 128, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv1d(128, 128, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv1d(128, 1, kernel_size=1),
    )
    for sc_c1d in (1.0, 5.0):
        rec_c1d = _UnifiedV22ObserverStepRecord()
        rec_c1d.ema_push_res = 0.05
        rec_c1d.p_mem = 0.50
        rec_c1d.ema_margin = 0.0
        rec_c1d.margin_initialized = True
        rec_c1d.ema_grad_sq = 0.04
        rec_c1d.grad_sq_initialized = True
        opt_c1d = recipe.make_critic_optimizer(d_c1d_wide)
        opt_c1d.record = rec_c1d
        pen_c1d = UnifiedV22CriticPenalty(recipe, opt_c1d)
        x_c1d = torch.randn(16, 8, 16) * sc_c1d
        assert rec_c1d._critic_spatial_cap == pytest.approx(1.0)
        assert rec_c1d._critic_has_attention is False
        assert pen_c1d.regularizer._use_highd_span_norm(x_c1d, d_c1d_wide) is False
        d0_c1d = torch.zeros(16, 1)
        sq_base_c1d = torch.full((16,), 0.04)
        sq_out_c1d = torch.full((16,), 10000.0)
        pv_c1d, _ = pen_c1d.regularizer._finish_vector_penalty(
            x_c1d, d0_c1d, d0_c1d, sq_base_c1d, sq_base_c1d, None,
            coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased",
            sq_outlier_r=sq_out_c1d, sq_outlier_f=sq_out_c1d,
            is_conditioned=False, has_batchnorm=False, critic_module=d_c1d_wide,
        )
        assert float(pv_c1d.item()) > 1000.0 and math.isfinite(float(pv_c1d.item())), (
            f"Wide Conv1d(k=3) outlier penalty went negative/non-penalizing at scale={sc_c1d}: {pv_c1d.item()}"
        )

    # Plain high-D (dim=128) non-attention non-PSN MLP matches unified_v21 exact 0.00e+00 over 5 training steps
    g_hd = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 128))
    d_hd = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
    init.deterministic_orthogonal_(g_hd, seed=41)
    init.deterministic_orthogonal_(d_hd, seed=42)
    r21_hd = get_recipe("unified_v21", batch_size=32, num_particles=32, z_dim=4, training_precision="float32")
    r22_hd = get_recipe("unified_v22", batch_size=32, num_particles=32, z_dim=4, training_precision="float32")
    p21_hd = r21_hd.make_prior()
    init.deterministic_orthogonal_(p21_hd, seed=43)
    t21_hd = GANTrainer(r21_hd, copy.deepcopy(g_hd), copy.deepcopy(d_hd), prior=p21_hd, seed=0)
    t22_hd = GANTrainer(r22_hd, copy.deepcopy(g_hd), copy.deepcopy(d_hd), prior=copy.deepcopy(p21_hd), seed=0)
    assert t22_hd.penalty.regularizer._use_highd_span_norm(torch.randn(32, 128), t22_hd.D) is False
    rng_hd = torch.Generator().manual_seed(44)
    for _ in range(5):
        xb_hd = torch.randn(32, 128, generator=rng_hd) * 0.40  # R_data ~ 4.53 (fl_law42 scale)
        t21_hd.step(xb_hd)
        t22_hd.step(xb_hd)
    max_hd_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in list(zip(t21_hd.G.parameters(), t22_hd.G.parameters())) + list(zip(t21_hd.D.parameters(), t22_hd.D.parameters()))
    )
    assert max_hd_diff == 0.0, f"Plain high-D MLP diverged from unified_v21: max_diff={max_hd_diff}"


def test_f3_nondegen_revival_gated_on_is_conditioned():
    recipe = get_recipe("unified_v22", rhbi_cond_ot_weight=0.0)
    torch.manual_seed(0)
    # Sparse 1536D target (coord_var ~ 0.01) with collapsed critic grad_norm = 0.016
    b, dim = 16, 1536
    x_r = torch.zeros(b, dim)
    for i in range(b):
        x_r[i, (i * 97) % dim : (i * 97) % dim + 16] = 1.0

    def _run_finish(*, is_conditioned: bool, has_batchnorm: bool) -> float:
        rec = _UnifiedV22ObserverStepRecord()
        assert rec.t1c_cond_initialized is False
        rec.ema_grad_sq = 0.016 * 0.016
        rec.grad_sq_initialized = True
        opt_r = recipe.make_critic_optimizer(nn.Linear(4, 1))
        opt_r.record = rec
        pen = UnifiedV22CriticPenalty(recipe, opt_r)
        d_zero = torch.zeros(b, 1)
        sq = torch.full((b,), 0.016 * 0.016, requires_grad=True)
        val, _ = pen.regularizer._finish_vector_penalty(
            x_r, d_zero, d_zero, sq, sq, None,
            coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased",
            is_conditioned=is_conditioned, has_batchnorm=has_batchnorm,
        )
        return float(val.item())

    # Conditioned non-BN must produce negative revival energy even though t1c_cond_initialized == False!
    val_cond = _run_finish(is_conditioned=True, has_batchnorm=False)
    assert val_cond < -1e-4, f"Expected negative revival penalty when conditioned non-BN collapsed, got {val_cond}"

    # Unconditioned and BN must stay strictly non-negative (lambda_floor only)
    val_uncond = _run_finish(is_conditioned=False, has_batchnorm=False)
    val_bn = _run_finish(is_conditioned=True, has_batchnorm=True)
    assert val_uncond > 0.0, f"Unconditioned should not fire revival floor: {val_uncond}"
    assert val_bn > 0.0, f"BatchNorm should not fire revival floor: {val_bn}"

    # Wave-1 F3 scoping: continuous-conditioned MLPs (t1c_cond_initialized=True, spatial_cap=0.0) retain v21's
    # 0.0155/0.0055/0.0010 thresholds (zero revival at lip_unb=0.0233 like bipolar_det, gentle 0.0010 cap at
    # lip_unb=0.0123 like highd_bank), whereas wide non-continuous-fiber vector critics (t1c_cond_initialized=False,
    # spatial_cap>0.0, like pm1) keep stronger 0.030/0.010/0.010 revival!
    d_mlp_f3 = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, 1))
    d_wide_f3 = _CompactRoPETransformerCritic(seq_len=16, feat_dim=32, d_model=128, n_heads=4)

    def _eval_revival(critic_mod: nn.Module, t1c_init: bool, slope: float, coord_var: float) -> float:
        rec_s = _UnifiedV22ObserverStepRecord()
        rec_s.t1c_cond_initialized = t1c_init
        rec_s.ema_grad_sq = slope * slope
        rec_s.grad_sq_initialized = True
        rec_s._ema_batch_size = 16.0
        opt_s = recipe.make_critic_optimizer(critic_mod)
        opt_s.record = rec_s
        pen_s = UnifiedV22CriticPenalty(recipe, opt_s)
        x_s = torch.randn(16, 512)
        x_s = x_s / x_s.var(dim=0, unbiased=False).mean().sqrt() * math.sqrt(coord_var)
        d0 = torch.zeros(16, 1)
        sq0 = torch.full((16,), slope * slope, requires_grad=True)
        val_s, _ = pen_s.regularizer._finish_vector_penalty(
            x_s, d0, d0, sq0, sq0, None,
            coefficient=1.0, eff_beta=12.0, collect_stats=False, grad_mode="fwad_debiased",
            is_conditioned=True, has_batchnorm=False, critic_module=critic_mod,
        )
        return float(val_s.item())

    # Healthy continuous-conditioned MLP at bipolar_det regime (lip_unb ~ 0.023 > 0.0155): strictly non-negative!
    v_bipolar = _eval_revival(d_mlp_f3, t1c_init=True, slope=0.022, coord_var=1.0)
    assert v_bipolar > 0.0, f"Healthy continuous MLP falsely triggered revival: {v_bipolar}"
    # Continuous-conditioned MLP at highd_bank regime (lip_unb ~ 0.0124 < 0.0155): gentle v21 cap (|revival| <= 0.0005)!
    v_highd = _eval_revival(d_mlp_f3, t1c_init=True, slope=0.012, coord_var=1.0)
    assert -0.0006 < v_highd < 0.0, f"Continuous MLP did not stay at gentle v21 revival cap: {v_highd}"
    # Wide non-continuous-fiber vector critic (like pm1) at bipolar_det lip_unb ~ 0.023 (< 0.030): active stronger revival!
    v_wide_disc = _eval_revival(d_wide_f3, t1c_init=False, slope=0.022, coord_var=1.0)
    assert v_wide_disc < -1e-3, f"Wide non-continuous-fiber vector critic failed stronger revival: {v_wide_disc}"


def test_f4_discrete_conditioned_thermal_settling_and_margin_guard():
    torch.manual_seed(0)
    b, seq_len, feat_d = 16, 16, 8  # dim=128 > 64 (crosses discrete_cond_fiber_energy_loss cutoff)

    for mode, ctx in (
        ("low_card", (torch.arange(b, dtype=torch.long) % 4).unsqueeze(1)),
        ("multi_token", torch.cat((torch.arange(b, dtype=torch.long).unsqueeze(1), torch.randint(0, 32, (b, 15), dtype=torch.long)), dim=1)),
    ):
        recipe = get_recipe("unified_v22", batch_size=b)
        D = _CompactRoPETransformerCritic(seq_len=seq_len, feat_dim=feat_d, d_model=32, n_heads=4)
        G_stub = nn.Linear(4, seq_len * feat_d)
        prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.1)
        _, opt_d = recipe.make_optimizers(G_stub, D, prior)
        loss_fn = recipe.make_loss()
        pen = recipe.make_critic_penalty(opt_d)
        bind_formulation_records(recipe, opt_d, loss_fn)
        rec = opt_d.record

        # 1. When |ema_margin| = 1.0 (D still separates c), marginal match must NOT cool prematurely!
        rec.ema_margin = 1.0
        rec.margin_initialized = True
        for _ in range(25):
            x_r = torch.randn(b, seq_len, feat_d)
            x_f = x_r.clone().detach().requires_grad_(True)
            loss_fn.g_loss(D(x_f, ctx), D(x_r, ctx))
        assert rec.t1c_thermal_initialized, f"{mode}: thermal observer did not initialize"
        assert rec._thermal_scale > 0.90, f"{mode}: premature cooling while |margin|=1.0: s={rec._thermal_scale}"

        # 2. Once |ema_margin| <= 0.02 (conditional Nash equilibrium) with matched distribution, thermal cools & settle_beta engages!
        rec.ema_margin = 0.01
        rec.margin_initialized = True
        for _ in range(40):
            x_r = torch.randn(b, seq_len, feat_d)
            x_f = x_r.clone().detach().requires_grad_(True)
            loss_fn.g_loss(D(x_f, ctx), D(x_r, ctx))
        assert rec._thermal_scale < 0.85, f"{mode}: thermal failed to cool at equilibrium: s={rec._thermal_scale}"
        assert pen.regularizer._compute_eff_beta() > recipe.ebi_beta, f"{mode}: settle_beta did not engage"

    # 3. Phase-6 F4 invariants:
    #    (a) discrete_cond_fiber_energy_loss on 64 < dim <= 1024 (dim=128) is rotation/scale/shift-invariant
    #        and bit-identical to unified_v21 on dim <= 64 (dim=16).
    from particlegan._unified_v22.fibers import discrete_cond_fiber_energy_loss as dcf_v22
    from particlegan._unified_v21.fibers import discrete_cond_fiber_energy_loss as dcf_v21
    from particlegan._unified_v22.obs_metric import _mode_conditioned_orthogonal_energy_loss

    torch.manual_seed(61)
    c4_64 = (torch.arange(32, dtype=torch.long) % 4).unsqueeze(1)
    xf_16, yr_16 = torch.randn(32, 16), torch.randn(32, 16)
    l22_16, r22_16 = dcf_v22(xf_16, yr_16, c4_64, c4_64)
    l21_16, r21_16 = dcf_v21(xf_16, yr_16, c4_64, c4_64)
    assert float((l22_16 - l21_16).abs().item()) <= 1e-6 and all(
        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(r22_16, r21_16)
    )

    xf_128, yr_128 = torch.randn(32, 128), torch.randn(32, 128)
    l128, r128 = dcf_v22(xf_128, yr_128, c4_64, c4_64)
    assert r128 is not None and float(l128.item()) > 0.0
    q128, _ = torch.linalg.qr(torch.randn(128, 128))
    l128_rot, _ = dcf_v22(xf_128 @ q128, yr_128 @ q128, c4_64, c4_64)
    l128_sc, _ = dcf_v22(xf_128 * 13.0, yr_128 * 13.0, c4_64, c4_64)
    l128_sh, _ = dcf_v22(xf_128 + 25.0, yr_128 + 25.0, c4_64, c4_64)
    assert torch.allclose(l128, l128_rot, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l128, l128_sc, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l128, l128_sh, atol=1e-4, rtol=1e-4)

    #    (b) Noiseless-subspace r_perp_rms vanishes smoothly while noisy-nuisance fl_law5b matches exact relative ratio
    z_par_t = torch.randn(32, 4) * 0.5
    ell_t = torch.tensor(0.5)
    xp_leak = torch.randn(32, 124) * (0.03 / math.sqrt(124.0))  # ~3% orthogonal leakage on noiseless subspace
    yp_zero = torch.zeros(32, 124)
    _, r_noiseless = _mode_conditioned_orthogonal_energy_loss(xp_leak, yp_zero, z_par_t, z_par_t, ell_t, ell_t)
    assert r_noiseless < 0.005, f"Noiseless subspace r_perp_rms exploded: {r_noiseless}"
    yp_noisy = torch.randn(32, 62) * 0.05  # exact fl_law5b nuisance (rms_y ~ 0.39 vs rms_par ~ 2.12 -> nuis_ratio ~ 0.186 >> 0.06)
    xp_noisy = torch.randn(32, 62) * 0.08
    z_par_law5b = torch.sign(torch.randn(32, 2)) * 1.5
    _, r_noisy = _mode_conditioned_orthogonal_energy_loss(xp_noisy, yp_noisy, z_par_law5b, z_par_law5b, ell_t, ell_t)
    rms_xn = float(xp_noisy.square().sum(dim=-1).mean().sqrt().item())
    rms_yn = float(yp_noisy.square().sum(dim=-1).mean().sqrt().item())
    assert math.isclose(r_noisy, abs(rms_xn - rms_yn) / rms_yn, rel_tol=1e-5, abs_tol=1e-6)

    #    (c) High-D discrete hollow=True P_xx conserves full repulsion mass (sum(P_xx_act) == sum(P_xy_act))
    t1c_h = get_recipe("unified_v22", batch_size=32).make_loss().t1c
    y_eq = torch.randn(32, 128) * 0.3
    c_eq = (torch.arange(32, dtype=torch.long) % 4).unsqueeze(1)
    mask_eq = t1c_h._discrete_pair_mask(c_eq, c_eq, 32, 32)
    ell_eq = torch.tensor(float(torch.cdist(y_eq, y_eq).median().item()))
    _, ch_xx = t1c_h._born_infeld_pair_fp32(y_eq, y_eq, ell_eq)
    z0 = torch.zeros(32)
    p_xx_hol = t1c_h._sinkhorn_slack(ch_xx, z0, z0, hollow=True, pair_mask=mask_eq)[:32, :32]
    p_xx_non = t1c_h._sinkhorn_slack(ch_xx, z0, z0, hollow=False, pair_mask=mask_eq)[:32, :32].clone()
    p_xx_non.fill_diagonal_(0.0)
    assert float(p_xx_hol.sum().item()) > 0.99 and float(p_xx_hol.sum().item()) > float(p_xx_non.sum().item()) + 0.15


def test_f5_attention_probe_continuity_and_exact_ror():
    torch.manual_seed(0)
    b = 16  # b_r + b_f = 32 >= 32
    recipe = get_recipe("unified_v22", batch_size=b)
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.1)
    G_stub = nn.Linear(4, 16)

    def _count_penalty_fwd_equiv(seq_len: int, feat_d: int, batch_sz: int) -> float:
        D = _CompactRoPETransformerCritic(seq_len=seq_len, feat_dim=feat_d, d_model=32, n_heads=4)
        _, opt_d = recipe.make_optimizers(G_stub, D, prior)
        pen = recipe.make_critic_penalty(opt_d)
        x_r = torch.randn(batch_sz, seq_len, feat_d)
        x_f = torch.randn(batch_sz, seq_len, feat_d)
        ctx = (torch.arange(batch_sz, dtype=torch.long) % 4).unsqueeze(1)
        # Prime live endpoints (just like d_loss)
        _ = D(x_r, ctx)
        _ = D(x_f, ctx)
        total_b = [0]
        h = D.register_forward_pre_hook(lambda _m, inp: total_b.__setitem__(0, total_b[0] + int(inp[0].shape[0])))
        try:
            p_val = pen(D, x_r, x_f, ctx)
            p_val.backward()
        finally:
            h.remove()
        return total_b[0] / float(batch_sz)

    # Below-cliff (dim=512 <= 1024) vs above-cliff (dim=1088 > 1024): identical k_probes=2 -> 4.0 batch-equiv fwds!
    fwd_512 = _count_penalty_fwd_equiv(64, 8, b)
    fwd_1088 = _count_penalty_fwd_equiv(64, 17, b)
    assert fwd_512 == pytest.approx(4.0, abs=0.01), f"Expected 4.0 batch-equiv probe fwds at dim=512, got {fwd_512}"
    assert fwd_1088 == pytest.approx(4.0, abs=0.01), f"Expected 4.0 batch-equiv probe fwds at dim=1088, got {fwd_1088}"
    assert fwd_512 / fwd_1088 <= 1.05

    # Small-batch attention (b_r+b_f = 8 or 16 < 32) keeps k_probes = 8 -> 16.0 batch-equiv fwds for high mixed-AD fidelity
    fwd_small = _count_penalty_fwd_equiv(16, 8, 4)
    fwd_b8 = _count_penalty_fwd_equiv(16, 8, 8)
    assert fwd_small == pytest.approx(16.0, abs=0.01), f"Expected k_probes=8 (16.0 equiv) at B=4, got {fwd_small}"
    assert fwd_b8 == pytest.approx(16.0, abs=0.01), f"Expected k_probes=8 (16.0 equiv) at B=8 (n_tot=16<32), got {fwd_b8}"

    # Exact-RoR mixed-AD faithfulness on 3D RoPE Transformer critic through PUBLIC pen(D, x_r, x_f, ctx) (dim=72 > 64)
    torch.manual_seed(17)
    seq_ror, feat_ror = 9, 8
    D_ror = _CompactRoPETransformerCritic(seq_len=seq_ror, feat_dim=feat_ror, d_model=16, n_heads=2)
    xr_ror = torch.randn(4, seq_ror, feat_ror)
    xf_ror = torch.randn(4, seq_ror, feat_ror)
    ctx_ror = (torch.arange(4, dtype=torch.long) % 4).unsqueeze(1)
    # Independent analytical reference oracle: exact ∇_θ (0.5 * (E[||∇_x D(x_r)||^2] + E[||∇_x D(x_f)||^2]))
    from torch.nn.attention import SDPBackend, sdpa_kernel

    D_ror.zero_grad(set_to_none=True)
    xr_ref = xr_ror.detach().clone().requires_grad_(True)
    xf_ref = xf_ror.detach().clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.MATH):
        dr_ref = D_ror(xr_ref, ctx_ror)
        df_ref = D_ror(xf_ref, ctx_ror)
        gr_ref = torch.autograd.grad(dr_ref.sum(), xr_ref, create_graph=True)[0]
        gf_ref = torch.autograd.grad(df_ref.sum(), xf_ref, create_graph=True)[0]
        exact_loss = 0.5 * (
            gr_ref.flatten(1).square().sum(dim=-1).mean() + gf_ref.flatten(1).square().sum(dim=-1).mean()
        )
        exact_loss.backward()
    exact_g = torch.cat(
        [p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in D_ror.parameters()]
    )
    assert float(exact_g.norm().item()) > 1e-4

    # Verify public pen(D_ror, xr_ror, xf_ror, ctx_ror) matches exact R1 in expectation (mean over 24 draws * k_probes=8 = 192 probes)
    # in BOTH pure floor (reg_kappa=100) AND active Hill-cap (reg_kappa=1.0, ema_grad_sq=1.5) regimes: cos >= 0.94 and Euler nr ~ 1.00!
    for regime_ror, r_kap_ror, ema_sq_ror in (("floor_only", 100.0, 0.01), ("active_hill_cap", 1.0, 1.5)):
        recipe_ror = get_recipe("unified_v22", batch_size=4, reg_kappa=r_kap_ror)
        _, opt_ror = recipe_ror.make_optimizers(G_stub, D_ror, prior)
        pen_ror = recipe_ror.make_critic_penalty(opt_ror)
        pen_ror.regularizer.gamma_gauge = 0.0  # isolate pure R1 mixed-AD term from mean-logit gauge anchor
        pen_ror.regularizer.h5_amort = False  # evaluate every trial without amortization skipping
        span_sq_ror, _ = pen_ror.regularizer._highd_span_scale_sq_tensor(xr_ror)
        span_sq_f = float(span_sq_ror.item())
        r_hat_ror = math.sqrt(ema_sq_ror * span_sq_f)
        ex_ror = max(0.0, r_hat_ror - 0.85 * r_kap_ror)
        hw_ror = max(0.30 * r_kap_ror, 1e-6)
        lam_cap_exp = (ex_ror * ex_ror / (ex_ror * ex_ror + hw_ror * hw_ror)) * span_sq_f
        w_sum_ror = float(pen_ror.regularizer.real_weight + pen_ror.regularizer.fake_weight)
        mult_exp = 0.5 * float(pen_ror.regularizer.coeff) * w_sum_ror * (
            lam_cap_exp + float(pen_ror.regularizer.lambda_floor) * span_sq_f
        )
        avg_g = torch.zeros_like(exact_g)
        n_trials = 24
        for _ in range(n_trials):
            opt_ror.record.ema_grad_sq = ema_sq_ror
            opt_ror.record.grad_sq_initialized = True
            opt_ror.record.ema_margin = 0.0
            opt_ror.record.margin_initialized = True
            opt_ror.record.ema_data_scale = 0.0
            D_ror.zero_grad(set_to_none=True)
            _ = D_ror(xr_ror, ctx_ror)
            _ = D_ror(xf_ror, ctx_ror)
            p_ror = pen_ror(D_ror, xr_ror, xf_ror, ctx_ror)
            p_ror.backward()
            g_trial = torch.cat(
                [p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in D_ror.parameters()]
            )
            assert torch.isfinite(g_trial).all()
            avg_g = avg_g + g_trial / float(n_trials)
        cos_ror = float(F.cosine_similarity(avg_g, exact_g, dim=0).item())
        nr_ror = float(avg_g.norm().item() / max(1e-12, mult_exp * float(exact_g.norm().item())))
        assert cos_ror >= 0.94, f"Public fwAD attention RoR ({regime_ror}) biased vs exact R1: cos={cos_ror}"
        assert 0.95 <= nr_ror <= 1.05, f"Public fwAD attention RoR ({regime_ror}) Euler norm ratio drifted: nr={nr_ror}"

    # Verify non-attention MLPs (both plain AND LayerNorm!) keep k_probes = 4 at dim=512 (8.0) and 2 at dim=1088 (4.0)
    class _CondMLP(nn.Module):
        def __init__(self, d: int, use_ln: bool = False):
            super().__init__()
            if use_ln:
                self.net = nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1))
            else:
                self.net = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 1))
            self.emb = nn.Embedding(4, 1)

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.net(x.reshape(x.shape[0], -1)).squeeze(-1) + self.emb(c.long().squeeze(-1)).squeeze(-1)

    for use_ln in (False, True):
        for dim_mlp, expected_equiv in ((512, 8.0), (1088, 4.0)):
            D_m = _CondMLP(dim_mlp, use_ln=use_ln)
            _, opt_m = recipe.make_optimizers(G_stub, D_m, prior)
            pen_m = recipe.make_critic_penalty(opt_m)
            xr_m = torch.randn(b, dim_mlp)
            xf_m = torch.randn(b, dim_mlp)
            c_m = (torch.arange(b, dtype=torch.long) % 4).unsqueeze(1)
            _ = D_m(xr_m, c_m)
            _ = D_m(xf_m, c_m)
            cnt = [0]
            hm = D_m.register_forward_pre_hook(lambda _m, inp: cnt.__setitem__(0, cnt[0] + int(inp[0].shape[0])))
            try:
                pen_m(D_m, xr_m, xf_m, c_m).backward()
            finally:
                hm.remove()
            assert cnt[0] / float(b) == pytest.approx(expected_equiv, abs=0.01), (
                f"MLP (use_ln={use_ln}, dim={dim_mlp}) probe count changed: got {cnt[0] / float(b)} vs {expected_equiv}"
            )

    # Single-call use_concat_highd on unconditioned [B=32, L=32, D=16] (dim=512, m_cnt*B*dim=49152 <= 131072) Transformer:
    # must execute EXACTLY 1 concatenated D forward call inside pen(D, x_r, x_f) (no 3x sequential checkpointing!)
    b_t3 = 32
    rec_t3 = get_recipe("unified_v22", batch_size=b_t3)
    D_t3 = _CompactRoPETransformerCritic(seq_len=32, feat_dim=16, d_model=64, n_heads=4)
    _, opt_t3 = rec_t3.make_optimizers(G_stub, D_t3, prior)
    pen_t3 = rec_t3.make_critic_penalty(opt_t3)
    xr_t3 = torch.randn(b_t3, 32, 16)
    xf_t3 = torch.randn(b_t3, 32, 16)
    _ = D_t3(xr_t3)
    _ = D_t3(xf_t3)
    call_shapes: list[int] = []
    h_t3 = D_t3.register_forward_pre_hook(lambda _m, inp: call_shapes.append(int(inp[0].shape[0])))
    try:
        p_t3 = pen_t3(D_t3, xr_t3, xf_t3)
        p_t3.backward()
    finally:
        h_t3.remove()
    assert len(call_shapes) == 1, f"Expected 1 concatenated fwAD D call on B=32,32x16 Transformer, got {len(call_shapes)}: {call_shapes}"
    assert call_shapes[0] in (2 * b_t3, 3 * b_t3), f"Unexpected concatenated batch size: {call_shapes}"


def test_3d_tensor_reshape_and_conv1d_parity_and_moe_independence():
    # 1. _is_2d_image_spatial distinguishes 3D sequences from 4D images, and obs_metric preserves 3D <-> 2D parity
    assert not _is_2d_image_spatial(torch.zeros(4, 256))
    assert not _is_2d_image_spatial(torch.zeros(4, 16, 16))
    assert not _is_2d_image_spatial(torch.zeros(4, 16, 1, 1))
    assert _is_2d_image_spatial(torch.zeros(4, 3, 16, 16))

    from particlegan._unified_v22.obs_metric import local_manifold_det_ratio

    torch.manual_seed(11)
    # 2D hyperplane embedded in 16D represented as [32, 4, 4] vs [32, 16]
    z_plane = torch.randn(32, 2)
    basis = torch.randn(2, 16)
    x_sing_2d = z_plane @ basis
    x_sing_3d = x_sing_2d.view(32, 4, 4)
    det_2d = local_manifold_det_ratio(x_sing_2d)
    det_3d = local_manifold_det_ratio(x_sing_3d)
    assert det_2d < 1e-3 and math.isclose(det_2d, det_3d, rel_tol=1e-6, abs_tol=1e-9), f"3D obs_metric mismatch: {det_3d} vs {det_2d}"

    # 2. Exact step-by-step parity between 3D [B, 16, 16] Conv1d(k=1) + RMSNorm and 2D [B, 256] Linear + RMSNorm
    torch.manual_seed(0)
    b, seq_len, ch, z_dim = 16, 16, 16, 16
    g3_in = nn.Linear(z_dim, seq_len * ch)
    g2_in = copy.deepcopy(g3_in)

    class _G3(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = g3_in
            self.body = _Isomorphic3DConv1dNet(seq_len, ch, hidden=24, out_scalar=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.body(self.inp(z).view(z.shape[0], seq_len, ch))

    class _G2(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = g2_in
            self.body = _Isomorphic2DLinearNet(seq_len, ch, hidden=24, out_scalar=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.body(self.inp(z))

    G3, G2 = _G3(), _G2()
    D3 = _Isomorphic3DConv1dNet(seq_len, ch, hidden=24, out_scalar=True)
    D2 = _Isomorphic2DLinearNet(seq_len, ch, hidden=24, out_scalar=True)
    _sync_isomorphic_weights(G3.body, G2.body)
    _sync_isomorphic_weights(D3, D2)

    recipe = get_recipe(
        "unified_v22",
        batch_size=b,
        num_particles=32,
        z_dim=z_dim,
        prior_kind="mog",
        training_precision="float32",
    )
    p3 = recipe.make_prior()
    p2 = copy.deepcopy(p3)
    tr3 = GANTrainer(recipe, G3, D3, prior=p3, seed=0)
    tr2 = GANTrainer(recipe, G2, D2, prior=p2, seed=0)

    # Verify Conv1d(k=1, groups=1) is registered in _conv_layouts (via collect_conv_layouts) and treated as non-spatial (== Linear)
    assert id(D3.c1.weight) in collect_conv_layouts((D3,))
    assert id(D3.c1.weight) in tr3.opt_d._conv_layouts
    assert not tr3.opt_d._is_spatial_conv(D3.c1.weight)
    conv1d_k3 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
    layouts_1d = collect_conv1d_layouts((conv1d_k3,))
    assert id(conv1d_k3.weight) in layouts_1d
    tr3.opt_d._conv_layouts.update(layouts_1d)
    assert tr3.opt_d._is_spatial_conv(conv1d_k3.weight)

    rng_data = torch.Generator().manual_seed(1234)
    for _ in range(4):
        batch_2d = torch.randn(b, seq_len * ch, generator=rng_data)
        batch_3d = batch_2d.view(b, seq_len, ch).clone()
        tr3.step(batch_3d)
        tr2.step(batch_2d)

    z_eval = torch.randn(8, z_dim, generator=rng_data)
    with torch.no_grad():
        out3 = G3(z_eval)
        out2 = G2(z_eval)
    assert out3.shape == (8, seq_len, ch)
    max_diff = float((out3.reshape(8, -1) - out2).abs().max().item())
    assert max_diff < 1e-4, f"3D Conv1d(k=1) vs 2D Linear parity diverged: max_diff={max_diff}"

    # 3. Batched 3D MoE expert weights [E, out, in] per-expert slice independence (generator Polar NS & critic Frobenius+S6)
    for role, betas in (("generator", (0.0, 0.999)), ("generator", (0.5, 0.999)), ("critic", (0.0, 0.999))):
        torch.manual_seed(7)
        w_base = nn.Parameter(torch.randn(4, 16, 32))
        w_pert = nn.Parameter(w_base.detach().clone())
        opt_base = UnifiedV22Optimizer(
            [{"params": [w_base], "role": role, "lr": 0.02, "betas": betas}],
            smoothing=0.0061,
            direction_blend=False,
        )
        opt_pert = UnifiedV22Optimizer(
            [{"params": [w_pert], "role": role, "lr": 0.02, "betas": betas}],
            smoothing=0.0061,
            direction_blend=False,
        )
        assert opt_base._is_batched_matrix_3d(w_base)
        for _ in range(3):
            g = torch.randn_like(w_base)
            g_p = g.clone()
            g_p[0] = g_p[0] * 100.0 + 5.0  # drastically perturb ONLY expert 0
            w_base.grad = g
            w_pert.grad = g_p
            opt_base.step()
            opt_pert.step()
        # Experts 1, 2, 3 must be BIT-IDENTICAL despite 100x perturbation to expert 0!
        assert torch.equal(w_base.detach()[1:], w_pert.detach()[1:]), (
            f"Cross-expert leakage detected on MoE 3D weights (role={role}, betas={betas}): "
            f"max_diff={(w_base.detach()[1:] - w_pert.detach()[1:]).abs().max().item()}"
        )
        # Expert 0 did change cleanly and remained finite
        assert torch.isfinite(w_base).all() and torch.isfinite(w_pert).all()

    # 4. Singleton-leading 3D (1, L, D) matrix (e.g. pos_emb, ctx_pos) exact Principle A parity with 2D (L, D)
    for role, betas in (("generator", (0.0, 0.999)), ("generator", (0.5, 0.999)), ("critic", (0.0, 0.999))):
        torch.manual_seed(19)
        w0 = torch.randn(16, 32) * 0.05
        w_3d = nn.Parameter(w0.unsqueeze(0).clone())
        w_2d = nn.Parameter(w0.clone())
        opt_3d = UnifiedV22Optimizer(
            [{"params": [w_3d], "role": role, "lr": 0.02, "betas": betas}],
            smoothing=0.0061,
            direction_blend=False,
        )
        opt_2d = UnifiedV22Optimizer(
            [{"params": [w_2d], "role": role, "lr": 0.02, "betas": betas}],
            smoothing=0.0061,
            direction_blend=False,
        )
        assert opt_3d._is_singleton_matrix_3d(w_3d)
        assert not opt_3d._is_batched_matrix_3d(w_3d)
        assert not opt_3d._is_contracting_critic_readout(w_3d)
        for _ in range(4):
            g2 = torch.randn_like(w_2d)
            w_2d.grad = g2
            w_3d.grad = g2.unsqueeze(0).clone()
            opt_2d.step()
            opt_3d.step()
        assert torch.allclose(w_3d.detach().squeeze(0), w_2d.detach(), atol=1e-6, rtol=1e-6), (
            f"(1, L, D) vs (L, D) parity mismatch (role={role}, betas={betas}): "
            f"max_diff={(w_3d.detach().squeeze(0) - w_2d.detach()).abs().max().item()}"
        )
        # Semantic control on generator Polar-NS: (1, L, D) moves >= 3x faster than v21's flattened (1, L*D) geometry
        if role == "generator":
            w_v21 = nn.Parameter(w0.unsqueeze(0).clone())
            opt_v21 = particlegan.UnifiedV21Optimizer(
                [{"params": [w_v21], "role": role, "lr": 0.02, "betas": betas}],
                smoothing=0.0061,
                direction_blend=False,
            )
            torch.manual_seed(19)
            _ = torch.randn(16, 32)
            for _ in range(4):
                w_v21.grad = torch.randn_like(w_2d).unsqueeze(0)
                opt_v21.step()
            move_v22 = float((w_3d.detach().squeeze(0) - w0).pow(2).mean().sqrt().item())
            move_v21 = float((w_v21.detach().squeeze(0) - w0).pow(2).mean().sqrt().item())
            assert move_v22 > 3.0 * move_v21, f"(1, L, D) failed to recover Polar-NS mobility vs v21: v22={move_v22} vs v21={move_v21}"
        # Fail-closed checkpoint rejection: batched (E, 1, 1) peak_rms_e must be rejected on (1, L, D) param
        sd_3d = copy.deepcopy(opt_3d.state_dict())
        pid_3d = sd_3d["param_groups"][0]["params"][0]
        sd_3d["state"][pid_3d]["peak_rms_e"] = torch.ones(1, 1, 1)
        with pytest.raises(ValueError, match="peak_rms_e"):
            opt_3d.validate_state_dict(sd_3d)


def test_v22_k1_checkpoint_preserves_exact_blend_statistics():
    """Reading or resuming a checkpoint must not regroup the accumulated ratios."""
    def optimizer(parameter):
        return UnifiedV22Optimizer(
            [dict(params=[parameter], lr=0.05, betas=(0.9, 0.999), role="generator", algorithm="unified_equil")],
            direction_blend=True, h1_h4=False, h3_pe=False, h6_event=False,
        )

    def run(split=None, *, restore=False):
        parameter = nn.Parameter(torch.tensor([[1.5, -0.7], [0.4, 2.1]], dtype=torch.float32))
        opt = optimizer(parameter)
        for index in range(10):
            # Vary the protected normal against a fixed update to make each
            # projection retain a different fraction of the displacement.
            parameter.grad = parameter.new_tensor([[-1.0, -2.0], [-3.0, -4.0 - index]])
            opt.bind_protected_from_grads(exact_single=False)
            parameter.grad = torch.ones_like(parameter)
            opt.step()
            if index + 1 == split:
                state = opt.state_dict()
                if restore:
                    parameter = nn.Parameter(parameter.detach().clone())
                    opt = optimizer(parameter)
                    opt.load_state_dict(state)
        return parameter.detach(), opt.state_dict()["unified_v22_equil"]["constraint_geometry"]

    expected, geometry = run()
    assert geometry["blend_stats"]["conflict_steps"] == 10
    assert geometry["blend_stats"]["retained_norm_ratio_sum"] > 0
    for split in (1, 5, 7):
        for restore in (False, True):
            actual, resumed_geometry = run(split, restore=restore)
            assert torch.equal(actual, expected)
            assert resumed_geometry == geometry


def test_fail_closed_v21_checkpoint_rejection_and_fresh_continuation():
    torch.manual_seed(0)
    b, seq_len, feat_d, z_dim = 16, 8, 8, 8

    class _SeqG(nn.Module):
        def __init__(self, expert_seed: int = 42):
            super().__init__()
            self.fc = nn.Linear(z_dim, seq_len * feat_d)
            g_exp = torch.Generator().manual_seed(expert_seed)
            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, feat_d, generator=g_exp) * 0.1)
            self.experts = nn.Parameter(torch.randn(4, feat_d, feat_d, generator=g_exp) * 0.2)
            self.conv = nn.Conv1d(feat_d, feat_d, kernel_size=3, padding=1)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.fc(z).view(z.shape[0], seq_len, feat_d) + self.pos_emb
            h = h + torch.einsum("bld,edc->blc", h, self.experts) / 4.0
            return self.conv(h.transpose(1, 2)).transpose(1, 2)

    def _make_trainer(recipe_name: str, *, expert_seed: int = 42):
        g = _SeqG(expert_seed=expert_seed)
        d = _CompactRoPETransformerCritic(seq_len=seq_len, feat_dim=feat_d, d_model=64, n_heads=4)
        init.deterministic_orthogonal_(g, seed=1, strict=False)
        init.deterministic_orthogonal_(d, seed=2)
        rec_cfg = get_recipe(recipe_name, batch_size=b, num_particles=32, z_dim=z_dim, training_precision="float32")
        prior = rec_cfg.make_prior()
        init.deterministic_orthogonal_(prior, seed=3)
        return GANTrainer(rec_cfg, g, d, prior=prior, seed=0)

    # 1. Fail-closed rejection of unified_v21 checkpoints by unified_v22 components
    tr_v21 = _make_trainer("unified_v21")
    tr_v22 = _make_trainer("unified_v22")
    assert isinstance(tr_v22.opt_d.record, _UnifiedV22ObserverStepRecord)
    assert UnifiedV22StepRecord is not None
    assert isinstance(tr_v22.prior_regularizer, UnifiedV22PriorRegularizer)
    tr_v21.step(torch.randn(b, seq_len, feat_d))
    tr_v22.step(torch.randn(b, seq_len, feat_d))

    with pytest.raises(ValueError):
        tr_v22.opt_g.load_state_dict(tr_v21.opt_g.state_dict())
    with pytest.raises(ValueError):
        tr_v22.opt_d.load_state_dict(tr_v21.opt_d.state_dict())
    with pytest.raises(ValueError):
        tr_v22.opt_d.record.load_state_dict(tr_v21.opt_d.record.state_dict())
    with pytest.raises(ValueError):
        tr_v22.prior_regularizer.load_state_dict(tr_v21.prior_regularizer.state_dict())
    bank_v21 = particlegan.UnifiedV21CondFiberBank()
    bank_v22 = UnifiedV22CondFiberBank()
    with pytest.raises(ValueError):
        bank_v22.load_packet(bank_v21.to_packet())

    # 1b. Fail-closed rejection of corrupted MoE E-dimension mismatches in peak_rms_e / m_scale
    bad_sd = copy.deepcopy(tr_v22.opt_g.state_dict())
    exp_pid = next(
        pid for grp in bad_sd["param_groups"] for pid in grp["params"]
        if isinstance(bad_sd["state"].get(pid), dict) and "peak_rms_e" in bad_sd["state"][pid]
    )
    bad_sd_env = copy.deepcopy(bad_sd)
    bad_sd_env["state"][exp_pid]["peak_rms_e"] = torch.ones(2, 1, 1)  # wrong E=2 for E=4 param
    with pytest.raises(ValueError, match="peak_rms_e"):
        tr_v22.opt_g.validate_state_dict(bad_sd_env)
    bad_sd_sc = copy.deepcopy(bad_sd)
    bad_sd_sc["state"][exp_pid]["m_scale"] = torch.ones(2, 1, 1)  # wrong E=2 for E=4 param
    with pytest.raises(ValueError, match="m_scale"):
        tr_v22.opt_g.validate_state_dict(bad_sd_sc)

    # 2. Exact fresh-object continuation across 4 + 4 steps on scaled 3D sequences (exercising MoE, Conv1d, Transformer, lam_sat/thermal)
    tr_full = _make_trainer("unified_v22")
    tr_split = _make_trainer("unified_v22")
    rng = torch.Generator().manual_seed(999)
    batches = [torch.randn(b, seq_len, feat_d, generator=rng) * 10.0 for _ in range(8)]

    for batch in batches[:4]:
        tr_full.step(batch)
        tr_split.step(batch)

    ckpt = tr_split.state_dict()
    tr_resumed = _make_trainer("unified_v22", expert_seed=9999)
    tr_resumed.load_state_dict(ckpt)

    for batch in batches[4:]:
        tr_full.step(batch)
        tr_resumed.step(batch)

    for (n1, p1), (n2, p2) in zip(tr_full.G.named_parameters(), tr_resumed.G.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"G continuation drift on {n1}"
    for (n1, p1), (n2, p2) in zip(tr_full.D.named_parameters(), tr_resumed.D.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"D continuation drift on {n1}"
    # Verify MoE 3D per-expert optimizer envelopes & observer record survived checkpointing intact
    exp_state_full = tr_full.opt_g.state[tr_full.G.experts]
    exp_state_res = tr_resumed.opt_g.state[tr_resumed.G.experts]
    assert torch.allclose(exp_state_full["peak_rms_e"], exp_state_res["peak_rms_e"], atol=1e-6)
    assert torch.allclose(exp_state_full["fast_rms_e"], exp_state_res["fast_rms_e"], atol=1e-6)
    assert math.isclose(tr_full.opt_d.record.ema_grad_sq, tr_resumed.opt_d.record.ema_grad_sq, rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(tr_full.opt_d.record._thermal_scale, tr_resumed.opt_d.record._thermal_scale, rel_tol=1e-6, abs_tol=1e-7)


def test_phase8_rmsnorm_disc_pmem_guard_hollow_subspace_vec_nondegen_and_sync_budget():
    from particlegan._unified_v21.obs_metric import (
        estimate_intrinsic_subspace as est_sub_v21,
        subspace_split_transport_loss as sstl_v21,
    )
    from particlegan._unified_v22.fibers import discrete_cond_fiber_energy_loss as dcf_v22
    from particlegan._unified_v22.obs_metric import (
        estimate_intrinsic_subspace as est_sub_v22,
        subspace_split_transport_loss as sstl_v22,
    )

    # 1. Custom *RMSNorm detection in _critic_has_per_sample_norm & uniform Law 2.4 H5 cadence (dim=384 vs dim=1152)
    class _CustomRMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

    class _CustomRMSNormSeqCritic(nn.Module):
        def __init__(self, seq_len: int, feat_dim: int, d_model: int = 64):
            super().__init__()
            self.proj = nn.Linear(feat_dim, d_model)
            self.norm = _CustomRMSNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out = nn.Linear(d_model, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(self.proj(x))
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            a = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
            return self.out((h + a).mean(dim=1)).squeeze(-1)

    G_stub = nn.Linear(4, 16)
    prior_stub = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.1)
    rec_p8 = get_recipe("unified_v22", batch_size=16)
    fwds_by_dim = {}
    for seq_l in (24, 72):  # dim=384 vs dim=1152
        D_rms = _CustomRMSNormSeqCritic(seq_l, 16, d_model=64)
        _, opt_rms = rec_p8.make_optimizers(G_stub, D_rms, prior_stub)
        pen_rms = rec_p8.make_critic_penalty(opt_rms)
        assert opt_rms.record._critic_has_per_sample_norm is True
        assert opt_rms.record._critic_has_batchnorm is False
        # Even when one arm has p_mem=1.0 and the other has p_mem=0.0, Law 2.4 disables H5 skip uniformly on both!
        opt_rms.record.p_mem = 1.0 if seq_l == 24 else 0.0
        opt_rms.record.ema_grad_sq = 0.05
        opt_rms.record.grad_sq_initialized = True
        xr = torch.randn(16, seq_l, 16)
        xf = torch.randn(16, seq_l, 16)
        cnt = [0]
        h = D_rms.register_forward_pre_hook(lambda _m, inp: cnt.__setitem__(0, cnt[0] + int(inp[0].shape[0])))
        try:
            for _ in range(4):
                _ = D_rms(xr)
                _ = D_rms(xf)
                pen_rms(D_rms, xr, xf).backward()
                D_rms.zero_grad(set_to_none=True)
        finally:
            h.remove()
        fwds_by_dim[seq_l] = cnt[0] / (4.0 * 16.0)
    assert math.isclose(fwds_by_dim[24], fwds_by_dim[72], rel_tol=1e-6), (
        f"Custom *RMSNorm Law 2.4 cadence mismatch across dim=384 vs 1152: {fwds_by_dim}"
    )

    class _InlineNormBlock(nn.Module):
        def __init__(self, d: int, *, use_norm: bool = True):
            super().__init__()
            self.lin = nn.Linear(d, d)
            if use_norm:
                self.scale = nn.Parameter(torch.ones(d))
            else:
                self.register_parameter("scale", None)

        def _norm(self, x: torch.Tensor) -> torch.Tensor:
            if self.scale is None:
                return x
            return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-5).rsqrt() * self.scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(self._norm(x))

    class _InlineNormCritic(nn.Module):
        def __init__(self, d: int, *, use_norm: bool):
            super().__init__()
            self.blk = _InlineNormBlock(d, use_norm=use_norm)
            self.out = nn.Linear(d, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(self.blk(x).mean(dim=1)).squeeze(-1)

    D_in_on = _InlineNormCritic(32, use_norm=True)
    D_in_off = _InlineNormCritic(32, use_norm=False)
    _, opt_in_on = rec_p8.make_optimizers(G_stub, D_in_on, prior_stub)
    _, opt_in_off = rec_p8.make_optimizers(G_stub, D_in_off, prior_stub)
    assert opt_in_on.record._critic_has_per_sample_norm is True
    assert opt_in_off.record._critic_has_per_sample_norm is False

    # 2. Discrete-only p_mem guard (singleton-stratum pr_floor=1.0; dim>64 replicate pr_floor=t1c_ema_ed; dim<=64 & 4D image parity)
    class _CondDotCritic(nn.Module):
        def __init__(self, in_dim: int, num_cls: int):
            super().__init__()
            self.w = nn.Linear(in_dim, 1)
            self.emb = nn.Embedding(num_cls, 1)
            nn.init.zeros_(self.w.weight)
            nn.init.zeros_(self.w.bias)
            nn.init.zeros_(self.emb.weight)
            self.shift = 0.0

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.w(x.reshape(x.shape[0], -1)).squeeze(-1) + self.emb(c.long().reshape(-1)).squeeze(-1) + self.shift

    def _run_margin_step(crit: _CondDotCritic, loss_m, x_t: torch.Tensor, c_t: torch.Tensor) -> None:
        crit.shift = 0.5
        dr_t = crit(x_t, c_t)
        crit.shift = -0.5
        df_t = crit(x_t, c_t)
        loss_m.d_loss(dr_t, df_t)

    torch.manual_seed(81)
    # (a) Singleton-stratum discrete conditioning (unique context IDs): p_mem stays 0.0 despite x_f==x_r & margin=2.0
    D_hc = _CondDotCritic(128, 128)
    _, opt_hc = rec_p8.make_optimizers(G_stub, D_hc, prior_stub)
    loss_hc = rec_p8.make_loss()
    bind_formulation_records(rec_p8, opt_hc, loss_hc)
    c_uniq = torch.arange(16, dtype=torch.long).unsqueeze(1)
    x_same = torch.randn(16, 8, 16)
    for _ in range(40):
        _run_margin_step(D_hc, loss_hc, x_same, c_uniq)
    assert opt_hc.record.p_mem == 0.0, f"Singleton discrete conditioning tripped false p_mem={opt_hc.record.p_mem}"

    # (b) High-D replicate discrete conditioning (dim=128 > 64, K=4): guarded while t1c_ema_ed=0.80, unlocks at 0.02
    D_lc = _CondDotCritic(128, 4)
    _, opt_lc = rec_p8.make_optimizers(G_stub, D_lc, prior_stub)
    loss_lc = rec_p8.make_loss()
    bind_formulation_records(rec_p8, opt_lc, loss_lc)
    c_rep = (torch.arange(16, dtype=torch.long) % 4).unsqueeze(1)
    opt_lc.record.t1c_thermal_initialized = True
    opt_lc.record.t1c_ema_ed = 0.80
    for _ in range(40):
        _run_margin_step(D_lc, loss_lc, x_same, c_rep)
    assert opt_lc.record.p_mem == 0.0, f"Unconverged high-D replicate discrete tripped false p_mem={opt_lc.record.p_mem}"
    opt_lc.record.t1c_ema_ed = 0.02
    for _ in range(40):
        _run_margin_step(D_lc, loss_lc, x_same, c_rep)
    assert opt_lc.record.p_mem > 0.05, f"Converged high-D replicate discrete failed to unlock p_mem={opt_lc.record.p_mem}"

    # (c) Exact 0.00e+00 parity vs unified_v21 on dim<=64 discrete cGAN and 4D image cGAN
    rec_v21 = get_recipe("unified_v21", batch_size=16)
    for shape_t, in_d in (((16, 16), 16), ((16, 3, 8, 8), 192)):
        D_22 = _CondDotCritic(in_d, 4)
        D_21 = copy.deepcopy(D_22)
        _, opt_22 = rec_p8.make_optimizers(G_stub, D_22, prior_stub)
        _, opt_21 = rec_v21.make_optimizers(G_stub, D_21, prior_stub)
        l_22, l_21 = rec_p8.make_loss(), rec_v21.make_loss()
        bind_formulation_records(rec_p8, opt_22, l_22)
        bind_formulation_records(rec_v21, opt_21, l_21)
        opt_22.record.t1c_thermal_initialized = True
        opt_22.record.t1c_ema_ed = 0.80
        opt_21.record.t1c_thermal_initialized = True
        opt_21.record.t1c_ema_ed = 0.80
        x_t = torch.randn(*shape_t)
        for _ in range(30):
            _run_margin_step(D_22, l_22, x_t, c_rep)
            _run_margin_step(D_21, l_21, x_t, c_rep)
        assert opt_22.record.p_mem > 0.05 and abs(opt_22.record.p_mem - opt_21.record.p_mem) == 0.0, (
            f"Cohort parity drift on shape={shape_t}: v22={opt_22.record.p_mem} vs v21={opt_21.record.p_mem}"
        )

    # 3. subspace_split_transport_loss: hollow=True on dim=128 (>64), exact 0.00e+00 parity vs v21 on dim=64 (fl_law5b)
    torch.manual_seed(82)
    z2 = torch.randn(32, 2)
    basis_64 = torch.randn(2, 64)
    xr_64 = z2 @ basis_64 + 0.02 * torch.randn(32, 64)
    xf_64 = (torch.randn(32, 2) @ basis_64 + 0.02 * torch.randn(32, 64)).requires_grad_(True)
    sub_22_64 = est_sub_v22(xr_64)
    sub_21_64 = est_sub_v21(xr_64)
    assert sub_22_64 is not None and sub_21_64 is not None
    t1c_22 = get_recipe("unified_v22", batch_size=32).make_loss().t1c
    t1c_21 = get_recipe("unified_v21", batch_size=32).make_loss().t1c
    df_l = torch.zeros(32)
    dr_l = torch.zeros(32)
    out_22_64 = sstl_v22(t1c_22, xf_64, xr_64, df_l, dr_l, subspace=sub_22_64, allow_ell_update=False)
    out_21_64 = sstl_v21(t1c_21, xf_64, xr_64, df_l, dr_l, subspace=sub_21_64, allow_ell_update=False)
    assert float((out_22_64 - out_21_64).abs().item()) < 1e-6, (
        f"dim=64 subspace_split_transport_loss drifted vs v21: {out_22_64.item()} vs {out_21_64.item()}"
    )

    basis_128 = torch.randn(4, 128)
    xr_128 = torch.randn(32, 4) @ basis_128
    xf_128 = (torch.randn(32, 4) @ basis_128).requires_grad_(True)
    sub_128 = est_sub_v22(xr_128)
    assert sub_128 is not None and sub_128.rank == 4
    hollow_calls = []
    orig_sink = t1c_22._sinkhorn_slack

    def _rec_sink(*args, **kwargs):
        hollow_calls.append(bool(kwargs.get("hollow", False)))
        return orig_sink(*args, **kwargs)

    t1c_22._sinkhorn_slack = _rec_sink  # type: ignore[assignment]
    try:
        _ = sstl_v22(t1c_22, xf_128, xr_128, df_l, dr_l, subspace=sub_128, allow_ell_update=False)
    finally:
        t1c_22._sinkhorn_slack = orig_sink  # type: ignore[assignment]
    assert hollow_calls == [False, True], f"Expected [P_xy hollow=False, P_xx hollow=True] on dim=128, got {hollow_calls}"

    # 4. Vector-calibrated non-degeneracy revival (_NONDEGEN_E_CAP_VEC=0.010, _NONDEGEN_LIP_HI_VEC=0.030; 4D image exact parity)
    D_nd = _CondDotCritic(128, 4)
    _, opt_nd22 = rec_p8.make_optimizers(G_stub, D_nd, prior_stub)
    _, opt_nd21 = rec_v21.make_optimizers(G_stub, copy.deepcopy(D_nd), prior_stub)
    pen_nd22 = rec_p8.make_critic_penalty(opt_nd22)
    pen_nd21 = rec_v21.make_critic_penalty(opt_nd21)
    opt_nd22.record._ema_batch_size = 64.0
    opt_nd21.record._ema_batch_size = 64.0
    opt_nd22.record.p_mem = 0.0
    opt_nd21.record.p_mem = 0.0
    was_i = torch.tensor(True)
    fin_s = torch.tensor(True)
    cvar = torch.tensor(1.0, dtype=torch.float64)
    # Collapsed lip_unb ~ 0.010 -> vector revival ~ 0.010 (~10x stronger than 4D image cap 0.001)
    s_col = torch.tensor(1e-4, dtype=torch.float64)
    lu_vec = pen_nd22.regularizer._compute_nondegen_lam_up(s_col, s_col, was_i, fin_s, cvar, is_vector=True)
    lu_img = pen_nd22.regularizer._compute_nondegen_lam_up(s_col, s_col, was_i, fin_s, cvar, is_vector=False)
    lu_v21 = pen_nd21.regularizer._compute_nondegen_lam_up(s_col, s_col, was_i, fin_s, cvar)
    assert float((lu_vec * s_col).item()) > 0.0085
    assert float((lu_vec / lu_img).item()) > 8.0
    assert float((lu_img - lu_v21).abs().item()) == 0.0
    # Intermediate lip_unb ~ 0.022 -> active on vector, exact 0.0 on 4D image
    s_mid = torch.tensor(0.022 * 0.022, dtype=torch.float64)
    assert float(pen_nd22.regularizer._compute_nondegen_lam_up(s_mid, s_mid, was_i, fin_s, cvar, is_vector=True).item()) > 0.0
    assert float(pen_nd22.regularizer._compute_nondegen_lam_up(s_mid, s_mid, was_i, fin_s, cvar, is_vector=False).item()) == 0.0
    # Healthy lip_unb ~ 0.045 -> exact 0.0 on both
    s_ok = torch.tensor(0.045 * 0.045, dtype=torch.float64)
    assert float(pen_nd22.regularizer._compute_nondegen_lam_up(s_ok, s_ok, was_i, fin_s, cvar, is_vector=True).item()) == 0.0

    # 5. Zero-loop-sync budget & exact subspace equivalence vs v21
    orig_item = torch.Tensor.item
    item_cnt = [0]

    def _count_item(self_t, *a, **kw):
        item_cnt[0] += 1
        return orig_item(self_t, *a, **kw)

    sub_ref_128 = est_sub_v21(xr_128)
    assert sub_ref_128 is not None
    torch.Tensor.item = _count_item  # type: ignore[method-assign]
    try:
        item_cnt[0] = 0
        sub_fast_128 = est_sub_v22(xr_128)
        sub_syncs = item_cnt[0]

        item_cnt[0] = 0
        c4_32 = (torch.arange(32, dtype=torch.long) % 4).unsqueeze(1)
        _ = dcf_v22(xf_128.detach(), xr_128, c4_32, c4_32)
        fiber_syncs = item_cnt[0]
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]

    assert sub_fast_128 is not None and sub_fast_128.rank == sub_ref_128.rank == 4
    proj_diff = float(
        (sub_fast_128.U_par @ sub_fast_128.U_par.T - sub_ref_128.U_par @ sub_ref_128.U_par.T).abs().max().item()
    )
    assert proj_diff < 1e-6, f"Packed estimate_intrinsic_subspace drifted vs v21: max_proj_diff={proj_diff}"
    assert sub_syncs == 0, f"Expected 0 .item() calls in estimate_intrinsic_subspace, got {sub_syncs}"
    assert fiber_syncs <= 2, f"Expected <= 2 .item() calls in discrete_cond_fiber_energy_loss, got {fiber_syncs}"

    # Full GANTrainer.step sync budget on 3D [16, 8, 16] (dim=128) unconditioned sequence must stay <= 20 .item()/step
    class _TinySeqG(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 128)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.fc(z).view(z.shape[0], 8, 16)

    rec_step = get_recipe("unified_v22", batch_size=16, num_particles=16, z_dim=8, training_precision="float32")
    tr_sync = GANTrainer(rec_step, _TinySeqG(), _CustomRMSNormSeqCritic(8, 16, d_model=32), prior=rec_step.make_prior(), seed=0)
    batch_sub = (torch.randn(16, 4) @ basis_128).view(16, 8, 16)
    tr_sync.step(batch_sub)
    torch.Tensor.item = _count_item  # type: ignore[method-assign]
    try:
        item_cnt[0] = 0
        tr_sync.step(batch_sub)
        step_syncs = item_cnt[0]
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
    assert step_syncs <= 20, f"Full 3D GANTrainer.step exceeded .item() sync budget: {step_syncs} > 20"


def test_field_feedback_small_strata_hollow_and_qdwh_high_card_mixed_cond():
    import time
    from torch.utils._python_dispatch import TorchDispatchMode

    from particlegan._unified_v21.bank import (
        UnifiedV21CondFiberBank,
        sym_eigensplit_zero_eigh as eigsplit_v21,
    )
    from particlegan._unified_v21.loss import unified_v21_conditional_loss
    from particlegan._unified_v22.bank import (
        _sym_inv_sqrt_zero_eigh as inv_sqrt_v22,
        sym_eigensplit_zero_eigh as eigsplit_v22,
    )
    from particlegan._unified_v22.loss import unified_v22_conditional_loss

    # 1. Small discrete strata at dim <= 64 (21D, n_c=2..8): hollow=True preserves rep/att ~ 1.0 (vs v21's ~0.02!)
    torch.manual_seed(93)
    t1c_22 = get_recipe("unified_v22", batch_size=64).make_loss().t1c
    t1c_21 = get_recipe("unified_v21", batch_size=64).make_loss().t1c
    for dim_s, b_s, k_s in ((21, 64, 16), (24, 64, 16), (21, 64, 32)):
        c_s = (torch.arange(b_s, dtype=torch.long) % k_s).unsqueeze(1)
        ctrs = torch.randn(k_s, dim_s) * 2.0
        yr_s = ctrs[c_s.squeeze(1)] + torch.randn(b_s, dim_s) * 0.5
        xf_s = (ctrs[c_s.squeeze(1)] + torch.randn(b_s, dim_s) * 0.5).requires_grad_(True)
        z0_s = torch.zeros(b_s)
        hollow_flags_22 = []
        orig_sink = t1c_22._sinkhorn_slack

        def _rec_sink(*args, **kwargs):
            hollow_flags_22.append(bool(kwargs.get("hollow", False)))
            return orig_sink(*args, **kwargs)

        t1c_22._sinkhorn_slack = _rec_sink  # type: ignore[assignment]
        try:
            _ = t1c_22(xf_s, yr_s, z0_s, z0_s, cond_fake=c_s, cond_real=c_s, allow_ell_update=False)
        finally:
            t1c_22._sinkhorn_slack = orig_sink  # type: ignore[assignment]
        assert hollow_flags_22 == [False, True], f"Expected hollow=True P_xx on dim={dim_s} discrete strata, got {hollow_flags_22}"

        # Compare actual rep/att ratio on v22 (hollow=True) vs v21 (hollow=False)
        ell_s = t1c_22._batch_ell_quantile_tensor(
            yr_s, nn_quantile=t1c_22.nn_quantile, akt_horizon=t1c_22.akt_horizon, akt_mode=t1c_22.akt_mode, max_spatial=t1c_22.max_spatial
        )
        _, ch_xy = t1c_22._born_infeld_pair_fp32(xf_s.detach(), yr_s, ell_s)
        _, ch_xx = t1c_22._born_infeld_pair_fp32(xf_s.detach(), xf_s.detach(), ell_s)
        m_s = t1c_22._discrete_pair_mask(c_s, c_s, b_s, b_s)
        p_xy = t1c_22._sinkhorn_slack(ch_xy, z0_s, z0_s, hollow=False, pair_mask=m_s)[:b_s, :b_s]
        p_xx_22 = t1c_22._sinkhorn_slack(ch_xx, z0_s, z0_s, hollow=True, pair_mask=m_s)[:b_s, :b_s].clone()
        p_xx_22.fill_diagonal_(0.0)
        p_xx_21 = t1c_21._sinkhorn_slack(ch_xx, z0_s, z0_s, hollow=False, pair_mask=m_s)[:b_s, :b_s].clone()
        p_xx_21.fill_diagonal_(0.0)
        att_s = float(p_xy.sum().item())
        assert float(p_xx_22.sum().item()) / att_s > 0.98
        assert float(p_xx_21.sum().item()) / att_s < 0.25

    # Unconditional dim <= 16 (and 21D unconditional) stays exact 0.00e+00 delta vs v21!
    xf_u = torch.randn(32, 16, requires_grad=True)
    yr_u = torch.randn(32, 16)
    z0_u = torch.zeros(32)
    l22_u, _ = t1c_22(xf_u, yr_u, z0_u, z0_u, allow_ell_update=False)
    l21_u, _ = t1c_21(xf_u, yr_u, z0_u, z0_u, allow_ell_update=False)
    assert float((l22_u - l21_u).abs().item()) == 0.0

    # 2. Zero-eigh QDWH accuracy (d >= 3), exact d <= 2 parity, and ill-conditioned/zero/tiny-scale safety
    torch.manual_seed(94)
    for d_q in (1, 2):
        m_small = torch.randn(8, d_q, d_q, dtype=torch.float64)
        m_small = 0.5 * (m_small + m_small.transpose(-1, -2))
        ep22, en22 = eigsplit_v22(m_small)
        ep21, en21 = eigsplit_v21(m_small)
        assert float((ep22 - ep21).abs().max().item()) == 0.0
        assert float((en22 - en21).abs().max().item()) == 0.0

    for d_q in (3, 8, 21, 32):
        m_indef = torch.randn(16, d_q, d_q, dtype=torch.float64)
        m_indef = 0.5 * (m_indef + m_indef.transpose(-1, -2))
        ev_ref, v_ref = torch.linalg.eigh(m_indef)
        ep_ref = (v_ref * ev_ref.clamp_min(0.0).unsqueeze(-2)) @ v_ref.transpose(-1, -2)
        en_ref = (v_ref * ev_ref.clamp_max(0.0).unsqueeze(-2)) @ v_ref.transpose(-1, -2)
        ep_got, en_got = eigsplit_v22(m_indef)
        assert float((ep_got - ep_ref).abs().max().item()) <= 1e-12
        assert float((en_got - en_ref).abs().max().item()) <= 1e-12

        # Ill-conditioned (cond=1e8) & rank-deficient covariance inv_sqrt
        q_orth, _ = torch.linalg.qr(torch.randn(d_q, d_q, dtype=torch.float64))
        eigs_ill = torch.logspace(0.0, -8.0, d_q, dtype=torch.float64)
        cov_ill = (q_orth * eigs_ill.unsqueeze(0)) @ q_orth.T
        tr_s = float(eigs_ill.mean().item())
        fl_s = max(1e-4 * max(tr_s, 1e-4), 1e-6)
        w_ref = (q_orth * eigs_ill.clamp_min(fl_s).rsqrt().unsqueeze(0)) @ q_orth.T
        w_got = inv_sqrt_v22(cov_ill)
        assert torch.isfinite(w_got).all()
        rel_frob = float((w_got - w_ref).norm().item() / max(1e-12, float(w_ref.norm().item())))
        assert rel_frob <= 1e-7, (
            f"QDWH inv_sqrt drift on d={d_q}: rel_frob={rel_frob:.2e}, max_abs={(w_got - w_ref).abs().max().item():.2e}"
        )

    # Pathological all-zero and tiny-scale (1e-10) matrices stay finite and exact
    z_mat = torch.zeros(4, 12, 12, dtype=torch.float64)
    ep_z, en_z = eigsplit_v22(z_mat)
    assert torch.equal(ep_z, z_mat) and torch.equal(en_z, z_mat)
    w_zero = inv_sqrt_v22(torch.zeros(12, 12, dtype=torch.float64))
    assert torch.allclose(w_zero, torch.eye(12, dtype=torch.float64) * 1000.0, atol=1e-6)
    tiny_m = torch.randn(4, 12, 12, dtype=torch.float64) * 1e-10
    tiny_m = 0.5 * (tiny_m + tiny_m.transpose(-1, -2))
    ep_t, en_t = eigsplit_v22(tiny_m)
    assert torch.isfinite(ep_t).all() and torch.isfinite(en_t).all()
    assert torch.allclose(ep_t + en_t, tiny_m, atol=1e-20, rtol=1e-10)

    # 3. High-cardinality mixed continuous+discrete conditioning (K=256/1024): O(1) ATen ops & latency (no growth!)
    class _OpCounter(TorchDispatchMode):
        def __init__(self):
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))

    class _BankRec:
        def __init__(self, bank):
            self.cond_fiber_bank = bank
            self.t1c_cond_initialized = False
            self.t1c_cond_ema = 0.0
            self._thermal_scale = 1.0

    rec_hc22 = _BankRec(UnifiedV22CondFiberBank())
    rec_hc21 = _BankRec(UnifiedV21CondFiberBank())
    rng_m = torch.Generator().manual_seed(95)
    ops_early_22, ops_late_22 = [], []
    dt_early_22, dt_late_22 = [], []
    ops_late_21 = 0
    for st in range(1, 31):
        c_disc = torch.randint(0, 256, (128, 1), generator=rng_m)
        c_cont = torch.randn(128, 4, generator=rng_m)
        y_m = torch.randn(128, 12, generator=rng_m)
        x_m22 = torch.randn(128, 12, generator=rng_m, requires_grad=True)
        t0 = time.perf_counter()
        if st in (3, 4, 28, 29, 30):
            with _OpCounter() as oc:
                l22_m = unified_v22_conditional_loss(x_m22, y_m, c_cont, cond_disc=c_disc, record=rec_hc22)
            dt_m = time.perf_counter() - t0
            (ops_early_22 if st <= 4 else ops_late_22).append(oc.n)
        else:
            l22_m = unified_v22_conditional_loss(x_m22, y_m, c_cont, cond_disc=c_disc, record=rec_hc22)
            dt_m = time.perf_counter() - t0
        assert torch.isfinite(l22_m)
        if st in (3, 4):
            dt_early_22.append(dt_m)
        elif st >= 28:
            dt_late_22.append(dt_m)
        # Also step v21 up to step 20 to verify semantic control (v21 triggers bank blowup, v22 stays O(1)!)
        if st <= 20:
            x_m21 = x_m22.detach().clone().requires_grad_(True)
            if st == 20:
                with _OpCounter() as oc21:
                    _ = unified_v21_conditional_loss(x_m21, y_m, c_cont, cond_disc=c_disc, record=rec_hc21)
                ops_late_21 = oc21.n
            else:
                _ = unified_v21_conditional_loss(x_m21, y_m, c_cont, cond_disc=c_disc, record=rec_hc21)

    late_early_op_ratio = (sum(ops_late_22) / len(ops_late_22)) / max(1.0, sum(ops_early_22) / len(ops_early_22))
    assert late_early_op_ratio <= 1.25, f"v22 high-K mixed cond op count grew: early={ops_early_22} late={ops_late_22}"
    assert len(rec_hc22.cond_fiber_bank.strata) == 0, "Expected high-K (>64 strata/batch) bypass to keep bank empty"
    assert max(dt_late_22) < 0.05, f"v22 high-K mixed cond step time too slow: {dt_late_22}"
    assert ops_late_21 > 5 * (sum(ops_late_22) / len(ops_late_22)), (
        f"Semantic control failed: expected v21 op blowup >> v22, got v21={ops_late_21} vs v22={ops_late_22}"
    )

    # 4. Low-K mixed cond (K=4, d=12) keeps bank active and runs fast with QDWH (zero O(d^2) Jacobi blowup)
    rec_lk22 = _BankRec(UnifiedV22CondFiberBank())
    c_disc_4 = (torch.arange(128, dtype=torch.long) % 4).unsqueeze(1)
    for st in range(1, 12):
        c_cont = torch.randn(128, 4, generator=rng_m)
        y_m = torch.randn(128, 12, generator=rng_m)
        x_m = torch.randn(128, 12, generator=rng_m, requires_grad=True)
        t0 = time.perf_counter()
        l_lk = unified_v22_conditional_loss(x_m, y_m, c_cont, cond_disc=c_disc_4, record=rec_lk22)
        dt_lk = time.perf_counter() - t0
        assert torch.isfinite(l_lk)
    assert len(rec_lk22.cond_fiber_bank.strata) == 4
    assert dt_lk < 0.15, f"Low-K QDWH primal bank step too slow: {dt_lk*1000:.1f}ms"

    # 5. Exact K=64 vs K=65 boundary check (zero FP32 rounding flicker at K == _MAX_STRATA == 64)
    rec_k64 = _BankRec(UnifiedV22CondFiberBank())
    rec_k65 = _BankRec(UnifiedV22CondFiberBank())
    for b_i in range(5):
        # All 64 classes guaranteed present with random uneven counts (total B=512)
        c64 = torch.cat((torch.arange(64, dtype=torch.long), torch.randint(0, 64, (448,), generator=rng_m))).unsqueeze(1)
        c65 = torch.cat((torch.arange(65, dtype=torch.long), torch.randint(0, 65, (447,), generator=rng_m))).unsqueeze(1)
        cc_b = torch.randn(512, 4, generator=rng_m)
        y_b = torch.randn(512, 8, generator=rng_m)
        x_b = torch.randn(512, 8, generator=rng_m, requires_grad=True)
        _ = unified_v22_conditional_loss(x_b, y_b, cc_b, cond_disc=c64, record=rec_k64)
        _ = unified_v22_conditional_loss(x_b, y_b, cc_b, cond_disc=c65, record=rec_k65)
        assert len(rec_k64.cond_fiber_bank.strata) == 64, f"K=64 falsely bypassed bank at iter {b_i}"
        assert len(rec_k65.cond_fiber_bank.strata) == 0, f"K=65 failed to bypass bank at iter {b_i}"
    # Verify exact integer rounding across 200 random uneven K=64 batches (0/200 false trips)
    from particlegan._t3_dynamics.metric import discrete_pair_mask

    for _ in range(200):
        c64_r = torch.cat((torch.arange(64, dtype=torch.long), torch.randint(0, 64, (448,), generator=rng_m))).unsqueeze(1)
        st_64 = discrete_pair_mask(c64_r, c64_r, 512, 512)
        assert st_64 is not None
        n_st_64 = int(round(float(st_64.sum(dim=1).to(dtype=torch.float64).clamp_min(1.0).reciprocal().sum().item())))
        assert n_st_64 == 64


def test_unmasked_marginal_energy_subspace_g_sub_guard():
    """Verify Branch-1b unmasked_marginal_energy_loss gates Law 3.2 subspace split on g_sub > 0.5."""
    from particlegan._unified_v22.fibers import _iso_marginal_energy, unmasked_marginal_energy_loss
    from particlegan._unified_v22.obs_metric import estimate_intrinsic_subspace

    rng = torch.Generator().manual_seed(0)

    # 1. High-rank 16-class bimodal distribution in 256D (B=32): estimate_intrinsic_subspace returns non-None
    #    with low g_sub (<= 0.5). unmasked_marginal_energy_loss MUST stay on the exact isotropic path
    #    (not project onto a spurious low-rank subspace).
    mu_b = torch.randn(16, 256, generator=rng)
    mu_b = 2.5 * mu_b / mu_b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    dl_b = torch.randn(16, 256, generator=rng)
    dl_b = dl_b - (dl_b * mu_b).sum(dim=1, keepdim=True) / mu_b.square().sum(dim=1, keepdim=True) * mu_b
    dl_b = 2.0 * dl_b / dl_b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    rng_b = torch.Generator().manual_seed(3)
    cls_r = torch.randint(0, 16, (32,), generator=rng_b)
    sgn_r = torch.where(torch.randint(0, 2, (32,), generator=rng_b) == 0, -1.0, 1.0).unsqueeze(1)
    y_full = (mu_b[cls_r] + sgn_r * dl_b[cls_r] + 0.02 * torch.randn(32, 256, generator=rng_b)).reshape(32, 16, 16)
    cls_f = torch.randint(0, 16, (32,), generator=rng_b)
    x_full = (mu_b[cls_f] + dl_b[cls_f] + 0.5 * torch.randn(32, 256, generator=rng_b)).reshape(32, 16, 16)

    sub_full = estimate_intrinsic_subspace(y_full.reshape(32, -1))
    assert sub_full is not None and 0.0 < sub_full.g_sub <= 0.5, (
        f"Expected low-g_sub (0 < g_sub <= 0.5) non-None subspace on full-rank bimodal batch, got {sub_full}"
    )

    w = 0.375
    l_full = unmasked_marginal_energy_loss(x_full, y_full, weight=w)
    l_iso_ref = w * _iso_marginal_energy(x_full.reshape(32, -1), y_full.reshape(32, -1))
    assert float((l_full - l_iso_ref).abs().item()) == 0.0, (
        f"Low-g_sub batch falsely took subspace split: got {l_full.item()} vs isotropic {l_iso_ref.item()}"
    )

    # Exact zero when weight == 0.0 and exact invariance to permuting y_real, rotation, scaling, shifting, and 2D/3D layout
    assert float(unmasked_marginal_energy_loss(x_full, y_full, weight=0.0).item()) == 0.0
    perm_r = torch.randperm(32, generator=rng_b)
    l_perm = unmasked_marginal_energy_loss(x_full, y_full[perm_r], weight=w)
    assert torch.allclose(l_full, l_perm, atol=1e-6, rtol=1e-6)
    q_rot, _ = torch.linalg.qr(torch.randn(256, 256, generator=rng_b))
    l_rot = unmasked_marginal_energy_loss(x_full.reshape(32, -1) @ q_rot, y_full.reshape(32, -1) @ q_rot, weight=w)
    l_sc = unmasked_marginal_energy_loss(x_full * 9.5 + 17.0, y_full * 9.5 + 17.0, weight=w)
    assert torch.allclose(l_full, l_rot, atol=1e-5, rtol=1e-5)
    assert torch.allclose(l_full, l_sc, atol=1e-5, rtol=1e-5)

    # 2. Genuine low-rank intrinsic subspace (rank=4 in 128D, g_sub > 0.5): MUST keep Law 3.2 orthogonal decomposition
    #    so orthogonal leakage receives full direct signal (unlike isotropic energy where orthogonal leakage is diluted).
    q_sub, _ = torch.linalg.qr(torch.randn(128, 128, generator=rng_b))
    u_par_true = q_sub[:, :4]
    u_perp_true = q_sub[:, 4:]
    y_sub = (torch.randn(32, 4, generator=rng_b) * 2.0 @ u_par_true.T).reshape(32, 16, 8)
    x_sub_clean = (torch.randn(32, 4, generator=rng_b) * 2.0 @ u_par_true.T).reshape(32, 16, 8)
    x_sub_leak = x_sub_clean + (torch.randn(32, 124, generator=rng_b) * 0.25 @ u_perp_true.T).reshape(32, 16, 8)

    sub_low = estimate_intrinsic_subspace(y_sub.reshape(32, -1))
    assert sub_low is not None and sub_low.g_sub > 0.5, f"Expected g_sub > 0.5 on rank-4 128D batch, got {sub_low}"

    l_sub_leak = unmasked_marginal_energy_loss(x_sub_leak, y_sub, weight=w)
    l_sub_iso = w * _iso_marginal_energy(x_sub_leak.reshape(32, -1), y_sub.reshape(32, -1))
    assert float((l_sub_leak - l_sub_iso).abs().item()) > 0.05, (
        f"High-g_sub subspace batch did not engage Law 3.2 decomposition: sub={l_sub_leak.item()} iso={l_sub_iso.item()}"
    )
    l_sub_clean = unmasked_marginal_energy_loss(x_sub_clean, y_sub, weight=w)
    assert float(l_sub_leak.item()) > float(l_sub_clean.item()) + 0.05

    # Subspace branch also strictly invariant to y_real permutation, O(d) rotation, scaling, and shift
    l_sub_perm = unmasked_marginal_energy_loss(x_sub_leak, y_sub[perm_r], weight=w)
    q128, _ = torch.linalg.qr(torch.randn(128, 128, generator=rng_b))
    l_sub_rot = unmasked_marginal_energy_loss(x_sub_leak.reshape(32, -1) @ q128, y_sub.reshape(32, -1) @ q128, weight=w)
    l_sub_sc = unmasked_marginal_energy_loss(x_sub_leak * 7.0 - 11.0, y_sub * 7.0 - 11.0, weight=w)
    assert torch.allclose(l_sub_leak, l_sub_perm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(l_sub_leak, l_sub_rot, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l_sub_leak, l_sub_sc, atol=1e-4, rtol=1e-4)


def test_vectorized_high_cardinality_discrete_fibers_parity_and_o1_syncs():
    """Issue 1 regression (B=512, dim=21 & dim=128, n_cls=250): exact v21 parity, 0 aten::nonzero, O(1) syncs."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from particlegan._unified_v21.fibers import (
        discrete_cond_fiber_energy_loss as dcf_v21,
        same_class_ell_quantile as sceq_v21,
    )
    from particlegan._unified_v22.fibers import (
        discrete_cond_fiber_energy_loss as dcf_v22,
        same_class_ell_quantile as sceq_v22,
    )

    class _SyncAndNonzeroCounter(TorchDispatchMode):
        def __init__(self):
            self.nonzero_calls = 0
            self.d2h_sync_calls = 0
            self.total_ops = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            self.total_ops += 1
            if "nonzero" in name:
                self.nonzero_calls += 1
            elif name in ("aten.index.Tensor", "aten.index_put_.default", "aten.index_put.default"):
                idxs = args[1] if len(args) > 1 and isinstance(args[1], (list, tuple)) else ()
                if any(isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in idxs):
                    self.nonzero_calls += 1
            if "_local_scalar_dense" in name or "unique" in name:
                self.d2h_sync_calls += 1
            return func(*args, **(kwargs or {}))

    def _make_high_card_batch(b: int, dim: int, n_cls: int, seed: int, *, center_scale: float = 1e3):
        rg = torch.Generator().manual_seed(seed)
        # Mix of n_c >= 4 classes, n_c in {2, 3} classes, and singletons to exercise all r_mu_sq & ell branches
        cls_list = []
        if n_cls >= 20:
            for c_id in range(15):
                cls_list.extend([c_id] * 6)  # 15 classes with n_c = 6 (>= 4)
            rem = b - len(cls_list)
            cls_rem = torch.randint(15, n_cls, (rem,), generator=rg).tolist()
            cls_list.extend(cls_rem)
        else:
            cls_list = (torch.arange(b) % n_cls).tolist()
        cr = torch.tensor(cls_list[:b], dtype=torch.long).unsqueeze(1)
        cf = cr.clone()
        # Add realistic distant class centers so FP64 centering in same_class_ell_quantile is strictly tested
        centers = torch.randn(n_cls, dim, generator=rg) * center_scale
        yr = centers[cr[:, 0]] + 0.15 * torch.randn(b, dim, generator=rg)
        xf = centers[cf[:, 0]] + 0.20 * torch.randn(b, dim, generator=rg)
        return xf, yr, cf, cr

    # 1. Numerical & backward gradient parity vs unified_v21 at B=512, dim=21, n_cls=250 (ParticleLLM scale)
    #    Test same_class_ell_quantile with distant 1e3 centers (FP64 centering) and discrete_cond_fiber_energy_loss
    #    at standard scale (0.5) where FP32 safe_sq_dist in v21 is well-conditioned.
    _, yr_far, _, cr_far = _make_high_card_batch(512, 21, 250, seed=129, center_scale=1e3)
    ell_21_far = sceq_v21(yr_far, cr_far)
    ell_22_far = sceq_v22(yr_far, cr_far)
    assert ell_21_far is not None and ell_22_far is not None
    assert math.isclose(float(ell_22_far.item()), float(ell_21_far.item()), rel_tol=1e-6, abs_tol=1e-6), (
        f"far-center ell drift: v22={ell_22_far.item()} v21={ell_21_far.item()}"
    )

    xf_21, yr_21, cf_21, cr_21 = _make_high_card_batch(512, 21, 250, seed=129, center_scale=0.5)
    ell_21 = sceq_v21(yr_21, cr_21)
    ell_22 = sceq_v22(yr_21, cr_21)
    assert ell_21 is not None and ell_22 is not None
    assert math.isclose(float(ell_22.item()), float(ell_21.item()), rel_tol=1e-6, abs_tol=1e-6), (
        f"ell drift: v22={ell_22.item()} v21={ell_21.item()}"
    )

    xf_g21 = xf_21.clone().requires_grad_(True)
    xf_g22 = xf_21.clone().requires_grad_(True)
    l21, r21 = dcf_v21(xf_g21, yr_21, cf_21, cr_21)
    l22, r22 = dcf_v22(xf_g22, yr_21, cf_21, cr_21)
    assert r21 is not None and r22 is not None
    assert math.isclose(float(l22.item()), float(l21.item()), rel_tol=1e-6, abs_tol=1e-6), (
        f"loss drift: v22={l22.item()} v21={l21.item()}"
    )
    for idx_r, name_r in enumerate(("r_ed", "r_mu_sq", "r_spread", "r_q90", "r_hmax")):
        assert math.isclose(r22[idx_r], r21[idx_r], rel_tol=1e-6, abs_tol=1e-6), (
            f"{name_r} drift: v22={r22[idx_r]} v21={r21[idx_r]}"
        )
    l21.backward()
    l22.backward()
    assert xf_g21.grad is not None and xf_g22.grad is not None
    max_gdiff = float((xf_g22.grad - xf_g21.grad).abs().max().item())
    assert max_gdiff < 1e-5, f"backward grad drift vs v21: {max_gdiff:.2e}"

    # 2. Constant O(1) sync count & zero aten::nonzero independent of n_cls (n_cls=4 vs n_cls=250) on dim=21 & dim=128
    sync_counts = {}
    for dim_t in (21, 128):
        for n_cls_t in (4, 250):
            xf_t, yr_t, cf_t, cr_t = _make_high_card_batch(512, dim_t, n_cls_t, seed=130 + dim_t + n_cls_t)
            with _SyncAndNonzeroCounter() as ctr:
                e_t = sceq_v22(yr_t, cr_t)
                l_t, res_t = dcf_v22(xf_t.clone().requires_grad_(True), yr_t, cf_t, cr_t)
            assert e_t is not None and res_t is not None and torch.isfinite(l_t)
            assert ctr.nonzero_calls == 0, f"Expected 0 aten::nonzero at dim={dim_t}, n_cls={n_cls_t}, got {ctr.nonzero_calls}"
            sync_counts[(dim_t, n_cls_t)] = ctr.d2h_sync_calls
        assert sync_counts[(dim_t, 250)] == sync_counts[(dim_t, 4)], (
            f"D2H syncs scaled with n_cls on dim={dim_t}: n_cls=4 -> {sync_counts[(dim_t, 4)]}, "
            f"n_cls=250 -> {sync_counts[(dim_t, 250)]}"
        )
        assert sync_counts[(dim_t, 250)] <= 10, f"Too many D2H syncs on dim={dim_t}: {sync_counts[(dim_t, 250)]}"

    # Semantic control: verify v21 DOES blow up aten::nonzero at n_cls=250 (>500 calls vs v22's 0!)
    with _SyncAndNonzeroCounter() as ctr_v21:
        _ = sceq_v21(yr_21, cr_21)
        _ = dcf_v21(xf_21, yr_21, cf_21, cr_21)
    assert ctr_v21.nonzero_calls >= 500, f"Semantic control failed: expected v21 nonzero blowup, got {ctr_v21.nonzero_calls}"

    # 3. Edge cases: all singletons, disjoint real/fake classes, all classes n_r < 4 (r_mu_sq == 0), empty/tiny cond
    rg_e = torch.Generator().manual_seed(77)
    x_e, y_e = torch.randn(16, 21, generator=rg_e), torch.randn(16, 21, generator=rg_e)
    c_sing = torch.arange(16, dtype=torch.long).unsqueeze(1)
    assert sceq_v22(y_e, c_sing) is None
    l_sing, r_sing = dcf_v22(x_e, y_e, c_sing, c_sing)
    assert float(l_sing.item()) == 0.0 and r_sing is None

    c_r_dis = (torch.arange(16, dtype=torch.long) % 4).unsqueeze(1)
    c_f_dis = ((torch.arange(16, dtype=torch.long) % 4) + 10).unsqueeze(1)
    l_dis, r_dis = dcf_v22(x_e, y_e, c_f_dis, c_r_dis)
    assert float(l_dis.item()) == 0.0 and r_dis is None

    # Pairs only (n_r == 2 < 4 for every class): r_mu_sq must be exact 0.0 and match v21
    c_pairs = (torch.arange(16, dtype=torch.long) % 8).unsqueeze(1)
    l_p21, r_p21 = dcf_v21(x_e, y_e, c_pairs, c_pairs)
    l_p22, r_p22 = dcf_v22(x_e, y_e, c_pairs, c_pairs)
    assert r_p21 is not None and r_p22 is not None
    assert (
        r_p22[1] == 0.0
        and math.isclose(r_p22[0], r_p21[0], rel_tol=1e-6, abs_tol=1e-6)
        and math.isclose(float(l_p22.item()), float(l_p21.item()), rel_tol=1e-6, abs_tol=1e-6)
    )

    # Disjoint partial overlap (extra classes in cf not in cr, and extra classes in cr not in cf)
    c_r_mix = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7], dtype=torch.long).unsqueeze(1)
    c_f_mix = torch.tensor([0, 0, 0, 0, 1, 1, 9, 9, 9, 9, 2, 2, 8, 8, 10, 11], dtype=torch.long).unsqueeze(1)
    l_m21, r_m21 = dcf_v21(x_e, y_e, c_f_mix, c_r_mix)
    l_m22, r_m22 = dcf_v22(x_e, y_e, c_f_mix, c_r_mix)
    assert r_m21 is not None and r_m22 is not None
    assert math.isclose(float(l_m22.item()), float(l_m21.item()), rel_tol=1e-6, abs_tol=1e-6)
    for idx_r in range(5):
        assert math.isclose(r_m22[idx_r], r_m21[idx_r], rel_tol=1e-6, abs_tol=1e-6), (
            f"partial-overlap r[{idx_r}] drift: v22={r_m22[idx_r]} v21={r_m21[idx_r]}"
        )

    # Tiny batch (< 4) and empty cond
    assert sceq_v22(y_e[:3], c_pairs[:3]) is None
    l_tiny, r_tiny = dcf_v22(x_e[:3], y_e[:3], c_pairs[:3], c_pairs[:3])
    assert float(l_tiny.item()) == 0.0 and r_tiny is None
    assert sceq_v22(y_e[:0], c_pairs[:0]) is None
    l_emp, r_emp = dcf_v22(x_e[:0], y_e[:0], c_pairs[:0], c_pairs[:0])
    assert float(l_emp.item()) == 0.0 and r_emp is None

    # 4. Also verify conditional_fiber_transport_loss cond_drift_deconflict stays O(1) syncs when high-K strata have n_f < 6
    from particlegan._unified_v22.loss import UnifiedV22CouplingLoss

    t1c_d = UnifiedV22CouplingLoss(cond_drift_deconflict=True)
    x_dr = torch.randn(128, 8, generator=rg_e, requires_grad=True)
    y_dr = torch.randn(128, 8, generator=rg_e)
    cc_dr = torch.randn(128, 4, generator=rg_e)
    cd_dr = (torch.arange(128, dtype=torch.long) % 64).unsqueeze(1)  # 64 strata of size 2 (< 6)
    with _SyncAndNonzeroCounter() as ctr_dr:
        l_dr = t1c_d.conditional_fiber_transport_loss(x_dr, y_dr, cc_dr, cond_disc=cd_dr)
    assert torch.isfinite(l_dr) and ctr_dr.d2h_sync_calls <= 10, (
        f"cond_drift_deconflict synced per small stratum: {ctr_dr.d2h_sync_calls} syncs"
    )


def test_prototype_initial_variance_preserves_duplicates_and_small_gaps():
    """PR #766 parity: initial prototype variance must distinguish exact duplicates from small gaps."""

    def _check_initial_covariance(reg, expected: float) -> None:
        k, dim = reg.proto_c.shape
        var = torch.full_like(reg.proto_var, expected)
        cov = torch.eye(dim, device=var.device) * var[:, None, None]
        assert cov.shape == (k, dim, dim)
        for actual, target in (
            (reg.proto_var, var),
            (reg.proto_cov, cov),
            (reg.push_cov, cov),
        ):
            torch.testing.assert_close(actual, target, rtol=2e-6, atol=0)

    # 1. Repeated prototypes (every center has an exact twin): positive set is empty -> variance fallback
    reg_rep = get_recipe("unified_v22", batch_size=64, num_particles=64).make_prior_regularizer()
    centers = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    batch_rep = centers.repeat_interleave(16, dim=0)
    reg_rep.update_quantizer(batch_rep)
    assert reg_rep.proto_c.shape == (48, 2)
    assert torch.unique(reg_rep.proto_c, dim=0, return_counts=True)[1].tolist() == [12] * 4
    expected_rep = batch_rep.var(dim=0, unbiased=False).mean().item() / len(reg_rep.proto_c)
    _check_initial_covariance(reg_rep, expected_rep)

    # 2. Real small spacing (2^-16 binary fractions): must not be collapsed to duplicate or inflated by GEMM residue
    reg_gap = get_recipe("unified_v22", batch_size=64, num_particles=64).make_prior_regularizer()
    delta = 2.0**-16
    x_gap = 1.0 + torch.arange(64, dtype=torch.float32) * delta
    batch_gap = torch.stack([x_gap, -torch.ones_like(x_gap)], dim=1)
    reg_gap.update_quantizer(batch_gap)
    p_gap = reg_gap.proto_c.double()
    nn_gap = torch.linalg.vector_norm(p_gap[:, None] - p_gap[None], dim=-1).fill_diagonal_(float("inf")).amin(dim=1)
    assert nn_gap.median().item() == delta
    _check_initial_covariance(reg_gap, 0.25 * (delta**2) / 4.0)

    # 3. Mixed duplicates + isolated singletons: only real positive neighbors set the scale
    reg_mix = get_recipe("unified_v22", batch_size=64, num_particles=64).make_prior_regularizer()
    repeated = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]).repeat_interleave(20, dim=0)
    unique = torch.tensor([[2.0, 0.0], [4.0, 0.0], [6.0, 0.0], [8.0, 0.0]])
    reg_mix.update_quantizer(torch.cat([repeated, unique]))
    p_mix = reg_mix.proto_c.double()
    nn_mix = torch.linalg.vector_norm(p_mix[:, None] - p_mix[None], dim=-1).fill_diagonal_(float("inf")).amin(dim=1)
    assert 0 < int((nn_mix > 0).sum()) < 5
    _check_initial_covariance(reg_mix, 0.25 * (nn_mix[nn_mix > 0].median().item() ** 2) / 4.0)


def test_fwad_path_is_attn_free_opt_in_and_fallback():
    """ParticleLLM opt-in `_fwad_path_is_attn_free` across nested wrappers + sticky runtime fallback."""
    from particlegan._unified_v22.critic import _critic_has_attention_ops
    from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

    class _HybridPrefixCritic(nn.Module):
        def __init__(self, dim: int = 32, *, opt_in: bool = False):
            super().__init__()
            self.prefix_attn = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
            self.head = nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 1))
            if opt_in:
                self._fwad_path_is_attn_free = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(x.reshape(x.shape[0], -1))

    class _ScoredWrapper(nn.Module):
        def __init__(self, critic: nn.Module):
            super().__init__()
            self.critic = critic

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.critic(x)

    class _DdpWrapper(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.module = module

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.module(x)

    # 1. Without opt-in flag: both fwAD attn-mode and critic attention-ops detect MultiheadAttention
    d_plain = _DdpWrapper(_ScoredWrapper(_HybridPrefixCritic(dim=32, opt_in=False)))
    assert _critic_needs_fwad_attn_mode(d_plain) is True
    assert _critic_has_attention_ops(d_plain) is True

    # 2. With `_fwad_path_is_attn_free = True` on inner critic behind nested `.module` -> `.critic` wrappers:
    #    `_critic_needs_fwad_attn_mode` returns False while `_critic_has_attention_ops` & `record._critic_has_attention` stay True!
    d_opt = _DdpWrapper(_ScoredWrapper(_HybridPrefixCritic(dim=32, opt_in=True)))
    assert _critic_needs_fwad_attn_mode(d_opt) is False
    assert _critic_has_attention_ops(d_opt) is True

    # Cycle protection: cyclic wrapper reference must terminate cleanly without RecursionError
    class _CycleWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Linear(8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    cyc = _CycleWrapper()
    cyc.__dict__["critic"] = cyc
    cyc.__dict__["module"] = cyc
    assert _critic_needs_fwad_attn_mode(cyc) is False

    # 3. Exact numerical parity (penalty value + parameter gradients) between opt-in (attn_mode=False) and attn_mode=True
    init.deterministic_orthogonal_(d_plain, seed=91)
    d_opt_clone = copy.deepcopy(d_plain)
    d_opt_clone.module.critic._fwad_path_is_attn_free = True

    rec_v22 = get_recipe("unified_v22", batch_size=16)
    opt_a = rec_v22.make_critic_optimizer(d_plain)
    pen_a = rec_v22.make_critic_penalty(opt_a)
    opt_b = rec_v22.make_critic_optimizer(d_opt_clone)
    pen_b = rec_v22.make_critic_penalty(opt_b)
    assert opt_b.record._critic_has_attention is True
    assert pen_a.regularizer._should_use_fwad_attn_mode(d_plain) is True
    assert pen_b.regularizer._should_use_fwad_attn_mode(d_opt_clone) is False

    rng_p = torch.Generator().manual_seed(123)
    xr = torch.randn(16, 4, 8, generator=rng_p)
    xf = torch.randn(16, 4, 8, generator=rng_p)
    torch.manual_seed(505)
    pa = pen_a(d_plain, xr, xf)
    pa.backward()
    torch.manual_seed(505)
    pb = pen_b(d_opt_clone, xr, xf)
    pb.backward()
    assert math.isclose(float(pa.item()), float(pb.item()), rel_tol=1e-6, abs_tol=1e-7), (
        f"Opt-in attn_mode=False diverged from attn_mode=True: {pa.item()} vs {pb.item()}"
    )
    for ga, gb in zip(d_plain.parameters(), d_opt_clone.parameters()):
        if ga.grad is not None and gb.grad is not None:
            torch.testing.assert_close(ga.grad, gb.grad, rtol=1e-5, atol=1e-6)

    # 4. Runtime fallback in `_run_fwad_call` must still stick `_critic_attn_cache[critic] = True` on NotImplementedError
    class _FailingOptInCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self._fwad_path_is_attn_free = True
            self.lin = nn.Linear(8, 1)
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            if self.calls == 1:
                raise NotImplementedError("simulated unsupported dual op under raw fwAD")
            return self.lin(x)

    d_fb = _FailingOptInCritic()
    opt_fb = rec_v22.make_critic_optimizer(d_fb)
    pen_fb = rec_v22.make_critic_penalty(opt_fb)
    assert pen_fb.regularizer._should_use_fwad_attn_mode(d_fb) is False
    x_fb = torch.randn(4, 8)
    u_fb = torch.randn(4, 8)
    y_fb, jvp_fb = pen_fb.regularizer._run_fwad_call(
        d_fb, x_fb, u_fb, critic_module=d_fb, use_attn_mode=False
    )
    assert torch.isfinite(y_fb).all() and torch.isfinite(jvp_fb).all()
    assert pen_fb.regularizer._should_use_fwad_attn_mode(d_fb) is True, (
        "Runtime fallback failed to stick True in _critic_attn_cache"
    )


def test_streaming_charts_preserve_unhit_centroid_and_variance():
    """Unhit charts must preserve last valid centroid & variance across >1000 unhit steps and re-enter cleanly."""
    from particlegan._unified_v21.charts import update_streaming_charts as update_charts_v21
    from particlegan._unified_v22.charts import _CHART_COUNT_FLOOR, update_streaming_charts as update_charts_v22

    # 1. Long unhit horizon (>1200 steps, allow_dead_revival=False) preserves unhit centroid & radius with 0 drift
    g0 = torch.Generator().manual_seed(0)
    c0 = torch.tensor([[-5.0, -5.0], [-5.0, +5.0], [+5.0, +5.0]])
    y0 = torch.cat([c0[i].unsqueeze(0).repeat(6, 1) + 0.05 * torch.randn(6, 2, generator=g0) for i in range(3)], dim=0)
    c, w, r, bc, cs, cc, csq, cfm, ph, rev = update_charts_v22(
        y0, None, None, None, None, 0.0, 0, max_charts=3, allow_dead_revival=False
    )
    unhit_idx = int((c - torch.tensor([5.0, 5.0])).norm(dim=1).argmin().item())
    c_init_unhit = c[unhit_idx].clone()
    r_init_unhit = r[unhit_idx].clone()

    y_act = torch.cat([c0[0].unsqueeze(0).repeat(8, 1), c0[1].unsqueeze(0).repeat(8, 1)], dim=0) + 0.05 * torch.randn(16, 2, generator=g0)
    for _ in range(1200):
        c, w, r, bc, cs, cc, csq, cfm, ph, rev = update_charts_v22(
            y_act, cs, cc, csq, cfm, ph, rev, max_charts=3, allow_dead_revival=False
        )
    torch.testing.assert_close(c[unhit_idx], c_init_unhit, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r[unhit_idx], r_init_unhit, rtol=1e-5, atol=1e-5)
    assert math.isclose(float(cc[unhit_idx].item()), _CHART_COUNT_FLOOR, rel_tol=1e-6, abs_tol=0.0)
    assert float(w[unhit_idx].item()) < 1e-6

    # 2. Clean re-entry when unhit chart is hit again later
    y_rehit = torch.cat([
        c0[0].unsqueeze(0).repeat(6, 1),
        c0[1].unsqueeze(0).repeat(6, 1),
        torch.tensor([[5.1, 5.1]]).repeat(4, 1),
    ], dim=0) + 0.02 * torch.randn(16, 2, generator=g0)
    c_re, w_re, r_re, bc_re, cs_re, cc_re, csq_re, cfm_re, ph_re, rev_re = update_charts_v22(
        y_rehit, cs, cc, csq, cfm, ph, rev, max_charts=3, allow_dead_revival=False
    )
    assert float(bc_re[unhit_idx].item()) == 4.0
    assert float(cc_re[unhit_idx].item()) > 1e-2
    assert float((c_re[unhit_idx] - torch.tensor([5.1, 5.1])).norm().item()) < 0.05
    assert torch.isfinite(r_re[unhit_idx]) and float(r_re[unhit_idx].item()) > 0.0

    # 3. Exact 0.00e+00 parity with unified_v21 on all-active charts
    g1 = torch.Generator().manual_seed(7)
    s21 = (None, None, None, None, 0.0, 0)
    s22 = (None, None, None, None, 0.0, 0)
    for _ in range(15):
        yb = torch.cat([c0[0].unsqueeze(0).repeat(8, 1), c0[1].unsqueeze(0).repeat(8, 1)], dim=0) + 0.1 * torch.randn(16, 2, generator=g1)
        out21 = update_charts_v21(yb, *s21, max_charts=2, allow_dead_revival=True)
        out22 = update_charts_v22(yb, *s22, max_charts=2, allow_dead_revival=True)
        s21 = out21[4:]
        s22 = out22[4:]
        for t1, t2 in zip(out21[:8], out22[:8]):
            assert float((t1 - t2).abs().max().item()) == 0.0







