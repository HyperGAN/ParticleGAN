"""Targeted tests for Unified-v20 high-D live endpoint reuse and non-dual SDPA/LayerNorm passthrough."""
from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch import nn

from particlegan import (
    configure_bf16_autocast,
    critic_source_context,
    float_output,
    get_recipe,
    init,
)
from particlegan._unified_v20.critic import bind_unified_v20_record
from particlegan._unified_v20.penalty import _fwad_dual_context


class _ConditionedHighDAttnCritic(nn.Module):
    """Conditioned non-image high-D critic (dim=142) with primal-only self-attention backbone."""

    def __init__(self, cand_dim: int = 142, cond_dim: int = 32, seq_len: int = 16, d_model: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = 4
        self.head_dim = d_model // self.num_heads
        self.cond_in = nn.Linear(cond_dim, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.cand_proj = nn.Linear(cand_dim, d_model)
        self.trunk = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.fwd_calls = 0
        self.seq_len = seq_len

    def forward(
        self,
        candidate: torch.Tensor,
        cond_seq: torch.Tensor,
        cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.fwd_calls += 1
        bsz = candidate.shape[0]
        h = self.ln(self.cond_in(cond_seq))
        q = self.q_proj(h).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if cond_mask is not None:
            attn_mask = cond_mask[:, None, None, :].to(dtype=torch.bool)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = self.out_proj(attn_out.transpose(1, 2).reshape(bsz, -1, self.d_model)).mean(dim=1)
        c_feat = F.silu(self.cand_proj(candidate))
        return self.trunk(torch.cat((c_feat, pooled), dim=-1)).squeeze(-1)


class _KwargScoredWrapper(nn.Module):
    """Simulates HyperGAN's ScoredCritic invoking multi-input critics via kwargs + critic_source_context."""

    def __init__(self, critic: nn.Module, *, bf16: bool = False) -> None:
        super().__init__()
        self.critic = critic
        self.bf16 = bf16

    def forward(self, candidate: torch.Tensor, **cond_kwargs: Any) -> torch.Tensor:
        with critic_source_context(self.critic, candidate):
            if self.bf16 and candidate.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return float_output(self.critic(candidate=candidate, **cond_kwargs))
            return self.critic(candidate=candidate, **cond_kwargs)


def _run_highd_step(
    critic: _ConditionedHighDAttnCritic,
    x_real: torch.Tensor,
    x_fake: torch.Tensor,
    cond_seq: torch.Tensor,
    cond_mask: torch.Tensor,
    *,
    kwarg_wrapped: bool,
    allow_live_reuse: bool,
    bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, Any], int, list[torch.Tensor]]:
    recipe = get_recipe(
        "unified_v20",
        batch_size=int(x_real.shape[0]),
        z_dim=16,
        num_particles=32,
        total_steps=5,
        training_precision="bf16_channels_last" if bf16 else "float32",
    )
    opt_d = recipe.make_critic_optimizer(critic)
    loss_fn = recipe.make_loss()
    bind_unified_v20_record(opt_d.record, loss_fn)
    pen_fn = recipe.make_critic_penalty(opt_d, collect_stats=True)
    if bf16:
        configure_bf16_autocast(recipe, critic, True)

    critic.fwd_calls = 0
    if kwarg_wrapped:
        caller: nn.Module = _KwargScoredWrapper(critic, bf16=bf16)
        d_r = caller(x_real, cond_seq=cond_seq, cond_mask=cond_mask)
        d_f = caller(x_fake, cond_seq=cond_seq, cond_mask=cond_mask)
    else:
        caller = critic
        d_r = caller(x_real, cond_seq, cond_mask)
        d_f = caller(x_fake, cond_seq, cond_mask)

    assert critic.fwd_calls == 2
    d_adv = loss_fn.d_loss(d_r, d_f)
    if not allow_live_reuse:
        opt_d.record._live_captures.clear()

    if kwarg_wrapped:
        pen = pen_fn(caller, x_real, x_fake, cond_seq=cond_seq, cond_mask=cond_mask)
    else:
        pen = pen_fn(caller, x_real, x_fake, cond_seq, cond_mask)

    total = d_adv + pen
    opt_d.zero_grad(set_to_none=True)
    total.backward()
    grads = [p.grad.detach().clone() for p in critic.parameters()]
    return pen.detach().clone(), dict(pen_fn.last_stats), critic.fwd_calls, grads


@pytest.mark.parametrize("kwarg_wrapped", [False, True], ids=["positional", "kwarg_wrapped"])
def test_penalty_highd_general_reuses_live_endpoints_exact_parity_cpu(kwarg_wrapped: bool) -> None:
    """_penalty_highd_general reuses d_loss endpoints with 0 extra endpoint fwds and identical penalty + grads."""
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    base = init.deterministic_orthogonal_(_ConditionedHighDAttnCritic(), seed=7)
    critic_reuse = copy.deepcopy(base)
    critic_fresh = copy.deepcopy(base)

    b = 8
    x_real = torch.randn(b, 142)
    x_fake = torch.randn(b, 142)
    cond_seq = torch.randn(b, 16, 32)
    cond_mask = torch.ones(b, 16, dtype=torch.bool)
    cond_mask[:, -2:] = False

    pen_reuse, stats_reuse, calls_reuse, grads_reuse = _run_highd_step(
        critic_reuse, x_real, x_fake, cond_seq, cond_mask, kwarg_wrapped=kwarg_wrapped, allow_live_reuse=True
    )
    pen_fresh, stats_fresh, calls_fresh, grads_fresh = _run_highd_step(
        critic_fresh, x_real, x_fake, cond_seq, cond_mask, kwarg_wrapped=kwarg_wrapped, allow_live_reuse=False
    )

    assert stats_reuse["live_endpoints_reused"] is True
    assert stats_fresh["live_endpoints_reused"] is False
    assert stats_reuse["grad_mode"] == "fwad_debiased"
    assert stats_fresh["grad_mode"] == "fwad_debiased"
    # Reusing live endpoints eliminates BOTH redundant live(x_real) and live(x_fake) forwards.
    assert calls_fresh - calls_reuse == 2, f"Expected 2 saved live calls, got fresh={calls_fresh} vs reuse={calls_reuse}"

    torch.testing.assert_close(pen_reuse, pen_fresh, rtol=1e-6, atol=1e-6)
    for g_r, g_f in zip(grads_reuse, grads_fresh):
        torch.testing.assert_close(g_r, g_f, rtol=1e-5, atol=1e-5)


def test_penalty_highd_general_live_reuse_safety_guards_cpu() -> None:
    """Stale freed graphs, mismatched conditioning, and identical real/fake inputs stay safe."""
    torch.set_num_threads(1)
    torch.manual_seed(42)
    critic = init.deterministic_orthogonal_(_ConditionedHighDAttnCritic(), seed=11)
    recipe = get_recipe("unified_v20", batch_size=6, z_dim=16, num_particles=32, total_steps=5, training_precision="float32")
    opt_d = recipe.make_critic_optimizer(critic)
    loss_fn = recipe.make_loss()
    bind_unified_v20_record(opt_d.record, loss_fn)
    pen_fn = recipe.make_critic_penalty(opt_d, collect_stats=True)
    wrapped = _KwargScoredWrapper(critic, bf16=False)

    xr = torch.randn(6, 142)
    xf = torch.randn(6, 142)
    cond_a = torch.randn(6, 16, 32)
    cond_b = torch.randn(6, 16, 32)
    mask = torch.ones(6, 16, dtype=torch.bool)

    # 1. After d_adv.backward() frees the graph, live endpoints must NOT be reused.
    dr = wrapped(xr, cond_seq=cond_a, cond_mask=mask)
    df = wrapped(xf, cond_seq=cond_a, cond_mask=mask)
    opt_d.zero_grad(set_to_none=True)
    loss_fn.d_loss(dr, df).backward()
    pen_after_bwd = pen_fn(wrapped, xr, xf, cond_seq=cond_a, cond_mask=mask)
    assert pen_fn.last_stats["live_endpoints_reused"] is False
    pen_after_bwd.backward()
    assert torch.isfinite(pen_after_bwd)

    # 2. Conditioning mismatch between d_loss and penalty must NOT reuse mismatched endpoints.
    opt_d.zero_grad(set_to_none=True)
    dr2 = wrapped(xr, cond_seq=cond_a, cond_mask=mask)
    df2 = wrapped(xf, cond_seq=cond_a, cond_mask=mask)
    loss_a = loss_fn.d_loss(dr2, df2)
    pen_mismatch = pen_fn(wrapped, xr, xf, cond_seq=cond_b, cond_mask=mask)
    assert pen_fn.last_stats["live_endpoints_reused"] is False
    (loss_a + pen_mismatch).backward()
    assert torch.isfinite(pen_mismatch)

    # 3. Identical real/fake tensor (exclude_out guard) matches two distinct live captures cleanly.
    opt_d.zero_grad(set_to_none=True)
    dr3 = wrapped(xr, cond_seq=cond_a, cond_mask=mask)
    df3 = wrapped(xr, cond_seq=cond_a, cond_mask=mask)
    loss_same = loss_fn.d_loss(dr3, df3)
    calls_before = critic.fwd_calls
    pen_same = pen_fn(wrapped, xr, xr, cond_seq=cond_a, cond_mask=mask)
    assert pen_fn.last_stats["live_endpoints_reused"] is True
    assert critic.fwd_calls - calls_before == 2  # only the 2 stacked fwAD passes
    (loss_same + pen_same).backward()
    assert torch.isfinite(pen_same)

    # 4. Uneven batch sizes (unconditioned dim > 16 -> _penalty_highd_general) reuse live endpoints identically.
    disc_uneven = init.deterministic_orthogonal_(nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)), seed=19)
    disc_uneven_fresh = copy.deepcopy(disc_uneven)
    rec_u = get_recipe("unified_v20", batch_size=6, z_dim=8, num_particles=16, total_steps=5, training_precision="float32")
    opt_u1, opt_u2 = rec_u.make_critic_optimizer(disc_uneven), rec_u.make_critic_optimizer(disc_uneven_fresh)
    loss_u1, loss_u2 = rec_u.make_loss(), rec_u.make_loss()
    bind_unified_v20_record(opt_u1.record, loss_u1)
    bind_unified_v20_record(opt_u2.record, loss_u2)
    pen_u1 = rec_u.make_critic_penalty(opt_u1, collect_stats=True)
    pen_u2 = rec_u.make_critic_penalty(opt_u2, collect_stats=True)
    xr_u = torch.randn(6, 64)
    xf_u = torch.randn(4, 64)
    dr_u1, df_u1 = disc_uneven(xr_u), disc_uneven(xf_u)
    dr_u2, df_u2 = disc_uneven_fresh(xr_u), disc_uneven_fresh(xf_u)
    adv_u1, adv_u2 = loss_u1.d_loss(dr_u1, df_u1), loss_u2.d_loss(dr_u2, df_u2)
    opt_u2.record._live_captures.clear()
    p_u1 = pen_u1(disc_uneven, xr_u, xf_u)
    p_u2 = pen_u2(disc_uneven_fresh, xr_u, xf_u)
    assert pen_u1.last_stats["live_endpoints_reused"] is True
    assert pen_u2.last_stats["live_endpoints_reused"] is False
    torch.testing.assert_close(p_u1, p_u2, rtol=1e-6, atol=1e-6)
    (adv_u1 + p_u1).backward()
    (adv_u2 + p_u2).backward()
    for p1, p2 in zip(disc_uneven.parameters(), disc_uneven_fresh.parameters()):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-5)

    # 5. Conditioned critic with BatchNorm1d reuses live endpoints and preserves BN.training state.
    class _CondBNCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(32)
            self.fc_in = nn.Linear(64 + 8, 32)
            self.fc_out = nn.Linear(32, 1)

        def forward(self, candidate: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            return self.fc_out(F.silu(self.bn(self.fc_in(torch.cat((candidate, cond), dim=-1))))).squeeze(-1)

    bn_critic = init.deterministic_orthogonal_(_CondBNCritic(), seed=23)
    bn_critic.train()
    opt_bn = rec_u.make_critic_optimizer(bn_critic)
    loss_bn = rec_u.make_loss()
    bind_unified_v20_record(opt_bn.record, loss_bn)
    pen_bn = rec_u.make_critic_penalty(opt_bn, collect_stats=True)
    xr_b, xf_b, c_b = torch.randn(6, 64), torch.randn(6, 64), torch.randn(6, 8)
    dr_b, df_b = bn_critic(xr_b, c_b), bn_critic(xf_b, c_b)
    l_b = loss_bn.d_loss(dr_b, df_b) + pen_bn(bn_critic, xr_b, xf_b, c_b)
    assert pen_bn.last_stats["live_endpoints_reused"] is True
    assert bn_critic.bn.training is True
    l_b.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bn_critic.parameters())


def test_fwad_safe_attention_mode_primal_passthrough_and_dual_mask_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-dual SDPA/LayerNorm bypass Python math decomposition inside _fwad_dual_context(True)."""
    import particlegan._unified_v20.penalty as pen_mod

    decomposed_calls = [0]
    orig_decomposed = pen_mod._fwad_safe_sdpa_decomposed

    def _spy_decomposed(*args: Any, **kwargs: Any) -> torch.Tensor:
        decomposed_calls[0] += 1
        return orig_decomposed(*args, **kwargs)

    monkeypatch.setattr(pen_mod, "_fwad_safe_sdpa_decomposed", _spy_decomposed)

    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, 8, requires_grad=True)
    k = torch.randn(2, 4, 16, 8, requires_grad=True)
    v = torch.randn(2, 4, 16, 8, requires_grad=True)
    ln = nn.LayerNorm(8)
    x_ln = torch.randn(2, 16, 8, requires_grad=True)

    # 1. Purely primal inputs pass straight through without entering _fwad_safe_sdpa_decomposed.
    with _fwad_dual_context(True):
        out_p = F.scaled_dot_product_attention(q, k, v)
        ln_p = ln(x_ln)
    assert decomposed_calls[0] == 0
    assert fwAD.unpack_dual(out_p)[1] is None
    assert fwAD.unpack_dual(ln_p)[1] is None
    (out_p.square().mean() + ln_p.square().mean()).backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v, x_ln))

    # 2. Dual attn_mask with primal q/k/v MUST still propagate the mask tangent cleanly.
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    m_p = torch.randn(2, 1, 16, 16, requires_grad=True)
    m_t = torch.randn(2, 1, 16, 16)
    with _fwad_dual_context(True):
        out_m = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=fwAD.make_dual(m_p, m_t))
        _, ot_m = fwAD.unpack_dual(out_m)
    assert decomposed_calls[0] == 1
    assert ot_m is not None and float(ot_m.abs().max().item()) > 1e-6
    ot_m.square().mean().backward()
    assert m_p.grad is not None and torch.isfinite(m_p.grad).all()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA high-D penalty reuse & BF16 FMHA test")
def test_cuda_highd_general_bf16_live_reuse_and_primal_fmha() -> None:
    """On CUDA BF16: kwarg-wrapped high-D critic reuses live endpoints and runs Flash/MemEff SDPA on primal backbone."""
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Native BF16 not supported on this CUDA device")

    dev = torch.device("cuda")
    torch.manual_seed(123)
    base = init.deterministic_orthogonal_(_ConditionedHighDAttnCritic(seq_len=128, d_model=192), seed=13).to(dev)
    critic_reuse = copy.deepcopy(base)
    critic_fresh = copy.deepcopy(base)

    b = 4
    xr = torch.randn(b, 142, device=dev)
    xf = torch.randn(b, 142, device=dev)
    cond_seq = torch.randn(b, 128, 32, device=dev)
    cond_mask = torch.ones(b, 128, dtype=torch.bool, device=dev)

    pen_reuse, stats_reuse, calls_reuse, grads_reuse = _run_highd_step(
        critic_reuse, xr, xf, cond_seq, cond_mask, kwarg_wrapped=True, allow_live_reuse=True, bf16=True
    )
    pen_fresh, stats_fresh, calls_fresh, grads_fresh = _run_highd_step(
        critic_fresh, xr, xf, cond_seq, cond_mask, kwarg_wrapped=True, allow_live_reuse=False, bf16=True
    )

    assert stats_reuse["live_endpoints_reused"] is True
    assert stats_fresh["live_endpoints_reused"] is False
    assert calls_fresh - calls_reuse == 2
    assert torch.isfinite(pen_reuse) and torch.isfinite(pen_fresh)
    torch.testing.assert_close(pen_reuse, pen_fresh, rtol=1e-4, atol=1e-4)
    for g_r, g_f in zip(grads_reuse, grads_fresh):
        assert torch.isfinite(g_r).all() and torch.isfinite(g_f).all()
        torch.testing.assert_close(g_r, g_f, rtol=2e-3, atol=2e-3)

    # Verify primal-only SDPA inside _fwad_dual_context(True) executes Flash/MemEfficient kernel (not math).
    q = torch.randn(4, 6, 256, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(4, 6, 256, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(4, 6, 256, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        with _fwad_dual_context(True):
            out = F.scaled_dot_product_attention(q, k, v)
        out.square().mean().backward()
    fused_hits = [
        e.key
        for e in prof.key_averages()
        if any(tok in e.key.lower() for tok in ("flash", "fmha", "efficient", "cudnn"))
    ]
    assert fused_hits, "Expected fused Flash/MemEfficient/cuDNN SDPA kernel for non-dual tensors inside _fwad_dual_context"
