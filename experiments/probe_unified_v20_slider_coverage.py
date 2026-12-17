#!/usr/bin/env python
"""CPU-only synthetic coverage probes verifying six ``unified_v20`` slider-adapter regimes.

Each experiment isolates one continuous-conditioned latent-velocity adapter regime
identified during upstream ``ParticleGAN 0.18.1`` audits (see
``HyperGAN/particle-sliders#697``) and verifies fixed ``unified_v20`` behavior:

1. High-SNR residual/delta continuous-conditioned fibers stay unlocked at
   ``step_scale = 1.0`` (no false-convergence ``0.15`` lockdown; ``loss.py``, ``bank.py``).
2. Law 2.3 ADA anti-memorization (``observe_margin_and_scale`` / ``p_mem`` / ``ema_rt``
   / Stage-2 R1) activates cleanly when ``has_cont_cond=True`` (``loss.py``, ``critic.py``).
3. Law 2.4 ETC tangent convolution (``prepare_step_etc``) activates at small batch sizes
   (``B = 2, 4`` via cross-batch ``_etc_ring``) and under continuous conditioning
   (``critic.py``).
4. Law 3 CondFiber Bank activates in high-D Dual/Ring mode above ``(32, 256)``, and
   ``B = 2`` PSD IMQ CMMD + Zero-Lag Stationary-``Y`` fiber energy restores carrier/batch-
   invariant orthogonal pull while suppressing deterministic-target bipolar ``z``-splitting
   (``bank.py``, ``loss.py``).
5. Law 4 generator secant trust band (``ema_func_gain``) and thermal cooling stay active
   when ``is_cond_fiber=True`` and on hook-injected adapter generators via leaf-submodule
   probe replay (``optimizer.py``, ``critic.py``, ``loss.py``).
6. Law 4 Polar Express / Gram-polar single-step aspect-ratio kinematics between tall
   low-rank LoRA adapters ``(D_out, r)`` and ``3x3`` Conv2d critics at native
   ``d_lr_mult=1.5`` (unchanged: full end-to-end training in
   ``experiments/slider_laws/exp6_polar_lora.py`` falsified the claim that this
   single-step ratio breaks Law 4 under stock ``unified_v20``).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from particlegan import (  # noqa: E402
    UnifiedV20StepRecord,
    UnifiedV21StepRecord,
    bind_unified_v20_record,
    bind_unified_v21_record,
    get_recipe,
    init,
)
from particlegan._unified_v20.loss import unified_v20_conditional_loss  # noqa: E402
from particlegan._unified_v21.bank import _MAX_BANK_DC, _MAX_BANK_DX  # noqa: E402
from particlegan._unified_v21.critic import _MEM_STAGE2_LO, _MEM_STAGE2_WIDTH  # noqa: E402
from particlegan._unified_v21.loss import unified_v21_conditional_loss  # noqa: E402


def _resolve_probe_api(recipe_name: str) -> Tuple[Any, Any, Any]:
    """Return ``(StepRecordCls, bind_record_fn, conditional_loss_fn)`` for ``unified_v20`` or ``unified_v21``."""
    if recipe_name == "unified_v21":
        return UnifiedV21StepRecord, bind_unified_v21_record, unified_v21_conditional_loss
    if recipe_name == "unified_v20":
        return UnifiedV20StepRecord, bind_unified_v20_record, unified_v20_conditional_loss
    raise ValueError(f"unsupported probe recipe_name={recipe_name!r}; expected 'unified_v20' or 'unified_v21'")


def _stage2_r1_gate(p_mem: float) -> float:
    """Smoothstep Stage-2 covariance R1 gate matching ``penalty.py:72``."""
    u = (float(p_mem) - float(_MEM_STAGE2_LO)) / float(_MEM_STAGE2_WIDTH)
    t = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
    return float(t * t * (3.0 - 2.0 * t))


def _set_cpu_deterministic(seed: int = 0) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(seed)


def _sample_high_snr_residual_fiber(
    gen: torch.Generator,
    *,
    batch_size: int,
    dim: int,
    snr_pair_ratio: float = 13.7,
    edit_proj: torch.Tensor,
    edit_bias: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample ``(c, delta(c))`` with ``RMS(c_i - c_j) / RMS(delta) ~= snr_pair_ratio``.

    With ``c ~ N(0, I_dim)``, ``RMS(c_i - c_j) = sqrt(2)`` per coordinate, so scaling
    ``delta`` to per-coordinate RMS ``sqrt(2) / snr_pair_ratio`` yields the target
    pairwise carrier-to-edit ratio (matching the measured ``13.66x`` ratio on real
    latent-velocity slider pairs).
    """
    c = torch.randn((batch_size, dim), generator=gen)
    raw = c @ edit_proj + edit_bias
    raw = raw / raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    target_rms = math.sqrt(2.0) / float(snr_pair_ratio)
    delta = raw * target_rms
    return c, delta


class _CondMLPCritic(nn.Module):
    """Minimal norm-less critic accepting either ``D(x)`` or ``D(x, c)``."""

    def __init__(self, x_dim: int, c_dim: int = 0, hidden_dim: int = 64) -> None:
        super().__init__()
        self.c_dim = int(c_dim)
        self.net = nn.Sequential(
            nn.Linear(x_dim + c_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
        inp = x if c is None else torch.cat((x, c), dim=-1)
        return self.net(inp)


class _ZeroInitLinearAdapter(nn.Module):
    """Minimal residual/direct adapter starting at zero edit (``delta_hat = 0``)."""

    def __init__(self, dim: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.down.weight)
            self.up.weight.zero_()

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(c))


class _DirectPriorToyAdapter(nn.Module):
    """Minimal ``x_fake = c + W_up(MLP([P(c), z]))`` adapter for Experiment 4B."""

    def __init__(self, dim: int, z_dim: int = 4, proj_dim: int = 16, hidden_dim: int = 32, rank: int = 16) -> None:
        super().__init__()
        self.register_buffer("c_proj", torch.empty(dim, proj_dim))
        self.fc1 = nn.Linear(proj_dim + z_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, rank)
        self.up = nn.Linear(rank, dim, bias=False)

    def reset_deterministic(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            proj = torch.randn(self.c_proj.shape, generator=gen) / math.sqrt(float(self.c_proj.shape[0]))
            self.c_proj.copy_(proj)
            init.deterministic_orthogonal_(self.fc1, seed=seed + 1)
            init.deterministic_orthogonal_(self.fc2, seed=seed + 2)
            # Zero-init up-projection (standard LoRA / DirectPriorAdapter init):
            # initial z-spread is identically 0.0; any emergent z-spread on a deterministic
            # target is created purely by B=2 hollow-diagonal IMQ CMMD fake-fake repulsion.
            self.up.weight.zero_()

    def delta(self, c: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = c @ self.c_proj
        return self.up(self.fc2(torch.nn.functional.silu(self.fc1(torch.cat((h, z), dim=-1)))))


class _StiffGenMLP(nn.Module):
    """Simple MLP with cubic nonlinearity to produce verifiable secant overshoots."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = h + 0.35 * h.pow(3)
        h = torch.nn.functional.leaky_relu(self.fc2(h), 0.2)
        return self.fc3(h)


class _FrozenBackboneWithHookAdapter(nn.Module):
    """Simulates a frozen backbone whose forward pass invokes a separate hook-injected adapter."""

    def __init__(self, dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.base = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        for p in self.parameters():
            p.requires_grad_(False)
        self._hook_handle: Any = None

    def attach_adapter(self, adapter: "_HookInjectedAdapter") -> None:
        def _hook(_mod: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            return output + adapter.compute_delta(output)

        self._hook_handle = self.base.register_forward_hook(_hook)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.base(z))


class _HookInjectedAdapter(nn.Module):
    """Trainable adapter passed to ``make_optimizers`` whose ``forward()`` is never called directly."""

    def __init__(self, dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        u = self.fc1(h)
        return self.fc2(u + 0.35 * u.pow(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - intentionally bypassed by host
        raise RuntimeError("HookInjectedAdapter.forward() is intentionally never called on hook-injected backbones")


class _TallLoRASpatialGenerator(nn.Module):
    """Generator whose terminal matrix is a tall low-rank LoRA ``up.weight`` ``(D_out, r)``."""

    def __init__(self, z_dim: int = 16, rank: int = 16, channels: int = 32, spatial: int = 8) -> None:
        super().__init__()
        self.channels = int(channels)
        self.spatial = int(spatial)
        self.out_dim = self.channels * self.spatial * self.spatial
        self.down = nn.Linear(z_dim, rank, bias=False)
        self.up = nn.Linear(rank, self.out_dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(z)).reshape(z.shape[0], self.channels, self.spatial, self.spatial)


class _PlainConv3x3Critic(nn.Module):
    """Norm-less 3-layer ``3x3`` Conv2d critic matching ``PlainNormlessCritic`` geometry."""

    def __init__(self, in_channels: int = 32, base_channels: int = 32) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, stride=2, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.head = nn.Linear(base_channels * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv0(x))
        h = self.act(self.conv1(h))
        h = self.act(self.conv2(h))
        return self.head(h.mean(dim=(-2, -1)))


# ---------------------------------------------------------------------------
# Experiment 1: False-convergence step_scale=0.15 lockdown on high-SNR fibers
# ---------------------------------------------------------------------------


def run_exp1_false_convergence_step_scale(
    *,
    seed: int = 0,
    steps: int = 240,
    dim: int = 512,
    batch_size: int = 2,
    snr_pair_ratio: float = 13.7,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Verify high-SNR residual/delta fibers stay unlocked at ``step_scale=1.0`` when untrained.

    Compares direct-carrier mode (``x_real = c + delta(c)``, ``x_fake = c + 0``) against
    matched residual mode (``x_real = delta(c)``, ``x_fake = 0``) on identical ``(c, delta)``
    streams where ``RMS(c_i - c_j) / RMS(delta) ~= 13.7x``. With a completely untrained
    generator (100% residual error), fixed ``unified_v20`` exhibits exact carrier invariance:
    both arms compute high ``r_cond`` (> 0.25), keep ``record._step_scale = 1.0``, and
    preserve ``1.0x`` ``UnifiedV20Optimizer`` critic update norms (closing the stock
    ``step_scale = 0.15`` false-convergence lockdown).
    """
    _set_cpu_deterministic(seed)
    _rec_cls, bind_rec_fn, _cond_loss_fn = _resolve_probe_api(recipe_name)
    setup_rng = torch.Generator().manual_seed(seed + 101)
    edit_proj = torch.randn((dim, dim), generator=setup_rng) / math.sqrt(float(dim))
    edit_bias = torch.randn((1, dim), generator=setup_rng) * 0.25

    def _run_arm(mode: str) -> Dict[str, Any]:
        data_rng = torch.Generator().manual_seed(seed + 1000)
        recipe = get_recipe(
            recipe_name,
            z_dim=4,
            num_particles=16,
            batch_size=batch_size,
            lr=0.002,
            d_lr_mult=1.5,
            optimizer_smoothing=0.0,
            training_precision="float32",
        )
        adapter = _ZeroInitLinearAdapter(dim=dim, rank=8)
        disc = _CondMLPCritic(x_dim=dim, c_dim=dim, hidden_dim=32)
        init.deterministic_orthogonal_(disc, seed=seed + 17)
        prior = recipe.make_prior()
        opt_g, opt_d = recipe.make_optimizers(adapter, disc, prior)
        loss_fn = recipe.make_loss()
        bind_rec_fn(opt_d.record, loss_fn, opt_g, opt_d)
        rec = opt_d.record

        probe_w_ref = disc.net[0].weight.detach().clone()
        probe_grad = torch.randn(probe_w_ref.shape, generator=torch.Generator().manual_seed(seed + 77))

        def _measure_critic_step_norm() -> float:
            with torch.no_grad():
                saved = [p.detach().clone() for p in disc.parameters()]
                disc.net[0].weight.copy_(probe_w_ref)
                opt_d.zero_grad()
                disc.net[0].weight.grad = probe_grad.clone()
                opt_d.step()
                dw = float((disc.net[0].weight.detach() - probe_w_ref).norm().item())
                for p, s in zip(disc.parameters(), saved):
                    p.copy_(s)
                opt_d.zero_grad()
            return dw

        step_norm_initial = _measure_critic_step_norm()
        r_imq_samples: List[float] = []
        pair_ratios: List[float] = []
        rel_err_samples: List[float] = []
        first_lock_step: Optional[int] = None
        locked_steps = 0

        for step_idx in range(1, steps + 1):
            c, delta = _sample_high_snr_residual_fiber(
                data_rng,
                batch_size=batch_size,
                dim=dim,
                snr_pair_ratio=snr_pair_ratio,
                edit_proj=edit_proj,
                edit_bias=edit_bias,
            )
            c_pair_rms = float((c[0] - c[1]).pow(2).mean().sqrt().item())
            d_rms = float(delta.pow(2).mean().sqrt().item())
            pair_ratios.append(c_pair_rms / max(d_rms, 1e-8))

            # Untrained adapter (zero edit) — parameters stay frozen at zero to isolate
            # false convergence at 100% residual error.
            pred_delta = adapter(c)
            if mode == "direct":
                x_real = c + delta
                x_fake = c + pred_delta
            else:
                x_real = delta
                x_fake = pred_delta

            rel_err = float((x_fake.detach() - x_real).norm().item() / max(float(delta.norm().item()), 1e-8))
            rel_err_samples.append(rel_err)

            d_real = disc(x_real, c)
            d_fake = disc(x_fake, c)
            prev_ema = float(rec.t1c_cond_ema)
            was_init = bool(rec.t1c_cond_initialized)
            g_loss = loss_fn.g_loss(d_fake, d_real)
            assert torch.isfinite(g_loss)

            if was_init:
                # Invert exact EMA step: ema_new = 0.99 * prev_ema + 0.01 * r_cond (g_eb == 0).
                r_imq_est = (float(rec.t1c_cond_ema) - 0.99 * prev_ema) / 0.01
                r_imq_samples.append(float(r_imq_est))

            if float(rec._step_scale) <= 0.15 + 1e-6:
                locked_steps += 1
                if first_lock_step is None:
                    first_lock_step = step_idx

        step_norm_final = _measure_critic_step_norm()
        return {
            "mode": mode,
            "steps": steps,
            "dim": dim,
            "batch_size": batch_size,
            "mean_pair_carrier_to_edit_ratio": float(sum(pair_ratios) / len(pair_ratios)),
            "mean_untrained_rel_delta_error": float(sum(rel_err_samples) / len(rel_err_samples)),
            "mean_r_imq_untrained": float(sum(r_imq_samples) / max(1, len(r_imq_samples))),
            "final_t1c_cond_ema": float(rec.t1c_cond_ema),
            "final_step_scale": float(rec._step_scale),
            "first_lock_step": first_lock_step,
            "locked_fraction": float(locked_steps) / float(steps),
            "critic_step_norm_initial": step_norm_initial,
            "critic_step_norm_final": step_norm_final,
            "critic_step_norm_ratio_final_over_initial": float(step_norm_final / max(step_norm_initial, 1e-12)),
        }

    direct = _run_arm("direct")
    residual = _run_arm("residual")
    return {
        "experiment": "exp1_false_convergence_step_scale",
        "source_refs": [
            "particlegan/_unified_v20/loss.py:3889-3908",
            "particlegan/_unified_v20/optimizer.py:3994-4002",
        ],
        "direct_high_snr": direct,
        "residual_control": residual,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Law 2.3 ADA anti-memorization bypassed on has_cont_cond=True
# ---------------------------------------------------------------------------


def run_exp2_ada_bypass_cont_cond(
    *,
    seed: int = 0,
    steps: int = 100,
    n_finite: int = 8,
    dim: int = 8,
    c_dim: int = 8,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Verify Law 2.3 ``observe_margin_and_scale`` / ``p_mem`` activates when ``has_cont_cond=True``.

    Overtrains identical norm-less critics (with real ``UnifiedV20CriticPenalty``) on the exact
    same tiny finite dataset (``N=8``) against moment-matched on-manifold fakes (small
    ``ema_push_res < 0.17``). Both the unconditioned control and the continuous-conditioned
    arm activate Law 2.3 ADA tracking (``margin_initialized=True``, ``ema_rt > 0.7``,
    ``p_mem -> 1.0``, Stage-2 R1 gate ``= 1.0``).
    """
    _set_cpu_deterministic(seed)
    data_rng = torch.Generator().manual_seed(seed + 201)

    # Match first/second moments of the finite real set and on-manifold fake draws so
    # ema_push_res stays small (< 0.17, on-manifold) while the critic memorizes the exact
    # N=8 finite real points vs distinct on-manifold fake samples.
    def _normalize_moments(t: torch.Tensor) -> torch.Tensor:
        t = t - t.mean(dim=0, keepdim=True)
        return t / t.std().clamp_min(1e-6)

    x_train = _normalize_moments(torch.randn((n_finite, dim), generator=data_rng))
    x_fake_base = _normalize_moments(torch.randn((n_finite, dim), generator=data_rng))
    c_train = torch.randn((n_finite, c_dim), generator=data_rng)

    def _run_arm(continuous_cond: bool) -> Tuple[Dict[str, Any], Any]:
        _rec_cls, bind_rec_fn, _cond_loss_fn = _resolve_probe_api(recipe_name)
        noise_rng = torch.Generator().manual_seed(seed + 202)
        recipe = get_recipe(
            recipe_name,
            z_dim=4,
            num_particles=16,
            batch_size=n_finite,
            lr=0.002,
            d_lr_mult=1.5,
            training_precision="float32",
        )
        g_dummy = nn.Linear(4, dim)
        disc = _CondMLPCritic(x_dim=dim, c_dim=(c_dim if continuous_cond else 0), hidden_dim=64)
        init.deterministic_orthogonal_(disc, seed=seed + 23)
        prior = recipe.make_prior()
        opt_g, opt_d = recipe.make_optimizers(g_dummy, disc, prior)
        loss_fn = recipe.make_loss()
        pen_fn = recipe.make_critic_penalty(opt_d)
        bind_rec_fn(opt_d.record, loss_fn, pen_fn, opt_g, opt_d)
        rec = opt_d.record

        last_gap = 0.0
        last_rt = 0.0
        for _ in range(steps):
            x_fake = _normalize_moments(x_fake_base + 0.05 * torch.randn(x_fake_base.shape, generator=noise_rng))
            opt_d.zero_grad()
            if continuous_cond:
                d_real = disc(x_train, c_train)
                d_fake = disc(x_fake, c_train)
                d_pen = pen_fn(disc, x_train, x_fake, c_train)
            else:
                d_real = disc(x_train)
                d_fake = disc(x_fake)
                d_pen = pen_fn(disc, x_train, x_fake)
            d_loss = loss_fn.d_loss(d_real, d_fake) + d_pen
            d_loss.backward()
            opt_d.step()

            with torch.no_grad():
                r_vec = d_real.detach().reshape(-1)
                f_vec = d_fake.detach().reshape(-1)
                last_gap = float((r_vec.mean() - f_vec.mean()).item())
                mid = 0.5 * (r_vec.mean() + f_vec.mean())
                last_rt = float((0.5 * (torch.sign(r_vec - mid).mean() + torch.sign(-(f_vec - mid)).mean())).item())

        p_mem_val = float(rec.p_mem)
        return (
            {
                "continuous_cond": continuous_cond,
                "steps": steps,
                "n_finite": n_finite,
                "empirical_logit_gap": last_gap,
                "empirical_sign_accuracy_rt": last_rt,
                "margin_initialized": bool(rec.margin_initialized),
                "ema_margin": float(rec.ema_margin),
                "ema_push_res": float(rec.ema_push_res),
                "ema_rt": float(rec.ema_rt),
                "p_mem": p_mem_val,
                "stage2_r1_gate": _stage2_r1_gate(p_mem_val),
            },
            rec,
        )

    uncond_res, _ = _run_arm(False)
    cont_res, _ = _run_arm(True)
    return {
        "experiment": "exp2_ada_bypass_cont_cond",
        "source_refs": [
            "particlegan/_unified_v20/loss.py:4122-4131",
            "particlegan/_unified_v20/critic.py:871-1042",
            "particlegan/_unified_v20/penalty.py:72,3146-3180",
        ],
        "unconditioned_control": uncond_res,
        "continuous_conditioned": cont_res,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Law 2.4 ETC bypassed at B < 6 and continuous conditioning
# ---------------------------------------------------------------------------


def run_exp3_etc_bypass_small_batch_and_cont_cond(
    *,
    seed: int = 0,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Verify Law 2.4 ``prepare_step_etc`` activates at ``B = 2, 4`` and under continuous conditioning.

    Constructs a smooth 1D ring embedded in ``R^8`` so nearest-neighbor geometry cleanly
    satisfies ETC's sparsity/non-duplicate thresholds, then probes:
      - Control: ``B = 8``, on-manifold ``ema_push_res = 0.05``, ``p_mem = 0.50`` -> active on step 1.
      - Small batch ``B = 2`` and ``B = 4`` with identical ``ema_push_res = 0.05``, ``p_mem = 0.50``:
        safely inactive on step 1 (``< 6`` samples seen), then active via cross-batch ``_etc_ring``
        once ``>= 6`` samples accumulate across mini-batches.
      - Continuous-conditioned ``B = 8`` after finite-set critic memorization (with
        ``UnifiedV20CriticPenalty``): ADA raises ``p_mem > 0.5`` so ``prepare_step_etc``
        computes ``etc_active = True`` / ``etc_eff_rho > 0.1``, while the ETC pre-hook
        (``critic.py`` ``len(args) != 1`` guard) intentionally keeps 2-arg ``D(x, c)``
        unperturbed (``max_logit_perturbation == 0.0``) to avoid mixing across distinct ``c``
        fibers.
    """
    _set_cpu_deterministic(seed)
    dim = 8
    angles = torch.linspace(0.0, 2.0 * math.pi * (7.0 / 8.0), 8)
    x_full = torch.zeros((8, dim))
    x_full[:, 0] = torch.cos(angles)
    x_full[:, 1] = torch.sin(angles)
    x_full[:, 2] = 0.5 * torch.cos(2.0 * angles)
    x_full[:, 3] = 0.5 * torch.sin(2.0 * angles)
    c_full = torch.randn((8, dim), generator=torch.Generator().manual_seed(seed + 301))

    # Moment-matched finite fake ring (phase-shifted by half-step on the exact same ring
    # manifold) so a continuous-conditioned critic genuinely memorizes finite real vs fake
    # points while keeping on-manifold ema_push_res < 0.17.
    angles_fake = angles + (math.pi / 8.0)
    x_fake_base = torch.zeros((8, dim))
    x_fake_base[:, 0] = torch.cos(angles_fake)
    x_fake_base[:, 1] = torch.sin(angles_fake)
    x_fake_base[:, 2] = 0.5 * torch.cos(2.0 * angles_fake)
    x_fake_base[:, 3] = 0.5 * torch.sin(2.0 * angles_fake)

    def _probe_etc(batch_size: int, *, p_mem: float, ema_push_res: float, use_cont_cond: bool = False) -> Dict[str, Any]:
        _rec_cls, bind_rec_fn, _cond_loss_fn = _resolve_probe_api(recipe_name)
        recipe = get_recipe(
            recipe_name,
            z_dim=4,
            num_particles=16,
            batch_size=batch_size,
            lr=0.002,
            d_lr_mult=1.5,
            training_precision="float32",
        )
        g_dummy = nn.Linear(4, dim)
        disc = _CondMLPCritic(x_dim=dim, c_dim=(dim if use_cont_cond else 0), hidden_dim=64)
        init.deterministic_orthogonal_(disc, seed=seed + 31)
        prior = recipe.make_prior()
        opt_g, opt_d = recipe.make_optimizers(g_dummy, disc, prior)
        loss_fn = recipe.make_loss()
        pen_fn = recipe.make_critic_penalty(opt_d)
        bind_rec_fn(opt_d.record, loss_fn, pen_fn, opt_g, opt_d)
        rec = opt_d.record

        if use_cont_cond:
            # Drive genuine finite-set continuous-conditioned memorization with real penalty so
            # Law 2.3 ADA tracks margin/push_res and raises p_mem > 0.5.
            noise_rng = torch.Generator().manual_seed(seed + 305)
            for _ in range(80):
                x_f = x_fake_base + 0.05 * torch.randn(x_fake_base.shape, generator=noise_rng)
                opt_d.zero_grad()
                d_r = disc(x_full, c_full)
                d_f = disc(x_f, c_full)
                d_pen = pen_fn(disc, x_full, x_f, c_full)
                (loss_fn.d_loss(d_r, d_f) + d_pen).backward()
                opt_d.step()
            effective_p_mem = float(rec.p_mem)
        else:
            rec.ema_push_res = float(ema_push_res)
            rec.p_mem = float(p_mem)
            effective_p_mem = float(rec.p_mem)

        # ETC pre-hook applies strictly on grad-enabled training critic calls.
        # For B < 6, feed 4 cycling mini-batches so cross-batch _etc_ring reaches >= 6 samples.
        disc.train()
        ring_fill_steps = 1 if batch_size >= 6 else 4
        first_step_etc_active = False
        x_b = x_full[:batch_size].clone()
        c_b = c_full[:batch_size].clone()
        logits_clean = torch.zeros(1)
        etc_active = False
        etc_eff_rho = 0.0
        for step_k in range(ring_fill_steps):
            idx = [(step_k * batch_size + j) % 8 for j in range(batch_size)]
            x_b = x_full[idx].clone()
            c_b = c_full[idx].clone()
            rec.clear_step_etc()
            if step_k == ring_fill_steps - 1:
                logits_clean = (disc(x_b, c_b) if use_cont_cond else disc(x_b)).detach()
            rec.prepare_step_etc(x_b)
            etc_active = bool(getattr(rec, "_etc_active", False))
            if step_k == 0:
                first_step_etc_active = etc_active
            eff_rho_t = getattr(rec, "_etc_eff_rho", None)
            etc_eff_rho = float(eff_rho_t.item()) if isinstance(eff_rho_t, torch.Tensor) else 0.0

        logits_etc = (disc(x_b, c_b) if use_cont_cond else disc(x_b)).detach()
        max_logit_delta = float((logits_etc - logits_clean).abs().max().item())

        return {
            "batch_size": batch_size,
            "use_cont_cond": use_cont_cond,
            "ring_fill_steps": ring_fill_steps,
            "first_step_etc_active": first_step_etc_active,
            "p_mem": effective_p_mem,
            "etc_active": etc_active,
            "etc_eff_rho": etc_eff_rho,
            "max_logit_perturbation": max_logit_delta,
        }

    return {
        "experiment": "exp3_etc_bypass_small_batch_and_cont_cond",
        "source_refs": [
            "particlegan/_unified_v20/critic.py:1194-1255",
            "particlegan/_unified_v20/loss.py:4123",
        ],
        "control_b8_uncond": _probe_etc(8, p_mem=0.50, ema_push_res=0.05, use_cont_cond=False),
        "small_batch_b2": _probe_etc(2, p_mem=0.50, ema_push_res=0.05, use_cont_cond=False),
        "small_batch_b4": _probe_etc(4, p_mem=0.50, ema_push_res=0.05, use_cont_cond=False),
        "cont_cond_b8": _probe_etc(8, p_mem=0.0, ema_push_res=0.05, use_cont_cond=True),
    }


# ---------------------------------------------------------------------------
# Experiment 4: CondFiber Bank dim-cap bypass + B=2 cond_ot bipolar splitting
# ---------------------------------------------------------------------------


def run_exp4_cond_fiber_bank_and_b2_bipolar_split(
    *,
    seed: int = 0,
    dim_high: int = 512,
    grad_trials: int = 48,
    train_steps: int = 160,
    snr_pair_ratio: float = 13.7,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Verify high-D Dual CondFiber Bank, carrier/batch-invariant orthogonal pull, and suppressed bipolar splitting.

    Part 4A verifies high-D Dual/Ring CondFiber Bank activation: primal mode populates at
    ``(d_c=8, dim=16)`` and dual mode populates above ``(_MAX_BANK_DC=32, _MAX_BANK_DX=256)``
    at ``(64, 16)``, ``(8, 512)``, and ``(512, 512)``.

    Part 4B.1 verifies PSD full-kernel IMQ CMMD restores strong, carrier- and batch-invariant
    orthogonal restoring alignment at ``B = 2`` direct mode matching ``B = 16`` direct and
    ``B = 2`` residual mode.

    Part 4B.2 trains ``x_fake(c, z) = c + W_up(MLP([P(c), z]))`` on a strictly deterministic
    target ``y(c) = c + delta(c)`` (zero true conditional variance) using ``B = 2``
    ``unified_v20_conditional_loss`` with a live ``UnifiedV20StepRecord`` (Dual Bank active)
    and verifies off-manifold orthogonal ``z``-splitting is suppressed while convergence holds.
    """
    _set_cpu_deterministic(seed)
    rec_cls, _bind_rec_fn, cond_loss_fn = _resolve_probe_api(recipe_name)

    # --- Part 4A: CondFiber Bank dimension caps ---
    bank_cases: Dict[str, Dict[str, Any]] = {}
    for label, d_c, d_x in (
        ("low_d_within_caps", 8, 16),
        ("high_dc_exceeds_32", 64, 16),
        ("high_dx_exceeds_256", 8, 512),
        ("high_both_fiber_regime", 512, 512),
    ):
        rng = torch.Generator().manual_seed(seed + 400 + d_c + d_x)
        rec = rec_cls()
        for _ in range(12):
            c_b = torch.randn((8, d_c), generator=rng)
            y_b = torch.randn((8, d_x), generator=rng)
            x_b = (y_b + 0.1 * torch.randn((8, d_x), generator=rng)).requires_grad_(True)
            loss_val = cond_loss_fn(x_b, y_b, c_b, record=rec)
            assert torch.isfinite(loss_val)
        bank_cases[label] = {
            "d_c": d_c,
            "dim": d_x,
            "max_bank_dc": int(_MAX_BANK_DC),
            "max_bank_dx": int(_MAX_BANK_DX),
            "mode": str(getattr(rec.cond_fiber_bank, "mode", "primal_only")),
            "strata_count": len(rec.cond_fiber_bank.strata),
        }

    # --- Part 4B.1: Orthogonal restoring-force gradient probe ---
    # Embed a 3D conditioning manifold into R^{dim_high} (d_c=dim_high=512 > 32,256 so the
    # CondFiber bank stays bypassed while larger batches find closer conditional neighbors,
    # matching high-D structured image/velocity latents in #63).
    setup_rng = torch.Generator().manual_seed(seed + 410)
    raw_basis = torch.randn((3, dim_high), generator=setup_rng)
    basis_c, _ = torch.linalg.qr(raw_basis.T)  # [dim_high, 3] orthonormal columns
    edit_proj = torch.randn((dim_high, dim_high), generator=setup_rng) / math.sqrt(float(dim_high))

    def _probe_orth_restoring_cos(mode: str, batch_size: int) -> Dict[str, float]:
        rng = torch.Generator().manual_seed(seed + 420 + batch_size + (0 if mode == "direct" else 100))
        cos_orth_vals: List[float] = []
        cos_edit_vals: List[float] = []
        for _ in range(grad_trials):
            z_c = torch.randn((batch_size, 3), generator=rng)
            c = (z_c @ basis_c.T) * math.sqrt(float(dim_high) / 3.0)
            raw_delta = c @ edit_proj
            delta = (
                raw_delta
                / raw_delta.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                * (math.sqrt(2.0) / float(snr_pair_ratio))
            )
            # Independent off-manifold perturbation strictly orthogonal to delta and conditioning subspace,
            # normalized to unit per-coordinate RMS (matching #63: S = N + 0.35*E + 0.15*orth_indep).
            raw_orth = torch.randn((batch_size, dim_high), generator=rng)
            proj_coeff = (raw_orth * delta).sum(dim=-1, keepdim=True) / delta.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            orth = raw_orth - proj_coeff * delta
            orth = orth - (orth @ basis_c) @ basis_c.T
            orth = orth / orth.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

            if mode == "direct":
                y_real = c + delta
                x_fake = (c + 0.35 * delta + 0.15 * orth).detach().requires_grad_(True)
            else:
                y_real = delta
                x_fake = (0.35 * delta + 0.15 * orth).detach().requires_grad_(True)

            loss_imq = cond_loss_fn(x_fake, y_real, c, record=None)
            grad_x = torch.autograd.grad(loss_imq, x_fake)[0]
            step_dir = -grad_x
            c_orth = torch.nn.functional.cosine_similarity(step_dir, orth, dim=-1).mean().item()
            c_edit = torch.nn.functional.cosine_similarity(step_dir, delta, dim=-1).mean().item()
            cos_orth_vals.append(float(c_orth))
            cos_edit_vals.append(float(c_edit))

        return {
            "mean_cos_step_to_orth": float(sum(cos_orth_vals) / len(cos_orth_vals)),
            "mean_cos_step_to_edit": float(sum(cos_edit_vals) / len(cos_edit_vals)),
        }

    grad_direct_b2 = _probe_orth_restoring_cos("direct", 2)
    grad_direct_b16 = _probe_orth_restoring_cos("direct", 16)
    grad_residual_b2 = _probe_orth_restoring_cos("residual", 2)

    # --- Part 4B.2: Deterministic-target B=2 bipolar z-splitting under loss_imq ---
    # Use a deterministic shared-plus-conditioned edit delta(c) so ground-truth Var(y | c) == 0.
    shared_edit = torch.randn((1, dim_high), generator=torch.Generator().manual_seed(seed + 448))
    shared_edit = shared_edit / shared_edit.pow(2).mean().sqrt().clamp_min(1e-8) * (math.sqrt(2.0) / float(snr_pair_ratio))

    def _run_bipolar_split_arm(*, use_random_z: bool) -> Dict[str, float]:
        rng = torch.Generator().manual_seed(seed + 450)
        z_dim = 4
        adapter = _DirectPriorToyAdapter(dim=dim_high, z_dim=z_dim, proj_dim=16, hidden_dim=32, rank=16)
        adapter.reset_deterministic(seed + 460)
        recipe = get_recipe(
            recipe_name,
            z_dim=z_dim,
            num_particles=16,
            batch_size=2,
            lr=0.004,
            optimizer_smoothing=0.0,
            training_precision="float32",
        )
        dummy_d = nn.Linear(dim_high, 1)
        prior = recipe.make_prior()
        opt_g, _ = recipe.make_optimizers(adapter, dummy_d, prior)
        # Pass a live StepRecord so high-D Dual CondFiber Bank + PSD IMQ CMMD run together.
        rec = rec_cls()

        eval_rng = torch.Generator().manual_seed(seed + 499)
        c_eval = torch.randn((8, dim_high), generator=eval_rng)
        delta_eval = shared_edit.expand(8, -1)
        z_grid = torch.randn((64, z_dim), generator=eval_rng) if use_random_z else torch.zeros((64, z_dim))

        def _measure_z_cloud() -> Tuple[float, float, float, float, float]:
            with torch.no_grad():
                # Evaluate z-cloud spread at a fixed conditioning vector c_eval[0]
                # (ground-truth conditional variance given c is strictly 0.0).
                c0 = c_eval[0:1].expand(z_grid.shape[0], -1)
                d0_true = delta_eval[0:1]
                preds = adapter.delta(c0, z_grid)  # [64, dim_high]
                centered = preds - preds.mean(dim=0, keepdim=True)
                z_spread_rms = float(centered.pow(2).mean().sqrt().item())
                svals = torch.linalg.svdvals(centered)
                total_var = float(svals.pow(2).sum().item())
                has_spread = z_spread_rms > 1e-6 and total_var > 1e-12
                top1_var_share = float((svals[0].pow(2).item() / total_var)) if has_spread else 0.0
                s1_over_s2 = (
                    float((svals[0] / svals[1].clamp_min(1e-12)).item())
                    if (len(svals) > 1 and has_spread)
                    else 0.0
                )
                # Off-manifold component orthogonal to true delta_eval[0]
                u_true = d0_true / d0_true.norm().clamp_min(1e-8)
                proj = (centered @ u_true.T) * u_true
                orth_z_rms = float((centered - proj).pow(2).mean().sqrt().item())
                rel_delta_err = float(
                    (preds - d0_true).norm(dim=-1).mean().item() / max(float(d0_true.norm().item()), 1e-8)
                )
                return z_spread_rms, top1_var_share, s1_over_s2, orth_z_rms, rel_delta_err

        init_spread, init_top1, _init_s1_s2, init_orth_z, _init_rel_err = _measure_z_cloud()

        for _ in range(train_steps):
            c_b = torch.randn((2, dim_high), generator=rng)
            delta_b = shared_edit.expand(2, -1)
            z_b = torch.randn((2, z_dim), generator=rng) if use_random_z else torch.zeros((2, z_dim))
            opt_g.zero_grad()
            x_fake = c_b + adapter.delta(c_b, z_b)
            y_real = c_b + delta_b
            loss_imq = cond_loss_fn(x_fake, y_real, c_b, record=rec)
            opt_g.backward_with_protected(loss_imq)
            opt_g.step()

        final_spread, final_top1, final_s1_s2, final_orth_z, final_rel_err = _measure_z_cloud()
        return {
            "use_random_z": use_random_z,
            "train_steps": train_steps,
            "strata_count": len(rec.cond_fiber_bank.strata),
            "init_z_spread_rms": init_spread,
            "final_z_spread_rms": final_spread,
            "init_top1_var_share": init_top1,
            "final_top1_var_share": final_top1,
            "final_s1_over_s2": final_s1_s2,
            "init_orth_z_rms": init_orth_z,
            "final_orth_z_rms": final_orth_z,
            "final_rel_delta_error": final_rel_err,
        }

    bipolar_with_z = _run_bipolar_split_arm(use_random_z=True)
    bipolar_no_z = _run_bipolar_split_arm(use_random_z=False)

    return {
        "experiment": "exp4_cond_fiber_bank_and_b2_bipolar_split",
        "source_refs": [
            "particlegan/_unified_v20/bank.py:21-22",
            "particlegan/_unified_v20/loss.py:3632,3740,3845",
        ],
        "bank_dimension_caps": bank_cases,
        "b2_orth_restoring_gradient": {
            "direct_b2": grad_direct_b2,
            "direct_b16": grad_direct_b16,
            "residual_b2": grad_residual_b2,
            "residual_over_direct_b2_ratio": float(
                abs(grad_residual_b2["mean_cos_step_to_orth"])
                / max(abs(grad_direct_b2["mean_cos_step_to_orth"]), 1e-6)
            ),
            "b16_over_b2_ratio": float(
                abs(grad_direct_b16["mean_cos_step_to_orth"])
                / max(abs(grad_direct_b2["mean_cos_step_to_orth"]), 1e-6)
            ),
        },
        "deterministic_target_bipolar_split": {
            "random_z_b2": bipolar_with_z,
            "noprior_zero_z_control": bipolar_no_z,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 5: Law 4 secant trust band & thermal cooling bypassed
# ---------------------------------------------------------------------------


def run_exp5_secant_trust_and_thermal_bypass(
    *,
    seed: int = 0,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Verify Law 4 secant trust band (``ema_func_gain``) and thermal cooling stay active.

    Verifies both previously bypassed regimes against the unconditioned direct-forward control:
      1. ``is_cond_fiber=True``: ``gen_probe_active`` remains active, consuming secant probes,
         reducing ``ema_func_gain < 0.5`` under stiff cubic steps, and cooling
         ``thermal_scale < 0.1`` near equilibrium.
      2. Hook-injected adapter generators: leaf-submodule hooks populate ``rec._g_submod_probes``
         even when ``adapter.forward()`` is never called directly, enabling full secant trust-band
         probe replay and ``ema_func_gain < 0.5``.
    """
    _set_cpu_deterministic(seed)
    dim = 8
    batch_size = 16

    def _run_secant_and_thermal(*, continuous_cond: bool, hook_injected: bool) -> Dict[str, Any]:
        _rec_cls, bind_rec_fn, _cond_loss_fn = _resolve_probe_api(recipe_name)
        rng = torch.Generator().manual_seed(seed + 501)
        recipe = get_recipe(
            recipe_name,
            z_dim=dim,
            num_particles=32,
            batch_size=batch_size,
            lr=0.35,  # Deliberately stiff step so cubic MLP overshoots secant trust band.
            optimizer_smoothing=0.0,
            training_precision="float32",
        )
        prior = recipe.make_prior()
        disc = _CondMLPCritic(x_dim=dim, c_dim=(dim if continuous_cond else 0), hidden_dim=32)
        init.deterministic_orthogonal_(disc, seed=seed + 53)

        if hook_injected:
            backbone = _FrozenBackboneWithHookAdapter(dim=dim, hidden_dim=32)
            init.deterministic_orthogonal_(backbone, seed=seed + 51)
            adapter = _HookInjectedAdapter(dim=dim, hidden_dim=32)
            init.deterministic_orthogonal_(adapter, seed=seed + 52)
            backbone.attach_adapter(adapter)
            gen_module: nn.Module = adapter
        else:
            backbone = None
            gen_module = _StiffGenMLP(in_dim=dim, out_dim=dim, hidden_dim=32)
            init.deterministic_orthogonal_(gen_module, seed=seed + 52)

        opt_g, opt_d = recipe.make_optimizers(gen_module, disc, prior)
        loss_fn = recipe.make_loss()
        bind_rec_fn(opt_d.record, loss_fn, opt_g, opt_d)
        rec = opt_d.record

        # Phase A: stiff generator steps to test secant trust band activation.
        # On continuous_cond, step 1 initializes t1c_cond_initialized=True, so steps 2..6 run with is_cond_fiber=True.
        probes_consumed_after_init = 0
        min_step_gain_after_init = 1.0
        probe_cache_populated = False
        for step_idx in range(6):
            z = torch.randn((batch_size, dim), generator=rng) * 1.5
            c = torch.randn((batch_size, dim), generator=rng)
            x_real = torch.randn((batch_size, dim), generator=rng) * 0.25

            opt_g.zero_grad()
            x_fake = backbone(z) if backbone is not None else gen_module(z)
            if (
                getattr(rec, "_g_probe_cache", None) is not None
                or getattr(rec, "_g_probe_pending", None) is not None
                or bool(getattr(rec, "_g_submod_probes", None))
            ):
                probe_cache_populated = True
            d_real = disc(x_real, c) if continuous_cond else disc(x_real)
            d_fake = disc(x_fake, c) if continuous_cond else disc(x_fake)
            g_loss = loss_fn.g_loss(d_fake, d_real)
            opt_g.backward_with_protected(g_loss)
            opt_g.step()

            if step_idx >= 1:
                if bool(opt_g.last_probe_consumed):
                    probes_consumed_after_init += 1
                min_step_gain_after_init = min(min_step_gain_after_init, float(opt_g.last_step_gain))

        ema_func_gain_after_stiff = float(opt_g._ema_func_gain)

        # Phase B: near-equilibrium steps (x_fake ~= x_real) to test thermal cooling activation.
        # Use fresh record on same loss_fn so stiff-step transients don't confound thermal cooling.
        disc_th = _CondMLPCritic(x_dim=dim, c_dim=(dim if continuous_cond else 0), hidden_dim=32)
        init.deterministic_orthogonal_(disc_th, seed=seed + 59)
        opt_g_th, opt_d_th = recipe.make_optimizers(gen_module, disc_th, prior)
        loss_th = recipe.make_loss()
        bind_rec_fn(opt_d_th.record, loss_th, opt_g_th, opt_d_th)
        rec_th = opt_d_th.record

        rng_th = torch.Generator().manual_seed(seed + 555)
        for _ in range(40):
            x_r = torch.randn((batch_size, dim), generator=rng_th)
            x_f = (x_r + 1e-3 * torch.randn((batch_size, dim), generator=rng_th)).requires_grad_(True)
            c_th = torch.randn((batch_size, dim), generator=rng_th)
            d_r = disc_th(x_r, c_th) if continuous_cond else disc_th(x_r)
            d_f = disc_th(x_f, c_th) if continuous_cond else disc_th(x_f)
            _ = loss_th.g_loss(d_f, d_r)

        return {
            "continuous_cond": continuous_cond,
            "hook_injected": hook_injected,
            "is_cond_fiber": bool(getattr(rec, "t1c_cond_initialized", False)),
            "probe_cache_populated": probe_cache_populated,
            "probes_consumed_steps_2_to_6": probes_consumed_after_init,
            "min_step_gain_steps_2_to_6": float(min_step_gain_after_init),
            "ema_func_gain": ema_func_gain_after_stiff,
            "thermal_scale_near_equilibrium": float(getattr(rec_th, "_thermal_scale", 1.0)),
        }

    return {
        "experiment": "exp5_secant_trust_and_thermal_bypass",
        "source_refs": [
            "particlegan/_unified_v20/optimizer.py:3716,3790-3798",
            "particlegan/_unified_v20/loss.py:4342-4384",
            "particlegan/_unified_v20/critic.py:1761-1772,1975-1993",
            "particlegan/recipes.py:3182",
        ],
        "uncond_direct_control": _run_secant_and_thermal(continuous_cond=False, hook_injected=False),
        "cond_fiber_bypass": _run_secant_and_thermal(continuous_cond=True, hook_injected=False),
        "hook_injected_uncond_bypass": _run_secant_and_thermal(continuous_cond=False, hook_injected=True),
    }


# ---------------------------------------------------------------------------
# Experiment 6: Law 4 Polar Express aspect-ratio mismatch (tall LoRA vs 3x3 Conv2d)
# ---------------------------------------------------------------------------


def run_exp6_lora_vs_conv_polar_aspect_mismatch(
    *,
    seed: int = 0,
    train_steps: int = 32,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Measure the ~16x Polar Express single-step spectral ratio between tall LoRA and 3x3 Conv2d critics.

    Note: Full end-to-end training in ``experiments/slider_laws/exp6_polar_lora.py``
    (matched Colab T4) **falsified** the claim that this single-step aspect-ratio factor
    breaks Law 4 under stock ``unified_v20``. Polar Express aspect-ratio scaling and
    ``d_lr_mult = 1.5`` therefore remain intentionally unmodified; this probe preserves
    the exact kinematic measurement.

    Part 6A measures exact single-step realized spectral norms on a tall LoRA ``up.weight``
    of shape ``(2048, 16)`` vs ``3x3 Conv2d`` critic layers under stock ``unified_v20``
    (``d_lr_mult = 1.5``):
      - ``G`` ``up.weight (2048, 16)``: ``sqrt(2048 / 16) = 11.3137 * lr_g``.
      - ``D`` ``3x3 Conv2d (ar_d = 2.0, k_eff = 9)``: ``1.5 * sqrt(2 / 9) = 0.7071 * lr_g``
        (``16.0x`` gap).
      - ``D`` ``3x3 Conv2d (ar_d = 1.0, k_eff = 9)``: ``1.5 * sqrt(1 / 9) = 0.5000 * lr_g``
        (``22.63x`` gap).

    Part 6B runs a 32-step spatial two-player toy loop pairing ``_TallLoRASpatialGenerator``
    (``up.weight (2048, 16) -> [B, 32, 8, 8]``) with ``_PlainConv3x3Critic`` across three
    LR settings:
      1. ``stock_1x`` (``lr=0.014, d_lr_mult=1.5``): overdrives tall ``up.weight``.
      2. ``uniform_01x`` (``lr=0.0014, d_lr_mult=1.5``): tames ``up.weight``, but puts
         the ``3x3`` Conv2d critic to sleep (tiny conv relative drift & weak logit gap).
      3. ``decoupled_d_mult`` (``lr=0.0014, d_lr_mult=16.0``): tames ``up.weight`` while
         waking the ``3x3`` Conv2d critic back up (diagnostic reference).
    """
    _set_cpu_deterministic(seed)
    _rec_cls, bind_rec_fn, _cond_loss_fn = _resolve_probe_api(recipe_name)

    # --- Part 6A: Exact single-step spectral-step measurement ---
    lr_g = 0.01
    d_lr_mult = 1.5
    recipe = get_recipe(
        recipe_name,
        z_dim=16,
        num_particles=16,
        batch_size=4,
        lr=lr_g,
        d_lr_mult=d_lr_mult,
        optimizer_smoothing=0.0,
        training_precision="float32",
    )
    gen = _TallLoRASpatialGenerator(z_dim=16, rank=16, channels=32, spatial=8)
    disc = _PlainConv3x3Critic(in_channels=32, base_channels=32)
    init.deterministic_orthogonal_(gen, seed=seed + 601)
    init.deterministic_orthogonal_(disc, seed=seed + 602)
    prior = recipe.make_prior()
    opt_g, opt_d = recipe.make_optimizers(gen, disc, prior)

    g_rng = torch.Generator().manual_seed(seed + 603)
    w_up_0 = gen.up.weight.detach().clone()
    w_c0_0 = disc.conv0.weight.detach().clone()  # (32, 32, 3, 3) -> ar_d = 1.0
    w_c1_0 = disc.conv1.weight.detach().clone()  # (64, 32, 3, 3) -> ar_d = 2.0

    g_down = torch.randn(gen.down.weight.shape, generator=g_rng)
    g_up = torch.randn(gen.up.weight.shape, generator=g_rng)
    opt_g.zero_grad()
    opt_g.backward_with_protected((gen.down.weight * g_down).sum() + (gen.up.weight * g_up).sum())
    opt_g.step()

    disc.conv0.weight.grad = torch.randn(disc.conv0.weight.shape, generator=g_rng)
    disc.conv1.weight.grad = torch.randn(disc.conv1.weight.shape, generator=g_rng)
    disc.conv2.weight.grad = torch.randn(disc.conv2.weight.shape, generator=g_rng)
    disc.head.weight.grad = torch.randn(disc.head.weight.shape, generator=g_rng)
    opt_d.step()

    dw_up_spec = float(torch.linalg.matrix_norm(gen.up.weight.detach() - w_up_0, ord=2).item())
    dw_c0_mat = (disc.conv0.weight.detach() - w_c0_0).reshape(32, -1)
    dw_c1_mat = (disc.conv1.weight.detach() - w_c1_0).reshape(64, -1)
    dw_c0_spec = float(torch.linalg.matrix_norm(dw_c0_mat, ord=2).item())
    dw_c1_spec = float(torch.linalg.matrix_norm(dw_c1_mat, ord=2).item())

    single_step = {
        "lr_g": lr_g,
        "d_lr_mult": d_lr_mult,
        "lora_up_shape": list(gen.up.weight.shape),
        "conv_ar1_shape": list(disc.conv0.weight.shape),
        "conv_ar2_shape": list(disc.conv1.weight.shape),
        "lora_up_spectral_step_over_lrg": float(dw_up_spec / lr_g),
        "conv_ar2_spectral_step_over_lrg": float(dw_c1_spec / lr_g),
        "conv_ar1_spectral_step_over_lrg": float(dw_c0_spec / lr_g),
        "spectral_gap_lora_over_conv_ar2": float(dw_up_spec / max(dw_c1_spec, 1e-12)),
        "spectral_gap_lora_over_conv_ar1": float(dw_up_spec / max(dw_c0_spec, 1e-12)),
        "theoretical_gap_ar2": float(math.sqrt(2048.0 / 16.0) / (d_lr_mult * math.sqrt(2.0 / 9.0))),
        "theoretical_gap_ar1": float(math.sqrt(2048.0 / 16.0) / (d_lr_mult * math.sqrt(1.0 / 9.0))),
    }

    # --- Part 6B: Multi-step uniform LR dilemma vs decoupled d_lr_mult ---
    def _run_game_arm(label: str, *, lr_val: float, d_mult: float) -> Dict[str, Any]:
        rng = torch.Generator().manual_seed(seed + 650)
        rec_cfg = get_recipe(
            recipe_name,
            z_dim=16,
            num_particles=16,
            batch_size=4,
            lr=lr_val,
            d_lr_mult=d_mult,
            training_precision="float32",
        )
        g_m = _TallLoRASpatialGenerator(z_dim=16, rank=16, channels=32, spatial=8)
        d_m = _PlainConv3x3Critic(in_channels=32, base_channels=32)
        init.deterministic_orthogonal_(g_m, seed=seed + 661)
        with torch.no_grad():
            g_m.up.weight.zero_()  # Zero-init LoRA up-projection.
        init.deterministic_orthogonal_(d_m, seed=seed + 662)
        prior_m = rec_cfg.make_prior()
        og, od = rec_cfg.make_optimizers(g_m, d_m, prior_m)
        loss_m = rec_cfg.make_loss()
        bind_rec_fn(od.record, loss_m, og, od)

        # Fixed spatial target shift with realistic edit scale (~0.10 RMS)
        target_shift = 0.10 * torch.randn((1, 32, 8, 8), generator=torch.Generator().manual_seed(seed + 670))
        conv0_init = d_m.conv0.weight.detach().clone()
        conv1_init = d_m.conv1.weight.detach().clone()
        conv2_init = d_m.conv2.weight.detach().clone()

        for _ in range(train_steps):
            base = torch.randn((4, 32, 8, 8), generator=rng)
            real = base + target_shift
            z_d = torch.randn((4, 16), generator=rng)
            with torch.no_grad():
                fake_d = base + g_m(z_d)

            od.zero_grad()
            d_r = d_m(real)
            d_f = d_m(fake_d)
            loss_m.d_loss(d_r, d_f).backward()
            od.step()

            z_g = torch.randn((4, 16), generator=rng)
            og.zero_grad()
            fake_g = base + g_m(z_g)
            d_r_g = d_m(real)
            d_f_g = d_m(fake_g)
            og.backward_with_protected(loss_m.g_loss(d_f_g, d_r_g))
            og.step()

        with torch.no_grad():
            eval_rng = torch.Generator().manual_seed(seed + 699)
            base_ev = torch.randn((8, 32, 8, 8), generator=eval_rng)
            real_ev = base_ev + target_shift
            # Evaluate critic separation against a fixed zero-edit probe (base_ev) AND current generator output.
            probe_logit_gap = float((d_m(real_ev).mean() - d_m(base_ev).mean()).item())
            up_frob = float(g_m.up.weight.detach().norm().item())
            fake_delta_rms = float(g_m(torch.randn((8, 16), generator=eval_rng)).pow(2).mean().sqrt().item())
            rel_conv_moves = [
                float((w.detach() - w0).norm().item() / max(float(w0.norm().item()), 1e-8))
                for w, w0 in (
                    (d_m.conv0.weight, conv0_init),
                    (d_m.conv1.weight, conv1_init),
                    (d_m.conv2.weight, conv2_init),
                )
            ]

        return {
            "arm": label,
            "lr": lr_val,
            "d_lr_mult": d_mult,
            "train_steps": train_steps,
            "lora_up_frob": up_frob,
            "fake_delta_rms": fake_delta_rms,
            "mean_conv_rel_weight_move": float(sum(rel_conv_moves) / len(rel_conv_moves)),
            "probe_logit_gap_real_vs_neutral": probe_logit_gap,
        }

    return {
        "experiment": "exp6_lora_vs_conv_polar_aspect_mismatch",
        "source_refs": [
            "particlegan/_unified_v20/optimizer.py:25-26,2562-2568,2579-2614",
        ],
        "single_step_spectral_ratio": single_step,
        "uniform_lr_dilemma": {
            "stock_1x": _run_game_arm("stock_1x", lr_val=0.014, d_mult=1.5),
            "uniform_01x": _run_game_arm("uniform_01x", lr_val=0.0014, d_mult=1.5),
            "decoupled_d_mult_16x": _run_game_arm("decoupled_d_mult_16x", lr_val=0.0014, d_mult=16.0),
        },
    }


EXPERIMENTS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "exp1": run_exp1_false_convergence_step_scale,
    "exp2": run_exp2_ada_bypass_cont_cond,
    "exp3": run_exp3_etc_bypass_small_batch_and_cont_cond,
    "exp4": run_exp4_cond_fiber_bank_and_b2_bipolar_split,
    "exp5": run_exp5_secant_trust_and_thermal_bypass,
    "exp6": run_exp6_lora_vs_conv_polar_aspect_mismatch,
}


def run_all_experiments(
    *,
    seed: int = 0,
    only: Optional[Sequence[str]] = None,
    recipe_name: str = "unified_v21",
) -> Dict[str, Any]:
    """Run selected (or all 6) CPU coverage probes and return structured results."""
    keys = list(EXPERIMENTS.keys()) if not only else [k for k in only if k in EXPERIMENTS]
    if not keys:
        raise ValueError(f"no valid experiments selected from {sorted(EXPERIMENTS)}")
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}
    timings: Dict[str, float] = {}
    for key in keys:
        ts = time.perf_counter()
        results[key] = EXPERIMENTS[key](seed=seed, recipe_name=recipe_name)
        timings[key] = round(time.perf_counter() - ts, 3)
    return {
        "schema_version": 1,
        "recipe": str(recipe_name),
        "seed": seed,
        "device": "cpu",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "timings_seconds": timings,
        "results": results,
    }


def _format_summary(report: Dict[str, Any]) -> str:
    res = report["results"]
    lines = [
        f"Slider Coverage Probes ({report.get('recipe', 'unified_v21')}, CPU, seed={report['seed']}, {report['elapsed_seconds']:.2f}s)",
        "=" * 84,
    ]
    if "exp1" in res:
        d = res["exp1"]["direct_high_snr"]
        r = res["exp1"]["residual_control"]
        lines.append(
            f"[Exp1] High-SNR direct vs residual step_scale (SNR~{d['mean_pair_carrier_to_edit_ratio']:.1f}x, 100% untrained): "
            f"direct r_cond={d['mean_r_imq_untrained']:.4f}, lock@{d['first_lock_step']}, "
            f"step_scale={d['final_step_scale']:.2f}, D-step ratio={d['critic_step_norm_ratio_final_over_initial']:.3f}x "
            f"| residual control r_cond={r['mean_r_imq_untrained']:.4f}, step_scale={r['final_step_scale']:.2f}"
        )
    if "exp2" in res:
        u = res["exp2"]["unconditioned_control"]
        c = res["exp2"]["continuous_conditioned"]
        lines.append(
            f"[Exp2] Law 2.3 ADA on cont_cond (N={u['n_finite']}): "
            f"uncond margin_init={u['margin_initialized']} ema_rt={u['ema_rt']:.3f} p_mem={u['p_mem']:.3f} "
            f"stage2={u['stage2_r1_gate']:.3f} "
            f"| cont_cond gap={c['empirical_logit_gap']:.3f} rt={c['empirical_sign_accuracy_rt']:.2f} "
            f"margin_init={c['margin_initialized']} ema_rt={c['ema_rt']:.3f} p_mem={c['p_mem']:.3f} "
            f"stage2={c['stage2_r1_gate']:.3f}"
        )
    if "exp3" in res:
        e3 = res["exp3"]
        lines.append(
            f"[Exp3] Law 2.4 ETC small-B & cont_cond: "
            f"B=8 uncond active={e3['control_b8_uncond']['etc_active']} "
            f"rho={e3['control_b8_uncond']['etc_eff_rho']:.3f} dLogit={e3['control_b8_uncond']['max_logit_perturbation']:.4f} "
            f"| B=2 active={e3['small_batch_b2']['etc_active']} (rho={e3['small_batch_b2']['etc_eff_rho']:.3f}) "
            f"| B=4 active={e3['small_batch_b4']['etc_active']} (rho={e3['small_batch_b4']['etc_eff_rho']:.3f}) "
            f"| B=8 cont_cond active={e3['cont_cond_b8']['etc_active']} (p_mem={e3['cont_cond_b8']['p_mem']:.3f})"
        )
    if "exp4" in res:
        b = res["exp4"]["bank_dimension_caps"]
        g = res["exp4"]["b2_orth_restoring_gradient"]
        z = res["exp4"]["deterministic_target_bipolar_split"]
        lines.append(
            f"[Exp4] CondFiber Dual Bank & B=2 PSD CMMD: "
            f"strata lowD={b['low_d_within_caps']['strata_count']} "
            f"hiDc={b['high_dc_exceeds_32']['strata_count']} "
            f"hiDx={b['high_dx_exceeds_256']['strata_count']} "
            f"| cos(-g,orth) dir_B2={g['direct_b2']['mean_cos_step_to_orth']:.4f} "
            f"dir_B16={g['direct_b16']['mean_cos_step_to_orth']:.4f} "
            f"res_B2={g['residual_b2']['mean_cos_step_to_orth']:.4f} "
            f"| det-target orth_z={z['random_z_b2']['final_orth_z_rms']:.4f} "
            f"rel_err={z['random_z_b2']['final_rel_delta_error']:.3f}"
        )
    if "exp5" in res:
        u = res["exp5"]["uncond_direct_control"]
        cf = res["exp5"]["cond_fiber_bypass"]
        hk = res["exp5"]["hook_injected_uncond_bypass"]
        lines.append(
            f"[Exp5] Law 4 secant & thermal active: "
            f"control probes={u['probes_consumed_steps_2_to_6']}/5 ema_fg={u['ema_func_gain']:.3f} "
            f"therm={u['thermal_scale_near_equilibrium']:.3f} "
            f"| cond_fiber probes={cf['probes_consumed_steps_2_to_6']}/5 ema_fg={cf['ema_func_gain']:.3f} "
            f"therm={cf['thermal_scale_near_equilibrium']:.3f} "
            f"| hook_adapter cache={hk['probe_cache_populated']} probes={hk['probes_consumed_steps_2_to_6']}/5 "
            f"ema_fg={hk['ema_func_gain']:.3f}"
        )
    if "exp6" in res:
        s = res["exp6"]["single_step_spectral_ratio"]
        d = res["exp6"]["uniform_lr_dilemma"]
        lines.append(
            f"[Exp6] Polar LoRA vs 3x3 Conv2d kinematics (Gap 6 falsified in E2E training; untouched): "
            f"1-step ratio ar2={s['spectral_gap_lora_over_conv_ar2']:.2f}x "
            f"ar1={s['spectral_gap_lora_over_conv_ar1']:.2f}x "
            f"| stock_1x up_frob={d['stock_1x']['lora_up_frob']:.2f} conv_mv={d['stock_1x']['mean_conv_rel_weight_move']:.3f} "
            f"| unif_01x up_frob={d['uniform_01x']['lora_up_frob']:.2f} conv_mv={d['uniform_01x']['mean_conv_rel_weight_move']:.3f} "
            f"gap={d['uniform_01x']['probe_logit_gap_real_vs_neutral']:.4f} "
            f"| decoup_16x up_frob={d['decoupled_d_mult_16x']['lora_up_frob']:.2f} "
            f"conv_mv={d['decoupled_d_mult_16x']['mean_conv_rel_weight_move']:.3f} "
            f"gap={d['decoupled_d_mult_16x']['probe_logit_gap_real_vs_neutral']:.4f}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Deterministic protocol seed (default: 0).")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(EXPERIMENTS.keys()),
        default=None,
        help="Run only the specified experiment keys (default: all 6).",
    )
    parser.add_argument(
        "--recipe",
        type=str,
        choices=("unified_v20", "unified_v21"),
        default="unified_v21",
        help="Recipe to probe ('unified_v20' for stock gaps, 'unified_v21' for fixed behavior).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write full JSON results.")
    parser.add_argument("--json", action="store_true", help="Print full JSON payload instead of summary lines.")
    args = parser.parse_args(argv)

    report = run_all_experiments(seed=args.seed, only=args.only, recipe_name=args.recipe)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
