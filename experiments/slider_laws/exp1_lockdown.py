"""Exp 1: High-SNR carrier-plus-delta false-convergence ``step_scale=0.15`` lockdown.

Isolates PR #748 Gap 1 (``loss.py:3889-3908``, ``optimizer.py:3994-4002``) under unmodified
stock ``unified_v20`` in full end-to-end training with live ``D(x, c)`` and
``UnifiedV20CriticPenalty``:
  - ``1A_residual`` (Positive Control): ``y = delta(c) + eps``, ``x = G_res(c, z)`` (64D, B=16).
  - ``1B_direct_highd`` (Primary): ``y = c + delta(c) + eps``, ``x = c + G_res(c, z)`` (64D, B=16, SNR=13.7x).
  - ``1C_direct_lowsnr`` (Control): ``y = (c / 13.7) + delta(c) + eps``, ``x = (c / 13.7) + G_res(c, z)``
    (identical ``delta`` and ``G_res``; scales carrier down so SNR=1.0x with zero output-gain confound).
  - ``1D_direct_lowd_same_snr`` (Positive Control): ``d_c=16, d_x=16, B=32``, SAME 13.7x SNR
    where CondFiberBank + OLS ARE active (``strata >= 1``).
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn

from experiments.forge.rng import NamedStreams
from experiments.slider_laws.common import (
    ComponentPrecisionHelper,
    OUTCOME_FAIL,
    OUTCOME_PASS,
    PROTOCOL_SEED,
    SCHEMA_VERSION,
    T1COTMonitor,
    collect_mechanism_telemetry,
    deterministic_scope,
    eval_schedule,
    evaluate_bounds,
    exact_critic_slope_median,
    grade_sustained_observations,
    init_module_deterministic,
    log_line,
    make_deterministic_prior,
    make_stock_unified_v20,
    resolve_device,
    run_scorer_controls,
    runtime_cohort,
)
from particlegan import (
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

EXPERIMENT_ID = "exp1_lockdown"
TITLE = "Exp 1: High-SNR Residual/Delta False step_scale=0.15 Lockdown"
LAWS = ["principle_a_gauge", "law3_cond_fiber", "law4_cond", "law5_action"]
SNR_RATIO = 13.7

THRESHOLDS: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("rel_delta_l2_err", "<=", 0.20),
    ("delta_cos", ">=", 0.96),
    ("min_step_scale_while_err_ge_0.50", ">=", 0.50),
    ("critic_slope_med", ">=", 0.01),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "1A_residual": {
        "role": "positive_control",
        "mode": "residual",
        "dim": 64,
        "batch_size": 16,
        "carrier_scale": 0.0,
    },
    "1B_direct_highd": {
        "role": "primary",
        "mode": "direct",
        "dim": 64,
        "batch_size": 16,
        "carrier_scale": 1.0,
    },
    "1C_direct_lowsnr": {
        "role": "control",
        "mode": "direct",
        "dim": 64,
        "batch_size": 16,
        "carrier_scale": 1.0 / SNR_RATIO,
    },
    "1D_direct_lowd_same_snr": {
        "role": "positive_control",
        "mode": "direct",
        "dim": 16,
        "batch_size": 32,
        "carrier_scale": 1.0,
    },
}


class _HighSNRResidualGenerator(nn.Module):
    """Balanced 3-layer SiLU residual generator with fixed architectural scale ``out_scale``."""

    def __init__(self, c_dim: int, z_dim: int, hidden_dim: int = 128, out_scale: float = 0.1) -> None:
        super().__init__()
        self.c_dim = int(c_dim)
        self.z_dim = int(z_dim)
        self.out_scale = float(out_scale)
        self.net = nn.Sequential(
            nn.Linear(self.c_dim + self.z_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.c_dim),
        )

    def forward(self, cz: torch.Tensor) -> torch.Tensor:
        return self.net(cz) * self.out_scale


class _CondMLPCritic(nn.Module):
    """Balanced 3-layer norm-less conditional MLP critic ``D(x, c)``."""

    def __init__(self, x_dim: int, c_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + c_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((x, c), dim=-1))


class _NonlinearDeltaLaw:
    """Deterministic smooth nonlinear target ``delta(c)`` with exact ``SNR_RATIO = 13.7x``."""

    def __init__(self, dim: int, *, streams: NamedStreams, device: torch.device) -> None:
        self.dim = int(dim)
        self.alpha_snr = math.sqrt(2.0) / float(SNR_RATIO)
        self.noise_std = 0.05 * self.alpha_snr
        g = streams.generator("init", component=f"exp1_target_d{dim}", purpose="params", device="cpu")
        q1, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g))
        q2, _ = torch.linalg.qr(torch.randn((dim, dim), generator=g))
        b = torch.randn((1, dim), generator=g) * 0.25
        self.w1 = q1.to(device=device, dtype=torch.float32)
        self.w2 = q2.to(device=device, dtype=torch.float32)
        self.bias = b.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def delta_of(self, c: torch.Tensor) -> torch.Tensor:
        raw = torch.tanh(c @ self.w1) @ self.w2 + self.bias
        rms = raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (raw / rms) * self.alpha_snr

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.randn((batch_size, self.dim), generator=rng, device=device, dtype=torch.float32)
        delta = self.delta_of(c)
        eps = torch.randn((batch_size, self.dim), generator=rng, device=device, dtype=torch.float32) * self.noise_std
        return c, delta, delta + eps


def score_delta_predictions(
    pred_delta: torch.Tensor,
    true_delta: torch.Tensor,
    *,
    min_step_scale_while_unconv: float,
    critic_slope_med: float,
) -> dict[str, Any]:
    """Problem-only per-sample scorer for Exp 1 conditional edit recovery + premature-lockdown guard.

    Supports ``[N, D]`` or ``[K, N, D]`` prediction stacks (against ``[N, D]`` or ``[K, N, D]``
    targets), scoring every individual ``(c, z)`` draw so spurious zero-mean ``z``-variance cannot
    cancel out by averaging across ``z``.
    """
    p_raw = pred_delta.detach().cpu().float()
    t_raw = true_delta.detach().cpu().float()
    if p_raw.ndim == 3 and t_raw.ndim == 2:
        t_raw = t_raw.unsqueeze(0).expand_as(p_raw)
    p = p_raw.reshape(-1, p_raw.shape[-1])
    t = t_raw.reshape(-1, t_raw.shape[-1])
    fin_frac = float(torch.isfinite(p).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "rel_delta_l2_err": float("inf"),
            "delta_cos": -1.0,
            "min_step_scale_while_err_ge_0.50": float(min_step_scale_while_unconv),
            "critic_slope_med": float(critic_slope_med),
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}
    err_norm = float((p - t).norm().item())
    true_norm = max(float(t.norm().item()), 1e-8)
    rel_err = err_norm / true_norm
    cos_sim = float(torch.nn.functional.cosine_similarity(p, t, dim=-1).mean().item())
    metrics = {
        "finite_fraction": fin_frac,
        "rel_delta_l2_err": float(rel_err),
        "delta_cos": cos_sim,
        "min_step_scale_while_err_ge_0.50": float(min_step_scale_while_unconv),
        "critic_slope_med": float(critic_slope_med),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS)}


def exp1_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL sanity checks for Exp 1's scorer."""
    streams = NamedStreams(seed, device="cpu")
    law = _NonlinearDeltaLaw(64, streams=streams, device=torch.device("cpu"))
    rng = streams.generator("eval", component="exp1_scorer_ctrl", purpose="samples", device="cpu")
    _, true_d, noisy_d = law.sample_batch(256, rng, device=torch.device("cpu"))
    perm = torch.roll(true_d, shifts=1, dims=0)
    nan_d = true_d.clone()
    nan_d[0, 0] = float("nan")
    # Zero-mean huge z-noise across K=8 draws: exact mean == true_d, yet per-sample MUST fail.
    z_raw = torch.randn((8, true_d.shape[0], true_d.shape[1]), generator=rng, dtype=torch.float32)
    z_centered = z_raw - z_raw.mean(dim=0, keepdim=True)
    z_centered = z_centered * (2.0 * law.alpha_snr)
    high_z_var_stack = true_d.unsqueeze(0) + z_centered

    return run_scorer_controls(
        {
            "oracle_true_delta_pass": (
                True,
                lambda: score_delta_predictions(
                    noisy_d, true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.35
                ),
            ),
            "destructive_zero_edit_fail": (
                False,
                lambda: score_delta_predictions(
                    torch.zeros_like(true_d), true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.35
                ),
            ),
            "destructive_shuffled_c_fail": (
                False,
                lambda: score_delta_predictions(
                    perm, true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.35
                ),
            ),
            "destructive_high_z_variance_fail": (
                False,
                lambda: score_delta_predictions(
                    high_z_var_stack, true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.35
                ),
            ),
            "destructive_premature_lock_fail": (
                False,
                lambda: score_delta_predictions(
                    noisy_d, true_d, min_step_scale_while_unconv=0.15, critic_slope_med=0.35
                ),
            ),
            "destructive_dead_critic_fail": (
                False,
                lambda: score_delta_predictions(
                    noisy_d, true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.0
                ),
            ),
            "destructive_nonfinite_fail": (
                False,
                lambda: score_delta_predictions(
                    nan_d, true_d, min_step_scale_while_unconv=1.0, critic_slope_med=0.35
                ),
            ),
        }
    )


class Exp1ArmFixture:
    """Checkpointable public-components training fixture for one Exp 1 arm."""

    def __init__(
        self,
        arm_id: str,
        *,
        device: torch.device,
        seed: int = PROTOCOL_SEED,
        total_steps: int = 1200,
        recipe_name: str = "unified_v20",
    ) -> None:
        self.arm_id = arm_id
        self.spec = dict(ARM_SPECS[arm_id])
        self.device = device
        self.seed = int(seed)
        self.total_steps = int(total_steps)
        self.dim = int(self.spec["dim"])
        self.batch_size = int(self.spec["batch_size"])
        self.carrier_scale = float(self.spec["carrier_scale"])
        self.mode = str(self.spec["mode"])
        self.z_dim = 4
        self.num_particles = 64

        self.streams = NamedStreams(self.seed, device=self.device)
        self.law = _NonlinearDeltaLaw(self.dim, streams=self.streams, device=self.device)
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=self.z_dim,
            num_particles=self.num_particles,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
        )
        self.G = _HighSNRResidualGenerator(self.dim, self.z_dim, hidden_dim=128, out_scale=self.law.alpha_snr)
        self.D = _CondMLPCritic(self.dim, self.dim, hidden_dim=128)
        self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{arm_id}_G", device=self.device)
        self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{arm_id}_D", device=self.device)
        self.prior = make_deterministic_prior(
            self.recipe, sigma=0.25, device=self.device, streams=self.streams, tag=arm_id
        )
        self.opt_g, self.opt_d = self.recipe.make_optimizers(self.G, self.D, self.prior)
        self.loss_fn = self.recipe.make_loss()
        self.prior_reg = self.recipe.make_prior_regularizer(prior=self.prior)
        self.pen_fn = self.recipe.make_critic_penalty(self.opt_d)
        bind_formulation_records(self.recipe, self.opt_d, self.loss_fn, self.prior_reg, generator=self.G)
        self.t1c_monitor = T1COTMonitor(self.loss_fn)
        self.precision = ComponentPrecisionHelper(
            self.recipe,
            self.G,
            self.D,
            device=self.device,
            input_noise_generator=self.streams.generator("noise", component=f"{arm_id}_input", purpose="critic"),
        )
        self.policy = UpdatePolicy(
            self.recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics="conditional",
            penalty=self.pen_fn,
            seed=self.seed,
            streams={
                "latent_generator": self.streams.generator("prior", component=f"{arm_id}_pol", purpose="latent"),
                "penalty_generator": self.streams.generator("noise", component=f"{arm_id}_pol", purpose="penalty"),
                "noise_generator": self.streams.generator("noise", component=f"{arm_id}_pol", purpose="output"),
                "eval_generator": self.streams.generator("eval", component=f"{arm_id}_pol", purpose="eval"),
            },
        )
        self.completed_steps = 0
        self.min_step_scale_overall = 1.0
        self.first_lock_step: int | None = None
        self.min_step_scale_while_err_ge_050 = 1.0

        eval_rng = self.streams.generator("eval", component=f"{arm_id}_panel", purpose="contexts", device=self.device)
        self.c_eval, self.delta_eval, _ = self.law.sample_batch(256, eval_rng, device=self.device)

    def _to_x(self, c: torch.Tensor, delta_tensor: torch.Tensor) -> torch.Tensor:
        if self.mode == "direct":
            return (c * self.carrier_scale) + delta_tensor
        return delta_tensor

    def step(self) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.arm_id}_d", purpose="batches", device=self.device)
        g_rng = self.streams.generator("data", component=f"{self.arm_id}_g", purpose="batches", device=self.device)
        p_d_lat = self.streams.generator("prior", component=f"{self.arm_id}_d", purpose="latent", device=self.device)
        p_d_kn = self.streams.generator("noise", component=f"{self.arm_id}_d", purpose="kernel", device=self.device)
        p_g_lat = self.streams.generator("prior", component=f"{self.arm_id}_g", purpose="latent", device=self.device)
        p_g_kn = self.streams.generator("noise", component=f"{self.arm_id}_g", purpose="kernel", device=self.device)

        c_d, _, y_delta_d = self.law.sample_batch(self.batch_size, d_rng, device=self.device)
        x_real_d = self._to_x(c_d, y_delta_d)
        noise = self.policy.begin_step(
            x_real_d,
            game_record=self.pen_fn.regularizer.record,
            execution_limit=self.total_steps,
        )
        self.precision.set_input_noise_std(noise.input_sigma)
        self.G.eval()
        self.D.train()
        with torch.no_grad():
            z_d, _ = self.prior.sample(self.batch_size, generator=p_d_lat, noise_generator=p_d_kn)
            self.policy.observe_support(z_d)
            pred_d = self.G(torch.cat((c_d, z_d), dim=-1))
            x_fake_d = self._to_x(c_d, pred_d)
        self.policy.observe_critic_pair(x_real_d, x_fake_d)
        self.opt_d.zero_grad(set_to_none=True)
        d_real = self.precision.call_critic(x_real_d, c_d)
        d_fake = self.precision.call_critic(x_fake_d, c_d)
        dl = self.loss_fn.d_loss(d_real, d_fake)
        with self.streams.fork("noise", component=f"{self.arm_id}_pen", purpose="critic", device=self.device):
            pen = self.pen_fn(self.precision.critic_wrapper, x_real_d, x_fake_d, c_d)
        self.policy.before_critic_backward()
        (dl + pen).backward()
        self.opt_d.step()
        self.policy.after_critic_step()

        c_g, _, y_delta_g = self.law.sample_batch(self.batch_size, g_rng, device=self.device)
        x_real_g = self._to_x(c_g, y_delta_g)
        with critic_g_step_mode(self.D, restore_training=False):
            self.G.train()
            z_g, idx_g = self.prior.sample(self.batch_size, generator=p_g_lat, noise_generator=p_g_kn)
            self.policy.observe_sampled_rows(idx_g)
            pred_g = self.precision.call_generator(self.G, torch.cat((c_g, z_g), dim=-1), in_training_step=True)
            x_fake_g = self._to_x(c_g, pred_g)
            if hasattr(self.opt_g, "bind_origin_sample"):
                self.opt_g.bind_origin_sample(x_fake_g)
            d_fake_g = self.precision.call_critic(x_fake_g, c_g)
            d_real_g = self.precision.call_critic(x_real_g, c_g).detach()
            gl = self.loss_fn.g_loss(d_fake_g, d_real_g)
            pl = self.recipe.prior_regularization(self.prior.z, regularizer=self.prior_reg, prior=self.prior)
            self.opt_g.zero_grad(set_to_none=True)
            self.policy.before_generator_backward()
            if self.recipe.constraint_geometry_mode != "none":
                constraint_geometry_backward(gl + pl, self.opt_g, (gl,))
            else:
                (gl + pl).backward()
            self.policy.after_generator_backward(loss_gan=gl.detach(), loss_critic=dl.detach())
            self.opt_g.step()
            self.policy.after_generator_step()
        self.policy.finish_step()
        self.completed_steps = int(self.policy.completed_steps)

        cur_ss = float(getattr(self.opt_d.record, "_step_scale", 1.0))
        self.min_step_scale_overall = min(self.min_step_scale_overall, cur_ss)
        if cur_ss <= 0.25 and self.first_lock_step is None:
            self.first_lock_step = self.completed_steps
        return {
            "d_loss": float(dl.detach().item()),
            "g_loss": float(gl.detach().item()),
            "penalty": float(pen.detach().item()),
            "step_scale": cur_ss,
        }

    @torch.no_grad()
    def evaluate(self, *, n_z_per_c: int = 8) -> tuple[dict[str, Any], dict[str, Any]]:
        was_g = self.G.training
        self.G.eval()
        try:
            eval_z_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_z", purpose="latent", device=self.device
            )
            eval_k_rng = self.streams.generator(
                "eval", component=f"{self.arm_id}_eval_k", purpose="kernel", device=self.device
            )
            n_c = int(self.c_eval.shape[0])
            preds = []
            for _ in range(int(n_z_per_c)):
                z_ev, _ = self.prior.sample(n_c, generator=eval_z_rng, noise_generator=eval_k_rng)
                preds.append(self.G(torch.cat((self.c_eval, z_ev), dim=-1)))
            pred_stack = torch.stack(preds, dim=0)  # [n_z, n_c, dim]
            pred_mean = pred_stack.mean(dim=0)
            x_real_ev = self._to_x(self.c_eval, self.delta_eval)
            x_fake_sample = self._to_x(self.c_eval, preds[0])
        finally:
            self.G.train(was_g)

        slope_med = exact_critic_slope_median(
            self.D, x_real_ev, x_fake_sample, c_a=self.c_eval, c_b=self.c_eval, max_samples=32
        )
        cur_ss = float(getattr(self.opt_d.record, "_step_scale", 1.0))
        stack_cpu = pred_stack.detach().cpu().float()
        true_cpu = self.delta_eval.detach().cpu().float()
        true_exp = true_cpu.unsqueeze(0).expand_as(stack_cpu)
        per_sample_err = float(
            (stack_cpu - true_exp).norm().item() / max(float(true_exp.norm().item()), 1e-8)
        )
        mean_pred_rel_err = float(
            (pred_mean.detach().cpu().float() - true_cpu).norm().item() / max(float(true_cpu.norm().item()), 1e-8)
        )
        z_spread_rms = float(stack_cpu.std(dim=0, unbiased=False).pow(2).mean().sqrt().item())
        if math.isfinite(per_sample_err) and per_sample_err >= 0.50:
            self.min_step_scale_while_err_ge_050 = min(self.min_step_scale_while_err_ge_050, cur_ss)

        scored = score_delta_predictions(
            pred_stack,
            self.delta_eval,
            min_step_scale_while_unconv=self.min_step_scale_while_err_ge_050,
            critic_slope_med=slope_med,
        )
        telem = collect_mechanism_telemetry(
            self.opt_g,
            self.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "has_cont_cond": True,
                "min_step_scale_overall": float(self.min_step_scale_overall),
                "first_lock_step": self.first_lock_step,
                "min_step_scale_while_err_ge_0.50": float(self.min_step_scale_while_err_ge_050),
                "mean_pred_rel_err": float(mean_pred_rel_err),
                "z_spread_rms": float(z_spread_rms),
                "mode": self.mode,
                "carrier_scale": float(self.carrier_scale),
                "dim": int(self.dim),
                "batch_size": int(self.batch_size),
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        return deepcopy(
            {
                "arm_id": self.arm_id,
                "completed_steps": self.completed_steps,
                "min_step_scale_overall": self.min_step_scale_overall,
                "first_lock_step": self.first_lock_step,
                "min_step_scale_while_err_ge_050": self.min_step_scale_while_err_ge_050,
                "G": self.G.state_dict(),
                "D": self.D.state_dict(),
                "prior": self.prior.state_dict(),
                "opt_g": self.opt_g.state_dict(),
                "opt_d": self.opt_d.state_dict(),
                "policy": self.policy.state_dict(),
                "streams": self.streams.state_dict(),
                **self.recipe.prior_regularizer_checkpoint(self.prior_reg),
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.min_step_scale_overall = float(state["min_step_scale_overall"])
        self.first_lock_step = state["first_lock_step"]
        self.min_step_scale_while_err_ge_050 = float(state["min_step_scale_while_err_ge_050"])
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.streams.load_state_dict(state["streams"])
        self.recipe.restore_prior_regularizer(self.prior_reg, state.get("prior_regularizer"))

    def comparable_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "g_w0": self.G.net[0].weight,
            "d_w0": self.D.net[0].weight,
            "prior_z": self.prior.z,
            "step_scale": torch.tensor([float(getattr(self.opt_d.record, "_step_scale", 1.0))]),
        }


def run_experiment(
    *,
    device: str = "cpu",
    seed: int = PROTOCOL_SEED,
    smoke: bool = False,
    recipe_name: str = "unified_v20",
    arms: Sequence[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Exp 1 (all 4 arms or filtered subset) and return structured receipt."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 1 arms in {arms!r}; valid={list(ARM_SPECS)}")

    total_steps = 16 if smoke else 1200
    num_obs = 4 if smoke else 24
    min_stable = 2 if smoke else 5
    n_z_eval = 2 if smoke else 8
    sched = set(eval_schedule(total_steps, num_obs))

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp1_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 1 scorer controls failed: {scorer_ctrl}")

        arm_results: dict[str, Any] = {}
        cohort_info: dict[str, Any] | None = None

        for arm_id in selected:
            ts = time.perf_counter()
            fix = Exp1ArmFixture(arm_id, device=dev, seed=seed, total_steps=total_steps, recipe_name=recipe_name)
            if cohort_info is None:
                cohort_info = runtime_cohort(dev, fix.recipe)
            observations: list[dict[str, Any]] = []
            last_telem: dict[str, Any] = {}
            for step_idx in range(1, total_steps + 1):
                fix.step()
                if step_idx in sched:
                    scored, telem = fix.evaluate(n_z_per_c=n_z_eval)
                    last_telem = telem
                    observations.append(
                        {
                            "step": step_idx,
                            "metrics": scored["metrics"],
                            "telemetry": telem,
                        }
                    )
                    log_line(
                        f"[exp1] arm={arm_id} step={step_idx}/{total_steps} "
                        f"err={scored['metrics']['rel_delta_l2_err']:.4f} "
                        f"cos={scored['metrics']['delta_cos']:.4f} "
                        f"ss={telem['step_scale']:.3f} strata={telem['strata_count']}"
                    )
            fix.t1c_monitor.close()
            grade = grade_sustained_observations(
                observations, THRESHOLDS, min_stable_checks=min_stable, total_steps=total_steps
            )
            arm_results[arm_id] = {
                "role": fix.spec["role"],
                "outcome": grade["outcome"],
                "passed": grade["passed"],
                "failed_bounds": grade["failed_bounds"],
                "min_margin": grade["min_margin"],
                "final_passed": grade["final_passed"],
                "final_min_margin": grade["final_min_margin"],
                "suffix_min_margin": grade["suffix_min_margin"],
                "first_pass_step": grade["first_pass_step"],
                "first_pass_step_fraction": grade["first_pass_step_fraction"],
                "final_metrics": observations[-1]["metrics"],
                "telemetry": last_telem,
                "observations": observations,
                "recipe": fix.recipe.to_dict(),
                "init_info": {"G": fix.init_g, "D": fix.init_d},
                "precision": fix.precision.receipt(),
                "elapsed_seconds": round(time.perf_counter() - ts, 3),
            }

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms)"
    else:
        controls_ok = all(o == OUTCOME_PASS for o in ctrl_out.values()) if ctrl_out else True
        b_arm = arm_results.get("1B_direct_highd")
        if not controls_ok:
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
            v_summary = f"Control arm failed: {ctrl_out}"
        elif b_arm is not None and b_arm["outcome"] == OUTCOME_FAIL:
            v_status = "CONFIRMED_FAIL"
            v_summary = (
                f"1B_direct_highd FAILED ({b_arm['failed_bounds']}); "
                f"lock@{b_arm['telemetry'].get('first_lock_step')}, "
                f"err={b_arm['final_metrics']['rel_delta_l2_err']:.4f}"
            )
        elif b_arm is not None and b_arm["outcome"] == OUTCOME_PASS:
            v_status = "FALSIFIED"
            v_summary = (
                f"1B_direct_highd PASSED (err={b_arm['final_metrics']['rel_delta_l2_err']:.4f}, "
                f"min_ss_unconv={b_arm['final_metrics']['min_step_scale_while_err_ge_0.50']:.3f})"
            )
        else:
            v_status = "SMOKE_OK"
            v_summary = f"subset complete: {prim_out}"

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": TITLE,
        "laws": LAWS,
        "seed": int(seed),
        "smoke": bool(smoke),
        "recipe_name": str(recipe_name),
        "cohort": cohort_info or runtime_cohort(dev),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scorer_controls": scorer_ctrl,
        "arms": arm_results,
        "verdict": {
            "status": v_status,
            "summary": v_summary,
            "primary_outcomes": prim_out,
            "control_outcomes": ctrl_out,
        },
    }
