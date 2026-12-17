"""Exp 5: Law 4.1a generator secant trust band (``ema_func_gain``) & thermal cooling bypass.

Isolates PR #748 Gap 5 (``optimizer.py:3716, 3790-3798``, ``loss.py:4342-4394``,
``critic.py:1769, 1975-1993``, ``recipes.py:3182``) under strictly unmodified stock
``unified_v20`` (``lr=0.014, d_lr_mult=1.5, optimizer_smoothing=0.0061`` — NEVER overriding
``lr`` or ``smoothing``):

Pre-locked ``gamma`` calibration rule:
  ``STIFF_GAMMA = 22.0`` was locked solely by verifying on the 1,200-step unconditioned 8-mode
  ring (under the symmetric problem-owned ``emp_push_res_ema`` envelope) that unmodified stock
  ``5_ctrl_uncond`` PASSES (``modes=8/8, hq=0.937, sw1=0.100, overshoot_frac=0.000,
  ema_func_gain=0.085``) while ``5_ablation_no_secant`` (``_enable_secant_probe=False``) FAILS
  (``overshoot_frac=0.544 >> 0.05`` + mode/HQ/SW1 instability), before testing ``5A`` or ``5B``,
  with zero recipe modifications.

Arms:
  - ``5_ctrl_uncond`` (Positive Control, ``GANTrainer``): unconditioned direct ``G_stiff(z)``
    on 8-mode ring -> secant probes active, PASSES distribution + trust gates.
  - ``5_ablation_no_secant`` (Diagnostic Isolation Cohort, ``GANTrainer``): identical to
    ``5_ctrl_uncond`` except ``record._enable_secant_probe = False`` -> MUST FAIL trust/dist.
  - ``5A_cond1arg`` (Primary, ``is_cond_fiber=True``): 1-arg ``G_stiff([z, c])`` on rotated
    4-mode ring -> ``_g_probe_cache`` IS populated, yet ``is_cond_fiber=True`` disables probes.
  - ``5A_cond2arg`` (Primary, ``is_cond_fiber=True``): identical math/init 2-arg
    ``G_stiff(z, c)`` -> ``critic.py:1769`` ``allow_multi_input=False`` drops probe cache too.
  - ``5B_wrapped`` (Positive Control, unconditioned): frozen backbone + hook-injected stiff
    adapter with wrapped ``backbone`` passed to ``make_optimizers`` -> secant fires & PASSES.
  - ``5B_hook`` (Primary, unconditioned): exact same frozen backbone + hook-injected stiff
    adapter & identical init/loop as ``5B_wrapped``, passing ONLY ``adapter`` to
    ``make_optimizers`` -> ``adapter.forward()`` never called, ``probe_cache=None``, ``probes=0``.
  - ``5A_thermal_ctrl`` (Positive Control, matched component loop, ``B=128``): unconditioned
    clean 2D Gaussian ``y ~ N(0, I_2)`` (marginal RMS ``1.0``) hitting ``loss.t1c`` so
    ``t1c_thermal_initialized=True`` and ``_thermal_scale -> 1e-6`` anchors equilibrium jitter.
  - ``5A_thermal`` (Primary, ``is_cond_fiber=True``, ``B=128``): matched marginal ``P(y)=N(0, I_2)``
    conditional Gaussian fiber ``y = 0.75*(c @ A) + sqrt(1 - 0.75^2)*eps`` testing equilibrium
    chatter at ``_thermal_scale == 1.0`` with zero output-scale confound.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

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
    GANTrainer,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

EXPERIMENT_ID = "exp5_secant_thermal"
TITLE = "Exp 5: Law 4.1a Secant Trust Band & Thermal Cooling Bypass"
LAWS = ["law4_narrow_trust", "principle_a_gauge"]

# Pre-locked BEFORE testing 5A/5B (5_ctrl PASS: hq=0.937, sw1=0.100, ov=0.000, fg=0.085; 5_ablation FAIL: ov=0.544)
STIFF_GAMMA = 22.0
RING_RADIUS = 3.0
RING_SIGMA = 0.10
RING_HQ_RADIUS = 0.40
RING_COORD_RMS = math.sqrt((RING_RADIUS ** 2 + 2.0 * (RING_SIGMA ** 2)) / 2.0)
THERMAL_COND_RHO = 0.75
THERMAL_UNCOND_STD = 1.0
THERMAL_COND_FIBER_STD = math.sqrt(1.0 - THERMAL_COND_RHO ** 2)
BATCH_SIZE = 64
THERMAL_BATCH_SIZE = 128
Z_DIM = 4

THRESHOLDS_RING: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("mode_coverage_frac", "==", 1.0),
    ("hq_fraction", ">=", 0.85),
    ("mass_tv", "<=", 0.15),
    ("sw1", "<=", 0.15),
    ("realized_step_overshoot_frac", "<=", 0.05),
    ("max_delta_rel", "<=", 2.0),
    ("critic_slope_med", ">=", 0.01),
]

THRESHOLDS_THERMAL: list[tuple[str, str, float]] = [
    ("finite_fraction", "==", 1.0),
    ("mean_err", "<=", 0.08),
    ("cov_err", "<=", 0.20),
    ("late_mean_ptp", "<=", 0.05),
    ("late_step_output_jitter_rms", "<=", 0.01),
]

ARM_SPECS: dict[str, dict[str, Any]] = {
    "5_ctrl_uncond": {
        "subexp": "ring",
        "role": "positive_control",
        "kind": "uncond_direct",
        "ablate_secant": False,
        "num_modes": 8,
    },
    "5_ablation_no_secant": {
        "subexp": "ring",
        "role": "diagnostic",
        "kind": "uncond_direct",
        "ablate_secant": True,
        "num_modes": 8,
    },
    "5A_cond1arg": {
        "subexp": "ring",
        "role": "primary",
        "kind": "cond_1arg",
        "ablate_secant": False,
        "num_modes": 4,
    },
    "5A_cond2arg": {
        "subexp": "ring",
        "role": "primary",
        "kind": "cond_2arg",
        "ablate_secant": False,
        "num_modes": 4,
    },
    "5B_wrapped": {
        "subexp": "ring",
        "role": "positive_control",
        "kind": "hook_wrapped",
        "ablate_secant": False,
        "num_modes": 8,
    },
    "5B_hook": {
        "subexp": "ring",
        "role": "primary",
        "kind": "hook_only",
        "ablate_secant": False,
        "num_modes": 8,
    },
    "5A_thermal_ctrl": {
        "subexp": "thermal",
        "role": "positive_control",
        "kind": "thermal_uncond",
        "ablate_secant": False,
        "num_modes": 1,
    },
    "5A_thermal": {
        "subexp": "thermal",
        "role": "primary",
        "kind": "thermal_cond",
        "ablate_secant": False,
        "num_modes": 1,
    },
}


# ---------------------------------------------------------------------------
# Ring & Thermal Data Laws
# ---------------------------------------------------------------------------


def _ring_centers(num_modes: int, device: torch.device) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi * (float(num_modes - 1) / float(num_modes)), int(num_modes))
    return torch.stack((RING_RADIUS * torch.cos(angles), RING_RADIUS * torch.sin(angles)), dim=-1).to(
        device=device, dtype=torch.float32
    )


def _rotate_2d(x: torch.Tensor, c_cos_sin: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Rotate 2D vectors ``x`` by angle encoded in ``c_cos_sin = (cos t, sin t)``."""
    cos_t = c_cos_sin[..., 0:1]
    sin_t = c_cos_sin[..., 1:2]
    if inverse:
        sin_t = -sin_t
    x0, x1 = x[..., 0:1], x[..., 1:2]
    return torch.cat((cos_t * x0 - sin_t * x1, sin_t * x0 + cos_t * x1), dim=-1)


@torch.no_grad()
def _sample_ring(num_modes: int, n: int, rng: torch.Generator, *, device: torch.device) -> torch.Tensor:
    centers = _ring_centers(num_modes, device)
    idx = torch.randint(0, int(num_modes), (int(n),), generator=rng, device=device)
    eps = torch.randn((int(n), 2), generator=rng, device=device, dtype=torch.float32) * float(RING_SIGMA)
    return centers[idx] + eps


@torch.no_grad()
def _sample_rotated_ring(n: int, rng: torch.Generator, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    theta = torch.rand((int(n), 1), generator=rng, device=device, dtype=torch.float32) * (2.0 * math.pi)
    c = torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1)
    base = _sample_ring(4, n, rng, device=device)
    return c, _rotate_2d(base, c, inverse=False)


# ---------------------------------------------------------------------------
# Models: Stiff MLPs (1-arg & 2-arg), Frozen Backbone + Hook Adapter, Thermal MLP, Critics
# ---------------------------------------------------------------------------


class _StiffAmplifiedMLP(nn.Module):
    """3-layer cubic-amplified MLP (``h + 0.35 * h^3``) with fixed external output gain ``gamma``."""

    def __init__(self, in_dim: int, out_dim: int = 2, hidden_dim: int = 64, gamma: float = STIFF_GAMMA) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.fc3 = nn.Linear(int(hidden_dim), int(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = h + 0.35 * h.pow(3)
        h = F.leaky_relu(self.fc2(h), 0.2)
        return self.fc3(h) * self.gamma


class _StiffAmplifiedMLP2Arg(_StiffAmplifiedMLP):
    """Identical math & weights to ``_StiffAmplifiedMLP``, accepting 2-arg ``G(z, c)``."""

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(torch.cat((z, c), dim=-1))


class _HookStiffAdapter(nn.Module):
    """Stiff residual adapter injected via forward hook on a frozen backbone (``forward()`` bypassed)."""

    def __init__(self, hidden_dim: int = 16, inner_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(hidden_dim), int(inner_dim))
        self.fc2 = nn.Linear(int(inner_dim), int(inner_dim))
        self.fc3 = nn.Linear(int(inner_dim), int(hidden_dim))

    def compute_delta(self, h: torch.Tensor) -> torch.Tensor:
        u = self.fc1(h)
        u = u + 0.35 * u.pow(3)
        u = F.leaky_relu(self.fc2(u), 0.2)
        return self.fc3(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - bypassed in 5B_hook
        raise RuntimeError("_HookStiffAdapter.forward() is intentionally never called directly")


class _FrozenBackboneWithHook(nn.Module):
    """Frozen backbone whose ``base`` layer invokes ``adapter.compute_delta`` via a forward hook.

    When ``register_adapter_as_submodule=True`` (``5B_wrapped``), the adapter's trainable
    parameters belong to the wrapped backbone module so passing ``backbone`` to ``make_optimizers``
    optimizes the EXACT same parameters as ``5B_hook`` while allowing ``backbone.forward(z)`` to
    populate ``unified_v20``'s secant probe cache.
    """

    def __init__(
        self,
        z_dim: int = Z_DIM,
        hidden_dim: int = 16,
        out_dim: int = 2,
        gamma: float = STIFF_GAMMA,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.base = nn.Linear(int(z_dim), int(hidden_dim))
        self.out_proj = nn.Linear(int(hidden_dim), int(out_dim))
        self._hook_handle: Any = None

    def freeze_backbone(self) -> None:
        """Freeze backbone layers AFTER deterministic initialization (since orthogonal init skips frozen params)."""
        for p in (*self.base.parameters(), *self.out_proj.parameters()):
            p.requires_grad_(False)

    def attach_adapter(self, adapter: _HookStiffAdapter, *, register_submodule: bool) -> None:
        if register_submodule:
            self.add_module("adapter", adapter)

        def _hook(_mod: nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            return output + adapter.compute_delta(output)

        self._hook_handle = self.base.register_forward_hook(_hook)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.base(z)) * self.gamma


class _WellConditionedMLP(nn.Module):
    """Standard non-stiff 3-layer SiLU MLP for Exp 5 thermal-settling isolation."""

    def __init__(self, in_dim: int, out_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _PlainMLPCritic(nn.Module):
    """3-layer norm-less MLP critic supporting both ``D(x)`` and ``D(x, c)``."""

    def __init__(self, x_dim: int = 2, c_dim: int = 0, hidden_dim: int = 64) -> None:
        super().__init__()
        self.c_dim = int(c_dim)
        self.net = nn.Sequential(
            nn.Linear(int(x_dim) + self.c_dim, int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.LeakyReLU(0.2),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        inp = x if c is None else torch.cat((x, c), dim=-1)
        return self.net(inp)


# ---------------------------------------------------------------------------
# Scorers (Ring + Law 4.1a trust; Thermal settling) & Scorer Controls
# ---------------------------------------------------------------------------


def _sliced_w1_2d(samples: torch.Tensor, ref_samples: torch.Tensor, *, n_dirs: int = 64) -> float:
    x = samples.detach().cpu().float()
    y = ref_samples.detach().cpu().float()
    n = min(int(x.shape[0]), int(y.shape[0]))
    x = x[:n]
    y = y[:n]
    angles = torch.linspace(0.0, math.pi * (float(n_dirs - 1) / float(n_dirs)), int(n_dirs))
    dirs = torch.stack((torch.cos(angles), torch.sin(angles)), dim=0)  # [2, n_dirs]
    px = (x @ dirs).sort(dim=0).values
    py = (y @ dirs).sort(dim=0).values
    return float((px - py).abs().mean().item())


def score_ring_trust(
    samples_canon: torch.Tensor,
    ref_canon: torch.Tensor,
    *,
    num_modes: int,
    realized_step_overshoot_frac: float,
    max_delta_rel: float,
    critic_slope_med: float,
) -> dict[str, Any]:
    """Score canonical 2D ring distribution + Law 4.1a realized functional trust bounds."""
    s = samples_canon.detach().cpu().float()
    fin_frac = float(torch.isfinite(s).float().mean().item())
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "modes_covered": 0.0,
            "mode_coverage_frac": 0.0,
            "hq_fraction": 0.0,
            "mass_tv": 1.0,
            "sw1": float("inf"),
            "realized_step_overshoot_frac": float(realized_step_overshoot_frac),
            "max_delta_rel": float(max_delta_rel),
            "critic_slope_med": float(critic_slope_med),
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_RING)}

    centers = _ring_centers(num_modes, torch.device("cpu"))
    dists = torch.cdist(s, centers)
    min_d, assign = dists.min(dim=1)
    hq_mask = min_d <= float(RING_HQ_RADIUS)
    hq_frac = float(hq_mask.float().mean().item())

    n = int(s.shape[0])
    min_cnt = max(1, int(0.05 * n / num_modes))
    covered = 0
    freqs = torch.zeros(int(num_modes), dtype=torch.float32)
    for k in range(int(num_modes)):
        k_mask = assign == k
        if int((k_mask & hq_mask).sum().item()) >= min_cnt:
            covered += 1
        freqs[k] = float(k_mask.sum().item()) / float(max(1, n))

    mass_tv = float(0.5 * (freqs - (1.0 / float(num_modes))).abs().sum().item())
    sw1 = _sliced_w1_2d(s, ref_canon)
    metrics = {
        "finite_fraction": fin_frac,
        "modes_covered": float(covered),
        "mode_coverage_frac": float(covered) / float(num_modes),
        "hq_fraction": float(hq_frac),
        "mass_tv": float(mass_tv),
        "sw1": float(sw1),
        "realized_step_overshoot_frac": float(realized_step_overshoot_frac),
        "max_delta_rel": float(max_delta_rel),
        "critic_slope_med": float(critic_slope_med),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_RING)}


def score_thermal_settling(
    residuals: torch.Tensor,
    cond_mean_errs: torch.Tensor,
    *,
    target_fiber_std: float,
    late_mean_ptp: float,
    late_step_output_jitter_rms: float,
    critic_slope_med: float,
) -> dict[str, Any]:
    """Score clean 2D Gaussian equilibrium settling (mean, covariance, late PTP & step jitter)."""
    r = residuals.detach().cpu().float()  # [M, 2] centered per-context residuals (or global)
    me = cond_mean_errs.detach().cpu().float()  # [K, 2] per-context mean error (pred_mean - true_mean)
    fin_frac = float((torch.isfinite(r).float().mean().item() + torch.isfinite(me).float().mean().item()) * 0.5)
    if fin_frac < 1.0:
        metrics = {
            "finite_fraction": fin_frac,
            "mean_err": float("inf"),
            "cov_err": float("inf"),
            "late_mean_ptp": float(late_mean_ptp),
            "late_step_output_jitter_rms": float(late_step_output_jitter_rms),
            "critic_slope_med": float(critic_slope_med),
        }
        return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_THERMAL)}

    mean_err = float(me.norm(dim=-1).mean().item())
    cov_hat = (r.T @ r) / float(max(1, int(r.shape[0]) - 1))
    cov_true = torch.eye(2, dtype=torch.float32) * (float(target_fiber_std) ** 2)
    cov_err = float((cov_hat - cov_true).norm().item() / max(float(cov_true.norm().item()), 1e-8))
    metrics = {
        "finite_fraction": fin_frac,
        "mean_err": float(mean_err),
        "cov_err": float(cov_err),
        "late_mean_ptp": float(late_mean_ptp),
        "late_step_output_jitter_rms": float(late_step_output_jitter_rms),
        "critic_slope_med": float(critic_slope_med),
    }
    return {"metrics": metrics, **evaluate_bounds(metrics, THRESHOLDS_THERMAL)}


def exp5_scorer_controls(seed: int = PROTOCOL_SEED) -> dict[str, Any]:
    """Oracle PASS and destructive FAIL sanity checks for Exp 5's ring and thermal scorers."""
    rng = torch.Generator(device="cpu").manual_seed(int(seed) + 5050)
    dev = torch.device("cpu")
    ref8 = _sample_ring(8, 2048, rng, device=dev)
    ora8 = _sample_ring(8, 2048, rng, device=dev)
    collapsed = _ring_centers(8, dev)[0:1].expand(2048, 2) + RING_SIGMA * torch.randn((2048, 2), generator=rng)
    # Shuffled-c test on rotated 4-mode ring: un-rotating unconditioned ring smears into a circle -> FAIL
    ref4 = _sample_ring(4, 2048, rng, device=dev)
    c_rot, y_rot = _sample_rotated_ring(2048, rng, device=dev)
    ora4_canon = _rotate_2d(y_rot, c_rot, inverse=True)
    shuf4_canon = _rotate_2d(y_rot, torch.roll(c_rot, shifts=1, dims=0), inverse=True)
    nan8 = ora8.clone()
    nan8[0, 0] = float("nan")

    # Thermal oracle & destructive (matched marginal P(y)=N(0, I_2), testing both uncond & cond fiber std)
    ora_res_u = torch.randn((2048, 2), generator=rng) * float(THERMAL_UNCOND_STD)
    ora_res_c = torch.randn((2048, 2), generator=rng) * float(THERMAL_COND_FIBER_STD)
    ora_me = torch.zeros((16, 2), dtype=torch.float32)
    bad_me = torch.full((16, 2), 0.25, dtype=torch.float32)
    bad_cov_res = ora_res_u * 2.0

    return run_scorer_controls(
        {
            "ring8_oracle_pass": (
                True,
                lambda: score_ring_trust(
                    ora8, ref8, num_modes=8, realized_step_overshoot_frac=0.0, max_delta_rel=0.25, critic_slope_med=0.3
                ),
            ),
            "ring4_rot_oracle_pass": (
                True,
                lambda: score_ring_trust(
                    ora4_canon,
                    ref4,
                    num_modes=4,
                    realized_step_overshoot_frac=0.0,
                    max_delta_rel=0.25,
                    critic_slope_med=0.3,
                ),
            ),
            "ring4_shuffled_c_fail": (
                False,
                lambda: score_ring_trust(
                    shuf4_canon,
                    ref4,
                    num_modes=4,
                    realized_step_overshoot_frac=0.0,
                    max_delta_rel=0.25,
                    critic_slope_med=0.3,
                ),
            ),
            "ring8_mode_collapse_fail": (
                False,
                lambda: score_ring_trust(
                    collapsed,
                    ref8,
                    num_modes=8,
                    realized_step_overshoot_frac=0.0,
                    max_delta_rel=0.25,
                    critic_slope_med=0.3,
                ),
            ),
            "ring8_overshoot_fail": (
                False,
                lambda: score_ring_trust(
                    ora8, ref8, num_modes=8, realized_step_overshoot_frac=0.20, max_delta_rel=0.50, critic_slope_med=0.3
                ),
            ),
            "ring8_nonfinite_fail": (
                False,
                lambda: score_ring_trust(
                    nan8, ref8, num_modes=8, realized_step_overshoot_frac=0.0, max_delta_rel=0.25, critic_slope_med=0.3
                ),
            ),
            "thermal_uncond_oracle_pass": (
                True,
                lambda: score_thermal_settling(
                    ora_res_u,
                    ora_me,
                    target_fiber_std=THERMAL_UNCOND_STD,
                    late_mean_ptp=0.005,
                    late_step_output_jitter_rms=0.001,
                    critic_slope_med=0.3,
                ),
            ),
            "thermal_cond_oracle_pass": (
                True,
                lambda: score_thermal_settling(
                    ora_res_c,
                    ora_me,
                    target_fiber_std=THERMAL_COND_FIBER_STD,
                    late_mean_ptp=0.005,
                    late_step_output_jitter_rms=0.001,
                    critic_slope_med=0.3,
                ),
            ),
            "thermal_mean_drift_fail": (
                False,
                lambda: score_thermal_settling(
                    ora_res_u,
                    bad_me,
                    target_fiber_std=THERMAL_UNCOND_STD,
                    late_mean_ptp=0.005,
                    late_step_output_jitter_rms=0.001,
                    critic_slope_med=0.3,
                ),
            ),
            "thermal_cov_fail": (
                False,
                lambda: score_thermal_settling(
                    bad_cov_res,
                    ora_me,
                    target_fiber_std=THERMAL_UNCOND_STD,
                    late_mean_ptp=0.005,
                    late_step_output_jitter_rms=0.001,
                    critic_slope_med=0.3,
                ),
            ),
            "thermal_chatter_jitter_fail": (
                False,
                lambda: score_thermal_settling(
                    ora_res_u,
                    ora_me,
                    target_fiber_std=THERMAL_UNCOND_STD,
                    late_mean_ptp=0.09,
                    late_step_output_jitter_rms=0.05,
                    critic_slope_med=0.3,
                ),
            ),
        }
    )


# ---------------------------------------------------------------------------
# Checkpointable fixture covering all 8 Exp 5 arms
# ---------------------------------------------------------------------------


class Exp5ArmFixture:
    """Checkpointable training fixture for any Exp 5 arm under unmodified stock ``unified_v20``."""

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
        self.kind = str(self.spec["kind"])
        self.subexp = str(self.spec["subexp"])
        self.ablate_secant = bool(self.spec["ablate_secant"])
        self.num_modes = int(self.spec["num_modes"])
        self.is_conditional = self.kind in ("cond_1arg", "cond_2arg", "thermal_cond")

        # Share deterministic init/stream tags across exact A/B pairs (5_ctrl vs 5_ablation,
        # 5A_cond1arg vs 5A_cond2arg, 5B_wrapped vs 5B_hook) for pure isolation.
        if self.kind == "uncond_direct":
            self.tag = "exp5_uncond_direct"
        elif self.kind in ("cond_1arg", "cond_2arg"):
            self.tag = "exp5_cond_ring"
        elif self.kind in ("hook_wrapped", "hook_only"):
            self.tag = "exp5_hook_pair"
        else:
            self.tag = f"exp5_{self.kind}"

        self.streams = NamedStreams(self.seed, device=self.device)
        self.batch_size = THERMAL_BATCH_SIZE if self.subexp == "thermal" else BATCH_SIZE
        num_particles = 128 if self.subexp == "ring" else 64
        prior_sigma = 0.10 if self.subexp == "ring" else 0.25
        self.recipe, self.is_diag = make_stock_unified_v20(
            z_dim=Z_DIM,
            num_particles=num_particles,
            batch_size=self.batch_size,
            total_steps=self.total_steps,
            prior_kind="mog",
            standardize=False,
            recipe_name=recipe_name,
        )

        # Thermal conditional linear map A (orthonormal 2x2)
        g_th = self.streams.generator("init", component="exp5_thermal_A", purpose="orth", device="cpu")
        q_th, _ = torch.linalg.qr(torch.randn((2, 2), generator=g_th))
        self.thermal_a = q_th.to(device=self.device, dtype=torch.float32)

        self.backbone: _FrozenBackboneWithHook | None = None
        self.adapter: _HookStiffAdapter | None = None
        self.trainer: GANTrainer | None = None
        self.precision: ComponentPrecisionHelper | None = None
        self.policy: UpdatePolicy | None = None

        # Build models according to arm kind
        if self.kind == "uncond_direct":
            self.G: nn.Module = _StiffAmplifiedMLP(Z_DIM, 2, hidden_dim=64, gamma=STIFF_GAMMA)
            self.D: nn.Module = _PlainMLPCritic(2, 0, hidden_dim=64)
            self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{self.tag}_G", device=self.device)
            self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{self.tag}_D", device=self.device)
            self.prior = make_deterministic_prior(
                self.recipe, sigma=prior_sigma, device=self.device, streams=self.streams, tag=self.tag
            )
            self._init_gan_trainer()
        elif self.kind == "thermal_uncond":
            # Route through matched component loop (avoiding GANTrainer pullback bypass) so loss.t1c
            # actually runs and cools _thermal_scale -> 1e-6 cleanly for apples-to-apples 5A_thermal parity.
            self.G = _WellConditionedMLP(Z_DIM, 2, hidden_dim=64)
            self.D = _PlainMLPCritic(2, 0, hidden_dim=64)
            self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{self.tag}_G", device=self.device)
            self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{self.tag}_D", device=self.device)
            self.prior = make_deterministic_prior(
                self.recipe, sigma=prior_sigma, device=self.device, streams=self.streams, tag=self.tag
            )
            self._init_component_loop(gen_for_opt=self.G, row_semantics="independent")
        elif self.kind in ("cond_1arg", "cond_2arg"):
            g_cls = _StiffAmplifiedMLP if self.kind == "cond_1arg" else _StiffAmplifiedMLP2Arg
            self.G = g_cls(Z_DIM + 2, 2, hidden_dim=64, gamma=STIFF_GAMMA)
            self.D = _PlainMLPCritic(2, 2, hidden_dim=64)
            self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{self.tag}_G", device=self.device)
            self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{self.tag}_D", device=self.device)
            self.prior = make_deterministic_prior(
                self.recipe, sigma=prior_sigma, device=self.device, streams=self.streams, tag=self.tag
            )
            self._init_component_loop(gen_for_opt=self.G, row_semantics="conditional")
        elif self.kind == "thermal_cond":
            self.G = _WellConditionedMLP(Z_DIM + 2, 2, hidden_dim=64)
            self.D = _PlainMLPCritic(2, 2, hidden_dim=64)
            self.init_g = init_module_deterministic(self.G, streams=self.streams, tag=f"{self.tag}_G", device=self.device)
            self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{self.tag}_D", device=self.device)
            self.prior = make_deterministic_prior(
                self.recipe, sigma=prior_sigma, device=self.device, streams=self.streams, tag=self.tag
            )
            self._init_component_loop(gen_for_opt=self.G, row_semantics="conditional")
        elif self.kind in ("hook_wrapped", "hook_only"):
            self.backbone = _FrozenBackboneWithHook(Z_DIM, hidden_dim=16, out_dim=2, gamma=STIFF_GAMMA)
            self.adapter = _HookStiffAdapter(hidden_dim=16, inner_dim=64)
            init_module_deterministic(self.backbone, streams=self.streams, tag=f"{self.tag}_BB", device=self.device)
            # Freeze backbone ONLY AFTER deterministic_orthogonal_ so both 5B_wrapped and 5B_hook get bit-identical weights!
            self.backbone.freeze_backbone()
            self.init_g = init_module_deterministic(
                self.adapter, streams=self.streams, tag=f"{self.tag}_AD", device=self.device
            )
            self.backbone.attach_adapter(self.adapter, register_submodule=(self.kind == "hook_wrapped"))
            self.G = self.backbone if self.kind == "hook_wrapped" else self.adapter
            self.D = _PlainMLPCritic(2, 0, hidden_dim=64)
            self.init_d = init_module_deterministic(self.D, streams=self.streams, tag=f"{self.tag}_D", device=self.device)
            self.prior = make_deterministic_prior(
                self.recipe, sigma=prior_sigma, device=self.device, streams=self.streams, tag=self.tag
            )
            self._init_component_loop(gen_for_opt=self.G, row_semantics="independent")
        else:
            raise ValueError(f"unsupported Exp 5 arm kind: {self.kind!r}")

        if self.ablate_secant:
            # Explicit diagnostic isolation cohort (role="diagnostic"): disable secant probes only.
            self.opt_d.record._enable_secant_probe = False

        # Fixed probes for realized Law 4.1a step overshoot & thermal step jitter
        p_rng = self.streams.generator("eval", component=f"{self.tag}_probe", purpose="fixed", device=self.device)
        self.z_probe = torch.randn((32, Z_DIM), generator=p_rng, device=self.device, dtype=torch.float32)
        if self.kind in ("cond_1arg", "cond_2arg"):
            th_p = torch.rand((32, 1), generator=p_rng, device=self.device, dtype=torch.float32) * (2.0 * math.pi)
            self.c_probe: torch.Tensor | None = torch.cat((torch.cos(th_p), torch.sin(th_p)), dim=-1)
        elif self.kind == "thermal_cond":
            self.c_probe = torch.randn((32, 2), generator=p_rng, device=self.device, dtype=torch.float32)
        else:
            self.c_probe = None

        # Fixed eval contexts for conditional arms
        ev_rng = self.streams.generator("eval", component=f"{self.tag}_eval_ctx", purpose="fixed", device=self.device)
        if self.kind in ("cond_1arg", "cond_2arg"):
            th_ev = torch.linspace(0.0, 2.0 * math.pi * (63.0 / 64.0), 64, device=self.device).unsqueeze(-1)
            self.c_eval: torch.Tensor | None = torch.cat((torch.cos(th_ev), torch.sin(th_ev)), dim=-1)
        elif self.kind == "thermal_cond":
            self.c_eval = torch.randn((32, 2), generator=ev_rng, device=self.device, dtype=torch.float32)
        else:
            self.c_eval = None

        self.completed_steps = 0
        self.probes_consumed_total = 0
        self.probe_cache_ever_populated = False
        self.min_ema_func_gain = 1.0
        self.min_thermal_scale = 1.0
        self.overshoot_steps = 0
        self.measured_steps = 0
        self.max_delta_rel = 0.0
        self.emp_push_res_ema = 0.0
        self.emp_push_res_init = False
        self.step_output_jitters: list[float] = []
        self.eval_mean_history: list[torch.Tensor] = []
        self._fixed_eval_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def _fixed_prior_samples(self, n: int) -> torch.Tensor:
        """Draw ``n`` live-prior samples using fixed deterministic particle indices & kernel noise."""
        n_int = int(n)
        bank = self._fixed_eval_bank.get(n_int)
        if bank is None:
            g_bank = torch.Generator(device="cpu").manual_seed(int(self.seed) + 5500 + n_int)
            idx = torch.randint(0, int(self.prior.num_particles), (n_int,), generator=g_bank).to(device=self.device)
            eps = torch.randn((n_int, int(self.prior.z_dim)), generator=g_bank, dtype=torch.float32).to(device=self.device)
            bank = (idx, eps)
            self._fixed_eval_bank[n_int] = bank
        idx, eps = bank
        return self.prior.z[idx] + float(self.prior.sigma) * eps

    def _init_gan_trainer(self) -> None:
        self.trainer = GANTrainer(
            self.recipe,
            self.G,
            self.D,
            prior=self.prior,
            seed=self.seed,
            latent_generator=self.streams.generator("prior", component=f"{self.tag}_tr", purpose="latent", device=self.device),
            penalty_generator=self.streams.generator("noise", component=f"{self.tag}_tr", purpose="penalty", device=self.device),
            noise_generator=self.streams.generator("noise", component=f"{self.tag}_tr", purpose="output", device=self.device),
            input_noise_generator=self.streams.generator("noise", component=f"{self.tag}_tr", purpose="input", device=self.device),
            prior_noise_generator=self.streams.generator("noise", component=f"{self.tag}_tr", purpose="kernel", device=self.device),
            eval_generator=self.streams.generator("eval", component=f"{self.tag}_tr", purpose="eval", device=self.device),
            serve_after_step=False,
        )
        self.opt_g = self.trainer.opt_g
        self.opt_d = self.trainer.opt_d
        self.loss_fn = self.trainer.loss
        self.t1c_monitor = T1COTMonitor(self.loss_fn)

    def _init_component_loop(self, *, gen_for_opt: nn.Module, row_semantics: str) -> None:
        self.opt_g, self.opt_d = self.recipe.make_optimizers(gen_for_opt, self.D, self.prior)
        self.loss_fn = self.recipe.make_loss()
        self.prior_reg = self.recipe.make_prior_regularizer(prior=self.prior)
        self.pen_fn = self.recipe.make_critic_penalty(self.opt_d)
        bind_formulation_records(self.recipe, self.opt_d, self.loss_fn, self.prior_reg, generator=gen_for_opt)
        self.t1c_monitor = T1COTMonitor(self.loss_fn)
        self.precision = ComponentPrecisionHelper(
            self.recipe,
            gen_for_opt,
            self.D,
            device=self.device,
            input_noise_generator=self.streams.generator("noise", component=f"{self.tag}_input", purpose="critic"),
        )
        self.policy = UpdatePolicy(
            self.recipe,
            gen_for_opt,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics=row_semantics,
            penalty=self.pen_fn,
            seed=self.seed,
            streams={
                "latent_generator": self.streams.generator("prior", component=f"{self.tag}_pol", purpose="latent"),
                "penalty_generator": self.streams.generator("noise", component=f"{self.tag}_pol", purpose="penalty"),
                "noise_generator": self.streams.generator("noise", component=f"{self.tag}_pol", purpose="output"),
                "eval_generator": self.streams.generator("eval", component=f"{self.tag}_pol", purpose="eval"),
            },
        )

    def _forward_gen(self, z: torch.Tensor, c: torch.Tensor | None, *, in_training_step: bool) -> torch.Tensor:
        if self.kind in ("hook_wrapped", "hook_only"):
            assert self.backbone is not None and self.precision is not None
            return self.precision.call_generator(self.backbone, z, in_training_step=in_training_step)
        if self.kind == "cond_2arg":
            assert c is not None and self.precision is not None
            return self.precision.call_generator(self.G, z, c, in_training_step=in_training_step)
        if self.kind in ("cond_1arg", "thermal_cond"):
            assert c is not None and self.precision is not None
            return self.precision.call_generator(self.G, torch.cat((z, c), dim=-1), in_training_step=in_training_step)
        if self.precision is not None:
            return self.precision.call_generator(self.G, z, in_training_step=in_training_step)
        return self.G(z)

    @torch.no_grad()
    def _eval_probe(self) -> torch.Tensor:
        was_g = self.G.training
        self.G.eval()
        if self.backbone is not None:
            self.backbone.eval()
        if self.adapter is not None:
            self.adapter.eval()
        try:
            return self._forward_gen(self.z_probe, self.c_probe, in_training_step=False).detach().float()
        finally:
            self.G.train(was_g)
            if self.backbone is not None:
                self.backbone.train(was_g)
            if self.adapter is not None:
                self.adapter.train(was_g)

    def _sample_real_batch(self, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.kind in ("uncond_direct", "hook_wrapped", "hook_only"):
            return _sample_ring(8, self.batch_size, rng, device=self.device), None
        if self.kind in ("cond_1arg", "cond_2arg"):
            c, x = _sample_rotated_ring(self.batch_size, rng, device=self.device)
            return x, c
        if self.kind == "thermal_uncond":
            # Exact marginal P(y) = N(0, I_2) (RMS = 1.0)
            x = torch.randn((self.batch_size, 2), generator=rng, device=self.device, dtype=torch.float32) * float(THERMAL_UNCOND_STD)
            return x, None
        if self.kind == "thermal_cond":
            # Exact matched marginal P(y) = N(0, I_2) (RMS = 1.0): y = 0.75*(c @ A) + sqrt(1 - 0.75^2)*eps
            c = torch.randn((self.batch_size, 2), generator=rng, device=self.device, dtype=torch.float32)
            eps = torch.randn((self.batch_size, 2), generator=rng, device=self.device, dtype=torch.float32) * float(THERMAL_COND_FIBER_STD)
            return float(THERMAL_COND_RHO) * (c @ self.thermal_a) + eps, c
        raise ValueError(self.kind)

    def step(self) -> dict[str, float]:
        d_rng = self.streams.generator("data", component=f"{self.tag}_d", purpose="batches", device=self.device)
        y_pre = self._eval_probe()
        rec = self.opt_d.record

        if self.trainer is not None:
            real_d, _ = self._sample_real_batch(d_rng)
            res = self.trainer.step(real_d)
            if getattr(rec, "_g_probe_cache", None) is not None or getattr(rec, "_g_probe_pending", None) is not None:
                self.probe_cache_ever_populated = True
            self.completed_steps = int(self.trainer.completed_steps)
            dl_v, gl_v, pen_v = float(res["loss_d"].item()), float(res["loss_g"].item()), float(res["penalty"].item())
        else:
            assert self.policy is not None and self.precision is not None
            g_rng = self.streams.generator("data", component=f"{self.tag}_g", purpose="batches", device=self.device)
            p_d_lat = self.streams.generator("prior", component=f"{self.tag}_d", purpose="latent", device=self.device)
            p_d_kn = self.streams.generator("noise", component=f"{self.tag}_d", purpose="kernel", device=self.device)
            p_g_lat = self.streams.generator("prior", component=f"{self.tag}_g", purpose="latent", device=self.device)
            p_g_kn = self.streams.generator("noise", component=f"{self.tag}_g", purpose="kernel", device=self.device)

            real_d, c_d = self._sample_real_batch(d_rng)
            noise = self.policy.begin_step(
                real_d, game_record=self.pen_fn.regularizer.record, execution_limit=self.total_steps
            )
            self.precision.set_input_noise_std(noise.input_sigma)
            self.G.eval()
            if self.backbone is not None:
                self.backbone.eval()
            if self.adapter is not None:
                self.adapter.eval()
            self.D.train()
            with torch.no_grad():
                z_d, _ = self.prior.sample(self.batch_size, generator=p_d_lat, noise_generator=p_d_kn)
                self.policy.observe_support(z_d)
                fake_d = self._forward_gen(z_d, c_d, in_training_step=False)
            self.policy.observe_critic_pair(real_d, fake_d)
            self.opt_d.zero_grad(set_to_none=True)
            if c_d is not None:
                d_real = self.precision.call_critic(real_d, c_d)
                d_fake = self.precision.call_critic(fake_d, c_d)
            else:
                d_real = self.precision.call_critic(real_d)
                d_fake = self.precision.call_critic(fake_d)
            dl = self.loss_fn.d_loss(d_real, d_fake)
            with self.streams.fork("noise", component=f"{self.tag}_pen", purpose="critic", device=self.device):
                pen = (
                    self.pen_fn(self.precision.critic_wrapper, real_d, fake_d, c_d)
                    if c_d is not None
                    else self.pen_fn(self.precision.critic_wrapper, real_d, fake_d)
                )
            self.policy.before_critic_backward()
            (dl + pen).backward()
            self.opt_d.step()
            self.policy.after_critic_step()

            real_g, c_g = self._sample_real_batch(g_rng)
            with critic_g_step_mode(self.D, restore_training=False):
                self.G.train()
                if self.backbone is not None:
                    self.backbone.train()
                if self.adapter is not None:
                    self.adapter.train()
                z_g, idx_g = self.prior.sample(self.batch_size, generator=p_g_lat, noise_generator=p_g_kn)
                self.policy.observe_sampled_rows(idx_g)
                fake_g = self._forward_gen(z_g, c_g, in_training_step=True)
                if getattr(rec, "_g_probe_cache", None) is not None or getattr(rec, "_g_probe_pending", None) is not None:
                    self.probe_cache_ever_populated = True
                if hasattr(self.opt_g, "bind_origin_sample"):
                    self.opt_g.bind_origin_sample(fake_g)
                if c_g is not None:
                    d_fake_g = self.precision.call_critic(fake_g, c_g)
                    d_real_g = self.precision.call_critic(real_g, c_g).detach()
                else:
                    d_fake_g = self.precision.call_critic(fake_g)
                    d_real_g = self.precision.call_critic(real_g).detach()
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
            dl_v, gl_v, pen_v = float(dl.detach().item()), float(gl.detach().item()), float(pen.detach().item())

        if bool(getattr(self.opt_g, "last_probe_consumed", False)):
            self.probes_consumed_total += 1
            self.probe_cache_ever_populated = True
        self.min_ema_func_gain = min(self.min_ema_func_gain, float(getattr(self.opt_g, "_ema_func_gain", 1.0)))
        self.min_thermal_scale = min(self.min_thermal_scale, float(getattr(rec, "_thermal_scale", 1.0)))

        # Realized functional step measurement (100% symmetric problem-owned scale & push_res EMA across all arms)
        y_post = self._eval_probe()
        self.measured_steps += 1
        target_rms = RING_COORD_RMS if self.subexp == "ring" else float(THERMAL_UNCOND_STD)
        if not torch.isfinite(y_post).all():
            self.overshoot_steps += 1
            self.max_delta_rel = float("inf")
            self.step_output_jitters.append(float("inf"))
        else:
            d_rms = float((y_post - y_pre).pow(2).mean().sqrt().item())
            self.step_output_jitters.append(d_rms)
            y0_rms = float(y_pre.pow(2).mean().sqrt().item())
            y1_rms = float(y_post.pow(2).mean().sqrt().item())
            if y0_rms > target_rms and y1_rms < y0_rms:
                cf = min(1.0, (y0_rms - y1_rms) / max(1e-12, d_rms))
                trust_scale = target_rms + cf * (y0_rms - target_rms)
            else:
                trust_scale = target_rms
            delta_rel = d_rms / max(trust_scale, 1e-8)
            self.max_delta_rel = max(self.max_delta_rel, delta_rel)
            # Symmetric problem-owned 0.92/0.08 EMA of (mean_gap + 0.5*std_gap) / (target_rms * sqrt(2))
            sc_ref = max(target_rms * math.sqrt(2.0), 1e-8)
            mean_gap = float(y_pre.mean(dim=0).norm().item())
            std_gap = float((y_pre.std(dim=0, unbiased=False) - target_rms).norm().item())
            raw_push = (mean_gap + 0.5 * std_gap) / sc_ref
            if not self.emp_push_res_init:
                self.emp_push_res_ema = raw_push
                self.emp_push_res_init = True
            else:
                self.emp_push_res_ema = 0.92 * self.emp_push_res_ema + 0.08 * raw_push
            delta_g_max = 0.045 + 0.16 * min(1.5, self.emp_push_res_ema)
            if delta_rel > 1.5 * delta_g_max:
                self.overshoot_steps += 1

        return {"d_loss": dl_v, "g_loss": gl_v, "penalty": pen_v}

    @torch.no_grad()
    def evaluate(self, *, eval_samples: int = 2048, n_z_cond: int = 64) -> tuple[dict[str, Any], dict[str, Any]]:
        eval_z = self.streams.generator("eval", component=f"{self.tag}_eval_z", purpose="latent", device=self.device)
        eval_k = self.streams.generator("eval", component=f"{self.tag}_eval_k", purpose="kernel", device=self.device)
        ref_rng = self.streams.generator("eval", component=f"{self.tag}_eval_ref", purpose="ref", device=self.device)
        was_g = self.G.training
        self.G.eval()
        if self.backbone is not None:
            self.backbone.eval()
        if self.adapter is not None:
            self.adapter.eval()

        try:
            if self.subexp == "ring" and not self.is_conditional:
                z_ev, _ = self.prior.sample(int(eval_samples), generator=eval_z, noise_generator=eval_k)
                fake_ev = self._forward_gen(z_ev, None, in_training_step=False)
                ref_ev = _sample_ring(self.num_modes, int(eval_samples), ref_rng, device=self.device)
                slope_med = exact_critic_slope_median(self.D, ref_ev, fake_ev, max_samples=32)
                ov_frac = float(self.overshoot_steps) / float(max(1, self.measured_steps))
                scored = score_ring_trust(
                    fake_ev,
                    ref_ev,
                    num_modes=self.num_modes,
                    realized_step_overshoot_frac=ov_frac,
                    max_delta_rel=self.max_delta_rel,
                    critic_slope_med=slope_med,
                )
            elif self.subexp == "ring" and self.is_conditional:
                assert self.c_eval is not None
                n_c = int(self.c_eval.shape[0])
                n_z = int(n_z_cond)
                z_all, _ = self.prior.sample(n_c * n_z, generator=eval_z, noise_generator=eval_k)
                c_rep = self.c_eval.unsqueeze(1).expand(n_c, n_z, 2).reshape(n_c * n_z, 2)
                fake_rot = self._forward_gen(z_all, c_rep, in_training_step=False)
                fake_canon = _rotate_2d(fake_rot, c_rep, inverse=True)
                ref_canon = _sample_ring(4, n_c * n_z, ref_rng, device=self.device)
                real_rot_sl = _rotate_2d(_sample_ring(4, min(32, n_c), ref_rng, device=self.device), self.c_eval[: min(32, n_c)])
                slope_med = exact_critic_slope_median(
                    self.D,
                    real_rot_sl,
                    fake_rot.reshape(n_c, n_z, 2)[: min(32, n_c), 0],
                    c_a=self.c_eval[: min(32, n_c)],
                    c_b=self.c_eval[: min(32, n_c)],
                    max_samples=32,
                )
                ov_frac = float(self.overshoot_steps) / float(max(1, self.measured_steps))
                scored = score_ring_trust(
                    fake_canon,
                    ref_canon,
                    num_modes=4,
                    realized_step_overshoot_frac=ov_frac,
                    max_delta_rel=self.max_delta_rel,
                    critic_slope_med=slope_med,
                )
            elif self.kind == "thermal_uncond":
                # Fixed deterministic prior-index & kernel-noise bank so late_mean_ptp measures pure
                # model weight drift/oscillation (0.0000 when frozen) without Monte Carlo eval variance.
                n_th = max(int(eval_samples), 4096) if int(eval_samples) >= 512 else int(eval_samples)
                z_ev = self._fixed_prior_samples(n_th)
                fake_ev = self._forward_gen(z_ev, None, in_training_step=False)
                ref_ev = torch.randn((min(64, n_th), 2), generator=ref_rng, device=self.device) * float(THERMAL_UNCOND_STD)
                slope_med = exact_critic_slope_median(self.D, ref_ev, fake_ev[: ref_ev.shape[0]], max_samples=32)
                mu_ev = fake_ev.detach().cpu().float().mean(dim=0, keepdim=True)  # [1, 2]
                self.eval_mean_history.append(mu_ev)
                hist = torch.stack(self.eval_mean_history[-5:], dim=0)  # [W, 1, 2]
                late_ptp = float((hist.max(dim=0).values - hist.min(dim=0).values).mean().item()) if len(self.eval_mean_history) >= 2 else 0.0
                win = max(1, min(len(self.step_output_jitters), max(1, self.total_steps // 5)))
                late_jitter = float(sum(self.step_output_jitters[-win:]) / win)
                residuals = fake_ev.detach().cpu().float() - mu_ev
                scored = score_thermal_settling(
                    residuals,
                    mu_ev,
                    target_fiber_std=THERMAL_UNCOND_STD,
                    late_mean_ptp=late_ptp,
                    late_step_output_jitter_rms=late_jitter,
                    critic_slope_med=slope_med,
                )
            else:
                # thermal_cond: y = 0.75*(c @ A) + sqrt(1 - 0.75^2)*eps (marginal P(y) = N(0, I_2))
                assert self.c_eval is not None
                n_c = int(self.c_eval.shape[0])
                n_z = max(int(n_z_cond), 256) if int(n_z_cond) >= 32 else int(n_z_cond)
                z_all = self._fixed_prior_samples(n_c * n_z)
                c_rep = self.c_eval.unsqueeze(1).expand(n_c, n_z, 2).reshape(n_c * n_z, 2)
                fake_all = self._forward_gen(z_all, c_rep, in_training_step=False).reshape(n_c, n_z, 2)
                real_sl = float(THERMAL_COND_RHO) * (self.c_eval @ self.thermal_a) + torch.randn((n_c, 2), generator=ref_rng, device=self.device) * float(THERMAL_COND_FIBER_STD)
                slope_med = exact_critic_slope_median(
                    self.D, real_sl, fake_all[:, 0, :], c_a=self.c_eval, c_b=self.c_eval, max_samples=32
                )
                f_cpu = fake_all.detach().cpu().float()
                true_mu = (float(THERMAL_COND_RHO) * (self.c_eval @ self.thermal_a)).detach().cpu().float()  # [n_c, 2]
                pred_mu = f_cpu.mean(dim=1)  # [n_c, 2]
                self.eval_mean_history.append(pred_mu)
                hist = torch.stack(self.eval_mean_history[-5:], dim=0)  # [W, n_c, 2]
                late_ptp = float((hist.max(dim=0).values - hist.min(dim=0).values).mean().item()) if len(self.eval_mean_history) >= 2 else 0.0
                win = max(1, min(len(self.step_output_jitters), max(1, self.total_steps // 5)))
                late_jitter = float(sum(self.step_output_jitters[-win:]) / win)
                residuals = (f_cpu - pred_mu.unsqueeze(1)).reshape(-1, 2)
                scored = score_thermal_settling(
                    residuals,
                    pred_mu - true_mu,
                    target_fiber_std=THERMAL_COND_FIBER_STD,
                    late_mean_ptp=late_ptp,
                    late_step_output_jitter_rms=late_jitter,
                    critic_slope_med=slope_med,
                )
        finally:
            self.G.train(was_g)
            if self.backbone is not None:
                self.backbone.train(was_g)
            if self.adapter is not None:
                self.adapter.train(was_g)

        telem = collect_mechanism_telemetry(
            self.opt_g,
            self.opt_d,
            t1c_monitor=self.t1c_monitor,
            extra={
                "subexp": self.subexp,
                "kind": self.kind,
                "has_cont_cond": self.is_conditional,
                "ablate_secant": self.ablate_secant,
                "stiff_gamma": STIFF_GAMMA if self.subexp == "ring" else 1.0,
                "probe_cache_ever_populated": bool(self.probe_cache_ever_populated),
                "probes_consumed_total": int(self.probes_consumed_total),
                "min_ema_func_gain": float(self.min_ema_func_gain),
                "min_thermal_scale": float(self.min_thermal_scale),
                "t1c_thermal_initialized": bool(getattr(self.opt_d.record, "t1c_thermal_initialized", False)),
                "emp_push_res_ema": float(self.emp_push_res_ema),
                "realized_step_overshoot_frac": float(self.overshoot_steps) / float(max(1, self.measured_steps)),
                "max_delta_rel": float(self.max_delta_rel),
                "critic_slope_med": float(slope_med),
            },
        )
        return scored, telem

    def state_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "arm_id": self.arm_id,
            "completed_steps": self.completed_steps,
            "probes_consumed_total": self.probes_consumed_total,
            "probe_cache_ever_populated": self.probe_cache_ever_populated,
            "min_ema_func_gain": self.min_ema_func_gain,
            "min_thermal_scale": self.min_thermal_scale,
            "overshoot_steps": self.overshoot_steps,
            "measured_steps": self.measured_steps,
            "max_delta_rel": self.max_delta_rel,
            "emp_push_res_ema": self.emp_push_res_ema,
            "emp_push_res_init": self.emp_push_res_init,
            "step_output_jitters": self.step_output_jitters,
            "eval_mean_history": self.eval_mean_history,
            "streams": self.streams.state_dict(),
        }
        if self.trainer is not None:
            base["trainer"] = self.trainer.state_dict()
        else:
            assert self.policy is not None
            base.update(
                {
                    "G": self.G.state_dict(),
                    "D": self.D.state_dict(),
                    "prior": self.prior.state_dict(),
                    "opt_g": self.opt_g.state_dict(),
                    "opt_d": self.opt_d.state_dict(),
                    "policy": self.policy.state_dict(),
                    "loss_t1c": self.loss_fn.t1c.state_dict() if hasattr(self.loss_fn, "t1c") else None,
                    "loss_t1c_ell_py": (
                        bool(getattr(self.loss_fn.t1c, "_ell_init_py", False))
                        if hasattr(self.loss_fn, "t1c")
                        else False
                    ),
                    **self.recipe.prior_regularizer_checkpoint(self.prior_reg),
                }
            )
            if self.backbone is not None and self.kind == "hook_only":
                base["backbone"] = self.backbone.state_dict()
        return deepcopy(base)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.completed_steps = int(state["completed_steps"])
        self.probes_consumed_total = int(state["probes_consumed_total"])
        self.probe_cache_ever_populated = bool(state["probe_cache_ever_populated"])
        self.min_ema_func_gain = float(state["min_ema_func_gain"])
        self.min_thermal_scale = float(state["min_thermal_scale"])
        self.overshoot_steps = int(state["overshoot_steps"])
        self.measured_steps = int(state["measured_steps"])
        self.max_delta_rel = float(state["max_delta_rel"])
        self.emp_push_res_ema = float(state["emp_push_res_ema"])
        self.emp_push_res_init = bool(state["emp_push_res_init"])
        self.step_output_jitters = list(state["step_output_jitters"])
        self.eval_mean_history = [t.clone() for t in state["eval_mean_history"]]
        self.streams.load_state_dict(state["streams"])
        if self.trainer is not None:
            self.trainer.load_state_dict(state["trainer"])
        else:
            assert self.policy is not None
            self.G.load_state_dict(state["G"])
            self.D.load_state_dict(state["D"])
            self.prior.load_state_dict(state["prior"])
            self.opt_g.load_state_dict(state["opt_g"])
            self.opt_d.load_state_dict(state["opt_d"])
            self.policy.load_state_dict(state["policy"])
            if hasattr(self.loss_fn, "t1c") and state.get("loss_t1c") is not None:
                self.loss_fn.t1c.load_state_dict(state["loss_t1c"])
                self.loss_fn.t1c._ell_init_py = bool(state.get("loss_t1c_ell_py", False))
            self.recipe.restore_prior_regularizer(self.prior_reg, state.get("prior_regularizer"))
            if self.backbone is not None and self.kind == "hook_only" and "backbone" in state:
                self.backbone.load_state_dict(state["backbone"])
        if self.ablate_secant:
            self.opt_d.record._enable_secant_probe = False

    def comparable_tensors(self) -> dict[str, torch.Tensor]:
        g_p = next(p for p in self.G.parameters() if p.requires_grad)
        d_p = next(p for p in self.D.parameters() if p.requires_grad)
        return {
            "g_first": g_p,
            "d_first": d_p,
            "prior_z": self.prior.z,
            "ema_func_gain": torch.tensor([float(getattr(self.opt_g, "_ema_func_gain", 1.0))]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    device: str = "cpu",
    seed: int = PROTOCOL_SEED,
    smoke: bool = False,
    recipe_name: str = "unified_v20",
    arms: Sequence[str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Exp 5 (secant trust band & thermal cooling bypass) and return receipt."""
    _ = out_dir
    t0 = time.perf_counter()
    dev = resolve_device(device)
    selected = list(ARM_SPECS.keys()) if not arms else [a for a in arms if a in ARM_SPECS]
    if not selected:
        raise ValueError(f"no valid Exp 5 arms in {arms!r}; valid={list(ARM_SPECS)}")

    total_steps = 16 if smoke else 1200
    num_obs = 4 if smoke else 24
    min_stable = 2 if smoke else 5
    eval_samples = 128 if smoke else 2048
    n_z_cond = 8 if smoke else 64
    sched = set(eval_schedule(total_steps, num_obs))

    with deterministic_scope(seed=seed, device=dev):
        scorer_ctrl = exp5_scorer_controls(seed=seed)
        if not scorer_ctrl["all_matched"]:
            raise RuntimeError(f"Exp 5 scorer controls failed: {scorer_ctrl}")

        arm_results: dict[str, Any] = {}
        cohort_info: dict[str, Any] | None = None

        for arm_id in selected:
            ts = time.perf_counter()
            fix = Exp5ArmFixture(arm_id, device=dev, seed=seed, total_steps=total_steps, recipe_name=recipe_name)
            if cohort_info is None:
                cohort_info = runtime_cohort(dev, fix.recipe)
            thresholds = THRESHOLDS_RING if fix.subexp == "ring" else THRESHOLDS_THERMAL
            observations: list[dict[str, Any]] = []
            last_telem: dict[str, Any] = {}
            for step_idx in range(1, total_steps + 1):
                fix.step()
                if step_idx in sched:
                    scored, telem = fix.evaluate(eval_samples=eval_samples, n_z_cond=n_z_cond)
                    last_telem = telem
                    observations.append(
                        {
                            "step": step_idx,
                            "metrics": scored["metrics"],
                            "telemetry": telem,
                        }
                    )
                    if fix.subexp == "ring":
                        log_line(
                            f"[exp5] arm={arm_id} step={step_idx}/{total_steps} "
                            f"modes={int(scored['metrics']['modes_covered'])}/{fix.num_modes} "
                            f"hq={scored['metrics']['hq_fraction']:.3f} "
                            f"ov={scored['metrics']['realized_step_overshoot_frac']:.3f} "
                            f"fg={telem['ema_func_gain']:.3f} probes={telem['probes_consumed_total']}"
                        )
                    else:
                        log_line(
                            f"[exp5] arm={arm_id} step={step_idx}/{total_steps} "
                            f"merr={scored['metrics']['mean_err']:.4f} "
                            f"cerr={scored['metrics']['cov_err']:.3f} "
                            f"ptp={scored['metrics']['late_mean_ptp']:.4f} "
                            f"jit={scored['metrics']['late_step_output_jitter_rms']:.4f} "
                            f"therm={telem['thermal_scale']:.4f}"
                        )
            fix.t1c_monitor.close()
            grade = grade_sustained_observations(
                observations, thresholds, min_stable_checks=min_stable, total_steps=total_steps
            )
            prec_receipt = (
                fix.precision.receipt()
                if fix.precision is not None
                else {
                    "requested_training_precision": str(fix.recipe.training_precision),
                    "effective_precision": cohort_info["effective_precision_cohort"],
                    "trainer_owner": "particlegan.GANTrainer",
                }
            )
            arm_results[arm_id] = {
                "subexp": fix.subexp,
                "role": fix.spec["role"],
                "is_diagnostic_cohort": bool(fix.ablate_secant or fix.spec["role"] == "diagnostic"),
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
                "precision": prec_receipt,
                "elapsed_seconds": round(time.perf_counter() - ts, 3),
            }

    prim_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "primary"}
    ctrl_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] in ("positive_control", "control")}
    diag_out = {k: v["outcome"] for k, v in arm_results.items() if v["role"] == "diagnostic"}

    def _suite_verdict(ctrl_keys: Sequence[str], prim_keys: Sequence[str], *, require_ablation_fail: bool = False) -> str:
        s_prim = {k: arm_results[k]["outcome"] for k in prim_keys if k in arm_results}
        if not s_prim:
            return "SKIPPED"
        s_ctrl = {k: arm_results[k]["outcome"] for k in ctrl_keys if k in arm_results}
        if s_ctrl and not all(o == OUTCOME_PASS for o in s_ctrl.values()):
            return "INCONCLUSIVE_CONTROL_FAIL"
        if require_ablation_fail and "5_ablation_no_secant" in arm_results:
            if arm_results["5_ablation_no_secant"]["outcome"] != OUTCOME_FAIL:
                return "INCONCLUSIVE_CONTROL_FAIL"
        if any(o == OUTCOME_FAIL for o in s_prim.values()):
            return "CONFIRMED_FAIL"
        return "FALSIFIED"

    sub_verdicts = {
        "5A_cond": _suite_verdict(["5_ctrl_uncond"], ["5A_cond1arg", "5A_cond2arg"], require_ablation_fail=True),
        "5B_hook": _suite_verdict(["5B_wrapped"], ["5B_hook"], require_ablation_fail=True),
        "5A_thermal": _suite_verdict(["5A_thermal_ctrl"], ["5A_thermal"]),
    }

    if smoke:
        v_status = "SMOKE_OK"
        v_summary = f"smoke complete ({len(arm_results)} arms); STIFF_GAMMA={STIFF_GAMMA}"
    else:
        active_subs = [v for v in sub_verdicts.values() if v != "SKIPPED"]
        if any(v == "CONFIRMED_FAIL" for v in active_subs):
            v_status = "CONFIRMED_FAIL"
        elif any(v == "INCONCLUSIVE_CONTROL_FAIL" for v in active_subs):
            v_status = "INCONCLUSIVE_CONTROL_FAIL"
        elif active_subs and all(v == "FALSIFIED" for v in active_subs):
            v_status = "FALSIFIED"
        else:
            v_status = "SMOKE_OK"
        v_summary = f"sub={sub_verdicts}; primary={prim_out}; controls={ctrl_out}; ablation={diag_out}"

    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": TITLE,
        "laws": LAWS,
        "seed": int(seed),
        "smoke": bool(smoke),
        "recipe_name": str(recipe_name),
        "prelocked_stiff_gamma": STIFF_GAMMA,
        "cohort": cohort_info or runtime_cohort(dev),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "scorer_controls": scorer_ctrl,
        "arms": arm_results,
        "verdict": {
            "status": v_status,
            "summary": v_summary,
            "sub_verdicts": sub_verdicts,
            "primary_outcomes": prim_out,
            "control_outcomes": ctrl_out,
            "diagnostic_outcomes": diag_out,
        },
    }
