"""Public-API capability-gap toy experiments closing all 0-isolated blind spots.

Three simple, fast, strictly public-API (``GANTrainer`` / ``Recipe`` /
``UpdatePolicy`` / ``GANLoss``), problem-only dynamical probes closing the three
problem-side capability blind spots surfaced by ``configs/forge/capabilities.json``:

1. ``cap_curved_normal_dissipation`` (isolates ``sustain_manifold_normal_dissipation``,
   Law 2.2 / ``potential-force``):
   Paired two-arm curved codimension-1 circle probe (``M = S^1_R``, ``R = 1.5``,
   where ``ker(Sigma_Y) = {0}`` so global covariance nullspace projectors receive
   zero signal):
   - Live arm: unmodified ``GANTrainer`` with smooth SiLU generator and
     ``CurvedNormalSiLUCritic`` gating non-canceling radial RMS, 4-quadrant
     harmonic peak-to-peak oscillation, angular coverage, and whitened slope
     non-collapse floor / upper cap / logit gauge bounds (blocking dead-critic
     bypasses).
   - Paired equilibrium normal-bundle arm: executes the recipe's public critic
     optimizer, adversarial loss, and critic penalty on exact equilibrium pairs
     ``x_r, x_f ~ S^1_R`` starting from the exact curved normal-bundle mode
     ``D_a(x) = a(||x||^2 - R^2)`` (identically zero on ``S^1_R``, sub-threshold
     whitened normal slope ``s_data ||grad_x D_a|| = 0.25 < 1``), gating
     ``eq_normal_grad_decay <= 0.65`` so neither parallel direct data-space OT
     nor ``mu_D = 0`` upper caps nor ``ker(Sigma_Y)`` projectors can bypass
     pointwise equilibrium normal-bundle dissipation.

2. ``cap_temporal_shock_and_cold_wakeup`` (isolates
   ``filter_nonstationary_shocks_and_cold_wakeups``, Law 4.2 / ``temporal-filtering``):
   Explicitly scoped non-stationary paired two-arm ``GANTrainer`` probe (strictly
   outside stationary screening views, using 100% problem-side output-distribution
   metrics):
   - Arm A (Abrupt 1000x scale shock): 2D 4-corner Gaussian at scale ``s_1 = 10.0``
     for steps 1..400, shifting abruptly at step 401 to scale ``s_2 = 0.01`` for
     steps 401..1000, gating full post-shock 4-mode recovery, high-quality
     fraction, and variance ratio at the post-shock scale.
   - Arm B (Late sparse cold-coordinate wakeup): 2D target whose second coordinate
     ``x_2`` stays identically zero during steps 1..400 (well past early warmup)
     before activating symmetrically into 4 corners at step 401, gating both
     post-wakeup 4-mode fidelity and bounded immediate post-wakeup output RMS
     excursion over steps 401..425.

3. ``cap_pure_adversarial_rotation`` (isolates ``contract_pure_adversarial_rotation``,
   Law 4.3 / ``symplectic-game``):
   Paired two-arm rotational minimax probe:
   - Live arm: unmodified ``GANTrainer`` on a 2D tight Gaussian ``N(0, 0.25^2 I_2)``
     with an off-origin shifted MLP generator verifying bounded end-to-end
     convergence and logit gauge stability.
   - Paired pure-adversarial symplectic arm: canonical zero-OT 2D Dirac-Gaussian
     bilinear minimax game (``x_r ~ N(0, 0.25^2 I_2)``, ``x_f = 0.25 eps + theta``,
     ``D(x) = psi^T x``) driven strictly by the recipe's public ``make_optimizers``,
     pure adversarial ``GANLoss(recipe.loss)``, ``make_critic_penalty``, and
     ``UpdatePolicy`` (strictly zero direct data-space transport bypass), gating
     terminal phase-space radius contraction, tail orbit peak-to-peak decay, and
     final generator equilibrium error.

All fixtures follow ``reports/toy_audit/api_contract/README.md``: protocol seed 0,
``particlegan.init.deterministic_orthogonal_``, isolated checkpointed RNG streams,
zero host-side training repairs, oracle + destructive scorer controls, fresh-process
exact continuation, and actual-training ``goal.gif`` views.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import numpy as np
import torch
from torch import nn

from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    GANTrainer,
    InputNoise,
    MoGParticlePrior,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
)
from particlegan.gan_loss import GANLoss
from particlegan.optim.constraint_geometry import constraint_geometry_backward

from .api_aligned_laws_123 import (
    _public_circle_normal_critic_observables,
    _public_critic_observables,
)
from .api_four_laws_123 import SmoothSiLUGenerator
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "capability-probes-v1"

TASKS: tuple[str, ...] = (
    "cap_curved_normal_dissipation",
    "cap_temporal_shock_and_cold_wakeup",
    "cap_pure_adversarial_rotation",
)

_NO_EMA_FORMULATIONS = frozenset({
    "bispf",
    "empf",
    "rhbi",
    "t1_coupling",
    "t2_secant",
    "rgdt",
    "t4_nash",
    "t4_nash_v3",
    "unified",
    "unified_v4",
    "unified_v11",
    "unified_v15",
    "r4_autograd_critic",
    "cond_fiber",
    "axiom",
    "axiom_v7",
    "wfr_core",
    "minimal",
})

_EXACT_CEILING_METRICS = frozenset({
    "finite_fraction",
    "shock_modes",
    "wakeup_modes",
})

# ---------------------------------------------------------------------------
# Frozen Geometry Constants
# ---------------------------------------------------------------------------

_CIRCLE_RADIUS: float = 1.5
# Target whitened normal slope s_data * ||grad_x D_a|| = 0.25 (< 1.0 cap threshold)
# on S^1_R where s_data = R / sqrt(2) and ||grad_x D_a|| = 2 * |a| * R.
_CIRCLE_EQ_INIT_SLOPE: float = 0.25
_CIRCLE_EQ_INIT_A: float = _CIRCLE_EQ_INIT_SLOPE / (math.sqrt(2.0) * _CIRCLE_RADIUS * _CIRCLE_RADIUS)

_SHOCK_PHASE_STEP: int = 401
_SHOCK_SCALE_PRE: float = 10.0
_SHOCK_SCALE_POST: float = 0.01
_SHOCK_UNIT_CORNERS: tuple[tuple[float, float], ...] = (
    (-1.5, -1.5),
    (-1.5, 1.5),
    (1.5, -1.5),
    (1.5, 1.5),
)
_SHOCK_UNIT_SIGMA: float = 0.08
_WAKEUP_WINDOW_STEPS: int = 25
_WAKEUP_TARGET_RMS: float = math.sqrt(1.5 * 1.5 + _SHOCK_UNIT_SIGMA * _SHOCK_UNIT_SIGMA)

_ROT_SIGMA: float = 0.25
_ROT_LIVE_OFFSET: tuple[float, float] = (1.5, 0.0)
_ROT_INIT_THETA: tuple[float, float] = (1.0, -0.5)
_ROT_INIT_PSI: tuple[float, float] = (0.5, 1.0)
_ROT_INIT_RADIUS: float = math.sqrt(
    _ROT_INIT_THETA[0] ** 2 + _ROT_INIT_THETA[1] ** 2
    + _ROT_INIT_PSI[0] ** 2 + _ROT_INIT_PSI[1] ** 2
)


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_capability_probes:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Frozen Task Specifications & Strictly Problem-Only Numerical Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "cap_curved_normal_dissipation": [
        ["finite_fraction", "==", 1.0],
        ["normal_rms_tail", "<=", 0.08],
        ["normal_harmonic_ptp", "<=", 0.14],
        ["manifold_coverage", ">=", 0.9375],
        ["critic_whitened_slope_med", ">=", 0.005],
        ["critic_whitened_slope_p99", "<=", 12.0],
        ["critic_logit_gauge_abs", "<=", 1.5],
        ["eq_normal_grad_decay", "<=", 0.65],
    ],
    "cap_temporal_shock_and_cold_wakeup": [
        ["finite_fraction", "==", 1.0],
        ["shock_modes", "==", 4],
        ["shock_hq", ">=", 0.85],
        ["shock_var_ratio_err", "<=", 0.30],
        ["wakeup_modes", "==", 4],
        ["wakeup_hq", ">=", 0.85],
        ["wakeup_excursion_ratio", "<=", 3.5],
    ],
    "cap_pure_adversarial_rotation": [
        ["finite_fraction", "==", 1.0],
        ["live_mean_err", "<=", 0.15],
        ["live_std_ratio_err", "<=", 0.30],
        ["critic_logit_gauge_abs", "<=", 1.5],
        ["rot_radius_ratio", "<=", 0.45],
        ["rot_tail_ptp", "<=", 0.15],
        ["rot_final_theta_err", "<=", 0.35],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "cap_curved_normal_dissipation": {
        "task_id": "cap_curved_normal_dissipation",
        "case_id": "cap_curved_normal_dissipation",
        "kind": "cap_curved_normal_dissipation",
        "law": "law2_dissip",
        "capability": "sustain_manifold_normal_dissipation",
        "title": "Capability Probe: Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)",
        "goal": (
            "Sustain genuine equilibrium normal-bundle critic dissipation on the curved "
            "codimension-1 circle S^1_R (R=1.5, ker(Sigma_Y)={0}) without direct-OT or "
            "dead-critic bypasses (eq_normal_grad_decay <= 0.65, critic_whitened_slope_med >= 0.005, "
            "normal_rms_tail <= 0.08, normal_harmonic_ptp <= 0.14, manifold_coverage >= 0.9375)."
        ),
        "target": (
            "Zero-thickness curved 2D circle S^1_R (R=1.5) paired with an exact equilibrium "
            "radial normal-bundle critic perturbation D_a(x) = a(||x||^2 - R^2) initialized at "
            "sub-threshold whitened normal slope 0.25 < 1."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "public_trainer_with_equilibrium_critic_arm",
        "resources": {"num_particles": 128, "z_dim": 2, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {"family": "smooth_silu_curved_normal", "hidden": 64, "layers": 2, "dim": 2, "radius": 1.5},
        "steps": 1000,
        "eval_samples": 1024,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_temporal_shock_and_cold_wakeup": {
        "task_id": "cap_temporal_shock_and_cold_wakeup",
        "case_id": "cap_temporal_shock_and_cold_wakeup",
        "kind": "cap_temporal_shock_and_cold_wakeup",
        "law": "law4_cond",
        "capability": "filter_nonstationary_shocks_and_cold_wakeups",
        "title": "Capability Probe: Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup",
        "goal": (
            "Recover distribution fidelity rapidly after an abrupt 1000x mid-run coordinate "
            "scale shock (10.0 -> 0.01 at step 401) and bound output overshoot during a late "
            "sparse cold-coordinate wakeup (x_2 silent for 400 steps then active at step 401)."
        ),
        "target": (
            "Paired non-stationary 2D toys: Arm A 4-corner Gaussian jumping from scale 10.0 to "
            "0.01 at step 401; Arm B 2-to-4 corner Gaussian whose second coordinate stays zero "
            "through step 400 before activating symmetrically at step 401."
        ),
        "execution_path": "public_trainer",
        "nonstationary_scope": "explicit_temporal_filtering_probe",
        "shift_step": _SHOCK_PHASE_STEP,
        "resources": {"num_particles": 128, "z_dim": 2, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {"family": "paired_nonstationary_mlp", "hidden": 64, "layers": 2, "dim": 2, "fourier": 0},
        "steps": 1000,
        "eval_samples": 1024,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "cap_pure_adversarial_rotation": {
        "task_id": "cap_pure_adversarial_rotation",
        "case_id": "cap_pure_adversarial_rotation",
        "kind": "cap_pure_adversarial_rotation",
        "law": "law4_game",
        "capability": "contract_pure_adversarial_rotation",
        "title": "Capability Probe: Pure Adversarial Symplectic Rotational Contraction (Zero-OT)",
        "goal": (
            "Contract a canonical 2D pure-adversarial symplectic rotational game without "
            "direct data-space transport crutches (rot_radius_ratio <= 0.45, rot_tail_ptp <= 0.15, "
            "rot_final_theta_err <= 0.35) alongside live 2D Gaussian equilibrium convergence."
        ),
        "target": (
            "2D tight Gaussian N(0, 0.25^2 I_2) live equilibrium paired with the zero-OT "
            "2D bilinear Dirac-Gaussian rotational minimax game initialized at "
            "theta_0=(1.0,-0.5), psi_0=(0.5,1.0)."
        ),
        "execution_path": "public_trainer",
        "paired_arm_scope": "public_trainer_with_pure_adversarial_arm",
        "resources": {"num_particles": 128, "z_dim": 2, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {"family": "shifted_mlp_plus_bilinear_dirac", "hidden": 64, "layers": 2, "dim": 2},
        "steps": 800,
        "eval_samples": 1024,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
}

HOST_DEFINITIONS = SPECS


def list_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for tid in TASKS:
        spec = SPECS[tid]
        cases.append({
            "id": tid,
            "title": spec["title"],
            "goal": spec["goal"],
            "kind": spec["view_kind"],
            "scope": (
                f"Public-API capability-gap probe ({spec['capability']} / {spec['law']}; "
                f"{spec['execution_path']})."
            ),
            "legacy_ids": [f"capability-{spec['capability']}"],
            "default_steps": int(spec["steps"]),
            "batch_size": int(spec["resources"]["batch_size"]),
            "eval_samples": int(spec["eval_samples"]),
            "evaluation_observations": int(spec["observations"]),
            "terminal_observations": int(spec["minimum_stable_checks"]),
            "thresholds": deepcopy(THRESHOLDS[tid]),
            "sampling": spec["sampling_law"],
            "default_recipe": "axiom",
            "protocol_seed": DEFAULT_SEED,
            "checkpoint_required": True,
            "checkpoint_capabilities": {"exact_continuation": True},
        })
    return cases


# ---------------------------------------------------------------------------
# Target Samplers (Isolated Generator Streams Only)
# ---------------------------------------------------------------------------

def sample_circle_target(n: int, rng: torch.Generator, *, radius: float = _CIRCLE_RADIUS) -> torch.Tensor:
    theta = torch.rand((int(n),), generator=rng) * (2.0 * math.pi)
    return torch.stack((float(radius) * theta.cos(), float(radius) * theta.sin()), dim=1)


def sample_shock_corners(n: int, rng: torch.Generator, *, scale: float) -> torch.Tensor:
    centers = torch.tensor(_SHOCK_UNIT_CORNERS, dtype=torch.float32) * float(scale)
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    sigma = _SHOCK_UNIT_SIGMA * float(scale)
    return centers[idx] + sigma * torch.randn((int(n), 2), generator=rng)


def sample_cold_wakeup_target(n: int, rng: torch.Generator, *, active_second_coord: bool) -> torch.Tensor:
    if not active_second_coord:
        x1_sign = torch.where(torch.rand((int(n),), generator=rng) < 0.5, -1.5, 1.5)
        x1 = x1_sign + _SHOCK_UNIT_SIGMA * torch.randn((int(n),), generator=rng)
        x2 = torch.zeros((int(n),), dtype=torch.float32)
        return torch.stack((x1, x2), dim=1)
    centers = torch.tensor(_SHOCK_UNIT_CORNERS, dtype=torch.float32)
    idx = torch.randint(0, 4, (int(n),), generator=rng)
    return centers[idx] + _SHOCK_UNIT_SIGMA * torch.randn((int(n), 2), generator=rng)


def sample_rot_gaussian(n: int, rng: torch.Generator) -> torch.Tensor:
    return _ROT_SIGMA * torch.randn((int(n), 2), generator=rng)


# ---------------------------------------------------------------------------
# Task-Owned Architectures
# ---------------------------------------------------------------------------

class CurvedNormalSiLUCritic(nn.Module):
    """Smooth SiLU critic with an explicit quadratic radial channel ``(||x||^2 - R^2)``."""

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 64,
        n_hidden: int = 2,
        radius: float = _CIRCLE_RADIUS,
    ) -> None:
        super().__init__()
        self.radius = float(radius)
        layers: list[nn.Module] = [nn.Linear(int(in_dim), int(hidden_dim)), nn.SiLU()]
        for _ in range(max(0, int(n_hidden) - 1)):
            layers.extend([nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU()])
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(int(hidden_dim), 1)
        self.radial_head = nn.Linear(1, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rad = x.pow(2).sum(dim=-1, keepdim=True) - (self.radius * self.radius)
        return (self.head(self.backbone(x)) + self.radial_head(rad)).squeeze(-1)


class ShiftedMLPGenerator(nn.Module):
    """Standard 2D MLP generator shifted by a fixed task-owned off-origin offset."""

    def __init__(
        self,
        z_dim: int = 2,
        hidden_dim: int = 64,
        n_hidden: int = 2,
        out_dim: int = 2,
        offset: tuple[float, float] = _ROT_LIVE_OFFSET,
    ) -> None:
        super().__init__()
        self.net = SimpleMLPGenerator(z_dim=z_dim, hidden_dim=hidden_dim, n_hidden=n_hidden, out_dim=out_dim)
        self.register_buffer("offset", torch.tensor(offset, dtype=torch.float32).view(1, int(out_dim)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z) + self.offset


class DiracShiftGenerator(nn.Module):
    """Canonical 2D Dirac-Gaussian shift generator ``x_f = sigma * eps + theta`` for pure rotation."""

    def __init__(
        self,
        init_theta: tuple[float, float] = _ROT_INIT_THETA,
        sigma: float = _ROT_SIGMA,
    ) -> None:
        super().__init__()
        self.sigma = float(sigma)
        # Standard 2x2 Linear weight whose first column encodes theta in R^2 so all matrix optimizers apply cleanly.
        self.shift = nn.Linear(2, 2, bias=False)
        self.register_buffer("_basis", torch.tensor([[1.0, 0.0]], dtype=torch.float32))
        self.reset_to_theta(init_theta)

    def reset_to_theta(self, theta: tuple[float, float]) -> None:
        with torch.no_grad():
            self.shift.weight.zero_()
            self.shift.weight[0, 0] = float(theta[0])
            self.shift.weight[1, 0] = float(theta[1])

    def theta_vec(self) -> torch.Tensor:
        return self.shift(self._basis).squeeze(0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        theta = self.theta_vec().unsqueeze(0)
        # z is drawn from an isolated unit-Gaussian stream scaled to target sigma.
        return self.sigma * z[:, :2] + theta


class BilinearLinearCritic(nn.Module):
    """Canonical linear critic ``D(x) = psi^T x`` for the 2D symplectic Dirac-Gaussian game."""

    def __init__(self, init_psi: tuple[float, float] = _ROT_INIT_PSI) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 1, bias=False)
        self.reset_to_psi(init_psi)

    def reset_to_psi(self, psi: tuple[float, float]) -> None:
        with torch.no_grad():
            self.proj.weight[0, 0] = float(psi[0])
            self.proj.weight[0, 1] = float(psi[1])

    def psi_vec(self) -> torch.Tensor:
        return self.proj.weight.squeeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Signed-Margin Scoring Helpers (Fail-Closed on NaN / Inf)
# ---------------------------------------------------------------------------

def _is_exact_guard(name: str, op: str, bound: float) -> bool:
    return op == "==" or (op == ">=" and bound == 1.0 and name in _EXACT_CEILING_METRICS)


def _finalize_observation(
    task_id: str,
    raw_metrics: dict[str, Any],
    views: list[dict[str, Any]],
) -> dict[str, Any]:
    thresholds = THRESHOLDS[task_id]
    metrics: dict[str, float] = {}
    for k, v in raw_metrics.items():
        if v is None or isinstance(v, bool):
            metrics[k] = float("nan")
        else:
            metrics[k] = float(v)

    margins: dict[str, float] = {}
    continuous_margins: list[float] = []
    failed: list[str] = []

    for name, op, bound in thresholds:
        b = float(bound)
        scale = max(abs(b), 1e-6) if b != 0.0 else 1.0
        val = metrics.get(name, float("nan"))
        if not math.isfinite(val):
            margin = -10.0
            ok = False
            metrics[name] = (b + 10.0 * scale) if op == "<=" else (b - 10.0 * scale)
        else:
            if op == ">=":
                ok = val >= b
                margin = (val - b) / scale
            elif op == "<=":
                ok = val <= b
                margin = (b - val) / scale
            elif op == "==":
                ok = val == b
                margin = 0.0 if ok else -abs(val - b) / scale
            else:
                ok = False
                margin = -10.0
        if not math.isfinite(margin):
            margin = -10.0
            ok = False
        margins[name] = float(margin)
        if not _is_exact_guard(str(name), str(op), b):
            continuous_margins.append(float(margin))
        if not ok:
            failed.append(f"{name} {op} {bound}")

    for k, v in list(metrics.items()):
        if not math.isfinite(v):
            metrics[k] = 0.0

    worst_all = min(margins.values()) if margins else -10.0
    min_margin = float(worst_all) if worst_all < 0.0 else (
        float(min(continuous_margins)) if continuous_margins else float(worst_all)
    )
    metrics["min_margin"] = min_margin
    return {
        "metrics": metrics,
        "margins": margins,
        "min_margin": min_margin,
        "passed": len(failed) == 0,
        "failed_bounds": sorted(set(failed)),
        "views": views,
    }


def _fallback_scatter(title: str, target: torch.Tensor, lim: float = 3.0) -> list[dict[str, Any]]:
    return [{
        "kind": "scatter",
        "title": title,
        "target": target[:512].detach().cpu(),
        "samples": torch.zeros((4, 2), dtype=torch.float32),
        "xlim": [-lim, lim],
        "ylim": [-lim, lim],
        "aspect": "equal",
        "caption": "Nonfinite output fallback.",
    }]


# ---------------------------------------------------------------------------
# Problem-Only Scorers (All 3 Capability Probes)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_cap_curved_normal_dissipation(
    samples: torch.Tensor,
    *,
    quadrant_history: list[list[float]] | None = None,
    critic_obs: dict[str, float] | None = None,
    eq_normal_grad_decay: float = 1.0,
    eq_normal_history: list[float] | None = None,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "cap_curved_normal_dissipation"
    pts = samples.detach().cpu().float()
    ref = (
        sample_circle_target(1024, torch.Generator().manual_seed(72001))
        if reference is None
        else reference.detach().cpu().float()
    )
    c_obs = critic_obs or {
        "critic_whitened_slope_p99": 999.0,
        "critic_whitened_slope_med": 0.0,
        "critic_logit_gauge_abs": 999.0,
        "critic_normal_grad_med": 999.0,
        "critic_normal_grad_p99": 999.0,
    }
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0 or not torch.isfinite(pts).all():
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        return _finalize_observation(
            task_id,
            {
                "finite_fraction": ff,
                "normal_rms_tail": 9.9,
                "normal_harmonic_ptp": 9.9,
                "manifold_coverage": 0.0,
                "critic_whitened_slope_med": 0.0,
                "critic_whitened_slope_p99": 999.0,
                "critic_logit_gauge_abs": 999.0,
                "eq_normal_grad_decay": 9.9,
            },
            _fallback_scatter("Curved S^1_R normal dissipation", ref, lim=2.5),
        )

    r = pts.norm(dim=1)
    dr = r - _CIRCLE_RADIUS
    normal_rms_tail = float(dr.pow(2).mean().sqrt().item())
    angles = torch.atan2(pts[:, 1], pts[:, 0]) % (2.0 * math.pi)
    bins16 = (angles / (2.0 * math.pi / 16.0)).long().clamp(0, 15)
    on_ring = dr.abs() <= 0.15
    counts16 = torch.bincount(bins16[on_ring], minlength=16).float()
    min_bin = max(2.0, float(len(pts)) / (16.0 * 4.0))
    manifold_coverage = float((counts16 >= min_bin).float().mean().item())

    quads = (angles / (0.5 * math.pi)).long().clamp(0, 3)
    cur_quad_means = [
        float(dr[quads == q].mean().item()) if int((quads == q).sum().item()) > 0 else float(dr.mean().item())
        for q in range(4)
    ]
    hist = list(quadrant_history) if quadrant_history else [cur_quad_means]
    tail_hist = hist[-6:]
    ptp_per_q = [max(row[q] for row in tail_hist) - min(row[q] for row in tail_hist) for q in range(4)]
    normal_harmonic_ptp = float(max(ptp_per_q))

    decay_val = float(eq_normal_grad_decay) if math.isfinite(float(eq_normal_grad_decay)) else 9.9
    metrics = {
        "finite_fraction": 1.0,
        "normal_rms_tail": normal_rms_tail,
        "normal_harmonic_ptp": normal_harmonic_ptp,
        "manifold_coverage": manifold_coverage,
        "critic_whitened_slope_med": float(c_obs.get("critic_whitened_slope_med", 0.0)),
        "critic_whitened_slope_p99": float(c_obs.get("critic_whitened_slope_p99", 999.0)),
        "critic_logit_gauge_abs": float(c_obs.get("critic_logit_gauge_abs", 999.0)),
        "eq_normal_grad_decay": decay_val,
        "critic_normal_grad_med": float(c_obs.get("critic_normal_grad_med", 0.0)),
    }

    hist_vals = list(eq_normal_history) if eq_normal_history else [1.0, decay_val]
    if len(hist_vals) < 2:
        hist_vals = [1.0, hist_vals[0]]
    xs = np.linspace(0.0, 1.0, len(hist_vals), dtype=np.float32)
    target_line = np.stack((xs, np.full_like(xs, 0.65)), axis=1)
    sample_line = np.stack((xs, np.clip(np.asarray(hist_vals, dtype=np.float32), 0.0, 2.0)), axis=1)
    views = [
        {
            "kind": "scatter",
            "title": "Arm A: Curved S^1_R (R=1.5) live samples",
            "target": ref[:512],
            "samples": pts[:512].clamp(-2.5, 2.5),
            "xlim": [-2.2, 2.2],
            "ylim": [-2.2, 2.2],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": (
                f"rms={normal_rms_tail:.3f}, ptp={normal_harmonic_ptp:.3f}, "
                f"cov={manifold_coverage:.2f}, slope_med={metrics['critic_whitened_slope_med']:.3f}."
            ),
        },
        {
            "kind": "line",
            "title": "Arm B: Equilibrium normal-mode decay (D_a on S^1_R)",
            "target": target_line,
            "samples": sample_line,
            "xlim": [0.0, 1.0],
            "ylim": [0.0, 1.5],
            "xlabel": "progress",
            "ylabel": "|grad_n D_t| / |grad_n D_0|",
            "caption": f"eq_normal_grad_decay={decay_val:.3f} (gate <= 0.65).",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_cap_temporal_shock_and_cold_wakeup(
    shock_samples: torch.Tensor,
    wakeup_samples: torch.Tensor,
    *,
    active_scale: float = _SHOCK_SCALE_POST,
    wakeup_active: bool = True,
    wakeup_excursion_ratio: float = 1.0,
    shock_ref: torch.Tensor | None = None,
    wakeup_ref: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "cap_temporal_shock_and_cold_wakeup"
    s_cur = float(active_scale)
    pts_a = shock_samples.detach().cpu().float()
    pts_b = wakeup_samples.detach().cpu().float()
    ref_a = (
        sample_shock_corners(1024, torch.Generator().manual_seed(74001), scale=s_cur)
        if shock_ref is None
        else shock_ref.detach().cpu().float()
    )
    ref_b = (
        sample_cold_wakeup_target(1024, torch.Generator().manual_seed(74002), active_second_coord=wakeup_active)
        if wakeup_ref is None
        else wakeup_ref.detach().cpu().float()
    )
    finite_a = bool(pts_a.ndim == 2 and pts_a.shape[1] == 2 and len(pts_a) > 0 and torch.isfinite(pts_a).all())
    finite_b = bool(pts_b.ndim == 2 and pts_b.shape[1] == 2 and len(pts_b) > 0 and torch.isfinite(pts_b).all())
    if not (finite_a and finite_b):
        fa = float(torch.isfinite(pts_a).all(dim=-1).float().mean().item()) if pts_a.ndim == 2 and len(pts_a) else 0.0
        fb = float(torch.isfinite(pts_b).all(dim=-1).float().mean().item()) if pts_b.ndim == 2 and len(pts_b) else 0.0
        return _finalize_observation(
            task_id,
            {
                "finite_fraction": 0.5 * (fa + fb),
                "shock_modes": 0,
                "shock_hq": 0.0,
                "shock_var_ratio_err": 9.9,
                "wakeup_modes": 0,
                "wakeup_hq": 0.0,
                "wakeup_excursion_ratio": 9.9,
            },
            _fallback_scatter("Temporal shock & cold wakeup", ref_b, lim=3.0),
        )

    # Arm A: evaluate in active-scale-normalized coordinates so pre- and post-shock share exact geometry.
    u_a = pts_a / max(s_cur, 1e-12)
    ref_a_unit = ref_a / max(s_cur, 1e-12)
    corners = torch.tensor(_SHOCK_UNIT_CORNERS, dtype=torch.float32)
    d_a = torch.cdist(u_a, corners)
    min_da, idx_a = d_a.min(dim=1)
    hq_a_mask = min_da <= 3.5 * _SHOCK_UNIT_SIGMA
    shock_hq = float(hq_a_mask.float().mean().item())
    cnt_a = torch.bincount(idx_a[hq_a_mask], minlength=4).float()
    min_cnt_a = max(4.0, float(len(u_a)) / 32.0)
    shock_modes = int((cnt_a >= min_cnt_a).sum().item())
    target_var_unit = 2.0 * (1.5 * 1.5 + _SHOCK_UNIT_SIGMA * _SHOCK_UNIT_SIGMA)
    emp_var_a = float(u_a.var(dim=0, unbiased=False).sum().item())
    shock_var_ratio_err = abs(emp_var_a / target_var_unit - 1.0)

    # Arm B: late cold-coordinate wakeup (4 corners once active; before wakeup step, 4-mode gate cleanly reports pre-wakeup).
    d_b = torch.cdist(pts_b, corners)
    min_db, idx_b = d_b.min(dim=1)
    hq_b_mask = min_db <= 3.5 * _SHOCK_UNIT_SIGMA
    wakeup_hq = float(hq_b_mask.float().mean().item())
    cnt_b = torch.bincount(idx_b[hq_b_mask], minlength=4).float()
    min_cnt_b = max(4.0, float(len(pts_b)) / 32.0)
    wakeup_modes = int((cnt_b >= min_cnt_b).sum().item())
    exc_ratio = float(wakeup_excursion_ratio) if math.isfinite(float(wakeup_excursion_ratio)) else 9.9

    metrics = {
        "finite_fraction": 1.0,
        "shock_modes": shock_modes,
        "shock_hq": shock_hq,
        "shock_var_ratio_err": float(shock_var_ratio_err),
        "wakeup_modes": wakeup_modes,
        "wakeup_hq": wakeup_hq,
        "wakeup_excursion_ratio": exc_ratio,
    }
    views = [
        {
            "kind": "scatter",
            "title": f"Arm A: Scale-shock recovery (active scale={s_cur:g})",
            "target": ref_a_unit[:512],
            "samples": u_a[:512].clamp(-3.5, 3.5),
            "xlim": [-3.0, 3.0],
            "ylim": [-3.0, 3.0],
            "aspect": "equal",
            "xlabel": "x1 / s(t)",
            "ylabel": "x2 / s(t)",
            "caption": f"modes={shock_modes}/4, hq={shock_hq:.3f}, var_err={shock_var_ratio_err:.3f}.",
        },
        {
            "kind": "scatter",
            "title": f"Arm B: Cold-coord wakeup ({'active' if wakeup_active else 'cold x2=0'})",
            "target": ref_b[:512],
            "samples": pts_b[:512].clamp(-3.5, 3.5),
            "xlim": [-3.0, 3.0],
            "ylim": [-3.0, 3.0],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2 (cold->active)",
            "caption": f"modes={wakeup_modes}/4, hq={wakeup_hq:.3f}, exc={exc_ratio:.2f}x.",
        },
    ]
    return _finalize_observation(task_id, metrics, views)


@torch.no_grad()
def score_cap_pure_adversarial_rotation(
    live_samples: torch.Tensor,
    *,
    critic_obs: dict[str, float] | None = None,
    rot_history: list[tuple[float, float, float, float]] | None = None,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    task_id = "cap_pure_adversarial_rotation"
    pts = live_samples.detach().cpu().float()
    ref = (
        sample_rot_gaussian(1024, torch.Generator().manual_seed(76001))
        if reference is None
        else reference.detach().cpu().float()
    )
    c_obs = critic_obs or {"critic_logit_gauge_abs": 999.0}
    hist = list(rot_history) if rot_history else [(*_ROT_INIT_THETA, *_ROT_INIT_PSI)]

    finite_pts = bool(pts.ndim == 2 and pts.shape[1] == 2 and len(pts) > 0 and torch.isfinite(pts).all())
    hist_arr = np.asarray(hist, dtype=np.float64)
    finite_hist = bool(hist_arr.ndim == 2 and hist_arr.shape[1] == 4 and np.isfinite(hist_arr).all())
    if not (finite_pts and finite_hist):
        ff = float(torch.isfinite(pts).all(dim=-1).float().mean().item()) if pts.ndim == 2 and len(pts) else 0.0
        if not finite_hist:
            ff = min(ff, 0.0)
        return _finalize_observation(
            task_id,
            {
                "finite_fraction": ff,
                "live_mean_err": 9.9,
                "live_std_ratio_err": 9.9,
                "critic_logit_gauge_abs": 999.0,
                "rot_radius_ratio": 9.9,
                "rot_tail_ptp": 9.9,
                "rot_final_theta_err": 9.9,
            },
            _fallback_scatter("Pure adversarial rotational contraction", ref, lim=2.5),
        )

    live_mean_err = float(pts.mean(dim=0).norm().item())
    live_std = float(pts.std(dim=0, unbiased=False).mean().item())
    live_std_ratio_err = abs(live_std / _ROT_SIGMA - 1.0)

    radii = np.linalg.norm(hist_arr, axis=1)
    norm_radii = radii / max(_ROT_INIT_RADIUS, 1e-8)
    tail_n = max(1, min(len(norm_radii), max(8, len(norm_radii) // 5)))
    tail_r = norm_radii[-tail_n:]
    rot_radius_ratio = float(np.median(tail_r))
    rot_tail_ptp = float(np.max(tail_r) - np.min(tail_r)) if len(tail_r) > 1 else 0.0
    rot_final_theta_err = float(np.linalg.norm(hist_arr[-1, :2]))

    metrics = {
        "finite_fraction": 1.0,
        "live_mean_err": live_mean_err,
        "live_std_ratio_err": float(live_std_ratio_err),
        "critic_logit_gauge_abs": float(c_obs.get("critic_logit_gauge_abs", 999.0)),
        "rot_radius_ratio": rot_radius_ratio,
        "rot_tail_ptp": rot_tail_ptp,
        "rot_final_theta_err": rot_final_theta_err,
    }

    # Phase-plane trajectory (theta_1, psi_1) for the pure-adversarial symplectic arm.
    phase_pts = np.stack((hist_arr[:, 0], hist_arr[:, 2]), axis=1).astype(np.float32)
    if len(phase_pts) < 2:
        phase_pts = np.concatenate((phase_pts, phase_pts), axis=0)
    origin_ref = np.zeros((2, 2), dtype=np.float32)
    views = [
        {
            "kind": "scatter",
            "title": "Arm A: Live 2D N(0, 0.25^2 I) convergence",
            "target": ref[:512],
            "samples": pts[:512].clamp(-2.5, 2.5),
            "xlim": [-2.0, 2.0],
            "ylim": [-2.0, 2.0],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": f"mean_err={live_mean_err:.3f}, std_err={live_std_ratio_err:.3f}.",
        },
        {
            "kind": "line",
            "title": "Arm B: Pure-adversarial phase-space orbit (theta_1, psi_1)",
            "target": origin_ref,
            "samples": np.clip(phase_pts, -2.5, 2.5),
            "xlim": [-1.8, 1.8],
            "ylim": [-1.8, 1.8],
            "xlabel": "theta_1",
            "ylabel": "psi_1",
            "caption": (
                f"r_ratio={rot_radius_ratio:.3f}, ptp={rot_tail_ptp:.3f}, "
                f"theta_err={rot_final_theta_err:.3f}."
            ),
        },
    ]
    return _finalize_observation(task_id, metrics, views)


# ---------------------------------------------------------------------------
# Oracle PASS + Destructive FAIL Semantic Controls (Forked RNG, Pure CPU)
# ---------------------------------------------------------------------------

def oracle_controls() -> dict[str, dict[str, Any]]:
    """Verify every capability-probe scorer passes genuine targets and fails destructive controls."""
    with torch.random.fork_rng(devices=[]):
        rng = torch.Generator(device="cpu").manual_seed(98001)
        out: dict[str, dict[str, Any]] = {}

        def _rec(name: str, obs: dict[str, Any], expected: bool) -> None:
            out[name] = {
                "passed": bool(obs["passed"]),
                "expected_pass": bool(expected),
                "min_margin": float(obs["min_margin"]),
                "failed_bounds": list(obs["failed_bounds"]),
            }

        # 1. cap_curved_normal_dissipation controls
        c_ref = sample_circle_target(1024, rng)
        healthy_c_obs = {
            "critic_whitened_slope_p99": 2.0,
            "critic_whitened_slope_med": 0.9,
            "critic_logit_gauge_abs": 0.05,
            "critic_normal_grad_med": 0.15,
            "critic_normal_grad_p99": 0.35,
        }
        _rec(
            "cap_curved_normal_oracle_pass",
            score_cap_curved_normal_dissipation(
                c_ref,
                quadrant_history=[[0.0, 0.0, 0.0, 0.0]] * 6,
                critic_obs=healthy_c_obs,
                eq_normal_grad_decay=0.18,
                eq_normal_history=[1.0, 0.65, 0.35, 0.18],
                reference=c_ref,
            ),
            True,
        )
        # Destructive control A: direct-OT fits circle, but mu_D = 0 (undamped eq normal mode!)
        _rec(
            "cap_curved_normal_zero_dissip_bypass_fail",
            score_cap_curved_normal_dissipation(
                c_ref,
                quadrant_history=[[0.0, 0.0, 0.0, 0.0]] * 6,
                critic_obs=healthy_c_obs,
                eq_normal_grad_decay=0.99,
                reference=c_ref,
            ),
            False,
        )
        # Destructive control B: dead collapsed critic (whitened slope == 0) even with circle samples
        _rec(
            "cap_curved_normal_dead_critic_fail",
            score_cap_curved_normal_dissipation(
                c_ref,
                quadrant_history=[[0.0, 0.0, 0.0, 0.0]] * 6,
                critic_obs={**healthy_c_obs, "critic_whitened_slope_med": 0.0},
                eq_normal_grad_decay=0.20,
                reference=c_ref,
            ),
            False,
        )
        # Destructive control C: symmetric breathing orbit (mean dr == 0, harmonic ptp >> 0.14)
        _rec(
            "cap_curved_normal_breathing_orbit_fail",
            score_cap_curved_normal_dissipation(
                c_ref,
                quadrant_history=[
                    [0.20, -0.20, 0.20, -0.20],
                    [-0.20, 0.20, -0.20, 0.20],
                ] * 3,
                critic_obs=healthy_c_obs,
                eq_normal_grad_decay=0.25,
                reference=c_ref,
            ),
            False,
        )

        # 2. cap_temporal_shock_and_cold_wakeup controls
        sh_post = sample_shock_corners(1024, rng, scale=_SHOCK_SCALE_POST)
        wk_post = sample_cold_wakeup_target(1024, rng, active_second_coord=True)
        _rec(
            "cap_temporal_shock_wakeup_oracle_pass",
            score_cap_temporal_shock_and_cold_wakeup(
                sh_post,
                wk_post,
                active_scale=_SHOCK_SCALE_POST,
                wakeup_active=True,
                wakeup_excursion_ratio=1.15,
                shock_ref=sh_post,
                wakeup_ref=wk_post,
            ),
            True,
        )
        # Destructive control A: monotonic peak-norm freeze stuck at pre-shock scale 10.0
        sh_frozen = sample_shock_corners(1024, rng, scale=_SHOCK_SCALE_PRE)
        _rec(
            "cap_temporal_shock_frozen_pre_scale_fail",
            score_cap_temporal_shock_and_cold_wakeup(
                sh_frozen,
                wk_post,
                active_scale=_SHOCK_SCALE_POST,
                wakeup_active=True,
                wakeup_excursion_ratio=1.10,
                shock_ref=sh_post,
                wakeup_ref=wk_post,
            ),
            False,
        )
        # Destructive control B: violent late cold-coordinate wakeup explosion (excursion 12x)
        _rec(
            "cap_temporal_wakeup_spike_explosion_fail",
            score_cap_temporal_shock_and_cold_wakeup(
                sh_post,
                wk_post,
                active_scale=_SHOCK_SCALE_POST,
                wakeup_active=True,
                wakeup_excursion_ratio=12.0,
                shock_ref=sh_post,
                wakeup_ref=wk_post,
            ),
            False,
        )
        # Destructive control C: cold coordinate never wakes up (stays on 1D line x_2 == 0)
        wk_stuck_cold = sample_cold_wakeup_target(1024, rng, active_second_coord=False)
        _rec(
            "cap_temporal_cold_coord_dead_fail",
            score_cap_temporal_shock_and_cold_wakeup(
                sh_post,
                wk_stuck_cold,
                active_scale=_SHOCK_SCALE_POST,
                wakeup_active=True,
                wakeup_excursion_ratio=0.05,
                shock_ref=sh_post,
                wakeup_ref=wk_post,
            ),
            False,
        )

        # 3. cap_pure_adversarial_rotation controls
        rot_ref = sample_rot_gaussian(1024, rng)
        t_grid = np.linspace(0.0, 1.0, 60)
        spiral_hist = [
            (
                float(1.0 * math.exp(-3.5 * t) * math.cos(8.0 * t)),
                float(-0.5 * math.exp(-3.5 * t) * math.sin(8.0 * t)),
                float(0.5 * math.exp(-3.5 * t) * math.sin(8.0 * t)),
                float(1.0 * math.exp(-3.5 * t) * math.cos(8.0 * t)),
            )
            for t in t_grid
        ]
        _rec(
            "cap_pure_rot_oracle_pass",
            score_cap_pure_adversarial_rotation(
                rot_ref,
                critic_obs={"critic_logit_gauge_abs": 0.05},
                rot_history=spiral_hist,
                reference=rot_ref,
            ),
            True,
        )
        # Destructive control A: persistent undamped limit-cycle orbit (direct-OT passes live arm, rotation orbits forever)
        orbit_hist = [
            (
                float(_ROT_INIT_RADIUS * 0.7 * math.cos(0.4 * k)),
                float(_ROT_INIT_RADIUS * 0.3 * math.sin(0.4 * k)),
                float(_ROT_INIT_RADIUS * 0.7 * math.sin(0.4 * k)),
                float(_ROT_INIT_RADIUS * 0.3 * math.cos(0.4 * k)),
            )
            for k in range(60)
        ]
        _rec(
            "cap_pure_rot_limit_cycle_orbit_fail",
            score_cap_pure_adversarial_rotation(
                rot_ref,
                critic_obs={"critic_logit_gauge_abs": 0.05},
                rot_history=orbit_hist,
                reference=rot_ref,
            ),
            False,
        )
        # Destructive control B: outward spiraling instability (excessive positive momentum)
        diverge_hist = [
            (
                float(0.5 * (1.03 ** k) * math.cos(0.4 * k)),
                float(0.5 * (1.03 ** k) * math.sin(0.4 * k)),
                float(0.5 * (1.03 ** k) * math.sin(0.4 * k)),
                float(0.5 * (1.03 ** k) * math.cos(0.4 * k)),
            )
            for k in range(60)
        ]
        _rec(
            "cap_pure_rot_diverging_orbit_fail",
            score_cap_pure_adversarial_rotation(
                rot_ref,
                critic_obs={"critic_logit_gauge_abs": 0.05},
                rot_history=diverge_hist,
                reference=rot_ref,
            ),
            False,
        )
        # Destructive control C: live arm fails to move off initial offset (+1.5, 0)
        shifted_pts = rot_ref + torch.tensor(_ROT_LIVE_OFFSET, dtype=torch.float32)
        _rec(
            "cap_pure_rot_stuck_offset_fail",
            score_cap_pure_adversarial_rotation(
                shifted_pts,
                critic_obs={"critic_logit_gauge_abs": 0.05},
                rot_history=spiral_hist,
                reference=rot_ref,
            ),
            False,
        )

        return out


# ---------------------------------------------------------------------------
# Public-API Helper Factories
# ---------------------------------------------------------------------------

def _resolve_recipe(
    spec: dict[str, Any],
    recipe_name: str,
    recipe_overrides: dict[str, Any] | None,
    steps: int,
) -> Recipe:
    res = spec["resources"]
    prior = spec["prior"]
    kw: dict[str, Any] = {
        "z_dim": int(res["z_dim"]),
        "num_particles": int(res["num_particles"]),
        "batch_size": int(res["batch_size"]),
        "total_steps": int(steps),
        "prior_kind": "mog" if prior["kind"] == "mog" else "particles",
        "sigma_rel": float(prior["sigma"]),
        "standardize": bool(prior["standardize"]),
    }
    if recipe_overrides:
        kw.update(recipe_overrides)
    return get_recipe(recipe_name, **kw)


def _make_prior(
    recipe: Recipe,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
) -> nn.Module:
    if components is not None:
        comp_tag = f"{aux_name}_prior" if aux_name else "prior"
        stream = components.streams.generator("init", component=comp_tag, purpose="locations")
        options: dict[str, Any] = {
            "device": device,
            "dtype": torch.float32,
            "generator": stream,
            "init_std": float(components.prior_config.get("init_std", 1.0)),
        }
        if prior_spec["kind"] == "mog":
            options["sigma"] = float(prior_spec["sigma"])
        prior = recipe.replace(prior_update="learned").make_prior(**options)
        components.initialize(prior, component=comp_tag)
        recipe.apply_prior_policy(prior)
        return prior
    p_rng = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior:loc", seed))
    prior = MoGParticlePrior(
        num_particles=int(recipe.num_particles),
        z_dim=int(recipe.z_dim),
        sigma=float(prior_spec["sigma"]),
        standardize=bool(prior_spec["standardize"]),
        init_std=1.0,
        device=device,
        dtype=torch.float32,
        learnable=True,
        generator=p_rng,
    )
    init.deterministic_orthogonal_(prior, parameter_seeds={"z": _seed_int(f"{tag}:prior:z", seed)})
    recipe.apply_prior_policy(prior)
    return prior


def _make_trainer_for_arm(
    recipe: Recipe,
    g_mod: nn.Module,
    d_mod: nn.Module,
    prior_spec: dict[str, Any],
    *,
    device: torch.device,
    seed: int,
    limit: int,
    tag: str,
    components: Any = None,
    aux_name: str | None = None,
) -> GANTrainer:
    if components is not None and aux_name is None:
        return components.build_trainer(g_mod, d_mod, initialize=True, max_steps=limit)
    if components is not None and aux_name is not None:
        components.initialize(g_mod, component=f"{aux_name}_generator")
        components.initialize(d_mod, component=f"{aux_name}_discriminator")
        prior = _make_prior(
            recipe, prior_spec, device=device, seed=seed, tag=tag, components=components, aux_name=aux_name
        )
        opts: dict[str, Any] = {
            "prior": prior,
            "seed": int(components.streams.seed),
            "max_steps": limit,
            "latent_generator": components.streams.generator("prior", component=f"{aux_name}_latent", purpose="indices"),
            "penalty_generator": components.streams.generator("noise", component=f"{aux_name}_penalty", purpose="training"),
            "noise_generator": components.streams.generator("noise", component=f"{aux_name}_generator", purpose="output"),
            "input_noise_generator": components.streams.generator("noise", component=f"{aux_name}_critic", purpose="input"),
            "model_generator": components.streams.generator("noise", component=f"{aux_name}_models", purpose="stochastic_layers"),
            "eval_generator": components.streams.generator("eval", component=f"{aux_name}_sampler", purpose="samples"),
            "require_latent_damping": recipe.latent_damping_max_rate > 0,
            **(components.bindings.get("trainer", {}) if isinstance(getattr(components, "bindings", None), dict) else {}),
        }
        if prior_spec["kind"] == "mog":
            opts["prior_noise_generator"] = components.streams.generator("noise", component=f"{aux_name}_prior", purpose="gaussian")
        return GANTrainer(recipe, g_mod, d_mod, **opts)
    init.deterministic_orthogonal_(g_mod, seed=_seed_int(f"{tag}:init:G", seed))
    init.deterministic_orthogonal_(d_mod, seed=_seed_int(f"{tag}:init:D", seed))
    prior = _make_prior(recipe, prior_spec, device=device, seed=seed, tag=tag)
    opts = {
        "prior": prior,
        "seed": seed,
        "max_steps": limit,
        "latent_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:latent", seed)),
        "penalty_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:penalty", seed)),
        "noise_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:output", seed)),
        "input_noise_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:input", seed)),
        "model_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:model", seed)),
        "eval_generator": torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:eval", seed)),
        "require_latent_damping": recipe.latent_damping_max_rate > 0,
    }
    if prior_spec["kind"] == "mog":
        opts["prior_noise_generator"] = torch.Generator(device=device).manual_seed(_seed_int(f"{tag}:prior_noise", seed))
    return GANTrainer(recipe, g_mod, d_mod, **opts)


class _EquilibriumNormalCriticArm:
    """Synchronous equilibrium critic arm testing ``D_a(x) = a(||x||^2 - R^2)`` damping on S^1_R."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        device: torch.device,
        seed: int,
        limit: int,
        components: Any = None,
    ) -> None:
        self.recipe = recipe
        self.device = device
        self.limit = int(limit)

        # Tiny dummy generator & prior so recipe.make_optimizers executes identically to standard GAN setup.
        self.G = SmoothSiLUGenerator(z_dim=2, hidden_dim=16, n_hidden=1, out_dim=2).to(device)
        self.D = CurvedNormalSiLUCritic(in_dim=2, hidden_dim=64, n_hidden=2, radius=_CIRCLE_RADIUS).to(device)
        if components is not None:
            components.initialize(self.G, component="eq_normal_generator")
            components.initialize(self.D, component="eq_normal_discriminator")
        else:
            init.deterministic_orthogonal_(self.G, seed=_seed_int("eq_normal:G", seed))
            init.deterministic_orthogonal_(self.D, seed=_seed_int("eq_normal:D", seed))
        # Initialize D to the exact curved normal-bundle equilibrium mode D_a(x) = a(||x||^2 - R^2).
        with torch.no_grad():
            self.D.head.weight.zero_()
            self.D.head.bias.zero_()
            self.D.radial_head.weight.fill_(_CIRCLE_EQ_INIT_A)

        self.prior = _make_prior(
            recipe,
            SPECS["cap_curved_normal_dissipation"]["prior"],
            device=device,
            seed=seed,
            tag="eq_normal",
            components=components,
            aux_name="eq_normal",
        )
        ema_critic = (
            None
            if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
            else deepcopy(self.D)
        )
        self.opt_g, self.opt_d = recipe.make_optimizers(
            self.G, self.D, self.prior, ema_critic=ema_critic
        )
        self.loss = recipe.make_loss()
        self.regularizer = recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        self.penalty = recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        bind_formulation_records(recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)

        def _stream(family: str, comp: str, purpose: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator(family, component=f"eq_normal_{comp}", purpose=purpose)
            return torch.Generator(device=device).manual_seed(_seed_int(f"eq_normal:{family}:{comp}:{purpose}", seed))

        self.policy = UpdatePolicy(
            recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            seed=seed,
            penalty=self.penalty,
            streams={
                "latent_generator": _stream("prior", "latent", "indices"),
                "penalty_generator": _stream("noise", "penalty", "training"),
                "eval_generator": _stream("eval", "sampler", "samples"),
                "noise_generator": _stream("noise", "generator", "output"),
            },
        )
        if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS and hasattr(self.policy, "ema_critic"):
            self.policy.ema_critic = None
        self.input_noise_rng = _stream("noise", "critic", "input")
        # Strictly zero input noise: exact equilibrium on M = S^1_R where D_a(x) == 0.
        self.noisy_critic = InputNoise(self.D, generator=self.input_noise_rng)
        self.noisy_critic.std = 0.0

        # Measure exact initial median radial normal gradient on a deterministic probe panel.
        ref_panel = sample_circle_target(128, torch.Generator(device="cpu").manual_seed(72099)).to(device)
        init_obs = _public_circle_normal_critic_observables(self.D, ref_panel)
        self.init_normal_grad_med = max(float(init_obs["critic_normal_grad_med"]), 1e-8)

    def step(self, x_real: torch.Tensor, x_fake: torch.Tensor) -> dict[str, Any]:
        with torch.autograd.set_multithreading_enabled(False):
            self.D.train()
            self.policy.begin_step(x_real, execution_limit=self.limit)
            self.noisy_critic.std = 0.0
            self.policy.observe_critic_pair(x_real, x_fake)
            loss_adv_d = self.loss.d_loss(self.noisy_critic(x_real), self.noisy_critic(x_fake))
            reg_d = self.penalty(self.noisy_critic, x_real, x_fake)
            total_d = loss_adv_d + reg_d
            self.opt_d.zero_grad(set_to_none=True)
            self.policy.before_critic_backward()
            total_d.backward()
            self.opt_d.step()
            self.policy.after_critic_step()
            # Equilibrium critic-only arm: complete policy step lifecycle without mutating G.
            self.policy.before_generator_backward()
            self.policy.after_generator_backward(
                loss_gan=loss_adv_d.detach(),
                loss_critic=loss_adv_d.detach(),
            )
            self.policy.after_generator_step()
            self.policy.finish_step()
        return {
            "eq_loss_d": float(loss_adv_d.detach().item()),
            "eq_reg_d": float(reg_d.detach().item()),
            "penalty_stats": getattr(self.penalty, "last_stats", None),
        }

    def current_normal_grad_decay(self, x_circle: torch.Tensor) -> float:
        obs = _public_circle_normal_critic_observables(self.D, x_circle)
        cur = float(obs["critic_normal_grad_med"])
        if not math.isfinite(cur):
            return 9.9
        return cur / self.init_normal_grad_med

    def state_dict(self) -> dict[str, Any]:
        return {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "input_noise_rng": self.input_noise_rng.get_state().clone(),
            "init_normal_grad_med": float(self.init_normal_grad_med),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.input_noise_rng.set_state(state["input_noise_rng"].clone())
        self.init_normal_grad_med = float(state["init_normal_grad_med"])


class _PureAdversarialRotationArm:
    """Synchronous zero-OT 2D bilinear Dirac-Gaussian game testing pure symplectic contraction."""

    def __init__(
        self,
        *,
        recipe: Recipe,
        device: torch.device,
        seed: int,
        limit: int,
        components: Any = None,
    ) -> None:
        self.recipe = recipe
        self.device = device
        self.limit = int(limit)

        self.G = DiracShiftGenerator(init_theta=_ROT_INIT_THETA, sigma=_ROT_SIGMA).to(device)
        self.D = BilinearLinearCritic(init_psi=_ROT_INIT_PSI).to(device)
        self.prior = _make_prior(
            recipe,
            SPECS["cap_pure_adversarial_rotation"]["prior"],
            device=device,
            seed=seed,
            tag="pure_rot",
            components=components,
            aux_name="pure_rot",
        )
        ema_critic = (
            None
            if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
            else deepcopy(self.D)
        )
        self.opt_g, self.opt_d = recipe.make_optimizers(
            self.G, self.D, self.prior, ema_critic=ema_critic
        )
        # Strictly pure adversarial loss matching recipe.loss (zero direct data-space OT!).
        self.loss = GANLoss(recipe.loss, labels=recipe.loss_labels)
        self.regularizer = recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        self.penalty = recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        bind_formulation_records(recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)

        def _stream(family: str, comp: str, purpose: str) -> torch.Generator:
            if components is not None:
                return components.streams.generator(family, component=f"pure_rot_{comp}", purpose=purpose)
            return torch.Generator(device=device).manual_seed(_seed_int(f"pure_rot:{family}:{comp}:{purpose}", seed))

        self.policy = UpdatePolicy(
            recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            seed=seed,
            penalty=self.penalty,
            streams={
                "latent_generator": _stream("prior", "latent", "indices"),
                "penalty_generator": _stream("noise", "penalty", "training"),
                "eval_generator": _stream("eval", "sampler", "samples"),
                "noise_generator": _stream("noise", "generator", "output"),
            },
        )
        if recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS and hasattr(self.policy, "ema_critic"):
            self.policy.ema_critic = None
        self.eps_rng = _stream("noise", "rot", "eps")
        self.prior_noise_rng = _stream("noise", "prior", "gaussian")
        self.input_noise_rng = _stream("noise", "critic", "input")
        self.noisy_critic = InputNoise(self.D, generator=self.input_noise_rng)
        self.history: list[tuple[float, float, float, float]] = [self.phase_point()]

    def phase_point(self) -> tuple[float, float, float, float]:
        with torch.no_grad():
            th = self.G.theta_vec().detach().cpu().tolist()
            ps = self.D.psi_vec().detach().cpu().tolist()
        return (float(th[0]), float(th[1]), float(ps[0]), float(ps[1]))

    def step(self, real_x: torch.Tensor) -> dict[str, Any]:
        bs = len(real_x)
        with torch.autograd.set_multithreading_enabled(False):
            self.D.train()
            self.G.eval()
            self.policy.begin_step(real_x, execution_limit=self.limit)
            self.noisy_critic.std = 0.0
            with torch.no_grad():
                z_d, _ = self.prior.sample(
                    bs, generator=self.policy.latent_generator, noise_generator=self.prior_noise_rng
                )
                eps_d = torch.randn((bs, 2), generator=self.eps_rng, device=self.device)
                fake_d = self.G(eps_d)
            self.policy.observe_support(z_d)
            self.policy.observe_critic_pair(real_x, fake_d)
            loss_adv_d = self.loss.d_loss(self.noisy_critic(real_x), self.noisy_critic(fake_d))
            reg_d = self.penalty(self.noisy_critic, real_x, fake_d)
            total_d = loss_adv_d + reg_d
            self.opt_d.zero_grad(set_to_none=True)
            self.policy.before_critic_backward()
            total_d.backward()
            self.opt_d.step()
            self.policy.after_critic_step()

            with critic_g_step_mode(self.D):
                self.G.train()
                _, idx_g = self.prior.sample(
                    bs, generator=self.policy.latent_generator, noise_generator=self.prior_noise_rng
                )
                eps_g = torch.randn((bs, 2), generator=self.eps_rng, device=self.device)
                fake_g = self.G(eps_g)
                self.policy.observe_sampled_rows(idx_g)
                if hasattr(self.opt_g, "bind_origin_sample"):
                    self.opt_g.bind_origin_sample(fake_g)
                loss_adv_g = self.loss.g_loss(self.noisy_critic(fake_g), self.noisy_critic(real_x))
                self.opt_g.zero_grad(set_to_none=True)
                self.policy.before_generator_backward()
                if self.recipe.constraint_geometry_mode != "none":
                    constraint_geometry_backward(loss_adv_g, self.opt_g, (loss_adv_g,))
                else:
                    loss_adv_g.backward()
                self.policy.after_generator_backward(
                    loss_gan=loss_adv_g.detach(),
                    loss_critic=loss_adv_d.detach(),
                )
                self.opt_g.step()
                self.policy.after_generator_step()
            self.policy.finish_step()

        self.history.append(self.phase_point())
        return {
            "rot_loss_d": float(loss_adv_d.detach().item()),
            "rot_loss_g": float(loss_adv_g.detach().item()),
            "penalty_stats": getattr(self.penalty, "last_stats", None),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "prior": self.prior.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "policy": self.policy.state_dict(),
            "eps_rng": self.eps_rng.get_state().clone(),
            "prior_noise_rng": self.prior_noise_rng.get_state().clone(),
            "input_noise_rng": self.input_noise_rng.get_state().clone(),
            "history": [list(pt) for pt in self.history],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.prior.load_state_dict(state["prior"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.policy.load_state_dict(state["policy"])
        self.eps_rng.set_state(state["eps_rng"].clone())
        self.prior_noise_rng.set_state(state["prior_noise_rng"].clone())
        self.input_noise_rng.set_state(state["input_noise_rng"].clone())
        self.history = [tuple(float(v) for v in pt) for pt in state.get("history", [])]


# ---------------------------------------------------------------------------
# Unified Public-API Fixture for All 3 Capability Probes
# ---------------------------------------------------------------------------

class CapabilityProbeFixture:
    """Strictly public-API fixture implementing all 3 capability-gap toy probes."""

    def __init__(
        self,
        task_id: str,
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str = "axiom",
        max_steps: int | None = None,
        recipe_overrides: dict[str, Any] | None = None,
        components: Any = None,
    ) -> None:
        if task_id not in TASKS:
            raise ValueError(f"unsupported capability_probe task: {task_id!r}")
        self.task_id = task_id
        self.spec = deepcopy(SPECS[task_id])
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        self.recipe = (
            components.recipe
            if components is not None
            else _resolve_recipe(self.spec, recipe_name, recipe_overrides, self.limit)
        )
        self.api_components = [
            "particlegan.Recipe",
            "particlegan.init.deterministic_orthogonal_",
            "particlegan.GANTrainer",
            "particlegan.MoGParticlePrior",
        ]
        if task_id in ("cap_curved_normal_dissipation", "cap_pure_adversarial_rotation"):
            self.api_components.extend([
                "particlegan.Recipe.make_optimizers",
                "particlegan.Recipe.make_critic_penalty",
                "particlegan.UpdatePolicy",
            ])
        if task_id == "cap_pure_adversarial_rotation":
            self.api_components.append("particlegan.gan_loss.GANLoss")

        self.aux_trainers: dict[str, GANTrainer] = {}
        self.aux_components: dict[str, Any] = {}
        self.eq_normal_arm: _EquilibriumNormalCriticArm | None = None
        self.pure_rot_arm: _PureAdversarialRotationArm | None = None

        with construction_rng(self.seed, self.device):
            g_main, d_main = self._build_primary_models()
            self.trainer = _make_trainer_for_arm(
                self.recipe,
                g_main,
                d_main,
                self.spec["prior"],
                device=self.device,
                seed=self.seed,
                limit=self.limit,
                tag=task_id,
                components=components,
            )

            if task_id == "cap_curved_normal_dissipation":
                self.eq_normal_arm = _EquilibriumNormalCriticArm(
                    recipe=self.recipe,
                    device=self.device,
                    seed=self.seed,
                    limit=self.limit,
                    components=components,
                )
                self.aux_components["eq_normal"] = self.eq_normal_arm

            elif task_id == "cap_temporal_shock_and_cold_wakeup":
                g_wk = SimpleMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2).to(self.device)
                d_wk = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=0).to(self.device)
                self.aux_trainers["cold_wakeup"] = _make_trainer_for_arm(
                    self.recipe,
                    g_wk,
                    d_wk,
                    self.spec["prior"],
                    device=self.device,
                    seed=self.seed,
                    limit=self.limit,
                    tag="wakeup",
                    components=components,
                    aux_name="wakeup",
                )

            elif task_id == "cap_pure_adversarial_rotation":
                self.pure_rot_arm = _PureAdversarialRotationArm(
                    recipe=self.recipe,
                    device=self.device,
                    seed=self.seed,
                    limit=self.limit,
                    components=components,
                )
                self.aux_components["pure_rot"] = self.pure_rot_arm

        # Isolated training data RNG streams
        self.data_rng = (
            components.streams.generator("data", component="target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:data", self.seed))
        )
        self.aux_data_rng = (
            components.streams.generator("data", component="aux_target", purpose="training", device="cpu")
            if components is not None
            else torch.Generator(device="cpu").manual_seed(_seed_int(f"{task_id}:aux_data", self.seed))
        )
        self._batch_sequence_sha256 = hashlib.sha256(f"{VERSION}:{task_id}".encode("utf-8")).hexdigest()
        self._quadrant_history: list[list[float]] = []
        self._eq_normal_history: list[float] = [1.0]
        self._wakeup_max_rms: float = 0.0

    def _build_primary_models(self) -> tuple[nn.Module, nn.Module]:
        if self.task_id == "cap_curved_normal_dissipation":
            return (
                SmoothSiLUGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2).to(self.device),
                CurvedNormalSiLUCritic(in_dim=2, hidden_dim=64, n_hidden=2, radius=_CIRCLE_RADIUS).to(self.device),
            )
        if self.task_id == "cap_temporal_shock_and_cold_wakeup":
            return (
                SimpleMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2).to(self.device),
                SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=0).to(self.device),
            )
        if self.task_id == "cap_pure_adversarial_rotation":
            return (
                ShiftedMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2, offset=_ROT_LIVE_OFFSET).to(self.device),
                SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=0).to(self.device),
            )
        raise ValueError(f"unexpected task_id {self.task_id!r}")

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _hash_batch(self, *tensors: torch.Tensor) -> None:
        h = hashlib.sha256(bytes.fromhex(self._batch_sequence_sha256))
        for t in tensors:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        self._batch_sequence_sha256 = h.hexdigest()

    def step(self) -> dict[str, Any]:
        bs = int(self.recipe.batch_size)
        next_step = self.completed_steps + 1

        if self.task_id == "cap_curved_normal_dissipation":
            real = sample_circle_target(bs, self.data_rng)
            eq_r = sample_circle_target(64, self.aux_data_rng)
            eq_f = sample_circle_target(64, self.aux_data_rng)
            self._hash_batch(real, eq_r, eq_f)
            out = self.trainer.step(real.to(self.device))
            assert self.eq_normal_arm is not None
            eq_out = self.eq_normal_arm.step(eq_r.to(self.device), eq_f.to(self.device))

            step_n = int(self.trainer.completed_steps)
            cadence = max(1, self.limit // max(1, int(self.spec["observations"])))
            if step_n % cadence == 0 or step_n == self.limit:
                ev_g = torch.Generator(device=self.device).manual_seed(_seed_int(f"qhist:{step_n}", self.seed))
                with torch.no_grad():
                    pts = self.trainer.sample(512, output_noise=False, generator=ev_g).detach().cpu().float()
                if torch.isfinite(pts).all():
                    r = pts.norm(dim=1) - _CIRCLE_RADIUS
                    ang = torch.atan2(pts[:, 1], pts[:, 0]) % (2.0 * math.pi)
                    quads = (ang / (0.5 * math.pi)).long().clamp(0, 3)
                    qmeans = [
                        float(r[quads == q].mean().item()) if int((quads == q).sum().item()) > 0 else float(r.mean().item())
                        for q in range(4)
                    ]
                    self._quadrant_history.append(qmeans)
                    if len(self._quadrant_history) > 12:
                        self._quadrant_history = self._quadrant_history[-12:]
                eq_panel = sample_circle_target(128, torch.Generator(device="cpu").manual_seed(72099)).to(self.device)
                self._eq_normal_history.append(self.eq_normal_arm.current_normal_grad_decay(eq_panel))
            return {**out, "eq_loss_d": eq_out["eq_loss_d"], "eq_reg_d": eq_out["eq_reg_d"]}

        if self.task_id == "cap_temporal_shock_and_cold_wakeup":
            in_phase2 = next_step >= _SHOCK_PHASE_STEP
            scale_cur = _SHOCK_SCALE_POST if in_phase2 else _SHOCK_SCALE_PRE
            real_a = sample_shock_corners(bs, self.data_rng, scale=scale_cur)
            real_b = sample_cold_wakeup_target(bs, self.aux_data_rng, active_second_coord=in_phase2)
            self._hash_batch(real_a, real_b)
            out_a = self.trainer.step(real_a.to(self.device))
            wk_trainer = self.aux_trainers["cold_wakeup"]
            out_b = wk_trainer.step(real_b.to(self.device))

            # Track immediate post-wakeup output RMS on the newly activated coordinate x_2.
            step_n = int(self.trainer.completed_steps)
            if _SHOCK_PHASE_STEP <= step_n < _SHOCK_PHASE_STEP + _WAKEUP_WINDOW_STEPS:
                ev_g = torch.Generator(device=self.device).manual_seed(_seed_int(f"wk_probe:{step_n}", self.seed))
                with torch.no_grad():
                    pts_wk = wk_trainer.sample(256, output_noise=False, generator=ev_g).detach().cpu().float()
                if torch.isfinite(pts_wk).all():
                    rms_x2 = float(pts_wk[:, 1].pow(2).mean().sqrt().item())
                    self._wakeup_max_rms = max(self._wakeup_max_rms, rms_x2)
                else:
                    self._wakeup_max_rms = float("inf")
            return {**out_a, "wakeup_loss_d": out_b.get("loss_d", 0.0), "wakeup_loss_g": out_b.get("loss_g", 0.0)}

        if self.task_id == "cap_pure_adversarial_rotation":
            real_live = sample_rot_gaussian(bs, self.data_rng)
            real_rot = sample_rot_gaussian(64, self.aux_data_rng)
            self._hash_batch(real_live, real_rot)
            out_live = self.trainer.step(real_live.to(self.device))
            assert self.pure_rot_arm is not None
            out_rot = self.pure_rot_arm.step(real_rot.to(self.device))
            return {**out_live, "rot_loss_d": out_rot["rot_loss_d"], "rot_loss_g": out_rot["rot_loss_g"]}

        raise ValueError(f"unsupported task {self.task_id!r}")

    def observe(self, *, n: int | None = None, seed: int | None = None) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_seed = self.seed + 10000 if seed is None else int(seed)
        eval_gen = torch.Generator(device=self.device).manual_seed(_seed_int(f"{self.task_id}:eval:z", eval_seed))
        ref_gen = torch.Generator(device="cpu").manual_seed(_seed_int(f"{self.task_id}:eval:ref", eval_seed))

        if self.task_id == "cap_curved_normal_dissipation":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_circle_target(min(eval_n, 1024), ref_gen)
            x_ref_dev = ref[:128].to(self.device)
            c_obs = {
                **_public_critic_observables(self.trainer.D, x_ref_dev, samples[:128].to(self.device)),
                **_public_circle_normal_critic_observables(self.trainer.D, x_ref_dev),
            }
            assert self.eq_normal_arm is not None
            eq_panel = sample_circle_target(128, torch.Generator(device="cpu").manual_seed(72099)).to(self.device)
            decay = self.eq_normal_arm.current_normal_grad_decay(eq_panel)
            return score_cap_curved_normal_dissipation(
                samples,
                quadrant_history=self._quadrant_history,
                critic_obs=c_obs,
                eq_normal_grad_decay=decay,
                eq_normal_history=self._eq_normal_history,
                reference=ref,
            )

        if self.task_id == "cap_temporal_shock_and_cold_wakeup":
            in_phase2 = self.completed_steps >= _SHOCK_PHASE_STEP
            scale_cur = _SHOCK_SCALE_POST if in_phase2 else _SHOCK_SCALE_PRE
            aux_gen = torch.Generator(device=self.device).manual_seed(_seed_int("wakeup:eval:z", eval_seed))
            with torch.no_grad():
                samples_a = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
                samples_b = self.aux_trainers["cold_wakeup"].sample(eval_n, output_noise=False, generator=aux_gen)
            ref_a = sample_shock_corners(min(eval_n, 1024), ref_gen, scale=scale_cur)
            ref_b = sample_cold_wakeup_target(min(eval_n, 1024), ref_gen, active_second_coord=in_phase2)
            cur_x2_rms = (
                float(samples_b.detach().cpu().float()[:, 1].pow(2).mean().sqrt().item())
                if torch.isfinite(samples_b).all()
                else float("inf")
            )
            peak_rms = max(self._wakeup_max_rms, cur_x2_rms) if in_phase2 else cur_x2_rms
            exc_ratio = peak_rms / _WAKEUP_TARGET_RMS if math.isfinite(peak_rms) else float("inf")
            return score_cap_temporal_shock_and_cold_wakeup(
                samples_a,
                samples_b,
                active_scale=scale_cur,
                wakeup_active=in_phase2,
                wakeup_excursion_ratio=exc_ratio,
                shock_ref=ref_a,
                wakeup_ref=ref_b,
            )

        if self.task_id == "cap_pure_adversarial_rotation":
            with torch.no_grad():
                samples = self.trainer.sample(eval_n, output_noise=False, generator=eval_gen)
            ref = sample_rot_gaussian(min(eval_n, 1024), ref_gen)
            c_obs = _public_critic_observables(
                self.trainer.D, ref[:128].to(self.device), samples[:128].to(self.device)
            )
            assert self.pure_rot_arm is not None
            return score_cap_pure_adversarial_rotation(
                samples,
                critic_obs=c_obs,
                rot_history=self.pure_rot_arm.history,
                reference=ref,
            )

        raise ValueError(f"unsupported task {self.task_id!r}")

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "task_id": self.task_id,
            "recipe": self.recipe.to_dict(),
            "trainer": self.trainer.state_dict(),
            "aux_trainers": {k: tr.state_dict() for k, tr in self.aux_trainers.items()},
            "aux_components": {k: arm.state_dict() for k, arm in self.aux_components.items()},
            "data_rng": self.data_rng.get_state().clone(),
            "aux_data_rng": self.aux_data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "quadrant_history": deepcopy(self._quadrant_history),
            "eq_normal_history": list(self._eq_normal_history),
            "wakeup_max_rms": float(self._wakeup_max_rms),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != VERSION or state.get("task_id") != self.task_id:
            raise ValueError(f"incompatible capability_probe checkpoint for {self.task_id!r}")
        if state.get("recipe") != self.recipe.to_dict():
            raise ValueError("capability_probe checkpoint recipe mismatch")
        self.trainer.load_state_dict(state["trainer"])
        for k, tr in self.aux_trainers.items():
            if k not in state.get("aux_trainers", {}):
                raise ValueError(f"capability_probe checkpoint missing aux_trainer {k!r}")
            tr.load_state_dict(state["aux_trainers"][k])
        for k, arm in self.aux_components.items():
            if k not in state.get("aux_components", {}):
                raise ValueError(f"capability_probe checkpoint missing aux_component {k!r}")
            arm.load_state_dict(state["aux_components"][k])
        self.data_rng.set_state(state["data_rng"].clone())
        self.aux_data_rng.set_state(state["aux_data_rng"].clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self._quadrant_history = deepcopy(state.get("quadrant_history", []))
        self._eq_normal_history = [float(v) for v in state.get("eq_normal_history", [1.0])]
        self._wakeup_max_rms = float(state.get("wakeup_max_rms", 0.0))


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str = "axiom",
    max_steps: int | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    components: Any = None,
) -> CapabilityProbeFixture:
    if case_id not in TASKS:
        raise KeyError(f"unknown capability probe case: {case_id!r}")
    return CapabilityProbeFixture(
        case_id,
        device=device,
        seed=seed,
        recipe_name=recipe_name,
        max_steps=max_steps,
        recipe_overrides=recipe_overrides,
        components=components,
    )
