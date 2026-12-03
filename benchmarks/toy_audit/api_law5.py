"""Public-API Provisional Law 5 dynamical toy experiments (Law 5A & Law 5B).

Two strictly public-API, problem-only, method-agnostic dynamical experiments
probing Observation & Statistical-Metric Identifiability (Law 5):

1. ``fl_law5a_masked_obs_recovery`` (Law 5A — Partial & Corrupted Observation
   Injectivity):
   A 4-mode 2D corner Gaussian lifted orthogonally into R^4 via a full-spark
   4x2 basis A and observed during training ONLY through 4 uniform 3-of-4
   leave-one-sensor-out block masks ``(y * m, m)`` (25% missingness; zero
   complete 4D real rows ever reach training; provably population-injective on
   the 2D subspace since 3-sensor subsets uniquely pin both off-plane linear
   constraints). Trained via public ``Recipe`` + ``UpdatePolicy`` components
   with a mask-aware critic ``D(x * m, m)`` and graded strictly on complete
   unmasked generator outputs ``G(z)`` (4/4 modes, hq, mass_tv, cross-sensor
   ``off_plane_rms``, and ``var_ratio_err`` catching independent-mask
   shrinkage).

2. ``fl_law5b_intrinsic_subspace_d64`` (Law 5B — Intrinsic & Feature-Space
   Metric Geometry):
   A 2D 4-corner Gaussian mixture (d_int = 2, sigma_int = 0.08) embedded via a
   fixed Haar-random orthogonal matrix Q in O(64) into d_amb = 64 (32x ambient
   ratio crossing the legacy dim > 16 cutoff) plus 62D isotropic orthogonal
   nuisance noise (sigma_nuis = 0.05). Trained strictly through public
   ``particlegan.GANTrainer`` and graded on intrinsic-plane mode/distribution
   recovery and orthogonal nuisance RMS fidelity.

All fixtures follow ``reports/toy_audit/api_contract/README.md``: protocol seed
0, ``particlegan.init.deterministic_orthogonal_``, isolated checkpointed RNG
streams, zero host-side training repairs, oracle + destructive scorer controls,
and actual-training ``goal.gif`` views.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import torch
from torch import nn

from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    GANTrainer,
    InputNoise,
    ManipulatedPrior,
    MoGParticlePrior,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
    unwrap_prior,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "law5-probes-v1"

TASKS: tuple[str, ...] = (
    "fl_law5a_masked_obs_recovery",
    "fl_law5b_intrinsic_subspace_d64",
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

# ---------------------------------------------------------------------------
# Frozen Task Geometry Constants
# ---------------------------------------------------------------------------

_CORNERS_2D: tuple[tuple[float, float], ...] = (
    (-1.5, -1.5),
    (-1.5, 1.5),
    (1.5, -1.5),
    (1.5, 1.5),
)

_LAW5A_SIGMA: float = 0.08
_LAW5A_DIM: int = 4
_LAW5A_OBS_PROB: float = 0.75
_LAW5A_MASKS: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 1.0, 1.0, 0.0),
    (1.0, 1.0, 0.0, 1.0),
    (1.0, 0.0, 1.0, 1.0),
    (0.0, 1.0, 1.0, 1.0),
)

_LAW5B_AMB_DIM: int = 64
_LAW5B_INT_DIM: int = 2
_LAW5B_SIGMA_INT: float = 0.08
_LAW5B_SIGMA_NUIS: float = 0.05
_LAW5B_BASIS_SEED: int = 500064

_GEOM_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_law5:{seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _law5a_basis() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("law5a")
    if cached is not None:
        return cached
    s2 = 1.0 / math.sqrt(2.0)
    # Orthonormal 4x2 lift A (A^T A = I_2) with every 2-row submatrix rank 2.
    a_mat = torch.tensor(
        [
            [s2, 0.0],
            [0.0, s2],
            [0.5, 0.5],
            [0.5, -0.5],
        ],
        dtype=torch.float32,
    )
    # Orthonormal 4x2 complement A_perp (A^T A_perp = 0, A_perp^T A_perp = I_2).
    a_perp = torch.tensor(
        [
            [0.5, 0.5],
            [0.5, -0.5],
            [-s2, 0.0],
            [0.0, -s2],
        ],
        dtype=torch.float32,
    )
    centers = torch.tensor(_CORNERS_2D, dtype=torch.float32)
    masks = torch.tensor(_LAW5A_MASKS, dtype=torch.float32)
    target_var_trace = 2.0 * (1.5 * 1.5 + _LAW5A_SIGMA * _LAW5A_SIGMA)
    payload = {
        "A": a_mat,
        "A_perp": a_perp,
        "centers_2d": centers,
        "masks": masks,
        "target_var_trace": torch.tensor(target_var_trace, dtype=torch.float32),
    }
    _GEOM_CACHE["law5a"] = payload
    return payload


def _law5b_basis() -> dict[str, torch.Tensor]:
    cached = _GEOM_CACHE.get("law5b")
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(_LAW5B_BASIS_SEED)
    raw = torch.randn((_LAW5B_AMB_DIM, _LAW5B_AMB_DIM), generator=gen, dtype=torch.float64)
    q_mat, r_mat = torch.linalg.qr(raw)
    signs = torch.where(torch.diag(r_mat) >= 0, 1.0, -1.0)
    q_mat = (q_mat * signs.unsqueeze(0)).float().contiguous()
    angles = torch.linspace(0.0, math.pi, 32, dtype=torch.float32)
    sw_proj = torch.stack((angles.cos(), angles.sin()), dim=0)
    payload = {
        "Q": q_mat,
        "Q_int": q_mat[:, :_LAW5B_INT_DIM].contiguous(),
        "Q_perp": q_mat[:, _LAW5B_INT_DIM:].contiguous(),
        "centers_2d": torch.tensor(_CORNERS_2D, dtype=torch.float32),
        "sw_proj": sw_proj,
    }
    _GEOM_CACHE["law5b"] = payload
    return payload


# ---------------------------------------------------------------------------
# Frozen Task Specifications & Strictly Problem-Only Numerical Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "fl_law5a_masked_obs_recovery": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 4],
        ["hq", ">=", 0.85],
        ["mass_tv", "<=", 0.14],
        ["off_plane_rms", "<=", 0.08],
        ["var_ratio_err", "<=", 0.25],
    ],
    "fl_law5b_intrinsic_subspace_d64": [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 4],
        ["intrinsic_hq", ">=", 0.85],
        ["mass_tv", "<=", 0.14],
        ["intrinsic_sw1", "<=", 0.20],
        ["nuisance_rms_ratio", ">=", 0.50],
        ["nuisance_rms_ratio", "<=", 1.60],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "fl_law5a_masked_obs_recovery": {
        "task_id": "fl_law5a_masked_obs_recovery",
        "case_id": "fl_law5a_masked_obs_recovery",
        "kind": "fl_law5a_masked_obs_recovery",
        "law": "law5a",
        "title": "Law 5A: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)",
        "goal": (
            "Recover a complete 4D full-spark Hadamard-lifted 4-mode Gaussian mixture "
            "using ONLY 3-of-4 leave-one-sensor-out masked observations (y * m, m) during training "
            "(4/4 modes, hq >= 0.85, mass_tv <= 0.14, off_plane_rms <= 0.08, var_ratio_err <= 0.25)."
        ),
        "target": (
            "4-mode 2D corner Gaussian ((+-1.5, +-1.5), sigma=0.08) lifted orthogonally into R^4 "
            "via full-spark orthonormal A (4x2) and observed strictly through 4 uniform 3-of-4 sensor masks."
        ),
        "execution_path": "public_components",
        "resources": {"num_particles": 128, "z_dim": 4, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "masked_ambient_mlp",
            "hidden": 64,
            "layers": 2,
            "out_dim": _LAW5A_DIM,
            "in_dim": _LAW5A_DIM,
        },
        "steps": 1200,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "fl_law5b_intrinsic_subspace_d64": {
        "task_id": "fl_law5b_intrinsic_subspace_d64",
        "case_id": "fl_law5b_intrinsic_subspace_d64",
        "kind": "fl_law5b_intrinsic_subspace_d64",
        "law": "law5b",
        "title": "Law 5B: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance",
        "goal": (
            "Recover all 4 modes of a 2D corner Gaussian (sigma_int=0.08) Haar-embedded into R^64 "
            "with 62D isotropic orthogonal nuisance noise (sigma_nuis=0.05) without ambient-dimension "
            "collapse (4/4 modes, intrinsic_hq >= 0.85, mass_tv <= 0.14, intrinsic_sw1 <= 0.20, "
            "nuisance_rms_ratio in [0.50, 1.60])."
        ),
        "target": (
            "Haar-rotated R^64 distribution Y = Q_int u + Q_perp eps_perp where u is a uniform "
            "4-mode 2D Gaussian at (+-1.5, +-1.5) (sigma_int=0.08) and eps_perp ~ N(0, 0.05^2 I_62)."
        ),
        "execution_path": "public_trainer",
        "resources": {"num_particles": 256, "z_dim": 8, "batch_size": 128},
        "prior": {"kind": "mog", "sigma": 0.05, "standardize": False},
        "model": {
            "family": "simple_mlp",
            "hidden": 128,
            "layers": 3,
            "out_dim": _LAW5B_AMB_DIM,
            "in_dim": _LAW5B_AMB_DIM,
            "fourier": 0,
        },
        "steps": 1000,
        "eval_samples": 2048,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
}

HOST_DEFINITIONS = SPECS

EXPERIMENT_DOC: dict[str, dict[str, Any]] = {
    "fl_law5a_masked_obs_recovery": {
        "title": "Law 5A: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)",
        "laws": ["law5a"],
        "edge_cases": ["masked-observation", "observation-injectivity", "4d-subspace"],
    },
    "fl_law5b_intrinsic_subspace_d64": {
        "title": "Law 5B: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance",
        "laws": ["law5b"],
        "edge_cases": ["intrinsic-subspace", "high-dimensional", "haar-rotated-64d"],
    },
}


# ---------------------------------------------------------------------------
# Target Samplers & Models
# ---------------------------------------------------------------------------


def sample_law5a_complete(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Draw ``n`` complete 4D target vectors Y = A u (evaluation / training source before masking)."""
    geom = _law5a_basis()
    idx = torch.randint(0, 4, (n,), generator=generator)
    u = geom["centers_2d"][idx] + _LAW5A_SIGMA * torch.randn((n, 2), generator=generator)
    return (u @ geom["A"].T).to(device=device, dtype=torch.float32)


def sample_law5a_masks(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Draw ``n`` i.i.d. uniform 3-of-4 leave-one-sensor-out masks."""
    geom = _law5a_basis()
    idx = torch.randint(0, 4, (n,), generator=generator)
    return geom["masks"][idx].to(device=device, dtype=torch.float32)


def sample_law5b_target(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Draw ``n`` R^64 vectors Y = Q_int u + Q_perp eps_perp."""
    geom = _law5b_basis()
    idx = torch.randint(0, 4, (n,), generator=generator)
    u = geom["centers_2d"][idx] + _LAW5B_SIGMA_INT * torch.randn((n, _LAW5B_INT_DIM), generator=generator)
    nuis = _LAW5B_SIGMA_NUIS * torch.randn((n, _LAW5B_AMB_DIM - _LAW5B_INT_DIM), generator=generator)
    y = u @ geom["Q_int"].T + nuis @ geom["Q_perp"].T
    return y.to(device=device, dtype=torch.float32)


class MaskedAmbientDiscriminator(nn.Module):
    """Mask-aware critic D(x_obs, mask) differentiating strictly w.r.t. observed entries."""

    def __init__(self, dim: int = _LAW5A_DIM, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.dim = int(dim)
        blocks: list[nn.Module] = [nn.Linear(2 * self.dim, hidden), nn.LeakyReLU(0.2)]
        for _ in range(max(layers - 1, 0)):
            blocks.extend([nn.Linear(hidden, hidden), nn.LeakyReLU(0.2)])
        blocks.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*blocks)

    def forward(self, x_obs: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(x_obs)
        masked = x_obs * mask
        return self.net(torch.cat((masked, mask), dim=-1)).squeeze(-1)


def build_models_for_spec(spec: dict[str, Any]) -> tuple[nn.Module, nn.Module]:
    """Construct generator and discriminator for a Law 5 task specification."""
    kind = spec["kind"]
    res = spec["resources"]
    cfg = spec["model"]
    if kind == "fl_law5a_masked_obs_recovery":
        gen = SimpleMLPGenerator(
            z_dim=int(res["z_dim"]),
            hidden_dim=int(cfg["hidden"]),
            n_hidden=int(cfg["layers"]),
            out_dim=int(cfg["out_dim"]),
        )
        disc = MaskedAmbientDiscriminator(
            dim=int(cfg["in_dim"]),
            hidden=int(cfg["hidden"]),
            layers=int(cfg["layers"]),
        )
        return gen, disc
    if kind == "fl_law5b_intrinsic_subspace_d64":
        gen = SimpleMLPGenerator(
            z_dim=int(res["z_dim"]),
            hidden_dim=int(cfg["hidden"]),
            n_hidden=int(cfg["layers"]),
            out_dim=int(cfg["out_dim"]),
        )
        disc = SimpleMLPDiscriminator(
            in_dim=int(cfg["in_dim"]),
            hidden_dim=int(cfg["hidden"]),
            n_hidden=int(cfg["layers"]),
            fourier=int(cfg.get("fourier", 0)),
        )
        return gen, disc
    raise ValueError(f"unsupported Law 5 task kind: {kind!r}")


# ---------------------------------------------------------------------------
# Strictly Problem-Only Generated-Output Scorers & Signed Margins
# ---------------------------------------------------------------------------


def _fail_closed_metric_value(op: str, bound: float) -> float:
    return bound + 1.0 if op == "<=" else bound - 1.0


_EXACT_CEILING_METRICS = frozenset({
    "finite_fraction",
    "critic_grad_finite",
    "mode_recall",
    "mode_coverage",
})


def _evaluate_thresholds(
    metrics: dict[str, Any],
    thresholds: list[list[Any]],
) -> tuple[bool, list[str], dict[str, float], float, dict[str, float]]:
    failed: list[str] = []
    margins: dict[str, float] = {}
    continuous_margins: list[float] = []
    safe_metrics: dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            safe_metrics[k] = float(v)
    for name, op, bound in thresholds:
        raw = metrics.get(name)
        bnd = float(bound)
        key = name if name not in margins else f"{name}_{op}"
        is_exact_guard = op == "==" or (op == ">=" and bnd == 1.0 and name in _EXACT_CEILING_METRICS)
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            failed.append(f"{name} {op} {bnd:.6g}")
            margins[key] = -10.0
            if not is_exact_guard:
                continuous_margins.append(-10.0)
            safe_metrics[name] = _fail_closed_metric_value(op, bnd)
            continue
        val = float(raw)
        if op == ">=":
            margin, ok = val - bnd, val >= bnd
        elif op == "<=":
            margin, ok = bnd - val, val <= bnd
        elif op == "==":
            margin, ok = -abs(val - bnd), val == bnd
        else:
            raise ValueError(f"unsupported threshold operator {op!r}")
        margins[key] = float(margin)
        if not is_exact_guard:
            continuous_margins.append(float(margin))
        if not ok:
            failed.append(f"{name}={val:.6g} {op} {bnd:.6g} failed")
    if not margins:
        min_margin = -10.0
    else:
        worst_all = float(min(margins.values()))
        min_margin = worst_all if worst_all < 0.0 else (float(min(continuous_margins)) if continuous_margins else worst_all)
    safe_metrics["min_margin"] = float(min_margin)
    return len(failed) == 0, failed, margins, float(min_margin), safe_metrics


def _finalize_observation(
    task_id: str,
    metrics: dict[str, Any],
    views: list[dict[str, Any]],
) -> dict[str, Any]:
    passed, failed, margins, min_margin, safe_metrics = _evaluate_thresholds(metrics, THRESHOLDS[task_id])
    return {
        "metrics": safe_metrics,
        "passed": passed,
        "failed_bounds": failed,
        "margins": margins,
        "min_margin": min_margin,
        "views": views,
    }


def _sliced_w1_2d(samples: torch.Tensor, reference: torch.Tensor, proj: torch.Tensor) -> float:
    n = min(len(samples), len(reference))
    s_proj = (samples[:n] @ proj).sort(dim=0).values
    r_proj = (reference[:n] @ proj).sort(dim=0).values
    return float((s_proj - r_proj).abs().mean().item())


def score_fl_law5a_masked_obs_recovery(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Score complete unmasked 4D generator outputs against full-spark 4-mode target."""
    geom = _law5a_basis()
    pts = samples.detach().cpu().float()
    finite_mask = torch.isfinite(pts).all(dim=1)
    finite_frac = float(finite_mask.float().mean().item()) if len(pts) else 0.0
    if reference is None:
        ref_gen = torch.Generator(device="cpu").manual_seed(55001)
        reference = sample_law5a_complete(min(len(pts), 1024), ref_gen)
    ref_cpu = reference.detach().cpu().float()
    ref_u = ref_cpu @ geom["A"]
    ref_perp = ref_cpu @ geom["A_perp"]

    if not bool(finite_mask.any()):
        metrics = {
            "finite_fraction": finite_frac,
            "modes": 0.0,
            "hq": 0.0,
            "mass_tv": 1.0,
            "off_plane_rms": float("nan"),
            "var_ratio_err": float("nan"),
        }
        return _finalize_observation(
            "fl_law5a_masked_obs_recovery",
            metrics,
            [
                {
                    "kind": "scatter",
                    "title": "2D subspace projection A^T G(z)",
                    "target": ref_u,
                    "samples": pts[:, :2],
                },
                {
                    "kind": "scatter",
                    "title": "Off-plane residual A_perp^T G(z)",
                    "target": ref_perp,
                    "samples": pts[:, :2],
                },
            ],
        )

    valid = pts[finite_mask]
    u_hat = valid @ geom["A"]
    perp_hat = valid @ geom["A_perp"]
    dists = torch.cdist(u_hat, geom["centers_2d"])
    nearest, ids = dists.min(dim=1)
    in_core = nearest <= (3.0 * _LAW5A_SIGMA)
    hq = float(in_core.float().mean().item())
    core_counts = torch.bincount(ids[in_core], minlength=4)
    modes = float((core_counts >= 10).sum().item())
    mass = torch.bincount(ids, minlength=4).float() / float(len(valid))
    mass_tv = float(0.5 * (mass - 0.25).abs().sum().item())
    off_plane_rms = float(perp_hat.square().mean().sqrt().item())
    emp_var_trace = float((valid - valid.mean(dim=0, keepdim=True)).square().sum(dim=1).mean().item())
    target_var_trace = float(geom["target_var_trace"].item())
    var_ratio_err = abs(emp_var_trace / max(target_var_trace, 1e-8) - 1.0)

    metrics = {
        "finite_fraction": finite_frac,
        "modes": modes,
        "hq": hq,
        "mass_tv": mass_tv,
        "off_plane_rms": off_plane_rms,
        "var_ratio_err": float(var_ratio_err),
    }
    view_u = (pts @ geom["A"])[:1024] if finite_frac == 1.0 else pts[:1024, :2]
    view_perp = (pts @ geom["A_perp"])[:1024] if finite_frac == 1.0 else pts[:1024, :2]
    return _finalize_observation(
        "fl_law5a_masked_obs_recovery",
        metrics,
        [
            {
                "kind": "scatter",
                "title": "Complete 2D Subspace A^T G(z) vs Target",
                "target": ref_u[:1024],
                "samples": view_u,
            },
            {
                "kind": "scatter",
                "title": "Off-Plane Residual A_perp^T G(z)",
                "target": ref_perp[:1024],
                "samples": view_perp,
            },
        ],
    )


def score_fl_law5b_intrinsic_subspace_d64(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Score R^64 generator outputs on intrinsic 2D plane and 62D orthogonal nuisance RMS."""
    geom = _law5b_basis()
    pts = samples.detach().cpu().float()
    finite_mask = torch.isfinite(pts).all(dim=1)
    finite_frac = float(finite_mask.float().mean().item()) if len(pts) else 0.0
    if reference is None:
        ref_gen = torch.Generator(device="cpu").manual_seed(55002)
        reference = sample_law5b_target(max(len(pts), 1024), ref_gen)
    ref_cpu = reference.detach().cpu().float()
    ref_int = ref_cpu @ geom["Q_int"]
    ref_nuis = ref_cpu @ geom["Q_perp"]
    ref_nuis_2d = ref_nuis[:, :2]

    if not bool(finite_mask.any()):
        metrics = {
            "finite_fraction": finite_frac,
            "modes": 0.0,
            "intrinsic_hq": 0.0,
            "mass_tv": 1.0,
            "intrinsic_sw1": float("nan"),
            "nuisance_rms_ratio": float("nan"),
        }
        return _finalize_observation(
            "fl_law5b_intrinsic_subspace_d64",
            metrics,
            [
                {
                    "kind": "scatter",
                    "title": "Intrinsic 2D Plane Q_int^T G(z)",
                    "target": ref_int[:1024],
                    "samples": pts[:, :2],
                },
                {
                    "kind": "scatter",
                    "title": "Orthogonal Nuisance Slice Q_perp^T G(z)",
                    "target": ref_nuis_2d[:1024],
                    "samples": pts[:, :2],
                },
            ],
        )

    valid = pts[finite_mask]
    u_hat = valid @ geom["Q_int"]
    nuis_hat = valid @ geom["Q_perp"]
    dists = torch.cdist(u_hat, geom["centers_2d"])
    nearest, ids = dists.min(dim=1)
    in_core = nearest <= (3.0 * _LAW5B_SIGMA_INT)
    intrinsic_hq = float(in_core.float().mean().item())
    core_counts = torch.bincount(ids[in_core], minlength=4)
    modes = float((core_counts >= 10).sum().item())
    mass = torch.bincount(ids, minlength=4).float() / float(len(valid))
    mass_tv = float(0.5 * (mass - 0.25).abs().sum().item())
    intrinsic_sw1 = _sliced_w1_2d(u_hat, ref_int, geom["sw_proj"])
    nuis_rms = float(nuis_hat.square().mean().sqrt().item())
    nuisance_rms_ratio = nuis_rms / _LAW5B_SIGMA_NUIS

    metrics = {
        "finite_fraction": finite_frac,
        "modes": modes,
        "intrinsic_hq": intrinsic_hq,
        "mass_tv": mass_tv,
        "intrinsic_sw1": intrinsic_sw1,
        "nuisance_rms_ratio": float(nuisance_rms_ratio),
    }
    view_int = (pts @ geom["Q_int"])[:1024] if finite_frac == 1.0 else pts[:1024, :2]
    view_nuis = (pts @ geom["Q_perp"])[:1024, :2] if finite_frac == 1.0 else pts[:1024, :2]
    return _finalize_observation(
        "fl_law5b_intrinsic_subspace_d64",
        metrics,
        [
            {
                "kind": "scatter",
                "title": "Intrinsic 2D Plane Q_int^T G(z) vs Target",
                "target": ref_int[:1024],
                "samples": view_int,
            },
            {
                "kind": "scatter",
                "title": "Orthogonal Nuisance Slice (Q_perp^T G(z))[:2]",
                "target": ref_nuis_2d[:1024],
                "samples": view_nuis,
            },
        ],
    )


def oracle_controls(n: int = 2048) -> dict[str, dict[str, Any]]:
    """Verify oracle PASS and destructive negative-control FAIL for both Law 5 scorers."""
    rng = torch.Generator(device="cpu").manual_seed(95001)
    geom_a = _law5a_basis()
    y_a = sample_law5a_complete(n, rng)
    ref_a = sample_law5a_complete(n, rng)

    # Law 5A controls
    a_oracle = score_fl_law5a_masked_obs_recovery(y_a, reference=ref_a)
    a_shrink = score_fl_law5a_masked_obs_recovery(_LAW5A_OBS_PROB * y_a, reference=ref_a)
    indep_a = torch.stack([y_a[torch.randperm(n, generator=rng), c] for c in range(4)], dim=1)
    a_offplane = score_fl_law5a_masked_obs_recovery(indep_a, reference=ref_a)
    single_u = geom_a["centers_2d"][0:1].expand(n, -1) + _LAW5A_SIGMA * torch.randn((n, 2), generator=rng)
    a_collapse = score_fl_law5a_masked_obs_recovery(single_u @ geom_a["A"].T, reference=ref_a)

    # Law 5B controls
    geom_b = _law5b_basis()
    y_b = sample_law5b_target(n, rng)
    ref_b = sample_law5b_target(n, rng)
    b_oracle = score_fl_law5b_intrinsic_subspace_d64(y_b, reference=ref_b)
    b_ambient_noise = score_fl_law5b_intrinsic_subspace_d64(
        torch.randn((n, _LAW5B_AMB_DIM), generator=rng), reference=ref_b
    )
    unrotated_u = (
        geom_b["centers_2d"][torch.randint(0, 4, (n,), generator=rng)]
        + _LAW5B_SIGMA_INT * torch.randn((n, 2), generator=rng)
    )
    unrotated_nuis = _LAW5B_SIGMA_NUIS * torch.randn((n, _LAW5B_AMB_DIM - 2), generator=rng)
    unrotated_b = torch.cat((unrotated_u, unrotated_nuis), dim=1)
    b_unrotated = score_fl_law5b_intrinsic_subspace_d64(unrotated_b, reference=ref_b)
    b_zero_nuis = score_fl_law5b_intrinsic_subspace_d64((y_b @ geom_b["Q_int"]) @ geom_b["Q_int"].T, reference=ref_b)
    b_blowup_nuis = score_fl_law5b_intrinsic_subspace_d64(
        (y_b @ geom_b["Q_int"]) @ geom_b["Q_int"].T + 5.0 * (y_b @ geom_b["Q_perp"]) @ geom_b["Q_perp"].T,
        reference=ref_b,
    )

    return {
        "fl_law5a_oracle": {**a_oracle, "expected_pass": True},
        "fl_law5a_shrinkage_p075": {**a_shrink, "expected_pass": False},
        "fl_law5a_offplane_indep_coords": {**a_offplane, "expected_pass": False},
        "fl_law5a_single_mode_collapse": {**a_collapse, "expected_pass": False},
        "fl_law5b_oracle": {**b_oracle, "expected_pass": True},
        "fl_law5b_ambient_noise": {**b_ambient_noise, "expected_pass": False},
        "fl_law5b_unrotated_coords": {**b_unrotated, "expected_pass": False},
        "fl_law5b_zero_nuisance_collapse": {**b_zero_nuis, "expected_pass": False},
        "fl_law5b_blowup_nuisance": {**b_blowup_nuis, "expected_pass": False},
    }


# ---------------------------------------------------------------------------
# Public-API Case Discovery & Fixtures
# ---------------------------------------------------------------------------


def _case_dict(kind: str) -> dict[str, Any]:
    spec = SPECS[kind]
    return {
        "id": kind,
        "legacy_ids": [f"four-laws-{kind}"],
        "title": spec["title"],
        "goal": spec["goal"],
        "kind": "vector",
        "scope": (
            f"Public-API Provisional Law 5 probe ({spec['law']}): {spec['target']}. "
            "Protocol seed 0, deterministic_orthogonal_ init, isolated checkpointed RNGs, "
            "zero host-side training repairs."
        ),
        "default_steps": int(spec["steps"]),
        "batch_size": int(spec["resources"]["batch_size"]),
        "eval_samples": int(spec["eval_samples"]),
        "default_recipe": "axiom",
        "evaluation_observations": int(spec["observations"]),
        "terminal_observations": int(spec["minimum_stable_checks"]),
        "protocol_seed": DEFAULT_SEED,
        "thresholds": deepcopy(THRESHOLDS[kind]),
        "sampling": spec["sampling_law"],
        "host_definition": deepcopy(spec),
    }


def list_cases() -> list[dict[str, Any]]:
    return [_case_dict(kind) for kind in TASKS]


def _resolve_recipe(spec: dict[str, Any], *, recipe_name: str | None, max_steps: int) -> Recipe:
    base = get_recipe("axiom" if recipe_name in (None, "auto") else recipe_name)
    res = spec["resources"]
    prior_spec = spec["prior"]
    overrides: dict[str, Any] = {
        "num_particles": int(res["num_particles"]),
        "z_dim": int(res["z_dim"]),
        "batch_size": int(res["batch_size"]),
        "prior_kind": prior_spec["kind"],
        "standardize": bool(prior_spec["standardize"]),
    }
    if base.total_steps is not None:
        overrides["total_steps"] = int(max_steps)
    return base.replace(**overrides)


class Law5AMaskedFixture:
    """Public-components 1-pair Masked AmbientGAN fixture for ``fl_law5a_masked_obs_recovery``."""

    api_components = (
        "particlegan.Recipe",
        "particlegan.MoGParticlePrior",
        "particlegan.Recipe.make_optimizers",
        "particlegan.Recipe.make_loss",
        "particlegan.Recipe.make_critic_penalty",
        "particlegan.Recipe.make_prior_regularizer",
        "particlegan.bind_formulation_records",
        "particlegan.UpdatePolicy",
        "particlegan.InputNoise",
        "particlegan.critic_g_step_mode",
        "particlegan.init.deterministic_orthogonal_",
    )

    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str | None = None,
        max_steps: int | None = None,
        components: Any = None,
    ):
        self.task_id = "fl_law5a_masked_obs_recovery"
        self.spec = deepcopy(SPECS[self.task_id])
        self.case = _case_dict(self.task_id)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        if self.limit < 1 or self.limit > int(self.spec["steps"]):
            raise ValueError("max_steps must be within declared Law 5A budget")

        self._public_components = components is not None
        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()
        self.last_losses: dict[str, float] = {}
        self.transport = None

        if components is not None:
            self._init_from_components(components)
        else:
            self._init_standalone(recipe_name)

        self.metadata = {
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "exact_continuation": True,
                "owner": "UpdatePolicy/optimizers + prior_regularizer + caller RNGs",
            }
        }

    def _init_from_components(self, components: Any) -> None:
        self.recipe = components.recipe
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.G = components.construct(
                lambda: build_models_for_spec(self.spec)[0], component="generator"
            ).to(self.device)
            self.D = components.construct(
                lambda: build_models_for_spec(self.spec)[1], component="discriminator"
            ).to(self.device)
            components.initialize(self.G, component="generator")
            components.initialize(self.D, component="discriminator")
            self.prior = components.build_prior()
            ema_critic = None if self.recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS else deepcopy(self.D)
            self.opt_g, self.opt_d = self.recipe.make_optimizers(self.G, self.D, self.prior, ema_critic=ema_critic)
            self.loss = self.recipe.make_loss()
            self.regularizer = self.recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
            self.penalty = self.recipe.make_critic_penalty(self.opt_d, collect_stats=True)
            bind_formulation_records(self.recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)
            policy_streams = {
                "latent_generator": components.streams.generator("prior", component="latent", purpose="indices"),
                "penalty_generator": components.streams.generator("noise", component="penalty", purpose="training"),
                "eval_generator": components.streams.generator("eval", component="sampler", purpose="samples"),
                "noise_generator": components.streams.generator("noise", component="generator", purpose="output"),
            }
            self.policy = UpdatePolicy(
                self.recipe,
                self.G,
                self.D,
                prior=self.prior,
                generator_optimizer=self.opt_g,
                critic_optimizer=self.opt_d,
                row_semantics="independent",
                seed=self.seed,
                penalty=self.penalty,
                streams=policy_streams,
            )
            self.prior_noise_rng = components.streams.generator("noise", component="prior", purpose="gaussian")
            self.input_noise_rng = components.streams.generator("noise", component="critic", purpose="input")
            self.noisy_critic = InputNoise(self.D, generator=self.input_noise_rng)
        self.data_rng = components.streams.generator("data", component="target", purpose="training", device="cpu")
        self.mask_rng = components.streams.generator("data", component="mask", purpose="training", device="cpu")
        self.gen_data_rng = components.streams.generator(
            "data", component="generator_target", purpose="training", device="cpu"
        )
        self.gen_mask_rng = components.streams.generator(
            "data", component="generator_mask", purpose="training", device="cpu"
        )
        self.eval_rng = components.streams.generator("eval", component="live", purpose="samples")
        self.eval_noise_rng = components.streams.generator("eval", component="live", purpose="prior_noise")
        self.eval_target_rng = components.streams.generator(
            "eval", component="live", purpose="target_reference", device="cpu"
        )
        self.base_rates = [[g["lr"] for g in opt.param_groups] for opt in (self.opt_g, self.opt_d)]

    def _init_standalone(self, recipe_name: str | None) -> None:
        self.recipe = _resolve_recipe(self.spec, recipe_name=recipe_name, max_steps=self.limit)
        with construction_rng(self.seed, self.device):
            self.G, self.D = build_models_for_spec(self.spec)
            self.G = self.G.to(self.device)
            self.D = self.D.to(self.device)
            prior_rng = torch.Generator(device=self.device).manual_seed(_seed_int("law5a:prior_loc", self.seed))
            self.prior = MoGParticlePrior(
                num_particles=self.recipe.num_particles,
                z_dim=self.recipe.z_dim,
                sigma=float(self.spec["prior"]["sigma"]),
                standardize=False,
                init_std=1.0,
                device=self.device,
                dtype=torch.float32,
                learnable=True,
                generator=prior_rng,
            )
            init.deterministic_orthogonal_(self.G, seed=self.seed + 1)
            init.deterministic_orthogonal_(self.D, seed=self.seed + 2)
            init.deterministic_orthogonal_(self.prior, seed=self.seed + 3)
            self.recipe.apply_prior_policy(self.prior)
        ema_critic = None if self.recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS else deepcopy(self.D)
        self.opt_g, self.opt_d = self.recipe.make_optimizers(self.G, self.D, self.prior, ema_critic=ema_critic)
        self.base_rates = [[g["lr"] for g in opt.param_groups] for opt in (self.opt_g, self.opt_d)]
        self.loss = self.recipe.make_loss()
        self.regularizer = self.recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
        self.penalty = self.recipe.make_critic_penalty(self.opt_d, collect_stats=True)
        bind_formulation_records(self.recipe, self.opt_d, self.loss, self.regularizer, generator=self.G)

        def _dev_gen(tag: str) -> torch.Generator:
            return torch.Generator(device=self.device).manual_seed(_seed_int(tag, self.seed))

        policy_streams = {
            "latent_generator": _dev_gen("law5a:latent"),
            "penalty_generator": _dev_gen("law5a:penalty"),
            "eval_generator": _dev_gen("law5a:policy_eval"),
            "noise_generator": _dev_gen("law5a:output_noise"),
        }
        self.policy = UpdatePolicy(
            self.recipe,
            self.G,
            self.D,
            prior=self.prior,
            generator_optimizer=self.opt_g,
            critic_optimizer=self.opt_d,
            row_semantics="independent",
            seed=self.seed,
            penalty=self.penalty,
            streams=policy_streams,
        )
        self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5a:data", self.seed))
        self.mask_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5a:mask", self.seed))
        self.gen_data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5a:gen_data", self.seed))
        self.gen_mask_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5a:gen_mask", self.seed))
        self.prior_noise_rng = _dev_gen("law5a:pnoise")
        self.input_noise_rng = _dev_gen("law5a:inoise")
        self.noisy_critic = InputNoise(self.D, generator=self.input_noise_rng)
        self.eval_rng = _dev_gen("law5a:eval")
        self.eval_noise_rng = _dev_gen("law5a:eval_noise")
        self.eval_target_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5a:eval_target", self.seed))

    @property
    def completed_steps(self) -> int:
        return int(self.policy.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _sample_prior(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        gen = self.policy.latent_generator if generator is None else generator
        ngen = self.prior_noise_rng if noise_generator is None else noise_generator
        if isinstance(self.prior, (MoGParticlePrior, ManipulatedPrior)):
            return self.prior.sample(batch_size, generator=gen, noise_generator=ngen)
        return self.prior.sample(batch_size, generator=gen)

    def _generate_complete(self, z: torch.Tensor) -> torch.Tensor:
        x = self.G(z)
        if getattr(self.prior, "postprocesses_generated", False):
            x = self.prior.postprocess_generated(x)
        return x

    def _draw_masked_batch(
        self,
        batch_size: int,
        data_rng: torch.Generator,
        mask_rng: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Complete real samples are masked immediately; complete real vectors never enter D or G.
        raw_cpu = sample_law5a_complete(batch_size, data_rng, device="cpu")
        mask_cpu = sample_law5a_masks(batch_size, mask_rng, device="cpu")
        obs_cpu = raw_cpu * mask_cpu
        step_hash = hashlib.sha256(obs_cpu.numpy().tobytes() + mask_cpu.numpy().tobytes()).digest()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + step_hash
        ).hexdigest()
        return obs_cpu.to(self.device), mask_cpu.to(self.device)

    def _critic_update(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, Any]:
        x_real_obs, mask_d = self._draw_masked_batch(batch_size, self.data_rng, self.mask_rng)
        noise = self.policy.begin_step(x_real_obs, execution_limit=self.limit)
        self.noisy_critic.std = 0.0 if noise is None else noise.input_sigma
        self.D.train()
        self.G.eval()
        with torch.no_grad():
            z_d, _ = self._sample_prior(batch_size)
            x_fake_obs = self._generate_complete(z_d) * mask_d
        self.policy.observe_support(z_d)
        self.policy.observe_critic_pair(x_real_obs, x_fake_obs)
        d_real = self.noisy_critic(x_real_obs, mask_d)
        d_fake = self.noisy_critic(x_fake_obs, mask_d)
        loss_adv_d = self.loss.d_loss(d_real, d_fake)
        reg_d = self.penalty(self.noisy_critic, x_real_obs, x_fake_obs, mask_d)
        self.opt_d.zero_grad(set_to_none=True)
        self.policy.before_critic_backward()
        (loss_adv_d + reg_d).backward()
        self.opt_d.step()
        self.policy.after_critic_step()
        return loss_adv_d, reg_d, noise

    def _generator_update(
        self, batch_size: int, loss_adv_d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_prior = unwrap_prior(self.prior)
        x_real_g_obs, mask_g = self._draw_masked_batch(batch_size, self.gen_data_rng, self.gen_mask_rng)
        with critic_g_step_mode(self.D):
            self.G.train()
            z_g, idx_g = self._sample_prior(batch_size)
            x_fake_clean = self._generate_complete(z_g)
            x_fake_obs = x_fake_clean * mask_g
            self.policy.observe_sampled_rows(idx_g)
            if hasattr(self.opt_g, "bind_origin_sample"):
                self.opt_g.bind_origin_sample(x_fake_obs)
            fake_score = self.noisy_critic(x_fake_obs, mask_g)
            real_score = self.noisy_critic(x_real_g_obs, mask_g)
            loss_adv = self.loss.g_loss(fake_score, real_score)
            prior_reg = self.recipe.prior_regularization(base_prior.z, regularizer=self.regularizer, prior=self.prior)
            loss_g = loss_adv + prior_reg
            if isinstance(self.prior, ManipulatedPrior) and self.prior.has_regularizer:
                loss_g = loss_g + self.prior.regularize(
                    base_prior.z, sampled_codes=z_g, indices=idx_g, generated=x_fake_obs, logits=fake_score
                )
            self.opt_g.zero_grad(set_to_none=True)
            self.policy.before_generator_backward()
            if self.recipe.constraint_geometry_mode != "none":
                constraint_geometry_backward(loss_g, self.opt_g, (loss_adv,))
            else:
                loss_g.backward()
            self.policy.after_generator_backward(loss_gan=loss_adv.detach(), loss_critic=loss_adv_d.detach())
            self.opt_g.step()
            self.policy.after_generator_step()
        return loss_g, loss_adv, prior_reg

    def step(self) -> dict[str, Any]:
        if self.completed_steps >= self.limit:
            raise RuntimeError("declared Law 5A execution cap reached")
        batch_size = int(self.recipe.batch_size)
        modes = [(m, m.training) for root in (self.G, self.D) for m in root.modules()]
        try:
            with torch.autograd.set_multithreading_enabled(False):
                loss_adv_d, reg_d, _ = self._critic_update(batch_size)
                loss_g, loss_adv, prior_reg = self._generator_update(batch_size, loss_adv_d)
                self.policy.finish_step()
        except Exception:
            self.policy.abort_step()
            raise
        finally:
            for mod, flag in modes:
                mod.training = flag

        vals = torch.stack((loss_adv_d, reg_d, loss_g, loss_adv, prior_reg)).detach().tolist()
        self.last_losses = {
            "loss_d": float(vals[0]),
            "reg_d": float(vals[1]),
            "loss_g": float(vals[2]),
            "loss_adv": float(vals[3]),
            "prior_reg": float(vals[4]),
        }
        if not all(math.isfinite(v) for v in self.last_losses.values()):
            raise FloatingPointError("nonfinite Law 5A masked observation update")
        return {"step": self.completed_steps, **self.last_losses}

    @torch.no_grad()
    def observe(self, n: int = 2048, seed: int | None = 10000) -> dict[str, Any]:
        modes = [(m, m.training) for root in (self.G, self.D, self.prior) for m in root.modules()]
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        try:
            self.G.eval()
            self.D.eval()
            self.prior.eval()
            with torch.random.fork_rng(devices=devices):
                if self._public_components and seed is None:
                    eval_gen, eval_noise, ref_gen = self.eval_rng, self.eval_noise_rng, self.eval_target_rng
                else:
                    s = 10000 if seed is None else int(seed)
                    eval_gen = torch.Generator(device=self.device).manual_seed(
                        _seed_int(f"law5a:eval_z:{s}", self.seed)
                    )
                    eval_noise = torch.Generator(device=self.device).manual_seed(
                        _seed_int(f"law5a:eval_n:{s}", self.seed)
                    )
                    ref_gen = torch.Generator(device="cpu").manual_seed(_seed_int(f"law5a:eval_ref:{s}", self.seed))
                z, _ = self._sample_prior(int(n), generator=eval_gen, noise_generator=eval_noise)
                samples = self._generate_complete(z)
                reference = sample_law5a_complete(min(int(n), 1024), ref_gen, device="cpu")
                return score_fl_law5a_masked_obs_recovery(samples, reference=reference)
        finally:
            for mod, flag in modes:
                mod.training = flag

    def _rng_map(self) -> dict[str, torch.Generator]:
        return {
            "data_rng": self.data_rng,
            "mask_rng": self.mask_rng,
            "gen_data_rng": self.gen_data_rng,
            "gen_mask_rng": self.gen_mask_rng,
            "prior_noise_rng": self.prior_noise_rng,
            "input_noise_rng": self.input_noise_rng,
            "eval_rng": self.eval_rng,
            "eval_noise_rng": self.eval_noise_rng,
            "eval_target_rng": self.eval_target_rng,
        }

    def state_dict(self) -> dict[str, Any]:
        return deepcopy({
            "schema": VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "limit": self.limit,
            "policy": self.policy.state_dict(),
            "prior": self.prior.state_dict(),
            "penalty": self.penalty.state_dict() if hasattr(self.penalty, "state_dict") else None,
            "regularizer": self.regularizer.state_dict() if hasattr(self.regularizer, "state_dict") else None,
            "rngs": {name: gen.get_state().cpu().clone() for name, gen in self._rng_map().items()},
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "last_losses": dict(self.last_losses),
        })

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema") != VERSION or state.get("task_id") != self.task_id:
            raise ValueError("Law 5A checkpoint identity mismatch")
        self.policy.load_state_dict(state["policy"])
        self.prior.load_state_dict(state["prior"])
        if state.get("penalty") is not None and hasattr(self.penalty, "load_state_dict"):
            self.penalty.load_state_dict(state["penalty"])
        if state.get("regularizer") is not None and hasattr(self.regularizer, "load_state_dict"):
            self.regularizer.load_state_dict(state["regularizer"])
        for name, gen in self._rng_map().items():
            gen.set_state(state["rngs"][name].detach().to(device="cpu", dtype=torch.uint8).clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self.last_losses = dict(state.get("last_losses", {}))


class Law5BSubspaceFixture:
    """Public ``GANTrainer`` fixture for ``fl_law5b_intrinsic_subspace_d64``."""

    api_components = (
        "particlegan.GANTrainer",
        "particlegan.Recipe",
        "particlegan.MoGParticlePrior",
        "particlegan.init.deterministic_orthogonal_",
    )

    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        recipe_name: str | None = None,
        max_steps: int | None = None,
        components: Any = None,
    ):
        self.task_id = "fl_law5b_intrinsic_subspace_d64"
        self.spec = deepcopy(SPECS[self.task_id])
        self.case = _case_dict(self.task_id)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)
        if self.limit < 1 or self.limit > int(self.spec["steps"]):
            raise ValueError("max_steps must be within declared Law 5B budget")

        self._batch_sequence_sha256 = hashlib.sha256(b"").hexdigest()
        if components is not None:
            self.recipe = components.recipe
            g_mod = components.construct(
                lambda: build_models_for_spec(self.spec)[0], component="generator"
            ).to(self.device)
            d_mod = components.construct(
                lambda: build_models_for_spec(self.spec)[1], component="discriminator"
            ).to(self.device)
            self.trainer = components.build_trainer(g_mod, d_mod, max_steps=self.limit)
            self.data_rng = components.streams.generator("data", component="target", purpose="training", device="cpu")
        else:
            self.recipe = _resolve_recipe(self.spec, recipe_name=recipe_name, max_steps=self.limit)
            with construction_rng(self.seed, self.device):
                g_mod, d_mod = build_models_for_spec(self.spec)
            g_mod, d_mod = g_mod.to(self.device), d_mod.to(self.device)
            init.deterministic_orthogonal_(g_mod, seed=self.seed + 1)
            init.deterministic_orthogonal_(d_mod, seed=self.seed + 2)
            prior_rng = torch.Generator(device=self.device).manual_seed(_seed_int("law5b:prior_loc", self.seed))
            prior = MoGParticlePrior(
                num_particles=self.recipe.num_particles,
                z_dim=self.recipe.z_dim,
                sigma=float(self.spec["prior"]["sigma"]),
                standardize=False,
                init_std=1.0,
                device=self.device,
                dtype=torch.float32,
                learnable=True,
                generator=prior_rng,
            )
            init.deterministic_orthogonal_(prior, seed=self.seed + 3)
            self.recipe.apply_prior_policy(prior)
            def _gen(tag: str) -> torch.Generator:
                return torch.Generator(device=self.device).manual_seed(_seed_int(tag, self.seed))

            self.trainer = GANTrainer(
                self.recipe,
                g_mod,
                d_mod,
                prior=prior,
                seed=self.seed,
                max_steps=self.limit,
                latent_generator=_gen("law5b:latent"),
                prior_noise_generator=_gen("law5b:pnoise"),
                penalty_generator=_gen("law5b:penalty"),
                noise_generator=_gen("law5b:output"),
                input_noise_generator=_gen("law5b:input"),
                model_generator=_gen("law5b:model"),
                eval_generator=_gen("law5b:eval"),
                require_latent_damping=self.recipe.latent_damping_max_rate > 0,
            )
            self.data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("law5b:data", self.seed))

        self.metadata = {
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "exact_continuation": True,
                "owner": "GANTrainer.state_dict + caller data_rng",
            }
        }

    @property
    def completed_steps(self) -> int:
        return int(self.trainer.completed_steps)

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        if self.completed_steps >= self.limit:
            raise RuntimeError("declared Law 5B execution cap reached")
        batch_cpu = sample_law5b_target(int(self.recipe.batch_size), self.data_rng, device="cpu")
        step_hash = hashlib.sha256(batch_cpu.numpy().tobytes()).digest()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + step_hash
        ).hexdigest()
        return self.trainer.step(batch_cpu.to(self.device))

    @torch.no_grad()
    def observe(self, n: int = 2048, seed: int | None = 10000) -> dict[str, Any]:
        s = 10000 if seed is None else int(seed)
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            sample_stream = torch.Generator(device=self.device).manual_seed(_seed_int(f"law5b:eval_s:{s}", self.seed))
            ref_stream = torch.Generator(device="cpu").manual_seed(_seed_int(f"law5b:eval_ref:{s}", self.seed))
            samples = self.trainer.sample(int(n), output_noise=False, generator=sample_stream)
            reference = sample_law5b_target(max(int(n), 1024), ref_stream, device="cpu")
            return score_fl_law5b_intrinsic_subspace_d64(samples, reference=reference)

    def state_dict(self) -> dict[str, Any]:
        return deepcopy({
            "schema": VERSION,
            "task_id": self.task_id,
            "seed": self.seed,
            "limit": self.limit,
            "trainer": self.trainer.state_dict(),
            "data_rng": self.data_rng.get_state().clone(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
        })

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema") != VERSION or state.get("task_id") != self.task_id:
            raise ValueError("Law 5B checkpoint identity mismatch")
        self.trainer.load_state_dict(state["trainer"])
        self.data_rng.set_state(state["data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str | None = None,
    max_steps: int | None = None,
    components: Any = None,
) -> Law5AMaskedFixture | Law5BSubspaceFixture:
    if case_id == "fl_law5a_masked_obs_recovery":
        return Law5AMaskedFixture(
            device=device,
            seed=seed,
            recipe_name=recipe_name,
            max_steps=max_steps,
            components=components,
        )
    if case_id == "fl_law5b_intrinsic_subspace_d64":
        return Law5BSubspaceFixture(
            device=device,
            seed=seed,
            recipe_name=recipe_name,
            max_steps=max_steps,
            components=components,
        )
    raise ValueError(f"unknown Law 5 API case: {case_id!r}")
