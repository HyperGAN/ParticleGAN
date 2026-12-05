"""Public-API Global-Minima GAN benchmarks (`global_minima_algebraic_net` & `global_minima_lp_polytope`).

Two fast, strictly public-API (unmodified ``GANTrainer`` + ``Recipe`` + ``MoGParticlePrior``)
benchmarks where the true global minimum is provably computable and verifiable to machine
precision (zero custom solver loops, zero host-side training repairs):

1. ``global_minima_algebraic_net``:
   Exact minimal-capacity algebraic & continuous set-operations manifold:
     u = (u_1, u_2) ~ N(0, I_2),
     X = (u_1, u_2, u_1 + u_2, max(u_1, u_2), min(u_1, u_2), |u_1 - u_2|) in R^6.
   On {0, 1}^2, (max, min, |u_1 - u_2|) are exact Boolean set (union, intersection,
   symmetric difference) alongside addition u_1 + u_2. On unbounded continuous R^2,
   lookup-table memorization is impossible, while a provably minimal plain 2-layer ReLU
   generator ``Linear(2, 4) -> ReLU -> Linear(4, 6)`` (42 trainable parameters, H* = 4)
   admits an explicit closed-form weight vector ``theta*`` achieving exact 0.000000
   algebraic error across all of R^2 (invariant to any invertible affine reparameterization
   of the learned MoG prior). Killing even one of the 4 ReLU units traps optimization in
   a spurious local minimum where zero algebraic error is mathematically impossible.

2. ``global_minima_lp_polytope``:
   Computable-optimum Linear Program (LP) solution-manifold benchmark inspired by the
   classic Stigler Diet LP (where linear optimization over convex constraints always snaps
   to extreme corner vertices rather than interior averages):
     c = (cos theta, sin theta) ~ Unif(S^1),
     x*(c) = argmin_{A x <= b} c^T x   (verified to < 1e-10 via HiGHS ``scipy.optimize.linprog``),
     X = (c_1, c_2, x*_1(c), x*_2(c)) in R^4
   over a strictly convex, asymmetric 6-vertex polytope P = {x in R^2 : A x <= b}.
   Every live GAN output (c_hat, x_hat) is graded by exact LP global-optimality certificates:
   primal feasibility violation, absolute LP optimality gap |c_tilde^T x_hat - p*(c_tilde)|,
   optimal-vertex recovery error, cost-sphere uniformity, and 6/6 vertex normal-cone mass TV.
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
    DEFAULT_RECIPE,
    GANTrainer,
    MoGParticlePrior,
    Recipe,
    get_recipe,
    init,
    unwrap_prior,
)

from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "global-minima-v1"

TASKS: tuple[str, ...] = (
    "global_minima_algebraic_net",
    "global_minima_lp_polytope",
)

# ---------------------------------------------------------------------------
# Frozen Geometry Constants
# ---------------------------------------------------------------------------

ALGEBRAIC_IN_DIM: int = 2
ALGEBRAIC_HIDDEN_DIM: int = 4  # Provably minimal ReLU width over unbounded R^2
ALGEBRAIC_OUT_DIM: int = 6

# Strictly convex asymmetric 6-vertex polytope P = {x in R^2 : A x <= b} in CCW order.
LP_VERTICES_TUPLE: tuple[tuple[float, float], ...] = (
    (1.2, 0.0),
    (0.7, 1.0),
    (-0.5, 1.1),
    (-1.3, 0.2),
    (-0.6, -1.0),
    (0.5, -0.8),
)
LP_NUM_VERTICES: int = len(LP_VERTICES_TUPLE)
LP_HIT_RADIUS: float = 0.25
LP_HIT_FEAS_TOL: float = 0.15


def _build_lp_polytope_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive exact unit outward edge normals A, RHS b, and normal-cone probabilities pi*."""
    verts = np.asarray(LP_VERTICES_TUPLE, dtype=np.float64)
    n = len(verts)
    normals = np.zeros((n, 2), dtype=np.float64)
    rhs = np.zeros((n,), dtype=np.float64)
    for k in range(n):
        v_cur = verts[k]
        v_nxt = verts[(k + 1) % n]
        edge = v_nxt - v_cur
        # Outward normal for CCW polygon is 90-deg clockwise rotation of edge.
        outward = np.array([edge[1], -edge[0]], dtype=np.float64)
        norm = float(np.linalg.norm(outward))
        if norm <= 1e-12:
            raise ValueError(f"degenerate polytope edge {k}")
        a_k = outward / norm
        b_k = float(np.dot(a_k, v_cur))
        # Verify strict convexity: every other vertex lies strictly inside or on edge.
        margins = verts @ a_k - b_k
        if float(np.max(margins)) > 1e-12:
            raise ValueError(f"polytope vertex violates half-space {k}: max margin {np.max(margins)}")
        normals[k] = a_k
        rhs[k] = b_k

    # Exterior turning angle at vertex v_k equals the angular width of its optimality normal cone
    # N_P(v_k) = cone(a_{k-1}, a_k) (so -c in N_P(v_k) has angular span arccos(a_{k-1} . a_k)).
    cone_angles = np.zeros((n,), dtype=np.float64)
    for k in range(n):
        a_prev = normals[(k - 1) % n]
        a_curr = normals[k]
        cos_ang = float(np.clip(np.dot(a_prev, a_curr), -1.0, 1.0))
        cross_ang = float(a_prev[0] * a_curr[1] - a_prev[1] * a_curr[0])
        if cross_ang <= 1e-9:
            raise ValueError(f"polytope is not strictly convex at vertex {k}")
        cone_angles[k] = math.acos(cos_ang)
    if not math.isclose(float(cone_angles.sum()), 2.0 * math.pi, rel_tol=0.0, abs_tol=1e-11):
        raise ValueError("polytope exterior angles failed to sum to 2*pi")
    cone_probs = cone_angles / (2.0 * math.pi)
    return verts, normals, rhs, cone_probs


_LP_VERTS_NP, _LP_A_NP, _LP_B_NP, _LP_CONE_PROBS_NP = _build_lp_polytope_geometry()
LP_VERTICES_TENSOR = torch.tensor(_LP_VERTS_NP, dtype=torch.float32)
LP_A_TENSOR = torch.tensor(_LP_A_NP, dtype=torch.float32)
LP_B_TENSOR = torch.tensor(_LP_B_NP, dtype=torch.float32)
LP_CONE_PROBS_TENSOR = torch.tensor(_LP_CONE_PROBS_NP, dtype=torch.float32)

# Fixed 16 unit projection directions in R^2 for deterministic sliced W1 scoring.
_SW1_ANGLES = torch.linspace(0.0, math.pi, 17, dtype=torch.float32)[:-1]
_SW1_DIRS_2D = torch.stack((torch.cos(_SW1_ANGLES), torch.sin(_SW1_ANGLES)), dim=1)

# ---------------------------------------------------------------------------
# Frozen Task Specs & Pre-Registered Thresholds
# ---------------------------------------------------------------------------

THRESHOLDS: dict[str, list[list[Any]]] = {
    "global_minima_algebraic_net": [
        ["finite_fraction", "==", 1.0],
        ["algebraic_rms_err", "<=", 0.06],
        ["algebraic_p99_err", "<=", 0.18],
        ["input_mean_err", "<=", 0.12],
        ["input_cov_err", "<=", 0.25],
        ["input_sw1", "<=", 0.12],
        ["quadrant_mass_tv", "<=", 0.10],
    ],
    "global_minima_lp_polytope": [
        ["finite_fraction", "==", 1.0],
        ["cost_norm_rms_err", "<=", 0.08],
        ["cost_angle_ks", "<=", 0.08],
        ["lp_feas_violation_mean", "<=", 0.04],
        ["lp_feas_violation_p95", "<=", 0.12],
        ["lp_abs_opt_gap_mean", "<=", 0.06],
        ["lp_vertex_rms_err", "<=", 0.15],
        ["vertices_covered", "==", LP_NUM_VERTICES],
        ["vertex_mass_tv", "<=", 0.10],
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "global_minima_algebraic_net": {
        "task_id": "global_minima_algebraic_net",
        "case_id": "api-global-minima-algebraic-net",
        "kind": "global_minima_algebraic_net",
        "title": "Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network",
        "goal": (
            "Converge an unmodified GANTrainer with a provably minimal 42-parameter "
            "2-layer ReLU generator (Linear(2,4)->ReLU->Linear(4,6)) to the exact zero-error "
            "global minimum of X = (u1, u2, u1+u2, max(u1,u2), min(u1,u2), |u1-u2|) for "
            "u ~ N(0, I_2) across five final clean live checks."
        ),
        "target": (
            "Continuous 6D algebraic & set-operations manifold "
            "(u1, u2, u1+u2, max(u1,u2), min(u1,u2), |u1-u2|) with u ~ N(0, I_2)."
        ),
        "execution_path": "public_trainer",
        "resources": {
            "num_particles": 128,
            "z_dim": 2,
            "batch_size": 128,
        },
        "prior": {
            "kind": "mog",
            "sigma": 0.25,
            "standardize": False,
        },
        "model": {
            "family": "minimal_algebraic_relu_4",
            "generator_hidden": ALGEBRAIC_HIDDEN_DIM,
            "generator_out_dim": ALGEBRAIC_OUT_DIM,
            "discriminator_hidden": 64,
            "discriminator_layers": 2,
            "discriminator_fourier": 2,
        },
        "steps": 3000,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
    "global_minima_lp_polytope": {
        "task_id": "global_minima_lp_polytope",
        "case_id": "api-global-minima-lp-polytope",
        "kind": "global_minima_lp_polytope",
        "title": "Global Minima: Computable 6-Vertex Linear Program Polytope Manifold",
        "goal": (
            "Converge an unmodified GANTrainer to the exact HiGHS-verified LP solution "
            "manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 over a strictly convex asymmetric "
            "6-vertex polytope with near-zero primal feasibility violation, near-zero LP "
            "optimality gap, crisp 6/6 vertex recovery, and accurate normal-cone mass TV "
            "across five final clean live checks."
        ),
        "target": (
            "Exact LP solution pairs (c, x*(c)) in R^4 with c ~ Unif(S^1) and "
            "x*(c) = argmin_{Ax<=b} c^T x over a 6-vertex asymmetric convex polytope."
        ),
        "execution_path": "public_trainer",
        "resources": {
            "num_particles": 128,
            "z_dim": 4,
            "batch_size": 128,
        },
        "prior": {
            "kind": "mog",
            "sigma": 0.1,
            "standardize": False,
        },
        "model": {
            "family": "simple_mlp_lp_polytope",
            "generator_hidden": 64,
            "generator_layers": 2,
            "out_dim": 4,
            "discriminator_hidden": 64,
            "discriminator_layers": 2,
            "discriminator_fourier": 2,
            "vertices": [list(v) for v in LP_VERTICES_TUPLE],
        },
        "steps": 3000,
        "eval_samples": 4096,
        "observations": 24,
        "minimum_stable_checks": 5,
        "sampling_law": "public_prior_without_output_noise",
        "view_kind": "vector",
    },
}

_CASE_TO_KIND: dict[str, str] = {spec["case_id"]: kind for kind, spec in SPECS.items()}


def _seed_int(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"api_global_minima:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Exact Minimal-Capacity Neural Network & Analytic Global-Minimum Oracle
# ---------------------------------------------------------------------------

class MinimalAlgebraicReLUGenerator(nn.Module):
    """Exact minimal-capacity 2-layer ReLU generator (2 -> 4 -> 6, 42 parameters).

    Uses strictly standard ``nn.Linear`` + ``nn.ReLU`` layers so
    ``particlegan.init.deterministic_orthogonal_`` initializes every parameter natively.
    """

    def __init__(self, z_dim: int = ALGEBRAIC_IN_DIM) -> None:
        super().__init__()
        if int(z_dim) != ALGEBRAIC_IN_DIM:
            raise ValueError(f"MinimalAlgebraicReLUGenerator requires z_dim=={ALGEBRAIC_IN_DIM}, got {z_dim}")
        self.net = nn.Sequential(
            nn.Linear(ALGEBRAIC_IN_DIM, ALGEBRAIC_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(ALGEBRAIC_HIDDEN_DIM, ALGEBRAIC_OUT_DIM),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


@torch.no_grad()
def load_exact_algebraic_oracle_(generator: MinimalAlgebraicReLUGenerator) -> MinimalAlgebraicReLUGenerator:
    """Write the exact closed-form global-minimum weights theta* (0.000000 error on R^2)."""
    fc1 = generator.net[0]
    fc2 = generator.net[2]
    assert isinstance(fc1, nn.Linear) and isinstance(fc2, nn.Linear)
    w1 = torch.tensor(
        [
            [1.0, 1.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
        ],
        dtype=fc1.weight.dtype,
        device=fc1.weight.device,
    )
    w2 = torch.tensor(
        [
            [0.5, -0.5, 0.5, -0.5],  # u1
            [0.5, -0.5, -0.5, 0.5],  # u2
            [1.0, -1.0, 0.0, 0.0],   # u1 + u2
            [0.5, -0.5, 0.5, 0.5],   # max(u1, u2)
            [0.5, -0.5, -0.5, -0.5], # min(u1, u2)
            [0.0, 0.0, 1.0, 1.0],    # |u1 - u2|
        ],
        dtype=fc2.weight.dtype,
        device=fc2.weight.device,
    )
    fc1.weight.copy_(w1)
    fc1.bias.zero_()
    fc2.weight.copy_(w2)
    fc2.bias.zero_()
    return generator


def algebraic_exact_outputs(u: torch.Tensor) -> torch.Tensor:
    """Map u = (u1, u2) -> (u1, u2, u1+u2, max(u1,u2), min(u1,u2), |u1-u2|) exactly."""
    u1 = u[:, 0]
    u2 = u[:, 1]
    return torch.stack(
        (
            u1,
            u2,
            u1 + u2,
            torch.maximum(u1, u2),
            torch.minimum(u1, u2),
            torch.abs(u1 - u2),
        ),
        dim=-1,
    )


def sample_algebraic_target(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample exact 6D algebraic & set-operations manifold tuples with u ~ N(0, I_2)."""
    u = torch.randn((int(n), ALGEBRAIC_IN_DIM), generator=generator, device=generator.device, dtype=torch.float32)
    return algebraic_exact_outputs(u).to(device)


# ---------------------------------------------------------------------------
# Exact HiGHS-Verified Linear Program Solver & Polytope Target Sampler
# ---------------------------------------------------------------------------

def solve_lp_highs(c_vec: np.ndarray | list[float] | tuple[float, float]) -> tuple[np.ndarray, float]:
    """Solve min_{A x <= b} c^T x directly via SciPy's HiGHS simplex/interior-point LP solver."""
    from scipy.optimize import linprog

    c_arr = np.asarray(c_vec, dtype=np.float64).reshape(2)
    res = linprog(
        c_arr,
        A_ub=_LP_A_NP,
        b_ub=_LP_B_NP,
        bounds=(None, None),
        method="highs",
    )
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS LP solver failed on c={c_arr.tolist()}: {res.message}")
    return np.asarray(res.x, dtype=np.float64), float(res.fun)


_HIGHS_VERIFIED: bool = False


def verify_lp_polytope_with_highs(*, num_angles: int = 360) -> dict[str, float]:
    """Verify exact vertex optimality & normal-cone table against HiGHS to < 1e-10."""
    global _HIGHS_VERIFIED
    angles = np.linspace(-math.pi, math.pi, int(num_angles), endpoint=False) + 1e-4
    max_obj_diff = 0.0
    max_x_diff = 0.0
    hits = np.zeros(LP_NUM_VERTICES, dtype=np.int64)
    for ang in angles:
        c = np.array([math.cos(float(ang)), math.sin(float(ang))], dtype=np.float64)
        x_highs, fun_highs = solve_lp_highs(c)
        vals = _LP_VERTS_NP @ c
        k_star = int(np.argmin(vals))
        x_exact = _LP_VERTS_NP[k_star]
        fun_exact = float(vals[k_star])
        max_obj_diff = max(max_obj_diff, abs(fun_highs - fun_exact))
        max_x_diff = max(max_x_diff, float(np.linalg.norm(x_highs - x_exact)))
        hits[k_star] += 1
    if max_obj_diff > 1e-10 or max_x_diff > 1e-9 or int((hits > 0).sum()) != LP_NUM_VERTICES:
        raise RuntimeError(
            f"LP polytope HiGHS verification failed: obj_diff={max_obj_diff:.2e}, "
            f"x_diff={max_x_diff:.2e}, covered={int((hits > 0).sum())}/{LP_NUM_VERTICES}"
        )
    _HIGHS_VERIFIED = True
    return {
        "max_obj_diff": float(max_obj_diff),
        "max_x_diff": float(max_x_diff),
        "vertices_hit": float(int((hits > 0).sum())),
    }


def solve_lp_batch_exact(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorized LP solution (x*(c), p*(c), vertex_idx) on P = conv(LP_VERTICES)."""
    c_f64 = c.detach().to(device="cpu", dtype=torch.float64)
    verts_f64 = torch.tensor(_LP_VERTS_NP, dtype=torch.float64)
    objectives = c_f64 @ verts_f64.T  # (N, V)
    p_star, v_idx = objectives.min(dim=1)
    x_star = verts_f64[v_idx]
    return x_star.to(device=c.device, dtype=c.dtype), p_star.to(device=c.device, dtype=c.dtype), v_idx.to(c.device)


def sample_lp_polytope_target(
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample exact LP global-minimum pairs (c, x*(c)) in R^4 with c ~ Unif(S^1)."""
    theta = (
        torch.rand((int(n),), generator=generator, device=generator.device, dtype=torch.float32)
        * (2.0 * math.pi)
        - math.pi
    )
    c = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
    x_star, _, _ = solve_lp_batch_exact(c)
    return torch.cat((c, x_star), dim=-1).to(device)


def sample_target_for_kind(
    kind: str,
    n: int,
    generator: torch.Generator,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    if kind == "global_minima_algebraic_net":
        return sample_algebraic_target(n, generator, device=device)
    if kind == "global_minima_lp_polytope":
        return sample_lp_polytope_target(n, generator, device=device)
    raise ValueError(f"unsupported global_minima task kind: {kind!r}")


def build_models_for_spec(spec: dict[str, Any], *, z_dim: int | None = None) -> tuple[nn.Module, nn.Module]:
    model_cfg = spec["model"]
    family = model_cfg["family"]
    z_eff = int(spec["resources"]["z_dim"] if z_dim is None else z_dim)
    if family == "minimal_algebraic_relu_4":
        g = MinimalAlgebraicReLUGenerator(z_dim=z_eff)
        d = SimpleMLPDiscriminator(
            in_dim=int(model_cfg["generator_out_dim"]),
            hidden_dim=int(model_cfg["discriminator_hidden"]),
            n_hidden=int(model_cfg["discriminator_layers"]),
            fourier=int(model_cfg["discriminator_fourier"]),
        )
        return g, d
    if family == "simple_mlp_lp_polytope":
        out_dim = int(model_cfg["out_dim"])
        g = SimpleMLPGenerator(
            z_dim=z_eff,
            hidden_dim=int(model_cfg["generator_hidden"]),
            n_hidden=int(model_cfg["generator_layers"]),
            out_dim=out_dim,
        )
        d = SimpleMLPDiscriminator(
            in_dim=out_dim,
            hidden_dim=int(model_cfg["discriminator_hidden"]),
            n_hidden=int(model_cfg["discriminator_layers"]),
            fourier=int(model_cfg["discriminator_fourier"]),
        )
        return g, d
    raise ValueError(f"unsupported global_minima model family: {family!r}")


# ---------------------------------------------------------------------------
# Scoring Helpers & Threshold Verification
# ---------------------------------------------------------------------------

def _check_thresholds(metrics: dict[str, Any], kind: str) -> list[str]:
    failed: list[str] = []
    for name, op, bound in THRESHOLDS[kind]:
        val = metrics.get(name)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            failed.append(f"{name} {op} {bound}")
            continue
        ok = (
            val <= bound if op == "<=" else
            val >= bound if op == ">=" else
            val == bound if op == "==" else False
        )
        if not ok:
            failed.append(f"{name} {op} {bound}")
    return failed


def _sliced_w1_2d(x: torch.Tensor, ref: torch.Tensor) -> float:
    """Mean 1D Wasserstein-1 distance across 16 fixed evenly spaced directions in R^2."""
    dirs = _SW1_DIRS_2D.to(dtype=torch.float64)
    x_proj = (x.to(dtype=torch.float64) @ dirs.T).sort(dim=0).values
    r_proj = (ref.to(dtype=torch.float64) @ dirs.T).sort(dim=0).values
    if len(x_proj) != len(r_proj):
        q = torch.linspace(0.0, 1.0, min(len(x_proj), len(r_proj)), dtype=torch.float64)
        x_proj = torch.quantile(x_proj, q, dim=0)
        r_proj = torch.quantile(r_proj, q, dim=0)
    return float((x_proj - r_proj).abs().mean().item())


def _uniform_circle_ks(angles: torch.Tensor) -> float:
    """Exact 1-sample Kolmogorov-Smirnov distance against Unif(-pi, pi)."""
    u = ((angles.to(dtype=torch.float64) + math.pi) / (2.0 * math.pi)).clamp(0.0, 1.0)
    u_sorted = u.sort().values
    n = len(u_sorted)
    if n == 0:
        return 1.0
    grid_hi = torch.arange(1, n + 1, dtype=torch.float64) / n
    grid_lo = torch.arange(0, n, dtype=torch.float64) / n
    return float(torch.maximum((grid_hi - u_sorted).abs(), (u_sorted - grid_lo).abs()).max().item())


@torch.no_grad()
def score_global_minima_algebraic_net(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Score live samples from global_minima_algebraic_net against exact algebraic identities."""
    kind = "global_minima_algebraic_net"
    pts = samples.detach().cpu().float()
    if reference is None:
        ref_rng = torch.Generator(device="cpu").manual_seed(81001)
        ref = sample_algebraic_target(4096, ref_rng, device="cpu")
    else:
        ref = reference.detach().cpu().float()

    if pts.ndim != 2 or pts.shape[1] != ALGEBRAIC_OUT_DIM or len(pts) == 0:
        finite_frac = 0.0
        bad = True
    else:
        finite_mask = torch.isfinite(pts).all(dim=-1)
        finite_frac = float(finite_mask.float().mean().item())
        bad = not bool(finite_mask.all())

    if bad:
        metrics = {
            "finite_fraction": finite_frac,
            "algebraic_rms_err": 99.0,
            "algebraic_p99_err": 99.0,
            "add_rms_err": 99.0,
            "union_rms_err": 99.0,
            "inter_rms_err": 99.0,
            "symdiff_rms_err": 99.0,
            "input_mean_err": 99.0,
            "input_cov_err": 99.0,
            "input_sw1": 99.0,
            "quadrant_mass_tv": 1.0,
        }
        ref_u = ref[:512, :2]
        ref_v = torch.stack((ref[:512, 0] - ref[:512, 1], ref[:512, 5]), dim=-1)
        views = [
            {
                "kind": "scatter",
                "title": "Input support (u1, u2) vs N(0, I_2)",
                "target": ref_u,
                "samples": torch.zeros((2, 2)),
                "xlim": [-3.5, 3.5],
                "ylim": [-3.5, 3.5],
                "aspect": "equal",
                "xlabel": "u1",
                "ylabel": "u2",
                "caption": "nonfinite output",
            },
            {
                "kind": "scatter",
                "title": "Exact kink |u1 - u2| fold",
                "target": ref_v,
                "samples": torch.zeros((2, 2)),
                "xlim": [-4.5, 4.5],
                "ylim": [-0.5, 5.0],
                "xlabel": "u1 - u2",
                "ylabel": "y_symdiff",
                "caption": "nonfinite output",
            },
        ]
        failed = _check_thresholds(metrics, kind)
        return {"passed": not failed, "failed_bounds": failed, "metrics": metrics, "views": views}

    u = pts[:, :2]
    exact = algebraic_exact_outputs(u)
    resid = pts[:, 2:] - exact[:, 2:]  # (N, 4): add, max, min, |u1-u2|
    add_rms = float(torch.sqrt(torch.mean(resid[:, 0].double() ** 2)).item())
    union_rms = float(torch.sqrt(torch.mean(resid[:, 1].double() ** 2)).item())
    inter_rms = float(torch.sqrt(torch.mean(resid[:, 2].double() ** 2)).item())
    symdiff_rms = float(torch.sqrt(torch.mean(resid[:, 3].double() ** 2)).item())
    algebraic_rms = float(torch.sqrt(torch.mean(resid.double() ** 2)).item())
    max_per_sample = resid.abs().max(dim=-1).values.double()
    algebraic_p99 = float(torch.quantile(max_per_sample, 0.99).item())

    # Anti-collapse input distribution fidelity: u ~ N(0, I_2)
    u64 = u.double()
    u_mean = u64.mean(dim=0)
    input_mean_err = float(u_mean.norm().item())
    u_centered = u64 - u_mean.unsqueeze(0)
    u_cov = (u_centered.T @ u_centered) / max(len(u64), 1)
    input_cov_err = float((u_cov - torch.eye(2, dtype=torch.float64)).norm(p="fro").item())
    input_sw1 = _sliced_w1_2d(u, ref[:, :2])

    # 4 exact ReLU cone occupancy: (u1 + u2 >= 0, u1 - u2 >= 0) -> 4 quadrants, exact prob 0.25 each
    s_pos = (u64[:, 0] + u64[:, 1] >= 0.0).to(torch.long)
    d_pos = (u64[:, 0] - u64[:, 1] >= 0.0).to(torch.long)
    cone_idx = s_pos * 2 + d_pos
    cone_counts = torch.bincount(cone_idx, minlength=4).double()
    cone_probs = cone_counts / cone_counts.sum().clamp_min(1.0)
    quadrant_mass_tv = float(0.5 * (cone_probs - 0.25).abs().sum().item())

    metrics = {
        "finite_fraction": 1.0,
        "algebraic_rms_err": algebraic_rms,
        "algebraic_p99_err": algebraic_p99,
        "add_rms_err": add_rms,
        "union_rms_err": union_rms,
        "inter_rms_err": inter_rms,
        "symdiff_rms_err": symdiff_rms,
        "input_mean_err": input_mean_err,
        "input_cov_err": input_cov_err,
        "input_sw1": input_sw1,
        "quadrant_mass_tv": quadrant_mass_tv,
    }
    failed = _check_thresholds(metrics, kind)

    n_vis = min(512, len(pts), len(ref))
    ref_u = ref[:n_vis, :2]
    gen_u = pts[:n_vis, :2].clamp(-3.5, 3.5)
    ref_fold = torch.stack((ref[:n_vis, 0] - ref[:n_vis, 1], ref[:n_vis, 5]), dim=-1)
    gen_fold = torch.stack(
        ((pts[:n_vis, 0] - pts[:n_vis, 1]).clamp(-4.5, 4.5), pts[:n_vis, 5].clamp(-0.5, 5.0)),
        dim=-1,
    )
    views = [
        {
            "kind": "scatter",
            "title": "Input support (u1, u2) vs N(0, I_2)",
            "target": ref_u,
            "samples": gen_u,
            "xlim": [-3.5, 3.5],
            "ylim": [-3.5, 3.5],
            "aspect": "equal",
            "xlabel": "u1",
            "ylabel": "u2",
            "caption": f"sw1={input_sw1:.3f}, cov_err={input_cov_err:.3f}, q_tv={quadrant_mass_tv:.3f}",
        },
        {
            "kind": "scatter",
            "title": "Exact ReLU kink |u1 - u2| vs (u1 - u2)",
            "target": ref_fold,
            "samples": gen_fold,
            "xlim": [-4.5, 4.5],
            "ylim": [-0.5, 5.0],
            "xlabel": "u1 - u2",
            "ylabel": "y_symdiff (|u1 - u2|)",
            "caption": f"alg_rms={algebraic_rms:.4f}, p99={algebraic_p99:.4f}",
        },
    ]
    return {"passed": not failed, "failed_bounds": failed, "metrics": metrics, "views": views}


@torch.no_grad()
def score_global_minima_lp_polytope(
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Score live samples (c_hat, x_hat) against exact HiGHS-verified LP global optima."""
    kind = "global_minima_lp_polytope"
    pts = samples.detach().cpu().float()
    if reference is None:
        ref_rng = torch.Generator(device="cpu").manual_seed(81002)
        ref = sample_lp_polytope_target(4096, ref_rng, device="cpu")
    else:
        ref = reference.detach().cpu().float()

    if pts.ndim != 2 or pts.shape[1] != 4 or len(pts) == 0:
        finite_frac = 0.0
        bad = True
    else:
        finite_mask = torch.isfinite(pts).all(dim=-1)
        finite_frac = float(finite_mask.float().mean().item())
        bad = not bool(finite_mask.all())

    if bad:
        metrics = {
            "finite_fraction": finite_frac,
            "cost_norm_rms_err": 99.0,
            "cost_angle_ks": 1.0,
            "lp_feas_violation_mean": 99.0,
            "lp_feas_violation_p95": 99.0,
            "lp_abs_opt_gap_mean": 99.0,
            "lp_vertex_rms_err": 99.0,
            "vertices_covered": 0,
            "vertex_mass_tv": 1.0,
        }
        ref_angles = torch.atan2(ref[:512, 1], ref[:512, 0])
        ref_obj = (ref[:512, :2] * ref[:512, 2:]).sum(dim=-1)
        views = [
            {
                "kind": "scatter",
                "title": "LP Polytope optimal vertices x*(c)",
                "target": LP_VERTICES_TENSOR,
                "samples": torch.zeros((2, 2)),
                "xlim": [-1.8, 1.8],
                "ylim": [-1.6, 1.6],
                "aspect": "equal",
                "xlabel": "x1",
                "ylabel": "x2",
                "caption": "nonfinite output",
            },
            {
                "kind": "scatter",
                "title": "LP support function p*(theta) = c^T x",
                "target": torch.stack((ref_angles, ref_obj), dim=-1),
                "samples": torch.zeros((2, 2)),
                "xlim": [-3.2, 3.2],
                "ylim": [-2.0, 1.0],
                "xlabel": "cost angle theta",
                "ylabel": "c^T x",
                "caption": "nonfinite output",
            },
        ]
        failed = _check_thresholds(metrics, kind)
        return {"passed": not failed, "failed_bounds": failed, "metrics": metrics, "views": views}

    c_raw = pts[:, :2].double()
    x_hat = pts[:, 2:].double()
    c_norms = c_raw.norm(dim=-1)
    cost_norm_rms_err = float(torch.sqrt(torch.mean((c_norms - 1.0) ** 2)).item())
    c_unit = c_raw / c_norms.clamp_min(1e-8).unsqueeze(-1)
    angles = torch.atan2(c_unit[:, 1], c_unit[:, 0])
    cost_angle_ks = _uniform_circle_ks(angles)

    # Exact primal feasibility violation max(0, max_j (a_j^T x - b_j))
    a_f64 = torch.tensor(_LP_A_NP, dtype=torch.float64)
    b_f64 = torch.tensor(_LP_B_NP, dtype=torch.float64)
    ineq_margins = x_hat @ a_f64.T - b_f64.unsqueeze(0)  # (N, 6)
    feas_viol = torch.clamp(ineq_margins.max(dim=-1).values, min=0.0)
    lp_feas_violation_mean = float(feas_viol.mean().item())
    lp_feas_violation_p95 = float(torch.quantile(feas_viol, 0.95).item())

    # Exact LP global optimum x*(c_unit) and p*(c_unit)
    verts_f64 = torch.tensor(_LP_VERTS_NP, dtype=torch.float64)
    all_obj = c_unit @ verts_f64.T  # (N, 6)
    p_star, v_star_idx = all_obj.min(dim=-1)
    x_star = verts_f64[v_star_idx]

    achieved_obj = (c_unit * x_hat).sum(dim=-1)
    lp_abs_opt_gap_mean = float((achieved_obj - p_star).abs().mean().item())
    vertex_dist = (x_hat - x_star).norm(dim=-1)
    lp_vertex_rms_err = float(torch.sqrt(torch.mean(vertex_dist ** 2)).item())

    # Paired, feasible, exact optimal vertex hits & normal-cone TV
    valid_hit = (vertex_dist <= LP_HIT_RADIUS) & (feas_viol <= LP_HIT_FEAS_TOL)
    hit_counts = torch.zeros(LP_NUM_VERTICES, dtype=torch.long)
    if bool(valid_hit.any()):
        hit_counts = torch.bincount(v_star_idx[valid_hit], minlength=LP_NUM_VERTICES)
    n_total = len(pts)
    expected_probs = torch.tensor(_LP_CONE_PROBS_NP, dtype=torch.float64)
    min_required = torch.clamp((0.25 * n_total * expected_probs).floor().to(torch.long), min=20)
    vertices_covered = int((hit_counts >= min_required).sum().item())

    obs_probs = hit_counts.double() / float(n_total)
    miss_prob = max(0.0, 1.0 - float(obs_probs.sum().item()))
    vertex_mass_tv = float(0.5 * ((obs_probs - expected_probs).abs().sum().item() + miss_prob))

    metrics = {
        "finite_fraction": 1.0,
        "cost_norm_rms_err": cost_norm_rms_err,
        "cost_angle_ks": cost_angle_ks,
        "lp_feas_violation_mean": lp_feas_violation_mean,
        "lp_feas_violation_p95": lp_feas_violation_p95,
        "lp_abs_opt_gap_mean": lp_abs_opt_gap_mean,
        "lp_vertex_rms_err": lp_vertex_rms_err,
        "vertices_covered": vertices_covered,
        "vertex_mass_tv": vertex_mass_tv,
    }
    failed = _check_thresholds(metrics, kind)

    n_vis = min(512, len(pts), len(ref))
    # Show dense polytope boundary + vertices as scatter reference in Panel 1.
    edge_pts: list[torch.Tensor] = []
    t_edge = torch.linspace(0.0, 1.0, 40, dtype=torch.float32).unsqueeze(-1)
    for k in range(LP_NUM_VERTICES):
        v0 = LP_VERTICES_TENSOR[k]
        v1 = LP_VERTICES_TENSOR[(k + 1) % LP_NUM_VERTICES]
        edge_pts.append(v0 * (1.0 - t_edge) + v1 * t_edge)
    poly_outline = torch.cat(edge_pts, dim=0)

    ref_angles = torch.atan2(ref[:n_vis, 1], ref[:n_vis, 0])
    ref_p_star = (ref[:n_vis, :2] * ref[:n_vis, 2:]).sum(dim=-1)
    gen_angles = angles[:n_vis].float()
    gen_obj = achieved_obj[:n_vis].float().clamp(-2.0, 1.0)
    views = [
        {
            "kind": "scatter",
            "title": "Feasible polytope P & optimal vertices x*(c)",
            "target": poly_outline,
            "samples": pts[:n_vis, 2:].clamp(-1.8, 1.8),
            "xlim": [-1.8, 1.8],
            "ylim": [-1.6, 1.6],
            "aspect": "equal",
            "xlabel": "x1",
            "ylabel": "x2",
            "caption": (
                f"verts={vertices_covered}/{LP_NUM_VERTICES}, "
                f"feas={lp_feas_violation_mean:.4f}, tv={vertex_mass_tv:.3f}"
            ),
        },
        {
            "kind": "scatter",
            "title": "LP optimal support curve p*(theta) = c(theta)^T x",
            "target": torch.stack((ref_angles, ref_p_star), dim=-1),
            "samples": torch.stack((gen_angles, gen_obj), dim=-1),
            "xlim": [-3.2, 3.2],
            "ylim": [-2.0, 1.0],
            "xlabel": "cost angle theta",
            "ylabel": "c^T x",
            "caption": f"opt_gap={lp_abs_opt_gap_mean:.4f}, v_rms={lp_vertex_rms_err:.4f}",
        },
    ]
    return {"passed": not failed, "failed_bounds": failed, "metrics": metrics, "views": views}


def score_for_kind(
    kind: str,
    samples: torch.Tensor,
    *,
    reference: torch.Tensor | None = None,
) -> dict[str, Any]:
    if kind == "global_minima_algebraic_net":
        return score_global_minima_algebraic_net(samples, reference=reference)
    if kind == "global_minima_lp_polytope":
        return score_global_minima_lp_polytope(samples, reference=reference)
    raise ValueError(f"unsupported global_minima task kind: {kind!r}")


# ---------------------------------------------------------------------------
# Oracle PASS + Destructive FAIL Semantic Controls (Forked RNG, Pure CPU)
# ---------------------------------------------------------------------------

def oracle_controls() -> dict[str, dict[str, Any]]:
    """Verify both scorers pass genuine mathematical oracles and fail destructive controls."""
    if not _HIGHS_VERIFIED:
        verify_lp_polytope_with_highs()

    with torch.random.fork_rng(devices=[]):
        out: dict[str, dict[str, Any]] = {}

        def _rec(name: str, obs: dict[str, Any], expected: bool) -> None:
            out[name] = {
                "passed": bool(obs["passed"]),
                "expected_pass": bool(expected),
                "failed_bounds": list(obs["failed_bounds"]),
                "metrics": dict(obs["metrics"]),
            }

        # --- Task 1: global_minima_algebraic_net ---
        rng1 = torch.Generator(device="cpu").manual_seed(91001)
        u_eval = torch.randn((4096, 2), generator=rng1)
        oracle_g = load_exact_algebraic_oracle_(MinimalAlgebraicReLUGenerator())
        with torch.no_grad():
            y_oracle = oracle_g(u_eval)
        _rec("alg_oracle_planted_theta_pass", score_global_minima_algebraic_net(y_oracle), True)

        # Destructive 1A: Trivial origin collapse (0 algebraic error, collapsed support)
        _rec(
            "alg_zero_collapse_fail",
            score_global_minima_algebraic_net(torch.zeros((4096, 6))),
            False,
        )

        # Destructive 1B: Optimal linear OLS without ReLU kink
        lin_half = 0.5 * (u_eval[:, 0] + u_eval[:, 1])
        c_abs = 2.0 / math.sqrt(math.pi)
        y_linear = torch.stack(
            (
                u_eval[:, 0],
                u_eval[:, 1],
                u_eval[:, 0] + u_eval[:, 1],
                lin_half + 0.5 * c_abs,
                lin_half - 0.5 * c_abs,
                torch.full_like(lin_half, c_abs),
            ),
            dim=-1,
        )
        _rec("alg_linear_ols_no_kink_fail", score_global_minima_algebraic_net(y_linear), False)

        # Destructive 1C: Spurious local minimum with 1 dead ReLU neuron (3/4 cones active)
        dead_g = load_exact_algebraic_oracle_(MinimalAlgebraicReLUGenerator())
        with torch.no_grad():
            dead_g.net[2].weight[:, 3].zero_()
            y_dead = dead_g(u_eval)
        _rec("alg_dead_relu_3cone_fail", score_global_minima_algebraic_net(y_dead), False)

        # Destructive 1D: Non-finite injection
        y_nan = y_oracle.clone()
        y_nan[0, 3] = float("nan")
        _rec("alg_nonfinite_fail", score_global_minima_algebraic_net(y_nan), False)

        # --- Task 2: global_minima_lp_polytope ---
        rng2 = torch.Generator(device="cpu").manual_seed(91002)
        # Construct HiGHS-solved oracle batch (first 128 explicitly via HiGHS + vectorized remainder
        # already proven < 1e-10 identical to HiGHS by verify_lp_polytope_with_highs).
        lp_oracle = sample_lp_polytope_target(4096, rng2, device="cpu")
        for i in range(64):
            x_hi, _ = solve_lp_highs(lp_oracle[i, :2].numpy())
            lp_oracle[i, 2:] = torch.tensor(x_hi, dtype=torch.float32)
        _rec("lp_oracle_highs_pass", score_global_minima_lp_polytope(lp_oracle), True)

        # Destructive 2A: Single-vertex mode collapse (feasible & 0 opt gap at 1 angle)
        single = lp_oracle[:1].repeat(4096, 1)
        _rec("lp_single_vertex_collapse_fail", score_global_minima_lp_polytope(single), False)

        # Destructive 2B: Interior centroid ghost (strictly feasible, suboptimal!)
        interior = lp_oracle.clone()
        interior[:, 2:] = 0.0
        _rec("lp_interior_centroid_ghost_fail", score_global_minima_lp_polytope(interior), False)

        # Destructive 2C: Infeasible overshoot (beats optimal cost by violating Ax <= b)
        overshoot = lp_oracle.clone()
        overshoot[:, 2:] = 1.5 * lp_oracle[:, 2:]
        _rec("lp_infeasible_overshoot_fail", score_global_minima_lp_polytope(overshoot), False)

        # Destructive 2D: Shuffled marginal pairing (valid c & valid vertex marginals, wrong pairs)
        shuffled = lp_oracle.clone()
        perm = torch.randperm(4096, generator=torch.Generator(device="cpu").manual_seed(91003))
        shuffled[:, 2:] = lp_oracle[perm, 2:]
        _rec("lp_shuffled_pairing_fail", score_global_minima_lp_polytope(shuffled), False)

        # Destructive 2E: Non-finite injection
        lp_nan = lp_oracle.clone()
        lp_nan[0, 2] = float("inf")
        _rec("lp_nonfinite_fail", score_global_minima_lp_polytope(lp_nan), False)

        return out


# ---------------------------------------------------------------------------
# Public-API Case Registry & Fixture (for benchmarks.toy_audit.api_run)
# ---------------------------------------------------------------------------

def list_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for kind in TASKS:
        spec = SPECS[kind]
        res = spec["resources"]
        prior = spec["prior"]
        cases.append(
            {
                "id": spec["case_id"],
                "title": spec["title"],
                "goal": spec["goal"],
                "kind": "vector",
                "scope": f"Public API stretch variant: {spec['target']}",
                "legacy_ids": [f"stretch-{kind.replace('_', '-')}"],
                "default_steps": int(spec["steps"]),
                "batch_size": int(res["batch_size"]),
                "eval_samples": int(spec["eval_samples"]),
                "evaluation_observations": int(spec["observations"]),
                "terminal_observations": int(spec["minimum_stable_checks"]),
                "default_recipe": DEFAULT_RECIPE,
                "protocol_seed": DEFAULT_SEED,
                "thresholds": {name: f"{op} {bound}" for name, op, bound in THRESHOLDS[kind]},
                "sampling": (
                    f"Clean live samples from {res['num_particles']}-particle "
                    f"MoGParticlePrior(z_dim={res['z_dim']}, sigma={prior['sigma']}, standardize=False)"
                ),
                "host_definition": deepcopy(spec),
            }
        )
    return cases


class GlobalMinimaToyFixture:
    """Unmodified public-API GANTrainer fixture for global_minima stretch tasks."""

    api_components = ("GANTrainer", "MoGParticlePrior", "Recipe", "init.deterministic_orthogonal_")

    def __init__(
        self,
        case: dict[str, Any],
        *,
        recipe_name: str = DEFAULT_RECIPE,
        recipe: Recipe | None = None,
        recipe_overrides: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        max_steps: int | None = None,
    ) -> None:
        self.case = deepcopy(case)
        self.case_id = case["id"]
        if self.case_id not in _CASE_TO_KIND:
            raise ValueError(f"unknown global_minima toy case: {self.case_id!r}")
        self.kind = _CASE_TO_KIND[self.case_id]
        self.spec = deepcopy(SPECS[self.kind])
        self.device = torch.device(device)
        self.seed = int(seed)
        self.limit = int(self.spec["steps"] if max_steps is None else max_steps)

        res = self.spec["resources"]
        prior_cfg = self.spec["prior"]
        base_recipe = get_recipe(recipe_name) if recipe is None else recipe
        updates = {
            "num_particles": int(res["num_particles"]),
            "z_dim": int(res["z_dim"]),
            "batch_size": int(res["batch_size"]),
            "prior_kind": "mog",
            "sigma_rel": float(prior_cfg["sigma"]),
            "standardize": bool(prior_cfg["standardize"]),
            **(recipe_overrides or {}),
        }
        if base_recipe.total_steps is not None:
            updates["total_steps"] = self.limit
        self.recipe = base_recipe.replace(**updates)
        if self.recipe.prior_code_law != "table":
            raise ValueError(f"{self.kind} requires Recipe.prior_code_law == 'table'")

        with construction_rng(self.seed, self.device):
            g, d = build_models_for_spec(self.spec, z_dim=self.recipe.z_dim)
        g, d = g.to(self.device), d.to(self.device)
        for comp, mod in (("generator", g), ("discriminator", d)):
            seeds = {
                name: _seed_int(f"{self.kind}:init:{comp}:{name}", self.seed)
                for name, p in mod.named_parameters()
                if p.requires_grad and p.numel()
            }
            init.deterministic_orthogonal_(mod, parameter_seeds=seeds)

        prior_rng = torch.Generator(device=self.device).manual_seed(
            _seed_int(f"{self.kind}:init:prior:locations", self.seed)
        )
        prior = MoGParticlePrior(
            num_particles=self.recipe.num_particles,
            z_dim=self.recipe.z_dim,
            sigma=float(prior_cfg["sigma"]),
            standardize=bool(prior_cfg["standardize"]),
            init_std=1.0,
            device=self.device,
            dtype=torch.float32,
            learnable=True,
            generator=prior_rng,
        )
        init.deterministic_orthogonal_(
            prior,
            parameter_seeds={"z": _seed_int(f"{self.kind}:init:prior:z", self.seed)},
        )
        self.recipe.apply_prior_policy(prior)

        self.data_rng = torch.Generator(device="cpu").manual_seed(
            _seed_int(f"{self.kind}:data:target:training", self.seed)
        )
        self._batch_sequence_sha256 = hashlib.sha256().hexdigest()
        self.trainer = GANTrainer(
            self.recipe,
            g,
            d,
            prior=prior,
            seed=self.seed,
            max_steps=self.limit,
            latent_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:prior:latent", self.seed)
            ),
            penalty_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:noise:penalty", self.seed)
            ),
            noise_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:noise:output", self.seed)
            ),
            input_noise_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:noise:input", self.seed)
            ),
            model_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:noise:model", self.seed)
            ),
            eval_generator=torch.Generator(device=self.device).manual_seed(
                _seed_int(f"{self.kind}:eval:sampler", self.seed)
            ),
            require_latent_damping=self.recipe.latent_damping_max_rate > 0,
        )
        self.metadata = {
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "owner": "GANTrainer.state_dict + caller data_rng",
            }
        }

    @property
    def completed_steps(self) -> int:
        return self.trainer.completed_steps

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def step(self) -> dict[str, Any]:
        real_cpu = sample_target_for_kind(self.kind, self.recipe.batch_size, self.data_rng, device="cpu")
        step_hash = hashlib.sha256(real_cpu.numpy().tobytes()).digest()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + step_hash
        ).hexdigest()
        out = self.trainer.step(real_cpu.to(self.device))
        return {k: float(v.item()) if isinstance(v, torch.Tensor) else v for k, v in out.items()}

    @torch.no_grad()
    def observe(self, n: int | None = None, seed: int = 10000) -> dict[str, Any]:
        eval_n = int(self.spec["eval_samples"] if n is None else n)
        eval_stream = torch.Generator(device=self.device).manual_seed(int(seed))
        samples = self.trainer.sample(
            eval_n,
            output_noise=False,
            generator=eval_stream,
        )
        return score_for_kind(self.kind, samples)

    def state_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "limit": self.limit,
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "data_rng": self.data_rng.get_state().clone(),
            "trainer": self.trainer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("case_id") != self.case_id:
            raise ValueError("checkpoint case_id mismatch")
        if "batch_sequence_sha256" not in state:
            raise ValueError("checkpoint missing batch_sequence_sha256")
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self.data_rng.set_state(state["data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self.trainer.load_state_dict(state["trainer"])


def build_case(
    case_id: str,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str | None = None,
    max_steps: int | None = None,
    recipe: Recipe | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    **kwargs,
) -> GlobalMinimaToyFixture:
    del kwargs
    if case_id not in _CASE_TO_KIND:
        raise ValueError(f"unknown global_minima toy case: {case_id!r}")
    case = next(c for c in list_cases() if c["id"] == case_id)
    return GlobalMinimaToyFixture(
        case,
        recipe_name=recipe_name or DEFAULT_RECIPE,
        recipe=recipe,
        recipe_overrides=recipe_overrides,
        device=device,
        seed=seed,
        max_steps=max_steps,
    )
