"""Endpoint-conditioned path fidelity for clean interpolation of a learned particle table."""
import math
from copy import deepcopy

import numpy as np
import torch

from .api_interpolation import (
    ARC_RADIUS,
    ARC_SIGMA,
    ARC_THETA_MAX,
    ARC_THETA_MIN,
    HOST_DEFINITIONS,
)

TASK_ID = "interp_paired_arc"
POINTS = 9
PARTICLES = 16
PAIRS = torch.combinations(torch.arange(PARTICLES), r=2)
T_GRID = torch.linspace(0, 1, POINTS, dtype=torch.float64)
SPEC = {
    **deepcopy(HOST_DEFINITIONS["interp_sparse_arc"]),
    "kind": TASK_ID, "case_id": TASK_ID,
    "goal": "Follow the oriented circular arc between each pair of generated endpoints at eight equal intervals.",
    "interpolation": {"graph": "all_unordered_table_pairs", "t_grid": T_GRID.tolist(),
                      "geodesic": "constant angular speed on the connected target arc", "pair_count": len(PAIRS)},
}
THRESHOLDS = [
    ["finite_fraction", "==", 1.0], ["endpoint_hq", ">=", 0.85], ["endpoint_bins", ">=", 10],
    ["wide_pair_count", ">=", 24], ["max_paired_position_error", "<=", 0.16],
    ["max_paired_step_error", "<=", 0.16],
]


def _angle(points):
    # The missing 90-degree sector contains the branch cut. The 270-degree
    # support then has one continuous coordinate, including near +/-pi.
    angle = torch.atan2(points[..., 1], points[..., 0])
    return ((angle + math.pi / 2).remainder(2 * math.pi) - math.pi / 2).clamp(ARC_THETA_MIN, ARC_THETA_MAX)


def _arc(theta):
    return ARC_RADIUS * torch.stack((theta.cos(), theta.sin()), dim=-1)


def measure(endpoints, paths):
    # JSON null represents an observed nonfinite coordinate in portable witnesses.
    endpoints = torch.from_numpy(np.asarray(endpoints, dtype=np.float64))
    paths = torch.from_numpy(np.asarray(paths, dtype=np.float64))
    if endpoints.shape != (PARTICLES, 2) or paths.shape != (len(PAIRS), POINTS, 2):
        raise ValueError("paired arc requires 16 endpoints and 120 ordered nine-point paths")
    finite_end = endpoints.isfinite().all(dim=-1)
    finite_path = paths.isfinite().all(dim=-1)
    comparable = finite_path[:, (0, -1)] & finite_end[PAIRS]
    if not torch.allclose(paths[:, (0, -1)][comparable], endpoints[PAIRS][comparable], rtol=1e-5, atol=1e-5):
        raise ValueError("queried path endpoints disagree with enumerated live table outputs")
    theta = _angle(torch.nan_to_num(endpoints))
    a, b = theta[PAIRS].unbind(1)
    ideal = _arc(torch.lerp(a[:, None], b[:, None], T_GRID))
    valid = finite_end[PAIRS].all(dim=1)[:, None] & finite_path
    # A comparison without a finite point or either finite endpoint costs a
    # full diameter. Finite outliers retain their measured (possibly larger) loss.
    fidelity = torch.where(valid, (ideal - paths).norm(dim=-1) / ARC_RADIUS, 2.0)
    step_error = torch.where(valid[:, 1:] & valid[:, :-1],
                             (ideal.diff(dim=1) - paths.diff(dim=1)).norm(dim=-1) / ARC_RADIUS, 2.0)
    on_arc = finite_end & ((endpoints - _arc(theta)).norm(dim=1) <= 3 * ARC_SIGMA)
    bins = ((theta[on_arc] - ARC_THETA_MIN) / (ARC_THETA_MAX - ARC_THETA_MIN) * 16).long().clamp(0, 15)
    metrics = {"finite_fraction": float(torch.cat((finite_end, finite_path.flatten())).double().mean()), "endpoint_hq": float(on_arc.double().mean()),
               "endpoint_bins": int(bins.unique().numel()),
               "wide_pair_count": int((on_arc[PAIRS].all(dim=1) & ((b - a).abs() >= math.pi / 2)).sum()),
               "max_paired_position_error": float(fidelity[:, 1:-1].max()), "max_paired_step_error": float(step_error.max())}
    return metrics, ideal, fidelity


def score_paths(endpoints, paths):
    metrics, ideal, fidelity = measure(endpoints, paths)
    failed = [name for name, op, value in THRESHOLDS if (
        metrics[name] < value if op == ">=" else metrics[name] > value if op == "<=" else metrics[name] != value)]
    # Show the same worst interior-error path against its own target on both axes.
    index = int(fidelity[:, 1:-1].amax(dim=1).argmax())
    pair = PAIRS[index].tolist()
    observed = torch.as_tensor(paths).detach().cpu()[index]
    views = [
        {"kind": "scatter", "title": "Particle endpoints and target arc", "samples": torch.as_tensor(endpoints).detach().cpu(),
         "target": _arc(torch.linspace(ARC_THETA_MIN, ARC_THETA_MAX, 241)), "xlim": [-2.2, 2.2],
         "ylim": [-1.8, 2.2], "aspect": "equal"},
        {"kind": "scatter", "title": f"Worst path, rows {pair[0]} to {pair[1]}",
         "target": ideal[index], "samples": observed, "xlim": [-2.2, 2.2], "ylim": [-1.8, 2.2],
         "caption": "Nine ordered positions at equal latent time intervals.", "aspect": "equal"},
        {"kind": "bar", "title": "Paired distance from desired position", "target": torch.zeros(POINTS),
         "samples": fidelity[index], "xlabel": "Time index t = index/8", "ylabel": "Error / radius"},
    ]
    return {"passed": not failed, "failed_bounds": failed, "metrics": metrics, "views": views}


def _wire_points(tensor):
    values = tensor.numpy()
    return np.where(np.isfinite(values), values.astype(object), None).tolist()


def regrade_witness(witness):
    if witness["pairs"] != PAIRS.tolist() or witness["t_grid"] != T_GRID.tolist():
        raise ValueError("paired arc witness query order or grid differs from contract")
    return measure(witness["endpoints"], witness["paths"])[0]


@torch.no_grad()
def observe(trainer, *, generator):
    model = trainer.served_model()
    if model.source != "fast" or model.controller is not None:
        raise ValueError("paired arc requires clean, live weights and deterministic supplied-code evaluation")
    table = model.table.detach()
    pair_codes = table[PAIRS]
    codes = torch.lerp(pair_codes[:, 0, None], pair_codes[:, 1, None],
                       T_GRID.to(table).view(1, POINTS, 1))
    endpoints = trainer.sample(PARTICLES, ema=False, output_noise=False, fixed_first_n=True, generator=generator)
    paths = model.generate(codes.flatten(0, 1), output_noise=False, generator=generator)
    paths = paths.reshape(len(PAIRS), POINTS, 2).cpu()
    endpoints = endpoints.cpu()
    result = score_paths(endpoints, paths)
    return result, {"pairs": PAIRS.tolist(), "t_grid": T_GRID.tolist(),
                    "endpoints": _wire_points(endpoints), "paths": _wire_points(paths)}


def controls():
    theta = torch.linspace(ARC_THETA_MIN, ARC_THETA_MAX, PARTICLES, dtype=torch.float64)
    ends = _arc(theta)
    a, b = theta[PAIRS].unbind(1)
    good = _arc(torch.lerp(a[:, None], b[:, None], T_GRID))
    def changed(interiors):
        path = good.clone()
        path[:, 1:-1] = interiors
        return path
    snapped = torch.where((T_GRID < 0.5)[None, :, None], good[:, :1], good[:, -1:])
    chord = torch.lerp(good[:, :1], good[:, -1:], T_GRID.view(1, POINTS, 1))
    exact_ends = ends[[0]].expand_as(ends)
    alternating = good.clone()
    alternating[:, 1:-1, 0] += 0.1 * ARC_RADIUS * torch.tensor([1, -1, 1, -1, 1, -1, 1])
    nonfinite = good.clone()
    nonfinite[3, 2, 1] = float("nan")
    cases = {
        "on_arc": (ends, good, True),
        "reversed_chart_orientation": (ends.flip(0), _arc(torch.lerp(theta.flip(0)[PAIRS[:, 0], None], theta.flip(0)[PAIRS[:, 1], None], T_GRID)), True),
        "reflected_interiors": (ends, changed(good[:, 1:-1] * torch.tensor([-1, 1])), False),
        "permuted_pair_interiors": (ends, changed(good.roll(19, dims=0)[:, 1:-1]), False),
        "reversed_interiors": (ends, changed(good[:, 1:-1].flip(1)), False),
        "straight_chords": (ends, chord, False),
        "alternating_small_displacements": (ends, alternating, False),
        "snapped_endpoints": (ends, snapped, False),
        "identical_endpoints": (exact_ends, exact_ends[:1].expand_as(good), False),
        "nonfinite_interior": (ends, nonfinite, False),
    }
    results = {}
    for name, (end, path, expected) in cases.items():
        measured = score_paths(end, path)
        results[name] = {"expected_pass": expected, **{k: measured[k] for k in ("passed", "failed_bounds", "metrics")}}
    return results
