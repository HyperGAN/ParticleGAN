"""Score prospective LP error patterns on joint draws or deterministic scorer controls."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .api_global_minima import (
    LP_A_TENSOR,
    LP_B_TENSOR,
    LP_HIT_FEAS_TOL,
    LP_HIT_RADIUS,
    LP_VERTICES_TUPLE,
)

# A boundary angle of 0.10 radians on an edge of length 1.2 gives about 0.12
# units of LP regret. The six edges have different lengths.
ANGLE_BAND = 0.10
REGRET_BAND = 0.12
TIE_TOL = 1e-7
VERTICES = np.asarray(LP_VERTICES_TUPLE)
NORMALS = LP_A_TENSOR.double().numpy()
RHS = LP_B_TENSOR.double().numpy()


def score_pairs(pairs: np.ndarray) -> dict:
    """Count endpoint errors in the costs on which the two predictions disagree."""
    samples = np.asarray(pairs, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 4 or not len(samples):
        raise ValueError("expected nonempty (N, 4) joint LP draws")
    if not np.isfinite(samples).all():
        raise ValueError("nonfinite joint LP draw")
    costs, outputs = samples[:, :2], samples[:, 2:]
    lengths = np.linalg.norm(costs, axis=1)
    if not np.isfinite(lengths).all() or (lengths < 1e-8).any():
        raise ValueError("undefined cost direction")
    unit = costs / lengths[:, None]
    objectives = unit @ VERTICES.T
    ordered = np.argsort(objectives, axis=1)
    values = np.take_along_axis(objectives, ordered, axis=1)
    gaps = values[:, 1] - values[:, 0]
    unique = gaps > TIE_TOL
    # The cost of a minimum on edge e points along its *inward* normal.
    angular = (unit @ -NORMALS.T).max(axis=1) >= math.cos(ANGLE_BAND)
    regret = gaps <= REGRET_BAND

    distances = np.linalg.norm(outputs[:, None, :] - VERTICES, axis=2)
    nearest = distances.argmin(axis=1)
    feasible = (outputs @ NORMALS.T - RHS).max(axis=1) <= LP_HIT_FEAS_TOL
    at_vertex = distances.min(axis=1) <= LP_HIT_RADIUS
    paired = nearest == ordered[:, 0]
    # Accept either runner-up in a tie for second place.
    nearest_cost = np.take_along_axis(objectives, nearest[:, None], axis=1)[:, 0]
    runner_up = np.abs(nearest_cost - values[:, 1]) <= TIE_TOL
    outcomes = {
        "paired_hit": feasible & at_vertex & paired,
        "wrong_runner_up": feasible & at_vertex & ~paired & runner_up,
        "other_wrong_vertex": feasible & at_vertex & ~paired & ~runner_up,
        "off_vertex": feasible & ~at_vertex,
        "infeasible": ~feasible,
    }
    bands = {
        "both": angular & regret,
        "angular_only": angular & ~regret,
        "regret_only": ~angular & regret,
        "neither": ~angular & ~regret,
    }
    counts = {}
    for name, mask in bands.items():
        selected = mask & unique
        rows = int(selected.sum())
        tally = {
            outcome: int((selected & hits).sum()) for outcome, hits in outcomes.items()
        }
        counts[name] = {
            "rows": rows,
            **tally,
            "wrong_runner_up_rate": tally["wrong_runner_up"] / rows if rows else None,
        }
    angle_rate = counts["angular_only"]["wrong_runner_up_rate"]
    regret_rate = counts["regret_only"]["wrong_runner_up_rate"]
    return {
        "angular_minus_regret_only_rate": (
            angle_rate - regret_rate
            if angle_rate is not None and regret_rate is not None
            else None
        ),
        "rows": len(samples),
        "ambiguous_optimum": int((~unique).sum()),
        "bands": counts,
    }


def scorer_controls() -> dict[str, np.ndarray]:
    """Swap the two endpoints of symmetric cost pairs without moving either marginal."""
    samples = []
    angular_damage = []
    regret_damage = []
    for left, start in enumerate(VERTICES):
        right = (left + 1) % len(VERTICES)
        edge = VERTICES[right] - start
        edge_length = np.linalg.norm(edge)
        inward = np.array([-edge[1], edge[0]]) / edge_length
        boundary = math.atan2(inward[1], inward[0])
        # The first and last angles give common positive/negative controls.
        # The middle angles straddle 0.10 where long and short edges disagree.
        for offset in (0.06, 0.095, 0.105, 0.18):
            for sign, optimum in ((-1, left), (1, right)):
                angle = boundary + sign * offset
                samples.append([math.cos(angle), math.sin(angle), *VERTICES[optimum]])
                other = VERTICES[right if optimum == left else left]
                angular_damage.append(
                    other if offset <= ANGLE_BAND else VERTICES[optimum]
                )
                delta = edge_length * math.sin(offset)
                regret_damage.append(
                    other if delta <= REGRET_BAND else VERTICES[optimum]
                )
    exact = np.array(samples)
    return {
        "exact": exact,
        "angular_window": np.column_stack((exact[:, :2], angular_damage)),
        "objective_tolerance": np.column_stack((exact[:, :2], regret_damage)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        help="NumPy .npy file with clean live (c1,c2,x1,x2) rows",
    )
    args = parser.parse_args()
    if args.samples:
        result = score_pairs(np.load(args.samples, allow_pickle=False))
    else:
        result = {name: score_pairs(pairs) for name, pairs in scorer_controls().items()}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
