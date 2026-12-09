"""Counterexamples separating angular context confusion from small LP regret."""

import numpy as np
import pytest

from benchmarks.toy_audit import lp_error_localization as probe


def test_disagreement_despite_identical_marginals_and_feasibility():
    controls = probe.scorer_controls()
    exact = controls["exact"]
    exact_vertices, exact_counts = np.unique(exact[:, 2:], axis=0, return_counts=True)
    for name, samples in controls.items():
        np.testing.assert_array_equal(samples[:, :2], exact[:, :2])
        vertices, counts = np.unique(samples[:, 2:], axis=0, return_counts=True)
        np.testing.assert_array_equal(vertices, exact_vertices)
        np.testing.assert_array_equal(counts, exact_counts)
        result = probe.score_pairs(samples)
        assert result["ambiguous_optimum"] == 0
        assert (
            result["angular_minus_regret_only_rate"]
            == {"exact": 0.0, "angular_window": 1.0, "objective_tolerance": -1.0}[name]
        )
        for band, rows in result["bands"].items():
            assert rows["rows"] > 0
            assert (
                rows["infeasible"]
                == rows["off_vertex"]
                == rows["other_wrong_vertex"]
                == 0
            )
            swapped = (
                name == "angular_window" and band in {"both", "angular_only"}
            ) or (name == "objective_tolerance" and band in {"both", "regret_only"})
            assert rows["wrong_runner_up"] == (rows["rows"] if swapped else 0)
            assert rows["rows"] == rows["wrong_runner_up"] + rows["paired_hit"]


def test_tie_off_vertex_and_infeasible_are_accounted_separately():
    edge = probe.VERTICES[1] - probe.VERTICES[0]
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    samples = np.array(
        [[*normal, *probe.VERTICES[1]], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 4.0, 4.0]]
    )
    result = probe.score_pairs(samples)
    assert result["ambiguous_optimum"] == 1
    assert result["angular_minus_regret_only_rate"] is None
    assert sum(row["off_vertex"] for row in result["bands"].values()) == 1
    assert sum(row["infeasible"] for row in result["bands"].values()) == 1
    assert sum(row["wrong_runner_up"] for row in result["bands"].values()) == 0


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((0, 4)),
        np.ones((1, 3)),
        [[np.nan, 1.0, 1.0, 1.0]],
        [[0.0, 0.0, 1.0, 1.0]],
    ],
)
def test_undefined_cost_or_invalid_array_has_no_diagnostic(bad):
    with pytest.raises(ValueError):
        probe.score_pairs(bad)


def test_population_cost_vertex_decoupling_regret_and_hit_probability():
    """Check the analytic observation-law example by direction quadrature."""
    from benchmarks.toy_audit.api_global_minima import LP_CONE_PROBS_TENSOR

    count = 65536
    theta = 2 * np.pi * (np.arange(count) + 0.5) / count
    costs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    objectives = costs @ probe.VERTICES.T
    argmin = objectives.argmin(axis=1)
    weights = LP_CONE_PROBS_TENSOR.double().numpy()
    weights /= weights.sum()
    # Enumerate all six possible sampled vertices for each cost.
    expected_hit = weights[argmin].mean()
    expected_regret = ((objectives - objectives.min(axis=1)[:, None]) @ weights).mean()
    perimeter = np.linalg.norm(probe.VERTICES - np.roll(probe.VERTICES, 1, axis=0), axis=1).sum()
    assert expected_hit == pytest.approx(weights @ weights, abs=3e-6)
    assert expected_regret == pytest.approx(perimeter / (2 * np.pi), abs=1e-8)
    assert expected_hit == pytest.approx(0.17294, abs=1e-5)
    assert expected_regret == pytest.approx(1.12947, abs=1e-5)


def test_antipodal_optima_preserve_both_marginals_but_reverse_the_joint_objective():
    # Build exactly paired opposite directions to avoid relying on a finite random sample.
    half = np.linspace(0.01, np.pi - 0.01, 128)
    rays = np.stack((np.cos(half), np.sin(half)), axis=1)
    costs = np.vstack((rays, -rays))
    costs_at_vertices = costs @ probe.VERTICES.T
    exact = probe.VERTICES[costs_at_vertices.argmin(axis=1)]
    opposite = probe.VERTICES[costs_at_vertices.argmax(axis=1)]
    np.testing.assert_array_equal(np.roll(exact, len(rays), axis=0), opposite)
    gaps = (costs * (opposite - exact)).sum(axis=1)
    np.testing.assert_allclose(gaps, np.ptp(costs_at_vertices, axis=1))
    assert np.all(gaps > 0)
    scored = probe.score_pairs(np.column_stack((costs, opposite)))
    assert scored["ambiguous_optimum"] == 0
    assert all(row["infeasible"] == row["paired_hit"] == 0 for row in scored["bands"].values())
