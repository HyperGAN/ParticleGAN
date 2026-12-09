import math

import pytest
import torch

from benchmarks.toy_audit.ae_objective_conflict import score_direction, summarize, UPDATES


def test_known_opportunity_distinguishes_a_bisector_one_sided_step_and_stall():
    u = torch.tensor([1.0, 0.0], dtype=torch.double)
    v = torch.tensor([-0.95, math.sqrt(1 - 0.95**2)], dtype=torch.double)
    for first_scale, second_scale in [(1, 1), (100, 0.01)]:
        score = score_direction(first_scale * u, second_scale * v, -(u + v))
        assert score.opportunity == "near_opposition"
        assert score.joint_fraction == pytest.approx(1)
        assert score_direction(first_scale * u, second_scale * v, -u).joint_fraction < 0
    assert score_direction(u, v, 0 * u).joint_fraction is None
    assert score_direction(u, -u, v).opportunity == "exact_opposition"
    assert score_direction(0 * u, v, -v).opportunity == "zero_gradient"
    with pytest.raises(ValueError, match="nonfinite"):
        score_direction(u * float("nan"), v, u)


def test_exposure_requires_distinct_quarters_and_zero_motion_fails_progress():
    rows = [dict(step=i, cosine=0, opportunity="outside_band", displacement=0, joint_fraction=None)
            for i in range(1, UPDATES + 1)]
    for row in rows[:10]:
        row.update(cosine=-0.95, opportunity="near_opposition")
    assert summarize(rows)["outcome"] == "INSUFFICIENT_EXPOSURE"
    for index in [300, 900]:
        rows[index].update(cosine=-0.95, opportunity="near_opposition")
    assert summarize(rows)["outcome"] == "FAIL"
    with pytest.raises(ValueError, match="ordered"):
        summarize(rows[::-1])
