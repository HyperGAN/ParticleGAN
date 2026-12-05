from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from experiments.forge import paired_scale_critic as probe
from experiments.forge.state import state_digest


ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "configs/forge/tasks/cap_paired_scale_critic.json").read_text())
CANDIDATE = json.loads((ROOT / "configs/forge/ideas/bispf-optimized-v1.json").read_text())
REQUEST = {"candidate": CANDIDATE, "protocol": {"seed": 0}}


def test_matched_slope_and_gauge_controls():
    assert probe.oracle_controls() == probe.EXPECTED_CONTROLS
    panel = probe.probe_grid("cpu")
    # Reflected gains preserve the histogram exactly (up to the median tie at x=0).
    # Comparing two independent slope quantiles cannot detect the correspondence error.
    def piecewise(x):
        return x[:, 0] * 0.125 + torch.relu(x[:, 0]) * 0.625

    l = probe.critic_field(piecewise, panel, 1.)
    h = probe.critic_field(lambda x: piecewise(-x / 8.), panel, 8.)
    assert torch.equal(l[0].sort().values, h[0].sort().values)
    assert probe.failed_bounds(probe.paired_metrics((l, h))) == ["p90_paired_log2_slope_error"]


def test_frozen_contract_and_absent_gate_evidence():
    assert probe.preflight(TASK, CANDIDATE, root=ROOT) == []
    for field, value in (("minimum_stable_checks", 1), ("sources", {}), ("guards", {})):
        t = deepcopy(TASK)
        t["evaluation"][field] = value
        assert probe.preflight(t, CANDIDATE, root=ROOT)
    assert probe.grade(TASK, {})[0] == "INCOMPLETE"


def test_arm_continuation_and_cross_unit_rejection(tmp_path):
    with torch.random.fork_rng(devices=[]):
        def arm(name, scale=8.):
            return probe.make_arm(REQUEST, TASK, tmp_path / name, "cpu", scale)
        prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            original = arm("original")
            original.step(probe.training_batch(original, 8.)[1])
            probe.measure(original, 8., probe.probe_grid("cpu"), 8)
            saved = original.context.state_dict()
            restored = arm("restored")
            restored.context.load_state_dict(saved)
            for current in (original, restored):
                current.step(probe.training_batch(current, 8.)[1])
            assert state_digest(restored.context.state_dict()) == state_digest(original.context.state_dict())
            with pytest.raises(ValueError, match="mismatch"):
                arm("wrong-unit", 1.).context.load_state_dict(saved)
        finally:
            torch.set_num_threads(prior_threads)
