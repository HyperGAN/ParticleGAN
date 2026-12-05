import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.toy_audit import functional_trust_trajectory as probe
from experiments.forge.functional_trust_grading import _outputs, _replay_models
from experiments.forge.views import grade_result

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / "configs/forge/tasks/functional_trust_trajectory.json").read_text())


def test_transient_controls_separate_each_observable():
    assert probe.controls() == probe.EXPECTED_CONTROLS
    with pytest.raises(ValueError, match="initial displacement"):
        probe.score(np.zeros((2, 7, 9, 32, 4)), np.zeros((2, 8, 32, 4)))


def test_gate_or_direction_substitution_is_invalid():
    damaged = copy.deepcopy(TASK)
    damaged["execution"]["host_definition"]["replicas"][1] = "gx+"
    assert grade_result(damaged, None)["status"] == "INVALID"
    damaged = copy.deepcopy(TASK)
    damaged["evaluation"]["thresholds"][0][2] = 30
    assert grade_result(damaged, None)["status"] == "INVALID"


def test_grader_reads_live_models_and_checks_signed_impulse():
    nets = [torch.nn.Sequential(torch.nn.Linear(4, 2)), torch.nn.Sequential(torch.nn.Linear(2, 1))]
    queries = [torch.ones(32, 4), torch.ones(64, 2)]
    warm = [copy.deepcopy(net.state_dict()) for net in nets]
    with torch.no_grad():
        nets[0][0].bias[0] += probe.EPSILON
    saved = {"snapshots": [copy.deepcopy([net.state_dict() for net in nets]) for _ in range(9)]}
    y = np.stack([_outputs(nets, queries)] * 9)
    def check(arm, values):
        for net, state in zip(nets, warm):
            net.load_state_dict(state)
        _replay_models(nets, queries, saved, arm, values, None)
    check("gx+", y)
    with pytest.raises(ValueError, match="injected sign"):
        check("gx-", y)
    with pytest.raises(ValueError, match="injected sign"):
        check("gy+", y)
    damaged = y.copy()
    damaged[4, 3, 2] += .2
    with pytest.raises(ValueError, match="saved live"):
        check("gx+", damaged)
