import json

import pytest
import torch

from benchmarks.toy_audit.functional_trust import (
    PROTOCOL,
    classify,
    controls,
    impulse_gains,
)
from experiments.forge.state import state_digest


def test_equal_endpoint_impulse_and_functional_excursion_controls():
    gates = json.loads(PROTOCOL.read_text())["gates"]
    samples = torch.tensor([[.2, -.125], [-.5, .8]])
    rows = controls(gates, samples)
    assert rows["contraction"]["terminal_sha256"] == rows["transient"]["terminal_sha256"]
    assert rows["transient"]["spectral_radius"] == .5
    assert rows["transient"]["gains"][1] == pytest.approx(4.06155, rel=1e-5)
    assert rows["unit_steps"]["terminal_sha256"] == rows["excursion"]["terminal_sha256"] == state_digest(samples)
    assert [rows[key]["status"] for key in ("contraction", "transient", "unit_steps", "excursion")] == [
        "PASS", "FAIL", "PASS", "FAIL",
    ]


def test_initial_function_metric_and_resolution_guard():
    direction_change = torch.tensor([[2., .4], [0., 3.]], dtype=torch.float64)
    responses = torch.stack([torch.eye(2), torch.tensor([[.5, 4.], [0., .5]])]).double()
    assert impulse_gains(responses @ direction_change) == pytest.approx(impulse_gains(responses))
    with pytest.raises(ValueError, match="rank-deficient"):
        impulse_gains(responses[:, :, [0, 0]])
    gates = json.loads(PROTOCOL.read_text())["gates"]
    assert classify([1.], [[1., 1.3], [1., 1.]], gates) == "INVALID"
    assert classify([float("nan")], [[1., 1.], [1., 1.]], gates) == "INVALID"
