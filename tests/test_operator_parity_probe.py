import json

import pytest
import torch

from benchmarks.toy_audit.api_four_laws_4 import ResBNLinearNet
from benchmarks.toy_audit.operator_parity import (
    PROTOCOL,
    feature_panel,
    semantic_controls,
    step_error,
)


def test_function_step_scorer_rejects_wrong_gain_and_wrong_pairing():
    tolerance = json.loads(PROTOCOL.read_text())["max_relative_step_error"]
    assert semantic_controls(tolerance)
    a = torch.tensor([[0., 2.], [1., 1.]])
    b = torch.tensor([[2., 2.], [0., 1.]])
    gain_error, _ = step_error(a, b, a, a + 2 * (b - a))
    assert gain_error == pytest.approx(1)
    with pytest.raises(ValueError):
        step_error(a, b, a, b[:1])


def test_panel_uses_real_block_and_head_outputs_and_releases_hooks():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = ResBNLinearNet(4, 4, 4, depth=2)
    queries = torch.eye(4)
    before = feature_panel(model, queries)
    assert set(before) == {"block_1", "block_2", "output"}
    with torch.no_grad():
        model.head.weight.zero_()
    after = feature_panel(model, queries)
    assert model.training
    assert all(not block._forward_hooks for block in model.blocks)
    assert torch.equal(before["block_2"], after["block_2"])
    assert not torch.equal(before["output"], after["output"])
