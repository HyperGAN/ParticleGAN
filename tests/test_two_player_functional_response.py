import json

import pytest
import torch

from benchmarks.toy_audit.two_player_response import PROTOCOL, response


@pytest.mark.parametrize("gen_scale,critic_scale", [(1., 1.), (0.1, 400.)])
def test_both_role_coordinates_require_direction_and_motion(gen_scale, critic_scale):
    threshold = json.loads(PROTOCOL.read_text())["gates"]
    ref = {"generator": gen_scale * torch.tensor([2., 1.]), "critic": critic_scale * torch.tensor([1., -1.])}
    assert response(ref, ref, threshold)["status"] == "PASS"
    for g, d in [(1., 0.), (0., 0.), (1., 4.), (.25, 1.)]:
        changed = {"generator": g * ref["generator"], "critic": d * ref["critic"]}
        assert response(ref, changed, threshold)["status"] == "FAIL"
    rotated = {**ref, "critic": critic_scale * torch.tensor([1., 1.])}
    result = response(ref, rotated, threshold)
    assert "critic_cosine" in result["failed"]
    stationary = {**ref, "critic": torch.zeros(2)}
    assert response(stationary, ref, threshold)["status"] == "INDETERMINATE"
