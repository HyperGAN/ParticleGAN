import torch

from benchmarks.toy_audit import pareto_conflict as probe


def test_progress_requires_direction_and_finite_motion():
    controls = probe.controls()
    assert controls["one_objective"]["fraction_of_attainable_margin"] < 0
    tiny = controls["tiny_bisector"]
    assert tiny["fraction_of_attainable_margin"] > .99
    assert min(tiny["finite_decrease_per_gradient_norm"]) < probe.PROGRESS_GATE
    assert controls["zero"]["fraction_of_attainable_margin"] == 0


def test_antiparallel_common_progress_is_ineligible_even_if_scalar_sum_falls():
    weight = torch.tensor([0., 0.])
    new_weight = torch.tensor([.1, 0.])
    gradients = torch.tensor([[1., 0.], [-4., 0.]], dtype=torch.float64)
    before = torch.ones(2)
    after = before + gradients @ new_weight.double()
    assert after.sum() < before.sum()
    result = probe.score_step(weight, new_weight, gradients, before, after)
    assert result["status"] == "INELIGIBLE"
    assert result["fraction_of_attainable_margin"] is None
