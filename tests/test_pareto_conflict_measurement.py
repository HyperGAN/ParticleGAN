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


def test_registered_grade_matches_weights_and_rejects_changing_the_report(tmp_path):
    import json
    from copy import deepcopy

    from experiments.forge import pareto_conflict as adapter
    from experiments.forge.views import grade_result

    task = json.loads((probe.ROOT / "configs/forge/tasks/cap_pareto_conflict.json").read_text())
    card = json.loads((probe.ROOT / probe.CANDIDATE).read_text())
    result = adapter.run({"candidate": card, "protocol": {"seed": 0}}, task, tmp_path, "cpu")
    assert grade_result(task, result)["status"] == "PASS"

    for field, value in (("weight_after", [-1., 0.]), ("fraction_of_attainable_margin", 1.)):
        corrupted = deepcopy(result)
        corrupted["evidence"]["arm_steps"]["scale_1_4"][0][field] = value
        assert grade_result(task, corrupted)["status"] == "INVALID"

    missing = deepcopy(result)
    missing["evidence"]["arm_steps"]["exact_opposition"].pop()
    assert grade_result(task, missing)["status"] == "INCOMPLETE"

    # Check each field independently so rejecting one damaged field cannot mask a bypass in another.
    for field, value in (
        ("optimizer_class", "Adam"), ("final_state_sha256", "x"), ("checkpoint_file_sha256", "0" * 63),
        ("initial_weight_state_sha256", "0" * 64), ("status", "FAIL"), ("passing_steps", 0),
        ("min_fraction_of_attainable_margin", 2.), ("min_finite_decrease_per_gradient_norm", -2.),
        ("max_step_length", 99.), ("first_losses", [0., 0.]), ("last_losses", [0., 0.]),
    ):
        corrupted = deepcopy(result)
        corrupted["evidence"]["arms"]["scale_1_4"][field] = value
        assert grade_result(task, corrupted)["status"] == "INVALID", field

    missing = deepcopy(result)
    del missing["evidence"]["arms"]["scale_1_4"]["checkpoint_file_sha256"]
    assert grade_result(task, missing)["status"] == "INCOMPLETE"
    corrupted = deepcopy(result)
    corrupted["evidence"]["actual_training_gif"]["sha256"] = "x"
    assert grade_result(task, corrupted)["status"] == "INVALID"
    relabelled = deepcopy(result)
    relabelled["applied"]["recipe"]["constraint_geometry_mode"] = "none"
    assert grade_result(task, relabelled)["status"] == "INVALID"
    corrupted = deepcopy(result)
    corrupted["observed_contract"] = {"resolved_recipe": {}}
    assert grade_result(task, corrupted)["status"] == "INVALID"

    assert grade_result(task, result, artifact_dir=tmp_path)["status"] == "PASS"
    for field in ("checkpoint_file_sha256", "final_state_sha256"):
        corrupted = deepcopy(result)
        corrupted["evidence"]["arms"]["scale_1_4"][field] = "a" * 64
        assert grade_result(task, corrupted, artifact_dir=tmp_path)["status"] == "INVALID"
    (tmp_path / "goal.gif").write_bytes(b"unrelated bytes")
    assert grade_result(task, result, artifact_dir=tmp_path)["status"] == "INVALID"

    wrong_resources = deepcopy(task)
    wrong_resources["resources"]["gpus"] = 1
    assert adapter.preflight(wrong_resources, card) == [
        "Pareto diagnostic requires a single CPU thread and zero GPUs"]
