"""Check actual paired Forge execution, independent measurement grading and counterfactual damage."""
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.toy_audit import api_rotated_critic as provider
from experiments.forge import adapters, rotated_critic
from experiments.forge.contracts import read_json
from experiments.forge.planning import load_idea
from experiments.forge.views import grade_result

ROOT = Path(__file__).resolve().parents[1]


def _task():
    return read_json(ROOT / "configs/forge/tasks" / f"{provider.TASK_ID}.json")


def test_frozen_rotated_critic_contract():
    task = _task()
    rotated_critic.validate_task(task, root=ROOT)
    task["evaluation"]["thresholds"][0][-1] = 0
    with pytest.raises(ValueError, match="contract"):
        rotated_critic.validate_task(task)


def test_regrade_actual_rotated_critic_witnesses(tmp_path, monkeypatch):
    full = _task()
    task = deepcopy(full)
    with monkeypatch.context() as patch:
        patch.setattr(provider, "SPEC", {**provider.SPEC, "steps": 2, "observations": 2, "minimum_stable_checks": 2})
        task["execution"].update(steps=2, host_definition=provider.SPEC)
        task["evaluation"].update(observations=2, minimum_stable_checks=2)
        request = {"tasks": {provider.TASK_ID: task}, "candidate": load_idea(ROOT, "bispf-optimized-v1"),
                   "protocol": {"seed": 0}}
        result = adapters.run_task(request, {"task_id": provider.TASK_ID}, tmp_path, "cpu")
        assert grade_result(task, result)["status"] in {"PASS", "FAIL"}
        for field, value in (("num_particles", 2), ("serve_average", 1.0), ("batch_size", 128), ("z_dim", 8)):
            altered = {**result, "recipe": {**result["recipe"], field: value}}
            assert grade_result(task, altered)["status"] == "INVALID"
        assert grade_result(task, {**result, "initialization": {}})["status"] == "INCOMPLETE"
        altered = {**result, "prior": {**result["prior"], "sigma": 0.02}}
        assert grade_result(task, altered)["status"] == "INVALID"
        evidence = result["evidence"]
        assert evidence["sampler_calls"] == {"weak": 0, "healthy": 0}
        assert evidence["guards"]["aux_trainers"]["healthy"]["completed_steps"] == 2
        assert evidence["actual_training_gif"]["frames"] == 2
        assert (tmp_path / "scored-frames.pt").is_file() and (tmp_path / "state.pt").is_file()
        altered = deepcopy(evidence)
        altered["terminal_layers"][0]["witness"]["weak_matrix"][0][0] += 10.
        assert rotated_critic.grade(task, altered)[0] == "INVALID"
        altered = deepcopy(evidence)
        altered["observed_batch_hashes"]["healthy"] = "b" * 64
        assert rotated_critic.grade(task, altered)[0] == "INVALID"
        del evidence["guards"]["aux_trainers"]
        assert rotated_critic.grade(task, evidence)[0] == "INCOMPLETE"
    assert grade_result(full, result)["status"] == "INCOMPLETE"
