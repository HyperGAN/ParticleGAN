"""Validate paired-arc registration, observed live execution, and witness-based grading."""
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.toy_audit import api_paired_arc as arc
from experiments.forge import adapters, paired_arc
from experiments.forge.contracts import read_json
from experiments.forge.planning import load_idea
from experiments.forge.views import grade_result

ROOT = Path(__file__).resolve().parents[1]


def _task():
    return read_json(ROOT / "configs/forge/tasks" / f"{arc.TASK_ID}.json")


def test_paired_arc_task_binds_all_paths_and_sources():
    task = _task()
    paired_arc.validate_task(task, root=ROOT)
    task["execution"]["host_definition"]["interpolation"]["pair_count"] = 1
    with pytest.raises(ValueError, match="contract"):
        paired_arc.validate_task(task)


def test_paired_arc_regrades_terminal_paths(tmp_path, monkeypatch):
    full_task = _task()
    task = deepcopy(full_task)
    # Local software-only budget. Restore the normal grade before testing prefix rejection.
    with monkeypatch.context() as patch:
        patch.setattr(arc, "SPEC", {**arc.SPEC, "steps": 2})
        patch.setattr(paired_arc, "OBSERVATIONS", 2)
        patch.setattr(paired_arc, "TERMINAL_CHECKS", 2)
        task["execution"].update(steps=2, host_definition=arc.SPEC)
        task["evaluation"].update(observations=2, minimum_stable_checks=2)
        request = {"tasks": {arc.TASK_ID: task}, "candidate": load_idea(ROOT, "bispf-optimized-v1"), "protocol": {"seed": 0}}
        result = adapters.run_task(request, {"task_id": arc.TASK_ID}, tmp_path, "cpu")
        assert grade_result(task, result)["status"] in {"PASS", "FAIL"}
        for name, value in (("num_particles", 2), ("serve_average", 1.0)):
            wrong_recipe = deepcopy(result)
            wrong_recipe["recipe"][name] = value
            assert grade_result(task, wrong_recipe)["status"] == "INVALID"
        evidence = result["evidence"]
        assert evidence["executed_scoring_weights"] == "live"
        assert evidence["actual_training_gif"]["frames"] == 2
        assert (tmp_path / "scored-frames.pt").is_file()
        wrong = deepcopy(evidence)
        wrong["terminal_paths"][0]["witness"]["paths"][0][4] = [100., 100.]
        assert paired_arc.grade(task, wrong)[0] == "INVALID"
        wrong = deepcopy(evidence)
        del wrong["terminal_paths"][0]
        assert paired_arc.grade(task, wrong)[0] == "INCOMPLETE"
        wrong = deepcopy(evidence)
        wrong["executed_scoring_weights"] = "ema"
        assert paired_arc.grade(task, wrong)[0] == "INVALID"
    assert grade_result(full_task, result)["status"] == "INCOMPLETE"
