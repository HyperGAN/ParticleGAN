from copy import deepcopy
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import two_player_balance as probe
from experiments.forge import two_player_balance as adapter
from experiments.forge.contracts import read_json

ROOT = Path(__file__).resolve().parents[1]


def test_semantic_controls_and_unresolved_counterfactual():
    assert probe.controls() == adapter.EXPECTED_CONTROLS
    zero = torch.zeros(probe.PANEL, 2)
    measured = probe.influence(zero, zero, zero + 1e-6)
    assert not measured["movement_resolved"]
    # Earlier progress in the window cannot identify the last step's counterfactual.
    work = [{"critic_work": 1.0, "generator_work": 1.0}] * 3 + [{"critic_work": 0.5, "generator_work": 0.0}]
    assert probe.summarize(work, measured)["min_signed_work_share"] > 0.10
    with pytest.raises(ValueError, match="finite"):
        probe.influence(zero, zero, zero + float("nan"))


def test_declared_bounds_and_frozen_candidate():
    task = read_json(ROOT / f"configs/forge/tasks/{adapter.TASK}.json")
    candidate = read_json(ROOT / "configs/forge/ideas/t4-nash-v2.json")
    assert adapter.preflight(task, candidate, root=ROOT) == []
    context = adapter.context_for({"candidate": candidate, "protocol": {"seed": 0}}, task, "cpu")
    assert context.recipe.total_steps == 1600
    for changed in ("min_signed_work_share", "min_critic_influence_fraction"):
        altered = deepcopy(task)
        next(row for row in altered["evaluation"]["thresholds"] if row[0] == changed)[2] = 0.0
        with pytest.raises(ValueError, match="contract"):
            adapter.validate_task(altered)


def test_independent_grader_uses_actual_panels_and_checkpoints(tmp_path, monkeypatch):
    from experiments.forge.contracts import atomic_json, stable_hash
    from experiments.forge.observations import (
        attach_observations,
        execution_environment,
    )
    from experiments.forge.views import (
        grade_result,
        task_evaluation_fingerprint,
        task_execution_fingerprint,
    )

    task = read_json(ROOT / f"configs/forge/tasks/{adapter.TASK}.json")
    candidate = read_json(ROOT / "configs/forge/ideas/t4-nash-v2.json")
    request = {"candidate": candidate, "protocol": {"seed": 0}}
    # Software-only prefix includes two complete intervention windows.
    monkeypatch.setattr(probe, "STEPS", 8)
    monkeypatch.setattr(probe, "SCHEDULE", [4, 8])
    task["execution"]["steps"] = 8
    task["evaluation"].update(observations=2, minimum_stable_checks=2)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = adapter.run(request, task, tmp_path, "cpu")

        def grade(raw, *, directory=tmp_path, card=candidate):
            return grade_result(task, raw, candidate=card, artifact_dir=directory)["status"]

        # The adapter itself cannot supply a numerical grade without the worker witness.
        assert grade(result) == "INCOMPLETE"
        env = execution_environment(torch, "cpu")
        request.update(tasks={adapter.TASK: task}, runtime=env["runtime"])
        science = {
            **env,
            "protocol": request["protocol"],
            "seed": 0,
            "task_initializers": {adapter.TASK: task["execution"]["initializer"]},
            "execution": {adapter.TASK: task_execution_fingerprint(task)},
            "evaluation": {adapter.TASK: task_evaluation_fingerprint(task)},
        }
        job = {"task_id": adapter.TASK, "science": science, "compatibility_key": stable_hash(science)}
        atomic_json(tmp_path / "request.json", {"request": request, "job": job})
        result = attach_observations(request, job, result, env)
        assert grade(result) in {"PASS", "FAIL"}
        no_worker_observation = deepcopy(result)
        del no_worker_observation["observed_contract"]
        assert grade(no_worker_observation) == "INCOMPLETE"
        incomplete_worker = deepcopy(result)
        del incomplete_worker["observed_contract"]["runtime"]
        assert grade(incomplete_worker) == "INCOMPLETE"
        forged_sampling = deepcopy(result)
        forged_sampling["observed_contract"]["sampling"]["scoring_weights"] = "ema"
        assert grade(forged_sampling) == "INVALID"
        assert grade(result, directory=None) == "INCOMPLETE"
        assert grade(result, card=None) == "INCOMPLETE"
        altered = deepcopy(result)
        altered["evidence"]["hosts"][probe.HOSTS[0]]["windows"][0]["signed_increments"][0]["critic_work"] += 1.0
        assert grade(altered) == "INVALID"
        altered = deepcopy(candidate)
        altered["recipe_overrides"]["lr"] *= 0.5
        assert grade(result, card=altered) == "INVALID"
        artifact = tmp_path / "margin-panels.pt"
        original = artifact.read_bytes()
        artifact.unlink()
        assert grade(result) == "INCOMPLETE"
        artifact.write_bytes(original + b"x")
        assert grade(result) == "INVALID"
    finally:
        torch.set_num_threads(threads)
