"""Check the matched-codebook Forge route and refusal of incomplete paired evidence."""
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.toy_audit import api_matched_codebook as provider
from experiments.forge import adapters, matched_codebook
from experiments.forge.contracts import read_json
from experiments.forge.planning import load_idea
from experiments.forge.views import grade_result

ROOT = Path(__file__).resolve().parents[1]
KIND = matched_codebook.KIND


def test_frozen_codebook_contract():
    task = read_json(ROOT / "configs/forge/tasks" / f"{KIND}.json")
    matched_codebook.validate_task(task, root=ROOT)
    task["evaluation"]["thresholds"][1][-1] = 0
    with pytest.raises(ValueError, match="scorer"):
        matched_codebook.validate_task(task)


def test_paired_receipt_through_forge(tmp_path, monkeypatch):
    # Exercise a short protocol local to this test. Its outputs cannot grade against the frozen card.
    task = read_json(ROOT / "configs/forge/tasks" / f"{KIND}.json")
    full_task = deepcopy(task)
    short = {"steps": 2, "eval_samples": 128, "observations": 2, "minimum_stable_checks": 2}
    monkeypatch.setattr(provider, "SPEC", {**provider.SPEC, **short})
    monkeypatch.setitem(provider.SPECS, KIND, provider.SPEC)
    task["execution"]["steps"] = short["steps"]
    task["execution"]["host_definition"] = provider.SPEC
    task["evaluation"].update({k: short[k] for k in ("eval_samples", "observations", "minimum_stable_checks")})
    request = {"tasks": {KIND: task}, "candidate": load_idea(ROOT, "unified-v14"), "protocol": {"seed": 0}}
    result = adapters.run_task(request, {"task_id": KIND}, tmp_path, "cpu")
    assert grade_result(task, result)["status"] in {"PASS", "FAIL"}
    evidence = result["evidence"]
    assert evidence["executed_scoring_weights"] == "live"
    assert len(evidence["endpoints"]["atoms"]["zero"]["counts"]) == 64
    assert evidence["guards"]["aux_trainers"]["jitter"]["completed_steps"] == 2
    assert (tmp_path / "goal.gif").is_file() and (tmp_path / "scored-frames.pt").is_file()
    with monkeypatch.context() as restored:
        restored.setitem(provider.SPECS, KIND, full_task["execution"]["host_definition"])
        assert grade_result(full_task, result)["status"] == "INCOMPLETE"

    for key in ("provenance_checkpoint", "scored_frames", "actual_training_gif", "initial_parameters", "endpoints"):
        damaged = deepcopy(evidence)
        damaged[key] = {"dummy": "x"}
        assert matched_codebook.grade(task, damaged)[0] in {"INVALID", "INCOMPLETE"}
    del evidence["matched_streams"][0]["training_rng_sha256"]
    assert matched_codebook.grade(task, evidence)[0] == "INCOMPLETE"
