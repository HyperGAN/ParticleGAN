"""Conditional study predictions use frozen task fields and independently graded final metrics."""
from pathlib import Path

import pytest

from experiments.forge import decision_contracts as decisions, knowledge, studies, study_conditions
from experiments.forge.contracts import atomic_json, read_json
from experiments.forge.planning import plan_summary, resolve_idea
from experiments.forge.queue import Queue
from test_forge_configuration_search import checkout as checkout, complete
from test_forge_studies import ready_study


def test_documented_applicability_conditions_on_smooth_critic_probe():
    root = Path(__file__).resolve().parents[1]
    study = studies.load_study(root, "docs/examples/smooth-critic-conditions.json")
    task_id = study["prediction"]["task_id"]
    task = read_json(root / f"configs/forge/tasks/{task_id}.json")
    fixed, measured = study["conditions_of_applicability"]
    assert fixed["task_id"] == measured["task_id"] == task_id
    assert [measured["final_metric"], measured["op"], measured["threshold"]] in task["evaluation"]["thresholds"]
    checks = study_conditions.check([fixed, measured], {task_id: task}, {})
    assert [check["status"] for check in checks] == ["met", "unmeasured"]
    task["execution"]["host_definition"]["model"]["family"] = "different_critic"
    assert study_conditions.check([fixed], {task_id: task}, {})[0]["status"] == "not_met"


def test_conditioned_study_plans_freezes_and_reads_shared_receipt(checkout, monkeypatch):
    first = ready_study(checkout)
    conditional = ready_study(checkout, "conditional-question")
    conditional["conditions_of_applicability"] = [
        {"assumption": "The task uses a Gaussian mixture prior.", "task_id": "t1",
         "task_field": ["execution", "prior", "kind"], "equals": "mog"},
        {"assumption": "The final score reaches the comparison floor.", "task_id": "t1",
         "final_metric": "score", "op": ">=", "threshold": 1.25},
    ]
    path = studies.study_path(checkout, conditional["id"])
    atomic_json(path, conditional)
    queue = Queue(checkout / "queue", report_root=checkout / "reports/forge")
    for study in (first, conditional):
        req = resolve_idea(checkout, "reusable", study=study["id"], freeze_source=True, queue_root=queue.root)
        queue.submit(req, study["campaign"])
    preview = plan_summary(req)["study_binding"]["conditions_of_applicability"]
    assert [(c["status"], c["value"]) for c in preview] == [("met", "mog"), ("unmeasured", None)]
    complete(queue, 1.)
    # Post-registration edits cannot change the frozen conditional question.
    conditional["conditions_of_applicability"][1]["threshold"] = 0
    atomic_json(path, conditional)
    monkeypatch.setattr(knowledge, "compile_memory", lambda *args, **kwargs: {})
    plain, checked = [knowledge.readout(checkout, "reusable", "Observed", "Control", "Stop", study_id=s["id"])
                      for s in (first, conditional)]
    assert plain["attempt_ids"] == checked["attempt_ids"]
    assert "conditions_of_applicability" not in plain["decision_outcomes"][0]
    assert plain["decision_outcomes"][0]["outcome"] == "prediction_observed"
    result = checked["decision_outcomes"][0]
    assert result["contract_sha256"] != plain["decision_outcomes"][0]["contract_sha256"]
    assert result["observed"]["prediction"]["satisfied"] is True
    assert result["outcome"] == "inconclusive"
    assert [(c["status"], c["value"]) for c in result["conditions_of_applicability"]] == [
        ("met", "mog"), ("not_met", 1.0)]
    assert checked["task_results"][0]["gate_status"] == "PASS"


def test_measured_condition_controls_falsification_and_missing_evidence(checkout):
    study = ready_study(checkout)
    study["conditions_of_applicability"] = [
        {"assumption": "The critic has measurable slope.", "task_id": "t1",
         "final_metric": "slope", "op": ">=", "threshold": .001}]
    request = resolve_idea(checkout, "reusable", study=study)
    for rows, status, outcome in (
        ([{"score": .4, "slope": .001}], "met", "falsified"),
        ([{"score": .9, "slope": .001}], "met", "prediction_observed"),
        ([{"score": .4, "slope": 0.}], "not_met", "inconclusive"),
        ([{"score": .4}], "unmeasured", "incomplete"),
        ([{"score": .4, "slope": float("nan")}], "unmeasured", "incomplete"),
        ([{"score": .4, "slope": True}], "unmeasured", "incomplete"),
        ([{"score": .4, "slope": 1.}] * 2, "unmeasured", "incomplete"),
    ):
        result = decisions.evaluate(request, [{"task_id": "t1", "gate_status": "FAIL", "metrics": m} for m in rows])
        condition = result["conditions_of_applicability"][0]
        assert (condition["status"], result["outcome"]) == (status, outcome)
        if status == "unmeasured":
            assert condition["value"] is None
    row = {"task_id": "t1", "gate_status": "INVALID", "metrics": {"slope": 1., "score": 1.}}
    assert decisions.evaluate(request, [row])["conditions_of_applicability"][0]["status"] == "unmeasured"


def test_invalid_condition_references_caught_in_planning(checkout):
    study = ready_study(checkout)
    condition = {"task_id": "t1", "task_field": ["execution", "prior", "typo"],
                 "equals": "mog", "assumption": "Matched prior"}
    study["conditions_of_applicability"] = [condition]
    req = resolve_idea(checkout, "reusable", study=study)
    assert any("does not resolve" in b for b in req["study_review"]["blockers"])
    condition.update(task_id="t2", task_field=["execution", "prior", "kind"])
    req = resolve_idea(checkout, "reusable", study=study)
    assert any("outside the study scope" in b for b in req["study_review"]["blockers"])
    condition.update(final_metric="score", op=">=", threshold=1.)
    with pytest.raises(ValueError, match="exactly one"):
        studies.validate_study(study)
