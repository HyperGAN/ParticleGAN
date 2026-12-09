import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from experiments.forge import adapters, views
from experiments.forge.contracts import stable_hash
from experiments.forge.operator_parity_contract import ID, context_for
from experiments.forge.planning import load_idea
from experiments.forge.sampling import task_blockers

ROOT = Path(__file__).resolve().parents[1]
TASK = json.loads((ROOT / f"configs/forge/tasks/{ID}.json").read_text())
CANDIDATE = load_idea(ROOT, "axiom-v1")
REQUEST = {"candidate": CANDIDATE, "tasks": {ID: TASK},
           "protocol": json.loads((ROOT / "configs/forge/protocols/screening.json").read_text())}


def test_registered_task_is_candidate_bound_and_detects_contract_drift():
    assert views.load_view(ROOT, "operator_realization_diagnostic")["assignments"][0]["task"] == ID
    assert task_blockers(TASK) == []
    assert adapters.adapter_preflight(TASK, CANDIDATE, root=ROOT) == []
    alternative = load_idea(ROOT, "bispf-optimized-v1")
    assert (context_for({**REQUEST, "candidate": alternative}, TASK, "cpu", ROOT).recipe.to_dict()
            != context_for(REQUEST, TASK, "cpu", ROOT).recipe.to_dict())
    with pytest.raises(ValueError, match="seed"):
        context_for({**REQUEST, "protocol": {"seed": 1}}, TASK, "cpu", ROOT)
    modified = deepcopy(TASK)
    modified["execution"]["host_definition"]["reference_motion_floor"] = 1.
    assert adapters.adapter_preflight(modified, CANDIDATE, root=ROOT)
    assert views.grade_result(modified, None)["status"] == "INVALID"


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    threads, det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            return adapters.run_task(REQUEST, {"task_id": ID}, tmp_path_factory.mktemp("operator-parity"), "cpu")
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(det)


def test_actual_run_and_missing_or_inconsistent_evidence(result):
    assert views.grade_result(TASK, result)["status"] == "PASS"
    missing = deepcopy(result)
    del missing["evidence"]["operator_parity"]["displacements"][-1]["D"]["output"]
    assert views.grade_result(TASK, missing)["status"] == "INCOMPLETE"
    wrong_inputs = deepcopy(result)
    wrong_inputs["evidence"]["operator_parity"]["batch_hashes_by_arm"]["conv1x1"].reverse()
    assert views.grade_result(TASK, wrong_inputs)["status"] == "INVALID"
    wrong_score = deepcopy(result)
    wrong_score["evidence"]["observations"][0]["max_relative_step_error"] = 0.
    assert views.grade_result(TASK, wrong_score)["status"] == "INVALID"


def test_grade_uses_raw_measurements_at_scientific_boundary(result):
    modified = deepcopy(result)
    evidence = modified["evidence"]
    pair = evidence["operator_parity"]["displacements"][-1]["G"]["output"]
    pair[1] = math.nextafter(.05, math.inf) * max(pair[0], 1e-6)
    measured = pair[1] / max(pair[0], 1e-6)
    assert measured > .05
    for point in (evidence["live"], evidence["observations"][-1]):
        point["max_relative_step_error"] = .05
    assert views.grade_result(TASK, modified)["status"] == "INVALID"
    for point in (evidence["live"], evidence["observations"][-1]):
        point["max_relative_step_error"] = measured
    assert views.grade_result(TASK, modified)["status"] == "FAIL"


@pytest.mark.parametrize(("field", "replacement"), [("lr", 0.007), ("critic_formulation", "bispf")])
def test_applied_recipe_is_bound_to_selected_candidate(result, field, replacement):
    damaged = deepcopy(result)
    recipe = damaged["recipe"]
    assert recipe[field] != replacement
    recipe[field] = replacement
    assert views.grade_result(TASK, damaged, candidate=CANDIDATE)["status"] == "INVALID"


def test_matching_forged_trainer_hashes_do_not_certify_the_applied_recipe(result):
    damaged = deepcopy(result)
    for arm in damaged["evidence"]["operator_parity"]["initial_by_arm"].values():
        arm["recipe_sha256"] = "0" * 64
    assert views.grade_result(TASK, damaged)["status"] == "INVALID"


@pytest.mark.parametrize(("value", "status"), [("ema", "INVALID"), (None, "INCOMPLETE")])
def test_executed_live_weights_are_required(result, value, status):
    damaged = deepcopy(result)
    if value is None:
        del damaged["evidence"]["executed_scoring_weights"]
    else:
        damaged["evidence"]["executed_scoring_weights"] = value
    assert views.grade_result(TASK, damaged)["status"] == status


def test_selected_candidate_identity_and_declared_fields(result):
    assert result["candidate_card"] == CANDIDATE
    assert result["candidate_card_sha256"] == stable_hash(CANDIDATE)
    assert views.grade_result(TASK, result, candidate=CANDIDATE)["status"] == "PASS"
    alternate = load_idea(ROOT, "bispf-optimized-v1")
    assert views.grade_result(TASK, result, candidate=alternate)["status"] == "INVALID"

    missing = deepcopy(result)
    del missing["candidate_card"]
    del missing["candidate_card_sha256"]
    assert views.grade_result(TASK, missing, candidate=CANDIDATE)["status"] == "INCOMPLETE"

    wrong_hash = deepcopy(result)
    wrong_hash["candidate_card_sha256"] = "0" * 64
    assert views.grade_result(TASK, wrong_hash)["status"] == "INVALID"

    # Keep the embedded hash internally consistent. The independent request
    # identifies the selected candidate even if two IDs resolve to the same recipe.
    renamed = deepcopy(result)
    renamed["candidate_card"]["id"] = alternate["id"]
    renamed["candidate_card_sha256"] = stable_hash(renamed["candidate_card"])
    assert views.grade_result(TASK, renamed, candidate=CANDIDATE)["status"] == "INVALID"

    reconfigured = deepcopy(result)
    reconfigured["candidate_card"]["recipe_overrides"]["lr"] *= 0.5
    reconfigured["candidate_card_sha256"] = stable_hash(reconfigured["candidate_card"])
    assert views.grade_result(TASK, reconfigured)["status"] == "INVALID"


def _verify_midpoint(directory):
    """Load both complete public trainers and rescore their remaining updates in a fresh process."""
    from benchmarks.toy_audit import api_aligned_laws_45 as host
    from benchmarks.toy_audit.operator_parity import observe
    from experiments.forge.operator_parity import _audit_step, _displacements
    from experiments.forge.operator_parity_contract import FIXTURE_ID
    from experiments.forge.state import state_digest

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evidence = json.loads((directory / "adapter-receipt.json").read_text())["evidence"]
    context = context_for(REQUEST, TASK, "cpu", ROOT)
    fixture = host.build_case(FIXTURE_ID, seed=0, max_steps=8, device="cpu", components=context)
    saved = torch.load(directory / "midpoint/provenance/provenance-state.pt", weights_only=False)
    fixture.load_state_dict(saved["fixture"])
    context.streams.load_state_dict(saved["streams"])
    for trainer in (fixture.trainer, fixture.aux_trainers["conv1x1"]):
        _audit_step(trainer, [])
    previous = observe(fixture, saved["query_panels"])
    assert state_digest(previous) == state_digest(saved["previous_features"])
    for step in range(4, 8):
        with torch.autograd.grad_mode.set_multithreading_enabled(False):
            fixture.step()
        current = observe(fixture, saved["query_panels"])
        assert _displacements(previous, current)[0] == evidence["operator_parity"]["displacements"][step]
        previous = current
    final = torch.load(directory / "provenance/provenance-state.pt", weights_only=False)
    assert state_digest(fixture.state_dict()) == state_digest(final["fixture"])
    assert state_digest(context.streams.state_dict()) == state_digest(final["streams"])


def test_registered_midpoint_replays_in_fresh_process(result):
    import subprocess
    import sys

    directory = Path(result["evidence"]["provenance_checkpoint"]["artifact_root"]).parent
    command = ("import runpy,sys; from pathlib import Path; "
               "runpy.run_path(sys.argv[1])['_verify_midpoint'](Path(sys.argv[2]))")
    subprocess.run([sys.executable, "-c", command, __file__, str(directory)], cwd=ROOT, check=True)
