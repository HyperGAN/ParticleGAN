"""CPU contract, cross-family preflight, oracle, GIF, RNG, and continuation tests for rev-27 slider coverage."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import api_conditionals, api_contract, api_slider_coverage as sc
from experiments.forge.adapters import adapter_preflight
from experiments.forge.contracts import file_hash, stable_hash
from experiments.forge.initialization import task_initializer
from experiments.forge.observations import observed_contract
from experiments.forge.planning import plan_summary, resolve_idea
from experiments.forge.slider_coverage_adapter import (
    ADAPTER,
    SLIDER_COVERAGE_KINDS,
    grade as grade_slider_coverage,
    run as run_slider_coverage,
    validate_task,
)
from experiments.forge.studies import load_study
from experiments.forge.views import (
    grade_result,
    load_tasks,
    load_view,
    task_evaluation_fingerprint,
    task_execution_fingerprint,
    view_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]


def _prefix_task(task_id: str, *, steps: int = 4, observations: int = 2, eval_samples: int = 32) -> dict:
    task = deepcopy(load_tasks(ROOT)[task_id])
    task["id"] = f"{task_id}-software-prefix"
    task["execution"]["steps"] = steps
    task["execution"]["host_definition"]["steps"] = steps
    task["execution"]["host_definition"]["observations"] = observations
    task["execution"]["host_definition"]["minimum_stable_checks"] = 1
    task["execution"]["host_definition"]["eval_samples"] = eval_samples
    task["evaluation"]["observations"] = observations
    task["evaluation"]["minimum_stable_checks"] = 1
    task["evaluation"]["eval_samples"] = eval_samples
    return task


def test_slider_coverage_oracle_and_destructive_controls():
    controls = sc.oracle_controls()
    assert len(controls) == 18
    for name, entry in controls.items():
        assert entry["passed"] is entry["expected_pass"], f"oracle control mismatch {name}: {entry}"


def test_slider_coverage_tasks_view_rev27_and_studies(monkeypatch):
    tasks = load_tasks(ROOT)
    assert set(sc.TASKS) == SLIDER_COVERAGE_KINDS
    for tid in sc.TASKS:
        assert tid in tasks
        assert tasks[tid]["adapter"] == ADAPTER
        spec = validate_task(tasks[tid], root=ROOT)
        assert spec["kind"] == tid

    # Verify view rev-28 chains cleanly from archived rev-27 -> rev-26 and retains all 7 slider tasks in exact tiers.
    view = load_view(ROOT, "discriminator_stability")
    assert view["revision"] == 28
    prev27 = view["previous_revision"]
    assert prev27["revision"] == 27
    assert prev27["archive"] == "configs/forge/view-history/discriminator_stability-v27.json"
    v27 = json.loads((ROOT / prev27["archive"]).read_text(encoding="utf-8"))
    assert view_fingerprint(v27) == prev27["policy_fingerprint"]
    prev26 = v27["previous_revision"]
    assert prev26["revision"] == 26
    assert prev26["archive"] == "configs/forge/view-history/discriminator_stability-v26.json"
    v26 = json.loads((ROOT / prev26["archive"]).read_text(encoding="utf-8"))
    assert view_fingerprint(v26) == prev26["policy_fingerprint"]

    by_task = {a["task"]: a for a in view["assignments"]}
    expected_tiers = {
        "cap_cond_carrier_lockdown": (1, "required"),
        "cap_cond_fiber_bipolar_det": (1, "required"),
        "cap_cond_secant_and_thermal": (1, "required"),
        "cap_highd_cond_fiber_bank": (2, "stretch"),
        "cap_cond_finite_sample_memorization": (2, "stretch"),
        "cap_small_batch_critic_generalization": (2, "stretch"),
        "slider_adapter_combined_stretch": (4, "stretch"),
    }
    for tid, (tier, importance) in expected_tiers.items():
        assert by_task[tid]["qualification_tier"] == tier
        assert by_task[tid]["importance"] == importance

    # Focused diagnostic view holds all 7 new tasks.
    focused = load_view(ROOT, "slider_coverage_rev27")
    assert focused["evidence_scope"] == "research_diagnostic"
    assert [a["task"] for a in focused["assignments"]] == list(sc.TASKS)

    # All 3 matched L4 study configs load cleanly and plan with eligible tasks.
    monkeypatch.setattr("experiments.forge.sources._gpu_models", lambda: (("NVIDIA L4", 23034, "8.9"),))
    study_specs = (
        ("unified-v21-rev27-l4", "unified-v21", "discriminator_stability", 4, 87),
        ("unified-v21-aligned-laws-v5-l4", "unified-v21", "aligned-laws-v5", 1, 27),
        ("unified-v20-rev27-new7-l4", "unified-v20", "slider_coverage_rev27", 1, 7),
    )
    for sid, cand_id, view_id, through_tier, expected_total in study_specs:
        study = load_study(ROOT, sid)
        assert study["candidate"] == cand_id
        assert study["scope"]["view"] == view_id
        assert study["scope"]["cuda_model"] == "NVIDIA L4"
        req = resolve_idea(
            ROOT,
            cand_id,
            view_id=view_id,
            through_tier=through_tier,
            execution_backend="cuda",
            cuda_model="NVIDIA L4",
            study=study,
        )
        plan = plan_summary(req)
        assert len(plan["tasks"]) == expected_total
        for row in plan["tasks"]:
            if row["task"] in SLIDER_COVERAGE_KINDS:
                assert row["blockers"] == [], f"{cand_id} unexpectedly blocked on {row['task']}: {row}"
                assert row["permitted_by_tier_cap"] is True

    # Public-API toy registry exposes all 7 cases and validates under api_contract.
    case_map = {row["id"]: row for row in api_conditionals.list_cases()}
    for tid in sc.TASKS:
        assert tid in case_map
        api_contract.validate_case(case_map[tid])


def test_slider_coverage_cross_family_preflight_and_honest_blocking():
    tasks = load_tasks(ROOT)
    eligible_families = (
        "unified-v21",
        "unified-v20",
        "unified-v19",
        "axiom-v6",
        "minimal-v1",
        "bispf-v2",
        "ka2",
        "bcap-pure-adam-v2",
        "wfr-core",
        "rhbi-v11",
    )
    for cid in eligible_families:
        cand = json.loads((ROOT / f"configs/forge/ideas/{cid}.json").read_text(encoding="utf-8"))
        for tid in sc.TASKS:
            assert adapter_preflight(tasks[tid], cand, root=ROOT) == [], f"{cid} unexpectedly blocked on {tid}"

    for blocked_cid in ("atlas", "e22"):
        cand = json.loads((ROOT / f"configs/forge/ideas/{blocked_cid}.json").read_text(encoding="utf-8"))
        for tid in sc.TASKS:
            blockers = adapter_preflight(tasks[tid], cand, root=ROOT)
            assert blockers, f"{blocked_cid} should be honestly BLOCKED on {tid}"


def test_slider_coverage_preflight_and_grade_fail_closed():
    tasks = load_tasks(ROOT)
    cand = json.loads((ROOT / "configs/forge/ideas/unified-v21.json").read_text(encoding="utf-8"))
    base_task = tasks["cap_cond_carrier_lockdown"]
    assert adapter_preflight(base_task, cand, root=ROOT) == []

    bad_thresh = deepcopy(base_task)
    bad_thresh["evaluation"]["thresholds"][-1][-1] = 999.0
    assert adapter_preflight(bad_thresh, cand, root=ROOT)

    bad_prior = deepcopy(base_task)
    bad_prior["execution"]["prior"]["sigma"] = 0.0
    assert adapter_preflight(bad_prior, cand, root=ROOT)

    bad_host = deepcopy(base_task)
    bad_host["execution"]["host_definition"]["steps"] = 10
    assert adapter_preflight(bad_host, cand, root=ROOT)

    # Missing contract or GIF must never PASS.
    missing = grade_result(base_task, {"evidence": {"observations": [], "live": {}}})
    assert missing["status"] == "INCOMPLETE"

    tampered = grade_slider_coverage(
        base_task,
        {
            "slider_coverage_contract": {"schema_version": 1, "kind": "wrong"},
            "actual_training_gif": {"sha256": "deadbeef"},
            "observations": [],
            "live": {},
        },
    )
    assert tampered is not None and tampered[0] == "INVALID"


@pytest.mark.parametrize(
    ("task_id", "cand_id"),
    [
        ("cap_cond_carrier_lockdown", "unified-v21"),
        ("cap_cond_carrier_lockdown", "unified-v20"),
        ("cap_cond_fiber_bipolar_det", "unified-v21"),
        ("cap_cond_secant_and_thermal", "unified-v21"),
        ("cap_highd_cond_fiber_bank", "unified-v21"),
        ("cap_small_batch_critic_generalization", "unified-v21"),
    ],
)
def test_slider_coverage_software_prefix_gif_rng_and_grading(tmp_path: Path, task_id: str, cand_id: str):
    cand = json.loads((ROOT / f"configs/forge/ideas/{cand_id}.json").read_text(encoding="utf-8"))
    is_rgb = task_id == "cap_small_batch_critic_generalization"
    prefix_task = _prefix_task(
        task_id,
        steps=2 if is_rgb else 4,
        observations=1 if is_rgb else 2,
        eval_samples=32,
    )
    request = {"candidate": cand, "protocol": {"seed": 0}}
    out_dir = tmp_path / f"{task_id}_{cand_id}"
    receipt = run_slider_coverage(request, prefix_task, out_dir, "cpu")
    ev = receipt["evidence"]

    # Actual-training GIF exists and matches its recorded SHA-256.
    gif_info = ev["actual_training_gif"]
    gif_path = Path(gif_info["path"])
    assert gif_path.is_file()
    assert file_hash(gif_path) == gif_info["sha256"]
    assert gif_info["frames"] == (1 if is_rgb else 2)

    # All guards pass cleanly, including zero unintended RNG deviations.
    guards = ev["guards"]
    assert guards["all_finite"] is True
    assert guards["hooks_exercised"] is True
    assert guards["unintended_rng_deviations"] == 0

    # Grader returns a real numerical verdict (PASS or FAIL), never INVALID/INCOMPLETE/BLOCKED.
    assert ev["scoring_weights"] == "live"
    assert ev["executed_scoring_weights"] == "live"
    verdict = grade_result(prefix_task, receipt)
    assert verdict["status"] in {"PASS", "FAIL"}, verdict

    # Observed contract certification succeeds with zero gaps (required for certified Forge coverage).
    tid_prefix = prefix_task["id"]
    protocol = {"seed": 0}
    runtime = {"device": "cpu"}
    compute = {"backend": "cpu"}
    science = {
        "protocol": protocol,
        "seed": 0,
        "runtime": runtime,
        "compute": compute,
        "task_initializers": {tid_prefix: task_initializer(prefix_task, cand)},
        "execution": {tid_prefix: task_execution_fingerprint(prefix_task)},
        "evaluation": {tid_prefix: task_evaluation_fingerprint(prefix_task)},
    }
    witness, gaps = observed_contract(
        {"candidate": cand, "protocol": protocol, "runtime": runtime, "tasks": {tid_prefix: prefix_task}},
        {"task_id": tid_prefix, "task_ids": [tid_prefix], "science": science, "compatibility_key": stable_hash(science)},
        tid_prefix,
        receipt,
        {"runtime": runtime, "compute": compute},
    )
    assert gaps == [], f"unexpected observed_contract_gaps on {task_id}/{cand_id}: {gaps}"
    assert witness is not None and witness["sampling"]["scoring_weights"] == "live"

    # Tampering the observed contract or executed_scoring_weights fails closed as INVALID.
    tampered = deepcopy(receipt)
    tampered["evidence"]["slider_coverage_contract"]["kind"] = "tampered"
    assert grade_result(prefix_task, tampered)["status"] == "INVALID"
    missing_exec_w = deepcopy(receipt)
    missing_exec_w["evidence"].pop("executed_scoring_weights", None)
    assert grade_result(prefix_task, missing_exec_w)["status"] == "INVALID"


def test_slider_coverage_exact_checkpoint_continuation():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for tid in (
            "cap_cond_carrier_lockdown",
            "cap_cond_fiber_bipolar_det",
            "cap_cond_secant_and_thermal",
            "cap_highd_cond_fiber_bank",
        ):
            f_full = sc.build_case(tid, recipe_name="unified_v21", device="cpu", seed=0, max_steps=10)
            f_full.step()
            f_full.step()
            ckpt = deepcopy(f_full.state_dict())
            f_full.step()
            f_full.step()
            obs_full = f_full.observe(n=32, seed=777)

            f_resumed = sc.build_case(tid, recipe_name="unified_v21", device="cpu", seed=0, max_steps=10)
            f_resumed.load_state_dict(ckpt)
            f_resumed.step()
            f_resumed.step()
            obs_resumed = f_resumed.observe(n=32, seed=777)

            assert f_resumed.completed_steps == f_full.completed_steps == 4
            assert f_resumed.batch_sequence_sha256 == f_full.batch_sequence_sha256
            assert obs_resumed["metrics"] == obs_full["metrics"]
    finally:
        torch.set_num_threads(old_threads)
