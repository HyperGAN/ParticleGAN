"""CPU contract, cross-family preflight, oracle, GIF, RNG, counter, and continuation tests for rev-28 3D sequence tasks."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from benchmarks.toy_audit import api_conditionals, api_contract, api_sequence_3d as s3d
from experiments.forge.adapters import adapter_preflight
from experiments.forge.contracts import file_hash, stable_hash
from experiments.forge.initialization import task_initializer
from experiments.forge.leaderboard_contract import load_fixed_test_list
from experiments.forge.observations import observed_contract
from experiments.forge.sequence_3d_adapter import (
    ADAPTER,
    SEQUENCE_3D_KINDS,
    grade as grade_sequence_3d,
    run as run_sequence_3d,
    validate_task,
)
from experiments.forge.views import (
    grade_result,
    load_tasks,
    load_view,
    task_evaluation_fingerprint,
    task_execution_fingerprint,
    view_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]


def _prefix_task(task_id: str, *, steps: int = 2, observations: int = 1, eval_samples: int = 32) -> dict:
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


def test_sequence_3d_oracle_and_destructive_controls():
    controls = s3d.oracle_controls()
    assert len(controls) == 32
    for name, entry in controls.items():
        assert entry["passed"] is entry["expected_pass"], f"oracle control mismatch {name}: {entry}"

    # Verify exact step-0 3D Conv1d(k=1) vs flat 2D Linear mathematical isomorphism < 1e-6.
    fixture = s3d.build_case("cap_3d_tensor_reshape_and_op_parity", recipe_name="unified_v21", device="cpu", seed=0, max_steps=10)
    assert fixture.step0_iso_err < 1e-6

    # Nonfinite outputs fail closed cleanly without raising.
    law1 = s3d._Subspace16Mode3DLaw(seed=0)
    bad = s3d.score_cap_3d_tensor_reshape_and_op_parity(
        torch.full((16, 16, 16), float("nan")),
        torch.zeros((16, 256)),
        law1,
        slope_3d=0.4,
        slope_2d=0.4,
        output_shape_ok=True,
        seed=0,
    )
    assert bad["passed"] is False and any("finite_fraction" in b for b in bad["failed_bounds"])


def test_sequence_3d_batch_normalized_d_forward_counter_is_gaming_proof():
    """Batch-normalized D forward counting cannot be gamed by concatenating batches into one call."""
    disc_sep = nn.Linear(8, 1)
    disc_cat = nn.Linear(8, 1)
    c_sep = s3d._BatchNormalizedDForwardCounter(disc_sep)
    c_cat = s3d._BatchNormalizedDForwardCounter(disc_cat)

    x_r = torch.zeros((16, 8))
    x_f = torch.ones((16, 8))
    x_cat = torch.cat((x_r, x_f), dim=0)  # 32 == 2 * B

    c_sep.begin_step(16)
    _ = disc_sep(x_r)
    _ = disc_sep(x_f)
    c_sep.end_step()

    c_cat.begin_step(16)
    _ = disc_cat(x_cat)
    c_cat.end_step()

    assert c_sep.mean_per_step == pytest.approx(2.0)
    assert c_cat.mean_per_step == pytest.approx(2.0)

    # Calls outside begin_step/end_step (e.g. read-only evaluation) are never charged.
    _ = disc_cat(x_cat)
    assert c_cat.mean_per_step == pytest.approx(2.0)

    # Checkpoint restoration reproduces exact running counter state.
    saved = deepcopy(c_sep.state_dict())
    c_restored = s3d._BatchNormalizedDForwardCounter(nn.Linear(8, 1))
    c_restored.load_state_dict(saved)
    assert c_restored.state_dict() == saved
    assert c_restored.mean_per_step == pytest.approx(2.0)


def test_sequence_3d_tasks_view_rev28_and_focused_view():
    tasks = load_tasks(ROOT)
    assert set(s3d.TASKS) == SEQUENCE_3D_KINDS
    for tid in s3d.TASKS:
        assert tid in tasks
        assert tasks[tid]["adapter"] == ADAPTER
        spec = validate_task(tasks[tid], root=ROOT)
        assert spec["kind"] == tid

    # Verify view rev-28 chains cleanly from byte-archived rev-27 and places all 7 tasks in exact tiers.
    view = load_view(ROOT, "discriminator_stability")
    assert view["revision"] == 28
    prev27 = view["previous_revision"]
    assert prev27["revision"] == 27
    assert prev27["archive"] == "configs/forge/view-history/discriminator_stability-v27.json"
    v27 = json.loads((ROOT / prev27["archive"]).read_text(encoding="utf-8"))
    assert view_fingerprint(v27) == prev27["policy_fingerprint"]

    by_task = {a["task"]: a for a in view["assignments"]}
    expected_tiers = {
        "cap_3d_tensor_reshape_and_op_parity": (1, "required"),
        "cap_3d_small_strata_dispersion": (1, "required"),
        "cap_3d_transformer_margin_saturation": (1, "required"),
        "cap_3d_discrete_cond_diversity": (1, "stretch"),
        "cap_3d_sparse_critic_revival": (2, "stretch"),
        "cap_3d_discrete_thermal_settling": (2, "stretch"),
        "cap_3d_seq_probe_efficiency": (2, "stretch"),
        "cap_3d_mixed_cond_stratum_scaling": (2, "stretch"),
        "seq3d_bytegan_transformer_stretch": (4, "stretch"),
    }
    for tid, (tier, importance) in expected_tiers.items():
        assert by_task[tid]["qualification_tier"] == tier
        assert by_task[tid]["importance"] == importance

    # Focused diagnostic view holds all 9 new tasks at Tier 1 diagnostic.
    focused = load_view(ROOT, "sequence_3d_coverage_rev28")
    assert focused["evidence_scope"] == "research_diagnostic"
    assert [a["task"] for a in focused["assignments"]] == list(s3d.TASKS)

    # Dated full-suite fixed list advances 77 -> 86 while preserving 2026-12-16 untouched.
    fixed = load_fixed_test_list(ROOT)
    prior_1216 = load_fixed_test_list(ROOT, "configs/forge/leaderboards/technique-inventory-full-suite-2026-12-16.json")
    assert fixed is not None and fixed["dated"] == "2026-12-21" and len(fixed["tests"]) == 86
    assert prior_1216 is not None and prior_1216["dated"] == "2026-12-16" and len(prior_1216["tests"]) == 77
    assert set(fixed["tests"]) - set(prior_1216["tests"]) == set(s3d.TASKS)

    # Public-API toy registry exposes all 9 cases and validates under api_contract.
    case_map = {row["id"]: row for row in api_conditionals.list_cases()}
    for tid in s3d.TASKS:
        assert tid in case_map
        api_contract.validate_case(case_map[tid])


def test_sequence_3d_cross_family_preflight_and_honest_blocking():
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
        for tid in s3d.TASKS:
            assert adapter_preflight(tasks[tid], cand, root=ROOT) == [], f"{cid} unexpectedly blocked on {tid}"

    for blocked_cid in ("atlas", "e22"):
        cand = json.loads((ROOT / f"configs/forge/ideas/{blocked_cid}.json").read_text(encoding="utf-8"))
        for tid in s3d.TASKS:
            blockers = adapter_preflight(tasks[tid], cand, root=ROOT)
            assert blockers, f"{blocked_cid} should be honestly BLOCKED on {tid}"


def test_sequence_3d_preflight_and_grade_fail_closed():
    tasks = load_tasks(ROOT)
    cand = json.loads((ROOT / "configs/forge/ideas/unified-v21.json").read_text(encoding="utf-8"))
    base_task = tasks["cap_3d_tensor_reshape_and_op_parity"]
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

    tampered = grade_sequence_3d(
        base_task,
        {
            "sequence_3d_contract": {"schema_version": 1, "kind": "wrong"},
            "actual_training_gif": {"sha256": "deadbeef"},
            "observations": [],
            "live": {},
        },
    )
    assert tampered is not None and tampered[0] == "INVALID"


@pytest.mark.parametrize(
    ("task_id", "cand_id"),
    [
        ("cap_3d_tensor_reshape_and_op_parity", "unified-v21"),
        ("cap_3d_tensor_reshape_and_op_parity", "unified-v20"),
        ("cap_3d_discrete_cond_diversity", "unified-v21"),
        ("cap_3d_transformer_margin_saturation", "unified-v21"),
        ("cap_3d_sparse_critic_revival", "unified-v21"),
        ("cap_3d_discrete_thermal_settling", "unified-v21"),
        ("cap_3d_seq_probe_efficiency", "unified-v21"),
        ("cap_3d_small_strata_dispersion", "unified-v21"),
        ("cap_3d_mixed_cond_stratum_scaling", "unified-v21"),
        ("seq3d_bytegan_transformer_stretch", "unified-v21"),
    ],
)
def test_sequence_3d_software_prefix_gif_rng_and_grading(tmp_path: Path, task_id: str, cand_id: str):
    cand = json.loads((ROOT / f"configs/forge/ideas/{cand_id}.json").read_text(encoding="utf-8"))
    prefix_task = _prefix_task(task_id, steps=2, observations=1, eval_samples=32)
    request = {"candidate": cand, "protocol": {"seed": 0}}
    out_dir = tmp_path / f"{task_id}_{cand_id}"
    receipt = run_sequence_3d(request, prefix_task, out_dir, "cpu")
    ev = receipt["evidence"]

    # Actual-training GIF exists and matches its recorded SHA-256.
    gif_info = ev["actual_training_gif"]
    gif_path = Path(gif_info["path"])
    assert gif_path.is_file()
    assert file_hash(gif_path) == gif_info["sha256"]
    assert gif_info["frames"] == 1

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

    # Observed contract certification succeeds with zero gaps.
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
    tampered["evidence"]["sequence_3d_contract"]["kind"] = "tampered"
    assert grade_result(prefix_task, tampered)["status"] == "INVALID"
    missing_exec_w = deepcopy(receipt)
    missing_exec_w["evidence"].pop("executed_scoring_weights", None)
    assert grade_result(prefix_task, missing_exec_w)["status"] == "INVALID"


def test_sequence_3d_exact_checkpoint_continuation():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for tid in (
            "cap_3d_tensor_reshape_and_op_parity",
            "cap_3d_discrete_cond_diversity",
            "cap_3d_transformer_margin_saturation",
            "cap_3d_discrete_thermal_settling",
            "cap_3d_seq_probe_efficiency",
            "cap_3d_small_strata_dispersion",
            "cap_3d_mixed_cond_stratum_scaling",
        ):
            f_full = s3d.build_case(tid, recipe_name="unified_v21", device="cpu", seed=0, max_steps=10)
            f_full.step()
            ckpt = deepcopy(f_full.state_dict())
            f_full.step()
            obs_full = f_full.observe(n=32, seed=777)

            f_resumed = s3d.build_case(tid, recipe_name="unified_v21", device="cpu", seed=0, max_steps=10)
            f_resumed.load_state_dict(ckpt)
            f_resumed.step()
            obs_resumed = f_resumed.observe(n=32, seed=777)

            assert f_resumed.completed_steps == f_full.completed_steps == 2
            assert f_resumed.batch_sequence_sha256 == f_full.batch_sequence_sha256
            assert obs_resumed["metrics"] == obs_full["metrics"]
    finally:
        torch.set_num_threads(old_threads)


def test_sequence_3d_fresh_process_import_isolation():
    """Importing sequence_3d modules in a fresh process must not mutate ambient RNG or Recipe defaults."""
    code = (
        "import torch; "
        "from particlegan import get_recipe; "
        "before_rng = torch.get_rng_state().clone(); "
        "before_recipe = get_recipe().to_dict(); "
        "import benchmarks.toy_audit.api_sequence_3d as s3d; "
        "import experiments.forge.sequence_3d_adapter as adp; "
        "assert len(s3d.TASKS) == 9 and adp.ADAPTER == 'sequence_3d'; "
        "assert torch.equal(before_rng, torch.get_rng_state()); "
        "assert get_recipe().to_dict() == before_recipe; "
        "print('FRESH_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FRESH_IMPORT_OK" in proc.stdout
