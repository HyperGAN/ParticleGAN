"""Unit & semantic-control tests for the 2026-11-28 Forge scorer, timeout, and task calibration upgrades."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import gaussian1d_quality, ring16_quality
from benchmarks.transfer_suite import vector_tasks
from experiments.forge import adapters, imageprofiles, word_hold_v2
from experiments.forge.experiment_docs import load_laws_registry, validate_task_documentation, _law_lookup
from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
from experiments.forge.planning import load_idea
from experiments.forge.preflight import task_preflight
from experiments.forge.priors import RECIPE_PRIOR_CONTRACT
from experiments.forge.sampling import (
    JOINT_WORDS_CLEAN,
    PUBLIC_PRIOR_CLEAN,
    executed_receipt,
)
from experiments.forge.views import grade_result, load_tasks, qualify, validate_view
from experiments.forge.word_tasks import schedule as word_schedule

ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_IDS = ("axiom-v5", "unified-v15", "bispf-v2")


def _prior_policy(update: str = "learned") -> dict:
    return {
        "contract": RECIPE_PRIOR_CONTRACT,
        "applicability": "latent_prior",
        "update": update,
        "trainable_locations": update == "learned",
        "regularizer": "vicreg",
        "weight": 0.0,
        "target_std": 1.0,
        "eps": 1e-4,
        "l2": 0.0,
    }


def _passes_thresholds(metrics: dict, thresholds: list[list]) -> tuple[bool, list[str]]:
    failed: list[str] = []
    for name, op, bound in thresholds:
        val = metrics.get(name)
        ok = (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            and (
                float(val) <= float(bound)
                if op == "<="
                else float(val) >= float(bound)
                if op == ">="
                else float(val) == float(bound)
                if op == "=="
                else False
            )
        )
        if not ok:
            failed.append(f"{name} {op} {bound}")
    return (len(failed) == 0), failed


def test_vector_unequal_mass_v2_contract_oracle_and_negative_controls():
    tasks = load_tasks(ROOT)
    task = tasks["vector_unequal_mass_v2"]
    assert task["adapter"] == "transfer_vector"
    assert task["execution"]["host_definition"]["particles"] == 512
    assert task["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    assert "learnable" not in task["execution"]["prior"]
    assert task["evaluation"]["gate_policy"]["id"] == "forge-vector-core-spill-v4"
    assert task["evaluation"]["gate_policy"]["finite_atom_exemptions"] is False
    expected_thresholds = deepcopy(vector_tasks.CORE_SPILL_BOUNDS_V4) + [["min_mass_ratio", ">=", 0.25]]
    assert task["evaluation"]["thresholds"] == expected_thresholds
    assert task["evaluation"]["observations"] == 24
    assert task["evaluation"]["minimum_stable_checks"] == 5

    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []
        assert task_preflight(deepcopy(task), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    spec = deepcopy(task["execution"]["host_definition"])
    spec["thresholds"] = task["evaluation"]["thresholds"]

    # Oracle sample from true distribution passes all Protocol v4 core+spill + rare-mode bounds.
    rng = torch.Generator(device="cpu").manual_seed(0)
    oracle = vector_tasks.sample_target(spec, 4096, rng, 1200)
    oracle_metrics = vector_tasks.score_samples(oracle, spec, 1200)
    ok, failed = _passes_thresholds(oracle_metrics, task["evaluation"]["thresholds"])
    assert ok, f"oracle failed: {failed} ({oracle_metrics})"

    # Core+spill resilience: 1 isolated stray outlier on the rare mode stays within 5% spill
    # and does NOT spuriously blow up 4-sigma core covariance error (unlike unclipped v1).
    one_stray = oracle.clone()
    one_stray[0] = torch.tensor([0.0, 0.0])
    one_stray_m = vector_tasks.score_samples(one_stray, spec, 1200)
    assert one_stray_m["component_core_covariance_error"] <= 0.5
    assert one_stray_m["max_component_spill"] <= 0.05

    # Negative control 1: real inter-mode bridge spill on the rare mode (>5% outside 3-sigma) fails max_component_spill.
    means = torch.tensor(spec["means"])
    assign = torch.cdist(oracle, means).argmin(1)
    bridged = oracle.clone()
    rare_idx = torch.where(assign == 3)[0]
    bridged[rare_idx[: max(12, len(rare_idx) // 3)]] = torch.tensor([0.6, 0.6])
    bridged_m = vector_tasks.score_samples(bridged, spec, 1200)
    assert bridged_m["max_component_spill"] > 0.05
    assert not _passes_thresholds(bridged_m, task["evaluation"]["thresholds"])[0]

    # Negative control 2: collapsing the rare 2% mode to a point fails component_core_min_eigen_ratio.
    collapsed_rare = oracle.clone()
    collapsed_rare[rare_idx] = means[3]
    collapsed_m = vector_tasks.score_samples(collapsed_rare, spec, 1200)
    assert collapsed_m["component_core_min_eigen_ratio"] < 0.15
    assert not _passes_thresholds(collapsed_m, task["evaluation"]["thresholds"])[0]

    # Negative control 3: dropping the rare 2% mode fails min_mass_ratio.
    dropped_rare = oracle.clone()
    dropped_rare[rare_idx] = means[0]
    dropped_m = vector_tasks.score_samples(dropped_rare, spec, 1200)
    assert dropped_m["min_mass_ratio"] < 0.25
    assert not _passes_thresholds(dropped_m, task["evaluation"]["thresholds"])[0]


def test_ring16_acquisition_v2_contract_oracle_and_negative_controls():
    tasks = load_tasks(ROOT)
    task = tasks["ring16_acquisition_v2"]
    assert task["adapter"] == "transfer_vector"
    assert task["evaluation"]["evaluator"] == "benchmarks.transfer_suite.protocol:test_verdict"
    assert task["evaluation"]["sample_evaluator"] == "benchmarks.toy_audit.ring16_quality:score_samples"
    assert task["evaluation"]["observations"] == 24
    assert task["evaluation"]["minimum_stable_checks"] == 5
    assert task["resources"]["timeout_seconds"] == 600
    assert task["evaluation"]["gate_policy"]["id"] == "ring16-acquisition-core-spill-v4"
    threshold_names = [row[0] for row in task["evaluation"]["thresholds"]]
    assert threshold_names == [
        "sample_count",
        "modes",
        "mass_tv",
        "hq",
        "component_core_covariance_error",
        "component_core_min_eigen_ratio",
        "max_component_spill",
    ]

    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []
        assert task_preflight(deepcopy(task), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    spec = deepcopy(task["execution"]["host_definition"])
    spec["thresholds"] = task["evaluation"]["thresholds"]

    # Oracle sample passes cleanly.
    rng = torch.Generator(device="cpu").manual_seed(0)
    oracle = vector_tasks.sample_target(spec, 4096, rng, 1600)
    oracle_m = ring16_quality.score_samples(oracle, spec, 1600)
    ok, failed = _passes_thresholds(oracle_m, task["evaluation"]["thresholds"])
    assert ok, f"ring16 oracle failed: {failed} ({oracle_m})"

    # Negative control 1: chord spill on mode 0 (>5% outside 3-sigma) fails max_component_spill.
    means = torch.tensor(spec["means"])
    assign = torch.cdist(oracle, means).argmin(1)
    m0 = torch.where(assign == 0)[0]
    spilled = oracle.clone()
    spilled[m0[: max(25, len(m0) // 4)]] = 0.5 * (means[0] + means[1])
    spilled_m = ring16_quality.score_samples(spilled, spec, 1600)
    assert spilled_m["max_component_spill"] > 0.05
    assert not _passes_thresholds(spilled_m, task["evaluation"]["thresholds"])[0]

    # Negative control 2: dropping one mode fails modes >= 16.
    dropped = oracle.clone()
    dropped[m0] = means[1]
    dropped_m = ring16_quality.score_samples(dropped, spec, 1600)
    assert dropped_m["modes"] < 16
    assert not _passes_thresholds(dropped_m, task["evaluation"]["thresholds"])[0]

    # Negative control 3: collapsing one mode to a delta fails component_core_min_eigen_ratio.
    collapsed = oracle.clone()
    collapsed[m0] = means[0]
    collapsed_m = ring16_quality.score_samples(collapsed, spec, 1600)
    assert collapsed_m["component_core_min_eigen_ratio"] < 0.15
    assert not _passes_thresholds(collapsed_m, task["evaluation"]["thresholds"])[0]


def test_gaussian1d_smoke_v2_sustained_terminal_gate_and_bounded_cpu_run(tmp_path):
    tasks = load_tasks(ROOT)
    task = tasks["gaussian1d_smoke_v2"]
    assert task["adapter"] == "transfer_vector"
    assert task["evaluation"]["kind"] == "transfer_sustained"
    assert task["evaluation"]["evaluator"] == "benchmarks.transfer_suite.protocol:test_verdict"
    assert task["evaluation"]["sample_evaluator"] == "benchmarks.toy_audit.gaussian1d_quality:score_samples"
    assert task["evaluation"]["observations"] == 24
    assert task["evaluation"]["minimum_stable_checks"] == 5
    assert task["execution"]["prior"]["sigma"] == pytest.approx(0.1)
    assert task["execution"]["produces_state"] is False
    assert task["resources"]["timeout_seconds"] == 180

    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []
        assert task_preflight(deepcopy(task), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    # Verify oracle passes and shifted/collapsed negative controls fail gaussian1d_quality.
    spec = task["execution"]["host_definition"]
    oracle = gaussian1d_quality.sample_target(spec, 4096, torch.Generator().manual_seed(0))
    oracle_m = gaussian1d_quality.score_samples(oracle, spec)
    assert _passes_thresholds(oracle_m, task["evaluation"]["thresholds"])[0]
    assert not _passes_thresholds(gaussian1d_quality.score_samples(oracle + 0.5, spec), task["evaluation"]["thresholds"])[0]
    assert not _passes_thresholds(gaussian1d_quality.score_samples(torch.full_like(oracle, 2.0), spec), task["evaluation"]["thresholds"])[0]

    # Grading: transient early pass (passing checks 1..19, failing check 21) MUST FAIL under 5-check terminal gate.
    steps = task["execution"]["steps"]
    ckpts = [math.ceil(i * steps / 24) for i in range(1, 25)]
    good = {
        "sample_count": 4096,
        "finite_fraction": 1.0,
        "mean_error_sigma": 0.03,
        "std_ratio": 1.01,
        "cdf_ks": 0.015,
    }
    bad = {**good, "cdf_ks": 0.12}
    guards = {
        "all_finite": True,
        "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
        "hooks_exercised": True,
        "mechanism_audit": {
            "mechanisms": {
                name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
                for name in MECHANISM_NAMES
            }
        },
        "unintended_rng_deviations": 0,
    }
    base_ev = {
        **executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean"),
        "scoring_weights": "live",
        "prior_policy": _prior_policy("learned"),
        "guards": guards,
    }

    transient_obs = [{"step": s, **(bad if idx == 20 else good)} for idx, s in enumerate(ckpts)]
    assert grade_result(task, {"evidence": {**base_ev, "observations": transient_obs, "live": deepcopy(good)}})["status"] == "FAIL"

    # Terminal 5 checks (indices 19..23) + live passing -> PASS even if early checks failed.
    sustained_obs = [{"step": s, **(bad if idx < 19 else good)} for idx, s in enumerate(ckpts)]
    assert grade_result(task, {"evidence": {**base_ev, "observations": sustained_obs, "live": deepcopy(good)}})["status"] == "PASS"

    # Bounded 24-step CPU smoke through adapters.run_task executes cleanly without digest overhead or RNG drift.
    tiny = deepcopy(task)
    tiny["execution"]["steps"] = 24
    tiny["execution"]["host_definition"]["steps"] = 24
    cand = {"id": "tiny-bispf", "recipe_preset": "bispf", "claim_contract": {"sampling_law": "task_declared"}}
    req = {"candidate": cand, "protocol": {"seed": 0}, "tasks": {tiny["id"]: tiny}}
    raw = adapters.run_task(req, {"task_id": tiny["id"]}, tmp_path / "g1d_tiny", "cpu")
    assert len(raw["evidence"]["observations"]) == 24
    assert raw["evidence"]["guards"]["unintended_rng_deviations"] == 0
    assert raw["evidence"]["guards"]["optimizer_updates"] == {"generator": 24, "discriminator": 24, "prior": 24}
    assert "confirmations" not in raw["evidence"]
    # Grading 24-step output against 1000-step task fails closed as INCOMPLETE.
    assert grade_result(task, raw)["status"] == "INCOMPLETE"


def test_five_word_joint_hold_v2_contract_grading_and_qualify_continuity():
    tasks = load_tasks(ROOT)
    task = tasks["five_word_joint_hold_v2"]
    smoke = tasks["five_word_joint_smoke_1800s"]

    assert task["adapter"] == "word_joint"
    assert task["evaluation"]["kind"] == "word_hold_v2"
    assert task["evaluation"]["evaluator"] == "experiments.forge.word_hold_v2:grade"
    assert task["execution"]["continuation_of"] == "five_word_joint_smoke_1800s"
    assert task["dependencies"] == [{"task": "five_word_joint_smoke_1800s", "kind": "checkpoint"}]
    assert task["resources"]["timeout_seconds"] == 600
    assert task["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    assert "learnable" not in task["execution"]["prior"]

    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []
        assert task_preflight(deepcopy(task), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    # Reject contract tampering.
    bad_parent = deepcopy(task)
    bad_parent["execution"]["continuation_of"] = "five_word_joint_smoke"
    with pytest.raises(ValueError, match="five_word_joint_smoke_1800s"):
        word_hold_v2.validate_task(bad_parent)

    bad_steps = deepcopy(task)
    bad_steps["execution"]["steps"] = 2000
    with pytest.raises(ValueError, match="4000"):
        word_hold_v2.validate_task(bad_steps)

    # Synthetic full 25-check hold evidence + parent smoke evidence for qualify() continuity verification.
    good = {
        "sample_count": 1024,
        "quality_fraction": 1.0,
        "modes": 5,
        "mass_tv": 0.0,
        "reconstruction_exact": 1,
        "minimum_reconstruction_token_probability": 1.0,
    }
    prefix = 834
    hold_steps = [prefix] + [prefix + s for s in word_schedule(4000)]
    smoke_steps = word_schedule(20001)
    ckpt_sha = "c" * 64
    state_sha = "d" * 64
    train_sha = "a" * 64

    def _word_guards(total_steps: int, calls: int) -> dict:
        return {
            "all_finite": True,
            "hooks_exercised": True,
            "unintended_rng_deviations": 0,
            "optimizer_updates": {r: total_steps for r in ("generator", "encoder", "prior", "discriminator")},
            "mechanism_audit": {
                "schema_version": 1,
                "mechanisms": {
                    name: {"requested": False, "enabled": False, "calls": calls, "eligible": 0, "applied": 0}
                    for name in MECHANISM_NAMES
                },
            },
        }

    def _confirms(step_list: list[int]) -> list[dict]:
        return [
            {
                "step": s,
                "metrics": deepcopy(good),
                "primary_state_sha256": train_sha,
                "confirmed_state_sha256": train_sha,
                "training_state_unchanged": True,
                "independent_stream": "eval/live/word_confirmation",
                "reconstruction_stream": "eval/live/word_reconstruction_confirmation",
            }
            for s in step_list
        ]

    smoke_ev = {
        **executed_receipt(JOINT_WORDS_CLEAN, eval_output_noise="clean"),
        "scoring_weights": "live",
        "prior_policy": _prior_policy("learned"),
        "executed_updates": 20001,
        "completed_steps": 20001,
        "observations": [{"step": s, **good} for s in smoke_steps],
        "confirmations": _confirms(smoke_steps),
        "guards": _word_guards(20001, 20001),
        "checkpoint": {
            "path": "acquired-state.pt",
            "sha256": ckpt_sha,
            "state_sha256": state_sha,
            "training_state_sha256": train_sha,
            "completed_steps": prefix,
            "selection": "earliest_confirmed_passing_state",
        },
    }
    hold_ev = {
        **executed_receipt(JOINT_WORDS_CLEAN, eval_output_noise="clean"),
        "scoring_weights": "live",
        "prior_policy": _prior_policy("learned"),
        "executed_updates": 4000,
        "completed_steps": prefix + 4000,
        "observations": [{"step": s, **good} for s in hold_steps],
        "confirmations": _confirms(hold_steps),
        "guards": _word_guards(prefix + 4000, 4000),
        "continuity": {
            "prefix_steps": prefix,
            "parent_confirmed_step": prefix,
            "restored_exactly": True,
            "history_reset": False,
            "same_recipe_prior_architecture": True,
            "parent_smoke_status": "PASS",
            "parent_checkpoint_sha256": ckpt_sha,
            "parent_state_sha256": state_sha,
            "parent_compatibility_key": "compat-smoke-1800s",
        },
    }

    assert grade_result(smoke, {"evidence": smoke_ev})["status"] == "PASS"
    assert grade_result(task, {"evidence": hold_ev})["status"] == "PASS"

    # Failing restored state (index 0) or final check (index 24) fails hold.
    for fail_idx in (0, 24):
        mut = deepcopy(hold_ev)
        mut["observations"][fail_idx]["reconstruction_exact"] = 0
        assert grade_result(task, {"evidence": mut})["status"] == "FAIL"

    # Missing confirmation or incomplete budget returns INCOMPLETE; tampered continuity returns INVALID.
    short = deepcopy(hold_ev)
    short["executed_updates"] = 3999
    assert grade_result(task, {"evidence": short})["status"] == "INCOMPLETE"

    bad_cont = deepcopy(hold_ev)
    bad_cont["continuity"]["history_reset"] = True
    assert grade_result(task, {"evidence": bad_cont})["status"] == "INVALID"

    # qualify() verifies exact checkpoint binding between five_word_joint_smoke_1800s and five_word_joint_hold_v2.
    mini_view = {
        "schema_version": 1,
        "id": "word_v2_test_view",
        "revision": 1,
        "goal": "quality",
        "eligibility": {},
        "assignments": [
            {"task": "five_word_joint_smoke_1800s", "qualification_tier": 1, "importance": "required", "order": 0},
            {"task": "five_word_joint_hold_v2", "qualification_tier": 2, "importance": "required", "order": 0},
        ],
    }
    validate_view(mini_view, tasks)
    results = [
        {
            "task_id": "five_word_joint_smoke_1800s",
            "compatibility_key": "compat-smoke-1800s",
            "gate_status": "PASS",
            "evidence": smoke_ev,
            "cost": {"seconds": 100.0},
        },
        {
            "task_id": "five_word_joint_hold_v2",
            "compatibility_key": "compat-hold-v2",
            "gate_status": "PASS",
            "evidence": hold_ev,
            "cost": {"seconds": 40.0},
        },
    ]
    q_pass = qualify(mini_view, tasks, results)
    assert q_pass["task_statuses"]["five_word_joint_smoke_1800s"] == "PASS"
    assert q_pass["task_statuses"]["five_word_joint_hold_v2"] == "PASS"
    assert q_pass["qualified_tier"] == 2

    # Mismatched parent checkpoint SHA-256 must BLOCK in qualify().
    bad_results = deepcopy(results)
    bad_results[1]["evidence"]["continuity"]["parent_checkpoint_sha256"] = "e" * 64
    q_blocked = qualify(mini_view, tasks, bad_results)
    assert q_blocked["task_statuses"]["five_word_joint_hold_v2"] == "BLOCKED"
    assert q_blocked["qualified_tier"] == 1


def test_ring_extension_v2_standalone_and_dense_gate():
    tasks = load_tasks(ROOT)
    task = tasks["ring_extension_v2"]
    assert task["adapter"] == "ring_endurance"
    assert task["dependencies"] == []
    assert "continuation_of" not in task["execution"]
    assert task["execution"]["uninterrupted"] is True
    assert task["execution"]["produces_state"] is True
    assert task["execution"]["steps"] == 7500
    assert task["evaluation"]["start_step"] == 1200
    assert task["evaluation"]["confirmation_checks"] == 200
    assert task["evaluation"]["settling_budget"] == 4800
    assert task["evaluation"]["hold_budget"] == 1200
    assert task["evaluation"]["extension_steps"] == 300

    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(task, cand, root=ROOT) == []
        assert task_preflight(deepcopy(task), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    # Standalone view with ring_extension_v2 alone (no ring_hold or mode_hold) validates cleanly.
    solo_view = {
        "schema_version": 1,
        "id": "ring_ext_v2_solo",
        "revision": 1,
        "goal": "quality",
        "eligibility": {},
        "assignments": [
            {"task": "ring_extension_v2", "qualification_tier": 1, "importance": "required", "order": 0},
        ],
    }
    validate_view(solo_view, tasks)

    # Full 200 + 1200 + 300 = 1700 dense steps starting at 1201 -> PASS.
    dense_pass = [{"step": s, "modes": 8, "hq": 0.96} for s in range(1201, 1201 + 1700)]
    ev_pass = {
        **executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean"),
        "scoring_weights": "live",
        "prior_policy": _prior_policy("learned"),
        "dense": dense_pass,
        "continuity": {"mode": "uninterrupted", "run_id": "run-ring-v2"},
    }
    g_pass = grade_result(task, {"evidence": ev_pass})
    assert g_pass["status"] == "PASS"
    assert g_pass["metrics"]["extension_checks"] == 300
    assert g_pass["metrics"]["extension_passing"] == 300

    # A single mode drop during the 300-step extension window -> FAIL.
    ev_fail = deepcopy(ev_pass)
    ev_fail["dense"][-1]["modes"] = 7
    assert grade_result(task, {"evidence": ev_fail})["status"] == "FAIL"

    # Missing extension steps -> INCOMPLETE.
    ev_short = deepcopy(ev_pass)
    ev_short["dense"] = dense_pass[:-5]
    assert grade_result(task, {"evidence": ev_short})["status"] == "INCOMPLETE"


def test_img_bars4_residual16_v2_ddgan_timeout_and_grid100_scaled_tanh_v2():
    tasks = load_tasks(ROOT)

    # 1. img_bars4_residual16_v2 migrated to recipe_owned_v1.
    img_v2 = tasks["img_bars4_residual16_v2"]
    assert img_v2["adapter"] == "transfer_image"
    assert img_v2["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    assert "learnable" not in img_v2["execution"]["prior"]
    assert "learned_locations" not in img_v2["requires_capabilities"]
    spec = imageprofiles.resolve_image_spec(img_v2, root=ROOT)
    assert spec["architecture"] == "residual_upsample" and spec["width"] == 16
    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(img_v2, cand, root=ROOT) == []
        assert task_preflight(deepcopy(img_v2), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []

    # 2. ddgan_bimodal_chain_v2 bumped to 900s.
    ddgan = tasks["ddgan_bimodal_chain_v2"]
    assert ddgan["resources"]["timeout_seconds"] == 900
    for cid in CANDIDATE_IDS:
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(ddgan, cand, root=ROOT) == []

    # 3. grid100_res16_scaled_tanh_v2 clean contract verified.
    grid_v2 = tasks["grid100_res16_scaled_tanh_v2"]
    assert grid_v2["execution"]["model"]["preserve_latent_norm"] is False
    assert grid_v2["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    for cid in (*CANDIDATE_IDS, "k3p"):
        cand = load_idea(ROOT, cid)
        assert adapters.adapter_preflight(grid_v2, cand, root=ROOT) == []
        assert task_preflight(deepcopy(grid_v2), cand, {"seed": 0}, root=ROOT, tasks=tasks) == []


def test_sidecar_documentation_valid_for_all_upgraded_tasks():
    laws_reg = load_laws_registry(ROOT)
    by_id, _ = _law_lookup(laws_reg)
    valid_laws = set(by_id)

    for tid in (
        "bn_dcgan_rgb32_b256_diagnostic",
        "vector_unequal_mass_v2",
        "ring16_acquisition_v2",
        "gaussian1d_smoke_v2",
        "five_word_joint_hold_v2",
        "ring_extension_v2",
        "img_bars4_residual16_v2",
        "ddgan_bimodal_chain_v2",
        "grid100_res16_scaled_tanh_v2",
    ):
        doc_path = ROOT / "configs/forge/task-documentation" / f"{tid}.json"
        assert doc_path.is_file(), f"missing task-documentation sidecar for {tid}"
        doc = json.loads(doc_path.read_text(encoding="utf-8"))
        assert doc["task_id"] == tid
        validate_task_documentation(doc, valid_law_ids=valid_laws)
