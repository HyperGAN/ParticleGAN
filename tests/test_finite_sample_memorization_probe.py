"""Public-API, semantic-control, continuation, import-order, and Forge tests for cap_finite_sample_critic_memorization."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_contract
from benchmarks.toy_audit import api_finite_sample_memorization as fsm
from experiments.forge import adapters, capabilities, finite_sample_memorization_adapter as fsm_adapter, views
from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
from experiments.forge.planning import load_idea
from experiments.forge.priors import prior_policy_receipt
from experiments.forge.state import state_digest
from particlegan import Recipe, get_recipe

ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "cap_finite_sample_critic_memorization"

FORBIDDEN_THRESHOLD_FRAGMENTS = (
    "stiff_gate",
    "s_th",
    "d_max_s1",
    "mean_dz",
    "peak_rms",
    "r_stable",
    "band_scale",
    "step_ms",
    "diag_",
    "scale_parity_err",
    "post_shock_recovery",
    "lam_eff",
    "ema_grad_sq",
    "s6_norm",
    "hill_cap",
)


def test_finite_sample_memorization_exports_problem_only_specs_and_thresholds() -> None:
    assert fsm.TASKS == (TASK_ID,)
    assert set(fsm.TASKS) == fsm_adapter.FINITE_SAMPLE_MEMORIZATION_KINDS
    assert fsm.HOST_DEFINITIONS is fsm.SPECS
    assert set(fsm.SPECS) == set(fsm.TASKS)
    assert set(fsm.THRESHOLDS) == set(fsm.TASKS)

    spec = fsm.SPECS[TASK_ID]
    assert spec["task_id"] == spec["case_id"] == spec["kind"] == TASK_ID
    assert spec["law"] == "law2_gen"
    assert spec["capability"] == "resist_finite_sample_critic_memorization"
    assert "learnable" not in spec["prior"]
    assert int(spec["observations"]) == 16
    assert int(spec["minimum_stable_checks"]) == 3
    assert int(spec["steps"]) == 1600
    json.dumps(spec, allow_nan=False)

    rows = fsm.THRESHOLDS[TASK_ID]
    assert rows[0] == ["finite_fraction", "==", 1.0]
    for metric_name, op, bound in rows:
        assert isinstance(metric_name, str) and metric_name
        lower = metric_name.lower()
        for frag in FORBIDDEN_THRESHOLD_FRAGMENTS:
            assert frag not in lower, f"forbidden threshold metric {metric_name!r}"
        assert op in {"<=", ">=", "=="}
        assert isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(float(bound))

    # Zero private particlegan._* imports in the benchmark host
    src_path = ROOT / "benchmarks/toy_audit/api_finite_sample_memorization.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("particlegan._"), f"private import forbidden: {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("particlegan._"), f"private import forbidden: {alias.name}"

    # Zero solution-mechanism bleed in sidecar title/intuition/failure_mode/edge_cases
    sidecar = json.loads((ROOT / f"configs/forge/task-documentation/{TASK_ID}.json").read_text(encoding="utf-8"))
    for field in ("title", "intuition", "failure_mode"):
        capabilities.check_solution_mechanism_bleed(sidecar[field], f"{TASK_ID}.{field}")
    for tag in sidecar["edge_cases"]:
        capabilities.check_solution_mechanism_bleed(tag, f"{TASK_ID}.edge_cases")

    cases = fsm.list_cases()
    assert [c["id"] for c in cases] == [TASK_ID]
    api_contract.validate_case(cases[0])
    assert cases[0]["protocol_seed"] == 0
    assert cases[0]["checkpoint_required"] is True

    discovered = api_contract.discover()
    assert len(discovered) == 241
    assert TASK_ID in discovered


def test_finite_sample_memorization_oracle_and_destructive_controls_without_rng_leak() -> None:
    rng_before = torch.get_rng_state().clone()
    controls = fsm.oracle_controls()
    assert torch.equal(rng_before, torch.get_rng_state())

    assert len(controls) == 9
    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"Control mismatch on {name}: {ctrl}"
        assert math.isfinite(ctrl["min_margin"]), f"Non-finite margin on {name}: {ctrl}"
        if ctrl["expected_pass"]:
            assert ctrl["min_margin"] >= 0.0 and ctrl["failed_bounds"] == []
        else:
            assert ctrl["min_margin"] < 0.0 and len(ctrl["failed_bounds"]) >= 1

    # Explicitly assert key bypass-closing controls
    assert controls["data_low_contrast_spatial_regime"]["passed"] is True
    assert controls["oracle_generalizing_pass"]["passed"] is True
    assert controls["destructive_training_set_copy_fail"]["passed"] is False
    assert "arm_c_nn_gen_ratio >= 0.85" in controls["destructive_training_set_copy_fail"]["failed_bounds"]
    assert controls["destructive_memorizing_critic_fail"]["passed"] is False
    assert "arm_c_r_v <= 0.45" in controls["destructive_memorizing_critic_fail"]["failed_bounds"]
    assert controls["destructive_logit_compression_bypass_fail"]["passed"] is False
    assert "arm_c_r_v <= 0.45" in controls["destructive_logit_compression_bypass_fail"]["failed_bounds"]
    assert controls["destructive_dead_constant_critic_fail"]["passed"] is False
    assert "arm_c_critic_slope_med >= 0.01" in controls["destructive_dead_constant_critic_fail"]["failed_bounds"]
    assert controls["destructive_arm_a_crippled_fail"]["passed"] is False
    assert controls["destructive_arm_b_broken_fail"]["passed"] is False
    assert controls["destructive_nonfinite_fail"]["passed"] is False

    # Fail-closed NaN / Inf checks directly on scorer
    x_tr, x_te = fsm._sample_train_and_test_pools(0, finite_n=64, test_n=64)
    zeros = torch.zeros((32, 3, 32, 32))
    nans = torch.full((32, 3, 32, 32), float("nan"))
    infs = torch.full((32, 3, 32, 32), float("inf"))
    healthy = (torch.zeros(64), torch.zeros(64), torch.zeros(64))
    res_nan = fsm.score_cap_finite_sample_critic_memorization(
        zeros, zeros, nans, x_tr_probe=x_tr, x_te_probe=x_te,
        logits_a=healthy, logits_b=healthy, logits_c=healthy, slope_c_override=0.2, include_views=False,
    )
    assert res_nan["passed"] is False and res_nan["metrics"]["finite_fraction"] < 1.0
    res_inf = fsm.score_cap_finite_sample_critic_memorization(
        infs, zeros, zeros, x_tr_probe=x_tr, x_te_probe=x_te,
        logits_a=healthy, logits_b=healthy, logits_c=healthy, slope_c_override=0.2, include_views=False,
    )
    assert res_inf["passed"] is False and res_inf["metrics"]["finite_fraction"] < 1.0


def test_observe_purity_and_exact_checkpoint_continuation_with_mismatch_rejection() -> None:
    small_spec = deepcopy(fsm.SPECS[TASK_ID])
    small_spec["steps"] = 2
    small_spec["eval_samples"] = 32
    small_spec["resources"]["batch_size"] = 8
    small_spec["model"]["generator_base_channels"] = 16
    small_spec["model"]["small_critic_base_channels"] = 8
    small_spec["model"]["large_critic_base_channels"] = 16
    small_spec["data"]["finite_train_size"] = 32
    small_spec["data"]["test_probe_size"] = 32

    fx_a = fsm.build_case(
        TASK_ID, device="cpu", seed=0, recipe_name="unified_v17", max_steps=2, spec_override=small_spec
    )
    assert isinstance(fx_a.recipe, Recipe)

    # Observe must not mutate global RNG or fixture state
    rng_before = torch.get_rng_state().clone()
    digest_before = state_digest(fx_a.state_dict())
    obs0 = api_contract.validate_observation(fx_a.observe(n=32, seed=10000))
    assert torch.equal(rng_before, torch.get_rng_state())
    assert state_digest(fx_a.state_dict()) == digest_before
    assert len(obs0["views"]) == 2

    # Run 1 step, snapshot, continue 1 more step
    fx_a.step()
    ckpt = fx_a.state_dict()
    fx_a.step()
    final_a = fx_a.observe(n=32, seed=10000)

    # Restore into fresh fixture and finish exact continuation
    fx_b = fsm.build_case(
        TASK_ID, device="cpu", seed=0, recipe_name="unified_v17", max_steps=2, spec_override=small_spec
    )
    fx_b.load_state_dict(ckpt)
    fx_b.step()
    final_b = fx_b.observe(n=32, seed=10000)

    assert fx_a.completed_steps == fx_b.completed_steps == 2
    assert fx_a.batch_sequence_sha256 == fx_b.batch_sequence_sha256
    assert state_digest(fx_a.state_dict()) == state_digest(fx_b.state_dict())
    for key, val in final_a["metrics"].items():
        assert math.isclose(val, final_b["metrics"][key], rel_tol=1e-6, abs_tol=1e-6), key

    # Incompatible checkpoints must be rejected
    bad_schema = deepcopy(ckpt)
    bad_schema["schema_version"] = 999
    with pytest.raises(ValueError, match="incompatible finite_sample_memorization checkpoint"):
        fx_b.load_state_dict(bad_schema)

    bad_pool = deepcopy(ckpt)
    bad_pool["finite_n"] = 999
    with pytest.raises(ValueError, match="task/pool contract mismatch"):
        fx_b.load_state_dict(bad_pool)


def test_fresh_process_import_order_and_shared_class_integrity() -> None:
    code = (
        "import torch\n"
        "from benchmarks.toy_audit import api_bn_dcgan_rgb32 as base\n"
        "cls_before = base.RadfordBNGenerator\n"
        "rng_before = torch.get_rng_state().clone()\n"
        "from benchmarks.toy_audit import api_finite_sample_memorization as fsm\n"
        "assert base.RadfordBNGenerator is cls_before\n"
        "assert torch.equal(rng_before, torch.get_rng_state())\n"
        "assert fsm.TASK_ID == 'cap_finite_sample_critic_memorization'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_forge_task_preflight_validation_and_grade_fail_closed() -> None:
    tasks = views.load_tasks(ROOT)
    assert TASK_ID in tasks
    base_task = tasks[TASK_ID]

    spec = fsm_adapter.validate_task(base_task, root=ROOT)
    assert spec == fsm.SPECS[TASK_ID]

    idea = load_idea(ROOT, "unified-v17")
    assert adapters.adapter_preflight(base_task, idea, root=ROOT) == []

    # Mutated contract must fail validation
    bad_thresh = deepcopy(base_task)
    bad_thresh["evaluation"]["thresholds"][0] = ["finite_fraction", ">=", 0.5]
    with pytest.raises(ValueError, match="thresholds differ"):
        fsm_adapter.validate_task(bad_thresh, root=ROOT)

    bad_prior = deepcopy(base_task)
    bad_prior["execution"]["prior"]["learnable"] = True
    with pytest.raises(ValueError, match="prior differs"):
        fsm_adapter.validate_task(bad_prior, root=ROOT)

    bad_pool = deepcopy(base_task)
    bad_pool["execution"]["host_definition"]["data"]["finite_train_size"] = 512
    with pytest.raises(ValueError, match="host_definition"):
        fsm_adapter.validate_task(bad_pool, root=ROOT)

    # Synthetic full receipt grading (PASS, FAIL, INCOMPLETE, INVALID)
    recipe_obj = get_recipe("unified_v17").replace(
        num_particles=128, z_dim=64, batch_size=64, prior_kind="mog", sigma_rel=0.0, standardize=False
    )
    prior_mock = recipe_obj.make_prior(device="cpu", dtype=torch.float32, sigma=0.25)
    recipe_obj.apply_prior_policy(prior_mock)
    pp_receipt = prior_policy_receipt(recipe_obj, prior_mock)

    steps = int(base_task["execution"]["steps"])
    count = int(base_task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }
    pass_metrics = {
        "finite_fraction": 1.0,
        "arm_a_feature_fid": 18.2,
        "arm_a_class_coverage": 1.0,
        "arm_a_nn_gen_ratio": 0.99,
        "arm_b_feature_fid": 33.9,
        "arm_b_class_coverage": 1.0,
        "arm_b_nn_gen_ratio": 0.98,
        "arm_b_r_v": 0.31,
        "arm_c_feature_fid": 24.0,
        "arm_c_pixel_diversity_ratio": 0.98,
        "arm_c_class_coverage": 1.0,
        "arm_c_nn_gen_ratio": 0.95,
        "arm_c_r_v": 0.22,
        "arm_c_acc_gap": 0.08,
        "arm_c_critic_slope_med": 0.45,
    }
    fail_mem_metrics = {
        **pass_metrics,
        "arm_c_nn_gen_ratio": 0.58,
        "arm_c_r_v": 2.03,
        "arm_c_acc_gap": 0.90,
    }
    aux_ok = {
        "arm_a_infinite": {
            "completed_steps": steps,
            "expected_steps": steps,
            "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
            "hooks_exercised": True,
            "mechanism_audit": mech_audit,
        },
        "arm_b_small_critic": {
            "completed_steps": steps,
            "expected_steps": steps,
            "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
            "hooks_exercised": True,
            "mechanism_audit": mech_audit,
        },
    }

    def _receipt(metrics: dict[str, float], *, contract=None, gif=True, aux=None) -> dict:
        pts = [{"step": s, **metrics} for s in expected_steps]
        ev = {
            "observations": pts,
            "live": pts[-1],
            "scoring_weights": "live",
            "sampling_contract_version": 1,
            "sampling_law": "public_prior_without_output_noise",
            "eval_output_noise": "clean",
            "prior_policy": pp_receipt,
            "guards": {
                "all_finite": True,
                "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
                "hooks_exercised": True,
                "mechanism_audit": mech_audit,
                "unintended_rng_deviations": 0,
                "aux_trainers": deepcopy(aux_ok if aux is None else aux),
            },
        }
        if contract is not None:
            ev["finite_sample_memorization_contract"] = contract
        if gif:
            ev["actual_training_gif"] = {"path": "goal.gif", "sha256": "a" * 64, "frames": len(pts)}
        return {"recipe": asdict(recipe_obj), "evidence": ev}

    good_contract = fsm_adapter._contract_payload(TASK_ID, spec)
    v_pass = views.grade_result(base_task, _receipt(pass_metrics, contract=good_contract))
    assert v_pass["status"] == "PASS" and v_pass["metrics"]["min_margin"] > 0.0

    v_fail = views.grade_result(base_task, _receipt(fail_mem_metrics, contract=good_contract))
    assert v_fail["status"] == "FAIL" and v_fail["metrics"]["min_margin"] < 0.0

    # Missing contract -> INCOMPLETE; tampered contract -> INVALID; missing GIF -> INCOMPLETE
    assert views.grade_result(base_task, _receipt(pass_metrics, contract=None))["status"] == "INCOMPLETE"
    bad_contract = {**good_contract, "finite_train_size": 999}
    assert views.grade_result(base_task, _receipt(pass_metrics, contract=bad_contract))["status"] == "INVALID"
    assert views.grade_result(base_task, _receipt(pass_metrics, contract=good_contract, gif=False))["status"] == "INCOMPLETE"

    # Missing / broken aux_trainers fail-closed
    bad_aux = deepcopy(aux_ok)
    bad_aux["arm_a_infinite"]["optimizer_updates"]["discriminator"] = 0
    assert views.grade_result(base_task, _receipt(pass_metrics, contract=good_contract, aux=bad_aux))["status"] == "FAIL"


def test_forge_software_prefix_end_to_end_run_and_gif(tmp_path: Path) -> None:
    tasks = views.load_tasks(ROOT)
    prefix_task = deepcopy(tasks[TASK_ID])
    prefix_task["id"] = f"{TASK_ID}-software-prefix"
    prefix_task["execution"]["steps"] = 2
    prefix_task["execution"]["host_definition"]["steps"] = 2
    prefix_task["execution"]["host_definition"]["observations"] = 2
    prefix_task["execution"]["host_definition"]["eval_samples"] = 32
    prefix_task["execution"]["host_definition"]["minimum_stable_checks"] = 1
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 32
    prefix_task["evaluation"]["minimum_stable_checks"] = 1

    idea = load_idea(ROOT, "unified-v17")
    assert adapters.adapter_preflight(prefix_task, idea, root=ROOT) == []

    request = {"candidate": idea, "protocol": {"seed": 0}}
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    receipt = fsm_adapter.run(request, prefix_task, tmp_path, dev)

    assert receipt["scope"] == "integration_demo_only"
    ev = receipt["evidence"]
    assert ev["guards"]["all_finite"] is True
    assert ev["guards"]["unintended_rng_deviations"] == 0
    assert ev["guards"]["hooks_exercised"] is True
    assert ev["guards"]["optimizer_updates"] == {"generator": 2, "discriminator": 2, "prior": 2}
    assert set(ev["guards"]["aux_trainers"]) == {"arm_a_infinite", "arm_b_small_critic"}
    for aux_guard in ev["guards"]["aux_trainers"].values():
        assert aux_guard["completed_steps"] == 2
        assert aux_guard["hooks_exercised"] is True
        assert aux_guard["optimizer_updates"] == {"generator": 2, "discriminator": 2, "prior": 2}

    gif_path = Path(ev["actual_training_gif"]["path"])
    assert gif_path.is_file()
    with Image.open(gif_path) as img:
        assert getattr(img, "n_frames", 1) == 2
        assert img.size[0] > 100 and img.size[1] > 100
    assert (tmp_path / "adapter-receipt.json").is_file()
    assert (tmp_path / "state.pt").is_file()
