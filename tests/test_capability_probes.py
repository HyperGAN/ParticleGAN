"""Public-API, semantic-control, continuation, import-order, and Forge tests for capability probes."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_capability_probes as cp
from benchmarks.toy_audit import api_contract
from experiments.forge import adapters, capability_probe_adapter, views
from experiments.forge.planning import load_idea
from experiments.forge.state import state_digest
from particlegan import Recipe

ROOT = Path(__file__).resolve().parents[1]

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
)


def test_capability_probes_export_problem_only_specs_and_thresholds() -> None:
    assert cp.TASKS == (
        "cap_curved_normal_dissipation",
        "cap_temporal_shock_and_cold_wakeup",
        "cap_pure_adversarial_rotation",
    )
    assert set(cp.TASKS) == capability_probe_adapter.CAPABILITY_PROBE_KINDS
    assert cp.HOST_DEFINITIONS is cp.SPECS
    assert set(cp.SPECS) == set(cp.TASKS)
    assert set(cp.THRESHOLDS) == set(cp.TASKS)

    for tid in cp.TASKS:
        spec = cp.SPECS[tid]
        assert spec["task_id"] == spec["case_id"] == spec["kind"] == tid
        assert "learnable" not in spec["prior"]
        assert int(spec["observations"]) == 24
        assert int(spec["minimum_stable_checks"]) == 5
        json.dumps(spec, allow_nan=False)

        rows = cp.THRESHOLDS[tid]
        assert rows[0] == ["finite_fraction", "==", 1.0]
        for metric_name, op, bound in rows:
            assert isinstance(metric_name, str) and metric_name
            lower = metric_name.lower()
            for frag in FORBIDDEN_THRESHOLD_FRAGMENTS:
                assert frag not in lower, f"{tid}: forbidden threshold metric {metric_name!r}"
            assert op in {"<=", ">=", "=="}
            assert isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(float(bound))

    cases = cp.list_cases()
    assert [c["id"] for c in cases] == list(cp.TASKS)
    for case in cases:
        api_contract.validate_case(case)
        assert case["protocol_seed"] == 0
        assert case["checkpoint_required"] is True

    discovered = api_contract.discover()
    assert len(discovered) == 238
    assert set(cp.TASKS) <= set(discovered)


def test_capability_probe_oracle_and_destructive_controls_without_rng_leak() -> None:
    rng_before = torch.get_rng_state().clone()
    controls = cp.oracle_controls()
    assert torch.equal(rng_before, torch.get_rng_state())

    assert len(controls) == 12
    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"Control mismatch on {name}: {ctrl}"
        assert math.isfinite(ctrl["min_margin"]), f"Non-finite margin on {name}: {ctrl}"
        if ctrl["expected_pass"]:
            assert ctrl["min_margin"] >= 0.0 and ctrl["failed_bounds"] == []
        else:
            assert ctrl["min_margin"] < 0.0 and len(ctrl["failed_bounds"]) >= 1

    # Explicitly assert key bypass-closing destructive controls
    assert controls["cap_curved_normal_zero_dissip_bypass_fail"]["passed"] is False
    assert controls["cap_curved_normal_dead_critic_fail"]["passed"] is False
    assert controls["cap_temporal_shock_frozen_pre_scale_fail"]["passed"] is False
    assert controls["cap_temporal_wakeup_spike_explosion_fail"]["passed"] is False
    assert controls["cap_pure_rot_limit_cycle_orbit_fail"]["passed"] is False
    assert controls["cap_pure_rot_diverging_orbit_fail"]["passed"] is False

    # Fail-closed NaN / Inf checks on all 3 scorers
    nan_c = cp.score_cap_curved_normal_dissipation(torch.full((64, 2), float("nan")))
    assert nan_c["passed"] is False and nan_c["metrics"]["finite_fraction"] == 0.0
    inf_t = cp.score_cap_temporal_shock_and_cold_wakeup(
        torch.full((64, 2), float("inf")), torch.zeros((64, 2))
    )
    assert inf_t["passed"] is False and inf_t["metrics"]["finite_fraction"] == 0.5
    nan_r = cp.score_cap_pure_adversarial_rotation(torch.full((64, 2), float("nan")))
    assert nan_r["passed"] is False and nan_r["metrics"]["finite_fraction"] == 0.0


@pytest.mark.parametrize("task_id", cp.TASKS)
def test_observe_purity_and_exact_checkpoint_continuation_with_mismatch_rejection(task_id: str) -> None:
    fx_a = cp.build_case(task_id, device="cpu", seed=0, recipe_name="unified_v15", max_steps=6)
    assert isinstance(fx_a.recipe, Recipe)

    # Observe must not mutate global RNG or fixture state
    rng_before = torch.get_rng_state().clone()
    digest_before = state_digest(fx_a.state_dict())
    obs0 = api_contract.validate_observation(fx_a.observe(n=64, seed=10000))
    assert obs0["metrics"]["finite_fraction"] == 1.0
    assert torch.equal(rng_before, torch.get_rng_state())
    assert state_digest(fx_a.state_dict()) == digest_before

    for _ in range(3):
        fx_a.step()
    saved = fx_a.state_dict()

    fx_b = cp.build_case(task_id, device="cpu", seed=0, recipe_name="unified_v15", max_steps=6)
    fx_b.load_state_dict(saved)
    for _ in range(3):
        fx_a.step()
        fx_b.step()

    assert state_digest(fx_a.state_dict()) == state_digest(fx_b.state_dict())
    assert fx_a.batch_sequence_sha256 == fx_b.batch_sequence_sha256

    # Reject incompatible checkpoint version / recipe mismatch
    bad_ver = deepcopy(saved)
    bad_ver["version"] = "legacy-v0"
    with pytest.raises(ValueError, match="incompatible capability_probe checkpoint"):
        fx_b.load_state_dict(bad_ver)

    fx_other = cp.build_case(task_id, device="cpu", seed=0, recipe_name="ka2", max_steps=6)
    with pytest.raises(ValueError, match="recipe mismatch"):
        fx_other.load_state_dict(saved)


def test_fresh_process_exact_continuation_across_shock_boundary(tmp_path: Path) -> None:
    """Verify exact continuation in a fresh Python process right across the step 400 -> 401 shock/wakeup boundary."""
    ckpt_path = tmp_path / "shock_boundary.pt"
    out_cont = tmp_path / "continued_digest.txt"
    out_obs = tmp_path / "continued_obs.json"

    fx_ref = cp.build_case("cap_temporal_shock_and_cold_wakeup", device="cpu", seed=0, recipe_name="ka2", max_steps=406)
    for _ in range(400):
        fx_ref.step()
    assert fx_ref.completed_steps == 400
    assert fx_ref._wakeup_max_rms == 0.0
    torch.save(fx_ref.state_dict(), ckpt_path)

    for _ in range(6):
        fx_ref.step()
    assert fx_ref.completed_steps == 406
    assert fx_ref._wakeup_max_rms > 0.0
    expected_digest = state_digest(fx_ref.state_dict())
    expected_obs = fx_ref.observe(n=64, seed=10000)["metrics"]

    code = (
        "import json, torch\n"
        "from pathlib import Path\n"
        "from benchmarks.toy_audit import api_capability_probes as cp\n"
        "from experiments.forge.state import state_digest\n"
        f"ckpt = torch.load({str(ckpt_path)!r}, weights_only=False)\n"
        "fx = cp.build_case('cap_temporal_shock_and_cold_wakeup', device='cpu', seed=0, recipe_name='ka2', max_steps=406)\n"
        "fx.load_state_dict(ckpt)\n"
        "for _ in range(6):\n"
        "    fx.step()\n"
        f"Path({str(out_cont)!r}).write_text(state_digest(fx.state_dict()), encoding='utf-8')\n"
        f"Path({str(out_obs)!r}).write_text(json.dumps(fx.observe(n=64, seed=10000)['metrics'], sort_keys=True), encoding='utf-8')\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    assert out_cont.read_text(encoding="utf-8") == expected_digest
    assert json.loads(out_obs.read_text(encoding="utf-8")) == expected_obs


def test_fresh_process_import_order_independence() -> None:
    code_a = (
        "import particlegan; "
        "from benchmarks.toy_audit import api_capability_probes as cp; "
        "assert len(cp.TASKS) == 3"
    )
    code_b = (
        "from benchmarks.toy_audit import api_capability_probes as cp; "
        "import particlegan; "
        "assert len(cp.TASKS) == 3"
    )
    subprocess.run([sys.executable, "-c", code_a], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-c", code_b], cwd=ROOT, check=True)


@pytest.mark.parametrize("task_id", cp.TASKS)
def test_forge_adapter_preflight_run_gif_and_grading(task_id: str, tmp_path: Path) -> None:
    tasks = views.load_tasks(ROOT)
    assert task_id in tasks
    base_task = deepcopy(tasks[task_id])

    candidate = load_idea(ROOT, "unified-v15")
    assert adapters.adapter_preflight(base_task, candidate, root=ROOT) == []

    # Software-prefix run validating end-to-end Forge execution, GIF rendering, RNG isolation, and grading
    prefix_task = deepcopy(base_task)
    prefix_task["id"] = f"{task_id}-software-prefix"
    prefix_task["execution"]["steps"] = 6
    prefix_task["execution"]["host_definition"]["steps"] = 6
    prefix_task["evaluation"]["observations"] = 6
    prefix_task["evaluation"]["eval_samples"] = 64

    assert adapters.adapter_preflight(prefix_task, candidate, root=ROOT) == []
    request = {
        "candidate": candidate,
        "protocol": {"seed": 0},
        "tasks": {prefix_task["id"]: prefix_task},
    }
    job = {"task_id": prefix_task["id"]}
    result = adapters.run_task(request, job, tmp_path / task_id, "cpu")
    evidence = result["evidence"]
    assert evidence["guards"]["all_finite"] is True
    assert evidence["guards"]["hooks_exercised"] is True
    assert evidence["guards"]["unintended_rng_deviations"] == 0
    assert evidence["guards"].get("aux_trainers")
    for aux_name, aux_info in evidence["guards"]["aux_trainers"].items():
        assert aux_info["hooks_exercised"] is True, f"{task_id}:{aux_name} hooks failed"
        assert aux_info["completed_steps"] == 6

    gif_path = Path(evidence["actual_training_gif"]["path"])
    assert gif_path.is_file()
    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) == 6

    # Fail-closed grading: mutated prefix task -> INVALID; prefix evidence against full frozen task -> INCOMPLETE
    assert views.grade_result(prefix_task, result)["status"] == "INVALID"
    assert views.grade_result(base_task, result)["status"] == "INCOMPLETE"

    # Synthetic full-budget grading checks: full 24-checkpoint PASS and FAIL verdicts
    from dataclasses import asdict
    from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
    from experiments.forge.priors import prior_policy_receipt
    from particlegan import MoGParticlePrior, get_recipe

    steps = int(base_task["execution"]["steps"])
    count = int(base_task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    recipe_obj = get_recipe("unified_v15")
    pp_receipt = prior_policy_receipt(recipe_obj, MoGParticlePrior(128, 2, sigma=0.05))
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }
    pass_by_task = {
        "cap_curved_normal_dissipation": {
            "finite_fraction": 1.0,
            "normal_rms_tail": 0.03,
            "normal_harmonic_ptp": 0.04,
            "manifold_coverage": 1.0,
            "critic_whitened_slope_med": 0.4,
            "critic_whitened_slope_p99": 2.0,
            "critic_logit_gauge_abs": 0.05,
            "eq_normal_grad_decay": 0.15,
        },
        "cap_temporal_shock_and_cold_wakeup": {
            "finite_fraction": 1.0,
            "shock_modes": 4,
            "shock_hq": 0.96,
            "shock_var_ratio_err": 0.05,
            "wakeup_modes": 4,
            "wakeup_hq": 0.96,
            "wakeup_excursion_ratio": 1.2,
        },
        "cap_pure_adversarial_rotation": {
            "finite_fraction": 1.0,
            "live_mean_err": 0.03,
            "live_std_ratio_err": 0.05,
            "critic_logit_gauge_abs": 0.02,
            "rot_radius_ratio": 0.10,
            "rot_tail_ptp": 0.04,
            "rot_final_theta_err": 0.08,
        },
    }
    fail_by_task = {
        "cap_curved_normal_dissipation": {**pass_by_task["cap_curved_normal_dissipation"], "eq_normal_grad_decay": 0.99},
        "cap_temporal_shock_and_cold_wakeup": {**pass_by_task["cap_temporal_shock_and_cold_wakeup"], "shock_hq": 0.10},
        "cap_pure_adversarial_rotation": {**pass_by_task["cap_pure_adversarial_rotation"], "rot_radius_ratio": 0.95},
    }

    aux_guard_by_task = {
        "cap_curved_normal_dissipation": {
            "eq_normal": {
                "completed_steps": steps,
                "expected_steps": steps,
                "optimizer_updates": {"generator": 0, "discriminator": steps, "prior": 0},
                "hooks_exercised": True,
                "mechanism_audit": mech_audit,
            }
        },
        "cap_temporal_shock_and_cold_wakeup": {
            "cold_wakeup": {
                "completed_steps": steps,
                "expected_steps": steps,
                "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
                "hooks_exercised": True,
                "mechanism_audit": mech_audit,
            }
        },
        "cap_pure_adversarial_rotation": {
            "pure_rot": {
                "completed_steps": steps,
                "expected_steps": steps,
                "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": 0},
                "hooks_exercised": True,
                "mechanism_audit": mech_audit,
            }
        },
    }

    def _make_full_receipt(metrics: dict[str, float], aux_trainers: dict | None = None) -> dict:
        pts = [{"step": s, **metrics} for s in expected_steps]
        return {
            "recipe": asdict(recipe_obj),
            "evidence": {
                "capability_probe_contract": capability_probe_adapter._contract_payload(
                    task_id, cp.SPECS[task_id]
                ),
                "actual_training_gif": {"path": "goal.gif", "sha256": "a" * 64, "frames": len(pts)},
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
                    "aux_trainers": deepcopy(aux_trainers if aux_trainers is not None else aux_guard_by_task[task_id]),
                },
            },
        }

    v_pass = views.grade_result(base_task, _make_full_receipt(pass_by_task[task_id]))
    assert v_pass["status"] == "PASS" and v_pass["metrics"]["min_margin"] > 0.0
    v_fail = views.grade_result(base_task, _make_full_receipt(fail_by_task[task_id]))
    assert v_fail["status"] == "FAIL" and v_fail["metrics"]["min_margin"] < 0.0

    # Fail-closed guard checks on sub-role aux_trainers
    if task_id == "cap_curved_normal_dissipation":
        bad_zero_d = deepcopy(aux_guard_by_task[task_id])
        bad_zero_d["eq_normal"]["optimizer_updates"]["discriminator"] = 0
        assert views.grade_result(base_task, _make_full_receipt(pass_by_task[task_id], bad_zero_d))["status"] == "FAIL"
        bad_nonzero_g = deepcopy(aux_guard_by_task[task_id])
        bad_nonzero_g["eq_normal"]["optimizer_updates"]["generator"] = steps
        assert views.grade_result(base_task, _make_full_receipt(pass_by_task[task_id], bad_nonzero_g))["status"] == "INCOMPLETE"
    elif task_id == "cap_pure_adversarial_rotation":
        bad_zero_g = deepcopy(aux_guard_by_task[task_id])
        bad_zero_g["pure_rot"]["optimizer_updates"]["generator"] = 0
        assert views.grade_result(base_task, _make_full_receipt(pass_by_task[task_id], bad_zero_g))["status"] == "FAIL"
        bad_nonzero_p = deepcopy(aux_guard_by_task[task_id])
        bad_nonzero_p["pure_rot"]["optimizer_updates"]["prior"] = steps
        assert views.grade_result(base_task, _make_full_receipt(pass_by_task[task_id], bad_nonzero_p))["status"] == "INCOMPLETE"
