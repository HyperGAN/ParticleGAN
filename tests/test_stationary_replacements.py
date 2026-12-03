"""Dedicated contract, stationarity, semantic-control, continuation, and adapter tests for the two clean stationary replacement tasks.

Covers:
1. ``t3_iso_beyond_horizon_init`` (stationary companion to ``t3_iso_scale_mass_8x`` replacing ``t3_iso_horizon_saddle_shift``)
2. ``fl_law44_two_scale_stationary`` (stationary Law 4.4 two-scale ``1e-5`` & ``1e4`` probe replacing ``fl_law44_scale_shock`` and ``fl_law44_highd_sparse_prior_and_shock``)
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_contract
from benchmarks.toy_audit import api_four_laws_4 as fl4
from benchmarks.toy_audit import api_t3_isolation as t3
from experiments.forge.adapters import _dispatch_task, adapter_preflight, run_task
from experiments.forge.four_laws import (
    ALL_FOUR_LAWS_4_KINDS,
    FOUR_LAWS_4_V2_KINDS,
    _contract_payload as fl_contract_payload,
    grade as fl_grade,
    validate_task as fl_validate_task,
)
from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
from experiments.forge.priors import RECIPE_PRIOR_CONTRACT
from experiments.forge.sampling import PUBLIC_PRIOR_CLEAN, executed_receipt
from experiments.forge.state import state_digest
from experiments.forge.t3_isolation import (
    T3_ISOLATION_KINDS,
    validate_task as t3_validate_task,
)
from experiments.forge.views import (
    FOUR_LAWS_EVALUATOR_KINDS,
    STRETCH_EVALUATOR_KINDS,
    grade_result,
    load_tasks,
)
from particlegan import ParticlePrior, get_recipe, init

ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_FL4_THRESHOLD_FRAGMENTS = (
    "stiff_gate",
    "s_th",
    "d_max_s1",
    "mean_dz",
    "peak_rms",
    "normal_grad",
    "critic_grad",
    "r_stable",
    "band_scale",
    "step_ms",
    "diag_",
    "scale_parity_err",
    "post_shock_recovery",
)


def _load_task(name: str) -> dict:
    return json.loads((ROOT / f"configs/forge/tasks/{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. t3_iso_beyond_horizon_init
# ---------------------------------------------------------------------------

def test_t3_beyond_horizon_init_task_card_sidecar_and_stationarity() -> None:
    assert "t3_iso_beyond_horizon_init" in T3_ISOLATION_KINDS
    assert "t3_iso_beyond_horizon_init" in STRETCH_EVALUATOR_KINDS

    tasks = load_tasks(ROOT)
    task = tasks["t3_iso_beyond_horizon_init"]
    spec = t3_validate_task(task, root=ROOT)
    assert spec["steps"] == 800
    assert "shift_step" not in spec
    assert task["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    assert task["execution"]["prior"]["kind"] == "particle_cloud"
    assert task["execution"]["prior"]["sigma"] == 0.0
    assert task["execution"]["prior"]["standardize"] is False
    assert "learnable" not in task["execution"]["prior"]
    assert task["evaluation"]["minimum_stable_checks"] == 5
    assert task["evaluation"]["observations"] == 24

    sidecar = ROOT / "configs/forge/task-documentation/t3_iso_beyond_horizon_init.json"
    assert sidecar.is_file()
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    assert doc["task_id"] == "t3_iso_beyond_horizon_init"
    assert doc["laws"] == ["law3_metric"]

    # Stationarity proof: identical RNG state at steps 1, 300, 800 produces bit-exact identical target draws.
    draws = []
    for step_label in (1, 300, 800):
        gen = torch.Generator(device="cpu").manual_seed(12345)
        draws.append(t3.sample_target_for_kind("t3_iso_beyond_horizon_init", 256, gen, step=step_label, device="cpu"))
    assert torch.equal(draws[0], draws[1])
    assert torch.equal(draws[0], draws[2])


def test_t3_beyond_horizon_init_keep_preservation_and_semantic_controls() -> None:
    global_before = torch.get_rng_state().clone()
    prior = t3.build_beyond_horizon_init_prior(128, 4, seed=0, device="cpu")
    assert torch.equal(global_before, torch.get_rng_state())
    assert type(prior) is ParticlePrior
    z_expected = t3.beyond_horizon_init_locations(128, 4, seed=0, device="cpu")
    assert torch.equal(prior.z.detach(), z_expected)

    # Re-applying init.KEEP leaves z bit-exact untouched and consumes zero global RNG.
    init.initialize_(prior, method="sample_distributions_v1", distributions={"z": init.KEEP})
    assert torch.equal(prior.z.detach(), z_expected)
    assert torch.equal(global_before, torch.get_rng_state())

    # Step-0 cloud sits strictly on +-1.5 e_1 (2 of 4 target modes, 0 particles near +-1.5 e_2).
    w_t, m_t, s_t = t3.beyond_horizon_target_parameters("cpu")
    m0 = t3._mixture_mode_metrics(prior.z.detach(), w_t, m_t, s_t, min_mode_share=0.125)
    assert m0["modes"] == 2
    assert m0["mass_tv"] == pytest.approx(0.5, abs=1e-6)
    assert m0["hq"] >= 0.95

    # Positive & destructive semantic controls (including missing initial_particles and deliberate damage).
    controls = t3.t3_isolation_oracle_controls()
    for name in (
        "beyond_horizon_oracle_pass",
        "beyond_horizon_trapped_2mode_fail",
        "beyond_horizon_sharp_critic_fail",
        "beyond_horizon_bad_init_4mode_fail",
        "beyond_horizon_nan_fail",
    ):
        assert controls[name]["passed"] is controls[name]["expected_pass"], name

    rng = torch.Generator(device="cpu").manual_seed(42)
    ref = t3.sample_target_for_kind("t3_iso_beyond_horizon_init", 2048, rng, device="cpu")
    oracle = t3.sample_target_for_kind("t3_iso_beyond_horizon_init", 128, rng, device="cpu")

    # Missing initial_particles must fail closed (cannot silently skip init_control_modes == 2).
    no_init = t3.score_t3_isolation_kind("t3_iso_beyond_horizon_init", oracle, ref, critic_grad_med=0.3)
    assert no_init["passed"] is False
    assert "init_control_modes == 2" in no_init["failed_bounds"]

    # Deliberate damage to passing cloud flips verdict immediately.
    good = t3.score_t3_isolation_kind(
        "t3_iso_beyond_horizon_init", oracle, ref, critic_grad_med=0.3, initial_particles=z_expected
    )
    assert good["passed"] is True
    damaged = t3.score_t3_isolation_kind(
        "t3_iso_beyond_horizon_init", oracle + 20.0, ref, critic_grad_med=0.3, initial_particles=z_expected
    )
    assert damaged["passed"] is False
    assert damaged["metrics"]["hq"] == 0.0


def test_t3_beyond_horizon_init_fresh_process_continuation_and_incompatible_ckpt(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "t3_bh_ckpt.pt"
    out_direct = tmp_path / "t3_bh_direct.pt"
    out_resumed = tmp_path / "t3_bh_resumed.pt"
    env = {**os.environ, "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}"}

    script_direct = f"""
import torch
from particlegan import get_recipe
from benchmarks.toy_audit.api_t3_isolation import T3IsolationFixture, sample_target_for_kind
torch.set_num_threads(1)
r = get_recipe("axiom").replace(num_particles=128, z_dim=4, batch_size=32, prior_kind="particles", sigma_rel=0.0, standardize=False)
fix = T3IsolationFixture("t3_iso_beyond_horizon_init", r, device="cpu", seed=0, max_steps=6)
for s in range(1, 7):
    fix.step()
    if s == 3:
        torch.save(fix.state_dict(), {str(ckpt_path)!r})
ref = sample_target_for_kind("t3_iso_beyond_horizon_init", 256, torch.Generator().manual_seed(91))
obs = fix.observe(ref)
torch.save({{"z": fix.prior.z.detach().clone(), "init": fix.initial_snapshot.clone(), "d": fix.D.state_dict(), "metrics": obs["metrics"]}}, {str(out_direct)!r})
"""
    subprocess.run([sys.executable, "-c", script_direct], check=True, env=env)

    script_resume = f"""
import torch
from particlegan import get_recipe
from benchmarks.toy_audit.api_t3_isolation import T3IsolationFixture, sample_target_for_kind
torch.set_num_threads(1)
r = get_recipe("axiom").replace(num_particles=128, z_dim=4, batch_size=32, prior_kind="particles", sigma_rel=0.0, standardize=False)
fix = T3IsolationFixture("t3_iso_beyond_horizon_init", r, device="cpu", seed=777, max_steps=6)
state = torch.load({str(ckpt_path)!r}, weights_only=False)
fix.load_state_dict(state)
for _ in range(3):
    fix.step()
ref = sample_target_for_kind("t3_iso_beyond_horizon_init", 256, torch.Generator().manual_seed(91))
obs = fix.observe(ref)
torch.save({{"z": fix.prior.z.detach().clone(), "init": fix.initial_snapshot.clone(), "d": fix.D.state_dict(), "metrics": obs["metrics"]}}, {str(out_resumed)!r})
"""
    subprocess.run([sys.executable, "-c", script_resume], check=True, env=env)

    d_res = torch.load(out_direct, weights_only=False)
    r_res = torch.load(out_resumed, weights_only=False)
    assert torch.equal(d_res["z"], r_res["z"])
    assert torch.equal(d_res["init"], r_res["init"])
    assert state_digest(d_res["d"]) == state_digest(r_res["d"])
    assert d_res["metrics"] == r_res["metrics"]
    assert d_res["metrics"]["init_control_modes"] == 2

    # Incompatible schema_version=1 checkpoint (missing initial_snapshot) must be rejected fail-closed.
    r = get_recipe("axiom").replace(
        num_particles=128, z_dim=4, batch_size=32, prior_kind="particles", sigma_rel=0.0, standardize=False
    )
    fix = t3.T3IsolationFixture("t3_iso_beyond_horizon_init", r, device="cpu", seed=0, max_steps=6)
    old_ckpt = fix.state_dict()
    old_ckpt["schema_version"] = 1
    del old_ckpt["initial_snapshot"]
    with pytest.raises(ValueError, match="checkpoint"):
        fix.load_state_dict(old_ckpt)


def test_t3_beyond_horizon_init_forge_preflight_prefix_and_fail_closed_grading(tmp_path: Path) -> None:
    original = _load_task("t3_iso_beyond_horizon_init")
    for preset in ("axiom", "unified_v15", "minimal", "bispf"):
        cand = {"recipe_preset": preset, "claim_contract": {"sampling_law": "task_declared"}}
        assert adapter_preflight(original, cand, root=ROOT) == []

    # Forbidden frozen prior / fresh_gaussian refused.
    bad_cand = {
        "recipe_preset": "axiom",
        "recipe_overrides": {"prior_update": "frozen"},
        "claim_contract": {"sampling_law": "task_declared"},
    }
    assert adapter_preflight(original, bad_cand, root=ROOT)

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        prefix = deepcopy(original)
        prefix["id"] += "-software-prefix"
        prefix["execution"]["steps"] = 3
        prefix["execution"]["host_definition"]["steps"] = 3
        prefix["evaluation"]["observations"] = 3
        cand = {"recipe_preset": "axiom", "claim_contract": {"sampling_law": "task_declared"}}
        request = {"candidate": cand, "protocol": {"seed": 0}, "tasks": {prefix["id"]: prefix}}
        raw = _dispatch_task(request, {"task_id": prefix["id"]}, tmp_path / "t3_bh", "cpu")
        assert raw["cost"]["completed_steps"] == 3
        assert raw["evidence"]["guards"]["all_finite"] is True
        assert raw["evidence"]["guards"]["unintended_rng_deviations"] == 0
        assert raw["evidence"]["guards"]["optimizer_updates"] == {"generator": 0, "prior": 3, "discriminator": 3}
        assert raw["evidence"]["live"]["init_control_modes"] == 2
        assert (tmp_path / "t3_bh" / "goal.gif").stat().st_size > 100
        assert grade_result(original, {**raw, "status": "COMPLETED"})["status"] == "INCOMPLETE"

        tampered = deepcopy(raw)
        tampered["evidence"]["t3_isolation_contract"]["generator_trainable_params"] = 64
        assert grade_result(prefix, {**tampered, "status": "COMPLETED"})["status"] == "INVALID"
    finally:
        torch.set_num_threads(old)


# ---------------------------------------------------------------------------
# 2. fl_law44_two_scale_stationary
# ---------------------------------------------------------------------------

def test_fl_law44_two_scale_stationary_task_card_sidecar_and_scale_homothety() -> None:
    assert "fl_law44_two_scale_stationary" in FOUR_LAWS_4_V2_KINDS
    assert "fl_law44_two_scale_stationary" in ALL_FOUR_LAWS_4_KINDS
    assert "fl_law44_two_scale_stationary" in FOUR_LAWS_EVALUATOR_KINDS
    assert "fl_law44_two_scale_stationary" in fl4.V2_TASKS
    assert "fl_law44_two_scale_stationary" in fl4.ALL_TASKS

    tasks = load_tasks(ROOT)
    task = tasks["fl_law44_two_scale_stationary"]
    spec = fl_validate_task(task, root=ROOT)
    assert spec["steps"] == 800
    assert spec["model"]["low_scale"] == pytest.approx(1e-5)
    assert spec["model"]["high_scale"] == pytest.approx(1e4)
    assert "shock_step" not in spec["model"]
    assert "shock_spike_scale" not in spec["model"]
    assert task["execution"]["prior_contract"] == RECIPE_PRIOR_CONTRACT
    assert task["execution"]["prior"] == {"kind": "mog", "sigma": 0.08, "standardize": False}
    assert task["evaluation"]["minimum_stable_checks"] == 5
    assert task["evaluation"]["observations"] == 24

    # Strictly problem-only generated-output thresholds (zero internal/solution metrics).
    thresholds = fl4.V2_THRESHOLDS["fl_law44_two_scale_stationary"]
    assert thresholds[0] == ["finite_fraction", "==", 1.0]
    for metric_name, op, bound in thresholds:
        lower = metric_name.lower()
        for frag in _FORBIDDEN_FL4_THRESHOLD_FRAGMENTS:
            assert frag not in lower, f"forbidden threshold metric {metric_name!r}"
        assert op in {"<=", ">=", "=="}
        assert math.isfinite(float(bound))

    sidecar = ROOT / "configs/forge/task-documentation/fl_law44_two_scale_stationary.json"
    assert sidecar.is_file()
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    assert doc["task_id"] == "fl_law44_two_scale_stationary"
    assert doc["laws"] == ["law4_cond"]

    # Exact 1e9x stationary homothety with identical RNG state (zero shock, zero rotation jump).
    g_lo = torch.Generator(device="cpu").manual_seed(31415)
    g_hi = torch.Generator(device="cpu").manual_seed(31415)
    x_lo = fl4.sample_scaled_stationary_target(512, g_lo, scale=1e-5, device="cpu")
    x_hi = fl4.sample_scaled_stationary_target(512, g_hi, scale=1e4, device="cpu")
    assert torch.allclose(x_hi / 1e4, x_lo / 1e-5, atol=1e-5)


def test_fl_law44_two_scale_stationary_semantic_controls_and_cross_recipe() -> None:
    global_before = torch.get_rng_state().clone()
    controls = fl4.oracle_controls_v2()
    assert torch.equal(global_before, torch.get_rng_state())
    for name in (
        "fl_law44_two_scale_exact_oracle",
        "fl_law44_two_scale_low_collapsed_fail",
        "fl_law44_two_scale_high_collapsed_fail",
        "fl_law44_two_scale_wrong_scale_fail",
        "fl_law44_two_scale_nonfinite_fail",
    ):
        assert controls[name]["passed"] is controls[name]["expected_pass"], f"{name}: {controls[name]}"
        if controls[name]["expected_pass"]:
            assert controls[name]["min_margin"] >= 0.0
            assert controls[name]["failed_bounds"] == []
        else:
            assert controls[name]["min_margin"] < 0.0
            assert len(controls[name]["failed_bounds"]) >= 1

    # Missing high-scale samples must fail closed.
    g = torch.Generator(device="cpu").manual_seed(77)
    ora_lo = fl4.sample_scaled_stationary_target(512, g, scale=1e-5, device="cpu")
    ora_hi = fl4.sample_scaled_stationary_target(512, g, scale=1e4, device="cpu")
    missing_hi = fl4.score_fl_law44_two_scale_stationary(ora_lo, samples_high=None)
    assert missing_hi["passed"] is False
    assert "finite_fraction == 1.0" in missing_hi["failed_bounds"]

    # Deliberate damage to either arm flips passing oracle to FAIL.
    good = fl4.score_fl_law44_two_scale_stationary(ora_lo, samples_high=ora_hi)
    assert good["passed"] is True
    bad_lo = fl4.score_fl_law44_two_scale_stationary(ora_lo + 1.0, samples_high=ora_hi)
    bad_hi = fl4.score_fl_law44_two_scale_stationary(ora_lo, samples_high=ora_hi * 0.0)
    assert bad_lo["passed"] is False and bad_lo["metrics"]["low_hq"] == 0.0
    assert bad_hi["passed"] is False and bad_hi["metrics"]["high_hq"] == 0.0

    # Cross-recipe execution across axiom, unified_v15, minimal, bispf with zero observe() RNG/state leak.
    for recipe_name in ("axiom", "unified_v15", "minimal", "bispf"):
        fix = fl4.build_case("fl_law44_two_scale_stationary", device="cpu", seed=0, recipe_name=recipe_name, max_steps=2)
        assert "high_scale" in fix.aux_trainers
        assert fix.trainer.G.output_scale == pytest.approx(1e-5)
        assert fix.aux_trainers["high_scale"].G.output_scale == pytest.approx(1e4)
        out = fix.step()
        assert all(math.isfinite(float(v)) for v in out.values() if isinstance(v, (int, float)))
        rng0 = torch.get_rng_state().clone()
        st0 = state_digest(fix.state_dict())
        obs = api_contract.validate_observation(fix.observe(n=128, seed=10000))
        assert torch.equal(rng0, torch.get_rng_state())
        assert state_digest(fix.state_dict()) == st0
        assert obs["metrics"]["finite_fraction"] == 1.0
        assert all(math.isfinite(float(v)) for v in obs["margins"].values())


def test_fl_law44_two_scale_stationary_fresh_process_continuation_and_import_order(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "fl44_two_scale_ckpt.pt"
    out_direct = tmp_path / "fl44_direct.pt"
    out_resumed = tmp_path / "fl44_resumed.pt"
    env = {**os.environ, "PYTHONPATH": f"{ROOT}:{os.environ.get('PYTHONPATH', '')}"}

    # Fresh-process import-order independence.
    for cmd in (
        "import particlegan, benchmarks.toy_audit.api_four_laws_4 as m; assert all(v['passed']==v['expected_pass'] for v in m.oracle_controls_v2().values())",
        "import benchmarks.toy_audit.api_four_laws_4 as m, particlegan; assert all(v['passed']==v['expected_pass'] for v in m.oracle_controls_v2().values())",
    ):
        subprocess.run([sys.executable, "-c", cmd], check=True, env=env)

    # Fresh-process exact continuation across both independent scale arms (1e-5 and 1e4).
    script_direct = f"""
import torch
from benchmarks.toy_audit import api_four_laws_4 as fl4
torch.set_num_threads(1)
fix = fl4.build_case("fl_law44_two_scale_stationary", device="cpu", seed=0, recipe_name="axiom", max_steps=6)
for s in range(1, 7):
    fix.step()
    if s == 3:
        torch.save(fix.state_dict(), {str(ckpt_path)!r})
obs = fix.observe(n=128, seed=10000)
torch.save({{
    "lo_g": fix.trainer.G.state_dict(),
    "lo_d": fix.trainer.D.state_dict(),
    "hi_g": fix.aux_trainers["high_scale"].G.state_dict(),
    "hi_d": fix.aux_trainers["high_scale"].D.state_dict(),
    "batch_sha": fix.batch_sequence_sha256,
    "metrics": obs["metrics"],
}}, {str(out_direct)!r})
"""
    subprocess.run([sys.executable, "-c", script_direct], check=True, env=env)

    script_resume = f"""
import torch
from benchmarks.toy_audit import api_four_laws_4 as fl4
torch.set_num_threads(1)
fix = fl4.build_case("fl_law44_two_scale_stationary", device="cpu", seed=99, recipe_name="axiom", max_steps=6)
fix.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))
for _ in range(3):
    fix.step()
obs = fix.observe(n=128, seed=10000)
torch.save({{
    "lo_g": fix.trainer.G.state_dict(),
    "lo_d": fix.trainer.D.state_dict(),
    "hi_g": fix.aux_trainers["high_scale"].G.state_dict(),
    "hi_d": fix.aux_trainers["high_scale"].D.state_dict(),
    "batch_sha": fix.batch_sequence_sha256,
    "metrics": obs["metrics"],
}}, {str(out_resumed)!r})
"""
    subprocess.run([sys.executable, "-c", script_resume], check=True, env=env)

    d_res = torch.load(out_direct, weights_only=False)
    r_res = torch.load(out_resumed, weights_only=False)
    for key in ("lo_g", "lo_d", "hi_g", "hi_d"):
        assert state_digest(d_res[key]) == state_digest(r_res[key]), key
    assert d_res["batch_sha"] == r_res["batch_sha"]
    assert d_res["metrics"] == r_res["metrics"]

    # Recipe mismatch rejected fail-closed.
    fix_other = fl4.build_case("fl_law44_two_scale_stationary", device="cpu", seed=0, recipe_name="minimal", max_steps=6)
    with pytest.raises(ValueError, match="recipe mismatch"):
        fix_other.load_state_dict(torch.load(ckpt_path, weights_only=False))


def test_fl_law44_two_scale_stationary_forge_adapter_prefix_and_fail_closed_grading(tmp_path: Path) -> None:
    original = _load_task("fl_law44_two_scale_stationary")
    for preset in ("axiom", "unified_v15", "minimal", "bispf"):
        cand = {"recipe_preset": preset, "claim_contract": {"sampling_law": "task_declared"}}
        assert adapter_preflight(original, cand, root=ROOT) == []

    # Software-prefix execution through Forge run_task with axiom.
    prefix = deepcopy(original)
    prefix["id"] = "fl_law44_two_scale_stationary-software-prefix"
    prefix["execution"]["steps"] = 5
    prefix["execution"]["host_definition"]["steps"] = 5
    prefix["evaluation"]["observations"] = 5
    prefix["evaluation"]["eval_samples"] = 128
    cand = {"recipe_preset": "axiom", "claim_contract": {"sampling_law": "task_declared"}}
    request = {"candidate": cand, "protocol": {"seed": 0}, "tasks": {prefix["id"]: prefix}}
    raw = run_task(request, {"task_id": prefix["id"]}, tmp_path / "fl44_two_scale", "cpu")
    assert raw["cost"]["completed_steps"] == 5
    guards = raw["evidence"]["guards"]
    assert guards["all_finite"] is True
    assert guards["hooks_exercised"] is True
    assert guards["unintended_rng_deviations"] == 0
    assert guards["optimizer_updates"] == {"generator": 5, "discriminator": 5, "prior": 5}
    gif_info = raw["evidence"]["actual_training_gif"]
    assert gif_info["frames"] == 5
    gif_path = Path(gif_info["path"])
    assert gif_path.is_file() and gif_path.stat().st_size > 1024
    with Image.open(gif_path) as im:
        assert im.n_frames == 5
    assert grade_result(original, raw)["status"] == "INCOMPLETE"

    # Synthetic full-budget PASS/FAIL/INVALID/INCOMPLETE grading checks.
    steps = original["execution"]["steps"]
    obs_count = original["evaluation"]["observations"]
    ckpts = sorted({math.ceil(i * steps / obs_count) for i in range(1, obs_count + 1)})
    passing_metrics, failing_metrics = {}, {}
    for name, op, bound in original["evaluation"]["thresholds"]:
        passing_metrics[name] = bound
        failing_metrics[name] = bound - 1.0 if op == ">=" else bound + 1.0
    base_ev = {
        **executed_receipt(PUBLIC_PRIOR_CLEAN, eval_output_noise="clean"),
        "scoring_weights": "live",
        "prior_policy": {
            "contract": RECIPE_PRIOR_CONTRACT,
            "applicability": "latent_prior",
            "update": "learned",
            "trainable_locations": True,
            "regularizer": "vicreg",
            "weight": 0.0,
            "target_std": 1.0,
            "eps": 1e-4,
            "l2": 0.0,
        },
        "four_laws_contract": fl_contract_payload("fl_law44_two_scale_stationary", original["execution"]["host_definition"]),
        "actual_training_gif": {"sha256": "0" * 64, "frames": obs_count},
        "guards": {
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
        },
        "observations": [{"step": s, **passing_metrics} for s in ckpts],
        "live": {"step": steps, **passing_metrics},
    }
    assert grade_result(original, {"evidence": base_ev})["status"] == "PASS"

    fail_ev = {
        **base_ev,
        "observations": [{"step": s, **failing_metrics} for s in ckpts],
        "live": {"step": steps, **failing_metrics},
    }
    assert grade_result(original, {"evidence": fail_ev})["status"] == "FAIL"

    tampered = deepcopy(base_ev)
    tampered["four_laws_contract"]["num_particles"] += 1
    assert fl_grade(original, tampered)[0] == "INVALID"

    no_gif = deepcopy(base_ev)
    del no_gif["actual_training_gif"]
    assert fl_grade(original, no_gif)[0] == "INCOMPLETE"
