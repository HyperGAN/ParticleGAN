"""Comprehensive unit, semantic-control, continuation, and source-digest tests for Item 1 (v17) fixes.

Covers:
- Fix 1A: ``fl_law4_cond_swap_deep_critic_v3`` (paired standalone 16L critic-only angular-valley arm)
- Fix 1B: ``model_misgan_four_mode_v2`` (recipe-owned ``prior_lr_mult`` without 0.02 host clamp)
- Fix 1C: ``ops/colab_forge.py`` canonical ``source_digest`` alignment with ``experiments/forge/planning.py``
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_aligned_laws_v3 as alv3
from benchmarks.toy_audit import api_contract
from benchmarks.toy_audit import api_model_misgan as mv1
from benchmarks.toy_audit import api_model_misgan_v2 as mv2
from experiments.forge import (
    adapters,
    aligned_laws_v3_adapter,
    api,
    misgan_v2_adapter,
    planning,
    views,
)
from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
from experiments.forge.priors import prior_policy_receipt
from experiments.forge.state import state_digest
from ops import colab_forge as cf
from particlegan import MoGParticlePrior, Recipe, get_recipe

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fix 1A: fl_law4_cond_swap_deep_critic_v3
# ---------------------------------------------------------------------------

def test_deep_critic_v3_spec_oracle_controls_and_fail_closed_nan() -> None:
    assert alv3.TASKS == ("fl_law4_cond_swap_deep_critic_v3",)
    assert set(alv3.TASKS) == aligned_laws_v3_adapter.ALIGNED_LAWS_V3_KINDS
    spec = alv3.SPECS["fl_law4_cond_swap_deep_critic_v3"]
    assert spec["paired_arm_scope"] == "public_trainer_with_deep_critic_valley_arm"
    assert spec["model"]["d_layers"] == 16
    assert spec["model"]["paired_valley_critic_layers"] == 16
    assert alv3.THRESHOLDS["fl_law4_cond_swap_deep_critic_v3"] == [
        ["finite_fraction", "==", 1.0],
        ["modes", "==", 8],
        ["hq", ">=", 0.90],
        ["mass_tv", "<=", 0.12],
        ["valley_fraction", "<=", 0.05],
        ["valley_arm_critic_auc", ">=", 0.85],
    ]

    rng_before = torch.get_rng_state().clone()
    controls = alv3.oracle_controls()
    assert torch.equal(rng_before, torch.get_rng_state())
    assert len(controls) == 5
    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"{name}: {ctrl}"
        assert math.isfinite(ctrl["min_margin"])
        if ctrl["expected_pass"]:
            assert ctrl["min_margin"] > 0.0 and ctrl["failed_bounds"] == []
        else:
            assert ctrl["min_margin"] < 0.0 and len(ctrl["failed_bounds"]) >= 1

    nan_obs = alv3.score_fl_law4_cond_swap_deep_critic_v3(torch.full((64, 2), float("nan")))
    assert nan_obs["passed"] is False and nan_obs["metrics"]["finite_fraction"] == 0.0


def test_deep_critic_v3_deliberate_critic_damage_fails_even_with_oracle_generator() -> None:
    """Semantic control: deliberately zeroing/damaging Arm B's 16L critic MUST fail the task."""
    fx = alv3.build_case(
        "fl_law4_cond_swap_deep_critic_v3", device="cpu", seed=0, recipe_name="unified_v15", max_steps=4
    )
    for _ in range(2):
        fx.step()

    # Deliberately damage the standalone 16L critic's weights to constant output
    with torch.no_grad():
        for p in fx.valley_arm.D.parameters():
            p.zero_()
    damaged_auc = fx.valley_arm.eval_valley_auc(10000)
    assert damaged_auc == pytest.approx(0.5, abs=1e-6)

    ora_ring = alv3.sample_ring8_target(2048, torch.Generator().manual_seed(777))
    obs = alv3.score_fl_law4_cond_swap_deep_critic_v3(
        ora_ring, valley_arm_critic_auc=damaged_auc, reference=ora_ring
    )
    assert obs["passed"] is False
    assert any("valley_arm_critic_auc" in b for b in obs["failed_bounds"])


def test_deep_critic_v3_observe_purity_exact_continuation_and_import_order() -> None:
    fx_a = alv3.build_case(
        "fl_law4_cond_swap_deep_critic_v3", device="cpu", seed=0, recipe_name="unified_v15", max_steps=6
    )
    assert isinstance(fx_a.recipe, Recipe)

    rng_before = torch.get_rng_state().clone()
    dig_before = state_digest(fx_a.state_dict())
    obs0 = api_contract.validate_observation(fx_a.observe(n=64, seed=10000))
    assert obs0["metrics"]["finite_fraction"] == 1.0
    assert torch.equal(rng_before, torch.get_rng_state())
    assert state_digest(fx_a.state_dict()) == dig_before

    for _ in range(3):
        fx_a.step()
    saved = fx_a.state_dict()

    fx_b = alv3.build_case(
        "fl_law4_cond_swap_deep_critic_v3", device="cpu", seed=0, recipe_name="unified_v15", max_steps=6
    )
    fx_b.load_state_dict(saved)
    for _ in range(3):
        fx_a.step()
        fx_b.step()
    assert state_digest(fx_a.state_dict()) == state_digest(fx_b.state_dict())
    assert fx_a.batch_sequence_sha256 == fx_b.batch_sequence_sha256

    bad_ver = deepcopy(saved)
    bad_ver["version"] = "legacy-v0"
    with pytest.raises(ValueError, match="incompatible aligned_laws_v3 checkpoint"):
        fx_b.load_state_dict(bad_ver)

    fx_other = alv3.build_case(
        "fl_law4_cond_swap_deep_critic_v3", device="cpu", seed=0, recipe_name="ka2", max_steps=6
    )
    with pytest.raises(ValueError, match="recipe mismatch"):
        fx_other.load_state_dict(saved)

    # Fresh-process import-order independence
    for snippet in (
        "import particlegan; from benchmarks.toy_audit import api_aligned_laws_v3 as m; assert len(m.TASKS) == 1",
        "from benchmarks.toy_audit import api_aligned_laws_v3 as m; import particlegan; assert len(m.TASKS) == 1",
    ):
        subprocess.run([sys.executable, "-c", snippet], cwd=ROOT, check=True)


def test_deep_critic_v3_forge_adapter_prefix_gif_aux_guards_and_grading(tmp_path: Path) -> None:
    tasks = views.load_tasks(ROOT)
    base_task = deepcopy(tasks["fl_law4_cond_swap_deep_critic_v3"])
    candidate = planning.load_idea(ROOT, "unified-v16")
    assert adapters.adapter_preflight(base_task, candidate, root=ROOT) == []

    prefix_task = deepcopy(base_task)
    prefix_task["id"] = "fl_law4_cond_swap_deep_critic_v3-software-prefix"
    prefix_task["execution"]["steps"] = 4
    prefix_task["execution"]["host_definition"]["steps"] = 4
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 64

    assert adapters.adapter_preflight(prefix_task, candidate, root=ROOT) == []
    req = {"candidate": candidate, "protocol": {"seed": 0}, "tasks": {prefix_task["id"]: prefix_task}}
    result = adapters.run_task(req, {"task_id": prefix_task["id"]}, tmp_path / "v3", "cpu")
    ev = result["evidence"]
    assert ev["guards"]["all_finite"] is True
    assert ev["guards"]["hooks_exercised"] is True
    assert ev["guards"]["unintended_rng_deviations"] == 0
    aux = ev["guards"]["aux_trainers"]["deep_valley_critic"]
    assert aux["hooks_exercised"] is True
    assert aux["completed_steps"] == 4
    assert aux["optimizer_updates"] == {"generator": 0, "discriminator": 4, "prior": 0}

    gif_path = Path(ev["actual_training_gif"]["path"])
    assert gif_path.is_file()
    with Image.open(gif_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) == 2

    # Fail-closed grading on software prefix
    assert views.grade_result(prefix_task, result)["status"] == "INVALID"
    assert views.grade_result(base_task, result)["status"] == "INCOMPLETE"

    # Full-budget synthetic grading checks (PASS, FAIL dead critic, FAIL zero-D aux, INCOMPLETE nonzero-G aux)
    steps = int(base_task["execution"]["steps"])
    count = int(base_task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    recipe_obj = get_recipe("unified_v15")
    pp_receipt = prior_policy_receipt(recipe_obj, MoGParticlePrior(256, 4, sigma=0.08))
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }
    pass_metrics = {
        "finite_fraction": 1.0,
        "modes": 8,
        "hq": 0.99,
        "mass_tv": 0.02,
        "valley_fraction": 0.0,
        "valley_arm_critic_auc": 0.99,
        "main_arm_critic_valley_auc": 0.52,
    }
    fail_metrics = {**pass_metrics, "valley_arm_critic_auc": 0.55}
    valid_aux = {
        "deep_valley_critic": {
            "completed_steps": steps,
            "expected_steps": steps,
            "optimizer_updates": {"generator": 0, "discriminator": steps, "prior": 0},
            "hooks_exercised": True,
            "mechanism_audit": mech_audit,
        }
    }

    def _make_rec(metrics: dict, aux_trainers: dict | None = None) -> dict:
        pts = [{"step": s, **metrics} for s in expected_steps]
        return {
            "recipe": asdict(recipe_obj),
            "evidence": {
                "aligned_laws_v3_contract": aligned_laws_v3_adapter._contract_payload(
                    "fl_law4_cond_swap_deep_critic_v3",
                    alv3.SPECS["fl_law4_cond_swap_deep_critic_v3"],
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
                    "aux_trainers": deepcopy(valid_aux if aux_trainers is None else aux_trainers),
                },
            },
        }

    v_pass = views.grade_result(base_task, _make_rec(pass_metrics))
    assert v_pass["status"] == "PASS" and v_pass["metrics"]["suffix_min_margin"] > 0.0

    v_fail = views.grade_result(base_task, _make_rec(fail_metrics))
    assert v_fail["status"] == "FAIL" and v_fail["metrics"]["suffix_min_margin"] < 0.0

    bad_zero_d = deepcopy(valid_aux)
    bad_zero_d["deep_valley_critic"]["optimizer_updates"]["discriminator"] = 0
    assert views.grade_result(base_task, _make_rec(pass_metrics, bad_zero_d))["status"] == "FAIL"

    bad_nonzero_g = deepcopy(valid_aux)
    bad_nonzero_g["deep_valley_critic"]["optimizer_updates"]["generator"] = steps
    assert views.grade_result(base_task, _make_rec(pass_metrics, bad_nonzero_g))["status"] == "INCOMPLETE"


# ---------------------------------------------------------------------------
# Fix 1B: model_misgan_four_mode_v2 (recipe-owned prior_lr_mult)
# ---------------------------------------------------------------------------

def test_misgan_v2_oracle_controls_and_recipe_owned_prior_lr_without_legacy_regression() -> None:
    rng_before = torch.get_rng_state().clone()
    controls = mv2.oracle_controls()
    assert torch.equal(rng_before, torch.get_rng_state())
    assert len(controls) == 5
    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"{name}: {ctrl}"
    assert controls["misgan_v2_clairvoyant_oracle_pass"]["passed"] is True
    assert controls["misgan_v2_collapsed_imputer_fail"]["passed"] is False
    assert controls["misgan_v2_overwritten_observed_fail"]["passed"] is False
    assert controls["misgan_v2_off_plane_generator_fail"]["passed"] is False
    assert controls["misgan_v2_mask_collapse_fail"]["passed"] is False

    tasks = views.load_tasks(ROOT)
    v16 = planning.load_idea(ROOT, "unified-v16")
    v15 = planning.load_idea(ROOT, "unified-v15")

    # model_misgan_four_mode_v2 executes each candidate's OWN declared prior_lr_mult!
    t_v2 = tasks["model_misgan_four_mode_v2"]
    ctx_v16_v2 = api.task_formulation_context(v16, t_v2, {"seed": 0}, device="cpu", root=ROOT)
    assert ctx_v16_v2.recipe.prior_lr_mult == pytest.approx(2.9)
    ctx_v15_v2 = api.task_formulation_context(v15, t_v2, {"seed": 0}, device="cpu", root=ROOT)
    assert ctx_v15_v2.recipe.prior_lr_mult == pytest.approx(api.resolve_public_recipe(v15).prior_lr_mult)

    # Zero regression on legacy model_misgan_four_mode, model_vae_*, model_ae_*: all retain prior_lr_mult == 0.02
    for legacy_tid in (
        "model_misgan_four_mode",
        "model_vae_categorical",
        "model_vae_hard",
        "model_ae_reconstruction",
        "model_ae_gan_multimodal",
    ):
        ctx_legacy = api.task_formulation_context(v16, tasks[legacy_tid], {"seed": 0}, device="cpu", root=ROOT)
        assert ctx_legacy.recipe.prior_lr_mult == pytest.approx(0.02), legacy_tid


def test_misgan_v2_exact_continuation_checkpoint_rejection_and_prefix_run(tmp_path: Path) -> None:
    tasks = views.load_tasks(ROOT)
    base_task = deepcopy(tasks["model_misgan_four_mode_v2"])
    v16 = planning.load_idea(ROOT, "unified-v16")
    assert adapters.adapter_preflight(base_task, v16, root=ROOT) == []

    # Continuation + legacy v1 checkpoint rejection
    ctx = api.task_formulation_context(v16, base_task, {"seed": 0}, device="cpu", root=ROOT)
    fx_a = mv2.build_case(mv2.CASE_ID, device="cpu", seed=0, max_steps=4, recipe=ctx.recipe)
    for _ in range(2):
        fx_a.step()
    snap = fx_a.state_dict()
    assert snap["prior_lr_policy"] == "recipe_owned"

    fx_b = mv2.build_case(mv2.CASE_ID, device="cpu", seed=0, max_steps=4, recipe=ctx.recipe)
    fx_b.load_state_dict(snap)
    for _ in range(2):
        fx_a.step()
        fx_b.step()
    assert state_digest(fx_a.state_dict()) == state_digest(fx_b.state_dict())
    assert fx_a.batch_sequence_sha256 == fx_b.batch_sequence_sha256

    legacy_snap = deepcopy(snap)
    legacy_snap["version"] = mv1.CHECKPOINT_VERSION
    with pytest.raises(ValueError, match="incompatible MisGAN v2 checkpoint"):
        fx_b.load_state_dict(legacy_snap)

    # Software-prefix end-to-end Forge execution
    prefix_task = deepcopy(base_task)
    prefix_task["id"] = "model_misgan_four_mode_v2-software-prefix"
    prefix_task["execution"]["steps"] = 2
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 64

    req = {"candidate": v16, "protocol": {"seed": 0}, "tasks": {prefix_task["id"]: prefix_task}}
    res = adapters.run_task(req, {"task_id": prefix_task["id"]}, tmp_path / "misgan_v2", "cpu")
    ev = res["evidence"]
    assert ev["observed_prior_lr_mult"] == pytest.approx(2.9)
    assert ev["guards"]["all_finite"] is True
    assert ev["guards"]["hooks_exercised"] is True
    assert ev["guards"]["unintended_rng_deviations"] == 0
    assert ev["guards"]["optimizer_updates"] == {"generator": 2, "encoder": 0, "prior": 2, "discriminator": 2}
    gif_path = Path(ev["actual_training_gif"]["path"])
    assert gif_path.is_file() and gif_path.read_bytes().startswith(b"GIF")
    assert views.grade_result(base_task, res)["status"] == "INCOMPLETE"

    # Synthetic full-budget PASS & FAIL grading via views.grade_result
    steps = int(base_task["execution"]["steps"])
    expected_steps = sorted({math.ceil(i * steps / 24) for i in range(1, 25)})
    recipe_obj = ctx.recipe
    pp_receipt = prior_policy_receipt(recipe_obj, MoGParticlePrior(64, 2, sigma=0.025))
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }
    pass_m = {
        "modes": 4,
        "hq": 0.99,
        "mass_tv": 0.02,
        "off_plane": 0.005,
        "mask_tv": 0.01,
        "imputer_observed_error": 0.0,
        "imputer_accuracy": 0.98,
        "ambiguous_hq": 0.96,
        "ambiguous_mass_tv": 0.04,
        "ambiguous_query_coverage": 1.0,
        "ambiguous_std_ratio": 1.0,
    }
    fail_m = {**pass_m, "ambiguous_query_coverage": 0.0, "ambiguous_mass_tv": 0.45}

    def _make_misgan_rec(m: dict) -> dict:
        pts = [{"step": s, **m} for s in expected_steps]
        return {
            "recipe": asdict(recipe_obj),
            "evidence": {
                "misgan_v2_contract": misgan_v2_adapter._contract_payload(base_task),
                "observed_prior_lr_mult": 2.9,
                "actual_training_gif": {"path": "goal.gif", "sha256": "b" * 64, "frames": 24},
                "observations": pts,
                "live": pts[-1],
                "scoring_weights": "live",
                "sampling_contract_version": 1,
                "sampling_law": "task_model_kernel_and_posterior_without_serving_noise",
                "eval_output_noise": "clean",
                "prior_policy": pp_receipt,
                "guards": {
                    "all_finite": True,
                    "optimizer_updates": {"generator": steps, "encoder": 0, "prior": steps, "discriminator": steps},
                    "hooks_exercised": True,
                    "mechanism_audit": mech_audit,
                    "unintended_rng_deviations": 0,
                },
            },
        }

    assert views.grade_result(base_task, _make_misgan_rec(pass_m))["status"] == "PASS"
    assert views.grade_result(base_task, _make_misgan_rec(fail_m))["status"] == "FAIL"
    tampered = _make_misgan_rec(pass_m)
    tampered["evidence"]["misgan_v2_contract"]["prior_lr_policy"] = "clamped_0.02"
    assert views.grade_result(base_task, tampered)["status"] == "INVALID"


# ---------------------------------------------------------------------------
# Byte-for-byte preservation of legacy tasks, views, and pinned sources
# ---------------------------------------------------------------------------

def test_legacy_tasks_views_and_pinned_sources_preserved_byte_for_byte() -> None:
    base_ref = None
    for ref in ("origin/develop", "develop"):
        if subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0:
            base_ref = ref
            break
    if base_ref is None:
        pytest.skip("develop ref unavailable")

    frozen_paths = (
        "configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json",
        "configs/forge/tasks/model_misgan_four_mode.json",
        "configs/forge/views/aligned-laws-v4.json",
        "configs/forge/views/discriminator_stability.json",
        "benchmarks/toy_audit/api_aligned_laws_45.py",
        "benchmarks/toy_audit/api_capability_probes.py",
        "benchmarks/toy_audit/api_model_misgan.py",
        "experiments/forge/aligned_laws_adapter.py",
        "experiments/forge/capability_probe_adapter.py",
        "experiments/forge/model_toy_adapter.py",
        "experiments/forge/model_toy_v2_adapter.py",
    )
    for rel in frozen_paths:
        expected = subprocess.check_output(["git", "show", f"{base_ref}:{rel}"], cwd=ROOT)
        if rel == "configs/forge/views/discriminator_stability.json":
            base_doc = json.loads(expected.decode("utf-8"))
            cur_doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            if cur_doc.get("revision", 0) > base_doc.get("revision", 0):
                archived = ROOT / f"configs/forge/view-history/discriminator_stability-v{base_doc['revision']}.json"
                assert archived.is_file(), f"missing archived view {archived}"
                actual = archived.read_bytes()
                assert hashlib.sha256(actual).hexdigest() == hashlib.sha256(expected).hexdigest(), str(archived)
                continue
        actual = (ROOT / rel).read_bytes()
        assert hashlib.sha256(actual).hexdigest() == hashlib.sha256(expected).hexdigest(), rel


# ---------------------------------------------------------------------------
# Fix 1C: ops/colab_forge.py source_digest alignment with planning.py
# ---------------------------------------------------------------------------

def test_colab_forge_source_digest_matches_canonical_planning_digest_live() -> None:
    """Live repo: compute_catchup_plan source_digest MUST equal planning.resolve_idea source.digest."""
    resolved = planning.resolve_idea(ROOT, "unified-v16", view_id="aligned-laws-v4", through_tier=1)
    canonical_digest = resolved["source"]["digest"]

    plan = cf.compute_catchup_plan(
        ROOT,
        view_id="aligned-laws-v4",
        through_tier=1,
        candidates=["unified-v16"],
        include_selected_families=False,
        only_tasks=["fl_law4_cond_swap_deep_critic_v2"],
        gpu_policy="L4",
        strict_source=True,
        changed_since=None,
    )
    assert plan["source_digest"] == canonical_digest


def test_colab_forge_exact_cache_hit_includes_task_extra_sources(tmp_path: Path, monkeypatch) -> None:
    """Synthetic repo: --cache-mode exact matches receipts stamped with planning's extra task sources."""
    for folder in ("particlegan", "experiments/forge", "benchmarks", "lib", "reports/extra"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "particlegan/core.py").write_text("X = 1\n", encoding="utf-8")
    extra_rel = "reports/extra/gate.py"
    (tmp_path / extra_rel).write_text("GATE = 1\n", encoding="utf-8")

    (tmp_path / "configs/forge/ideas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/forge/tasks").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/forge/views").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/forge/ideas/cand-a.json").write_text(
        json.dumps({"id": "cand-a"}), encoding="utf-8"
    )
    task_doc = {
        "id": "task_extra",
        "adapter": "transfer_vector",
        "resources": {"timeout_seconds": 300, "gpus": 1},
        "execution": {"steps": 100},
        "evaluation": {"sources": {extra_rel: "unused-in-mock"}},
    }
    (tmp_path / "configs/forge/tasks/task_extra.json").write_text(
        json.dumps(task_doc), encoding="utf-8"
    )
    view_doc = {
        "id": "v_exact",
        "revision": 1,
        "assignments": [{"task": "task_extra", "qualification_tier": 1, "importance": "required"}],
    }
    (tmp_path / "configs/forge/views/v_exact.json").write_text(json.dumps(view_doc), encoding="utf-8")

    from experiments.forge.sources import inspect_source

    plain_digest = inspect_source(tmp_path)["digest"]
    canonical_digest = inspect_source(tmp_path, [extra_rel])["digest"]
    assert plain_digest != canonical_digest

    # Receipt stamped with Forge planning's canonical digest (including extra_rel)
    receipt_dir = tmp_path / "reports/forge/technique-receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    (receipt_dir / "att-exact.json").write_text(
        json.dumps({
            "attempt_id": "att-exact",
            "candidate_id": "cand-a",
            "candidate_revision": "rev-a",
            "provenance": {"source_digest": canonical_digest},
            "task_results": [
                {
                    "task_id": "task_extra",
                    "gate_status": "PASS",
                    "status": "PASS",
                    "cost": {"wall_seconds": 10.0, "completed_steps": 100},
                }
            ],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(cf, "_git_head", lambda _root: "a" * 40)
    monkeypatch.setattr(
        "experiments.forge.planning.load_idea",
        lambda root, cid: json.loads((root / "configs/forge/ideas" / f"{cid}.json").read_text()),
    )
    monkeypatch.setattr(
        "experiments.forge.views.load_view",
        lambda root, vid: json.loads((root / "configs/forge/views" / f"{vid}.json").read_text()),
    )
    monkeypatch.setattr(
        "experiments.forge.views.load_tasks",
        lambda root: {p.stem: json.loads(p.read_text()) for p in (root / "configs/forge/tasks").glob("*.json")},
    )
    monkeypatch.setattr(cf, "_static_task_blockers", lambda *_a, **_kw: ([], {}))

    plan_hit = cf.compute_catchup_plan(
        tmp_path,
        view_id="v_exact",
        through_tier=1,
        candidates=["cand-a"],
        include_selected_families=False,
        gpu_policy="L4",
        strict_source=True,
        changed_since=None,
    )
    assert plan_hit["source_digest"] == canonical_digest
    assert plan_hit["cached_count"] == 1
    assert plan_hit["missing_count"] == 0

    # Mutating the extra source file MUST change source_digest and invalidate the exact cache!
    (tmp_path / extra_rel).write_text("GATE = 2\n", encoding="utf-8")
    plan_miss = cf.compute_catchup_plan(
        tmp_path,
        view_id="v_exact",
        through_tier=1,
        candidates=["cand-a"],
        include_selected_families=False,
        gpu_policy="L4",
        strict_source=True,
        changed_since=None,
    )
    assert plan_miss["source_digest"] != canonical_digest
    assert plan_miss["cached_count"] == 0
    assert plan_miss["missing_count"] == 1
