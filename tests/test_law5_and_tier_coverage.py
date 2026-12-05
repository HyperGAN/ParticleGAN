"""Coverage invariants for all canonical laws/sub-laws across Forge tiers plus Provisional Law 5 probe tests."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time

from PIL import Image
import pytest
import torch

from benchmarks.toy_audit import api_contract, api_law5, api_run
from experiments.forge import adapters, law5_adapter, views
from experiments.forge.contracts import file_hash
from experiments.forge.planning import load_idea
from experiments.forge.state import state_digest
from particlegan import Recipe, unwrap_prior

ROOT = Path(__file__).resolve().parents[1]
LAWS_PATH = ROOT / "configs/forge/laws.json"
VIEW_PATH = ROOT / "configs/forge/views/discriminator_stability.json"
TASKS_DIR = ROOT / "configs/forge/tasks"
TASK_DOCS_DIR = ROOT / "configs/forge/task-documentation"

_FORBIDDEN_INTERNAL_THRESHOLD_KEYS = frozenset({
    "stiff_gate",
    "stiff_gate_mean",
    "s_th",
    "s_therm",
    "d_max_s1",
    "D_max_s1",
    "mean_dz",
    "peak_rms",
    "prior_peak_rms",
    "critic_r_stable",
    "valley_sep",
    "realized_step_max",
    "ood_disp_ratio",
    "scale_parity_err",
    "post_shock_recovery",
})


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_laws_and_sublaws() -> tuple[list[str], list[str], dict[str, str]]:
    registry = _load_json(LAWS_PATH)
    law_ids: list[str] = []
    sub_law_ids: list[str] = []
    parent_of: dict[str, str] = {}
    for law in registry["laws"]:
        lid = str(law["id"])
        law_ids.append(lid)
        for sub in law.get("sub_laws", []):
            sid = str(sub["id"])
            sub_law_ids.append(sid)
            parent_of[sid] = lid
    return law_ids, sub_law_ids, parent_of


def _task_law_tags(task_id: str) -> set[str]:
    doc_path = TASK_DOCS_DIR / f"{task_id}.json"
    assert doc_path.is_file(), f"Missing task-documentation sidecar for {task_id}"
    doc = _load_json(doc_path)
    laws = doc.get("laws")
    assert isinstance(laws, list) and laws, f"Task {task_id} must declare at least one canonical law tag"
    return {str(tag) for tag in laws}


def _coverage_map(task_ids: list[str], parent_of: dict[str, str]) -> dict[str, list[str]]:
    covered: dict[str, list[str]] = {}
    for tid in task_ids:
        tags = _task_law_tags(tid)
        expanded = set(tags)
        for tag in tags:
            if tag in parent_of:
                expanded.add(parent_of[tag])
        for lid in expanded:
            covered.setdefault(lid, []).append(tid)
    return covered


def test_every_law_and_sublaw_covered_in_view_and_tier1_tier2_required() -> None:
    """Every canonical law/sub-law/domain is covered by capabilities and isolated in T1+T2 (required+stretch/held)."""
    from experiments.forge import capabilities as cap_mod, laws_registry

    law_ids, sub_law_ids, parent_of = _canonical_laws_and_sublaws()
    all_canonical = set(law_ids) | set(sub_law_ids)
    view = _load_json(VIEW_PATH)
    assert view["revision"] == 24

    all_view_tasks: list[str] = []
    t1_t2_required: list[str] = []
    t1_t2_held_or_required: list[str] = []
    t2_required_set: set[str] = set()
    for entry in view["assignments"]:
        tid = str(entry["task"])
        tier_num = int(entry["qualification_tier"])
        role = str(entry["importance"])
        all_view_tasks.append(tid)
        tags = _task_law_tags(tid)
        unknown = tags - all_canonical
        assert not unknown, f"Task {tid} references non-canonical law tag(s): {sorted(unknown)}"
        if tier_num in (1, 2) and role == "required":
            t1_t2_required.append(tid)
        if tier_num in (1, 2) and role in {"required", "stretch", "held"}:
            t1_t2_held_or_required.append(tid)
        if tier_num == 2 and role == "required":
            t2_required_set.add(tid)

    expected_t2_additions = {
        "fl_law1_noisy_atomic_codebook_v2",
        "fl_law41_trust_rare1pct_tanh",
        "fl_law42_swap_deep_critic_16l",
        "fl_law44_two_scale_stationary",
        "fl_law5a_masked_obs_recovery",
        "fl_law5b_intrinsic_subspace_d64",
    }
    assert expected_t2_additions <= t2_required_set

    view_cov = _coverage_map(all_view_tasks, parent_of)
    t12_req_cov = _coverage_map(t1_t2_required, parent_of)
    t12_all_cov = _coverage_map(t1_t2_held_or_required, parent_of)
    # Decoupled stretch sub-laws reside in Tier 2 stretch of discriminator_stability.json.
    tier2_stretch_sublaws = {"law1_highd_rank", "law2_deriv", "law2_gen"}
    # Aligned Laws v4 is a frozen historical v4 diagnostic suite predating Law 2.4 (law2_gen).
    v4_excluded_sublaws = {"law2_gen"}
    v4_view = _load_json(ROOT / "configs/forge/views/aligned-laws-v4.json")
    v4_cov = _coverage_map([str(a["task"]) for a in v4_view["assignments"]], parent_of)

    for lid in law_ids + sub_law_ids:
        assert view_cov.get(lid), f"Canonical law/sub-law {lid!r} has 0 experiments in discriminator_stability.json"
        if lid not in v4_excluded_sublaws:
            assert v4_cov.get(lid), f"Canonical law/sub-law {lid!r} has 0 experiments in aligned-laws-v4.json"
        assert t12_all_cov.get(lid), (
            f"Canonical law/sub-law {lid!r} has 0 experiments in Tier 1 + Tier 2 (required + stretch/held)"
        )
        if lid not in tier2_stretch_sublaws:
            assert t12_req_cov.get(lid), f"Canonical law/sub-law {lid!r} has 0 experiments in Tier 1 + Tier 2 required"

    # Invariant 1: Every canonical law, sub-law, principle, and theory domain is covered by >=1 capability.
    lreg = laws_registry.load_laws(ROOT)
    assert lreg is not None
    law_caps = cap_mod.law_to_capabilities(ROOT, laws_reg=lreg)
    for lid in law_ids + sub_law_ids:
        assert law_caps.get(lid), f"Canonical law/sub-law {lid!r} is not covered by any capability"
    for princ in lreg.get("principles") or ():
        assert princ.get("capabilities"), f"Principle {princ['id']!r} is not covered by any capability"
    for dom in laws_registry.theory_domains(ROOT):
        assert dom.get("capabilities"), f"Theory domain {dom['id']!r} is not covered by any capability"

    # Invariant 2: Tier 1 + Tier 2 (required + stretch/held) isolates ALL 25/25 capabilities at least once.
    all_caps = set(cap_mod.capability_ids(ROOT))
    t12_isolated_caps: set[str] = set()
    for tid in t1_t2_held_or_required:
        doc = _load_json(TASK_DOCS_DIR / f"{tid}.json")
        caps_block = doc.get("capabilities") or {}
        t12_isolated_caps.update(caps_block.get("isolates") or ())
    missing_caps = sorted(all_caps - t12_isolated_caps)
    assert not missing_caps, (
        f"Tier 1 + Tier 2 (required + stretch/held) does not isolate capability(ies): {missing_caps}"
    )


def test_law5_exports_specs_problem_only_thresholds_and_discovery() -> None:
    """Verify api_law5 exports, problem-only thresholds, JSON safety, and discovery registration."""
    assert api_law5.TASKS == (
        "fl_law5a_masked_obs_recovery",
        "fl_law5b_intrinsic_subspace_d64",
    )
    assert api_law5.HOST_DEFINITIONS is api_law5.SPECS
    assert set(api_law5.SPECS) == set(api_law5.TASKS)
    assert set(api_law5.THRESHOLDS) == set(api_law5.TASKS)

    for tid in api_law5.TASKS:
        spec = api_law5.SPECS[tid]
        assert spec["task_id"] == spec["case_id"] == spec["kind"] == tid
        assert spec["law"] in {"law5a", "law5b"}
        assert "learnable" not in spec["prior"]
        assert spec["prior"]["kind"] == "mog" and float(spec["prior"]["sigma"]) > 0.0
        assert spec["prior"]["standardize"] is False
        assert int(spec["observations"]) == 24
        assert int(spec["minimum_stable_checks"]) == 5
        assert spec["sampling_law"] == "public_prior_without_output_noise"
        json.dumps(spec, allow_nan=False)

        rows = api_law5.THRESHOLDS[tid]
        assert rows[0] == ["finite_fraction", "==", 1.0]
        names = [r[0] for r in rows]
        pairs = [(r[0], r[1]) for r in rows]
        assert len(pairs) == len(set(pairs))
        assert not (set(names) & _FORBIDDEN_INTERNAL_THRESHOLD_KEYS)
        for name, op, bound in rows:
            assert isinstance(name, str) and name and not name.startswith("diag_")
            assert op in {"<=", ">=", "=="}
            assert isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(float(bound))

    cases = api_law5.list_cases()
    assert [c["id"] for c in cases] == list(api_law5.TASKS)
    for case in cases:
        api_contract.validate_case(case)
        assert case["protocol_seed"] == 0

    discovered = api_contract.discover()
    assert len(discovered) == 241
    assert set(api_law5.TASKS) <= set(discovered)


def test_law5_oracle_and_destructive_controls_and_fail_closed_nan() -> None:
    """All Law 5 oracle PASS and destructive FAIL controls must match expectations without global RNG mutation."""
    rng_before = torch.get_rng_state().clone()
    t0 = time.monotonic()
    controls = api_law5.oracle_controls()
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"api_law5.oracle_controls() took too long: {elapsed:.2f}s"
    assert torch.equal(rng_before, torch.get_rng_state())

    for prefix in ("fl_law5a_", "fl_law5b_"):
        sub = {k: v for k, v in controls.items() if k.startswith(prefix)}
        assert sum(1 for v in sub.values() if v["expected_pass"]) >= 1
        assert sum(1 for v in sub.values() if not v["expected_pass"]) >= 3

    for name, ctrl in controls.items():
        assert ctrl["passed"] is ctrl["expected_pass"], f"Control {name} mismatch: {ctrl}"
        assert math.isfinite(ctrl["min_margin"])
        if ctrl["expected_pass"]:
            assert ctrl["min_margin"] >= 0.0 and ctrl["failed_bounds"] == []
        else:
            assert ctrl["min_margin"] < 0.0 and len(ctrl["failed_bounds"]) >= 1

    bad = {
        "finite_fraction": 1.0,
        "modes": 4,
        "hq": 1.0,
        "mass_tv": None,
        "off_plane_rms": float("nan"),
        "var_ratio_err": float("inf"),
    }
    obs = api_law5._finalize_observation("fl_law5a_masked_obs_recovery", bad, [])
    assert obs["passed"] is False
    assert obs["margins"]["mass_tv"] == -10.0
    assert obs["margins"]["off_plane_rms"] == -10.0
    assert obs["margins"]["var_ratio_err"] == -10.0
    assert obs["metrics"]["mass_tv"] > 0.14
    assert obs["metrics"]["off_plane_rms"] > 0.08
    assert obs["metrics"]["var_ratio_err"] > 0.25
    json.dumps(obs["metrics"], allow_nan=False)


def _fixture_models(fixture):
    trainer = getattr(fixture, "trainer", None)
    if trainer is not None:
        return trainer.G, trainer.D, trainer.prior
    return fixture.G, fixture.D, fixture.prior


@pytest.mark.parametrize("task_id", api_law5.TASKS)
def test_law5_checkpoint_continuation_observe_purity_and_recipes(task_id: str) -> None:
    """Verify exact checkpoint continuation, observe() purity, fail-closed recipe mismatch, and multi-recipe runs."""
    fix_a = api_law5.build_case(task_id, device="cpu", seed=0, recipe_name="unified_v15", max_steps=4)
    assert isinstance(fix_a.recipe, Recipe)
    rng_before = torch.get_rng_state().clone()
    digest_before = state_digest(fix_a.state_dict())
    obs0 = api_contract.validate_observation(fix_a.observe(n=64, seed=10000))
    assert obs0["metrics"]["finite_fraction"] == 1.0
    assert torch.equal(rng_before, torch.get_rng_state())
    assert state_digest(fix_a.state_dict()) == digest_before

    for _ in range(2):
        fix_a.step()
    saved = fix_a.state_dict()
    fix_b = api_law5.build_case(task_id, device="cpu", seed=0, recipe_name="unified_v15", max_steps=4)
    fix_b.load_state_dict(saved)
    for _ in range(2):
        fix_a.step()
        fix_b.step()

    ga, da, pa = _fixture_models(fix_a)
    gb, db, pb = _fixture_models(fix_b)
    for p1, p2 in zip(ga.parameters(), gb.parameters()):
        assert torch.equal(p1, p2)
    for p1, p2 in zip(da.parameters(), db.parameters()):
        assert torch.equal(p1, p2)
    assert torch.equal(unwrap_prior(pa).z, unwrap_prior(pb).z)
    assert fix_a.batch_sequence_sha256 == fix_b.batch_sequence_sha256
    assert fix_a.observe(n=64, seed=10000)["metrics"] == fix_b.observe(n=64, seed=10000)["metrics"]

    fix_other = api_law5.build_case(task_id, device="cpu", seed=0, recipe_name="minimal", max_steps=4)
    with pytest.raises(ValueError, match="recipe"):
        fix_other.load_state_dict(saved)

    for recipe_name in ("minimal", "bispf", "axiom"):
        fx = api_law5.build_case(task_id, device="cpu", seed=0, recipe_name=recipe_name, max_steps=2)
        fx.step()
        obs = api_contract.validate_observation(fx.observe(n=64, seed=10000))
        assert obs["metrics"]["finite_fraction"] == 1.0


@pytest.mark.parametrize("task_id", api_law5.TASKS)
def test_law5_forge_preflight_5step_run_and_fail_closed_grading(task_id: str, tmp_path: Path) -> None:
    """Verify Forge preflight, 5-step CPU run_task, GIF/RNG guards, and fail-closed grading semantics."""
    full_task = _load_json(TASKS_DIR / f"{task_id}.json")
    assert law5_adapter.validate_task(full_task, root=ROOT)["kind"] == task_id

    v15_cand = load_idea(ROOT, "unified-v15")
    axiom_cand = load_idea(ROOT, "axiom-v6")
    minimal_cand = {"recipe_preset": "minimal", "claim_contract": {"sampling_law": "task_declared"}}
    bispf_cand = {"recipe_preset": "bispf", "claim_contract": {"sampling_law": "task_declared"}}
    for cand in (v15_cand, axiom_cand, minimal_cand, bispf_cand):
        assert adapters.adapter_preflight(full_task, cand, root=ROOT) == []

    prefix_task = deepcopy(full_task)
    prefix_task["id"] = f"{task_id}-software-prefix"
    prefix_task["execution"]["steps"] = 5
    prefix_task["execution"]["host_definition"]["steps"] = 5
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 64

    request = {
        "candidate": v15_cand,
        "protocol": {"seed": 0},
        "tasks": {prefix_task["id"]: prefix_task},
    }
    job = {"task_id": prefix_task["id"]}
    out_dir = tmp_path / f"forge_{task_id}"
    receipt = adapters.run_task(request, job, out_dir, device="cpu")
    ev = receipt["evidence"]
    guards = ev["guards"]
    assert guards["all_finite"] is True
    assert guards["optimizer_updates"] == {"generator": 5, "discriminator": 5, "prior": 5}
    assert guards["hooks_exercised"] is True
    assert guards["unintended_rng_deviations"] == 0
    assert receipt["scope"] == "integration_demo_only"
    gif_info = ev["actual_training_gif"]
    gif_path = Path(gif_info["path"])
    assert gif_path.is_file() and file_hash(gif_path) == gif_info["sha256"]
    assert gif_info["frames"] == 2

    # Prefix receipt must fail closed as INCOMPLETE when graded against the full-budget task.
    prefix_grade = views.grade_result(full_task, receipt)
    assert prefix_grade["status"] == "INCOMPLETE"

    # Synthetic full-budget grading checks: PASS, FAIL, missing contract, tampered contract, missing GIF.
    steps = int(full_task["execution"]["steps"])
    count = int(full_task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    pass_metrics = (
        {"finite_fraction": 1.0, "modes": 4, "hq": 0.95, "mass_tv": 0.03, "off_plane_rms": 0.02, "var_ratio_err": 0.02}
        if task_id == "fl_law5a_masked_obs_recovery"
        else {
            "finite_fraction": 1.0,
            "modes": 4,
            "intrinsic_hq": 0.95,
            "mass_tv": 0.03,
            "intrinsic_sw1": 0.04,
            "nuisance_rms_ratio": 1.0,
        }
    )
    synthetic = deepcopy(receipt)
    synthetic["scope"] = "ordinary_full_task"
    synthetic["declared_task_updates"] = steps
    synthetic["execution_limit"] = steps
    synthetic["evidence"]["observations"] = [{"step": s, **pass_metrics} for s in expected_steps]
    synthetic["evidence"]["live"] = dict(synthetic["evidence"]["observations"][-1])
    synthetic["evidence"]["guards"]["optimizer_updates"] = {"generator": steps, "discriminator": steps, "prior": steps}
    assert views.grade_result(full_task, synthetic)["status"] == "PASS"

    fail_res = deepcopy(synthetic)
    fail_res["evidence"]["observations"][-1]["modes"] = 2
    fail_res["evidence"]["live"]["modes"] = 2
    assert views.grade_result(full_task, fail_res)["status"] == "FAIL"

    missing_contract = deepcopy(synthetic)
    missing_contract["evidence"].pop("law5_contract")
    assert views.grade_result(full_task, missing_contract)["status"] == "INCOMPLETE"

    tampered = deepcopy(synthetic)
    tampered["evidence"]["law5_contract"]["prior_sigma"] = 9.99
    assert views.grade_result(full_task, tampered)["status"] == "INVALID"

    missing_gif = deepcopy(synthetic)
    missing_gif["evidence"].pop("actual_training_gif")
    assert views.grade_result(full_task, missing_gif)["status"] == "INCOMPLETE"


@pytest.mark.parametrize("task_id", api_law5.TASKS)
def test_law5_api_run_8step_gif_and_receipt(task_id: str, tmp_path: Path) -> None:
    """Verify 8-step api_run exports receipt.json + 5-frame goal.gif with matching SHA-256 and short-run FAIL."""
    out_dir = tmp_path / "api_run_out"
    rc = api_run.main([
        "--case",
        task_id,
        "--steps",
        "8",
        "--eval-samples",
        "64",
        "--frames",
        "5",
        "--device",
        "cpu",
        "--output",
        str(out_dir),
    ])
    assert rc == 1
    case_dir = out_dir / task_id
    receipt = _load_json(case_dir / "receipt.json")
    assert receipt["verdict"] == "FAIL"
    assert receipt["default_protocol_complete"] is False
    assert receipt["completed_updates"] == 8
    assert receipt["source_unchanged"] is True

    gif_path = case_dir / "goal.gif"
    assert gif_path.is_file()
    assert receipt["artifacts"]["goal.gif"]["sha256"] == file_hash(gif_path)
    with Image.open(gif_path) as gif:
        assert gif.n_frames == 5
    assert receipt["gif_frames"] == 5
