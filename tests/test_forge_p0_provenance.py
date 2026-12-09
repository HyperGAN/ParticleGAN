"""Regression tests for Stage 1 P0 provenance, min_margin, suffix grading, and Four Laws audit fixes."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest
import torch

from benchmarks.toy_audit import api_four_laws_123 as fl123
from benchmarks.toy_audit import api_four_laws_4 as fl4
from benchmarks.toy_audit import api_law5 as fl5
from experiments.forge import adapters, four_laws, views
from experiments.forge.api import CapabilityError
from experiments.forge.experiment_docs import (
    LAWS_HUB_REL,
    _load_aligned_laws_v4_readouts,
    _load_four_laws_readouts,
    build_experiment_catalog,
    render_experiment_page,
    render_laws_hub,
    validate_four_laws_row_coherence,
)
from experiments.forge.mechanisms import mechanism_blockers
from experiments.forge.planning import load_idea
from experiments.forge.priors import RECIPE_PRIOR_CONTRACT
from experiments.forge.sampling import executed_receipt

ROOT = Path(__file__).resolve().parents[1]


def _write_receipt(
    root: Path,
    filename: str,
    *,
    candidate_id: str,
    candidate_revision: str,
    task_id: str,
    status: str,
    min_margin: float,
    joules_total: float,
    recorded_at: str | None = None,
    view_revision: int | None = None,
    source_origin_commit: str | None = None,
    evaluator_summary: dict | None = None,
    gpu_name: str = "NVIDIA L4",
) -> Path:
    receipts_dir = root / "reports/forge/technique-receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    doc: dict = {
        "schema_version": 1,
        "candidate_id": candidate_id,
        "candidate_revision": candidate_revision,
        "campaign_id": f"colab-catchup-{candidate_id}-l4-test",
        "provenance": {
            **({"source_origin_commit": source_origin_commit} if source_origin_commit else {}),
        },
        "task_results": [
            {
                "task_id": task_id,
                "status": status,
                "gate_status": status,
                "metrics": {"min_margin": min_margin},
                "evaluator_summary": evaluator_summary or {
                    "minimum_stable_checks": 5,
                    "passed": status == "PASS",
                    "terminal_passed": 5 if status == "PASS" else 0,
                },
                "cost": {
                    "energy": {
                        "gpu_name": gpu_name,
                        "joules_total": joules_total,
                        **({"joules_to_sustained_pass": joules_total * 0.5} if status == "PASS" else {}),
                    }
                },
            }
        ],
    }
    if recorded_at is not None:
        doc["recorded_at"] = recorded_at
    if view_revision is not None:
        doc["view_revision"] = view_revision
    path = receipts_dir / filename
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


def test_four_laws_readouts_never_mix_by_random_uuid_and_enforce_coherence(tmp_path: Path) -> None:
    """Newer revision must always beat a stale revision with a higher lexicographic UUID,
    and overlapping partial re-runs must never silently stitch stale probes into the new row."""
    # Stale rev-21 has lexicographically HIGHER random UUID ("ffff...") and 2 probes.
    _write_receipt(
        tmp_path,
        "ffffffffffffffffffffffffffffff01.json",
        candidate_id="axiom-v6",
        candidate_revision="rev21_stale_hash",
        task_id="fl_law1_highd_rank_d32_v2",
        status="FAIL",
        min_margin=-0.09,
        joules_total=5100.0,
        recorded_at="2026-11-28T13:06:07Z",
        view_revision=21,
    )
    _write_receipt(
        tmp_path,
        "ffffffffffffffffffffffffffffff02.json",
        candidate_id="axiom-v6",
        candidate_revision="rev21_stale_hash",
        task_id="fl_law2_pure_adversarial_codim1",
        status="PASS",
        min_margin=0.12,
        joules_total=3200.0,
        recorded_at="2026-11-28T13:06:07Z",
        view_revision=21,
    )
    # Newer rev-22 has lexicographically LOWER random UUID ("0000...") and re-runs 1 probe.
    _write_receipt(
        tmp_path,
        "00000000000000000000000000000001.json",
        candidate_id="axiom-v6",
        candidate_revision="rev22_newer_hash",
        task_id="fl_law1_highd_rank_d32_v2",
        status="PASS",
        min_margin=0.26,
        joules_total=4460.0,
        recorded_at="2026-11-29T14:21:50Z",
        view_revision=22,
    )

    # Strictly disjoint legacy backfill across 2 revisions (zero task overlap).
    _write_receipt(
        tmp_path,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa01.json",
        candidate_id="legacy-v1",
        candidate_revision="legacy_rev_a",
        task_id="fl_law1_aniso_unequal_modes",
        status="FAIL",
        min_margin=-1.08,
        joules_total=3100.0,
        recorded_at="2026-11-24T21:23:14Z",
    )
    _write_receipt(
        tmp_path,
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbb02.json",
        candidate_id="legacy-v1",
        candidate_revision="legacy_rev_b",
        task_id="fl_law2_pure_adversarial_codim1",
        status="FAIL",
        min_margin=0.0,  # Legacy pre-fix receipt: final check passed, earlier suffix failed!
        joules_total=2900.0,
        recorded_at="2026-11-25T18:28:41Z",
        evaluator_summary={"minimum_stable_checks": 5, "passed": False, "terminal_passed": 4},
    )

    readouts = _load_four_laws_readouts(tmp_path)

    # 1. Newer rev-22 beats stale rev-21 despite smaller UUID filename.
    rank32_ax = [r for r in readouts["fl_law1_highd_rank_d32_v2"] if r["candidate_id"] == "axiom-v6"]
    assert len(rank32_ax) == 1
    assert rank32_ax[0]["candidate_revision"] == "rev22_newer_hash"
    assert rank32_ax[0]["status"] == "PASS"
    assert rank32_ax[0]["min_margin"] == pytest.approx(0.26)
    assert rank32_ax[0]["cohort_kind"] == "single_revision"

    # 2. Stale rev-21's un-rerun probe MUST NOT be silently stitched into rev-22's row!
    codim_ax = [r for r in readouts.get("fl_law2_pure_adversarial_codim1", []) if r["candidate_id"] == "axiom-v6"]
    assert codim_ax == []

    # 3. Disjoint legacy backfill is preserved ONLY with explicit disjoint_multi_revision tag,
    #    and legacy FAIL +0.00 is suppressed to suffix_only_legacy_fail (effective min_margin=None).
    leg_a = [r for r in readouts["fl_law1_aniso_unequal_modes"] if r["candidate_id"] == "legacy-v1"][0]
    leg_b = [r for r in readouts["fl_law2_pure_adversarial_codim1"] if r["candidate_id"] == "legacy-v1"][0]
    assert leg_a["cohort_kind"] == "disjoint_multi_revision"
    assert leg_b["cohort_kind"] == "disjoint_multi_revision"
    assert leg_b["min_margin"] is None
    assert leg_b["suffix_only_legacy_fail"] is True
    assert leg_b["terminal_passed"] == 4 and leg_b["minimum_stable_checks"] == 5

    # 4. Fail-closed coherence validator rejects silent revision mixing and FAIL +0.00.
    with pytest.raises(ValueError, match="silently mixes"):
        validate_four_laws_row_coherence(
            {
                "bad-cand": {
                    "fl_law1_highd_rank_d32_v2": {
                        "task_id": "fl_law1_highd_rank_d32_v2",
                        "candidate_revision": "rev_old",
                        "cohort_kind": "single_revision",
                        "status": "FAIL",
                        "min_margin": -0.5,
                    },
                    "fl_law2_pure_adversarial_codim1": {
                        "task_id": "fl_law2_pure_adversarial_codim1",
                        "candidate_revision": "rev_new",
                        "cohort_kind": "single_revision",
                        "status": "PASS",
                        "min_margin": 0.2,
                    },
                }
            },
            ["fl_law1_highd_rank_d32_v2", "fl_law2_pure_adversarial_codim1"],
        )

    with pytest.raises(ValueError, match="non-negative min_margin"):
        validate_four_laws_row_coherence(
            {
                "bad-margin": {
                    "fl_law2_pure_adversarial_codim1": {
                        "task_id": "fl_law2_pure_adversarial_codim1",
                        "candidate_revision": "rev_x",
                        "cohort_kind": "single_revision",
                        "status": "FAIL",
                        "min_margin": 0.0,
                    }
                }
            },
            ["fl_law2_pure_adversarial_codim1"],
        )


def test_real_repo_laws_hub_shows_pure_rev22_cohorts_and_zero_fail_plus_zero() -> None:
    """Verify regenerated LAWS_HUB.md shows pure coherent L4 cohorts for axiom-v6, unified-v15, and unified-v17 with zero FAIL +0.00."""
    catalog = build_experiment_catalog(ROOT)
    exps = catalog["experiments"]
    probes_v2 = sorted(
        tid
        for tid, e in exps.items()
        if e.get("four_laws_adherence_v2") and e["four_laws_adherence_v2"].get("role") == "four_laws_probe"
    )
    assert len(probes_v2) == 10

    def _l4_row(cid: str) -> dict[str, dict]:
        out = {}
        for pid in probes_v2:
            for dr in exps[pid]["four_laws_readouts"]:
                if dr.get("candidate_id") == cid and dr.get("gpu_name") == "NVIDIA L4":
                    out[pid] = dr
        return out

    ax = _l4_row("axiom-v6")
    assert len(ax) == 10
    assert {dr["candidate_revision"] for dr in ax.values()} == {
        "c8eb538f66cef5e0152d87dc43101e4a9c720dc4d8fc29f4864cf1c2f57c76ca"
    }
    assert sum(1 for dr in ax.values() if dr["status"] == "PASS") == 6
    assert ax["fl_law1_highd_rank_d32_v2"]["status"] == "PASS"
    assert ax["fl_law42_deep_resbn_and_conv1x1_v2"]["status"] == "FAIL"
    assert ax["fl_law42_deep_resbn_and_conv1x1_v2"]["min_margin"] < -100.0
    assert sum(dr["joules_total"] for dr in ax.values()) / 1000.0 == pytest.approx(50.80, abs=0.05)

    u15 = _l4_row("unified-v15")
    assert len(u15) == 10
    assert {dr["candidate_revision"] for dr in u15.values()} == {
        "f71b71c6e90e1b856b0f8eb40e798f93a5114d031d0e9685be66cc9bb98db86b"
    }
    assert sum(1 for dr in u15.values() if dr["status"] == "PASS") == 8
    assert sum(dr["joules_total"] for dr in u15.values()) / 1000.0 == pytest.approx(46.99, abs=0.05)

    u17 = _l4_row("unified-v17")
    assert len(u17) == 10
    assert {dr["candidate_revision"] for dr in u17.values()} == {
        "db4612e6658bf73dcfa05f02c55dca6fe54236a820766237ca43ce8bcc2b831d"
    }
    assert sum(1 for dr in u17.values() if dr["status"] == "PASS") == 10
    assert sum(dr["joules_total"] for dr in u17.values()) / 1000.0 == pytest.approx(45.85, abs=0.05)

    u18 = _l4_row("unified-v18")
    assert len(u18) == 10
    assert {dr["candidate_revision"] for dr in u18.values()} == {
        "ca4944add547f8d3eda222ecedef97f39c929aaa13a4a7df6b6bbd6f1351c7cc"
    }
    assert sum(1 for dr in u18.values() if dr["status"] == "PASS") == 10
    assert sum(dr["joules_total"] for dr in u18.values()) / 1000.0 == pytest.approx(71.61, abs=0.05)

    hub = render_laws_hub(ROOT, catalog)
    assert "FAIL `+0.00`" not in hub
    assert "`c8eb538f` (`1d6bdf8e`)" in hub
    assert "`f71b71c6` (`87a3d9c7`)" in hub
    assert "`db4612e6` (`63ffef5d`)" in hub
    assert "`ca4944ad` (`ff1aacf4`)" in hub
    assert "50.80 kJ" in hub
    assert "46.99 kJ" in hub
    assert "45.85 kJ" in hub
    assert "71.61 kJ" in hub
    assert "-199.14" in hub
    committed_hub = (ROOT / LAWS_HUB_REL).read_text(encoding="utf-8")
    assert committed_hub == hub


def test_equality_guards_exclude_zero_clamping_on_pass_and_fail_negative() -> None:
    """Passing equality/unit-ceiling guards must NOT clamp min_margin to 0.0,
    while failing equality guards MUST still fail with strictly negative min_margin."""
    # 1. api_four_laws_123 (equality + unit-ceiling mode_recall/mode_coverage)
    obs_aniso_pass = fl123._finalize_score(
        "fl_law1_aniso_unequal_modes",
        {
            "finite_fraction": 1.0,
            "mode_recall": 1.0,
            "precision": 0.99,
            "mass_tv": 0.02,
            "min_cov_eig_ratio": 0.70,
            "max_cov_eig_ratio": 1.30,
        },
        [],
    )
    assert obs_aniso_pass["passed"] is True
    assert obs_aniso_pass["min_margin"] > 0.1
    assert obs_aniso_pass["metrics"]["min_margin"] == obs_aniso_pass["min_margin"]

    obs_aniso_eq_fail = fl123._finalize_score(
        "fl_law1_aniso_unequal_modes",
        {
            "finite_fraction": 0.9,
            "mode_recall": 1.0,
            "precision": 0.99,
            "mass_tv": 0.02,
            "min_cov_eig_ratio": 0.70,
            "max_cov_eig_ratio": 1.30,
        },
        [],
    )
    assert obs_aniso_eq_fail["passed"] is False
    assert obs_aniso_eq_fail["min_margin"] < 0.0

    # 2. api_four_laws_4 (finite_fraction == 1.0, modes == 5)
    obs_l41_pass = fl4._finalize_observation(
        "fl_law41_trust_rare1pct_tanh",
        {
            "finite_fraction": 1.0,
            "modes": 5,
            "rare_mode_recall": 0.90,
            "precision": 0.98,
            "mass_tv": 0.02,
        },
        [],
    )
    assert obs_l41_pass["passed"] is True
    assert obs_l41_pass["min_margin"] > 0.1
    assert obs_l41_pass["metrics"]["min_margin"] == obs_l41_pass["min_margin"]

    obs_l41_eq_fail = fl4._finalize_observation(
        "fl_law41_trust_rare1pct_tanh",
        {
            "finite_fraction": 1.0,
            "modes": 4,
            "rare_mode_recall": 0.90,
            "precision": 0.98,
            "mass_tv": 0.02,
        },
        [],
    )
    assert obs_l41_eq_fail["passed"] is False
    assert obs_l41_eq_fail["min_margin"] < 0.0

    # 3. api_law5 emits continuous min_margin in metrics too
    g = torch.Generator(device="cpu").manual_seed(123)
    obs_5a = fl5.score_fl_law5a_masked_obs_recovery(fl5.sample_law5a_complete(1024, g))
    obs_5b = fl5.score_fl_law5b_intrinsic_subspace_d64(fl5.sample_law5b_target(1024, g))
    for obs in (obs_5a, obs_5b):
        assert obs["passed"] is True
        assert obs["min_margin"] > 0.0
        assert "min_margin" in obs["metrics"]
        assert obs["metrics"]["min_margin"] == pytest.approx(obs["min_margin"])

    obs_5a_eq_fail = fl5._finalize_observation(
        "fl_law5a_masked_obs_recovery",
        {
            "finite_fraction": 1.0,
            "modes": 3,
            "hq": 0.99,
            "mass_tv": 0.01,
            "off_plane_rms": 0.01,
            "var_ratio_err": 0.01,
        },
        [],
    )
    assert obs_5a_eq_fail["passed"] is False
    assert obs_5a_eq_fail["min_margin"] < 0.0
    assert obs_5a_eq_fail["metrics"]["min_margin"] < 0.0


def test_stretch_thresholds_terminal_suffix_failure_reports_negative_min_margin() -> None:
    """When check 1 of the 5-check terminal suffix fails and check 5 passes,
    views.grade_result must report FAIL with strictly negative min_margin (never FAIL +0.00)."""
    tasks = views.load_tasks(ROOT)
    task = deepcopy(tasks["fl_law42_deep_resbn_and_conv1x1_v2"])
    steps = int(task["execution"]["steps"])
    obs_count = int(task["evaluation"]["observations"])
    ckpts = sorted({math.ceil(i * steps / obs_count) for i in range(1, obs_count + 1)})

    pass_pt = {
        "finite_fraction": 1.0,
        "sw1": 0.03,
        "var_ratio_err": 0.05,
        "conv1x1_sw1": 0.032,
        "conv1x1_sw1_abs_diff": 0.002,
    }
    fail_pt = {**pass_pt, "var_ratio_err": 0.50}  # margin = (0.25 - 0.50) / 0.25 = -1.0

    # Check 1 of the 5-check suffix (index -5) fails; final 4 checks (incl. live) pass cleanly.
    obs_list = [{"step": s, **(fail_pt if idx == len(ckpts) - 5 else pass_pt)} for idx, s in enumerate(ckpts)]
    evidence = {
        **executed_receipt(task["evaluation"]["sampling_law"], eval_output_noise="clean"),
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
        "four_laws_contract": four_laws._contract_payload(
            "fl_law42_deep_resbn_and_conv1x1_v2", task["execution"]["host_definition"]
        ),
        "actual_training_gif": {"sha256": "0" * 64, "frames": obs_count},
        "guards": {
            "all_finite": True,
            "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
            "hooks_exercised": True,
            "mechanism_audit": {
                "schema_version": 1,
                "mechanisms": {
                    name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
                    for name in ("critic_penalty", "critic_anchor", "critic_guard", "a2", "direct_particle_gain")
                },
            },
            "unintended_rng_deviations": 0,
        },
        "observations": obs_list,
        "live": dict(obs_list[-1]),
    }

    verdict = views.grade_result(task, {"gate_status": "PASS", "evidence": evidence})
    assert verdict["status"] == "FAIL"
    assert verdict["evaluator_result"]["terminal_passed"] == 4
    assert verdict["evaluator_result"]["final_min_margin"] > 0.0
    assert verdict["evaluator_result"]["suffix_min_margin"] == pytest.approx(-1.0)
    assert verdict["metrics"]["min_margin"] == pytest.approx(-1.0)
    assert verdict["metrics"]["min_margin"] < 0.0

    # When all 5 terminal checks pass, min_margin reflects positive continuous headroom (> 0.0).
    pass_ev = deepcopy(evidence)
    pass_ev["observations"] = [{"step": s, **pass_pt} for s in ckpts]
    pass_ev["live"] = dict(pass_ev["observations"][-1])
    pass_verdict = views.grade_result(task, {"gate_status": "PASS", "evidence": pass_ev})
    assert pass_verdict["status"] == "PASS"
    assert pass_verdict["metrics"]["min_margin"] > 0.5
    assert pass_verdict["evaluator_result"]["suffix_min_margin"] == pass_verdict["metrics"]["min_margin"]


def test_four_laws_context_validates_mog_prior_sigma_and_standardize(monkeypatch: pytest.MonkeyPatch) -> None:
    """four_laws_context must fail closed if a MoG task resolves with mismatched sigma or standardize."""
    tasks = views.load_tasks(ROOT)
    task = deepcopy(tasks["fl_law1_aniso_unequal_modes"])
    cand = load_idea(ROOT, "unified-v15")

    ok_ctx = four_laws.four_laws_context({"candidate": cand, "protocol": {"seed": 0}}, task, "cpu", root=ROOT)
    assert ok_ctx.prior_config["kind"] == "mog"
    assert ok_ctx.prior_config["sigma"] == pytest.approx(0.05)

    orig_ctx_fn = four_laws.task_formulation_context

    for bad_patch, match in (
        ({"sigma": 0.0}, "MoG prior sigma"),
        ({"sigma": 0.5}, "MoG prior sigma"),
        ({"sigma": float("nan")}, "MoG prior sigma"),
        ({"standardize": True}, "MoG prior standardize"),
    ):
        def _tampered_ctx(*args, _patch=bad_patch, **kwargs):
            ctx = orig_ctx_fn(*args, **kwargs)
            ctx.prior_config = {**ctx.prior_config, **_patch}
            return ctx

        monkeypatch.setattr(four_laws, "task_formulation_context", _tampered_ctx)
        with pytest.raises(CapabilityError, match=match):
            four_laws.four_laws_context({"candidate": cand, "protocol": {"seed": 0}}, task, "cpu", root=ROOT)


@pytest.mark.parametrize(
    ("task_id", "aux_name"),
    (
        ("fl_law42_deep_resbn_and_conv1x1_v2", "conv1x1"),
        ("fl_law44_two_scale_stationary", "high_scale"),
    ),
)
def test_four_laws_audits_paired_aux_trainers_and_views_enforces_guards(
    task_id: str,
    aux_name: str,
    tmp_path: Path,
) -> None:
    """Paired aux_trainers must be audited via _audited_step, MechanismAudit, guards, and views.grade_result."""
    tasks = views.load_tasks(ROOT)
    full_task = deepcopy(tasks[task_id])
    prefix_task = deepcopy(full_task)
    prefix_task["id"] = f"{task_id}-software-prefix"
    prefix_task["execution"]["steps"] = 4
    prefix_task["execution"]["host_definition"]["steps"] = 4
    prefix_task["evaluation"]["observations"] = 2
    prefix_task["evaluation"]["eval_samples"] = 64

    cand = load_idea(ROOT, "unified-v14")
    request = {
        "candidate": cand,
        "protocol": {"seed": 0},
        "tasks": {prefix_task["id"]: prefix_task},
    }
    receipt = adapters.run_task(request, {"task_id": prefix_task["id"]}, tmp_path / task_id, device="cpu")
    ev = receipt["evidence"]
    guards = ev["guards"]
    assert guards["all_finite"] is True
    assert guards["hooks_exercised"] is True
    assert guards["unintended_rng_deviations"] == 0
    assert aux_name in guards.get("aux_trainers", {})
    assert aux_name in ev.get("aux_initial_parameters", {})

    aux_guard = guards["aux_trainers"][aux_name]
    assert aux_guard["completed_steps"] == 4
    assert aux_guard["optimizer_updates"] == {"generator": 4, "discriminator": 4, "prior": 4}
    assert aux_guard["hooks_exercised"] is True
    assert mechanism_blockers(aux_guard["mechanism_audit"]) == []

    # Build a synthetic full-budget receipt to verify views.grade_result enforces aux_trainers guards.
    steps = int(full_task["execution"]["steps"])
    obs_count = int(full_task["evaluation"]["observations"])
    ckpts = sorted({math.ceil(i * steps / obs_count) for i in range(1, obs_count + 1)})
    pass_pt = {
        name: (bound if op == "==" else (bound + 0.05 if op == ">=" else bound * 0.5))
        for name, op, bound in full_task["evaluation"]["thresholds"]
    }
    synth = deepcopy(receipt)
    synth["scope"] = "ordinary_full_task"
    synth["declared_task_updates"] = steps
    synth["execution_limit"] = steps
    synth["evidence"]["observations"] = [{"step": s, **pass_pt} for s in ckpts]
    synth["evidence"]["live"] = dict(synth["evidence"]["observations"][-1])
    synth["evidence"]["guards"]["optimizer_updates"] = {"generator": steps, "discriminator": steps, "prior": steps}
    synth["evidence"]["guards"]["aux_trainers"][aux_name]["completed_steps"] = steps
    synth["evidence"]["guards"]["aux_trainers"][aux_name]["optimizer_updates"] = {
        "generator": steps,
        "discriminator": steps,
        "prior": steps,
    }
    assert views.grade_result(full_task, synth)["status"] == "PASS"

    tampered_hooks = deepcopy(synth)
    tampered_hooks["evidence"]["guards"]["aux_trainers"][aux_name]["hooks_exercised"] = False
    assert views.grade_result(full_task, tampered_hooks)["status"] == "BLOCKED"

    tampered_updates = deepcopy(synth)
    tampered_updates["evidence"]["guards"]["aux_trainers"][aux_name]["optimizer_updates"]["generator"] = 0
    assert views.grade_result(full_task, tampered_updates)["status"] == "FAIL"


def test_aligned_laws_v4_readouts_surface_in_laws_hub_without_altering_v1_v2_rows(tmp_path: Path) -> None:
    """Official Forge aligned-laws-v4 readouts/receipts render in their own LAWS_HUB section
    and experiment-page table without altering any historical four-laws-adherence-v1/v2 rows."""
    # Seed minimal workspace with laws, views, family registry, and two aligned-laws-v4 probes
    # (one overlapping with four-laws-adherence-v2, one v4-exclusive).
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs/four-laws.md").write_text(
        "# Laws\n\n## Law 1 — Representational & Chart Economy\n\n## Law 2 — Potential Force & Dissipation Geometry\n",
        encoding="utf-8",
    )
    for rel in (
        "configs/forge/laws.json",
        "configs/forge/trainer-families.json",
        "configs/forge/views/aligned-laws-v4.json",
        "configs/forge/views/four-laws-adherence-v2.json",
        "configs/forge/tasks/fl_law1_aniso_unequal_modes.json",
        "configs/forge/tasks/fl_law2_deriv_smooth_vit.json",
        "configs/forge/task-documentation/fl_law1_aniso_unequal_modes.json",
        "configs/forge/task-documentation/fl_law2_deriv_smooth_vit.json",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())

    # 1. Historical four-laws-adherence-v2 receipt for axiom-v6 on NVIDIA L4 (must stay untouched!).
    _write_receipt(
        tmp_path,
        "11111111111111111111111111111111.json",
        candidate_id="axiom-v6",
        candidate_revision="legacy_v2_l4_rev",
        task_id="fl_law1_aniso_unequal_modes",
        status="FAIL",
        min_margin=-0.59,
        joules_total=4500.0,
        recorded_at="2026-11-29T10:00:00Z",
        view_revision=2,
        gpu_name="NVIDIA L4",
    )

    # 2. Official Forge aligned-laws-v4 readout JSON for axiom-v6 on NVIDIA RTX A6000.
    records_dir = tmp_path / "reports/forge/records"
    records_dir.mkdir(parents=True, exist_ok=True)
    al4_readout = {
        "schema_version": 1,
        "record_type": "readout",
        "candidate_id": "axiom-v6",
        "candidate_revision": "al4_rtx_rev_aaa",
        "study_id": "axiom-v6-aligned-laws-v4-rtx-study",
        "recorded_at": "2026-12-01T01:00:00Z",
        "study": {
            "id": "axiom-v6-aligned-laws-v4-rtx-study",
            "scope": {
                "view": "aligned-laws-v4",
                "through_tier": 1,
                "execution_backend": "cuda",
                "cuda_model": "NVIDIA RTX A6000",
            },
        },
        "task_results": [
            {
                "task_id": "fl_law1_aniso_unequal_modes",
                "gate_status": "FAIL",
                "metrics": {"min_margin": -0.32},
                "evaluator_summary": {"minimum_stable_checks": 5, "passed": False, "terminal_passed": 0},
                "cost": {"energy": {"gpu_name": "NVIDIA RTX A6000", "joules_total": 8840.0}},
            },
            {
                "task_id": "fl_law2_deriv_smooth_vit",
                "gate_status": "PASS",
                "metrics": {"min_margin": 0.21},
                "evaluator_summary": {"minimum_stable_checks": 5, "passed": True, "terminal_passed": 5},
                "cost": {
                    "energy": {
                        "gpu_name": "NVIDIA RTX A6000",
                        "joules_total": 3100.0,
                        "joules_to_sustained_pass": 1800.0,
                    }
                },
            },
        ],
    }
    (records_dir / "readout-al4axiomv6.json").write_text(json.dumps(al4_readout, indent=2), encoding="utf-8")

    # 3. Official Forge aligned-laws-v4 technique-receipt for wfr-core on NVIDIA RTX A6000.
    wfr_rec = {
        "schema_version": 1,
        "candidate_id": "wfr-core",
        "candidate_revision": "al4_rtx_rev_wfr",
        "campaign_id": "wfr-core-aligned-laws-v4-rtx-study",
        "recorded_at": "2026-12-01T02:00:00Z",
        "task_results": [
            {
                "task_id": "fl_law2_deriv_smooth_vit",
                "status": "PASS",
                "gate_status": "PASS",
                "metrics": {"min_margin": 0.11},
                "evaluator_summary": {"minimum_stable_checks": 5, "passed": True, "terminal_passed": 5},
                "cost": {
                    "energy": {
                        "gpu_name": "NVIDIA RTX A6000",
                        "joules_total": 2200.0,
                        "joules_to_sustained_pass": 1100.0,
                    }
                },
            }
        ],
    }
    (tmp_path / "reports/forge/technique-receipts/wfr_al4_receipt.json").write_text(
        json.dumps(wfr_rec, indent=2), encoding="utf-8"
    )

    legacy = _load_four_laws_readouts(tmp_path)
    al4 = _load_aligned_laws_v4_readouts(tmp_path)

    # Historical v2 L4 row is completely untouched and never receives RTX aligned-laws-v4 entries.
    assert len(legacy["fl_law1_aniso_unequal_modes"]) == 1
    assert legacy["fl_law1_aniso_unequal_modes"][0]["candidate_revision"] == "legacy_v2_l4_rev"
    assert legacy["fl_law1_aniso_unequal_modes"][0]["min_margin"] == pytest.approx(-0.59)
    assert "fl_law2_deriv_smooth_vit" not in legacy

    # Dedicated aligned-laws-v4 loader captures both readout-*.json and technique-receipts/*.json.
    assert {r["candidate_id"] for r in al4["fl_law2_deriv_smooth_vit"]} == {"axiom-v6", "wfr-core"}
    assert [r["candidate_revision"] for r in al4["fl_law1_aniso_unequal_modes"]] == ["al4_rtx_rev_aaa"]

    # LAWS_HUB renders dedicated Aligned Laws v4 RTX A6000 leaderboard AND preserves historical v2 L4 row.
    catalog = build_experiment_catalog(tmp_path)
    hub = render_laws_hub(tmp_path, catalog)
    assert "## Aligned Laws v4 Diagnostic Leaderboard (NVIDIA RTX A6000 Cohort)" in hub
    assert "`wfr-core` | `wfr_core`" in hub
    assert "## Four Laws Adherence v2 Diagnostic Leaderboard (NVIDIA L4 Cohort)" in hub
    v2_section = hub.split("## Four Laws Adherence v2 Diagnostic Leaderboard (NVIDIA L4 Cohort)")[1].split("<a id=")[0]
    assert "`legacy_v`" in v2_section
    assert "`-0.59`" in v2_section
    assert "`wfr-core`" not in v2_section

    # Experiment page displays Aligned Laws v4 and Four Laws v1/v2 in distinct labeled sections.
    aniso_page = render_experiment_page(tmp_path, catalog["experiments"]["fl_law1_aniso_unequal_modes"], catalog)
    assert "### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)" in aniso_page
    assert "### Four Laws Adherence Diagnostic Receipts (Separate Cohort)" in aniso_page
    assert "readout-al4axiomv6.json" in aniso_page
    assert "11111111111111111111111111111111.json" in aniso_page
