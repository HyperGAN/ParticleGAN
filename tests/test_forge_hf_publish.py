"""Offline tests for Forge Hugging Face Parquet/JSON publisher and receipt generation."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from experiments.forge.__main__ import main
from experiments.forge.hf_publish import (
    DEFAULT_HF_REPO,
    DEFAULT_PAGES_BASE_URL,
    build_inventory_exports,
    export_leaderboard_json,
    publish_to_hf,
    render_dataset_card,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def committed_exports():
    return build_inventory_exports(REPO_ROOT, generated_at="2026-11-21T00:00:00Z")


def test_published_snapshot_contains_the_reports_linked_from_the_space(committed_exports):
    payload = committed_exports["leaderboard_json"]
    card = render_dataset_card(committed_exports)
    studies = [r for r in payload["energy_benchmarks"] if r["evidence_scope"] == "study_energy_benchmark"]
    receipts = [r for r in payload["energy_benchmarks"] if r["source_file"].startswith("reports/forge/technique-receipts/")]
    assert studies and receipts and len(studies) + len(receipts) == len(payload["energy_benchmarks"])
    assert f"**{len(studies)} study records**" in card
    assert f"**{len(receipts)} receipt summaries**" in card
    assert f"**Experiments in the explorer:** {len(payload['task_definitions'])} distinct tasks" in card
    for row in payload["energy_benchmarks"]:
        assert (REPO_ROOT / row["source_file"]).is_file(), row["source_file"]
    for task in payload["task_definitions"]:
        path = REPO_ROOT / "reports/forge/experiments" / f"{task['task_id']}.md"
        assert path.is_file(), path


def test_build_inventory_exports_matches_committed_inventory(committed_exports):
    exports = committed_exports
    payload = exports["leaderboard_json"]
    assert payload["schema"] == "particlegan_forge_leaderboard_v1"
    assert payload["dataset_repo"] == DEFAULT_HF_REPO
    assert payload["summary"]["selected_families"] == len(exports["leaderboard_rows"])
    assert payload["summary"]["selected_families"] >= 10
    assert payload["summary"]["full_suite_tests"] == 86
    assert payload["summary"]["counted_view_requirements"] == 113
    assert len(exports["receipt_rows"]) > 100
    assert len(exports["attempt_rows"]) > 100
    assert len(exports["energy_rows"]) >= 10
    assert payload["summary"]["energy_benchmark_rows"] == len(exports["energy_rows"])
    assert len(payload["energy_benchmarks"]) == len(exports["energy_rows"])
    # four-laws-adherence-v1 is archived; four-laws-adherence-v2 carries the 10 stationary probes.
    assert payload["four_laws_adherence_l4"] is None
    fl_v2 = payload["four_laws_adherence_v2_l4"]
    assert isinstance(fl_v2, dict) and fl_v2["hardware_gpu"] == "NVIDIA L4"
    assert fl_v2["view_id"] == "four-laws-adherence-v2"
    assert len(fl_v2["probes"]) == 10
    assert isinstance(fl_v2["rows"], list) and len(fl_v2["rows"]) > 0

    # Verify committed law4-phase2-energy-benchmark.json entries are exported faithfully.
    v3 = next(row for row in exports["energy_rows"] if row["candidate_id"] == "law4-energy-v3")
    assert v3["optimizer_family"] == "law4_energy_v3"
    assert v3["family_id"] == "unified"
    assert v3["hardware_gpu"] == "NVIDIA RTX A6000"
    assert v3["contended"] is False
    assert v3["source_file"] == "reports/forge/studies/law4-phase2-energy-benchmark.json"
    assert v3["r256_joules_per_step"] == pytest.approx(13.12414, rel=1e-4)
    assert v3["ring16_first_pass_step"] == 217
    assert v3["ring16_j_to_pass"] == pytest.approx(619.340378, rel=1e-4)
    assert v3["grid100_first_pass_step"] == 1500
    assert v3["grid100_sustained_pass_step"] == 2500
    assert v3["grid100_j_to_pass"] == pytest.approx(7643.074714, rel=1e-4)
    assert v3["grid100_j_to_sustained_pass"] == pytest.approx(12738.457857, rel=1e-4)
    assert v3["occam_pass"] == 14 and v3["occam_executed"] == 16

    # Verify historical receipts without cost.energy stay strictly null (never fabricated),
    # while energy-instrumented receipts export valid positive hardware NVML telemetry.
    with_energy = [row for row in exports["receipt_rows"] if row["joules_total"] is not None]
    without_energy = [row for row in exports["receipt_rows"] if row["joules_total"] is None]
    assert without_energy
    assert all(
        row["joules_per_step"] is None
        and row["joules_to_first_pass"] is None
        and row["energy_backend"] is None
        for row in without_energy
    )
    assert all(
        row["joules_total"] >= 0.0 and isinstance(row["energy_backend"], str) and row["energy_backend"]
        for row in with_energy
    )
    # Also verify our Phase-4 unified-v12 energy benchmark row is exported faithfully (RTX A6000 cohort).
    v12 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v12" and row["hardware_gpu"] == "NVIDIA RTX A6000"
    )
    assert v12["optimizer_family"] == "unified_v12_equil"
    assert v12["family_id"] == "unified"
    assert v12["contended"] is False
    assert v12["r256_joules_per_step"] == pytest.approx(11.36602, rel=1e-4)
    assert v12["ring16_j_to_pass"] == pytest.approx(462.5188, rel=1e-4)
    assert v12["grid100_j_to_pass"] == pytest.approx(4512.9094, rel=1e-4)
    assert v12["occam_pass"] == 16 and v12["occam_executed"] == 16

    # Verify separate uncontended NVIDIA L4 energy cohort (Axiom v4 + Unified v12..v14 matched L4 baselines).
    ax_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "axiom-v4" and row["hardware_gpu"] == "NVIDIA L4"
    )
    assert ax_l4["family_id"] == "axiom"
    assert ax_l4["optimizer_family"] == "axiom"
    assert ax_l4["contended"] is False
    assert ax_l4["source_file"] == "reports/forge/studies/axiom-v4-l4-energy-benchmark.json"
    assert ax_l4["r256_joules_per_step"] == pytest.approx(4.3849, rel=1e-3)
    assert ax_l4["ring16_j_to_pass"] == pytest.approx(275.7, rel=1e-2)
    assert ax_l4["grid100_j_to_pass"] == pytest.approx(1542.3, rel=1e-2)
    assert ax_l4["staggered100_j_to_pass"] == pytest.approx(1591.6, rel=1e-2)
    assert ax_l4["occam_pass"] == 13 and ax_l4["occam_executed"] == 15 and ax_l4["occam_timeouts"] == 1

    v12_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v12" and row["hardware_gpu"] == "NVIDIA L4"
    )
    assert v12_l4["family_id"] == "unified"
    assert v12_l4["contended"] is False
    assert v12_l4["source_file"] == "reports/forge/studies/axiom-v4-l4-energy-benchmark.json"
    assert v12_l4["r256_joules_per_step"] == pytest.approx(5.5738, rel=1e-3)

    # Verify new uncontended RTX A6000 study energy benchmarks (axiom-v5, unified-v15, unified-v14).
    ax5_rtx = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "axiom-v5"
        and row["hardware_gpu"] == "NVIDIA RTX A6000"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert ax5_rtx["family_id"] == "axiom"
    assert ax5_rtx["contended"] is False
    assert ax5_rtx["occam_pass"] == 15 and ax5_rtx["occam_executed"] == 16 and ax5_rtx["occam_timeouts"] == 0
    assert ax5_rtx["r256_joules_per_step"] < 9.0
    assert ax5_rtx["grid100_j_to_pass"] < 4000.0

    u15_rtx = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v15"
        and row["hardware_gpu"] == "NVIDIA RTX A6000"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert u15_rtx["family_id"] == "unified"
    assert u15_rtx["contended"] is False
    assert u15_rtx["occam_pass"] == 16 and u15_rtx["occam_executed"] == 16 and u15_rtx["occam_timeouts"] == 0
    assert u15_rtx["grid100_j_to_pass"] < 4500.0

    # Verify new uncontended Colab NVIDIA L4 energy benchmark for unified-v15/v16/v17.
    u17_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v17"
        and row["hardware_gpu"] == "NVIDIA L4"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert u17_l4["family_id"] == "unified"
    assert u17_l4["contended"] is False
    assert u17_l4["occam_pass"] == 14 and u17_l4["occam_executed"] == 14 and u17_l4["occam_timeouts"] == 0
    assert u17_l4["r256_joules_per_step"] == pytest.approx(6.46452, rel=1e-3)
    assert u17_l4["r256_ms_per_step"] == pytest.approx(92.189, rel=1e-2)

    # Verify uncontended Colab NVIDIA L4 energy benchmark for unified-v18.
    u18_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v18"
        and row["hardware_gpu"] == "NVIDIA L4"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert u18_l4["family_id"] == "unified"
    assert u18_l4["contended"] is False
    assert u18_l4["occam_pass"] == 14 and u18_l4["occam_executed"] == 14 and u18_l4["occam_timeouts"] == 0
    assert u18_l4["r256_joules_per_step"] == pytest.approx(11.342, rel=1e-2)
    assert u18_l4["r256_ms_per_step"] == pytest.approx(131.66, rel=1e-2)

    # Verify uncontended Colab NVIDIA L4 energy benchmark for unified-v19.
    u19_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v19"
        and row["hardware_gpu"] == "NVIDIA L4"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert u19_l4["family_id"] == "unified"
    assert u19_l4["contended"] is False
    assert u19_l4["occam_pass"] == 14 and u19_l4["occam_executed"] == 14 and u19_l4["occam_timeouts"] == 0
    assert u19_l4["r256_joules_per_step"] == pytest.approx(5.565, rel=1e-2)
    assert u19_l4["r256_ms_per_step"] == pytest.approx(80.45, rel=1e-2)

    # Verify new uncontended Colab NVIDIA L4 energy benchmark for unified-v20.
    u20_l4 = next(
        row
        for row in exports["energy_rows"]
        if row["candidate_id"] == "unified-v20"
        and row["hardware_gpu"] == "NVIDIA L4"
        and row["evidence_scope"] == "study_energy_benchmark"
    )
    assert u20_l4["family_id"] == "unified"
    assert u20_l4["contended"] is False
    assert u20_l4["occam_pass"] == 14 and u20_l4["occam_executed"] == 14 and u20_l4["occam_timeouts"] == 0
    assert u20_l4["r256_joules_per_step"] == pytest.approx(5.178, rel=1e-2)
    assert u20_l4["r256_ms_per_step"] == pytest.approx(90.93, rel=1e-2)

    # Verify Unified and Axiom promoted rows match technique-inventory.md with matched cohort energy.
    unified = next(row for row in exports["leaderboard_rows"] if row["family_id"] == "unified")
    assert unified["candidate_id"] == "unified-v22"
    assert unified["tier1_pass"] == 34 and unified["tier1_total"] == 34
    assert unified["total_pass"] == 108 and unified["total_required"] == 113
    assert unified["full_suite_pass"] == 73 and unified["full_suite_total"] == 86
    assert unified["stretch_total_pass"] == 26 and unified["stretch_total"] == 38
    assert unified["stale"] is False
    assert unified["r256_joules_per_step"] is None
    assert unified["ring16_j_to_pass"] is not None
    assert unified["grid100_j_to_pass"] is not None

    axiom = next(row for row in exports["leaderboard_rows"] if row["family_id"] == "axiom")
    assert axiom["candidate_id"] == "axiom-v6"
    assert axiom["tier1_pass"] == 14 and axiom["tier1_total"] == 34
    assert axiom["total_pass"] == 56 and axiom["total_required"] == 113
    assert axiom["full_suite_pass"] == 31 and axiom["full_suite_total"] == 86
    assert axiom["stretch_total_pass"] == 8 and axiom["stretch_total"] == 38
    # Axiom was measured on rev-26 NVIDIA L4 (prior to rev-27/28 tasks), so stale is True;
    # RTX A6000 study energy must not cross hardware cohorts.
    assert axiom["stale"] is True
    assert axiom["r256_joules_per_step"] is None
    assert axiom["grid100_j_to_pass"] is not None

    # Incompatible study commits must never populate unrelated pinned families (e.g., RHBI).
    rhbi = next(row for row in exports["leaderboard_rows"] if row["family_id"] == "rhbi")
    assert rhbi["r256_joules_per_step"] is None

    bcap = next(row for row in exports["leaderboard_rows"] if row["family_id"] == "bcap-pure")
    assert bcap["stale"] is True
    assert bcap["total_pass"] == 16 and bcap["total_required"] == 113


def test_capability_questions_and_exact_selected_receipts_match_pages(committed_exports):
    from experiments.forge import family_reports
    from scripts import build_docs_site

    inventory = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    progress = inventory["family_progress"]
    active = set(family_reports.full_suite_tasks(progress))
    questions = json.loads((REPO_ROOT / "docs/capability-questions.json").read_text())
    full = committed_exports["leaderboard_json"]
    lite = build_docs_site.build_portal_leaderboard_payload(REPO_ROOT, prefer_stdlib=True)
    assert lite["capabilities"] == full["capabilities"]
    capabilities = {c["id"]: c for c in full["capabilities"]}
    for cap in progress["capability_catalog"]["capabilities"]:
        item = capabilities[cap["id"]]
        assert item["question"] == questions[cap["id"]]["question"]
        assert set(item["active_isolating_tasks"]) == active.intersection(cap["isolating_tasks"])
    for payload in (full, lite):
        by_id = {f["id"]: f for f in payload["families"]}
        for family, cohort in family_reports._selected_cohorts(progress):
            row = inventory["rows"][cohort["row_index"]]
            displayed = by_id[family["id"]]
            assert displayed["candidate_id"] == row["candidate_id"]
            assert displayed["source_digest"] == row["bindings"]["source_digest"]
            assert displayed["qualified_tier"] == row["qualified_tier"]
            ms, _ = family_reports._r256_measurement(inventory, row, root=REPO_ROOT)
            assert displayed["scaling_r256_ms"] == ms
        # Both v11 and v15 have timings. Neither measures the selected v21 recipe.
        assert by_id["unified"]["scaling_r256_ms"] is None
        assert by_id["atlas"]["scaling_r256_ms"] is not None


def test_explorer_covers_diagnostic_views_without_changing_ordinary_tasks(committed_exports):
    payload = committed_exports["leaderboard_json"]
    progress = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())["family_progress"]
    definitions = {t["task_id"]: t for t in payload["task_definitions"]}
    assert set(definitions) == {row["task_id"] for row in payload["tasks"]}
    assert all(t["laws"] for t in definitions.values())
    views_by_task = {}
    for view in progress["views"]:
        for a in view["assignments"]:
            if a.get("importance") == "diagnostic":
                views_by_task.setdefault(a["task"], set()).add(f"{view['id']} (Tier {a['qualification_tier']})")
    for task_id, definition in definitions.items():
        views = set(definition["views"])
        if definition["role"] == "diagnostic":
            assert not definition["in_full_suite"]
            assert views == views_by_task[task_id], task_id
        else:
            assert views.isdisjoint(views_by_task.get(task_id, set())), task_id
    # Both were in the outcome table but invisible to the Law 2 filter.
    for task_id, sublaw in (("cap_paired_scale_critic", "law2_slope"), ("mixed_derivative_r1r2", "law2_deriv")):
        assert sublaw in definitions[task_id]["laws"]
        assert definitions[task_id]["role"] == "diagnostic"
    # A diagnostic assignment can belong to an ordinary view. An ordinary
    # task can also have diagnostic assignments in other ordinary views.
    assert definitions["precision_gaussian_fp32"]["role"] == "diagnostic"
    bars = definitions["img_bars4_residual16_v2"]
    assert (bars["role"], bars["tier"], bars["views"]) == ("stretch", 4, ["discriminator_stability (Tier 4)"])
    assert sum(t["role"] == "required" for t in definitions.values()) == payload["summary"]["distinct_required_tests"]
    assert sum(t["role"] == "stretch" for t in definitions.values()) == payload["summary"]["stretch_distinct_tests"]
    for row in payload["tasks"]:
        task = definitions[row["task_id"]]
        assert (row["role"], row["tier"], row["views"]) == (task["role"], task["tier"], task["views"])


def test_space_preserves_each_side_of_interval_gates(committed_exports):
    definitions = committed_exports["leaderboard_json"]["task_definitions"]
    intervals = 0
    for task in definitions:
        task_id = task["task_id"]
        contract = json.loads((REPO_ROOT / f"configs/forge/tasks/{task_id}.json").read_text())
        if contract["evaluation"].get("kind") == "clockfree_parity":
            for condition in contract["evaluation"]["conditions"]:
                assert task["thresholds"][f"parity.{condition}"] == "== exact state hash"
        thresholds = contract["evaluation"].get("thresholds")
        if not isinstance(thresholds, list):
            continue
        expected = {}
        for metric, operator, value in thresholds:
            expected.setdefault(metric, []).append(f"{operator} {value}")
        for metric, bounds in expected.items():
            assert task["thresholds"][metric] == " and ".join(bounds), (task_id, metric)
            intervals += len(bounds) > 1
    assert intervals > 0


def test_dataset_card_has_valid_yaml_configs(committed_exports):
    exports = committed_exports
    readme = render_dataset_card(exports)
    assert readme.startswith("---\n")
    assert f"{exports['leaderboard_json']['pages_base_url']}/research-loop/" in readme
    assert "/capabilities/resist_finite_sample_critic_memorization/#family-unified" in readme
    assert "config_name: leaderboard" in readme
    assert "path: data/leaderboard.parquet" in readme
    assert "config_name: receipts" in readme
    assert "path: data/receipts.parquet" in readme
    assert "config_name: attempts" in readme
    assert "path: data/attempts.parquet" in readme
    assert "config_name: energy" in readme
    assert "path: data/energy.parquet" in readme
    assert "J-to-PASS" in readme
    assert "Scientific superiority or public-default adoption" in readme


def test_publish_dry_run_writes_parquet_json_and_readme_without_network(tmp_path, monkeypatch, capsys):
    pa_pq = pytest.importorskip("pyarrow.parquet")
    import huggingface_hub

    def forbid_commit(*args, **kwargs):
        raise AssertionError("dry-run must never contact Hugging Face")

    monkeypatch.setattr(huggingface_hub.HfApi, "create_commit", forbid_commit)
    staging = tmp_path / "staged"
    receipt_out = tmp_path / "receipt.json"
    rc = main([
        "--root", str(REPO_ROOT),
        "publish", "--inventory", "--dry-run",
        "--output-dir", str(staging),
        "--receipt", str(receipt_out),
    ])
    assert rc == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["dry_run"] is True
    assert receipt["hf_revision"] is None
    assert receipt["qualification_input"] is False
    assert receipt["training_launched"] is False
    assert set(receipt["files"]) == {
        "README.md",
        "data/attempts.parquet",
        "data/energy.parquet",
        "data/leaderboard.json",
        "data/leaderboard.parquet",
        "data/receipts.parquet",
    }
    assert receipt_out.is_file()
    assert json.loads(receipt_out.read_text())["files"] == receipt["files"]

    # Read back Parquet tables to confirm valid schemas & row counts.
    lb_table = pa_pq.read_table(staging / "data/leaderboard.parquet")
    assert lb_table.num_rows == receipt["files"]["data/leaderboard.parquet"]["rows"]
    assert "family_id" in lb_table.column_names
    assert "full_suite_pass" in lb_table.column_names
    for col in ("r256_joules_per_step", "ring16_j_to_pass", "grid100_j_to_pass"):
        assert col in lb_table.column_names

    rec_table = pa_pq.read_table(staging / "data/receipts.parquet")
    assert rec_table.num_rows == receipt["files"]["data/receipts.parquet"]["rows"]
    assert "attempt_id" in rec_table.column_names
    for col in (
        "joules_total",
        "joules_per_step",
        "avg_power_watts",
        "first_pass_step",
        "sustained_pass_step",
        "joules_to_first_pass",
        "joules_to_sustained_pass",
        "energy_backend",
    ):
        assert col in rec_table.column_names

    att_table = pa_pq.read_table(staging / "data/attempts.parquet")
    assert att_table.num_rows == receipt["files"]["data/attempts.parquet"]["rows"]
    assert "candidate_id" in att_table.column_names

    energy_table = pa_pq.read_table(staging / "data/energy.parquet")
    assert energy_table.num_rows == receipt["files"]["data/energy.parquet"]["rows"]
    assert energy_table.num_rows >= 10
    expected_energy_cols = {
        "candidate_id",
        "family_id",
        "optimizer_family",
        "hardware_gpu",
        "contended",
        "source_commit",
        "source_file",
        "r256_ms_per_step",
        "r256_watts",
        "r256_joules_per_step",
        "state_bytes_per_param",
        "ring16_first_pass_step",
        "ring16_j_to_pass",
        "grid100_first_pass_step",
        "grid100_sustained_pass_step",
        "grid100_j_to_pass",
        "grid100_j_to_sustained_pass",
        "staggered100_first_pass_step",
        "staggered100_j_to_pass",
        "occam_pass",
        "occam_executed",
        "occam_timeouts",
        "evidence_scope",
    }
    assert set(energy_table.column_names) == expected_energy_cols

    lb_json = json.loads((staging / "data/leaderboard.json").read_text())
    assert len(lb_json["families"]) == lb_table.num_rows
    assert len(lb_json["tasks"]) > 0
    assert len(lb_json["task_definitions"]) > 0
    assert len(lb_json["energy_benchmarks"]) == energy_table.num_rows


def test_receipt_energy_exports_and_strict_cohort_matching(tmp_path):
    """Technique receipts carrying cost.energy populate receipts/energy/leaderboard only for matched cohorts."""
    pa_pq = pytest.importorskip("pyarrow.parquet")
    # Build minimal synthetic root reusing the real technique-inventory.json for schema realism.
    reports_dir = tmp_path / "reports/forge"
    (reports_dir / "technique-receipts").mkdir(parents=True)
    (reports_dir / "studies").mkdir(parents=True)
    inv_doc = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    (reports_dir / "technique-inventory.json").write_text(json.dumps(inv_doc))

    # Extract Unified's actual recorded candidate_id, source_origin_commit, and source_digest.
    unified_row = next(r for r in inv_doc["rows"] if r.get("trainer_family") == "unified")
    unified_cid = unified_row["candidate_id"]
    bindings = unified_row["bindings"]
    matched_commit = bindings["source_origin_commit"]
    matched_digest = bindings["source_digest"]

    # 1. Matched receipt carrying cost.energy for Unified on ring16_acquisition & grid100.
    matched_receipt = {
        "attempt_id": "att-energy-matched",
        "request_id": "req-1",
        "campaign_id": "camp-1",
        "candidate_id": unified_cid,
        "candidate_revision": "rev-1",
        "evidence_scope": "published_summary",
        "attempt_status": "completed",
        "provenance": {
            "canonical_result_hash": "a" * 64,
            "source_origin_commit": matched_commit,
            "source_digest": matched_digest,
        },
        "task_results": [
            {
                "task_id": "ring16_acquisition",
                "status": "PASS",
                "gate_status": "PASS",
                "raw_status": "completed",
                "reason": "ok",
                "cost": {
                    "wall_seconds": 40.0,
                    "completed_steps": 1600,
                    "device": "0",
                    "energy": {
                        "joules_total": 4000.0,
                        "joules_per_step": 2.5,
                        "avg_power_watts": 100.0,
                        "first_pass_step": 200,
                        "sustained_pass_step": 280,
                        "joules_to_first_pass": 500.0,
                        "joules_to_sustained_pass": 700.0,
                        "gpu_name": "NVIDIA RTX A6000",
                        "energy_backend": "nvml_energy_counter",
                        "contended": False,
                    },
                },
            }
        ],
    }
    (reports_dir / "technique-receipts/att-energy-matched.json").write_text(json.dumps(matched_receipt))

    # 2. Contended receipt for Unified on grid100 (MUST NOT populate leaderboard summary!).
    contended_receipt = {
        "attempt_id": "att-energy-contended",
        "candidate_id": unified_cid,
        "evidence_scope": "published_summary",
        "attempt_status": "completed",
        "provenance": {
            "canonical_result_hash": "b" * 64,
            "source_origin_commit": matched_commit,
            "source_digest": matched_digest,
        },
        "task_results": [
            {
                "task_id": "grid100",
                "status": "PASS",
                "gate_status": "PASS",
                "cost": {
                    "wall_seconds": 200.0,
                    "completed_steps": 7000,
                    "energy": {
                        "joules_total": 35000.0,
                        "joules_per_step": 5.0,
                        "avg_power_watts": 175.0,
                        "first_pass_step": 1500,
                        "joules_to_first_pass": 7500.0,
                        "gpu_name": "NVIDIA RTX A6000",
                        "energy_backend": "nvml_energy_counter",
                        "contended": True,
                    },
                },
            }
        ],
    }
    (reports_dir / "technique-receipts/att-energy-contended.json").write_text(json.dumps(contended_receipt))

    staging = tmp_path / "staged"
    publish_to_hf(tmp_path, inventory=True, dry_run=True, output_dir=staging)

    rec_table = pa_pq.read_table(staging / "data/receipts.parquet")
    rec_by_id = {row["attempt_id"]: row for row in rec_table.to_pylist()}
    assert rec_by_id["att-energy-matched"]["joules_to_first_pass"] == pytest.approx(500.0)
    assert rec_by_id["att-energy-matched"]["energy_backend"] == "nvml_energy_counter"

    energy_table = pa_pq.read_table(staging / "data/energy.parquet")
    assert energy_table.num_rows == 2

    lb_table = pa_pq.read_table(staging / "data/leaderboard.parquet")
    unified_lb = next(r for r in lb_table.to_pylist() if r["family_id"] == "unified")
    # Uncontended matched cohort populates ring16_j_to_pass, while contended grid100 stays None!
    assert unified_lb["ring16_j_to_pass"] == pytest.approx(500.0)
    assert unified_lb["grid100_j_to_pass"] is None


def test_publish_mocked_commit_with_archive_card_records_hf_revision(tmp_path, monkeypatch):
    import huggingface_hub

    payload = b'{"gate_status":"PASS"}\n'
    tar_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as bundle:
        info = tarfile.TarInfo("reports/forge/attempts/a1/result.json")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))
    tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    card = {
        "archive": str(tar_path),
        "archive_sha256": tar_sha,
        "archive_bytes": tar_path.stat().st_size,
        "files": {"reports/forge/attempts/a1/result.json": hashlib.sha256(payload).hexdigest()},
    }
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps(card))

    recorded_ops = []

    class FakeCommitInfo:
        oid = "f" * 40
        commit_url = f"https://huggingface.co/datasets/{DEFAULT_HF_REPO}/commit/{'f' * 40}"

    def fake_create_commit(self, *, repo_id, repo_type, operations, commit_message):
        recorded_ops.append((repo_id, repo_type, [op.path_in_repo for op in operations], commit_message))
        return FakeCommitInfo()

    monkeypatch.setattr(huggingface_hub.HfApi, "create_commit", fake_create_commit)
    receipt_out = tmp_path / "pub-receipt.json"
    receipt = publish_to_hf(
        tmp_path,
        archive_cards=[card_path],
        dry_run=False,
        receipt_path=receipt_out,
    )
    assert receipt["hf_revision"] == "f" * 40
    assert receipt["dry_run"] is False
    expected_hf_path = f"archives/sha256/{tar_sha}.tar.gz"
    assert recorded_ops == [
        (DEFAULT_HF_REPO, "dataset", [expected_hf_path], "Publish Forge archives (1 card(s))")
    ]
    assert receipt["files"][expected_hf_path]["sha256"] == tar_sha
    assert receipt["archive_cards"][0]["archive_sha256"] == tar_sha
    assert json.loads(receipt_out.read_text())["hf_revision"] == "f" * 40


def test_publish_requires_inventory_or_archive_card(tmp_path):
    with pytest.raises(ValueError, match="--inventory or --archive-card"):
        publish_to_hf(tmp_path, dry_run=True)


def test_export_leaderboard_json_enriches_committed_inventory():
    payload = export_leaderboard_json(REPO_ROOT, generated_at="2026-11-24T00:00:00Z")
    assert payload["schema_version"] == 1
    assert payload["schema"] == "particlegan_forge_leaderboard_v1"
    assert payload["pages_base_url"] == DEFAULT_PAGES_BASE_URL
    assert isinstance(payload["laws_meta"], dict)
    assert payload["laws_meta"]["epistemic_note"]
    assert isinstance(payload["laws"], list)

    unified = next(f for f in payload["families"] if f["id"] == "unified")
    assert unified["pages_url"] == f"{DEFAULT_PAGES_BASE_URL}/families/unified/"
    assert isinstance(unified["overview"], str) and "Unified" in unified["overview"]
    assert isinstance(unified["equations"], list) and len(unified["equations"]) >= 1
    assert isinstance(unified["law_mechanisms"], dict)
    assert isinstance(unified["tags"], list) and len(unified["tags"]) >= 1

    ring16 = next(t for t in payload["task_definitions"] if t["task_id"] == "ring16_acquisition_v2")
    assert ring16["pages_url"] == f"{DEFAULT_PAGES_BASE_URL}/experiments/ring16_acquisition_v2/"
    assert ring16["steps"] == 1600
    assert ring16["prior_summary"] and "mog" in ring16["prior_summary"]
    assert ring16["model_summary"] and "transfer_vector" in ring16["model_summary"]
    assert ring16["thresholds"]["modes"] == ">= 16"
    assert ring16["thresholds"]["hq"] == ">= 0.85"
    assert ring16["mermaid"] and "flowchart " in ring16["mermaid"]
    assert ring16["task_config_path"] == "configs/forge/tasks/ring16_acquisition_v2.json"
    assert "probe" in ring16["reproduction_cmd"] and "ring16_acquisition_v2" in ring16["reproduction_cmd"]
    fl_law1 = next(t for t in payload["task_definitions"] if t["task_id"] == "fl_law1_aniso_unequal_modes")
    assert "law1" in fl_law1["laws"]
    assert fl_law1["svg_inline"] and fl_law1["svg_inline"].startswith("<svg")
    assert fl_law1["thresholds"]


def test_export_leaderboard_json_reads_dynamic_laws_family_mechanisms_and_task_docs(tmp_path):
    """Verify dynamic laws.json, family-documentation law_mechanisms, task-documentation sidecars, and SVGs."""
    reports_dir = tmp_path / "reports/forge"
    reports_dir.mkdir(parents=True)
    inv_doc = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    (reports_dir / "technique-inventory.json").write_text(json.dumps(inv_doc))

    # Dynamic 3-law synthetic taxonomy (proves zero hardcoded law count or IDs).
    laws_cfg = {
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Test evolving epigraph.",
        "epistemic_note": "Synthetic 3-law evolving registry note.",
        "doc_path": "docs/four-laws.md",
        "laws": [
            {
                "id": "law_a",
                "short_label": "Law A",
                "title": "Measure Geometry",
                "domain_level": "Geometry",
                "question": "Can the prior span disconnected support?",
                "doc_anchor": "law-a",
                "status": "active",
                "sub_laws": [],
            },
            {
                "id": "law_b",
                "short_label": "Law B",
                "title": "Transport Identifiability",
                "domain_level": "Transport",
                "question": "Is transport uniquely identifiable?",
                "doc_anchor": "law-b",
                "status": "active",
                "sub_laws": [
                    {"id": "law_b1", "short_label": "Law B1", "title": "Ray Screening", "doc_anchor": "law-b"}
                ],
            },
            {
                "id": "law_c",
                "short_label": "Law C",
                "title": "Coupled Dynamics",
                "domain_level": "Dynamics",
                "question": "Do updates contract?",
                "doc_anchor": "law-c",
                "status": "active",
                "sub_laws": [],
            },
        ],
    }
    (tmp_path / "configs/forge").mkdir(parents=True)
    (tmp_path / "configs/forge/laws.json").write_text(json.dumps(laws_cfg))

    fam_doc_dir = tmp_path / "configs/forge/family-documentation"
    fam_doc_dir.mkdir(parents=True)
    (fam_doc_dir / "unified.json").write_text(
        json.dumps(
            {
                "overview": "Synthetic Unified overview.",
                "law_mechanisms": {
                    "law_a": {
                        "status": "addressed",
                        "mechanism": "Laguerre-Pythagorean prototype chart",
                        "how_it_works": "Maintains adaptive latent cells.",
                        "known_limits": "Fixed particle budget.",
                    },
                    "law_b": {
                        "status": "partial",
                        "mechanism": "Local density-ratio orphan gate",
                        "how_it_works": "Rescues isolated target modes.",
                        "known_limits": "Struggles on staggered100.",
                    },
                },
                "equations": [
                    {"label": "Orphan ratio", "latex": "r(y) = d_k(y, X) / d_k(y, Y)", "explanation": "Local ratio."}
                ],
                "mermaid_diagram": 'flowchart LR\n  P["Prior"] --> G["Generator"]',
                "quickstart": {
                    "preset": "unified_v11",
                    "snippet": ["from particlegan import get_recipe", 'recipe = get_recipe("unified_v11")'],
                },
                "tags": ["synthetic-tag"],
            }
        )
    )

    task_doc_dir = tmp_path / "configs/forge/task-documentation"
    task_doc_dir.mkdir(parents=True)
    (task_doc_dir / "ring16_acquisition_v2.json").write_text(
        json.dumps(
            {
                "title": "Ring-16 Mode Acquisition",
                "laws": ["law_a", "law_b1"],
                "edge_cases": ["disconnected-support", "16-mode-ring"],
                "intuition": "Tests whether all 16 modes on a ring are acquired cleanly.",
                "failure_mode": "Mode dropping or filament bridges between modes.",
                "protocol_notes": "1600 steps, deterministic orthogonal init.",
            }
        )
    )

    tasks_dir = tmp_path / "configs/forge/tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "ring16_acquisition_v2.json").write_text(
        (REPO_ROOT / "configs/forge/tasks/ring16_acquisition_v2.json").read_text()
    )

    svg_dir = tmp_path / "reports/forge/experiments/assets"
    svg_dir.mkdir(parents=True)
    sample_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><circle cx="60" cy="60" r="40"/></svg>'
    (svg_dir / "ring16_acquisition_v2.svg").write_text(sample_svg)

    payload = export_leaderboard_json(tmp_path, generated_at="2026-11-24T00:00:00Z")
    assert payload["laws_meta"]["source"] == "configs/forge/laws.json"
    assert payload["laws_meta"]["epistemic_note"] == "Synthetic 3-law evolving registry note."
    assert payload["laws_meta"]["doc_path"] == "docs/four-laws.md"
    assert [law["id"] for law in payload["laws"]] == ["law_a", "law_b", "law_c"]
    assert payload["laws"][1]["sub_laws"][0]["id"] == "law_b1"

    unified = next(f for f in payload["families"] if f["id"] == "unified")
    assert unified["law_mechanisms"]["law_a"]["status"] == "addressed"
    assert unified["law_mechanisms"]["law_b"]["known_limits"] == "Struggles on staggered100."
    assert unified["mermaid_diagram"] == 'flowchart LR\n  P["Prior"] --> G["Generator"]'
    assert unified["quickstart"]["preset"] == "unified_v11"
    assert "synthetic-tag" in unified["tags"]

    ring = next(t for t in payload["task_definitions"] if t["task_id"] == "ring16_acquisition_v2")
    assert ring["title"] == "Ring-16 Mode Acquisition"
    assert ring["laws"] == ["law_a", "law_b1"]
    assert ring["edge_cases"] == ["disconnected-support", "16-mode-ring"]
    assert ring["intuition"].startswith("Tests whether all 16 modes")
    assert ring["failure_mode"] == "Mode dropping or filament bridges between modes."
    assert ring["svg_relpath"] == "reports/forge/experiments/assets/ring16_acquisition_v2.svg"
    assert ring["svg_inline"] == sample_svg


def test_export_leaderboard_json_graceful_fallback_on_minimal_root(tmp_path):
    """Minimal synthetic unit-test root without laws.json, family docs, or task JSONs never crashes."""
    reports_dir = tmp_path / "reports/forge"
    reports_dir.mkdir(parents=True)
    inv_doc = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    (reports_dir / "technique-inventory.json").write_text(json.dumps(inv_doc))

    payload = export_leaderboard_json(tmp_path, generated_at="2026-11-24T00:00:00Z")
    assert payload["schema_version"] == 1
    assert payload["laws"] == []
    assert payload["laws_meta"]["source"] == "unavailable"
    assert payload["laws_meta"]["doc_path"] == "docs/theory-laws.md"
    assert payload["laws_meta"]["epistemic_note"]
    assert len(payload["families"]) >= 10
    assert all(isinstance(f["law_mechanisms"], dict) for f in payload["families"])
    assert all(f["pages_url"].startswith(DEFAULT_PAGES_BASE_URL) for f in payload["families"])
    assert all(isinstance(t["laws"], list) and isinstance(t["thresholds"], dict) for t in payload["task_definitions"])


def test_receipt_energy_uses_r256_median_ms_and_complete_occam_cohorts(tmp_path):
    """Receipt aggregation uses update_ms_median (suppressing startup-skewed J/step) and counts complete Occam cohorts."""
    reports_dir = tmp_path / "reports/forge"
    (reports_dir / "technique-receipts").mkdir(parents=True)
    (reports_dir / "studies").mkdir(parents=True)
    inv_doc = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    (reports_dir / "technique-inventory.json").write_text(json.dumps(inv_doc))

    views_dir = tmp_path / "configs/forge/views"
    views_dir.mkdir(parents=True)
    occam_tasks = ["grid100", "ring16_acquisition", "zero_tanh_rail_escape"]
    (views_dir / "r4-occam-ablation-v1.json").write_text(
        json.dumps({"id": "r4-occam-ablation-v1", "assignments": [{"task": t} for t in occam_tasks]})
    )

    def _write_rec(aid: str, cid: str, task_id: str, gate: str, energy: dict, *, wall_s: float = 10.0, steps: int = 100, metrics: dict | None = None):
        doc = {
            "attempt_id": aid,
            "candidate_id": cid,
            "evidence_scope": "published_summary",
            "attempt_status": "completed",
            "provenance": {"canonical_result_hash": "c" * 64, "source_origin_commit": "deadbeef", "source_digest": "d" * 64},
            "task_results": [{
                "task_id": task_id,
                "status": gate,
                "gate_status": gate,
                "raw_status": "completed",
                "metrics": metrics or {},
                "cost": {"wall_seconds": wall_s, "completed_steps": steps, "energy": energy},
            }],
        }
        (reports_dir / f"technique-receipts/{aid}.json").write_text(json.dumps(doc))

    gpu = "NVIDIA RTX A6000"
    # Complete Occam cohort (2 PASS, 1 FAIL) + startup-skewed dcgan_performance_r256 receipt
    _write_rec("r1", "cand-full", "grid100", "PASS", {"joules_total": 30000.0, "joules_per_step": 4.0, "avg_power_watts": 100.0, "first_pass_step": 750, "joules_to_first_pass": 3000.0, "gpu_name": gpu, "contended": False, "energy_backend": "nvml_energy_counter"}, wall_s=250.0, steps=7000)
    _write_rec("r2", "cand-full", "ring16_acquisition", "PASS", {"joules_total": 4000.0, "joules_per_step": 2.5, "avg_power_watts": 80.0, "first_pass_step": 200, "joules_to_first_pass": 500.0, "gpu_name": gpu, "contended": False, "energy_backend": "nvml_energy_counter"}, wall_s=50.0, steps=1600)
    _write_rec("r3", "cand-full", "zero_tanh_rail_escape", "FAIL", {"joules_total": 1000.0, "joules_per_step": 1.0, "avg_power_watts": 70.0, "gpu_name": gpu, "contended": False, "energy_backend": "nvml_energy_counter"}, wall_s=15.0, steps=1000)
    _write_rec("r4", "cand-full", "dcgan_performance_r256", "PASS", {"joules_total": 460.0, "joules_per_step": 35.38, "avg_power_watts": 84.0, "gpu_name": gpu, "contended": False, "energy_backend": "nvml_energy_counter"}, wall_s=11.9, steps=13, metrics={"update_ms_median": 34.4})

    # Partial Occam cohort (only 1 of 3 tasks) MUST keep occam_pass/occam_executed as None!
    _write_rec("p1", "cand-partial", "grid100", "PASS", {"joules_total": 20000.0, "joules_per_step": 3.0, "avg_power_watts": 90.0, "first_pass_step": 1000, "joules_to_first_pass": 3000.0, "gpu_name": gpu, "contended": False, "energy_backend": "nvml_energy_counter"}, wall_s=200.0, steps=7000)

    exports = build_inventory_exports(tmp_path, generated_at="2026-11-26T00:00:00Z")
    by_cid = {r["candidate_id"]: r for r in exports["energy_rows"]}
    full = by_cid["cand-full"]
    assert full["r256_ms_per_step"] == pytest.approx(34.4)
    assert full["r256_joules_per_step"] is None
    assert full["r256_watts"] is None
    assert full["grid100_j_to_pass"] == pytest.approx(3000.0)
    assert full["occam_pass"] == 2
    assert full["occam_executed"] == 3
    assert full["occam_timeouts"] == 0

    partial = by_cid["cand-partial"]
    assert partial["occam_pass"] is None
    assert partial["occam_executed"] is None


def test_export_leaderboard_json_exports_capabilities_principles_and_derived_task_bindings(tmp_path):
    """hf_publish exports top-level capabilities/principles and per-task capabilities + derived_principles."""
    reports_dir = tmp_path / "reports/forge"
    reports_dir.mkdir(parents=True)
    inv_doc = json.loads((REPO_ROOT / "reports/forge/technique-inventory.json").read_text())
    (reports_dir / "technique-inventory.json").write_text(json.dumps(inv_doc))

    cfg_dir = tmp_path / "configs/forge"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "capabilities.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "epistemic_status": "provisional_evolving",
                "doc_path": "docs/forge-capabilities.md",
                "description": "Synthetic capabilities.",
                "capabilities": [
                    {
                        "id": "recover_aniso_cov",
                        "title": "Recover Anisotropic Covariance",
                        "description": "Problem-side anisotropic covariance recovery.",
                        "domain_scope": "generative",
                        "primary_observables": ["cov_frob_err"],
                        "bypass_risks": [],
                        "theory_anchors": ["docs/theory-laws.md#representational-chart"],
                    },
                    {
                        "id": "sustain_normal_dissip",
                        "title": "Sustain Normal Dissipation",
                        "description": "Problem-side normal-bundle dissipation.",
                        "domain_scope": "adversarial",
                        "primary_observables": ["normal_curvature"],
                        "bypass_risks": ["direct_ot"],
                        "theory_anchors": ["docs/theory-laws.md#potential-force"],
                    },
                ],
            }
        )
    )
    (cfg_dir / "laws.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "epistemic_status": "provisional_evolving",
                "epigraph": "Evolving epigraph.",
                "epistemic_note": "Evolving note.",
                "doc_path": "docs/four-laws.md",
                "variational_principle": {
                    "name": "Synthetic Work",
                    "equation_latex": "E",
                    "scope_note": "Conceptual.",
                    "factors": {"f1": "L1"},
                },
                "energy_policy": {
                    "telemetry_source": "nvml",
                    "primary_metric": "joules_to_sustained_pass",
                    "secondary_metrics": ["joules_per_step"],
                    "cohort_isolated": True,
                    "idle_baseline_required": True,
                    "rate_miss_separate_from_collapse": True,
                },
                "legacy_aliases": {},
                "principles": [
                    {
                        "id": "gauge-invariance",
                        "title": "Coordinate & Gauge Invariance",
                        "question": "Is learning gauge invariant?",
                        "doc_path": "docs/theory-laws.md",
                        "doc_anchor": "principle-a-gauge-invariance",
                        "capabilities": ["recover_aniso_cov"],
                    }
                ],
                "laws": [
                    {
                        "id": "law1",
                        "short_label": "Law 1",
                        "title": "Chart Economy",
                        "domain_level": "Chart",
                        "action_factor": "f1",
                        "question": "Can the chart represent the support?",
                        "doc_anchor": "law-1",
                        "status": "active",
                        "sub_laws": [
                            {
                                "id": "law1_aniso",
                                "short_label": "Law 1.1a",
                                "title": "Anisotropic Metric",
                                "doc_anchor": "law-1",
                                "supersedes": [],
                                "capabilities": ["recover_aniso_cov"],
                            }
                        ],
                    }
                ],
            }
        )
    )
    task_docs_dir = cfg_dir / "task-documentation"
    task_docs_dir.mkdir(parents=True)
    (task_docs_dir / "ring16_acquisition_v2.json").write_text(
        json.dumps(
            {
                "title": "Ring-16 Mode Acquisition",
                "laws": ["law1"],
                "capabilities": {
                    "isolates": ["recover_aniso_cov"],
                    "exercises": ["sustain_normal_dissip"],
                },
                "edge_cases": ["ring-mixture"],
                "intuition": "Tests 16-mode ring acquisition.",
                "failure_mode": "Mode dropping.",
                "protocol_notes": "Synthetic fixture.",
            }
        )
    )
    tasks_dir = cfg_dir / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "ring16_acquisition_v2.json").write_text(
        (REPO_ROOT / "configs/forge/tasks/ring16_acquisition_v2.json").read_text()
    )

    payload = export_leaderboard_json(tmp_path, generated_at="2026-12-01T00:00:00Z")
    assert [c["id"] for c in payload["capabilities"]] == ["recover_aniso_cov", "sustain_normal_dissip"]
    assert [p["id"] for p in payload["principles"]] == ["gauge-invariance"]
    assert payload["principles"][0]["doc_path"] == "docs/theory-laws.md"
    assert payload["laws"][0]["sub_laws"][0]["capabilities"] == ["recover_aniso_cov"]

    ring = next(t for t in payload["task_definitions"] if t["task_id"] == "ring16_acquisition_v2")
    assert ring["laws"] == ["law1", "law1_aniso"]
    assert ring["capabilities"] == {
        "isolates": ["recover_aniso_cov"],
        "exercises": ["sustain_normal_dissip"],
    }
    assert ring["derived_principles"] == ["gauge-invariance"]

    # Unannotated task gets clean empty capability and derived_principles defaults.
    unannotated = next(t for t in payload["task_definitions"] if t["task_id"] != "ring16_acquisition_v2")
    assert unannotated["capabilities"] == {"isolates": [], "exercises": []}
    assert unannotated["derived_principles"] == []
