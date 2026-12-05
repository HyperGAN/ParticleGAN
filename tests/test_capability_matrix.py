"""Unit and semantic-control tests for the generated Capability × Family matrix."""
from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

import pytest

from experiments.forge import capability_matrix as cm
from experiments.forge.contracts import atomic_json, read_json, stable_hash
from experiments.forge.family_reports import build_progress, render_leaderboard
from experiments.forge.views import (
    task_evaluation_fingerprint,
    task_execution_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "statuses, expected_status, expected_counts",
    [
        ([], "no_probe", (0, 0, 0, 0, 0)),
        (["PASS"], "pass", (1, 0, 0, 0, 1)),
        (["PASS", "PASS", "PASS"], "pass", (3, 0, 0, 0, 3)),
        (["PASS", "FAIL"], "partial", (1, 1, 0, 0, 2)),
        (["PASS", "UNKNOWN"], "partial", (1, 0, 0, 1, 2)),
        (["PASS", "BLOCKED"], "partial", (1, 0, 1, 0, 2)),
        (["FAIL"], "fail", (0, 1, 0, 0, 1)),
        (["FAIL", "UNKNOWN", "BLOCKED"], "fail", (0, 1, 1, 1, 3)),
        (["BLOCKED"], "blocked", (0, 0, 1, 0, 1)),
        (["INCOMPLETE", "UNKNOWN"], "blocked", (0, 0, 1, 1, 2)),
        (["ERROR"], "blocked", (0, 0, 1, 0, 1)),
        (["INVALID", "TIMEOUT"], "blocked", (0, 0, 2, 0, 2)),
        (["UNKNOWN"], "not_run", (0, 0, 0, 1, 1)),
        (["NOT_RUN", "UNKNOWN"], "not_run", (0, 0, 0, 2, 2)),
    ],
)
def test_classify_capability_cell_keeps_fail_distinct_from_blocked_and_unmeasured(
    statuses, expected_status, expected_counts
):
    cell = cm.classify_capability_cell(statuses)
    assert cell["status"] == expected_status
    assert (cell["passed"], cell["failed"], cell["other"], cell["not_run"], cell["total"]) == expected_counts


def _build_synthetic_workspace(tmp_path: Path, family_task_statuses: dict[str, dict[str, str]]) -> tuple[Path, dict]:
    """Build a minimal synthetic Forge workspace with capabilities, laws, sidecars, and families."""
    all_tasks = ("iso_alpha", "iso_beta_1", "iso_beta_2", "ex_only_bypass", "diag_only_probe")
    contracts = {}
    bindings = {}
    for name in all_tasks:
        task = {
            "schema_version": 1,
            "id": name,
            "adapter": "fixture",
            "execution": {"steps": 10},
            "evaluation": {
                "kind": "transfer_sustained",
                "thresholds": [["score", ">=", 0.5]],
                "observations": 4,
                "minimum_stable_checks": 2,
            },
            "resources": {"timeout_seconds": 30},
            "requires_capabilities": [],
            "dependencies": [],
        }
        atomic_json(tmp_path / f"configs/forge/tasks/{name}.json", task)
        contract = {
            "execution_sha256": task_execution_fingerprint(task),
            "evaluation_sha256": task_evaluation_fingerprint(task),
            "timeout_seconds": 30,
        }
        bindings[name] = stable_hash(contract)
        contracts[bindings[name]] = contract

    # Active qualification view (required + stretch) vs separate research_diagnostic view.
    atomic_json(
        tmp_path / "configs/forge/views/discriminator_stability.json",
        {
            "id": "discriminator_stability",
            "revision": 1,
            "assignments": [
                {"task": "iso_alpha", "qualification_tier": 1, "importance": "required", "order": 0},
                {"task": "iso_beta_1", "qualification_tier": 1, "importance": "required", "order": 1},
                {"task": "iso_beta_2", "qualification_tier": 2, "importance": "stretch", "order": 2},
                {"task": "ex_only_bypass", "qualification_tier": 1, "importance": "required", "order": 3},
            ],
            "calibration": {"status": "provisional"},
        },
    )
    atomic_json(
        tmp_path / "configs/forge/views/diagnostic_only.json",
        {
            "id": "diagnostic_only",
            "revision": 1,
            "evidence_scope": "research_diagnostic",
            "assignments": [
                {"task": "diag_only_probe", "qualification_tier": 1, "importance": "diagnostic", "order": 0},
            ],
            "calibration": {"status": "provisional"},
        },
    )

    atomic_json(
        tmp_path / "configs/forge/capabilities.json",
        {
            "schema_version": 1,
            "epistemic_status": "provisional_evolving",
            "capabilities": [
                {"id": "cap_alpha", "title": "Alpha Isolation", "domain_scope": "generative"},
                {"id": "cap_beta", "title": "Beta Multi-Probe", "domain_scope": "adversarial"},
                {"id": "cap_blind", "title": "Unprobed Frontier", "domain_scope": "general_dl"},
            ],
        },
    )
    atomic_json(
        tmp_path / "configs/forge/laws.json",
        {
            "schema_version": 2,
            "epistemic_status": "provisional_evolving",
            "epigraph": "Test epigraph",
            "epistemic_note": "Test note",
            "doc_path": "docs/four-laws.md",
            "variational_principle": {
                "name": "Synthetic Factorization",
                "equation_latex": "E \\sim A",
                "scope_note": "Synthetic test fixture.",
                "factors": {"alpha_factor": "Law 1"},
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
            "laws": [
                {
                    "id": "law1",
                    "short_label": "Law 1",
                    "title": "Law One",
                    "domain_level": "Law One Domain",
                    "action_factor": "alpha_factor",
                    "question": "Does Law One hold?",
                    "doc_anchor": "law-1",
                    "status": "active",
                    "sub_laws": [
                        {
                            "id": "law1_a",
                            "short_label": "Law 1.1",
                            "title": "Alpha Sub-Law",
                            "doc_anchor": "law-1",
                            "supersedes": [],
                            "capabilities": ["cap_alpha"],
                        },
                        {
                            "id": "law1_b",
                            "short_label": "Law 1.2",
                            "title": "Beta Sub-Law",
                            "doc_anchor": "law-1",
                            "supersedes": [],
                            "capabilities": ["cap_beta", "cap_blind"],
                        },
                    ],
                }
            ],
        },
    )

    # Task documentation sidecars:
    # - iso_alpha isolates cap_alpha
    # - ex_only_bypass ONLY exercises cap_alpha (must never count toward cap_alpha!)
    # - iso_beta_1 and iso_beta_2 isolate cap_beta
    # - diag_only_probe isolates cap_blind, but lives ONLY in a research_diagnostic view (must not fill active suite!)
    atomic_json(
        tmp_path / "configs/forge/task-documentation/iso_alpha.json",
        {"task_id": "iso_alpha", "capabilities": {"isolates": ["cap_alpha"], "exercises": []}},
    )
    atomic_json(
        tmp_path / "configs/forge/task-documentation/ex_only_bypass.json",
        {"task_id": "ex_only_bypass", "capabilities": {"isolates": [], "exercises": ["cap_alpha", "cap_blind"]}},
    )
    atomic_json(
        tmp_path / "configs/forge/task-documentation/iso_beta_1.json",
        {"task_id": "iso_beta_1", "capabilities": {"isolates": ["cap_beta"], "exercises": []}},
    )
    atomic_json(
        tmp_path / "configs/forge/task-documentation/iso_beta_2.json",
        {"task_id": "iso_beta_2", "capabilities": {"isolates": ["cap_beta"], "exercises": []}},
    )
    atomic_json(
        tmp_path / "configs/forge/task-documentation/diag_only_probe.json",
        {"task_id": "diag_only_probe", "capabilities": {"isolates": ["cap_blind"], "exercises": []}},
    )

    # Minimal LAWS_HUB.md with <a name="cap-..."></a> anchors so links activate
    (tmp_path / "reports/forge").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports/forge/LAWS_HUB.md").write_text(
        '<a name="cap-cap_alpha"></a>\n<a name="cap-cap_beta"></a>\n<a name="cap-cap_blind"></a>\n',
        encoding="utf-8",
    )

    rows = []
    for fid, status_map in family_task_statuses.items():
        rows.append(
            {
                "candidate_id": f"{fid}-cand",
                "candidate_revision": f"rev-{fid}",
                "trainer_family": fid,
                "technique": fid.upper(),
                "qualified_tier": 0,
                "attempt_ids": [],
                "bindings": {"source_digest": f"src-{fid}", "task_contracts": bindings},
                "runtime_cohort": {"execution_backend": "cuda"},
                "tasks": [{"task_id": name, "status": status_map.get(name, "UNKNOWN")} for name in all_tasks],
            }
        )

    publication = {
        "view": "discriminator_stability",
        "view_revision": 1,
        "rows": rows,
        "task_contracts": contracts,
        "provenance": {"input_digest": "synthetic"},
    }
    publication["family_progress"] = build_progress(tmp_path, publication)
    return tmp_path, publication


def test_matrix_isolates_only_diagnostic_isolation_blind_spots_and_top_n_order(tmp_path):
    """Semantic controls: exercises never grant credit, diagnostic views stay separate, blind spots stay visible."""
    families = {
        "fam_leader": {
            "iso_alpha": "FAIL",
            "ex_only_bypass": "PASS",  # exercises cap_alpha -> must NOT make cap_alpha pass or partial!
            "iso_beta_1": "PASS",
            "iso_beta_2": "PASS",
            "diag_only_probe": "PASS",  # diagnostic-only view -> must NOT probe cap_blind!
        },
        "fam_second": {
            "iso_alpha": "PASS",
            "ex_only_bypass": "PASS",
            "iso_beta_1": "PASS",
            "iso_beta_2": "FAIL",
        },
        "fam_third": {
            "iso_alpha": "BLOCKED",
            "ex_only_bypass": "PASS",
            "iso_beta_1": "UNKNOWN",
            "iso_beta_2": "UNKNOWN",
        },
        "fam_fourth": {
            "iso_alpha": "UNKNOWN",
            "ex_only_bypass": "FAIL",
            "iso_beta_1": "FAIL",
            "iso_beta_2": "UNKNOWN",
        },
    }
    root, publication = _build_synthetic_workspace(tmp_path, families)
    progress = publication["family_progress"]
    assert progress["qualification_input"] is False
    assert "capability_catalog" in progress

    selected = [(fam, fam["cohorts"][0]) for fam in progress["families"]]
    matrix = cm.build_capability_matrix(progress, selected, top_n=2)
    assert matrix is not None

    # Deterministic top-scorer ordering: fam_leader (3 active passes, 1 cap pass) > fam_second (3 active passes, 1 cap pass, 1 partial)
    # Wait: fam_second has 3 active passes AND 1 full cap + 1 partial cap, so fam_second outranks fam_leader (3 active passes, 1 full cap, 0 partial)!
    ordered_ids = [f["family_id"] for f in matrix["all_families"]]
    assert ordered_ids == ["fam_second", "fam_leader", "fam_third", "fam_fourth"]
    assert [f["family_id"] for f in matrix["top_families"]] == ["fam_second", "fam_leader"]

    by_id = {f["family_id"]: f for f in matrix["all_families"]}
    # Semantic control 1: ex_only_bypass PASS must NOT give fam_leader pass/partial credit on cap_alpha
    assert by_id["fam_leader"]["cells"]["cap_alpha"]["status"] == "fail"
    # Semantic control 2: BLOCKED stays blocked, never mislabeled as numerical fail
    assert by_id["fam_third"]["cells"]["cap_alpha"]["status"] == "blocked"
    # Semantic control 3: UNKNOWN stays not_run
    assert by_id["fam_third"]["cells"]["cap_beta"]["status"] == "not_run"
    # Semantic control 4: diagnostic_only probe does NOT count as active qualification-suite probe for cap_blind
    assert by_id["fam_leader"]["cells"]["cap_blind"]["status"] == "no_probe"
    assert [c["id"] for c in matrix["frontier"]["unprobed_in_suite"]] == ["cap_blind"]
    # Frontier: fam_second (leader) is partial on cap_beta while fam_leader passes it
    open_leader = matrix["frontier"]["open_for_leader_solved_elsewhere"]
    assert len(open_leader) == 1
    assert open_leader[0]["capability"]["id"] == "cap_beta"
    assert open_leader[0]["passing_families"] == ["FAM_LEADER"]

    # Render markdown and verify Top-2 main table + expandable All-4 details + anchor hygiene
    page = root / "reports/forge/technique-inventory.md"
    section = "\n".join(cm.render_capability_matrix_section(root, progress, page, selected, top_n=2))
    assert '<a name="capability-matrix"></a>' in section
    assert "## Capability matrix" in section
    assert "<summary>All 4 selected families — Capability × family matrix</summary>" in section
    assert "Active-suite blind spots (`0` isolating probes, 1)" in section
    assert "[❌ 0/1](families/fam_leader.md#" in section
    assert "[⛔ 0/1](families/fam_third.md#" in section
    assert "[⚪ —](families/fam_third.md#" in section
    assert "LAWS_HUB.md#cap-cap_alpha" in section
    # No row starts with `| **[` (preserves selected-recipes row invariant)
    assert not any(line.startswith("| **[") for line in section.splitlines())


def test_graceful_degradation_without_capabilities_registry(tmp_path):
    """Workspaces without configs/forge/capabilities.json emit no matrix section and keep build_progress valid."""
    root, publication = _build_synthetic_workspace(tmp_path, {"fam_a": {"iso_alpha": "PASS"}})
    (root / "configs/forge/capabilities.json").unlink()
    publication["family_progress"] = build_progress(root, publication)
    assert "capability_catalog" not in publication["family_progress"]
    md = render_leaderboard(root, publication, root / "reports/forge/technique-inventory.md")
    assert "## Capability matrix" not in md
    assert "Capability Matrix" not in md


def test_inline_capability_override_matches_experiment_docs(tmp_path):
    root, _ = _build_synthetic_workspace(tmp_path, {"fam_a": {"iso_alpha": "PASS"}})
    path = root / "configs/forge/tasks/iso_alpha.json"
    task = read_json(path)
    task["documentation"] = {"capabilities": {"isolates": ["cap_beta"], "exercises": ["cap_alpha"]}}
    atomic_json(path, task)
    caps = {c["id"]: c for c in cm.load_capability_catalog(root)["capabilities"]}
    assert "iso_alpha" not in caps["cap_alpha"]["isolating_tasks"]
    assert "iso_alpha" in caps["cap_beta"]["isolating_tasks"]


def test_committed_technique_inventory_capability_matrix_matches_registry_and_preserves_science():
    """Live publication reports every declared capability and selected family."""
    cap_reg = read_json(ROOT / "configs/forge/capabilities.json")
    inv_json = read_json(ROOT / "reports/forge/technique-inventory.json")
    inv_md = (ROOT / "reports/forge/technique-inventory.md").read_text(encoding="utf-8")
    laws_hub = (ROOT / "reports/forge/LAWS_HUB.md").read_text(encoding="utf-8")

    before_rows = deepcopy(inv_json["rows"])
    assert inv_json["family_progress"]["qualification_input"] is False
    assert "capability_catalog" in inv_json["family_progress"]
    progress = inv_json["family_progress"]
    published_capabilities = progress["capability_catalog"]["capabilities"]
    assert [row["id"] for row in published_capabilities] == [cap["id"] for cap in cap_reg["capabilities"]]
    assert published_capabilities == cm.load_capability_catalog(ROOT)["capabilities"]

    assert '<a name="capability-matrix"></a>' in inv_md
    assert "## Capability matrix" in inv_md
    assert inv_md.index("## Executive scorecard") < inv_md.index("## Capability matrix")
    assert inv_md.index("## Capability matrix") < inv_md.index("## How families address the current laws")
    assert "[Capability Matrix](technique-inventory.md#capability-matrix)" in inv_md
    assert "[Capability Matrix](technique-inventory.md#capability-matrix)" in laws_hub

    section = inv_md.split("## Capability matrix", 1)[1].split("\n## ", 1)[0]
    for cap in cap_reg["capabilities"]:
        assert cap["title"] in section
        assert f'<a name="cap-{cap["id"]}"></a>' in laws_hub
        assert f"LAWS_HUB.md#cap-{cap['id']}" in section

    # Compare the published family columns with the current selection.
    table_lines = [line for line in section.splitlines() if line.startswith("| Law | Capability | Probes |")]
    families = progress["families"]
    top_n = min(len(families), cm.DEFAULT_TOP_FAMILIES)
    assert len(table_lines) == (2 if len(families) > top_n else 1)
    top_headers = [col.strip() for col in table_lines[0].strip("|").split("|")]
    all_headers = [col.strip() for col in table_lines[-1].strip("|").split("|")]
    assert top_headers == all_headers[:3 + top_n]
    assert len(all_headers) == 3 + len(families)
    expected_columns = {
        f"[{family['label']}]({Path(family['page']).relative_to('reports/forge')})" for family in families
    }
    assert set(all_headers[3:]) == expected_columns
    if len(families) > top_n:
        assert f"<summary>All {len(families)} selected families — Capability × family matrix</summary>" in section
    assert "**Current hill-climb frontier:**" in section

    # Verify every relative link inside the capability matrix section resolves to a real file + anchor
    inv_path = ROOT / "reports/forge/technique-inventory.md"
    for target in re.findall(r"\]\(([^)]+)\)", section):
        if "://" in target:
            continue
        fname, _, frag = target.partition("#")
        dest = (inv_path.parent / fname).resolve()
        assert dest.is_file(), target
        if frag:
            assert f'<a name="{frag}"></a>' in dest.read_text(encoding="utf-8"), target

    assert inv_json["rows"] == before_rows
