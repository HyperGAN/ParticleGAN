"""Generated Capability × Family hill-climb matrix over selected Forge cohorts.

Joins problem-side learning capabilities (``configs/forge/capabilities.json``),
evolving law bindings (``configs/forge/laws.json``), and task isolating
declarations (``configs/forge/task-documentation/*.json``, ``isolates`` only)
against each selected family's matched cohort verdicts in
``reports/forge/technique-inventory.json``.

Strict scientific boundaries (``AGENTS.md``):
- Uses only ``capabilities.isolates`` tasks in active qualification views
  (never bypassable ``exercises`` tasks and never separate diagnostic cohorts).
- Keeps numerical ``FAIL`` distinct from ``BLOCKED`` / ``INCOMPLETE`` /
  ``ERROR`` / ``INVALID`` / ``TIMEOUT`` and from unmeasured ``UNKNOWN`` /
  ``NOT_RUN`` outcomes.
- Display-only navigation reducer (``qualification_input = False``); column
  ordering by recorded screening passes never implies scientific superiority
  or default adoption.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from .contracts import read_json
from .views import COUNTED_OR_HELD

CAPABILITIES_REGISTRY = Path("configs/forge/capabilities.json")
LAWS_REGISTRY = Path("configs/forge/laws.json")
TASK_DOCUMENTATION_DIR = Path("configs/forge/task-documentation")
LAWS_HUB_PAGE = Path("reports/forge/LAWS_HUB.md")
EXPERIMENTS_DIRECTORY = Path("reports/forge/experiments")

DEFAULT_TOP_FAMILIES = 6

_UNMEASURED_STATUSES = frozenset({"UNKNOWN", "NOT_RUN"})


def _md_cell(value) -> str:
    return str(value if value is not None else "unavailable").replace("|", "\\|").replace("\n", " ")


def _rel_link(root: Path, page: Path, label: str, target: str | Path, anchor: str | None = None) -> str:
    relative = os.path.relpath(root / target, page.parent)
    return f"[{_md_cell(label)}]({relative}" + (f"#{anchor}" if anchor else "") + ")"


def _sub_laws_by_capability(laws: dict | None) -> dict[str, list[str]]:
    """Map capability ID -> deduplicated sub-law short_labels from laws.json."""
    mapping: dict[str, list[str]] = {}
    if not isinstance(laws, dict):
        return mapping
    for law in laws.get("laws") or ():
        if not isinstance(law, dict):
            continue
        for sub in law.get("sub_laws") or ():
            if not isinstance(sub, dict):
                continue
            label = str(sub.get("short_label") or sub.get("id") or "").strip()
            if not label:
                continue
            for cid in sub.get("capabilities") or ():
                if not isinstance(cid, str) or not cid.strip():
                    continue
                bucket = mapping.setdefault(cid, [])
                if label not in bucket:
                    bucket.append(label)
    return mapping


def load_capability_catalog(
    root: Path | str,
    *,
    load=None,
    laws: dict | None = None,
    tasks: dict[str, dict] | None = None,
) -> dict | None:
    """Load compact problem-side capability catalog and isolating-task bindings.

    Returns ``None`` when ``configs/forge/capabilities.json`` is absent so
    minimal synthetic fixtures and archived pre-capability checkouts stay
    unaffected.
    """
    root = Path(root)
    cap_path = root / CAPABILITIES_REGISTRY
    if not cap_path.is_file():
        return None
    loader = load if load is not None else (lambda rel: read_json(root / rel))
    cap_doc = loader(CAPABILITIES_REGISTRY)
    if not isinstance(cap_doc, dict) or not isinstance(cap_doc.get("capabilities"), list):
        return None

    if laws is None and (root / LAWS_REGISTRY).is_file():
        laws = loader(LAWS_REGISTRY)
    sub_laws_map = _sub_laws_by_capability(laws)

    # Collect per-task isolating capabilities: inline task docs first, then
    # sidecars overriding inline (matching experiments/forge/experiment_docs.py).
    task_isolates: dict[str, list[str]] = {}
    if isinstance(tasks, dict):
        for tid, task in sorted(tasks.items()):
            if not isinstance(task, dict):
                continue
            inline_doc = task.get("documentation")
            if not isinstance(inline_doc, dict):
                continue
            cap_block = inline_doc.get("capabilities")
            if isinstance(cap_block, dict) and isinstance(cap_block.get("isolates"), list):
                task_isolates[str(tid)] = [
                    str(c) for c in cap_block["isolates"] if isinstance(c, str) and c.strip()
                ]

    sidecar_dir = root / TASK_DOCUMENTATION_DIR
    if sidecar_dir.is_dir():
        for path in sorted(sidecar_dir.glob("*.json")):
            doc = loader(path.relative_to(root))
            if not isinstance(doc, dict):
                continue
            tid = str(doc.get("task_id") or path.stem)
            cap_block = doc.get("capabilities")
            if isinstance(cap_block, dict) and isinstance(cap_block.get("isolates"), list):
                task_isolates[tid] = [
                    str(c) for c in cap_block["isolates"] if isinstance(c, str) and c.strip()
                ]

    iso_by_cap: dict[str, set[str]] = {}
    for tid, cap_ids in task_isolates.items():
        for cid in cap_ids:
            iso_by_cap.setdefault(cid, set()).add(tid)

    entries: list[dict] = []
    for raw in cap_doc["capabilities"]:
        if not isinstance(raw, dict):
            continue
        cid = raw.get("id")
        if not isinstance(cid, str) or not cid.strip():
            continue
        entries.append(
            {
                "id": cid,
                "title": str(raw.get("title") or cid),
                "domain_scope": str(raw.get("domain_scope") or ""),
                "sub_laws": list(sub_laws_map.get(cid, ())),
                "isolating_tasks": sorted(iso_by_cap.get(cid, ())),
            }
        )
    if not entries:
        return None
    return {
        "schema_version": 1,
        "epistemic_status": str(cap_doc.get("epistemic_status") or "provisional_evolving"),
        "capabilities": entries,
    }


def classify_capability_cell(statuses: Iterable[str]) -> dict:
    """Classify one (capability, family) cell from its active isolating-task statuses.

    Returns a dictionary with ``status`` in:
    ``"pass"``, ``"partial"``, ``"fail"``, ``"blocked"``, ``"not_run"``, or ``"no_probe"``.
    """
    passed = 0
    failed = 0
    other = 0
    not_run = 0
    for raw in statuses:
        norm = str(raw or "UNKNOWN").strip().upper()
        if norm == "PASS":
            passed += 1
        elif norm == "FAIL":
            failed += 1
        elif norm in _UNMEASURED_STATUSES:
            not_run += 1
        else:
            other += 1
    total = passed + failed + other + not_run
    if total == 0:
        kind = "no_probe"
    elif passed == total:
        kind = "pass"
    elif passed > 0:
        kind = "partial"
    elif failed > 0:
        kind = "fail"
    elif other > 0:
        kind = "blocked"
    else:
        kind = "not_run"
    return {
        "status": kind,
        "passed": passed,
        "failed": failed,
        "other": other,
        "not_run": not_run,
        "total": total,
    }


def _active_qualification_tasks(progress: dict) -> dict[str, dict]:
    """Return active summed-qualification-view tasks mapped to display tier/role."""
    excluded = set(progress.get("diagnostic_views", [])) | set(progress.get("scoped_views", []))
    summed = [v for v in progress.get("views", []) if v.get("id") not in excluded]
    meta: dict[str, dict] = {}
    for view in summed:
        vid = str(view.get("id") or "")
        for assignment in view.get("assignments") or ():
            importance = assignment.get("importance")
            if importance not in COUNTED_OR_HELD:
                continue
            tid = str(assignment["task"])
            tier = int(assignment.get("qualification_tier") or 0)
            candidate = {
                "view_id": vid,
                "tier": tier,
                "importance": str(importance),
            }
            prev = meta.get(tid)
            if prev is None:
                meta[tid] = candidate
            else:
                # Prefer discriminator_stability metadata, then required over stretch/held, then lower tier.
                prev_rank = (
                    0 if prev["view_id"] == "discriminator_stability" else 1,
                    0 if prev["importance"] == "required" else 1,
                    prev["tier"],
                )
                cand_rank = (
                    0 if vid == "discriminator_stability" else 1,
                    0 if importance == "required" else 1,
                    tier,
                )
                if cand_rank < prev_rank:
                    meta[tid] = candidate
    return dict(sorted(meta.items()))


def _family_column_label(family: dict, cohort: dict) -> str:
    label = str(family.get("label") or family["id"])
    backend = cohort.get("backend")
    if backend and (
        backend != "cuda"
        or (len(family.get("cohorts") or ()) > 1 and not family.get("current_cohort_anchor"))
    ):
        label += f" ({backend})"
    return label


def build_capability_matrix(
    progress: dict,
    selected: list[tuple[dict, dict]],
    *,
    top_n: int = DEFAULT_TOP_FAMILIES,
) -> dict | None:
    """Build structured Capability × Family matrix from ``family_progress`` and selected cohorts."""
    catalog = progress.get("capability_catalog")
    if not isinstance(catalog, dict) or not catalog.get("capabilities") or not selected:
        return None

    active_task_meta = _active_qualification_tasks(progress)
    active_task_set = set(active_task_meta)

    capabilities: list[dict] = []
    for cap in catalog["capabilities"]:
        active_iso = [tid for tid in cap.get("isolating_tasks") or () if tid in active_task_set]
        capabilities.append(
            {
                "id": cap["id"],
                "title": cap["title"],
                "domain_scope": cap.get("domain_scope", ""),
                "sub_laws": list(cap.get("sub_laws") or ()),
                "active_isolating_tasks": active_iso,
            }
        )

    family_entries: list[dict] = []
    for family, cohort in selected:
        cohort_tasks = cohort.get("tasks") or {}
        active_suite_passed = sum(
            1
            for tid in active_task_set
            if str((cohort_tasks.get(tid) or {}).get("status") or "UNKNOWN").upper() == "PASS"
        )
        required_passed = int((cohort.get("total") or {}).get("passed") or 0)
        summary = {"pass": 0, "partial": 0, "fail": 0, "blocked": 0, "not_run": 0, "no_probe": 0}
        cells: dict[str, dict] = {}
        for cap in capabilities:
            statuses = [
                str((cohort_tasks.get(tid) or {}).get("status") or "UNKNOWN").upper()
                for tid in cap["active_isolating_tasks"]
            ]
            cell = classify_capability_cell(statuses)
            cells[cap["id"]] = cell
            summary[cell["status"]] += 1

        family_entries.append(
            {
                "family_id": str(family["id"]),
                "label": _family_column_label(family, cohort),
                "page": str(family["page"]),
                "cohort_anchor": str(cohort["anchor"]),
                "cohort_tasks": cohort_tasks,
                "active_suite_passed": active_suite_passed,
                "required_passed": required_passed,
                "summary": summary,
                "cells": cells,
            }
        )

    ordered = sorted(
        family_entries,
        key=lambda e: (
            -e["active_suite_passed"],
            -e["summary"]["pass"],
            -e["summary"]["partial"],
            -e["required_passed"],
            e["family_id"],
            e["cohort_anchor"],
        ),
    )
    limit = max(1, int(top_n)) if top_n else len(ordered)
    top_families = ordered[:limit]
    leader = ordered[0]

    unprobed_in_suite: list[dict] = []
    unsolved_by_all: list[dict] = []
    open_for_leader_solved_elsewhere: list[dict] = []

    for cap in capabilities:
        cid = cap["id"]
        iso = cap["active_isolating_tasks"]
        if not iso:
            unprobed_in_suite.append(cap)
            continue

        passing_families = [f["label"] for f in ordered if f["cells"][cid]["status"] == "pass"]
        leader_cell = leader["cells"][cid]
        leader_open_tasks = [
            (tid, str((leader["cohort_tasks"].get(tid) or {}).get("status") or "UNKNOWN").upper())
            for tid in iso
            if str((leader["cohort_tasks"].get(tid) or {}).get("status") or "UNKNOWN").upper() != "PASS"
        ]

        if not passing_families:
            best_passed = max(f["cells"][cid]["passed"] for f in ordered)
            any_fail = any(f["cells"][cid]["failed"] > 0 for f in ordered)
            any_blocked = any(f["cells"][cid]["other"] > 0 for f in ordered)
            other_task_passers: dict[str, list[str]] = {}
            for tid, _st in leader_open_tasks:
                passers = [
                    f["label"]
                    for f in ordered
                    if f["family_id"] != leader["family_id"]
                    and str((f["cohort_tasks"].get(tid) or {}).get("status") or "UNKNOWN").upper() == "PASS"
                ]
                if passers:
                    other_task_passers[tid] = passers
            unsolved_by_all.append(
                {
                    "capability": cap,
                    "best_passed": best_passed,
                    "total": len(iso),
                    "any_fail": any_fail,
                    "any_blocked": any_blocked,
                    "leader_cell": leader_cell,
                    "leader_open_tasks": leader_open_tasks,
                    "other_task_passers": other_task_passers,
                }
            )
        elif leader_cell["status"] != "pass":
            open_for_leader_solved_elsewhere.append(
                {
                    "capability": cap,
                    "leader_cell": leader_cell,
                    "leader_open_tasks": leader_open_tasks,
                    "passing_families": passing_families,
                }
            )

    return {
        "capabilities": capabilities,
        "active_task_meta": active_task_meta,
        "top_families": top_families,
        "all_families": ordered,
        "leader": leader,
        "frontier": {
            "unprobed_in_suite": unprobed_in_suite,
            "unsolved_by_all": unsolved_by_all,
            "open_for_leader_solved_elsewhere": open_for_leader_solved_elsewhere,
        },
    }


def _format_status_badge(cell: dict) -> str:
    kind = cell["status"]
    p, n = cell["passed"], cell["total"]
    if kind == "pass":
        return f"✅ {p}/{n}"
    if kind == "partial":
        return f"🟡 {p}/{n}"
    if kind == "fail":
        return f"❌ 0/{n}"
    if kind == "blocked":
        return f"⛔ 0/{n}"
    if kind == "not_run":
        return "⚪ —"
    return "—"


def _capability_title_link(
    root: Path,
    page: Path,
    cap: dict,
    *,
    laws_hub_exists: bool,
    laws_hub_text: str,
) -> str:
    title = cap["title"]
    if not laws_hub_exists:
        return f"**{_md_cell(title)}**"
    anchor = f"cap-{cap['id']}"
    if f'<a name="{anchor}"></a>' in laws_hub_text:
        return f"**{_rel_link(root, page, title, LAWS_HUB_PAGE, anchor)}**"
    return f"**{_rel_link(root, page, title, LAWS_HUB_PAGE)}**"


def _probe_link(root: Path, page: Path, tid: str) -> str:
    exp_rel = EXPERIMENTS_DIRECTORY / f"{tid}.md"
    if (root / exp_rel).is_file():
        return _rel_link(root, page, f"`{tid}`", exp_rel)
    return f"`{_md_cell(tid)}`"


def _format_cell_link(root: Path, page: Path, cap: dict, fam: dict) -> str:
    cell = fam["cells"][cap["id"]]
    badge = _format_status_badge(cell)
    if cell["status"] == "no_probe":
        return badge
    iso = cap["active_isolating_tasks"]
    if len(iso) == 1 and iso[0] in fam["cohort_tasks"]:
        anchor = f"{fam['cohort_anchor']}-experiment-{iso[0]}"
    else:
        anchor = fam["cohort_anchor"]
    return _rel_link(root, page, badge, fam["page"], anchor)


def _render_matrix_table(
    root: Path,
    page: Path,
    capabilities: list[dict],
    families: list[dict],
    *,
    laws_hub_exists: bool,
    laws_hub_text: str,
) -> list[str]:
    headers = ["Law", "Capability", "Probes"] + [
        _rel_link(root, page, fam["label"], fam["page"]) for fam in families
    ]
    aligns = ["---", "---", "---:"] + [":---:"] * len(families)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for cap in capabilities:
        sub_laws = ", ".join(cap["sub_laws"]) if cap["sub_laws"] else "—"
        cap_label = _capability_title_link(
            root, page, cap, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
        )
        probe_count = str(len(cap["active_isolating_tasks"]))
        cells = [_format_cell_link(root, page, cap, fam) for fam in families]
        lines.append("| " + " | ".join([_md_cell(sub_laws), cap_label, probe_count, *cells]) + " |")

    summary_cells = []
    for fam in families:
        s = fam["summary"]
        summary_cells.append(f"**{s['pass']}** / {s['partial']} / {s['fail']} / {s['blocked']} / {s['not_run']}")
    lines.append(
        "| — | **Summary (`✅` / `🟡` / `❌` / `⛔` / `⚪`)** | **"
        + str(len(capabilities))
        + "** | "
        + " | ".join(summary_cells)
        + " |"
    )
    return lines


def _render_frontier_bullets(
    root: Path,
    page: Path,
    matrix: dict,
    *,
    laws_hub_exists: bool,
    laws_hub_text: str,
) -> list[str]:
    frontier = matrix["frontier"]
    leader = matrix["leader"]
    unsolved = frontier["unsolved_by_all"]
    open_leader = frontier["open_for_leader_solved_elsewhere"]
    unprobed = frontier["unprobed_in_suite"]

    if not unsolved and not open_leader and not unprobed:
        return [
            (
                f"**Current hill-climb frontier:** Leading family **{leader['label']}** passes every "
                f"active isolating probe across all {len(matrix['capabilities'])} capabilities."
            ),
            "",
        ]

    lines = ["**Current hill-climb frontier:**", ""]
    if unsolved:
        lines.append(f"- **Unsolved by any selected family ({len(unsolved)}):**")
        for item in unsolved:
            cap = item["capability"]
            sub_laws = ", ".join(cap["sub_laws"]) if cap["sub_laws"] else "—"
            cap_link = _capability_title_link(
                root, page, cap, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
            )
            n = item["total"]
            if item["best_passed"] > 0:
                status_note = f"max `🟡 {item['best_passed']}/{n}`"
            elif item["any_fail"]:
                status_note = f"`❌ 0/{n}` across measured families"
            elif item["any_blocked"]:
                status_note = f"`⛔ 0/{n}` blocked/incomplete"
            else:
                status_note = "`⚪ —` not yet run"
            probe_notes = []
            for tid, _st in item["leader_open_tasks"]:
                p_str = _probe_link(root, page, tid)
                passers = item["other_task_passers"].get(tid)
                if passers:
                    p_str += f" *(passes in {', '.join(passers)})*"
                probe_notes.append(p_str)
            open_suffix = f" — open: {', '.join(probe_notes)}" if probe_notes else ""
            lines.append(f"  - `{_md_cell(sub_laws)}` {cap_link}: {status_note}{open_suffix}")

    if open_leader:
        lines.append(
            f"- **Open on {_md_cell(leader['label'])} where another selected family reaches `✅` "
            f"({len(open_leader)}):**"
        )
        for item in open_leader:
            cap = item["capability"]
            sub_laws = ", ".join(cap["sub_laws"]) if cap["sub_laws"] else "—"
            cap_link = _capability_title_link(
                root, page, cap, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
            )
            badge = _format_status_badge(item["leader_cell"])
            probes = ", ".join(_probe_link(root, page, tid) for tid, _st in item["leader_open_tasks"])
            passers = ", ".join(item["passing_families"])
            lines.append(
                f"  - `{_md_cell(sub_laws)}` {cap_link}: {_md_cell(leader['label'])} `{badge}` "
                f"(open: {probes}); `✅` in {_md_cell(passers)}"
            )

    if unprobed:
        blind_names = ", ".join(
            _capability_title_link(
                root, page, cap, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
            )
            for cap in unprobed
        )
        lines.append(f"- **Active-suite blind spots (`0` isolating probes, {len(unprobed)}):** {blind_names}")

    lines.append("")
    return lines


def render_capability_matrix_section(
    root: Path,
    progress: dict,
    page: Path,
    selected: list[tuple[dict, dict]],
    *,
    top_n: int = DEFAULT_TOP_FAMILIES,
) -> list[str]:
    """Render the generated ``## Capability matrix`` section for ``technique-inventory.md``."""
    matrix = build_capability_matrix(progress, selected, top_n=top_n)
    if matrix is None:
        return []

    laws_hub_path = root / LAWS_HUB_PAGE
    laws_hub_exists = laws_hub_path.is_file()
    laws_hub_text = laws_hub_path.read_text(encoding="utf-8") if laws_hub_exists else ""

    capabilities = matrix["capabilities"]
    top_families = matrix["top_families"]
    all_families = matrix["all_families"]
    active_task_meta = matrix["active_task_meta"]

    shown_desc = (
        f"the top {len(top_families)} scoring selected families (ordered by recorded active-suite passes "
        f"for quick scanning — not a formal scientific ranking or default-adoption claim)"
        if len(all_families) > len(top_families)
        else f"all {len(all_families)} selected families (ordered by recorded active-suite passes "
        f"for quick scanning — not a formal scientific ranking or default-adoption claim)"
    )

    cap_reg_ref = (
        _rel_link(root, page, "`configs/forge/capabilities.json`", CAPABILITIES_REGISTRY)
        if (root / CAPABILITIES_REGISTRY).is_file()
        else "`configs/forge/capabilities.json`"
    )

    lines: list[str] = [
        '<a name="capability-matrix"></a>',
        "",
        "## Capability matrix",
        "",
        (
            f"Problem-side learning capabilities ({cap_reg_ref}) "
            f"against {shown_desc}. Each cell aggregates each family's selected cohort strictly over "
            f"active qualification-suite (`required` + `stretch`) **isolating** probes "
            f"(`capabilities.isolates` only; bypassable `exercises` and separate diagnostic cohorts "
            f"never fill selected cells). Click a capability for its theory/law bindings or click a cell "
            f"for its recorded metrics and gates."
        ),
        "",
        (
            "**Status legend:** `✅ p/n` Passing (all isolating probes `PASS`) · "
            "`🟡 p/n` Partly passing (some `PASS`, others `FAIL`/blocked/not run) · "
            "`❌ 0/n` Failing (0 `PASS`, ≥1 numerical `FAIL`) · "
            "`⛔ 0/n` Blocked / incomplete (0 `PASS`, 0 `FAIL`, ≥1 `BLOCKED`/`INCOMPLETE`/`ERROR`/`INVALID`/`TIMEOUT`) · "
            "`⚪ —` Not run (no executed result yet; not a failure) · "
            "`—` No active probe."
        ),
        "",
    ]

    lines += _render_frontier_bullets(
        root, page, matrix, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
    )

    lines += _render_matrix_table(
        root, page, capabilities, top_families, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
    )
    lines.append("")

    if len(all_families) > len(top_families):
        lines += [
            "<details>",
            f"<summary>All {len(all_families)} selected families — Capability × family matrix</summary>",
            "",
            *_render_matrix_table(
                root, page, capabilities, all_families, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
            ),
            "",
            "</details>",
            "",
        ]

    distinct_iso_tasks = {tid for cap in capabilities for tid in cap["active_isolating_tasks"]}
    lines += [
        "<details>",
        f"<summary>Isolating probes per capability ({len(distinct_iso_tasks)} distinct isolating probes across {len(active_task_meta)} active qualification-suite tasks)</summary>",
        "",
        "| Law | Capability | Active isolating probes |",
        "| --- | --- | --- |",
    ]
    for cap in capabilities:
        sub_laws = ", ".join(cap["sub_laws"]) if cap["sub_laws"] else "—"
        cap_label = _capability_title_link(
            root, page, cap, laws_hub_exists=laws_hub_exists, laws_hub_text=laws_hub_text
        )
        iso = cap["active_isolating_tasks"]
        if iso:
            probes = ", ".join(
                f"{_probe_link(root, page, tid)} (T{active_task_meta[tid]['tier']} {active_task_meta[tid]['importance']})"
                for tid in iso
            )
        else:
            probes = "— *(blind spot)*"
        lines.append(f"| {_md_cell(sub_laws)} | {cap_label} | {probes} |")
    lines += ["", "</details>", ""]
    return lines
