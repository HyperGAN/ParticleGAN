"""Question-led reading paths over the same selected cells as the Forge matrix."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path

from .capabilities import CAPABILITIES_REGISTRY, load_task_sidecars
from .capability_matrix import (
    CAPABILITY_DIRECTORY,
    CAPABILITY_QUESTIONS,
    build_capability_matrix,
)
from .contracts import read_json
from .laws_registry import LAWS_REGISTRY

_HEADER = "<!-- Generated Forge capability guide -->"
_CRITIC = "resist_finite_sample_critic_memorization"
_CONDITIONAL = "cap_cond_finite_sample_memorization"
_SMALL_BATCH = "cap_small_batch_critic_generalization"
_TASK_NAMES = {
    "cap_finite_sample_critic_memorization": "Original critic test",
    _CONDITIONAL: "Conditional critic test",
    _SMALL_BATCH: "Small-batch critic test",
    "slider_adapter_combined_stretch": "Combined LoRA slider test with two examples per update",
}
_SCOPE = {
    "generative": "Generating samples",
    "adversarial": "Critic feedback and interactions",
    "general_dl": "How models learn",
    "variational_work": "Time, memory and energy",
}
_THEORY_LABELS = {
    "representational-chart": "Representing the target",
    "potential-force": "Critic feedback",
    "identifiability": "What observations reveal",
    "pullback-geometry": "Update geometry",
    "temporal-filtering": "Time and memory",
    "symplectic-game": "Game dynamics",
    "energy-action": "Energy objective",
    "gauge-invariance": "Changes of coordinates",
    "plug-in-bias": "Estimation bias",
    "empirical-generalization": "Finite-data generalization",
}


def theory_labels(laws: dict) -> dict[str, str]:
    """Use the same short link text for each theory section across guides and experiments."""
    labels = {entry["doc_anchor"]: _THEORY_LABELS.get(entry["id"], entry["title"])
              for entry in laws.get("theory_domains", []) + laws.get("principles", [])}
    labels["43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting"] = "Measuring energy"
    return labels


def _task_link(tid: str, documents: dict) -> str:
    title = _TASK_NAMES.get(tid) or documents[tid].get("title") or tid
    label = title.removeprefix("Capability Probe: ").replace("[", "&#91;").replace("]", "&#93;")
    return f"[{label}](../experiments/{tid}.md)"


def _result_note(tid: str, cell: dict) -> str:
    """Keep the worked example attached to its exact measurements, even if selection changes."""
    if cell.get("status") != "FAIL":
        return ""
    if tid == _CONDITIONAL and cell.get("attempt_id") == "714c06be0ae94f68a24fa9e4ebf3e928":
        measured = cell["metrics"]["metrics"]
        return (
            ". The large critic passed. The **small critic** missed two limits at the final check. "
            f"Feature FID reached **{measured['arm_b_feature_fid']:.2f}** (limit 55) and "
            f"the overfitting ratio reached **{measured['arm_b_r_v']:.3f}** (limit 0.55). "
            "The test required three consecutive passing checks at the end. "
            "[What this challenges](../../../docs/forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell)"
        )
    if tid == _SMALL_BATCH and cell.get("attempt_id") == "7ee2b0045b0b40729c20be71a55fc730":
        measured = cell["metrics"]["metrics"]
        return (
            ". All three conditions missed the feature FID limit of 45 during the last three checks. "
            f"The fresh stream reached {measured['stream_b4_feature_fid']:.2f} at the final check, "
            "but one passing check was insufficient."
        )
    return ""


def _family_results(cap: dict, matrix: dict, rows: dict, documents: dict) -> list[str]:
    """Expose the numerator and denominator without regrading or sorting by these cells."""
    cid = cap["id"]
    tasks = cap["active_isolating_tasks"]
    if cid == _CRITIC:
        tasks = [tid for tid in _TASK_NAMES if tid in tasks] + [tid for tid in tasks if tid not in _TASK_NAMES]
    families = matrix["all_families"]
    if not tasks:
        # Both interactive sites link to the selected family, including on a coverage gap.
        aliases = dict.fromkeys(fam["family_id"] for fam in families)
        return [
            *(f'<a name="family-{fid}"></a>' for fid in aliases), "",
            "## Direct tests by family", "",
            "**No active test isolates this capability.** Diagnostic work can inform the "
            "question. There is no family score in the [matrix](../technique-inventory.md#capability-matrix).",
            "",
        ]

    lines = [
        "## Direct tests by family", "",
        "The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. "
        "Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. "
        "UNKNOWN means no recorded result. "
        "These are screening results. Calibration and independent confirmation remain open.", "",
        " · ".join(f"[{fam['label']}](#family-{fam['family_id']})" for fam in families),
        "",
    ]
    seen = set()
    for fam in families:
        fid = fam["family_id"]
        anchor = fam["cohort_anchor"]
        row, backend, retained = rows[fid, anchor]
        page = Path(os.path.relpath(fam["page"], CAPABILITY_DIRECTORY)).as_posix()
        candidate = row.get("candidate_id", fam["label"])
        profile = row.get("runtime_cohort", {}).get("compute_profiles", {}).get(backend, {})
        device = profile.get("model") or backend
        summary = fam["cells"][cid]
        score = ("No measured result" if summary["status"] in {"not_run", "blocked"}
                 else f"{summary['passed']} of {summary['total']} passed")
        if fid not in seen:
            lines.extend([f'<a name="family-{fid}"></a>', ""])
            seen.add(fid)
        provenance = " · Measurements retained from an earlier revision" if retained else ""
        lines.extend([
            f"### {fam['label']} · {score}", "",
            f"[`{candidate}` · {device}]({page}#{anchor}){provenance}",
            "",
        ])
        for tid in tasks:
            cell = fam["cohort_tasks"].get(tid, {})
            status = cell.get("status") or "UNKNOWN"
            outcome = (f"[{status}]({page}#{anchor}-experiment-{tid})"
                       if cell else status)
            note = _result_note(tid, cell)
            lines.append(f"- **{outcome}** · {_task_link(tid, documents)}{note}")
        lines.append("")
    return lines


def render_capability_guides(root: Path, publication: dict, selected: list) -> dict[Path, str]:
    """Render each capability from the in-memory publication used for its matrix."""
    progress = publication["family_progress"]
    matrix = build_capability_matrix(progress, selected)
    if not matrix:
        return {}
    questions = read_json(root / CAPABILITY_QUESTIONS)
    documents = {tid: doc for tid, (doc, _) in load_task_sidecars(root).items()}
    for path in sorted((root / "configs/forge/tasks").glob("*.json")):
        # Inline task annotations take precedence, as in the matrix.
        doc = documents.setdefault(path.stem, {})
        doc.update(read_json(path).get("documentation") or {})
    contextual = defaultdict(list)
    for tid, doc in sorted(documents.items()):
        for cid in (doc.get("capabilities") or {}).get("exercises", []):
            contextual[cid].append(tid)
    all_tests = {c["id"]: c["isolating_tasks"] for c in progress["capability_catalog"]["capabilities"]}
    retained = {p["trainer_family"] for p in publication.get("retained_recorded_measurements", {}).get("proofs", [])}
    rows = {}
    for family, cohort in selected:
        row = publication["rows"][cohort["row_index"]]
        rows[family["id"], cohort["anchor"]] = (row, cohort["backend"], row.get("trainer_family") in retained)
    registry = {c["id"]: c for c in read_json(root / CAPABILITIES_REGISTRY)["capabilities"]}
    laws = read_json(root / LAWS_REGISTRY)
    law_ids = {s["short_label"]: s["id"] for law in laws["laws"] for s in law.get("sub_laws", [])}
    labels = theory_labels(laws)
    folder = root / CAPABILITY_DIRECTORY
    pages = {}
    groups = defaultdict(list)
    for cap in matrix["capabilities"]:
        cid = cap["id"]
        words = questions[cid]
        active = cap["active_isolating_tasks"]
        other = sorted(set(all_tests[cid]) - set(active))
        n = len(active)
        scope = cap["domain_scope"]
        navigation = ["[All questions](README.md)", f"[{cap['title']}](../LAWS_HUB.md#cap-{cid})"]
        navigation.extend(f"[{label}](../LAWS_HUB.md#{law_ids[label]})" for label in cap["sub_laws"])
        for target in registry[cid].get("theory_anchors", []):
            label = labels.get(target.partition("#")[2], "Working theory")
            navigation.append(f"[{label}](../../../{target})")
        groups[scope].append(
            f"- [{words['question']}]({cid}.md) · "
            + (f"{n} direct test{'s' if n != 1 else ''}" if n else "No active direct test")
        )
        lines = [
            _HEADER, "", f"# {words['question']}", "",
            " · ".join(navigation),
            "",
            f"**Prediction.** {words['prediction']}", "",
            f"**What the controls tell us.** {words['control']}", "",
            f"**Open question.** {words['next_question']}", "",
        ]
        if cid == _CRITIC:
            lines += [
                "[How a passing control changed the next prediction]"
                "(../../../docs/forge-hill-climb-process.md#why-a-passing-control-changed-the-question)", "",
            ]
        lines += _family_results(cap, matrix, rows, documents)
        if other:
            lines += ["## Direct tests outside the active matrix", "",
                      "These tests isolate the capability but do not contribute to the family counts.", ""]
            lines += [f"- {_task_link(tid, documents)}" for tid in other] + [""]
        if contextual[cid]:
            lines += ["## Contextual tests", "",
                      "These tasks exercise the capability. A recipe can pass through other behavior, "
                      "so they cannot independently demonstrate it.", ""]
            lines += [f"- {_task_link(tid, documents)}" for tid in contextual[cid]] + [""]
        pages[folder / f"{cid}.md"] = "\n".join(lines)

    index = [
        _HEADER, "", "# Capabilities by question", "",
        "What does a learner have to do to avoid a particular failure? Choose a question to see "
        "the prediction, the controls and the individual results behind each family’s count.", "",
        f"**Start with the critic.** [{questions[_CRITIC]['question']}]({_CRITIC}.md) "
        f"[Compare the three results]({_CRITIC}.md#family-unified) for the same recipe.", "",
        "A direct test isolates an ability by checking for shortcuts. A contextual test uses it "
        "but leaves other explanations open. The counts below tell you how many direct tests "
        "are in the active suite. Each question links to the results.", "",
        "[Working theory](../../../docs/theory-laws.md) · [Laws and coverage](../LAWS_HUB.md) · "
        "[Capability matrix](../technique-inventory.md#capability-matrix)", "",
    ]
    for scope, items in groups.items():
        index += [f"## {_SCOPE.get(scope, scope.replace('_', ' ').capitalize())}", "", *items, ""]
    pages[folder / "README.md"] = "\n".join(index)
    return pages
