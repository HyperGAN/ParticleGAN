"""Cross-check the reader's path from a question to the original selected measurements."""
import math
from pathlib import Path
import re

import pytest

from experiments.forge.capabilities import load_task_sidecars
from experiments.forge.capability_docs import _result_note, render_capability_guides
from experiments.forge.capability_matrix import CAPABILITY_DIRECTORY, CAPABILITY_QUESTIONS
from experiments.forge.contracts import read_json
from experiments.forge.family_reports import _selected_cohorts, full_suite_tasks

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / CAPABILITY_DIRECTORY
CRITIC = "resist_finite_sample_critic_memorization"


@pytest.fixture(scope="module")
def publication():
    return read_json(ROOT / "reports/forge/technique-inventory.json")


def test_guides_are_current_and_cover_each_registered_capability_once(publication):
    progress = publication["family_progress"]
    selected = list(_selected_cohorts(progress))
    published = render_capability_guides(ROOT, publication, selected)
    questions = read_json(ROOT / CAPABILITY_QUESTIONS)
    registry = read_json(ROOT / "configs/forge/capabilities.json")
    assert set(questions) == {c["id"] for c in registry["capabilities"]}
    assert len({entry["question"] for entry in questions.values()}) == len(questions)
    assert set(GUIDES.glob("*.md")) == published.keys()
    assert {p.stem for p in published} == set(questions) | {"README"}
    for path, content in published.items():
        assert path.read_text() == content, path
    index = published[GUIDES / "README.md"]
    hub = (GUIDES.parent / "LAWS_HUB.md").read_text()
    for cid, words in questions.items():
        assert set(words) == {"question", "prediction", "control", "next_question"}
        assert words["question"].endswith("?") and words["next_question"].endswith("?")
        assert f"[{words['question']}]({cid}.md)" in index
        assert f"](capabilities/{cid}.md)" in hub
        page = published[GUIDES / f"{cid}.md"]
        assert all(text.strip() and text in page for text in words.values())
        theory_links = re.findall(r"\[([^\]]+)\]\(\.\./\.\./\.\./docs/theory-laws.md#", page)
        assert theory_links and len(set(theory_links)) == len(theory_links)


def test_guides_show_only_selected_direct_results_and_keep_context_separate(publication):
    progress = publication["family_progress"]
    active = set(full_suite_tasks(progress))
    families = list(_selected_cohorts(progress))
    annotations = load_task_sidecars(ROOT)
    tasks = {}
    for path in (ROOT / "configs/forge/tasks").glob("*.json"):
        inline = read_json(path).get("documentation") or {}
        sidecar, _ = annotations.get(path.stem, ({}, None))
        tasks[path.stem] = inline.get("capabilities", sidecar.get("capabilities")) or {}
    for cap in progress["capability_catalog"]["capabilities"]:
        cid = cap["id"]
        page = (GUIDES / f"{cid}.md").read_text()
        direct = {tid for tid, mapping in tasks.items() if cid in mapping.get("isolates", [])}
        context = {tid for tid, mapping in tasks.items() if cid in mapping.get("exercises", [])}
        measured, _, contextual = page.partition("## Contextual tests")
        results, _, outside = measured.partition("## Direct tests outside the active matrix")
        assert set(re.findall(r"experiments/([\w-]+)\.md", contextual)) == context
        assert set(re.findall(r"experiments/([\w-]+)\.md", outside)) == direct - active
        assert set(re.findall(r"experiments/([\w-]+)\.md", results)) == direct & active
        for tid in direct | context:
            experiment = (GUIDES.parent / f"experiments/{tid}.md").read_text()
            assert f"](../capabilities/{cid}.md)" in experiment
        for family, cohort in families:
            fid = family["id"]
            anchor = f'<a name="family-{fid}"></a>'
            assert anchor in results
            if not direct & active:
                assert "No active test isolates this capability" in results
                assert "-experiment-" not in results
                continue
            group = results.split(anchor, 1)[1].split('<a name="family-', 1)[0]
            row = publication["rows"][cohort["row_index"]]
            assert f"`{row['candidate_id']}`" in group
            statuses = [cohort["tasks"][tid]["status"] for tid in direct & active]
            if not set(statuses).intersection({"PASS", "FAIL"}):
                assert "No measured result" in group
            else:
                assert f"{statuses.count('PASS')} of {len(statuses)} passed" in group
            for tid in direct & active:
                status = cohort["tasks"][tid]["status"]
                assert f"[{status}](../families/{fid}.md#{cohort['anchor']}-experiment-{tid})" in group


def test_critic_example_distinguishes_failed_controls_and_does_not_follow_a_new_recipe(publication):
    text = (GUIDES / f"{CRITIC}.md").read_text()
    unified = text.split('<a name="family-unified"></a>')[1].split('<a name="family-', 1)[0]
    assert "1 of 3 passed" in unified
    assert re.findall(r"\[(PASS|FAIL)\]", unified) == ["PASS", "FAIL", "FAIL"]
    receipts = ROOT / "reports/forge/technique-receipts"
    cond_receipt = read_json(receipts / "714c06be0ae94f68a24fa9e4ebf3e928.json")
    cond_task, = cond_receipt["task_results"]
    cond_note = _result_note(
        "cap_cond_finite_sample_memorization",
        {
            "attempt_id": cond_receipt["attempt_id"],
            "status": cond_task["status"],
            "metrics": {"metrics": cond_task["metrics"]},
        },
    )
    assert "**small critic**" in cond_note and "**57.76** (limit 55)" in cond_note
    assert "**0.610** (limit 0.55)" in cond_note and "three consecutive" in cond_note
    small_receipt = read_json(receipts / "7ee2b0045b0b40729c20be71a55fc730.json")
    small_task, = small_receipt["task_results"]
    small_note = _result_note(
        "cap_small_batch_critic_generalization",
        {
            "attempt_id": small_receipt["attempt_id"],
            "status": small_task["status"],
            "metrics": {"metrics": small_task["metrics"]},
        },
    )
    assert "42.68 at the final check" in small_note
    assert _result_note("cap_cond_finite_sample_memorization", {"attempt_id": "new", "status": "FAIL"}) == ""
    assert _result_note("cap_small_batch_critic_generalization", {"attempt_id": "new", "status": "FAIL"}) == ""
    unified_cohort = next(
        cohort for fam, cohort in _selected_cohorts(publication["family_progress"]) if fam["id"] == "unified"
    )
    if unified_cohort["tasks"]["cap_cond_finite_sample_memorization"]["attempt_id"] == cond_receipt["attempt_id"]:
        assert cond_note in unified
    else:
        assert "**small critic**" not in unified and "**57.76** (limit 55)" not in unified
    if unified_cohort["tasks"]["cap_small_batch_critic_generalization"]["attempt_id"] == small_receipt["attempt_id"]:
        assert small_note in unified
    else:
        assert "42.68 at the final check" not in unified
    assert "Measurements retained" not in unified
    assert "Measurements retained" in text.split('<a name="family-axiom"></a>')[1].split('<a name="family-', 1)[0]


def test_worked_energy_correction_matches_the_frozen_task_subsets():
    reports = ROOT / "reports/forge"
    snapshot = read_json(reports / "technique-evidence/ced38a411fcb3e24f0fb0ff29bca83de0ab52cf00e253c86fdf24fe14d41ee84.json")
    selected, = snapshot["rows"]
    comparison = read_json(ROOT / snapshot["comparison_policy_projection"]["path"])
    joules = {}
    for attempt in selected["attempt_ids"]:
        receipt = read_json(reports / f"technique-receipts/{attempt}.json")
        assert receipt["candidate_revision"] == selected["candidate_revision"]
        for task in receipt["task_results"]:
            assert task["task_id"] not in joules
            joules[task["task_id"]] = task["cost"]["energy"]["joules_total"]
    tasks = {a["task"] for a in comparison["assignments"]}
    assert len(tasks) == 71 and len(joules) == 78
    assert math.fsum(joules[t] for t in tasks) / 1000 == pytest.approx(547.008018)
    assert math.fsum(joules.values()) / 1000 == pytest.approx(686.111288)
    report = (reports / "families/unified.md").read_text()
    if "548.84 kJ" in report:
        assert "71 revision 26 receipts total **547.01 kJ**" in report
