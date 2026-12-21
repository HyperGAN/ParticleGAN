"""Checks for the browser's path from mechanisms to measured evidence."""

import json
import shutil
import subprocess
from html import unescape
from pathlib import Path

import pytest

from scripts import build_docs_site

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs/portal/assets/javascripts/portal-leaderboard.js"


def _run_node(check, data=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to run the portal helpers")
    return subprocess.run(
        [node, "-e", "const portal = require(process.argv[1]);\n" + check, str(SCRIPT)],
        input=json.dumps(data),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def test_energy_sources_match_the_visible_scope_and_publication():
    _run_node("""
        const assert = require("node:assert/strict");
        const study = {evidence_scope: "study_energy_benchmark",
                       source_commit: "before-publication", source_file: "reports/test.json"};
        assert.equal(portal.hasOnlyStudyRecords([study]), true);
        assert.equal(portal.hasOnlyStudyRecords([]), false);
        assert.equal(portal.hasOnlyStudyRecords([study, {evidence_scope: "published_summary"}]), false);
        assert.equal(portal.energyReportHref({git_commit: "published"}, study),
                     "https://github.com/HyperGAN/ParticleGAN/blob/published/reports/test.json");
    """)


def test_mechanism_descriptions_and_context_do_not_count_as_passes():
    _run_node("""
        const assert = require("node:assert/strict");
        const family = {id: "example", candidate_id: "v2", source_digest: "current"};
        const law = {sub_laws: [{id: "law2_a", capabilities: ["critic"]}]};
        const cap = {
          id: "critic", title: "A < B",
          active_isolating_tasks: ["hit", "miss", "blocked", "partial", "old", "wrong", "unknown"]
        };
        const task = (task_id, status, changes) => ({
          family_id: "example", candidate_id: "v2", task_id, status, ...changes
        });
        const data = {
          capabilities: [cap],
          task_definitions: [
            {task_id: "hit", in_full_suite: true, capabilities: {isolates: ["critic"]}},
            {task_id: "context", in_full_suite: true, capabilities: {exercises: ["critic"]}},
            {task_id: "diagnostic", in_full_suite: false, capabilities: {isolates: ["critic"]}},
          ],
          tasks: [
            task("hit", "PASS"), task("miss", "FAIL"), task("context", "PASS"),
            task("blocked", "BLOCKED"), task("partial", "INCOMPLETE"),
            task("old", "PASS", {source_hash: "earlier"}),
            task("wrong", "PASS", {candidate_id: "v1"}),
            task("unknown", "PASS", {recorded_status: "UNKNOWN"}),
          ],
        };
        const summary = () => portal.lawEvidence(data, family, law)[0].summary;
        assert.equal(portal.mechanismLabel({status: "addressed"}), "Mechanism described");
        assert.equal(portal.statusBadgeClass("addressed"), "pg-badge-muted");
        assert.equal(portal.taskOutcome({status: "DIAG_PASS", recorded_status: "UNKNOWN"}), "NOT MEASURED");
        assert.equal(summary(), "1 of 7 passed · 1 failed · 1 blocked · 1 incomplete · 3 not measured · 1 contextual test in the suite");
        assert.equal(portal.measurementGaps({not_measured: 3, other_breakdown: {BLOCKED: 1}}),
                     "3 not measured · 1 blocked");
        cap.active_isolating_tasks = ["blocked", "partial", "unknown"];
        assert.equal(summary(), "No measured result · 1 blocked · 1 incomplete · 1 not measured · 1 contextual test in the suite");
        cap.active_isolating_tasks = [];
        assert.equal(summary(), "No active direct test · 1 contextual test in the suite");
        delete cap.active_isolating_tasks;
        assert.equal(summary(), "1 of 1 passed · 1 contextual test in the suite");
        assert.ok(portal.renderLawEvidence(data, family, law, "../").includes("A &lt; B"));
    """)


def test_law_questions_link_to_the_selected_family_in_each_capability_guide():
    payload = build_docs_site.build_portal_leaderboard_payload(ROOT, prefer_stdlib=True)
    links = json.loads(
        _run_node(
            """
        const data = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
        const links = data.families.map(family => data.laws.map(law =>
          portal.renderLawEvidence(data, family, law, "../../")
        ).join(""));
        console.log(JSON.stringify(links));
    """,
            payload,
        )
    )
    for capability in payload["capabilities"]:
        cid = capability["id"]
        guide = (ROOT / f"reports/forge/capabilities/{cid}.md").read_text(
            encoding="utf-8"
        )
        for family, html in zip(payload["families"], links, strict=True):
            anchor = "family-" + family["id"]
            assert f'href="../../capabilities/{cid}/#{anchor}"' in html
            assert f'name="{anchor}"' in guide or f'id="{anchor}"' in guide
            assert capability["question"] in unescape(html)
