"""Tests for Forge experiment docs, target-geometry SVGs, AST extraction, and Laws Hub."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import xml.etree.ElementTree as ET

import pytest

from experiments.forge.experiment_docs import (
    EXPERIMENTS_DIR_REL,
    LAWS_HUB_REL,
    TASK_DOCS_DIR_REL,
    _check_mermaid_balance,
    _summarize_cell_metrics,
    build_experiment_catalog,
    extract_python_annotations,
    load_laws_registry,
    render_experiment_page,
    validate_task_documentation,
    write_experiment_docs,
)
from experiments.forge.experiment_svg import BADGE_TEXT, render_task_svg
from experiments.forge.views import task_evaluation_fingerprint, task_execution_fingerprint
from scripts.check_repo_bloat import check_repo_bloat

ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT / "configs/forge/tasks"
EXPERIMENTS_DIR = ROOT / EXPERIMENTS_DIR_REL
ASSETS_DIR = EXPERIMENTS_DIR / "assets"
LAWS_HUB = ROOT / LAWS_HUB_REL

LINK_RE = re.compile(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(([^)\s]+)\)")
RAW_LATEX_CMD_RE = re.compile(r"\\(?:mathbb|nabla|operatorname|frac|lVert|rVert|lvert|rvert|sum|prod|int)\b")


def _all_base_task_paths() -> list[Path]:
    return sorted(TASKS_DIR.glob("*.json"))


def _md_anchors(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in re.findall(r"^#{1,6} (.*)$", text, flags=re.M):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    for html_id in re.findall(r'<a\s+(?:name|id)="([^"]+)"', text):
        anchors.add(html_id)
    return anchors


# Tasks intentionally added or revised in the 2026-11-28 Forge Experiment Suite Review
# (stationary replacements, scorer-fixes v2/timeout upgrades, roadmap adapters, and dead-pin cleanups).
REVIEW_20261128_REVISED_TASKS = frozenset({
    "bn_dcgan_rgb32_b256_diagnostic",
    "cgan_overlapping_classes",
    "clockfree_audit_measurement_v1",
    "ddgan_bimodal_chain_v2",
    "five_word_joint_hold_v2",
    "fl_law1_aniso_unequal_modes",
    "fl_law1_highd_rank_d32_v2",
    "fl_law1_noisy_atomic_codebook_v2",
    "fl_law2_groupnorm_and_vit_sprites_v2",
    "fl_law2_pure_adversarial_codim1",
    "fl_law3_highd_orphan_d32_v2",
    "fl_law41_trust_rare1pct_tanh",
    "fl_law42_deep_resbn_and_conv1x1_v2",
    "fl_law42_swap_deep_critic_16l",
    "fl_law44_two_scale_stationary",
    "gaussian1d_smoke_v2",
    "grid100_14k",
    "img_bars4_residual16_v2",
    "model_misgan_four_mode",
    "ring16_acquisition_v2",
    "ring16_bigan_continuous",
    "ring_extension_v2",
    "t3_iso_beyond_horizon_init",
    "t3_iso_scale_mass_8x",
    "vector_unequal_mass_v2",
})

# Tasks intentionally added in the 2026-11-29 Complete Law & Tier 1/2 Coverage update (rev 22).
REVIEW_20261129_NEW_TASKS = frozenset({
    "fl_law5a_masked_obs_recovery",
    "fl_law5b_intrinsic_subspace_d64",
})

# Tasks intentionally added in the 2026-11-30 Aligned Laws (Schema v2 / aligned-laws-v3 & v4) updates.
REVIEW_20261130_ALIGNED_LAWS_TASKS = frozenset({
    "fl_law1_chart_smooth_and_atomic",
    "fl_law2_dissip_codim1_v2",
    "fl_law2_deriv_gn_vit_sprites_v3",
    "fl_law2_deriv_smooth_vit",
    "fl_law3_obs_indep_mask_v2",
    "fl_law3_metric_intrinsic_d64_v2",
    "fl_law3_metric_orphan_d32_v3",
    "fl_law3_fiber_cond_and_bigan",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
    "fl_law4_cond_swap_deep_critic_v2",
    "fl_law4_cond_resbn_conv1x1_v3",
    "fl_law4_realize_width_trust_kreiss",
    "fl_law4_narrow_trust_kreiss",
    "fl_law4_bn_conv_stability",
    "fl_law4_cond_scale_shock_and_nvfp4",
    "fl_law5_energy_action_frontier",
})

# Tasks intentionally added in the 2026-12-01 Capability-Gap Toy Probes update (closing all 0-isolated blind spots).
REVIEW_20261201_CAPABILITY_PROBES = frozenset({
    "cap_curved_normal_dissipation",
    "cap_temporal_shock_and_cold_wakeup",
    "cap_pure_adversarial_rotation",
})

# Tasks intentionally added in the 2026-12-02 Probe & Host Defect Fixes update (v17).
REVIEW_20261202_PROBE_HOST_FIXES = frozenset({
    "fl_law4_cond_swap_deep_critic_v3",
    "model_misgan_four_mode_v2",
})

# Tasks intentionally added in the 2026-12-04 Finite-Sample Critic Memorization Capability Probe update (Law 2.4 / Principle C).
REVIEW_20261204_FINITE_SAMPLE_PROBE = frozenset({
    "cap_finite_sample_critic_memorization",
})

# Tasks intentionally added in the 2026-12-05 Global-Minima GAN Stretch update (exact 4-ReLU algebraic & HiGHS LP polytope).
REVIEW_20261205_GLOBAL_MINIMA_STRETCH = frozenset({
    "global_minima_algebraic_net",
    "global_minima_lp_polytope",
})

# Tasks intentionally added in the 2026-12-16 PR #748 Slider Coverage rev-27 update (Gaps 1-5 + Exp 7).
REVIEW_20261216_SLIDER_COVERAGE_REV27 = frozenset({
    "cap_cond_carrier_lockdown",
    "cap_cond_fiber_bipolar_det",
    "cap_cond_secant_and_thermal",
    "cap_highd_cond_fiber_bank",
    "cap_cond_finite_sample_memorization",
    "cap_small_batch_critic_generalization",
    "slider_adapter_combined_stretch",
})

# Tasks intentionally added in the 2026-12-21 3D-Tensor & Sequence-Transformer rev-28 update.
REVIEW_20261221_SEQ3D_REV28 = frozenset({
    "cap_3d_tensor_reshape_and_op_parity",
    "cap_3d_discrete_cond_diversity",
    "cap_3d_transformer_margin_saturation",
    "cap_3d_sparse_critic_revival",
    "cap_3d_discrete_thermal_settling",
    "cap_3d_seq_probe_efficiency",
    "cap_3d_small_strata_dispersion",
    "cap_3d_mixed_cond_stratum_scaling",
    "seq3d_bytegan_transformer_stretch",
})


# Independently registered diagnostics outside the reviewed 90-task cohort.
POST_AUDIT_DIAGNOSTICS = {
    "cap_paired_scale_critic", "matched_hex_codebook_noise", "cap_encoder_posterior_odds",
    "cap_pareto_conflict", "interp_paired_arc", "mixed_derivative_r1r2",
    "operator_parity_residual_rmsnorm_v1", "rotated_critic_mode_recovery",
    "functional_trust_trajectory", "two_player_balance_windows",
    "cpu_update_overhead", "grid25_energy_to_quality",
}


def test_all_base_tasks_preserve_fingerprints_and_bytes_vs_develop():
    """Every retained unchanged base task keeps identical execution/evaluation fingerprints (and raw bytes) vs develop."""
    base_ref = None
    for candidate_ref in ("develop", "origin/develop"):
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{candidate_ref}^{{commit}}"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode == 0:
            base_ref = candidate_ref
            break
    if base_ref is None:
        pytest.skip("develop ref unavailable in detached/shallow CI checkout")
    task_paths = _all_base_task_paths()
    task_ids = {path.stem for path in task_paths}
    assert POST_AUDIT_DIAGNOSTICS <= task_ids
    assert len(task_ids - POST_AUDIT_DIAGNOSTICS) == 107
    checked = 0
    for path in task_paths:
        rel = path.relative_to(ROOT).as_posix()
        current_bytes = path.read_bytes()
        current = json.loads(current_bytes.decode("utf-8"))
        assert task_execution_fingerprint(current)
        assert task_evaluation_fingerprint(current)
        if (
            path.stem in REVIEW_20261128_REVISED_TASKS
            or path.stem in REVIEW_20261129_NEW_TASKS
            or path.stem in REVIEW_20261130_ALIGNED_LAWS_TASKS
            or path.stem in REVIEW_20261201_CAPABILITY_PROBES
            or path.stem in REVIEW_20261202_PROBE_HOST_FIXES
            or path.stem in REVIEW_20261204_FINITE_SAMPLE_PROBE
            or path.stem in REVIEW_20261205_GLOBAL_MINIMA_STRETCH
            or path.stem in REVIEW_20261216_SLIDER_COVERAGE_REV27
            or path.stem in REVIEW_20261221_SEQ3D_REV28
            or path.stem == "grid25_convergence_efficiency"
            or path.stem in POST_AUDIT_DIAGNOSTICS
        ):
            continue
        dev_bytes = subprocess.check_output(["git", "show", f"{base_ref}:{rel}"], cwd=ROOT)
        dev_task = json.loads(dev_bytes.decode("utf-8"))
        assert task_execution_fingerprint(current) == task_execution_fingerprint(dev_task), rel
        assert task_evaluation_fingerprint(current) == task_evaluation_fingerprint(dev_task), rel
        assert hashlib.sha256(current_bytes).hexdigest() == hashlib.sha256(dev_bytes).hexdigest(), rel
        checked += 1
    assert checked == 38


def test_all_base_pages_svgs_and_sidecars_exist_and_are_valid():
    from experiments.forge.__main__ import parser

    cli = parser()
    tasks = [json.loads(p.read_text(encoding="utf-8")) for p in _all_base_task_paths()]
    assert tasks
    assert (EXPERIMENTS_DIR / "README.md").is_file()
    assert LAWS_HUB.is_file()

    sizes: list[int] = []
    for task in tasks:
        tid = task["id"]
        md_path = EXPERIMENTS_DIR / f"{tid}.md"
        svg_path = ASSETS_DIR / f"{tid}.svg"
        sidecar_path = ROOT / TASK_DOCS_DIR_REL / f"{tid}.json"
        assert md_path.is_file(), f"missing page for {tid}"
        assert svg_path.is_file(), f"missing svg for {tid}"
        assert sidecar_path.is_file(), f"missing task-documentation sidecar for {tid}"

        svg_text = svg_path.read_text(encoding="utf-8")
        sizes.append(len(svg_text.encode("utf-8")))
        root_el = ET.fromstring(svg_text)
        assert root_el.tag.endswith("svg")
        assert BADGE_TEXT in "".join(root_el.itertext()), f"{tid}.svg missing schematic badge"

        md_text = md_path.read_text(encoding="utf-8")
        instructions = re.split(r"## (?:Reproduce This Experiment|Inspect the task)", md_text, 1)[1]
        instructions = instructions.split("## Annotation Provenance", 1)[0]
        if tid == "cap_cond_finite_sample_memorization":
            assert "## Inspect the task and plan" in md_text
            assert "plan unified-v22 --view discriminator_stability" in instructions
            assert "without training" in instructions
            table = md_text.split("| Family | Selected Candidate |", 1)[1]
            assert table.index("**FAIL**") < table.index("`NOT MEASURED`")
        calls = re.findall(r"^python -m experiments\.forge (.+)$", instructions, re.M)
        assert calls
        for call in calls:
            cli.parse_args(shlex.split(call.partition(" | ")[0]))
        readout = task.get("research_artifacts", {}).get("readout")
        if readout:
            assert (ROOT / readout).resolve() in {
                (md_path.parent / href).resolve() for href in LINK_RE.findall(instructions)
            }
        assert f"assets/{tid}.svg" in md_text
        assert "## Visual Schematic" in md_text
        assert "## Protocol & Architecture Diagram" in md_text
        assert "## Task Contract & Numerical Gates" in md_text
        assert "## Recorded Family Results" in md_text
        assert "## Annotation Provenance" in md_text
        assert not _check_mermaid_balance(md_text), f"mermaid error in {tid}.md"

    # Keep SVGs crisp and lightweight (median <= 6.5 KB, max <= 12 KB)
    sizes.sort()
    assert sizes[len(sizes) // 2] <= 6500, f"median SVG too large: {sizes[len(sizes) // 2]}"
    assert max(sizes) <= 12000, f"max SVG too large: {max(sizes)}"


def test_sublaw_questions_and_theory_follow_the_tasks_actual_capabilities():
    """Siblings can ask different questions, even under the same law or in the same test."""
    catalog = build_experiment_catalog(ROOT)
    questions = json.loads((ROOT / "docs/capability-questions.json").read_text())
    caps = {c["id"]: c for c in catalog["capabilities_registry"]["capabilities"]}
    sublaws = {
        sub["id"]: (law, sub)
        for law in catalog["laws_registry"]["laws"] for sub in law.get("sub_laws", [])
    }
    seen = set()
    for entry in catalog["experiments"].values():
        page = render_experiment_page(ROOT, entry, catalog)
        section = page.split("## Laws & Edge Cases Targeted", 1)[1].split("\n## ", 1)[0]
        for sid in entry["derived_sub_laws"]:
            parent, sub = sublaws[sid]
            row = next(line for line in section.splitlines() if f"LAWS_HUB.md#{sid})" in line)
            seen.add(sid)
            assert parent["question"] not in row
            if sub.get("question"):
                assert sub["question"] in row
                continue
            expected = set()
            for role in ("isolates", "exercises"):
                bound = set(entry["capabilities"][role]).intersection(sub["capabilities"])
                for cid in bound:
                    prompt = f"[{questions[cid]['question']}](../capabilities/{cid}.md)"
                    assert prompt in row.split(f"`{role.capitalize()}`", 1)[1].split(" · `", 1)[0]
                    expected.update(caps[cid]["theory_anchors"])
            assert expected and all(row.count(target) == 1 for target in expected)
            if sid == "law2_gen":
                assert "Can the critic generalize beyond its training examples?" in row
                assert "#principle-c-empirical-generalization" in row
    assert seen == sublaws.keys()


def test_svg_generation_is_deterministic():
    task = json.loads((TASKS_DIR / "fl_law1_aniso_unequal_modes.json").read_text(encoding="utf-8"))
    doc = json.loads((ROOT / TASK_DOCS_DIR_REL / "fl_law1_aniso_unequal_modes.json").read_text(encoding="utf-8"))
    first = render_task_svg(task, doc)
    second = render_task_svg(task, doc)
    assert first == second
    assert BADGE_TEXT in "".join(ET.fromstring(first).itertext())


def test_failed_gate_summary_keeps_all_bounds_even_when_the_final_check_passed():
    task_id = "cap_cond_finite_sample_memorization"
    bounds = "arm_b_feature_fid <= 55.0, arm_b_r_v <= 0.55"
    cell = {
        "task_id": task_id,
        "status": "FAIL",
        "reason": f"failed {task_id} thresholds: {bounds}",
        "metrics": {"final_min_margin": 0.1, "suffix_min_margin": -0.1},
    }
    assert bounds in _summarize_cell_metrics(cell)


def test_generated_markdown_has_safe_mermaid_math_and_resolving_links():
    md_files = sorted(EXPERIMENTS_DIR.glob("*.md")) + [LAWS_HUB]
    task_pages = {EXPERIMENTS_DIR / (p.stem + ".md") for p in _all_base_task_paths()}
    assert set(md_files) == task_pages | {EXPERIMENTS_DIR / "README.md", LAWS_HUB}
    anchor_cache: dict[Path, set[str]] = {}
    broken_links: list[str] = []
    math_issues: list[str] = []

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        # A numerical failure should take the reader to the measured task
        # inside the selected cohort, even on pages with several cohorts.
        results = text.partition("## Recorded Family Results")[2].split("\n##", 1)[0]
        for row in results.splitlines():
            if "| **FAIL** |" in row and "../families/" in row:
                assert f"-experiment-{md_path.stem})" in row, row
        # Check Mermaid balance & no raw brackets inside quoted node labels
        assert not _check_mermaid_balance(text), md_path.name
        for block in re.findall(r"```mermaid\n(.*?)```", text, flags=re.S):
            for quoted in re.findall(r'"([^"]*)"', block):
                assert "[" not in quoted and "]" not in quoted, f"raw brackets in Mermaid label in {md_path.name}: {quoted}"

        # Strip fenced code blocks and inline code spans before checking math & links
        stripped = re.sub(r"```.*?```", "", text, flags=re.S)
        no_code = re.sub(r"`[^`\n]+`", "", stripped)
        if r"\(" in no_code or r"\[" in no_code:
            math_issues.append(f"{md_path.name}: unsupported \\( or \\[ delimiter")
        if RAW_LATEX_CMD_RE.search(no_code):
            # Only flag if outside $...$
            without_math = re.sub(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$", "", no_code)
            if RAW_LATEX_CMD_RE.search(without_math):
                math_issues.append(f"{md_path.name}: raw LaTeX command outside math")
        for line in no_code.splitlines():
            if line.strip().startswith("|") and "$" in line:
                for span in re.findall(r"\$([^$\n]+)\$", line):
                    if "|" in span:
                        math_issues.append(f"{md_path.name}: pipe inside table math")

        # Verify every relative link and anchor resolves
        for target in LINK_RE.findall(stripped):
            if re.match(r"^[a-z]+:", target):
                continue
            file_part, _, anchor = target.partition("#")
            dest = (md_path.parent / file_part).resolve() if file_part else md_path.resolve()
            if not dest.exists():
                broken_links.append(f"{md_path.name} -> {target}")
                continue
            if anchor and dest.suffix == ".md":
                if dest not in anchor_cache:
                    anchor_cache[dest] = _md_anchors(dest)
                if anchor not in anchor_cache[dest]:
                    broken_links.append(f"{md_path.name} -> {target} (missing anchor #{anchor})")

    assert not math_issues, math_issues[:10]
    assert not broken_links, broken_links[:10]


def test_ast_extractor_reads_experiment_doc_and_docstring_without_executing(tmp_path: Path):
    fixture = tmp_path / "sample_host.py"
    fixture.write_text(
        '"""Synthetic host fixture for read-only AST extraction."""\n'
        "SCALE_VAL = 3.0\n"
        'EXPERIMENT_DOC = {"title": "Synthetic Probe", "laws": ["law1"], "edge_cases": ["demo"], '
        '"intuition": "Tests AST extraction.", "failure_mode": "Executes module."}\n'
        'SPECS = {"demo_task": {"bound": SCALE_VAL, "steps": 100}}\n'
        'THRESHOLDS = {"demo_task": [["hq", ">=", 0.9]]}\n'
        'raise RuntimeError("AST extractor must never execute Python files")\n',
        encoding="utf-8",
    )
    info = extract_python_annotations(fixture)
    assert info["docstring"] == "Synthetic host fixture for read-only AST extraction."
    assert info["experiment_doc"]["title"] == "Synthetic Probe"
    assert info["specs"]["demo_task"]["bound"] == 3.0
    assert info["thresholds"]["demo_task"] == [["hq", ">=", 0.9]]
    assert set(info["extracted_symbols"]) >= {"__doc__", "EXPERIMENT_DOC", "SPECS", "THRESHOLDS"}

    # Also verify real SHA-256-pinned repo file parses read-only cleanly
    real_info = extract_python_annotations(ROOT / "benchmarks/toy_audit/api_four_laws_123.py")
    assert "SPECS" in real_info["extracted_symbols"]
    assert "THRESHOLDS" in real_info["extracted_symbols"]
    assert "fl_law1_aniso_unequal_modes" in real_info["specs"]


def test_dynamic_laws_registry_and_inline_task_documentation(tmp_path: Path):
    """Laws Hub and catalog dynamically read configs/forge/laws.json and inline task['documentation']."""
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs/four-laws.md").write_text("# Laws\n\n### Law X — Evolving Principle\n", encoding="utf-8")
    (tmp_path / "configs/forge/tasks").mkdir(parents=True)
    (tmp_path / "configs/forge/family-documentation").mkdir(parents=True)
    (tmp_path / "reports/forge/families").mkdir(parents=True)
    (tmp_path / "reports/forge/families/demo.md").write_text("# Demo\n", encoding="utf-8")

    laws_payload = {
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Test evolving epigraph.",
        "epistemic_note": "Laws may be refined or replaced.",
        "doc_path": "docs/four-laws.md",
        "laws": [
            {
                "id": "law_x",
                "short_label": "Law X",
                "title": "Evolving Principle",
                "domain_level": "Evolving Level",
                "question": "Does the evolving registry work without hardcoding?",
                "doc_anchor": "law-x--evolving-principle",
                "status": "provisional",
                "sub_laws": [{"id": "law_x1", "short_label": "Law X.1", "title": "Sub-Principle", "doc_anchor": "law-x--evolving-principle"}],
            }
        ],
    }
    (tmp_path / "configs/forge/laws.json").write_text(json.dumps(laws_payload), encoding="utf-8")
    (tmp_path / "configs/forge/family-documentation/demo.json").write_text(
        json.dumps({
            "family": "demo",
            "title": "Demo Family",
            "law_mechanisms": {
                "law_x": {"status": "addressed", "mechanism": "Adaptive Chart", "known_limits": "None yet"}
            },
        }),
        encoding="utf-8",
    )
    inline_task = {
        "schema_version": 1,
        "id": "inline_demo_task",
        "adapter": "transfer_vector",
        "execution": {"steps": 100, "prior": {"kind": "mog", "sigma": 0.05, "standardize": False}},
        "evaluation": {"kind": "transfer_sustained", "thresholds": [["hq", ">=", 0.9]]},
        "resources": {"gpus": 0},
        "requires_capabilities": [],
        "dependencies": [],
        "documentation": {
            "title": "Inline Documented Future Task",
            "laws": ["law_x1"],
            "edge_cases": ["future-inline"],
            "intuition": "Verifies inline task documentation support for new unpinned tasks.",
            "failure_mode": "Fails when inline docs are ignored.",
            "protocol_notes": "Inline fixture.",
            "diagram_kind": "gaussian_mixture_2d",
            "custom_mermaid": None,
        },
    }
    (tmp_path / "configs/forge/tasks/inline_demo_task.json").write_text(json.dumps(inline_task), encoding="utf-8")

    loaded = load_laws_registry(tmp_path)
    assert loaded["laws"][0]["id"] == "law_x"

    summary = write_experiment_docs(tmp_path)
    assert summary["experiment_count"] == 1
    assert summary["svg_count"] == 1

    hub_text = (tmp_path / LAWS_HUB_REL).read_text(encoding="utf-8")
    assert "Law X — Evolving Principle" in hub_text
    assert "Law X.1: Sub-Principle" in hub_text
    assert "Adaptive Chart" in hub_text
    assert "inline_demo_task" in hub_text
    assert "Test evolving epigraph." in hub_text


def test_dcgan_r256_renders_scaling_metrics_and_repo_bloat_passes():
    catalog = build_experiment_catalog(ROOT)
    assert set(catalog["experiments"]) == {p.stem for p in _all_base_task_paths()}
    assert catalog["full_suite_count"] == 86
    assert catalog["unimplemented_backlog_count"] == 0
    r256 = (EXPERIMENTS_DIR / "dcgan_performance_r256.md").read_text(encoding="utf-8")
    assert "Median ms/step" in r256
    assert "Peak Allocated MiB" in r256
    hub = LAWS_HUB.read_text(encoding="utf-8")
    assert "# Experiments, capabilities and working theory" in hub
    assert "explore-particlegan-by-laws" in _md_anchors(LAWS_HUB)
    assert "experiments/cap_finite_sample_critic_memorization.md" in hub.split("## Current Laws Overview")[0]
    assert "docs/four-laws.md" not in hub.split("## Current Laws Overview")[0]
    assert "## Aligned Laws v5 Diagnostic Leaderboard (NVIDIA RTX A6000 Cohort)" in hub
    assert "**17/17**" in hub
    assert "## Four Laws Adherence v2 Diagnostic Leaderboard (NVIDIA L4 Cohort)" in hub
    assert "`axiom-v4`" in hub
    fl_page = (EXPERIMENTS_DIR / "fl_law41_trust_rare1pct_tanh.md").read_text(encoding="utf-8")
    assert "### Four Laws Adherence Diagnostic Receipts (Separate Cohort)" in fl_page
    assert "NVIDIA L4" in fl_page
    assert "NVIDIA RTX A6000" in fl_page
    bloat = check_repo_bloat(ROOT)
    assert bloat["passed"], bloat["new_violations"]


def test_capability_law_deduction_rendering_blind_spots_and_disintermediation(tmp_path: Path):
    """Capabilities drive dynamic Law/Principle deduction, isolates vs exercises rendering, and blind spots."""
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "docs/four-laws.md").write_text(
        "# Laws\n\n## Law A — Alpha\n\n## Law B — Beta\n\n## Law C — Gamma\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/theory-laws.md").write_text(
        "# Laws of Adversarial Generative Learning\n\n"
        "### Principle A (`gauge-invariance`) — Coordinate Invariance\n\n"
        "### 3.1 [`alpha-domain`] Alpha Domain\n\n"
        "### 3.2 [`beta-domain`] Beta Domain\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/theory-learnings.md").write_text("# Empirical Learnings\n", encoding="utf-8")
    (tmp_path / "docs/forge-capabilities.md").write_text("# Problem-Side Capabilities\n", encoding="utf-8")
    (tmp_path / "reports/forge/families").mkdir(parents=True)
    (tmp_path / "reports/forge/technique-inventory.md").write_text("# Leaderboard\n", encoding="utf-8")
    (tmp_path / "reports/forge/problems.md").write_text("# Problems\n", encoding="utf-8")
    (tmp_path / "configs/forge/tasks").mkdir(parents=True)

    caps_payload = {
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "doc_path": "docs/forge-capabilities.md",
        "description": "Synthetic capabilities catalog.",
        "capabilities": [
            {
                "id": "recover_alpha_geometry",
                "title": "Recover Alpha Geometry",
                "description": "Problem-side demand for alpha local geometry recovery.",
                "domain_scope": "generative",
                "primary_observables": ["alpha_error"],
                "bypass_risks": ["direct_bypass"],
                "theory_anchors": ["docs/theory-laws.md#31-alpha-domain-alpha-domain"],
            },
            {
                "id": "sustain_beta_dissipation",
                "title": "Sustain Beta Dissipation",
                "description": "Problem-side demand for beta equilibrium dissipation.",
                "domain_scope": "adversarial",
                "primary_observables": ["beta_curvature"],
                "bypass_risks": ["direct_ot_bypass"],
                "theory_anchors": ["docs/theory-laws.md#32-beta-domain-beta-domain"],
            },
            {
                "id": "filter_untested_shock",
                "title": "Filter Untested Shock",
                "description": "Problem-side demand currently unprobed in the suite.",
                "domain_scope": "general_dl",
                "primary_observables": ["shock_recovery"],
                "bypass_risks": [],
                "theory_anchors": ["docs/theory-laws.md#32-beta-domain-beta-domain"],
            },
        ],
    }
    (tmp_path / "configs/forge/capabilities.json").write_text(json.dumps(caps_payload), encoding="utf-8")

    laws_payload = {
        "schema_version": 2,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Capability disintermediation epigraph.",
        "epistemic_note": "Living taxonomy note.",
        "doc_path": "docs/four-laws.md",
        "variational_principle": {
            "name": "Synthetic Work Factorization",
            "equation_latex": "E \\sim A \\cdot B",
            "scope_note": "Conceptual.",
            "factors": {"alpha_factor": "Law A", "beta_factor": "Law B"},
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
                "question": "Are updates invariant to orthogonal/scale reparameterizations?",
                "doc_path": "docs/theory-laws.md",
                "doc_anchor": "principle-a-gauge-invariance--coordinate-invariance",
                "capabilities": ["recover_alpha_geometry"],
            }
        ],
        "laws": [
            {
                "id": "law_a",
                "short_label": "Law A",
                "title": "Alpha",
                "domain_level": "Alpha Level",
                "action_factor": "alpha_factor",
                "question": "Does the learner recover alpha geometry?",
                "doc_anchor": "law-a--alpha",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "law_a1",
                        "short_label": "Law A.1",
                        "title": "Alpha Sub-Law",
                        "doc_anchor": "law-a--alpha",
                        "supersedes": [],
                        "capabilities": ["recover_alpha_geometry"],
                    }
                ],
            },
            {
                "id": "law_b",
                "short_label": "Law B",
                "title": "Beta",
                "domain_level": "Beta Level",
                "action_factor": "beta_factor",
                "question": "Does the learner sustain beta dissipation?",
                "doc_anchor": "law-b--beta",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "law_b1",
                        "short_label": "Law B.1",
                        "title": "Beta Dissipation Sub-Law",
                        "doc_anchor": "law-b--beta",
                        "supersedes": [],
                        "capabilities": ["sustain_beta_dissipation"],
                    },
                    {
                        "id": "law_b2",
                        "short_label": "Law B.2",
                        "title": "Beta Shock Sub-Law",
                        "doc_anchor": "law-b--beta",
                        "supersedes": [],
                        "capabilities": ["filter_untested_shock"],
                    },
                ],
            },
        ],
    }
    (tmp_path / "configs/forge/laws.json").write_text(json.dumps(laws_payload), encoding="utf-8")

    # Task 1 declares ONLY capabilities (no explicit "laws" field).
    task_iso = {
        "schema_version": 1,
        "id": "probe_alpha_iso",
        "adapter": "transfer_vector",
        "execution": {"steps": 100, "prior": {"kind": "mog", "sigma": 0.05, "standardize": False}},
        "evaluation": {"kind": "transfer_sustained", "thresholds": [["hq", ">=", 0.9]]},
        "resources": {"gpus": 0},
        "requires_capabilities": [],
        "dependencies": [],
        "documentation": {
            "title": "Alpha Isolating Probe",
            "capabilities": {
                "isolates": ["recover_alpha_geometry"],
                "exercises": ["sustain_beta_dissipation"],
            },
            "edge_cases": ["alpha-iso"],
            "intuition": "Isolates alpha geometry while exercising beta dissipation.",
            "failure_mode": "Fails alpha metric recovery.",
            "protocol_notes": "Synthetic isolating fixture.",
            "diagram_kind": "gaussian_mixture_2d",
            "custom_mermaid": None,
        },
    }
    # Task 2 is compound/contextual (empty isolates, non-empty exercises).
    task_ctx = {
        "schema_version": 1,
        "id": "compound_beta_ctx",
        "adapter": "transfer_vector",
        "execution": {"steps": 100, "prior": {"kind": "mog", "sigma": 0.05, "standardize": False}},
        "evaluation": {"kind": "transfer_sustained", "thresholds": [["hq", ">=", 0.9]]},
        "resources": {"gpus": 0},
        "requires_capabilities": [],
        "dependencies": [],
        "documentation": {
            "title": "Compound Beta Contextual Task",
            "capabilities": {
                "isolates": [],
                "exercises": ["sustain_beta_dissipation"],
            },
            "edge_cases": ["compound-ctx"],
            "intuition": "Exercises beta dissipation in a bypassable compound setting.",
            "failure_mode": "Direct bypass hides critic dissipation deficit.",
            "protocol_notes": "Synthetic contextual fixture.",
            "diagram_kind": "gaussian_mixture_2d",
            "custom_mermaid": None,
        },
    }
    (tmp_path / "configs/forge/tasks/probe_alpha_iso.json").write_text(json.dumps(task_iso), encoding="utf-8")
    (tmp_path / "configs/forge/tasks/compound_beta_ctx.json").write_text(json.dumps(task_ctx), encoding="utf-8")

    # Negative validation controls on capabilities block.
    with pytest.raises(ValueError, match="overlap"):
        validate_task_documentation(
            {
                "title": "Bad",
                "laws": [],
                "capabilities": {"isolates": ["recover_alpha_geometry"], "exercises": ["recover_alpha_geometry"]},
                "edge_cases": [],
                "intuition": "x",
                "failure_mode": "y",
            },
            valid_capability_ids={"recover_alpha_geometry"},
        )
    with pytest.raises(ValueError, match="unknown"):
        validate_task_documentation(
            {
                "title": "Bad",
                "laws": [],
                "capabilities": {"isolates": ["nonexistent_cap"], "exercises": []},
                "edge_cases": [],
                "intuition": "x",
                "failure_mode": "y",
            },
            valid_capability_ids={"recover_alpha_geometry"},
        )

    write_experiment_docs(tmp_path)
    hub_text = (tmp_path / LAWS_HUB_REL).read_text(encoding="utf-8")
    iso_page = (tmp_path / EXPERIMENTS_DIR_REL / "probe_alpha_iso.md").read_text(encoding="utf-8")
    ctx_page = (tmp_path / EXPERIMENTS_DIR_REL / "compound_beta_ctx.md").read_text(encoding="utf-8")

    # Experiment pages display Problem Capabilities (Isolates vs Exercises) + derived Laws & Principles.
    assert "## Problem Capabilities" in iso_page
    assert "### Isolates (Discriminating)" in iso_page
    assert "### Exercises (Contextual)" in iso_page
    assert "recover_alpha_geometry" in iso_page
    assert "sustain_beta_dissipation" in iso_page
    assert "Law A.1" in iso_page and "`Isolates`" in iso_page
    assert "Law B.1" in iso_page and "`Exercises`" in iso_page
    assert "gauge-invariance" in iso_page
    assert "compound or contextual task" in ctx_page

    # LAWS_HUB displays Problem-Side Capabilities & Coverage table, blind spots, principles, and Isolates vs Exercises.
    assert "## Problem-Side Capabilities & Coverage" in hub_text
    assert "Coverage Blind Spots (2 capabilities with 0 isolating experiments)" in hub_text
    assert "**BLIND SPOT (0 isolated)**" in hub_text
    assert "**BLIND SPOT (0 isolated, 0 exercised)**" in hub_text
    assert "## Cross-Cutting Mathematical Principles" in hub_text
    assert "### Coordinate & Gauge Invariance (`gauge-invariance`)" in hub_text
    assert "| [`probe_alpha_iso`](experiments/probe_alpha_iso.md) — Alpha Isolating Probe | **Isolates** |" in hub_text
    assert "| [`probe_alpha_iso`](experiments/probe_alpha_iso.md) — Alpha Isolating Probe | Exercises |" in hub_text
    assert "| [`compound_beta_ctx`](experiments/compound_beta_ctx.md) — Compound Beta Contextual Task | Exercises |" in hub_text

    # Verify all generated relative links and anchors resolve cleanly.
    anchor_cache: dict[Path, set[str]] = {}
    for md_path in sorted((tmp_path / EXPERIMENTS_DIR_REL).glob("*.md")) + [tmp_path / LAWS_HUB_REL]:
        stripped = re.sub(r"```.*?```", "", md_path.read_text(encoding="utf-8"), flags=re.S)
        for target in LINK_RE.findall(stripped):
            if re.match(r"^[a-z]+:", target):
                continue
            file_part, _, anchor = target.partition("#")
            dest = (md_path.parent / file_part).resolve() if file_part else md_path.resolve()
            assert dest.exists(), f"{md_path.name} -> {target}"
            if anchor and dest.suffix == ".md":
                if dest not in anchor_cache:
                    anchor_cache[dest] = _md_anchors(dest)
                assert anchor in anchor_cache[dest], f"{md_path.name} -> {target} missing #{anchor}"

    # Disintermediation proof: move recover_alpha_geometry to a brand-new Law C in laws.json
    # WITHOUT touching any task file, and confirm LAWS_HUB + experiment page re-derive automatically.
    laws_payload["variational_principle"]["factors"]["gamma_factor"] = "Law C"
    laws_payload["laws"][0]["sub_laws"][0]["capabilities"] = []
    laws_payload["laws"].append(
        {
            "id": "law_c",
            "short_label": "Law C",
            "title": "Gamma",
            "domain_level": "Gamma Level",
            "action_factor": "gamma_factor",
            "question": "Does the newly split Law C capture alpha geometry?",
            "doc_anchor": "law-c--gamma",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law_c1",
                    "short_label": "Law C.1",
                    "title": "Gamma Sub-Law",
                    "doc_anchor": "law-c--gamma",
                    "supersedes": [],
                    "capabilities": ["recover_alpha_geometry"],
                }
            ],
        }
    )
    (tmp_path / "configs/forge/laws.json").write_text(json.dumps(laws_payload), encoding="utf-8")

    write_experiment_docs(tmp_path)
    hub_after = (tmp_path / LAWS_HUB_REL).read_text(encoding="utf-8")
    iso_after = (tmp_path / EXPERIMENTS_DIR_REL / "probe_alpha_iso.md").read_text(encoding="utf-8")
    assert "## Law C — Gamma" in hub_after
    assert "### Experiments Probing or Falsifying Law C (1)" in hub_after
    assert "### Experiments Probing or Falsifying Law A (0)" in hub_after
    assert "Law C.1" in iso_after
    assert "Law A.1" not in iso_after


def test_explicit_reproduction_study_targets_candidate_and_task_in_scope():
    from experiments.forge.experiment_docs import _reproduction_study

    name = "axiom-operator-parity-reproduction-v1"
    task = json.loads((TASKS_DIR / "operator_parity_residual_rmsnorm_v1.json").read_text())
    assignments = [{"view": "operator_realization_diagnostic", "tier": 1}]
    assert _reproduction_study(ROOT, task, assignments) == {
        "candidate": "axiom-v1", "id": name, "device": "cpu", "path": f"configs/forge/studies/{name}.json",
    }
    with pytest.raises(ValueError, match="must be ready and include the task"):
        _reproduction_study(ROOT, task, [{"view": "another-view", "tier": 1}])
    with pytest.raises(ValueError, match="must be ready and include the task"):
        _reproduction_study(ROOT, task, [{"view": "operator_realization_diagnostic", "tier": 2}])
    task["research_artifacts"]["study"] = f"unrelated/{name}.json"
    with pytest.raises(ValueError, match="invalid research_artifacts.study"):
        _reproduction_study(ROOT, task, assignments)
