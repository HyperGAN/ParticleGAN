"""Validation tests for Aligned Laws (Schema v2), docs, sidecars, aligned-laws-v3 view, and cohort energy gates."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch

from experiments.forge import (
    aligned_laws_adapter,
    energy,
    experiment_docs,
    family_documentation,
    hf_publish,
    laws_registry,
    views,
)
from experiments.forge.contracts import atomic_json
from scripts import build_docs_site
from scripts.four_laws_audit.p9_verify_receipts import audit_four_laws_links

ROOT = Path(__file__).resolve().parents[1]
FOUR_LAWS_DOC = ROOT / "docs/four-laws.md"
GLOSSARY_DOC = ROOT / "RESEARCH_GLOSSARY.md"

EXPECTED_TOP_LAWS = ("law1", "law2", "law3", "law4", "law5")
EXPECTED_SUB_LAWS = (
    "law1_metric",
    "law1_chart",
    "law2_slope",
    "law2_dissip",
    "law2_deriv",
    "law3_obs",
    "law3_metric",
    "law3_fiber",
    "law4_realize",
    "law4_cond",
    "law4_game",
    "law5_step",
    "law5_action",
)
EXPECTED_LEGACY_ALIASES = {
    "law1a": ["law1_metric"],
    "law1b": ["law1_chart"],
    "law3a": ["law3_metric"],
    "law3b": ["law3_fiber"],
    "law4_1": ["law4_realize"],
    "law4_2": ["law4_cond"],
    "law4_3": ["law4_realize"],
    "law4_4": ["law4_cond"],
    "law4_5": ["law4_game"],
    "law5a": ["law3_obs"],
    "law5b": ["law3_metric"],
    "law5c": ["law3_fiber"],
}


def _github_heading_slugs(markdown_text: str) -> set[str]:
    stripped = re.sub(r"```.*?```", "", markdown_text, flags=re.S)
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in re.findall(r"^#{1,6} (.*)$", stripped, flags=re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def test_schema_v2_registry_structure_aliases_and_energy_policy() -> None:
    summary = laws_registry.validate_laws_registry(ROOT)
    assert summary == {
        "status": "valid",
        "schema_version": 2,
        "epistemic_status": "provisional_evolving",
        "laws": 5,
        "sub_laws": 13,
    }
    data = laws_registry.load_laws(ROOT)
    assert data is not None
    assert tuple(laws_registry.top_level_law_ids(ROOT)) == EXPECTED_TOP_LAWS
    assert [law["id"] for law in laws_registry.active_laws(ROOT)] == list(EXPECTED_TOP_LAWS)
    assert laws_registry.provisional_laws(ROOT) == []

    all_ids = laws_registry.all_law_ids(ROOT)
    assert len(all_ids) == len(set(all_ids)) == 18
    sub_ids = [sub["id"] for law in data["laws"] for sub in law["sub_laws"]]
    assert tuple(sub_ids) == EXPECTED_SUB_LAWS

    # Retire duplicate law3b === law5c via explicit legacy_aliases without colliding with active IDs
    assert data["legacy_aliases"] == EXPECTED_LEGACY_ALIASES
    assert not (set(data["legacy_aliases"]) & set(all_ids))
    assert laws_registry.resolve_law_id(ROOT, "law3b") == ["law3_fiber"]
    assert laws_registry.resolve_law_id(ROOT, "law5c") == ["law3_fiber"]
    assert laws_registry.resolve_law_id(ROOT, "law5a") == ["law3_obs"]
    assert laws_registry.resolve_law_id(ROOT, "law1_metric") == ["law1_metric"]
    with pytest.raises(ValueError, match="unknown law"):
        laws_registry.resolve_law_id(ROOT, "nonexistent_law")

    # Variational principle & energy policy
    vp = data["variational_principle"]
    assert "Minimum-Action" in vp["name"]
    assert "NOT" in vp["scope_note"]
    assert set(vp["factors"]) == {
        "chart_action",
        "force_dissipation",
        "information_floor",
        "dynamical_conversion",
        "hardware_work",
    }
    ep = laws_registry.energy_policy(ROOT)
    assert ep == {
        "telemetry_source": "nvml",
        "primary_metric": "joules_to_sustained_pass",
        "secondary_metrics": [
            "joules_to_first_pass",
            "joules_per_step",
            "dynamic_joules_total",
            "kj_per_pass",
            "wasted_joule_fraction",
        ],
        "cohort_isolated": True,
        "idle_baseline_required": True,
        "rate_miss_separate_from_collapse": True,
    }


def test_schema_v2_validation_rejects_malformed_fields_and_preserves_v1_compat(tmp_path: Path) -> None:
    doc = tmp_path / "docs/laws.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("# Laws\n\n### Law 1 — Test\n", encoding="utf-8")

    base_v2 = {
        "schema_version": 2,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Provisional.",
        "epistemic_note": "Evolving.",
        "doc_path": "docs/laws.md",
        "variational_principle": {
            "name": "Test Principle",
            "equation_latex": "E >= 1",
            "scope_note": "Conceptual only.",
            "factors": {"chart_action": "Law 1"},
        },
        "energy_policy": {
            "telemetry_source": "nvml",
            "primary_metric": "joules_to_sustained_pass",
            "secondary_metrics": ["joules_per_step"],
            "cohort_isolated": True,
            "idle_baseline_required": True,
            "rate_miss_separate_from_collapse": True,
        },
        "legacy_aliases": {"old_1a": ["law1_metric"]},
        "laws": [
            {
                "id": "law1",
                "short_label": "Law 1",
                "title": "Test",
                "domain_level": "Test",
                "action_factor": "chart_action",
                "question": "Does it work?",
                "doc_anchor": "law-1--test",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "law1_metric",
                        "short_label": "Law 1.1",
                        "title": "Metric",
                        "doc_anchor": "law-1--test",
                        "supersedes": ["old_1a"],
                    }
                ],
            }
        ],
    }
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, base_v2)
    assert laws_registry.validate_laws_registry(tmp_path)["schema_version"] == 2
    assert laws_registry.resolve_law_id(tmp_path, "old_1a") == ["law1_metric"]

    # Reject legacy_alias collision with active ID
    bad_collision = json.loads(json.dumps(base_v2))
    bad_collision["legacy_aliases"]["law1_metric"] = ["law1_metric"]
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, bad_collision)
    with pytest.raises(ValueError, match="collides with active"):
        laws_registry.validate_laws_registry(tmp_path)

    # Reject legacy_alias targeting unknown ID
    bad_target = json.loads(json.dumps(base_v2))
    bad_target["legacy_aliases"]["old_1a"] = ["missing_id"]
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, bad_target)
    with pytest.raises(ValueError, match="unknown canonical"):
        laws_registry.validate_laws_registry(tmp_path)

    # Reject missing energy_policy on schema_version == 2
    bad_ep = json.loads(json.dumps(base_v2))
    del bad_ep["energy_policy"]
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, bad_ep)
    with pytest.raises(ValueError, match="energy_policy"):
        laws_registry.validate_laws_registry(tmp_path)


def test_docs_anchors_links_generic_core_guard_and_glossary() -> None:
    doc_text = FOUR_LAWS_DOC.read_text(encoding="utf-8")
    headings = _github_heading_slugs(doc_text)
    registry = laws_registry.load_laws(ROOT)
    assert registry is not None

    for law in registry["laws"]:
        assert law["doc_anchor"] in headings, f"missing law anchor {law['doc_anchor']}"
        for sub in law["sub_laws"]:
            assert sub["doc_anchor"] in headings, f"missing sub-law anchor {sub['doc_anchor']}"

    audit = audit_four_laws_links(ROOT)
    assert audit["broken_links"] == []
    assert audit["missing_readouts"] == []

    # Generic core section guard (no concrete recipe/class names in theory cores)
    in_core = False
    forbidden_core_re = re.compile(
        r"\b(?:ME-Adam|UnifiedV12Optimizer|AxiomPriorRegularizer|AxiomOptimizer|"
        r"log2_damp|MoGParticlePrior|HighDRMSNormCritic|_ME_UP_CLAMP)\b"
    )
    violations: list[str] = []
    for lineno, line in enumerate(doc_text.splitlines(), 1):
        if line.startswith(("### Law ", "## ")):
            in_core = False
        elif line.startswith("#### "):
            in_core = line[5:].strip() in (
                "Statement",
                "Motivation",
                "Mathematical Formulation",
                "Operational Criteria",
            )
        elif in_core:
            match = forbidden_core_re.search(line)
            if match:
                violations.append(f"L{lineno}: {match.group(0)}")
    assert violations == [], f"Concrete identifiers leaked into core sections: {violations}"

    # Glossary updated Axiom rev-22 state and new energy-action terms
    glossary = GLOSSARY_DOC.read_text(encoding="utf-8")
    assert "7.99 B/param" in glossary
    assert "aligned-laws-v3" in glossary
    assert "J-to-Q" in glossary or "J-to-PASS" in glossary


def test_all_family_docs_sidecars_and_aligned_laws_v3_coverage() -> None:
    fam_summary = family_documentation.validate_family_documentation(ROOT)
    assert fam_summary["status"] == "valid"
    assert fam_summary["families"] == 43

    canonical_ids = set(laws_registry.all_law_ids(ROOT))
    legacy_ids = set(EXPECTED_LEGACY_ALIASES)

    sidecar_paths = sorted((ROOT / "configs/forge/task-documentation").glob("*.json"))
    assert len(sidecar_paths) == 77
    sidecars: dict[str, dict] = {}
    for p in sidecar_paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        tid = doc["task_id"]
        sidecars[tid] = doc
        tags = set(doc["laws"])
        assert tags, f"{tid} has empty laws list"
        assert not (tags & legacy_ids), f"{tid} still uses retired v1 law tags: {sorted(tags & legacy_ids)}"
        assert tags <= canonical_ids, f"{tid} has unknown law tags: {sorted(tags - canonical_ids)}"

    # Validate aligned-laws-v3 view and 100% coverage of all 5 active laws & 13 sub-laws by its 14 probes alone
    view = views.load_view(ROOT, "aligned-laws-v3")
    assert view["evidence_scope"] == "research_diagnostic"
    assert view["revision"] == 1
    assert view["energy_summary_metrics"] == [
        "total_nvml_kj",
        "wasted_kj",
        "amortized_kj_per_pass",
        "sum_j_to_sustained_pass",
    ]
    assert set(view["law_groups"]) == set(EXPECTED_TOP_LAWS)

    probes = [a["task"] for a in view["assignments"] if a.get("role") == "aligned_laws_probe"]
    anchors = [a["task"] for a in view["assignments"] if a.get("role") == "anchor"]
    prereqs = [a["task"] for a in view["assignments"] if a.get("role") == "prerequisite"]
    assert len(probes) == 14
    assert len(anchors) == 8
    assert len(prereqs) == 2

    reg = laws_registry.load_laws(ROOT)
    assert reg is not None
    parent_of = {sub["id"]: law["id"] for law in reg["laws"] for sub in law["sub_laws"]}
    probe_covered: set[str] = set()
    for pid in probes:
        for tag in sidecars[pid]["laws"]:
            probe_covered.add(tag)
            if tag in parent_of:
                probe_covered.add(parent_of[tag])
    missing_from_probes = (set(EXPECTED_TOP_LAWS) | set(EXPECTED_SUB_LAWS)) - probe_covered
    assert not missing_from_probes, f"aligned-laws-v3 14 probes miss canonical laws/sub-laws: {sorted(missing_from_probes)}"

    # Downstream fallback registries and HF payload schema-v2 parity
    assert experiment_docs.DEFAULT_LAWS_REGISTRY["schema_version"] == 2
    assert build_docs_site.FALLBACK_LAWS_REGISTRY["schema_version"] == 2
    laws_meta, laws_list = hf_publish._load_laws_registry_payload(
        ROOT, pages_base_url=hf_publish.DEFAULT_PAGES_BASE_URL
    )
    assert laws_meta["schema_version"] == 2
    assert "variational_principle" in laws_meta
    assert "energy_policy" in laws_meta
    assert "legacy_aliases" in laws_meta
    assert len(laws_list) == 5
    assert sum(len(law["sub_laws"]) for law in laws_list) == 13


def test_energy_idle_baseline_dynamic_joules_and_cohort_gate_isolation() -> None:
    rng_before = torch.get_rng_state().clone()
    # Idle baseline helper degrades cleanly to None when NVML is unavailable without mutating global RNG
    mon = energy.EnergyMonitor(device_index=None, lib_loader=lambda: None)
    idle = mon.measure_idle_power_watts(duration_s=0.01, sleeper=lambda _: None)
    assert idle is None
    assert torch.equal(rng_before, torch.get_rng_state())

    summary = energy.compute_energy_summary(100.0, 2.0, 10, idle_power_watts=20.0)
    assert set(summary) == set(energy.ENERGY_SUMMARY_KEYS)
    assert summary["joules_total"] == pytest.approx(100.0)
    assert summary["idle_power_watts"] == pytest.approx(20.0)
    assert summary["dynamic_joules_total"] == pytest.approx(60.0)

    # Cohort-keyed NVML gate NEVER pools GPUs and NEVER fabricates a CPU FAIL
    spec = {
        "energy_gate_profiles": {
            "NVIDIA L4": {"max_joules_to_sustained_pass": 4500.0, "max_conv_joules_per_step": 1.2},
            "NVIDIA RTX A6000": {"max_joules_to_sustained_pass": 6000.0, "max_conv_joules_per_step": 1.8},
        }
    }
    assert aligned_laws_adapter.evaluate_cohort_energy_gate(spec, None)["nvml_energy_gate_status"] == "UNCALIBRATED_COHORT"
    assert (
        aligned_laws_adapter.evaluate_cohort_energy_gate(
            spec, {"gpu_name": "NVIDIA H100", "joules_to_sustained_pass": 100.0, "contended": False}
        )["nvml_energy_gate_status"]
        == "UNCALIBRATED_COHORT"
    )
    assert (
        aligned_laws_adapter.evaluate_cohort_energy_gate(
            spec, {"gpu_name": "NVIDIA L4", "joules_to_sustained_pass": 100.0, "contended": True}
        )["nvml_energy_gate_status"]
        == "UNCALIBRATED_COHORT"
    )
    ok = aligned_laws_adapter.evaluate_cohort_energy_gate(
        spec,
        {"gpu_name": "NVIDIA L4", "joules_to_sustained_pass": 3200.0, "contended": False},
        conv_joules_per_step=0.9,
    )
    assert ok["nvml_energy_gate_status"] == "PASS"
    fail = aligned_laws_adapter.evaluate_cohort_energy_gate(
        spec,
        {"gpu_name": "NVIDIA L4", "joules_to_sustained_pass": 5100.0, "contended": False},
        conv_joules_per_step=1.5,
    )
    assert fail["nvml_energy_gate_status"] == "FAIL"
    assert len(fail["failed_bounds"]) == 2
