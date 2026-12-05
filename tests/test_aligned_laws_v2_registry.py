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
THEORY_LAWS_DOC = ROOT / "docs/theory-laws.md"
THEORY_LEARNINGS_DOC = ROOT / "docs/theory-learnings.md"
GLOSSARY_DOC = ROOT / "RESEARCH_GLOSSARY.md"

EXPECTED_TOP_LAWS = ("law1", "law2", "law3", "law4", "law5")
V4_SUB_LAWS = (
    "law1_aniso",
    "law1_highd_rank",
    "law1_chart",
    "law2_slope",
    "law2_dissip",
    "law2_deriv",
    "law3_obs",
    "law3_metric",
    "law3_cond_fiber",
    "law3_bigan_inv",
    "law4_narrow_trust",
    "law4_bn_conv",
    "law4_cond",
    "law4_game",
    "law5_step",
    "law5_action",
)
EXPECTED_SUB_LAWS = (
    "law1_aniso",
    "law1_highd_rank",
    "law1_chart",
    "law2_slope",
    "law2_dissip",
    "law2_deriv",
    "law2_gen",
    "law3_obs",
    "law3_metric",
    "law3_cond_fiber",
    "law3_bigan_inv",
    "law4_narrow_trust",
    "law4_bn_conv",
    "law4_cond",
    "law4_game",
    "law5_step",
    "law5_action",
)
EXPECTED_LEGACY_ALIASES = {
    "law1a": ["law1_aniso", "law1_highd_rank"],
    "law1_metric": ["law1_aniso", "law1_highd_rank"],
    "law1b": ["law1_chart"],
    "law3a": ["law3_metric"],
    "law3b": ["law3_cond_fiber", "law3_bigan_inv"],
    "law3_fiber": ["law3_cond_fiber", "law3_bigan_inv"],
    "law4_1": ["law4_narrow_trust"],
    "law4_2": ["law4_cond"],
    "law4_3": ["law4_bn_conv"],
    "law4_realize": ["law4_narrow_trust", "law4_bn_conv"],
    "law4_4": ["law4_cond"],
    "law4_5": ["law4_game"],
    "law5a": ["law3_obs"],
    "law5b": ["law3_metric"],
    "law5c": ["law3_cond_fiber", "law3_bigan_inv"],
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
        "sub_laws": 17,
    }
    data = laws_registry.load_laws(ROOT)
    assert data is not None
    assert tuple(laws_registry.top_level_law_ids(ROOT)) == EXPECTED_TOP_LAWS
    assert [law["id"] for law in laws_registry.active_laws(ROOT)] == list(EXPECTED_TOP_LAWS)
    assert laws_registry.provisional_laws(ROOT) == []

    all_ids = laws_registry.all_law_ids(ROOT)
    assert len(all_ids) == len(set(all_ids)) == 22
    sub_ids = [sub["id"] for law in data["laws"] for sub in law["sub_laws"]]
    assert tuple(sub_ids) == EXPECTED_SUB_LAWS

    # Retire duplicate law3b === law5c and split coarse v3 sub-laws via explicit legacy_aliases without colliding
    assert data["legacy_aliases"] == EXPECTED_LEGACY_ALIASES
    assert not (set(data["legacy_aliases"]) & set(all_ids))
    assert laws_registry.resolve_law_id(ROOT, "law3b") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law5c") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law3_fiber") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law5a") == ["law3_obs"]
    assert laws_registry.resolve_law_id(ROOT, "law1_metric") == ["law1_aniso", "law1_highd_rank"]
    assert laws_registry.resolve_law_id(ROOT, "law4_realize") == ["law4_narrow_trust", "law4_bn_conv"]
    assert laws_registry.resolve_law_id(ROOT, "law1_aniso") == ["law1_aniso"]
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

    # Full-file implementation-independence guard on docs/theory-laws.md
    theory_text = THEORY_LAWS_DOC.read_text(encoding="utf-8")
    assert THEORY_LEARNINGS_DOC.is_file()
    forbidden_theory_re = re.compile(
        r"(?:\b(?:ME-Adam|UnifiedV12Optimizer|AxiomPriorRegularizer|AxiomOptimizer|"
        r"log2_damp|MoGParticlePrior|HighDRMSNormCritic|_ME_UP_CLAMP|"
        r"unified-v\d+|axiom-v\d+|bcap-pure|rhbi-v\d+|empf-v\d+|rgdt-v\d+|"
        r"law4-energy-v\d+|NashV3|readout-[0-9a-f]+)\b|\.py:\d+)"
    )
    violations: list[str] = []
    for lineno, line in enumerate(theory_text.splitlines(), 1):
        match = forbidden_theory_re.search(line)
        if match:
            violations.append(f"L{lineno}: {match.group(0)}")
    assert violations == [], f"Concrete identifiers leaked into docs/theory-laws.md: {violations}"

    # Glossary updated Axiom rev-22 state and new energy-action terms
    glossary = GLOSSARY_DOC.read_text(encoding="utf-8")
    assert "7.99 B/param" in glossary
    assert "aligned-laws-v3" in glossary
    assert "aligned-laws-v4" in glossary
    assert "J-to-Q" in glossary or "J-to-PASS" in glossary


def test_all_family_docs_sidecars_and_aligned_laws_v3_coverage() -> None:
    fam_summary = family_documentation.validate_family_documentation(ROOT)
    assert fam_summary["status"] == "valid"
    assert fam_summary["families"] == 44

    canonical_ids = set(laws_registry.all_law_ids(ROOT))
    legacy_ids = set(EXPECTED_LEGACY_ALIASES)

    sidecar_paths = sorted((ROOT / "configs/forge/task-documentation").glob("*.json"))
    assert len(sidecar_paths) == 87
    sidecars: dict[str, dict] = {}
    for p in sidecar_paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        tid = doc["task_id"]
        sidecars[tid] = doc
        tags = set(doc["laws"])
        assert tags, f"{tid} has empty laws list"
        assert not (tags & legacy_ids), f"{tid} still uses retired law tags: {sorted(tags & legacy_ids)}"
        assert tags <= canonical_ids, f"{tid} has unknown law tags: {sorted(tags - canonical_ids)}"

    reg = laws_registry.load_laws(ROOT)
    assert reg is not None
    parent_of = {sub["id"]: law["id"] for law in reg["laws"] for sub in law["sub_laws"]}

    # Validate preserved aligned-laws-v3 view (14 probes, 8 anchors, 2 prereqs)
    view_v3 = views.load_view(ROOT, "aligned-laws-v3")
    assert view_v3["evidence_scope"] == "research_diagnostic"
    assert view_v3["revision"] == 1
    assert view_v3["energy_summary_metrics"] == [
        "total_nvml_kj",
        "wasted_kj",
        "amortized_kj_per_pass",
        "sum_j_to_sustained_pass",
    ]
    assert set(view_v3["law_groups"]) == set(EXPECTED_TOP_LAWS)
    probes_v3 = [a["task"] for a in view_v3["assignments"] if a.get("role") == "aligned_laws_probe"]
    anchors_v3 = [a["task"] for a in view_v3["assignments"] if a.get("role") == "anchor"]
    prereqs_v3 = [a["task"] for a in view_v3["assignments"] if a.get("role") == "prerequisite"]
    assert len(probes_v3) == 14
    assert len(anchors_v3) == 8
    assert len(prereqs_v3) == 2

    # Validate calibrated aligned-laws-v4 view and 100% coverage of all 5 active laws & all 16 sub-laws by its 17 probes
    view_v4 = views.load_view(ROOT, "aligned-laws-v4")
    assert view_v4["evidence_scope"] == "research_diagnostic"
    assert view_v4["revision"] == 1
    assert view_v4["energy_summary_metrics"] == view_v3["energy_summary_metrics"]
    assert set(view_v4["law_groups"]) == set(EXPECTED_TOP_LAWS)
    probes_v4 = [a["task"] for a in view_v4["assignments"] if a.get("role") == "aligned_laws_probe"]
    anchors_v4 = [a["task"] for a in view_v4["assignments"] if a.get("role") == "anchor"]
    prereqs_v4 = [a["task"] for a in view_v4["assignments"] if a.get("role") == "prerequisite"]
    assert len(probes_v4) == 17
    assert len(anchors_v4) == 8
    assert len(prereqs_v4) == 2
    assert "fl_law3_fiber_cond_and_bigan" not in probes_v4
    assert "fl_law4_realize_width_trust_kreiss" not in probes_v4

    probe_covered: set[str] = set()
    for pid in probes_v4:
        for tag in sidecars[pid]["laws"]:
            probe_covered.add(tag)
            if tag in parent_of:
                probe_covered.add(parent_of[tag])
    missing_from_probes = (set(EXPECTED_TOP_LAWS) | set(V4_SUB_LAWS)) - probe_covered
    assert not missing_from_probes, f"aligned-laws-v4 17 probes miss historical v4 laws/sub-laws: {sorted(missing_from_probes)}"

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
    assert sum(len(law["sub_laws"]) for law in laws_list) == 17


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


def test_law5_aux_steps_grading_and_post_nvml_cohort_energy_gate_attachment() -> None:
    """Regression: views.py accepts aux_steps=100 on fl_law5_energy_action_frontier and attaches post-NVML gate."""
    from copy import deepcopy
    from dataclasses import asdict
    import math
    from benchmarks.toy_audit import api_aligned_laws_45 as al45
    from experiments.forge import adapters
    from experiments.forge.mechanisms import NAMES as MECHANISM_NAMES
    from experiments.forge.priors import prior_policy_receipt
    from particlegan import MoGParticlePrior, get_recipe

    task = views.load_tasks(ROOT)["fl_law5_energy_action_frontier"]
    steps = int(task["execution"]["steps"])
    count = int(task["evaluation"]["observations"])
    expected_steps = sorted({math.ceil(i * steps / count) for i in range(1, count + 1)})
    recipe_obj = get_recipe("axiom")
    pp_receipt = prior_policy_receipt(recipe_obj, MoGParticlePrior(256, 2, sigma=0.05))
    mech_audit = {
        "mechanisms": {
            name: {"requested": False, "enabled": False, "calls": 0, "eligible": 0, "applied": 0}
            for name in MECHANISM_NAMES
        }
    }
    passing_metrics = {
        "finite_fraction": 1.0,
        "modes": 25,
        "hq": 0.96,
        "mass_tv": 0.05,
        "first_pass_step_fraction": 0.25,
        "conv_opt_state_bytes_per_param": 4.0,
    }
    pts = [{"step": s, **passing_metrics} for s in expected_steps]
    receipt = {
        "recipe": asdict(recipe_obj),
        "evidence": {
            "aligned_laws_contract": aligned_laws_adapter._contract_payload(
                "fl_law5_energy_action_frontier", al45.SPECS["fl_law5_energy_action_frontier"]
            ),
            "actual_training_gif": {"path": "goal.gif", "sha256": "b" * 64, "frames": len(pts)},
            "observations": pts,
            "live": pts[-1],
            "scoring_weights": "live",
            "sampling_contract_version": 1,
            "sampling_law": "public_prior_without_output_noise",
            "eval_output_noise": "clean",
            "prior_policy": pp_receipt,
            "guards": {
                "all_finite": True,
                "optimizer_updates": {"generator": steps, "discriminator": steps, "prior": steps},
                "hooks_exercised": True,
                "mechanism_audit": mech_audit,
                "unintended_rng_deviations": 0,
                "aux_trainers": {
                    "conv64": {
                        "expected_steps": 100,
                        "completed_steps": 100,
                        "optimizer_updates": {"generator": 100, "discriminator": 100, "prior": 100},
                        "hooks_exercised": True,
                        "mechanism_audit": mech_audit,
                    }
                },
            },
        },
    }
    assert views.grade_result(task, receipt)["status"] == "PASS"

    # Forged expected_steps (below declared 100, above task_steps, or bool) must fail closed as INCOMPLETE
    for bad_expected in (50, 1001, True, 0):
        tampered = deepcopy(receipt)
        tampered["evidence"]["guards"]["aux_trainers"]["conv64"]["expected_steps"] = bad_expected
        tampered["evidence"]["guards"]["aux_trainers"]["conv64"]["completed_steps"] = (
            bad_expected if type(bad_expected) is int else 100
        )
        tampered["evidence"]["guards"]["aux_trainers"]["conv64"]["optimizer_updates"] = {
            "generator": bad_expected,
            "discriminator": bad_expected,
            "prior": bad_expected,
        }
        assert views.grade_result(task, tampered)["status"] == "INCOMPLETE"

    # Post-NVML cohort energy gate attachment stamps real PASS/FAIL onto both result and evidence
    res_pass = deepcopy(receipt)
    gate_pass = aligned_laws_adapter.attach_cohort_energy_gate(
        task,
        res_pass,
        {"gpu_name": "NVIDIA RTX A6000", "joules_to_sustained_pass": 1460.0, "contended": False},
    )
    assert gate_pass is not None and gate_pass["nvml_energy_gate_status"] == "PASS"
    assert res_pass["cohort_energy_gate"]["nvml_energy_gate_status"] == "PASS"
    assert res_pass["evidence"]["cohort_energy_gate"]["nvml_energy_gate_status"] == "PASS"

    res_fail = deepcopy(receipt)
    gate_fail = aligned_laws_adapter.attach_cohort_energy_gate(
        task,
        res_fail,
        {"gpu_name": "NVIDIA L4", "joules_to_sustained_pass": 9500.0, "contended": False},
    )
    assert gate_fail is not None and gate_fail["nvml_energy_gate_status"] == "FAIL"
    assert res_fail["cohort_energy_gate"]["nvml_energy_gate_status"] == "FAIL"

    # adapters._attach_energy_summary invokes attach_cohort_energy_gate automatically post-NVML
    class _StubMonitor:
        available = True

        def summary(self, completed_steps, *, first_pass_step=None, sustained_pass_step=None, gpu_name=None):
            return {
                "gpu_name": "NVIDIA L4",
                "joules_to_sustained_pass": 2200.0,
                "contended": False,
            }

    res_adp = deepcopy(receipt)
    adapters._attach_energy_summary(
        res_adp,
        {"fl_law5_energy_action_frontier": task},
        "fl_law5_energy_action_frontier",
        _StubMonitor(),
        "cpu",
    )
    assert res_adp["cohort_energy_gate"]["nvml_energy_gate_status"] == "PASS"
    assert res_adp["evidence"]["cohort_energy_gate"]["nvml_energy_gate_status"] == "PASS"
