"""Tests for problem-side Capabilities registry, RBAC law disintermediation, and blind-spot detection."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

import pytest

from experiments.forge import capabilities, laws_registry
from experiments.forge.contracts import atomic_json

ROOT = Path(__file__).resolve().parents[1]
CAP_GUIDE = ROOT / "docs/forge-capabilities.md"


def _github_heading_slugs(markdown_text: str) -> set[str]:
    stripped = re.sub(r"```.*?```", "", markdown_text, flags=re.S)
    seen: dict[str, int] = {}
    # Generated pages keep stable family and receipt targets even as scores change.
    anchors = set(re.findall(r'<a\s+(?:name|id)="([^"]+)"', stripped))
    for heading in re.findall(r"^#{1,6} (.*)$", stripped, flags=re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def _write_synthetic_docs(root: Path) -> None:
    theory = root / "docs/theory-laws.md"
    theory.parent.mkdir(parents=True, exist_ok=True)
    theory.write_text(
        "# Theory Laws\n\n"
        "### Principle A (`gauge-invariance`) — Gauge Invariance\n\n"
        "### Principle B (`scale-symmetry`) — Scale Symmetry\n\n"
        "### 3.1 Pullback Geometry\n\n"
        "### 3.2 Temporal Filtering\n\n"
        "### 3.3 Symplectic Game\n",
        encoding="utf-8",
    )
    stub = root / "docs/laws.md"
    stub.write_text(
        "# Laws\n\n"
        "### Law Dyn — Dynamics\n\n"
        "### Law Pullback — Pullback\n\n"
        "### Law Filtering — Filtering\n\n"
        "### Law Game — Game\n",
        encoding="utf-8",
    )


def _synthetic_capabilities_doc() -> dict:
    return {
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "doc_path": "docs/theory-laws.md",
        "description": "Synthetic problem-side capabilities catalog.",
        "capabilities": [
            {
                "id": "recover_deep_spectral_conditioning",
                "title": "Deep Spectral Conditioning",
                "description": "Recover subdominant singular modes in deep skip-free layers.",
                "domain_scope": "general_dl",
                "primary_observables": ["deep_layer_stable_rank"],
                "bypass_risks": ["Parallel direct data-space transport can mask critic collapse."],
                "theory_anchors": ["docs/theory-laws.md#31-pullback-geometry"],
            },
            {
                "id": "preserve_multi_decade_scale_homogeneity",
                "title": "Multi-Decade Scale Homogeneity",
                "description": "Maintain degree-0 scale invariance across wide magnitude spans.",
                "domain_scope": "general_dl",
                "primary_observables": ["scale_twin_divergence"],
                "bypass_risks": ["Unit-scale targets mask fixed additive denominator floors."],
                "theory_anchors": ["docs/theory-laws.md#32-temporal-filtering"],
            },
            {
                "id": "contract_pure_adversarial_rotation",
                "title": "Pure Adversarial Rotational Contraction",
                "description": "Contract skew-symmetric minimax orbits without limit cycles.",
                "domain_scope": "adversarial",
                "primary_observables": ["orbit_decay_rate"],
                "bypass_risks": ["Direct transport bypasses rotational instability."],
                "theory_anchors": ["docs/theory-laws.md#33-symplectic-game"],
            },
            {
                "id": "filter_nonstationary_shocks_and_cold_wakeups",
                "title": "Non-Stationary Shock & Cold Wakeup Filtering",
                "description": "Track shocks and bound late cold-coordinate wakeups.",
                "domain_scope": "general_dl",
                "primary_observables": ["late_wakeup_ratio"],
                "bypass_risks": ["Stationary benchmarks never expose late cold wakeups."],
                "theory_anchors": ["docs/theory-laws.md#32-temporal-filtering"],
            },
        ],
    }


def _synthetic_laws_v2(*, split_cond: bool = False, include_extra_principle: bool = False) -> dict:
    principles = [
        {
            "id": "gauge-invariance",
            "title": "Gauge Invariance",
            "question": "Are updates invariant to orthogonal and scale reparameterizations?",
            "doc_path": "docs/theory-laws.md",
            "doc_anchor": "principle-a-gauge-invariance--gauge-invariance",
            "capabilities": [
                "recover_deep_spectral_conditioning",
                "preserve_multi_decade_scale_homogeneity",
            ],
        }
    ]
    if include_extra_principle:
        principles.append(
            {
                "id": "scale-symmetry",
                "title": "Scale Symmetry",
                "question": "Are trajectories invariant across coordinate decades?",
                "doc_path": "docs/theory-laws.md",
                "doc_anchor": "principle-b-scale-symmetry--scale-symmetry",
                "capabilities": ["preserve_multi_decade_scale_homogeneity"],
            }
        )

    if not split_cond:
        laws = [
            {
                "id": "law_dyn",
                "short_label": "Law Dyn",
                "title": "Dynamics",
                "domain_level": "Dynamics",
                "action_factor": "dyn_factor",
                "question": "Are updates conditioned and contractive?",
                "doc_anchor": "law-dyn--dynamics",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "sub_cond",
                        "short_label": "Dyn.1",
                        "title": "Spectral & Scale Conditioning",
                        "doc_anchor": "law-dyn--dynamics",
                        "supersedes": [],
                        "capabilities": [
                            "recover_deep_spectral_conditioning",
                            "preserve_multi_decade_scale_homogeneity",
                            "filter_nonstationary_shocks_and_cold_wakeups",
                        ],
                    },
                    {
                        "id": "sub_game",
                        "short_label": "Dyn.2",
                        "title": "Game Contraction",
                        "doc_anchor": "law-dyn--dynamics",
                        "supersedes": [],
                        "capabilities": ["contract_pure_adversarial_rotation"],
                    },
                ],
            }
        ]
        factors = {"dyn_factor": "Dynamics"}
    else:
        laws = [
            {
                "id": "law_pullback",
                "short_label": "Law Pullback",
                "title": "Pullback Geometry",
                "domain_level": "Pullback Geometry",
                "action_factor": "pullback_factor",
                "question": "Are deep Jacobians spectrally conditioned?",
                "doc_anchor": "law-pullback--pullback",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "sub_spectral",
                        "short_label": "Pullback.1",
                        "title": "Spectral Conditioning",
                        "doc_anchor": "law-pullback--pullback",
                        "supersedes": [],
                        "capabilities": ["recover_deep_spectral_conditioning"],
                    }
                ],
            },
            {
                "id": "law_filtering",
                "short_label": "Law Filtering",
                "title": "Temporal Filtering",
                "domain_level": "Temporal Filtering",
                "action_factor": "filtering_factor",
                "question": "Is scale memory homogeneous and shock-resilient?",
                "doc_anchor": "law-filtering--filtering",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "sub_scale",
                        "short_label": "Filtering.1",
                        "title": "Scale Homogeneity",
                        "doc_anchor": "law-filtering--filtering",
                        "supersedes": [],
                        "capabilities": ["preserve_multi_decade_scale_homogeneity"],
                    },
                    {
                        "id": "sub_shocks",
                        "short_label": "Filtering.2",
                        "title": "Shock & Wakeup Filtering",
                        "doc_anchor": "law-filtering--filtering",
                        "supersedes": [],
                        "capabilities": ["filter_nonstationary_shocks_and_cold_wakeups"],
                    },
                ],
            },
            {
                "id": "law_game",
                "short_label": "Law Game",
                "title": "Symplectic Game",
                "domain_level": "Symplectic Game",
                "action_factor": "game_factor",
                "question": "Do rotational orbits contract?",
                "doc_anchor": "law-game--game",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "sub_game",
                        "short_label": "Game.1",
                        "title": "Game Contraction",
                        "doc_anchor": "law-game--game",
                        "supersedes": [],
                        "capabilities": ["contract_pure_adversarial_rotation"],
                    }
                ],
            },
        ]
        factors = {
            "pullback_factor": "Pullback",
            "filtering_factor": "Filtering",
            "game_factor": "Game",
        }

    return {
        "schema_version": 2,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Provisional.",
        "epistemic_note": "Evolving.",
        "doc_path": "docs/laws.md",
        "variational_principle": {
            "name": "Synthetic Principle",
            "equation_latex": "E >= 1",
            "scope_note": "Synthetic test fixture.",
            "factors": factors,
        },
        "energy_policy": {
            "telemetry_source": "nvml",
            "primary_metric": "joules_to_sustained_pass",
            "secondary_metrics": ["joules_per_step"],
            "cohort_isolated": True,
            "idle_baseline_required": True,
            "rate_miss_separate_from_collapse": True,
        },
        "principles": principles,
        "legacy_aliases": {},
        "laws": laws,
    }


def test_theory_section_capability_lists_match_the_registry() -> None:
    registry = laws_registry.load_laws(ROOT)
    theory = (ROOT / registry["doc_path"]).read_text(encoding="utf-8")
    sections = re.split(r"^### ", theory, flags=re.M)[1:]
    for entry in registry["theory_domains"] + registry["principles"]:
        key = entry["id"]
        section, = [s for s in sections if f"`{key}`" in s.split("\n", 1)[0]]
        summary = re.search(r"^\*Problem-side capabilities governed \((\d+)\):\* (.+)$", section, re.M)
        assert summary, key
        declared = re.findall(r"`([a-z0-9_]+)`", summary[2])
        assert int(summary[1]) == len(declared), key
        assert sorted(declared) == sorted(entry["capabilities"]), key
        for cid in declared:
            assert f"[`{cid}`](../reports/forge/capabilities/{cid}.md)" in summary[2]


def test_committed_capabilities_and_laws_bindings_are_valid() -> None:
    cap_by_id = capabilities.capabilities_by_id(ROOT)
    registry = json.loads((ROOT / capabilities.CAPABILITIES_REGISTRY).read_text())
    assert set(cap_by_id) == {entry["id"] for entry in registry["capabilities"]}
    assert capabilities.validate_capabilities_registry(ROOT) == {
        "status": "valid",
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "capabilities": len(registry["capabilities"]),
    }

    # Curved-manifold vs affine normal-bundle caveat explicitly recorded
    normal_cap = cap_by_id["sustain_manifold_normal_dissipation"]
    risks_joined = " ".join(normal_cap["bypass_risks"]).lower()
    assert "ker(sigma_y)" in risks_joined and "direct data-space transport" in risks_joined

    # Finite-sample memorization bypass risks cover logit-scale compression, endpoint blindness & discrete atomic duality
    mem_cap = cap_by_id["resist_finite_sample_critic_memorization"]
    mem_risks = " ".join(mem_cap["bypass_risks"]).lower()
    assert "logit-scale compression" in mem_risks and "r_v" in mem_risks
    assert "discrete atomic" in mem_risks and "endpoints" in mem_risks

    # Verify forward and reverse mappings, including empty bindings for unexplained demands.
    laws = json.loads((ROOT / laws_registry.LAWS_REGISTRY).read_text())
    c2l = capabilities.capability_to_laws(ROOT)
    assert set(c2l) == set(cap_by_id)
    l2c = capabilities.law_to_capabilities(ROOT)
    p2c = capabilities.principle_to_capabilities(ROOT)
    d2c = capabilities.theory_domain_to_capabilities(ROOT)
    assert p2c == {p["id"]: p["capabilities"] for p in laws["principles"]}
    assert d2c == {d["id"]: d["capabilities"] for d in laws["theory_domains"]}
    for law in laws["laws"]:
        declared = set(law.get("capabilities", []))
        for sub in law["sub_laws"]:
            sub_caps = sub.get("capabilities", [])
            assert l2c.get(sub["id"], []) == sub_caps
            declared.update(sub_caps)
        assert set(l2c.get(law["id"], [])) == declared
    # The two documented case studies must retain their scientific meaning.
    assert {
        "recover_deep_spectral_conditioning", "filter_nonstationary_shocks_and_cold_wakeups"
    } <= set(l2c["law4_cond"])
    assert "resist_finite_sample_critic_memorization" in l2c["law2_gen"]
    assert "resist_finite_sample_critic_memorization" in p2c["empirical-generalization"]
    for cid, binding in c2l.items():
        assert set(binding["laws"] + binding["sub_laws"]) == {lid for lid, caps in l2c.items() if cid in caps}
        assert set(binding["principles"]) == {pid for pid, caps in p2c.items() if cid in caps}
        assert set(binding["theory_domains"]) == {did for did, caps in d2c.items() if cid in caps}
        assert len(binding["theory_domains"]) <= 1, f"{cid} has overlapping theory domain assignments"

    # Verify every relative link and anchor in docs/forge-capabilities.md resolves cleanly
    text = CAP_GUIDE.read_text(encoding="utf-8")
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    anchor_cache: dict[Path, set[str]] = {}
    broken: list[str] = []
    for target in re.findall(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(([^)\s]+)\)", stripped):
        if re.match(r"^[a-z]+:", target):
            continue
        file_part, _, anchor = target.partition("#")
        dest = (CAP_GUIDE.parent / file_part).resolve() if file_part else CAP_GUIDE.resolve()
        if not dest.exists():
            broken.append(target)
            continue
        if anchor and dest.suffix == ".md":
            if dest not in anchor_cache:
                anchor_cache[dest] = _github_heading_slugs(dest.read_text(encoding="utf-8"))
            if anchor not in anchor_cache[dest]:
                broken.append(f"{target} (missing #{anchor})")
    assert broken == [], f"Broken links/anchors in docs/forge-capabilities.md: {broken}"


@pytest.mark.parametrize(
    "bad_id, bad_title",
    [
        ("use_newton_schulz_conditioning", "Deep Conditioning"),
        ("laguerre_mog_prior_coverage", "Multimodal Coverage"),
        ("fwad_slope_regularization", "Slope Regularization"),
        ("me_adam_scale_memory", "Scale Memory"),
        ("axiom_transport_recovery", "Transport Recovery"),
        ("unified_critic_stability", "Critic Stability"),
        ("sinkhorn_valley_transport", "Valley Transport"),
        ("bcap_force_control", "Force Control"),
        ("rhbi_equilibrium_damping", "Equilibrium Damping"),
        ("empf_prototype_settling", "Prototype Settling"),
        ("recover_deep_conditioning", "Newton-Schulz Polar Conditioning"),
        ("preserve_scale_memory", "ME-Adam Scale Memory"),
        ("preserve_mixed_derivatives", "fwAD Mixed-Derivative Estimator"),
        ("recover_modes", "Laguerre MoG Prior Coverage"),
    ],
)
def test_solution_mechanism_bleed_guard_rejects_recipe_terms(
    tmp_path: Path, bad_id: str, bad_title: str
) -> None:
    _write_synthetic_docs(tmp_path)
    doc = _synthetic_capabilities_doc()
    doc["capabilities"][0]["id"] = bad_id
    doc["capabilities"][0]["title"] = bad_title
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, doc)
    with pytest.raises(ValueError, match="leaks solution-side mechanism"):
        capabilities.load_capabilities(tmp_path)


def test_capabilities_registry_schema_and_anchor_negative_controls(tmp_path: Path) -> None:
    assert capabilities.load_capabilities(tmp_path) is None
    assert capabilities.validate_capabilities_registry(tmp_path) == {
        "status": "unavailable",
        "capabilities": 0,
    }

    _write_synthetic_docs(tmp_path)
    base = _synthetic_capabilities_doc()
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, base)
    assert capabilities.validate_capabilities_registry(tmp_path)["status"] == "valid"

    # Duplicate ID
    dup = deepcopy(base)
    dup["capabilities"][1]["id"] = dup["capabilities"][0]["id"]
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, dup)
    with pytest.raises(ValueError, match="duplicate capability id"):
        capabilities.load_capabilities(tmp_path)

    # Invalid domain_scope
    bad_scope = deepcopy(base)
    bad_scope["capabilities"][0]["domain_scope"] = "reinforcement_learning"
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, bad_scope)
    with pytest.raises(ValueError, match="domain_scope"):
        capabilities.load_capabilities(tmp_path)

    # Empty primary_observables
    bad_obs = deepcopy(base)
    bad_obs["capabilities"][0]["primary_observables"] = []
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, bad_obs)
    with pytest.raises(ValueError, match="primary_observables"):
        capabilities.load_capabilities(tmp_path)

    # Missing anchor slug in target theory document
    bad_anchor = deepcopy(base)
    bad_anchor["capabilities"][0]["theory_anchors"] = ["docs/theory-laws.md#nonexistent-heading"]
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, bad_anchor)
    with pytest.raises(ValueError, match="not found in docs/theory-laws.md"):
        capabilities.validate_capabilities_registry(tmp_path)


def test_validate_task_capabilities_contract_and_negative_controls() -> None:
    valid = {
        "recover_deep_spectral_conditioning",
        "preserve_multi_decade_scale_homogeneity",
        "contract_pure_adversarial_rotation",
    }

    # Optional when required=False
    assert capabilities.validate_task_capabilities({"task_id": "t0"}, valid) is None
    with pytest.raises(ValueError, match="missing required 'capabilities'"):
        capabilities.validate_task_capabilities({"task_id": "t0"}, valid, required=True)

    # Empty isolates with non-empty exercises is valid (compound / bypassable tasks)
    out_exe_only = capabilities.validate_task_capabilities(
        {
            "task_id": "t_compound",
            "capabilities": {
                "isolates": [],
                "exercises": ["contract_pure_adversarial_rotation"],
            },
        },
        valid,
    )
    assert out_exe_only == {
        "isolates": [],
        "exercises": ["contract_pure_adversarial_rotation"],
    }

    # Empty exercises with non-empty isolates is valid
    out_iso_only = capabilities.validate_task_capabilities(
        {
            "task_id": "t_iso",
            "capabilities": {
                "isolates": ["recover_deep_spectral_conditioning"],
                "exercises": [],
            },
        },
        valid,
    )
    assert out_iso_only == {
        "isolates": ["recover_deep_spectral_conditioning"],
        "exercises": [],
    }

    # Reject unknown capability ID
    with pytest.raises(ValueError, match="unknown capability id"):
        capabilities.validate_task_capabilities(
            {
                "task_id": "t_bad",
                "capabilities": {"isolates": ["made_up_capability"], "exercises": []},
            },
            valid,
        )

    # Reject isolates/exercises overlap
    with pytest.raises(ValueError, match="must be disjoint"):
        capabilities.validate_task_capabilities(
            {
                "task_id": "t_overlap",
                "capabilities": {
                    "isolates": ["recover_deep_spectral_conditioning"],
                    "exercises": ["recover_deep_spectral_conditioning"],
                },
            },
            valid,
        )

    # Reject duplicate within a single list
    with pytest.raises(ValueError, match="duplicate capability id"):
        capabilities.validate_task_capabilities(
            {
                "task_id": "t_dup",
                "capabilities": {
                    "isolates": [
                        "recover_deep_spectral_conditioning",
                        "recover_deep_spectral_conditioning",
                    ],
                    "exercises": [],
                },
            },
            valid,
        )

    # Reject both lists empty
    with pytest.raises(ValueError, match="at least one capability"):
        capabilities.validate_task_capabilities(
            {"task_id": "t_empty", "capabilities": {"isolates": [], "exercises": []}},
            valid,
        )


def test_laws_registry_optional_fields_graceful_fallback_and_cross_validation(tmp_path: Path) -> None:
    _write_synthetic_docs(tmp_path)

    # Schema v1 fixture without capabilities or principles degrades gracefully
    v1_laws = {
        "schema_version": 1,
        "epistemic_status": "provisional_evolving",
        "epigraph": "Provisional.",
        "epistemic_note": "Evolving.",
        "doc_path": "docs/laws.md",
        "laws": [
            {
                "id": "law_dyn",
                "short_label": "Law Dyn",
                "title": "Dynamics",
                "domain_level": "Dynamics",
                "question": "Does it converge?",
                "doc_anchor": "law-dyn--dynamics",
                "status": "active",
                "sub_laws": [
                    {
                        "id": "sub_cond",
                        "short_label": "Dyn.1",
                        "title": "Conditioning",
                        "doc_anchor": "law-dyn--dynamics",
                    }
                ],
            }
        ],
    }
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, v1_laws)
    assert laws_registry.validate_laws_registry(tmp_path)["schema_version"] == 1
    assert capabilities.law_to_capabilities(tmp_path) == {}
    assert capabilities.principle_to_capabilities(tmp_path) == {}
    assert capabilities.principles_list(tmp_path) == []
    assert capabilities.deduce_task_laws(
        tmp_path, {"isolates": ["recover_deep_spectral_conditioning"], "exercises": []}
    ) == {
        "isolated_laws": [],
        "exercised_laws": [],
        "isolated_sub_laws": [],
        "exercised_sub_laws": [],
        "all_laws": [],
        "all_sub_laws": [],
        "principles": [],
        "isolated_principles": [],
        "exercised_principles": [],
        "theory_domains": [],
        "isolated_theory_domains": [],
        "exercised_theory_domains": [],
    }
    assert capabilities.deduce_task_laws(tmp_path, None)["all_laws"] == []

    # Cross-validation catches unknown capability references in laws.json when capabilities.json exists
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, _synthetic_capabilities_doc())
    bad_sub_cap = _synthetic_laws_v2()
    bad_sub_cap["laws"][0]["sub_laws"][0]["capabilities"].append("nonexistent_cap")
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, bad_sub_cap)
    with pytest.raises(ValueError, match="unknown capability id 'nonexistent_cap'"):
        laws_registry.validate_laws_registry(tmp_path)

    bad_principle_anchor = _synthetic_laws_v2()
    bad_principle_anchor["principles"][0]["doc_anchor"] = "missing-principle-anchor"
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, bad_principle_anchor)
    with pytest.raises(ValueError, match="not found in docs/theory-laws.md"):
        laws_registry.validate_laws_registry(tmp_path)


def test_rbac_disintermediation_shifts_laws_with_zero_task_edits(tmp_path: Path) -> None:
    """Shifting law definitions in laws.json re-derives every task's laws with ZERO task edits."""
    _write_synthetic_docs(tmp_path)
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, _synthetic_capabilities_doc())
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, _synthetic_laws_v2(split_cond=False))

    # Tasks declare ONLY problem-side capabilities — zero explicit "laws" fields!
    task_docs = {
        "task_deep_critic": {
            "schema_version": 1,
            "task_id": "task_deep_critic",
            "capabilities": {
                "isolates": ["recover_deep_spectral_conditioning"],
                "exercises": [],
            },
        },
        "task_scale_twins": {
            "schema_version": 1,
            "task_id": "task_scale_twins",
            "capabilities": {
                "isolates": ["preserve_multi_decade_scale_homogeneity"],
                "exercises": [],
            },
        },
        "task_compound_deep_scale": {
            "schema_version": 1,
            "task_id": "task_compound_deep_scale",
            "capabilities": {
                "isolates": ["recover_deep_spectral_conditioning"],
                "exercises": ["preserve_multi_decade_scale_homogeneity"],
            },
        },
        "task_rotational_orbit": {
            "schema_version": 1,
            "task_id": "task_rotational_orbit",
            "capabilities": {
                "isolates": [],
                "exercises": ["contract_pure_adversarial_rotation"],
            },
        },
    }
    sidecar_dir = tmp_path / capabilities.TASK_DOCUMENTATION_DIR
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    for tid, payload in task_docs.items():
        atomic_json(sidecar_dir / f"{tid}.json", payload)

    before_bytes = {
        p.name: p.read_bytes() for p in sorted(sidecar_dir.glob("*.json"))
    }
    caps_by_task = {tid: payload["capabilities"] for tid, payload in task_docs.items()}

    # Stage 1: Before splitting law_dyn -> spectral & scale probes both bind to law_dyn / sub_cond
    before = capabilities.deduce_law_experiments(tmp_path, caps_by_task)
    assert before["by_law"]["law_dyn"] == {
        "isolates": ["task_compound_deep_scale", "task_deep_critic", "task_scale_twins"],
        "exercises": ["task_rotational_orbit"],
    }
    assert before["by_sub_law"]["sub_cond"] == {
        "isolates": ["task_compound_deep_scale", "task_deep_critic", "task_scale_twins"],
        "exercises": [],
    }
    assert before["by_principle"] == {
        "gauge-invariance": {
            "isolates": ["task_compound_deep_scale", "task_deep_critic", "task_scale_twins"],
            "exercises": [],
        }
    }
    assert before["compound_multi_law_tasks"] == []

    # Stage 2: Split law_dyn into law_pullback + law_filtering + law_game AND add principle scale-symmetry
    # Touch ONLY configs/forge/laws.json — ZERO edits to task sidecar files!
    atomic_json(
        tmp_path / laws_registry.LAWS_REGISTRY,
        _synthetic_laws_v2(split_cond=True, include_extra_principle=True),
    )

    after_bytes = {
        p.name: p.read_bytes() for p in sorted(sidecar_dir.glob("*.json"))
    }
    assert after_bytes == before_bytes  # Zero task files modified!

    after = capabilities.deduce_law_experiments(tmp_path, caps_by_task)
    assert after["by_law"]["law_pullback"] == {
        "isolates": ["task_compound_deep_scale", "task_deep_critic"],
        "exercises": [],
    }
    assert after["by_law"]["law_filtering"] == {
        "isolates": ["task_scale_twins"],
        "exercises": ["task_compound_deep_scale"],
    }
    assert after["by_law"]["law_game"] == {
        "isolates": [],
        "exercises": ["task_rotational_orbit"],
    }
    assert after["by_principle"]["scale-symmetry"] == {
        "isolates": ["task_scale_twins"],
        "exercises": ["task_compound_deep_scale"],
    }
    # task_compound_deep_scale now automatically surfaces as a compound multi-law task!
    assert after["compound_multi_law_tasks"] == ["task_compound_deep_scale"]

    # Deduced isolated vs exercised sets remain disjoint and follow laws.json declaration order
    compound_deduced = capabilities.deduce_task_laws(
        tmp_path, task_docs["task_compound_deep_scale"]["capabilities"]
    )
    assert compound_deduced == {
        "isolated_laws": ["law_pullback"],
        "exercised_laws": ["law_filtering"],
        "isolated_sub_laws": ["sub_spectral"],
        "exercised_sub_laws": ["sub_scale"],
        "all_laws": ["law_pullback", "law_filtering"],
        "all_sub_laws": ["sub_spectral", "sub_scale"],
        "principles": ["gauge-invariance", "scale-symmetry"],
        "isolated_principles": ["gauge-invariance"],
        "exercised_principles": ["scale-symmetry"],
        "theory_domains": [],
        "isolated_theory_domains": [],
        "exercised_theory_domains": [],
    }


def test_blind_spot_detection_surfaces_unisolated_and_unexercised_capabilities(tmp_path: Path) -> None:
    _write_synthetic_docs(tmp_path)
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, _synthetic_capabilities_doc())
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, _synthetic_laws_v2(split_cond=True))

    task_caps = {
        "t_spectral": {
            "isolates": ["recover_deep_spectral_conditioning"],
            "exercises": ["contract_pure_adversarial_rotation"],
        },
        "t_scale": {
            "isolates": ["preserve_multi_decade_scale_homogeneity"],
            "exercises": [],
        },
    }
    report = capabilities.deduce_law_experiments(tmp_path, task_caps)

    # All 4 declared capabilities appear in by_capability, including 0-isolated blind spots
    assert list(report["by_capability"]) == [
        "recover_deep_spectral_conditioning",
        "preserve_multi_decade_scale_homogeneity",
        "contract_pure_adversarial_rotation",
        "filter_nonstationary_shocks_and_cold_wakeups",
    ]
    assert report["by_capability"]["contract_pure_adversarial_rotation"] == {
        "isolates": [],
        "exercises": ["t_spectral"],
    }
    assert report["by_capability"]["filter_nonstationary_shocks_and_cold_wakeups"] == {
        "isolates": [],
        "exercises": [],
    }
    assert report["unisolated_capabilities"] == [
        "contract_pure_adversarial_rotation",
        "filter_nonstationary_shocks_and_cold_wakeups",
    ]
    assert report["unexercised_capabilities"] == [
        "filter_nonstationary_shocks_and_cold_wakeups",
    ]
    assert report["compound_multi_law_tasks"] == ["t_spectral"]


def test_observed_capability_can_precede_an_explanation_and_an_isolating_probe(tmp_path: Path) -> None:
    _write_synthetic_docs(tmp_path)
    catalog = _synthetic_capabilities_doc()
    cid = "recover_after_condition_reversal"
    catalog["capabilities"].append({
        "id": cid,
        "title": "Recovery after a condition reversal",
        "description": "Recover held-out quality after the condition changes.",
        "domain_scope": "generative",
        "primary_observables": ["updates_to_sustained_recovery"],
        "bypass_risks": [],
        "theory_anchors": [],
    })
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, catalog)
    laws = _synthetic_laws_v2()
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, laws)
    assert capabilities.validate_capabilities_registry(tmp_path)["status"] == "valid"
    assert not any(capabilities.capability_to_laws(tmp_path)[cid].values())
    report = capabilities.deduce_law_experiments(tmp_path, {"conditional": {"isolates": [], "exercises": [cid]}})
    assert report["by_capability"][cid] == {"isolates": [], "exercises": ["conditional"]}
    assert cid in report["unisolated_capabilities"]

    # Establishing an explanatory binding also requires a source for the explanation.
    laws["laws"][0]["sub_laws"][0]["capabilities"].append(cid)
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, laws)
    with pytest.raises(ValueError, match="requires a theory_anchor"):
        capabilities.validate_capabilities_registry(tmp_path)


def test_audit_task_capability_law_alignment_reports_divergent_and_unannotated_tasks(tmp_path: Path) -> None:
    _write_synthetic_docs(tmp_path)
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, _synthetic_capabilities_doc())
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, _synthetic_laws_v2(split_cond=True))

    sidecar_dir = tmp_path / capabilities.TASK_DOCUMENTATION_DIR
    for tid in ("t_aligned", "t_divergent", "t_legacy_only", "t_without_sidecar"):
        atomic_json(tmp_path / f"configs/forge/tasks/{tid}.json", {"id": tid})
    atomic_json(
        sidecar_dir / "t_aligned.json",
        {
            "schema_version": 1,
            "task_id": "t_aligned",
            "laws": ["sub_spectral"],
            "capabilities": {
                "isolates": ["recover_deep_spectral_conditioning"],
                "exercises": [],
            },
        },
    )
    atomic_json(
        sidecar_dir / "t_divergent.json",
        {
            "schema_version": 1,
            "task_id": "t_divergent",
            "laws": ["sub_spectral"],
            "capabilities": {
                "isolates": ["preserve_multi_decade_scale_homogeneity"],
                "exercises": [],
            },
        },
    )
    atomic_json(
        sidecar_dir / "t_legacy_only.json",
        {
            "schema_version": 1,
            "task_id": "t_legacy_only",
            "laws": ["sub_game"],
        },
    )

    audit = capabilities.audit_task_capability_law_alignment(tmp_path)
    assert audit["total_tasks"] == 4
    assert audit["annotated_tasks"] == 2
    assert audit["summary"]["unbound_isolation_pairs"] == {
        "t_aligned": ["recover_deep_spectral_conditioning"],
        "t_divergent": ["preserve_multi_decade_scale_homogeneity"],
    }
    assert audit["unannotated_tasks"] == ["t_legacy_only", "t_without_sidecar"]
    assert audit["aligned_tasks"] == ["t_aligned"]
    assert list(audit["divergent_tasks"]) == ["t_divergent"]
    assert audit["divergent_tasks"]["t_divergent"]["added_sub_laws"] == ["sub_scale"]
    assert audit["divergent_tasks"]["t_divergent"]["dropped_sub_laws"] == ["sub_spectral"]

    with pytest.raises(ValueError, match="missing required 'capabilities'"):
        capabilities.audit_task_capability_law_alignment(tmp_path, require_all_annotated=True)

    # A sidecar cannot steal another task's identity or create a phantom probe.
    atomic_json(sidecar_dir / "extra.json", {"task_id": "t_aligned"})
    with pytest.raises(ValueError, match="task_id must match the filename"):
        capabilities.audit_task_capability_law_alignment(tmp_path)
    atomic_json(sidecar_dir / "extra.json", {"task_id": "extra"})
    with pytest.raises(ValueError, match="without a declared base task.*extra"):
        capabilities.audit_task_capability_law_alignment(tmp_path)


def test_alignment_resolves_gate_rows_and_rejects_contextual_or_missing_witnesses():
    task = {"id": "t", "evaluation": {"thresholds": [["gain", ">=", 1], ["gain", "<=", 2]]}}
    doc = {"capabilities": {"isolates": ["a"], "exercises": ["b"]},
           "isolation_metrics": {"a": ["gain"]}}
    assert capabilities.isolation_metric_bindings(doc, task) == {"a": task["evaluation"]["thresholds"]}
    for witness, error in [({"a": ["typo"]}, "missing declared gate metrics"),
                           ({"b": ["gain"]}, "not an isolated capability"),
                           ({"a": []}, "nonempty list")]:
        with pytest.raises(ValueError, match=error):
            capabilities.isolation_metric_bindings({**doc, "isolation_metrics": witness}, task)


def test_native_and_clock_gate_bindings_follow_their_declared_predicates():
    for task, names, expected in [
        ({"coverage_thresholds": {"min_modes": 100}, "accuracy_limits": {"mass_tv": .06}},
         ["coverage.min_modes", "accuracy.mass_tv"], [["coverage.min_modes", ">=", 100], ["accuracy.mass_tv", "<=", .06]]),
        ({"kind": "clockfree_parity", "conditions": ["restart"]},
         ["parity.restart"], [["parity.restart", "==", "exact state hash"]]),
    ]:
        doc = {"capabilities": {"isolates": ["a"], "exercises": []}, "isolation_metrics": {"a": names}}
        assert capabilities.isolation_metric_bindings(doc, {"id": "t", "evaluation": task}) == {"a": expected}
        with pytest.raises(ValueError, match="missing declared gate metrics"):
            capabilities.isolation_metric_bindings(doc, {"id": "t", "evaluation": {}})


def test_alignment_command_rejects_unbound_isolate_and_accepts_its_gate(tmp_path, capsys):
    from experiments.forge.__main__ import main

    _write_synthetic_docs(tmp_path)
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, _synthetic_capabilities_doc())
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, _synthetic_laws_v2())
    cid = "recover_deep_spectral_conditioning"
    path = tmp_path / "configs/forge/tasks/example.json"
    task = {"id": "example", "evaluation": {"thresholds": [["gain", ">=", .1]]},
            "documentation": {"capabilities": {"isolates": [cid], "exercises": []}}}
    atomic_json(path, task)
    command = ["--root", str(tmp_path), "alignment"]
    assert main(command) == 1
    assert json.loads(capsys.readouterr().out)["unbound_isolation_pairs"] == {"example": [cid]}
    task["documentation"]["isolation_metrics"] = {cid: ["gain"]}
    atomic_json(path, task)
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["unbound_isolation_pairs"] == {}

    catalog = _synthetic_capabilities_doc()["capabilities"]
    others = [cap["id"] for cap in catalog if cap["id"] != cid]
    task["documentation"]["capabilities"]["exercises"] = others
    atomic_json(path, task)
    assert main([*command, "--require-isolation"]) == 1
    assert set(json.loads(capsys.readouterr().out)["unisolated_capabilities"]) == set(others)

    task["documentation"]["capabilities"] = {"isolates": [cid, *others], "exercises": []}
    for cap in catalog:
        if cap["id"] != cid:
            metric = cap["primary_observables"][0]
            task["evaluation"]["thresholds"].append([metric, "<=", 1])
            task["documentation"]["isolation_metrics"][cap["id"]] = [metric]
    atomic_json(path, task)
    assert main([*command, "--require-isolation"]) == 0
    assert json.loads(capsys.readouterr().out)["unisolated_capabilities"] == []


def test_alignment_reports_a_valid_id_wired_to_the_wrong_theory_domain(tmp_path, capsys):
    from experiments.forge.__main__ import main
    registry = json.loads((ROOT / laws_registry.LAWS_REGISTRY).read_text())
    domain = next(d for d in registry["theory_domains"] if d["id"] == "temporal-filtering")
    domain["operational_laws"] = ["law4", "law4_game"]
    atomic_json(tmp_path / laws_registry.LAWS_REGISTRY, registry)
    atomic_json(tmp_path / capabilities.CAPABILITIES_REGISTRY, capabilities.load_capabilities(ROOT))
    atomic_json(tmp_path / "configs/forge/tasks/example.json", {
        "id": "example", "documentation": {"capabilities": {"isolates": [], "exercises": domain["capabilities"]}},
    })
    assert main(["--root", str(tmp_path), "alignment", "--check-crosswalk"]) == 1
    assert json.loads(capsys.readouterr().out)["domain_crosswalk_differences"] == {
        "temporal-filtering": {"only_via_capabilities": ["law4_cond"], "only_direct": ["law4_game"]},
    }


def test_current_attributions_preserve_the_measured_objects():
    audit = capabilities.audit_task_capability_law_alignment(ROOT)
    by_cap = audit["coverage"]["by_capability"]
    for tid in ("fl_law44_two_scale_stationary", "fl_law4_cond_scale_shock_and_nvfp4",
                "fl_law2_deriv_gn_vit_sprites_v3"):
        assert tid in by_cap["maintain_scale_equivariant_critic_slope"]["exercises"]
    for tid in ("bytegan_hypercube8", "bytegan_bigan_dictionary"):
        assert tid not in by_cap["resolve_noisy_discrete_atomic_support"]["isolates"]
        metrics = audit["by_task"][tid]["isolation_metrics"]["recover_exact_discrete_codebook"]
        assert ["valid_unique_bytes", "==", 256] in metrics
    lp = "recover_cost_conditioned_optima"
    assert "global_minima_lp_polytope" in by_cap[lp]["isolates"]
    lp_theory = audit["by_task"]["global_minima_lp_polytope"]["theory"]
    assert lp_theory["isolated_sub_laws"] == ["law3_obs"]
    assert lp_theory["isolated_theory_domains"] == ["identifiability"]
    assert audit["summary"]["domain_crosswalk_differences"] == {}


def _assert_coverage_matches_declarations(coverage, task_caps):
    """Independently reconstruct the expected isolating and contextual task sets."""
    capability_ids = set(capabilities.capability_ids(ROOT))
    expected = {cid: {"isolates": [], "exercises": []} for cid in capability_ids}
    for task_id, block in sorted(task_caps.items()):
        for role in ("isolates", "exercises"):
            for cid in block[role]:
                expected[cid][role].append(task_id)
    assert coverage["by_capability"] == expected
    assert set(coverage["unisolated_capabilities"]) == {cid for cid, tasks in expected.items() if not tasks["isolates"]}
    assert set(coverage["unexercised_capabilities"]) == {
        cid for cid, tasks in expected.items() if not tasks["isolates"] and not tasks["exercises"]
    }


def test_current_task_coverage_reports_all_declared_capabilities_and_gaps() -> None:
    sidecars = (ROOT / capabilities.TASK_DOCUMENTATION_DIR).glob("*.json")
    task_caps = {p.stem: json.loads(p.read_text())["capabilities"] for p in sidecars}
    audit = capabilities.audit_task_capability_law_alignment(ROOT, require_all_annotated=True)
    assert audit["total_tasks"] == audit["annotated_tasks"] == len(task_caps)
    assert audit["unannotated_tasks"] == []
    assert audit["summary"]["unbound_isolation_pairs"] == {}
    _assert_coverage_matches_declarations(audit["coverage"], task_caps)


def test_discriminator_stability_early_tiers_report_their_own_coverage() -> None:
    view = json.loads((ROOT / "configs/forge/views/discriminator_stability.json").read_text())
    task_ids = {
        row["task"] for row in view["assignments"]
        if row["qualification_tier"] in (1, 2) and row["importance"] in {"required", "stretch", "held"}
    }
    task_caps = {
        tid: json.loads((ROOT / capabilities.TASK_DOCUMENTATION_DIR / f"{tid}.json").read_text())["capabilities"]
        for tid in task_ids
    }
    coverage = capabilities.deduce_law_experiments(ROOT, task_caps)
    _assert_coverage_matches_declarations(coverage, task_caps)
    for domain in laws_registry.theory_domains(ROOT):
        demanded = set(domain["capabilities"])
        expected = {tid for tid, block in task_caps.items() if demanded.intersection(block["isolates"])}
        assert set(coverage["by_theory_domain"][domain["id"]]["isolates"]) == expected
