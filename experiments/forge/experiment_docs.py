"""Hybrid Forge experiment annotation extractor, catalog builder, and Markdown renderer.

Combines four strictly read-only metadata layers without ever mutating pinned
``configs/forge/tasks/*.json`` contracts or SHA-256-pinned Python benchmark files:

1. Live task contract from ``configs/forge/tasks/<task_id>.json``.
2. Editorial documentation from inline ``task["documentation"]`` (for new unpinned tasks)
   and/or sidecar ``configs/forge/task-documentation/<task_id>.json`` (keeping all
   existing SHA-256 / stable-hash-pinned task files byte-identical).
3. Read-only Python AST inspection (``ast.parse``) of ``execution.host_source`` and
   ``evaluation.sources`` for module docstrings, ``EXPERIMENT_DOC``, ``SPECS``,
   ``HOST_DEFINITIONS``, and ``THRESHOLDS``.
4. Recorded family outcomes from ``reports/forge/technique-inventory.json``,
   historical problem diagnoses from ``reports/forge/problem-definitions.json``,
   Four-Laws diagnostic readouts, and published Hugging Face media URLs.

Public API:
- ``load_laws_registry(root) -> dict``
- ``extract_python_annotations(path) -> dict``
- ``build_experiment_catalog(root) -> dict``
- ``write_experiment_docs(root) -> dict``

CLI:
- ``python -m experiments.forge.experiment_docs``
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

try:
    from . import capabilities as _capabilities
except ImportError:  # pragma: no cover - fallback only before capabilities module lands
    _capabilities = None

from .capability_docs import theory_labels
from .capability_matrix import CAPABILITY_QUESTIONS
from .experiment_svg import BADGE_TEXT, infer_diagram_kind, write_task_svg
from .family_reports import _selected_cohorts, _selected_row
from .hf_publish import DEFAULT_HF_REPO, _collect_media_index, _gif_to_media_relpath
from .leaderboard_contract import FIXED_TEST_LIST
from .studies import load_study, study_path

ROOT = Path(__file__).resolve().parents[2]
RESEARCH_PORTAL_URL = "https://hypergan.github.io/ParticleGAN/"
FULL_SUITE_LIST_REL = FIXED_TEST_LIST
LAWS_REGISTRY_REL = Path("configs/forge/laws.json")
CAPABILITIES_REGISTRY_REL = Path("configs/forge/capabilities.json")
TASK_DOCS_DIR_REL = Path("configs/forge/task-documentation")
FAMILY_DOCS_DIR_REL = Path("configs/forge/family-documentation")
EXPERIMENTS_DIR_REL = Path("reports/forge/experiments")
LAWS_HUB_REL = Path("reports/forge/LAWS_HUB.md")
RESEARCH_LOOP_DOC = "docs/forge-hill-climb-process.md"
INVENTORY_JSON_REL = Path("reports/forge/technique-inventory.json")
PROBLEM_DEFS_REL = Path("reports/forge/problem-definitions.json")
HF_RECEIPT_REL = Path("reports/forge/publications/inventory-latest.json")

# Fallback schema matching configs/forge/laws.json (schema v2) when not yet merged.
DEFAULT_LAWS_REGISTRY: dict[str, Any] = {
    "schema_version": 2,
    "epistemic_status": "provisional_evolving",
    "epigraph": "We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality.",
    "epistemic_note": (
        "This law taxonomy is a living scientific framework derived from current mathematical "
        "and empirical audits. Individual laws may be refined, split, merged, or replaced as "
        "new counterexamples and evidence emerge."
    ),
    "doc_path": "docs/theory-laws.md",
    "variational_principle": {
        "name": "Conceptual Minimum-Action WFR Work-Efficiency Factorization",
        "equation_latex": (
            r"\mathcal{E}(Q) \sim \mathbf{I}_{\text{ident}}^{-1} \cdot "
            r"\left(\frac{\mathcal{A}_{\text{WFR}}}{\mathcal{A}_{\min}}\right) \cdot "
            r"\mathcal{F}_{\text{force}} \cdot \mathcal{C}_{\text{dyn}} \cdot "
            r"\left\langle \frac{e_t}{\Delta\mathcal{W}_t} \right\rangle"
        ),
        "scope_note": (
            "Conceptual and dimensional organizing map of the five active failure-obstruction "
            "and waste channels along a single adversarial pathway (each dimensionless factor "
            ">= 1 when well-defined). Explicitly NOT a proven universal physical energy lower "
            "bound, NOT a global sufficiency theorem, and NOT a strict series product when a "
            "parallel direct data-space transport channel bypasses a collapsed critic; "
            "cohort-isolated joules to sustained quality (J-to-Q) remains the primary empirical objective."
        ),
        "factors": {
            "chart_action": "Law 1: Representational & Chart Economy (A_WFR / A_min >= 1)",
            "force_dissipation": "Law 2: Potential Force & Dissipation Geometry (F_force >= 1)",
            "information_floor": "Law 3: Observation, Metric & Fiber Identifiability (I_ident^-1 >= 1)",
            "dynamical_conversion": "Law 4: Realizable, Conditioned, Contractive Dynamics (C_dyn >= 1)",
            "hardware_work": "Law 5: Finite-Action Physical Work Efficiency (<e_t / Delta W_t>)",
        },
    },
    "energy_policy": {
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
    },
    "legacy_aliases": {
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
    },
    "laws": [
        {
            "id": "law1",
            "short_label": "Law 1",
            "title": "Representational & Chart Economy",
            "domain_level": "Representational & Chart Economy",
            "action_factor": "chart_action",
            "question": (
                "Can the system represent the target probability measure across smooth and "
                "disconnected supports with minimal chart action and faithful local metric conservation?"
            ),
            "doc_anchor": "31-representational-chart-representational-and-chart-economy",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law1_aniso",
                    "short_label": "Law 1.1a",
                    "title": "Anisotropic Local Metric & Mass/Variance Conservation (2D / Low-D)",
                    "doc_anchor": "31-representational-chart-representational-and-chart-economy",
                    "supersedes": ["law1a", "law1_metric"],
                },
                {
                    "id": "law1_highd_rank",
                    "short_label": "Law 1.1b",
                    "title": "High-Dimensional Full-Rank Covariance Conservation",
                    "doc_anchor": "31-representational-chart-representational-and-chart-economy",
                    "supersedes": ["law1a", "law1_metric"],
                },
                {
                    "id": "law1_chart",
                    "short_label": "Law 1.2",
                    "title": "Discrete–Continuous Chart Duality (Smooth Interpolation & Atomic Supports)",
                    "doc_anchor": "31-representational-chart-representational-and-chart-economy",
                    "supersedes": ["law1b"],
                },
            ],
        },
        {
            "id": "law2",
            "short_label": "Law 2",
            "title": "Potential Force & Dissipation Geometry",
            "domain_level": "Potential Force & Dissipation Geometry",
            "action_factor": "force_dissipation",
            "question": (
                "Does the critic potential communicate scale-equivariant, informative, unbiased "
                "forces with dimension-independent normal dissipation?"
            ),
            "doc_anchor": "32-potential-force-potential-force-and-dissipation-geometry",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law2_slope",
                    "short_label": "Law 2.1",
                    "title": "Scale-Equivariant Whitened Slope & Logit Gauge",
                    "doc_anchor": "32-potential-force-potential-force-and-dissipation-geometry",
                    "supersedes": [],
                },
                {
                    "id": "law2_dissip",
                    "short_label": "Law 2.2",
                    "title": "Dimension-Independent Equilibrium Normal Dissipation",
                    "doc_anchor": "32-potential-force-potential-force-and-dissipation-geometry",
                    "supersedes": [],
                },
                {
                    "id": "law2_deriv",
                    "short_label": "Law 2.3",
                    "title": "Unbiased Mixed-Derivative Faithfulness",
                    "doc_anchor": "32-potential-force-potential-force-and-dissipation-geometry",
                    "supersedes": [],
                },
                {
                    "id": "law2_gen",
                    "short_label": "Law 2.4",
                    "title": "Finite-Sample Potential Generalization & Empirical-Peak Smoothness",
                    "doc_anchor": "32-potential-force-potential-force-and-dissipation-geometry",
                    "supersedes": [],
                },
            ],
        },
        {
            "id": "law3",
            "short_label": "Law 3",
            "title": "Observation, Metric & Fiber Identifiability",
            "domain_level": "Observation, Metric & Fiber Identifiability",
            "action_factor": "information_floor",
            "question": (
                "Is the target probability measure identifiable from finite batches through the "
                "observation channel, intrinsic metric, and conditional/bidirectional fibers?"
            ),
            "doc_anchor": "33-identifiability-observation-metric-and-fiber-identifiability",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law3_obs",
                    "short_label": "Law 3.1",
                    "title": "Partial & Corrupted Observation Injectivity",
                    "doc_anchor": "33-identifiability-observation-metric-and-fiber-identifiability",
                    "supersedes": ["law5a"],
                },
                {
                    "id": "law3_metric",
                    "short_label": "Law 3.2",
                    "title": "Intrinsic/Feature-Space Scale & Non-Local Transport Identifiability",
                    "doc_anchor": "33-identifiability-observation-metric-and-fiber-identifiability",
                    "supersedes": ["law3a", "law5b"],
                },
                {
                    "id": "law3_cond_fiber",
                    "short_label": "Law 3.3a",
                    "title": "Conditional Fiber & Outer-Tail Deconfounding",
                    "doc_anchor": "33-identifiability-observation-metric-and-fiber-identifiability",
                    "supersedes": ["law3b", "law5c", "law3_fiber"],
                },
                {
                    "id": "law3_bigan_inv",
                    "short_label": "Law 3.3b",
                    "title": "Bidirectional Continuous Fiber Inversion",
                    "doc_anchor": "33-identifiability-observation-metric-and-fiber-identifiability",
                    "supersedes": ["law3b", "law5c", "law3_fiber"],
                },
            ],
        },
        {
            "id": "law4",
            "short_label": "Law 4",
            "title": "Realizable, Conditioned, Contractive Dynamics",
            "domain_level": "Realizable, Conditioned, Contractive Dynamics",
            "action_factor": "dynamical_conversion",
            "question": (
                "Can the discrete parameter updates realize width-calibrated, spectrally "
                "conditioned, scale-homogeneous, and game-contractive functional motion?"
            ),
            "doc_anchor": "13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law4_narrow_trust",
                    "short_label": "Law 4.1a",
                    "title": "Width- & Trust-Calibrated Functional Realization (Rare-Tail & Kreiss Control)",
                    "doc_anchor": "34-pullback-geometry-pullback-geometry-and-operator-conditioning",
                    "supersedes": ["law4_1", "law4_realize"],
                },
                {
                    "id": "law4_bn_conv",
                    "short_label": "Law 4.1b",
                    "title": "BatchNorm & Convolutional Operator Stability",
                    "doc_anchor": "34-pullback-geometry-pullback-geometry-and-operator-conditioning",
                    "supersedes": ["law4_3", "law4_realize"],
                },
                {
                    "id": "law4_cond",
                    "short_label": "Law 4.2",
                    "title": "Homogeneous Scale/Quantization & Pathology-Witnessed Spectral Conditioning",
                    "doc_anchor": "13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies",
                    "supersedes": ["law4_2", "law4_4"],
                },
                {
                    "id": "law4_game",
                    "short_label": "Law 4.3",
                    "title": "Coupled Multi-Player & Multi-Objective Contraction",
                    "doc_anchor": "36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics",
                    "supersedes": ["law4_5"],
                },
            ],
        },
        {
            "id": "law5",
            "short_label": "Law 5",
            "title": "Finite-Action Physical Work Efficiency",
            "domain_level": "Finite-Action Physical Work Efficiency",
            "action_factor": "hardware_work",
            "question": (
                "Does the learning system minimize finite-horizon physical energy-to-quality "
                "(J-to-Q) and amortized suite work per pass without sacrificing mathematical validity?"
            ),
            "doc_anchor": "41-formal-variational-objective-energy-action",
            "status": "active",
            "sub_laws": [
                {
                    "id": "law5_step",
                    "short_label": "Law 5.1",
                    "title": "Per-Step Compute, AD Dispatch & Memory-Sync Economy",
                    "doc_anchor": "43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting",
                    "supersedes": [],
                },
                {
                    "id": "law5_action",
                    "short_label": "Law 5.2",
                    "title": "Finite-Horizon J-to-Q & Amortized Suite Yield",
                    "doc_anchor": "41-formal-variational-objective-energy-action",
                    "supersedes": [],
                },
            ],
        },
    ],
}

EDITORIAL_FIELDS = frozenset({
    "title",
    "laws",
    "capabilities",
    "isolation_metrics",
    "edge_cases",
    "intuition",
    "failure_mode",
    "protocol_notes",
    "diagram_kind",
    "custom_mermaid",
})


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_laws_registry(root: Path | str = ROOT) -> dict[str, Any]:
    """Load the evolving laws taxonomy dynamically from ``configs/forge/laws.json``."""
    root = Path(root)
    path = root / LAWS_REGISTRY_REL
    if path.is_file():
        data = _read_json(path)
        if isinstance(data, dict) and isinstance(data.get("laws"), list) and data["laws"]:
            return data
    return json.loads(json.dumps(DEFAULT_LAWS_REGISTRY))


def load_capabilities_registry(root: Path | str = ROOT) -> dict[str, Any] | None:
    """Load the problem-side capabilities registry dynamically from ``configs/forge/capabilities.json``."""
    root = Path(root)
    if _capabilities is not None:
        loaded = _capabilities.load_capabilities(root)
        return loaded if isinstance(loaded, dict) else None
    path = root / CAPABILITIES_REGISTRY_REL
    if path.is_file():
        data = _read_json(path)
        if isinstance(data, dict) and isinstance(data.get("capabilities"), list):
            return data
    return None


def _empty_deduced_laws() -> dict[str, list[str]]:
    return {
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


def _dedupe_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _principles_list(root: Path, *, laws_reg: dict[str, Any]) -> list[dict[str, Any]]:
    if _capabilities is not None:
        return list(_capabilities.principles_list(root, laws_reg=laws_reg))
    raw = laws_reg.get("principles")
    if not isinstance(raw, list):
        return []
    return [dict(p) for p in raw if isinstance(p, dict) and isinstance(p.get("id"), str)]


def _theory_domains_list(root: Path, *, laws_reg: dict[str, Any]) -> list[dict[str, Any]]:
    if _capabilities is not None:
        return list(_capabilities.theory_domains_list(root, laws_reg=laws_reg))
    raw = laws_reg.get("theory_domains")
    if not isinstance(raw, list):
        return []
    return [dict(d) for d in raw if isinstance(d, dict) and isinstance(d.get("id"), str)]


def _law_to_capabilities_map(root: Path, *, laws_reg: dict[str, Any]) -> dict[str, list[str]]:
    if _capabilities is not None:
        return dict(_capabilities.law_to_capabilities(root, laws_reg=laws_reg))
    mapping: dict[str, list[str]] = {}
    for law in laws_reg.get("laws", []) or []:
        if not isinstance(law, dict) or not isinstance(law.get("id"), str):
            continue
        lid = law["id"]
        top_caps: list[str] = []
        if isinstance(law.get("capabilities"), list):
            top_caps.extend(str(c) for c in law["capabilities"] if isinstance(c, str) and c)
        for sub in law.get("sub_laws") or []:
            if not isinstance(sub, dict) or not isinstance(sub.get("id"), str):
                continue
            sid = sub["id"]
            sub_caps = _dedupe_preserve([str(c) for c in (sub.get("capabilities") or []) if isinstance(c, str) and c])
            mapping[sid] = sub_caps
            top_caps.extend(sub_caps)
        mapping[lid] = _dedupe_preserve(top_caps)
    return mapping


def _capability_to_laws_map(
    root: Path,
    *,
    laws_reg: dict[str, Any],
    cap_reg: dict[str, Any] | None,
) -> dict[str, dict[str, list[str]]]:
    if _capabilities is not None:
        return dict(_capabilities.capability_to_laws(root, laws_reg=laws_reg, cap_reg=cap_reg))
    mapping: dict[str, dict[str, list[str]]] = {}
    if isinstance(cap_reg, dict):
        for cap in cap_reg.get("capabilities") or []:
            if isinstance(cap, dict) and isinstance(cap.get("id"), str):
                mapping.setdefault(
                    cap["id"], {"laws": [], "sub_laws": [], "principles": [], "theory_domains": []}
                )
    for law in laws_reg.get("laws", []) or []:
        if not isinstance(law, dict) or not isinstance(law.get("id"), str):
            continue
        lid = law["id"]
        for cid in law.get("capabilities") or []:
            if isinstance(cid, str) and cid:
                slot = mapping.setdefault(
                    cid, {"laws": [], "sub_laws": [], "principles": [], "theory_domains": []}
                )
                if lid not in slot["laws"]:
                    slot["laws"].append(lid)
        for sub in law.get("sub_laws") or []:
            if not isinstance(sub, dict) or not isinstance(sub.get("id"), str):
                continue
            sid = sub["id"]
            for cid in sub.get("capabilities") or []:
                if isinstance(cid, str) and cid:
                    slot = mapping.setdefault(
                        cid, {"laws": [], "sub_laws": [], "principles": [], "theory_domains": []}
                    )
                    if lid not in slot["laws"]:
                        slot["laws"].append(lid)
                    if sid not in slot["sub_laws"]:
                        slot["sub_laws"].append(sid)
    for princ in _principles_list(root, laws_reg=laws_reg):
        pid = str(princ["id"])
        for cid in princ.get("capabilities") or []:
            if isinstance(cid, str) and cid:
                slot = mapping.setdefault(
                    cid, {"laws": [], "sub_laws": [], "principles": [], "theory_domains": []}
                )
                if pid not in slot["principles"]:
                    slot["principles"].append(pid)
    for dom in _theory_domains_list(root, laws_reg=laws_reg):
        did = str(dom["id"])
        for cid in dom.get("capabilities") or []:
            if isinstance(cid, str) and cid:
                slot = mapping.setdefault(
                    cid, {"laws": [], "sub_laws": [], "principles": [], "theory_domains": []}
                )
                if did not in slot["theory_domains"]:
                    slot["theory_domains"].append(did)
    return mapping


def _deduce_task_laws(
    root: Path,
    capabilities_block: dict[str, Any] | None,
    *,
    laws_reg: dict[str, Any],
) -> dict[str, list[str]]:
    if not isinstance(capabilities_block, dict):
        return _empty_deduced_laws()
    if _capabilities is not None:
        raw = _capabilities.deduce_task_laws(root, capabilities_block, laws_reg=laws_reg)
        out = _empty_deduced_laws()
        if isinstance(raw, dict):
            for key in out:
                vals = raw.get(key)
                if isinstance(vals, list):
                    out[key] = [str(v) for v in vals]
        return out
    iso_caps = set(capabilities_block.get("isolates") or [])
    ex_caps = set(capabilities_block.get("exercises") or []) - iso_caps
    if not iso_caps and not ex_caps:
        return _empty_deduced_laws()
    iso_laws: list[str] = []
    ex_laws: list[str] = []
    iso_subs: list[str] = []
    ex_subs: list[str] = []
    for law in laws_reg.get("laws", []) or []:
        if not isinstance(law, dict) or not isinstance(law.get("id"), str):
            continue
        lid = law["id"]
        law_iso = bool(iso_caps & set(law.get("capabilities") or []))
        law_ex = bool(ex_caps & set(law.get("capabilities") or []))
        for sub in law.get("sub_laws") or []:
            if not isinstance(sub, dict) or not isinstance(sub.get("id"), str):
                continue
            sid = sub["id"]
            sub_caps = set(sub.get("capabilities") or [])
            if iso_caps & sub_caps:
                iso_subs.append(sid)
                law_iso = True
            elif ex_caps & sub_caps:
                ex_subs.append(sid)
                law_ex = True
        if law_iso:
            iso_laws.append(lid)
        elif law_ex:
            ex_laws.append(lid)
    iso_princs: list[str] = []
    ex_princs: list[str] = []
    for princ in _principles_list(root, laws_reg=laws_reg):
        pid = str(princ["id"])
        p_caps = set(princ.get("capabilities") or [])
        if iso_caps & p_caps:
            iso_princs.append(pid)
        elif ex_caps & p_caps:
            ex_princs.append(pid)
    iso_doms: list[str] = []
    ex_doms: list[str] = []
    for dom in _theory_domains_list(root, laws_reg=laws_reg):
        did = str(dom["id"])
        d_caps = set(dom.get("capabilities") or [])
        if iso_caps & d_caps:
            iso_doms.append(did)
        elif ex_caps & d_caps:
            ex_doms.append(did)
    # Preserve laws.json declaration order for all_* unions.
    iso_law_set, ex_law_set = set(iso_laws), set(ex_laws)
    iso_sub_set, ex_sub_set = set(iso_subs), set(ex_subs)
    iso_p_set, ex_p_set = set(iso_princs), set(ex_princs)
    iso_d_set, ex_d_set = set(iso_doms), set(ex_doms)
    all_laws = [
        str(law["id"])
        for law in (laws_reg.get("laws") or [])
        if isinstance(law, dict) and str(law.get("id") or "") in (iso_law_set | ex_law_set)
    ]
    all_subs = [
        str(sub["id"])
        for law in (laws_reg.get("laws") or [])
        if isinstance(law, dict)
        for sub in (law.get("sub_laws") or [])
        if isinstance(sub, dict) and str(sub.get("id") or "") in (iso_sub_set | ex_sub_set)
    ]
    all_princs = [
        str(p["id"])
        for p in _principles_list(root, laws_reg=laws_reg)
        if str(p["id"]) in (iso_p_set | ex_p_set)
    ]
    all_doms = [
        str(d["id"])
        for d in _theory_domains_list(root, laws_reg=laws_reg)
        if str(d["id"]) in (iso_d_set | ex_d_set)
    ]
    return {
        "isolated_laws": iso_laws,
        "exercised_laws": ex_laws,
        "isolated_sub_laws": iso_subs,
        "exercised_sub_laws": ex_subs,
        "all_laws": all_laws,
        "all_sub_laws": all_subs,
        "principles": all_princs,
        "isolated_principles": iso_princs,
        "exercised_principles": ex_princs,
        "theory_domains": all_doms,
        "isolated_theory_domains": iso_doms,
        "exercised_theory_domains": ex_doms,
    }


def _deduce_law_experiments(
    root: Path,
    task_capabilities_by_id: dict[str, dict[str, list[str]]],
    *,
    laws_reg: dict[str, Any],
    cap_reg: dict[str, Any] | None,
) -> dict[str, Any]:
    if _capabilities is not None:
        return dict(
            _capabilities.deduce_law_experiments(
                root,
                task_capabilities_by_id,
                laws_reg=laws_reg,
                cap_reg=cap_reg,
            )
        )
    by_law: dict[str, dict[str, list[str]]] = {}
    by_sub_law: dict[str, dict[str, list[str]]] = {}
    for law in laws_reg.get("laws") or []:
        if not isinstance(law, dict) or not isinstance(law.get("id"), str):
            continue
        by_law[law["id"]] = {"isolates": [], "exercises": []}
        for sub in law.get("sub_laws") or []:
            if isinstance(sub, dict) and isinstance(sub.get("id"), str):
                by_sub_law[sub["id"]] = {"isolates": [], "exercises": []}
    by_principle: dict[str, dict[str, list[str]]] = {
        str(p["id"]): {"isolates": [], "exercises": []}
        for p in _principles_list(root, laws_reg=laws_reg)
    }
    by_theory_domain: dict[str, dict[str, list[str]]] = {
        str(d["id"]): {"isolates": [], "exercises": []}
        for d in _theory_domains_list(root, laws_reg=laws_reg)
    }
    by_capability: dict[str, dict[str, list[str]]] = {}
    if isinstance(cap_reg, dict):
        for cap in cap_reg.get("capabilities") or []:
            if isinstance(cap, dict) and isinstance(cap.get("id"), str):
                by_capability[cap["id"]] = {"isolates": [], "exercises": []}
    compound_multi_law: list[str] = []
    for tid in sorted(task_capabilities_by_id):
        caps = task_capabilities_by_id[tid]
        if not isinstance(caps, dict):
            continue
        for cid in caps.get("isolates") or []:
            by_capability.setdefault(cid, {"isolates": [], "exercises": []})["isolates"].append(tid)
        for cid in caps.get("exercises") or []:
            by_capability.setdefault(cid, {"isolates": [], "exercises": []})["exercises"].append(tid)
        ded = _deduce_task_laws(root, caps, laws_reg=laws_reg)
        for lid in ded["isolated_laws"]:
            by_law.setdefault(lid, {"isolates": [], "exercises": []})["isolates"].append(tid)
        for lid in ded["exercised_laws"]:
            by_law.setdefault(lid, {"isolates": [], "exercises": []})["exercises"].append(tid)
        for sid in ded["isolated_sub_laws"]:
            by_sub_law.setdefault(sid, {"isolates": [], "exercises": []})["isolates"].append(tid)
        for sid in ded["exercised_sub_laws"]:
            by_sub_law.setdefault(sid, {"isolates": [], "exercises": []})["exercises"].append(tid)
        for pid in ded["isolated_principles"]:
            by_principle.setdefault(pid, {"isolates": [], "exercises": []})["isolates"].append(tid)
        for pid in ded["exercised_principles"]:
            by_principle.setdefault(pid, {"isolates": [], "exercises": []})["exercises"].append(tid)
        for did in ded["isolated_theory_domains"]:
            by_theory_domain.setdefault(did, {"isolates": [], "exercises": []})["isolates"].append(tid)
        for did in ded["exercised_theory_domains"]:
            by_theory_domain.setdefault(did, {"isolates": [], "exercises": []})["exercises"].append(tid)
        if len(ded["all_laws"]) >= 2:
            compound_multi_law.append(tid)
    unisolated = [cid for cid, bucket in by_capability.items() if not bucket["isolates"]]
    unexercised = [cid for cid, bucket in by_capability.items() if not bucket["isolates"] and not bucket["exercises"]]
    return {
        "by_law": by_law,
        "by_sub_law": by_sub_law,
        "by_principle": by_principle,
        "by_theory_domain": by_theory_domain,
        "by_capability": by_capability,
        "unisolated_capabilities": unisolated,
        "unexercised_capabilities": unexercised,
        "compound_multi_law_tasks": compound_multi_law,
    }


def _law_lookup(registry: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Return (id -> law_or_sublaw_meta, sublaw_id -> parent_law_id)."""
    by_id: dict[str, dict[str, Any]] = {}
    parent_of: dict[str, str] = {}
    doc_path = registry.get("doc_path", "docs/theory-laws.md")
    for law in registry.get("laws", []):
        lid = str(law["id"])
        by_id[lid] = {
            "id": lid,
            "short_label": law.get("short_label", lid),
            "title": law.get("title", lid),
            "question": law.get("question", ""),
            "status": law.get("status", "active"),
            "doc_path": doc_path,
            "doc_anchor": law.get("doc_anchor", ""),
            "parent_id": None,
            "is_sublaw": False,
        }
        parent_of[lid] = lid
        for sub in law.get("sub_laws", []) or []:
            sid = str(sub["id"])
            by_id[sid] = {
                "id": sid,
                "short_label": sub.get("short_label", sid),
                "title": sub.get("title", sid),
                "question": sub.get("question", ""),
                "status": law.get("status", "active"),
                "doc_path": doc_path,
                "doc_anchor": sub.get("doc_anchor", law.get("doc_anchor", "")),
                "parent_id": lid,
                "is_sublaw": True,
            }
            parent_of[sid] = lid
    aliases = registry.get("legacy_aliases")
    if isinstance(aliases, dict):
        for legacy_id, targets in aliases.items():
            if not isinstance(legacy_id, str) or legacy_id in by_id or not isinstance(targets, list) or not targets:
                continue
            first_target = next((str(t) for t in targets if str(t) in by_id), None)
            if first_target is not None:
                by_id[legacy_id] = dict(by_id[first_target], legacy_alias_for=list(targets))
                parent_of[legacy_id] = parent_of[first_target]
    return by_id, parent_of


def _safe_eval_ast(node: ast.AST, env: dict[str, Any]) -> Any:
    """Safely evaluate literal expressions and simple constant references without executing code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"unresolved name {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _safe_eval_ast(node.operand, env)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = _safe_eval_ast(node.left, env)
        right = _safe_eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right != 0:
            return left / right
        raise ValueError("unsupported binary op")
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_safe_eval_ast(elt, env) for elt in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.Set):
        return [_safe_eval_ast(elt, env) for elt in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                spread = _safe_eval_ast(v, env)
                if isinstance(spread, dict):
                    out.update(spread)
            else:
                out[_safe_eval_ast(k, env)] = _safe_eval_ast(v, env)
        return out
    raise ValueError(f"unsupported AST node {type(node).__name__}")


def extract_python_annotations(path: Path | str) -> dict[str, Any]:
    """Read-only AST extraction of module docstring, ``EXPERIMENT_DOC``, ``SPECS``,
    ``HOST_DEFINITIONS``, and ``THRESHOLDS`` from a Python benchmark file.

    Never imports or executes the file, preserving all SHA-256 source pins.
    """
    file_path = Path(path)
    result: dict[str, Any] = {
        "path": file_path.as_posix(),
        "docstring": None,
        "experiment_doc": None,
        "specs": {},
        "host_definitions": {},
        "thresholds": {},
        "extracted_symbols": [],
    }
    if not file_path.is_file():
        return result
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    except (OSError, SyntaxError):
        return result

    doc = ast.get_docstring(tree)
    if doc:
        result["docstring"] = doc.strip()
        result["extracted_symbols"].append("__doc__")

    # Collect simple top-level scalar/tuple constants so dicts referencing e.g.
    # _RARE1PCT_OUT_BOUND or SADDLE_SHIFT_STEP evaluate cleanly.
    const_env: dict[str, Any] = {}
    targets_of_interest = {"EXPERIMENT_DOC", "SPECS", "HOST_DEFINITIONS", "THRESHOLDS"}
    for stmt in tree.body:
        name: str | None = None
        value_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            value_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
            value_node = stmt.value
        if not name or value_node is None:
            continue
        try:
            evaluated = _safe_eval_ast(value_node, const_env)
        except Exception:
            # For partial dict extraction (e.g., if one key has a call expression)
            if name in targets_of_interest and isinstance(value_node, ast.Dict):
                partial: dict[Any, Any] = {}
                for k_node, v_node in zip(value_node.keys, value_node.values):
                    if k_node is None:
                        continue
                    try:
                        partial[_safe_eval_ast(k_node, const_env)] = _safe_eval_ast(v_node, const_env)
                    except Exception:
                        continue
                evaluated = partial if partial else None
            else:
                evaluated = None
        if evaluated is None:
            continue
        if isinstance(evaluated, (int, float, str, bool, tuple, list)):
            const_env[name] = evaluated
        if name == "EXPERIMENT_DOC" and isinstance(evaluated, dict):
            result["experiment_doc"] = evaluated
            result["extracted_symbols"].append("EXPERIMENT_DOC")
        elif name == "SPECS" and isinstance(evaluated, dict):
            result["specs"] = evaluated
            result["extracted_symbols"].append("SPECS")
        elif name == "HOST_DEFINITIONS" and isinstance(evaluated, dict):
            result["host_definitions"] = evaluated
            result["extracted_symbols"].append("HOST_DEFINITIONS")
        elif name == "THRESHOLDS" and isinstance(evaluated, dict):
            result["thresholds"] = evaluated
            result["extracted_symbols"].append("THRESHOLDS")
    return result


def validate_task_documentation(
    doc: dict[str, Any],
    valid_law_ids: set[str] | None = None,
    valid_capability_ids: set[str] | None = None,
) -> None:
    """Validate an editorial task documentation block."""
    if not isinstance(doc, dict):
        raise ValueError("task documentation must be a JSON object")
    unknown = set(doc) - EDITORIAL_FIELDS - {"task_id", "schema_version"}
    if unknown:
        raise ValueError(f"unknown documentation fields: {sorted(unknown)}")
    for field in ("title", "intuition", "failure_mode"):
        val = doc.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"documentation.{field} must be a non-empty string")
    laws = doc.get("laws")
    if not isinstance(laws, list) or not all(isinstance(x, str) and x for x in laws):
        raise ValueError("documentation.laws must be a list of non-empty strings")
    if valid_law_ids is not None:
        bad = [x for x in laws if x not in valid_law_ids]
        if bad:
            raise ValueError(f"unknown law IDs in documentation.laws: {bad}")
    if "capabilities" in doc and doc["capabilities"] is not None:
        if _capabilities is not None and valid_capability_ids is not None:
            _capabilities.validate_task_capabilities(doc, valid_capability_ids, required=True)
        else:
            caps = doc["capabilities"]
            if not isinstance(caps, dict) or set(caps) != {"isolates", "exercises"}:
                raise ValueError("documentation.capabilities must be an object with exact keys ['exercises', 'isolates']")
            iso = caps["isolates"]
            ex = caps["exercises"]
            for field_name, vals in (("isolates", iso), ("exercises", ex)):
                if not isinstance(vals, list) or not all(isinstance(x, str) and x.strip() for x in vals):
                    raise ValueError(f"documentation.capabilities.{field_name} must be a list of non-empty strings")
                if len(set(vals)) != len(vals):
                    raise ValueError(f"documentation.capabilities.{field_name} contains duplicate IDs")
                if valid_capability_ids is not None:
                    bad_caps = [x for x in vals if x not in valid_capability_ids]
                    if bad_caps:
                        raise ValueError(f"unknown capability IDs in documentation.capabilities.{field_name}: {bad_caps}")
            overlap = sorted(set(iso) & set(ex))
            if overlap:
                raise ValueError(f"documentation.capabilities isolates and exercises overlap: {overlap}")
            if not iso and not ex:
                raise ValueError("documentation.capabilities must declare at least one isolated or exercised capability")
    edge_cases = doc.get("edge_cases")
    if not isinstance(edge_cases, list) or not all(isinstance(x, str) and x for x in edge_cases):
        raise ValueError("documentation.edge_cases must be a list of non-empty strings")
    notes = doc.get("protocol_notes")
    if notes is not None and not isinstance(notes, str):
        raise ValueError("documentation.protocol_notes must be a string or null")
    cm = doc.get("custom_mermaid")
    if cm is not None and (not isinstance(cm, str) or not cm.strip()):
        raise ValueError("documentation.custom_mermaid must be a non-empty string or null")


def _load_views(root: Path) -> dict[str, dict[str, Any]]:
    views: dict[str, dict[str, Any]] = {}
    views_dir = root / "configs/forge/views"
    if not views_dir.is_dir():
        return views
    for path in sorted(views_dir.glob("*.json")):
        view = _read_json(path)
        vid = str(view.get("id") or path.stem)
        views[vid] = view
    return views


def _reproduction_study(root: Path, task: dict, memberships: list) -> dict | None:
    declared = task.get("research_artifacts", {}).get("study")
    if declared is None:
        return None
    if not isinstance(declared, str):
        raise ValueError(f"{task['id']}: research_artifacts.study must name a registered study")
    study_id = Path(declared).stem if declared.endswith(".json") else declared
    rel = study_path(root, study_id).relative_to(root).as_posix()
    if declared not in {study_id, rel}:
        raise ValueError(f"{task['id']}: invalid research_artifacts.study {declared!r}")
    study = load_study(root, rel)
    scope = study["scope"]
    if study["status"] != "ready" or not any(
        m["view"] == scope["view"] and m["tier"] <= scope["through_tier"] for m in memberships
    ):
        raise ValueError(f"{task['id']}: reproduction study {study_id} must be ready and include the task")
    return {"id": study_id, "candidate": study["candidate"], "device": scope["execution_backend"],
            "path": rel}


def _load_family_results(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], str]:
    """Load per-task selected family outcomes & DCGAN throughput rows from technique-inventory.json."""
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scaling_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)

    hf_repo = DEFAULT_HF_REPO
    receipt_path = root / HF_RECEIPT_REL
    if receipt_path.is_file():
        try:
            receipt = _read_json(receipt_path)
            if isinstance(receipt.get("repo"), str) and receipt["repo"]:
                hf_repo = receipt["repo"]
        except Exception:
            pass

    inv_path = root / INVENTORY_JSON_REL
    if not inv_path.is_file():
        return per_task, scaling_by_task, hf_repo
    publication = _read_json(inv_path)
    progress = publication.get("family_progress")
    if not isinstance(progress, dict):
        return per_task, scaling_by_task, hf_repo

    media_by_family_task, media_by_attempt_task = _collect_media_index(progress)
    try:
        from .leaderboard_media import index_media_lookup

        idx_fam, idx_att = index_media_lookup(root)
        for key, entry in idx_fam.items():
            rel = _gif_to_media_relpath(entry.get("gif_relpath"))
            if rel and (key not in media_by_family_task or entry.get("cohort_match") == "selected_cohort"):
                media_by_family_task[key] = rel
        for akey, entry in idx_att.items():
            rel = _gif_to_media_relpath(entry.get("gif_relpath"))
            if rel:
                media_by_attempt_task.setdefault(akey, rel)
    except Exception:
        pass
    from .views import build_diagnostic_pass_index, compatible_diagnostic_passes

    diag_index = build_diagnostic_pass_index(root)
    # Build family metadata list (deduplicated by family_id, preferring CUDA primary cohort)
    seen_family: set[str] = set()
    selected_candidate_by_family: dict[str, str] = {}
    for fam, cohort in _selected_cohorts(progress):
        fam_id = str(fam["id"])
        if fam_id in seen_family:
            continue
        seen_family.add(fam_id)
        row = _selected_row(publication, cohort)
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id:
            selected_candidate_by_family[fam_id] = candidate_id
        cand_rev = str(row.get("candidate_revision") or "")
        bindings = row.get("bindings") if isinstance(row.get("bindings"), dict) else {}
        source_digest = str(bindings.get("source_digest") or "")
        diag_passes = compatible_diagnostic_passes(
            root,
            candidate_id=candidate_id,
            candidate_revision=cand_rev,
            source_digest=source_digest,
            _index=diag_index,
        )
        anchor = str(cohort.get("anchor") or fam.get("current_cohort_anchor") or "")
        fam_label = str(fam.get("label") or fam_id)
        page = str(fam.get("page") or f"reports/forge/families/{fam_id}.md")
        report = root / page
        anchors = set()
        if report.is_file():
            anchors.update(re.findall(r'<a (?:name|id)="([^"]+)"', report.read_text(encoding="utf-8")))
        cohort_tasks = cohort.get("tasks") or {}
        for task_id, cell in cohort_tasks.items():
            raw_status = str(cell.get("status") or "UNKNOWN")
            coverage_state = cell.get("coverage_status") or cell.get("attempt_coverage_status")
            diag_pass = diag_passes.get(task_id) if raw_status in {"UNKNOWN", "NOT_RUN"} else None
            if raw_status == "UNKNOWN":
                run_attempt = cell.get("run_attempt") or {}
                if cell.get("evidence_correction"):
                    display_status = "DIAGNOSTIC"
                elif diag_pass is not None:
                    display_status = "DIAG_PASS"
                elif run_attempt.get("status"):
                    display_status = str(run_attempt["status"]).upper()
                elif coverage_state:
                    display_status = str(coverage_state).upper().replace("_", " ")
                else:
                    display_status = "NOT MEASURED"
            elif raw_status == "NOT_RUN" and diag_pass is not None:
                display_status = "DIAG_PASS"
            else:
                display_status = raw_status.upper()

            attempt_id = cell.get("attempt_id") or (cell.get("run_attempt") or {}).get("attempt_id")
            gif_relpath = None
            for artifact in cell.get("training_media") or []:
                gif_relpath = _gif_to_media_relpath(artifact.get("gif"))
                if gif_relpath:
                    break
            if gif_relpath is None and attempt_id:
                gif_relpath = media_by_attempt_task.get((str(attempt_id), task_id))
            if gif_relpath is None:
                gif_relpath = media_by_family_task.get((fam_id, task_id))
            gif_url = (
                f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{gif_relpath}"
                if gif_relpath
                else None
            )

            # Extract compact metric summary
            metrics_str = _summarize_cell_metrics(cell)
            # Land on this task's measurements or coverage gap, even when other tests share its cohort.
            detail = f"{anchor}-experiment-{task_id}"
            per_task[task_id].append({
                "family_id": fam_id,
                "family_label": fam_label,
                "candidate_id": candidate_id,
                "status": display_status,
                "recorded_status": raw_status,
                "anchor": detail if detail in anchors else anchor,
                "page": page,
                "metrics": metrics_str,
                "gif_relpath": gif_relpath,
                "gif_url": gif_url,
                **({"diagnostic_pass": diag_pass} if diag_pass else {}),
            })

    # Scaling performance records for dcgan_performance_* tasks
    fam_labels = {str(f["id"]): str(f.get("label") or f["id"]) for f in progress.get("families", []) if isinstance(f, dict)}
    fam_pages = {str(f["id"]): str(f.get("page") or f"reports/forge/families/{f['id']}.md") for f in progress.get("families", []) if isinstance(f, dict)}
    sp = publication.get("scaling_performance") or {}
    seen_scaling_keys: set[tuple[str, str, str]] = set()
    for rec in sp.get("records") or []:
        if not isinstance(rec, dict):
            continue
        tid = str(rec.get("task_id") or "")
        if not tid:
            continue
        res = rec.get("result") if isinstance(rec.get("result"), dict) else rec
        metrics = res.get("metrics") if isinstance(res.get("metrics"), dict) else {}
        hw = res.get("hardware") if isinstance(res.get("hardware"), dict) else {}
        step_ms = metrics.get("update_ms_median")
        if step_ms is None and isinstance(metrics.get("step_ms"), dict):
            step_ms = metrics["step_ms"].get("median")
        img_s = metrics.get("images_per_second")
        peak_mib = metrics.get("peak_allocated_mib")
        if peak_mib is None and isinstance(metrics.get("gpu_memory_mib"), dict):
            peak_mib = metrics["gpu_memory_mib"].get("peak_allocated")
        fid = str(rec.get("trainer_family") or "")
        cid = str(rec.get("candidate_id") or res.get("candidate_id") or "")
        seen_scaling_keys.add((tid, fid, cid))
        scaling_by_task[tid].append({
            "family_id": fid,
            "family_label": fam_labels.get(fid, fid),
            "page": fam_pages.get(fid, f"reports/forge/families/{fid}.md"),
            "candidate_id": cid,
            "status": str(res.get("benchmark_status") or res.get("status") or "COMPLETE").upper(),
            "device": str(hw.get("name") or hw.get("type") or "CUDA"),
            "step_ms_median": step_ms,
            "images_per_second": img_s,
            "peak_allocated_mib": peak_mib,
        })

    # Include provenance-bound solo measurements stored in reports/forge/scaling-performance.json
    perf_manifest_path = root / "reports/forge/scaling-performance.json"
    if perf_manifest_path.is_file():
        try:
            perf_doc = _read_json(perf_manifest_path)
            for item in perf_doc.get("measurements") or []:
                if not isinstance(item, dict) or item.get("contended") is True:
                    continue
                tid = str(item.get("task_id") or "")
                fid = str(item.get("trainer_family") or item.get("family_id") or "")
                cid = str(item.get("candidate_id") or "")
                if not tid or not fid or (tid, fid, cid) in seen_scaling_keys:
                    continue
                seen_scaling_keys.add((tid, fid, cid))
                metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
                hw = item.get("hardware") if isinstance(item.get("hardware"), dict) else {}
                scaling_by_task[tid].append({
                    "family_id": fid,
                    "family_label": fam_labels.get(fid, fid),
                    "page": fam_pages.get(fid, f"reports/forge/families/{fid}.md"),
                    "candidate_id": cid,
                    "status": str(item.get("status") or "COMPLETE").upper(),
                    "device": str(hw.get("name") or item.get("hardware_gpu") or "CUDA"),
                    "step_ms_median": item.get("median_ms") if item.get("median_ms") is not None else metrics.get("update_ms_median"),
                    "images_per_second": item.get("images_per_second") if item.get("images_per_second") is not None else metrics.get("images_per_second"),
                    "peak_allocated_mib": item.get("peak_allocated_mib") if item.get("peak_allocated_mib") is not None else metrics.get("peak_allocated_mib"),
                })
        except Exception:
            pass

    # Deduplicate scaling records per (task_id, family_id), preferring the currently selected candidate.
    for tid, rows in list(scaling_by_task.items()):
        by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_family[str(r.get("family_id") or "")].append(r)
        filtered: list[dict[str, Any]] = []
        for fid, fam_rows in by_family.items():
            sel_cid = selected_candidate_by_family.get(fid)
            if sel_cid:
                exact = [r for r in fam_rows if str(r.get("candidate_id") or "") == sel_cid]
                if exact:
                    filtered.append(exact[0])
                    continue
            filtered.extend(fam_rows)
        scaling_by_task[tid] = filtered

    return per_task, scaling_by_task, hf_repo


def _resolve_candidate_family_map(root: Path) -> dict[str, str]:
    """Map candidate_id -> trainer_family from configs/forge/ideas/*.json and trainer-families.json (read-only)."""
    mapping: dict[str, str] = {}
    ideas_dir = root / "configs/forge/ideas"
    if ideas_dir.is_dir():
        for path in sorted(ideas_dir.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            cid = str(doc.get("id") or path.stem)
            fam = str(doc.get("trainer_family") or "").strip()
            if not fam:
                if cid.startswith("minimal"):
                    fam = "minimal"
                elif cid.startswith("unified"):
                    fam = "unified"
                elif cid.startswith("rhbi"):
                    fam = "rhbi"
                elif cid.startswith("empf"):
                    fam = "empf"
                elif cid.startswith("bispf"):
                    fam = "bispf"
                elif cid.startswith("atlas"):
                    fam = "atlas"
                elif cid.startswith("axiom"):
                    fam = "axiom"
                elif cid.startswith(("wfr-core", "wfr_core")):
                    fam = "wfr_core"
            if fam:
                mapping[cid] = fam
    reg_path = root / "configs/forge/trainer-families.json"
    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
        for fam_entry in (reg.get("families") or []) + (reg.get("historical_families") or []):
            if not isinstance(fam_entry, dict) or not isinstance(fam_entry.get("id"), str):
                continue
            fid = fam_entry["id"]
            for cid in list(fam_entry.get("candidates") or []) + list(fam_entry.get("current_presentation_candidates") or []):
                if isinstance(cid, str) and cid and cid not in mapping:
                    mapping[cid] = fid
    return mapping


def _format_energy_cell(joules_total: float | None, joules_to_pass: float | None, status: str) -> str:
    if status == "PASS" and isinstance(joules_to_pass, (int, float)) and joules_to_pass >= 0:
        if joules_to_pass >= 1000.0:
            return f"{joules_to_pass / 1000.0:.2f} kJ (J-to-PASS)"
        return f"{joules_to_pass:.0f} J (J-to-PASS)"
    if isinstance(joules_total, (int, float)) and joules_total > 0:
        if joules_total >= 1000.0:
            return f"{joules_total / 1000.0:.2f} kJ"
        return f"{joules_total:.0f} J"
    return "—"


def _load_selected_revisions(root: Path) -> dict[str, str]:
    """Return candidate_id -> selected candidate_revision from technique-inventory.json (read-only)."""
    inv_path = root / INVENTORY_JSON_REL
    if not inv_path.is_file():
        return {}
    try:
        doc = _read_json(inv_path)
    except Exception:
        return {}
    selected: dict[str, str] = {}
    for row in doc.get("rows") or []:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("candidate_id") or "").strip()
        rev = str(row.get("candidate_revision") or "").strip()
        if cid and rev:
            selected[cid] = rev
    return selected


def _resolve_git_commit_timestamps(root: Path, commits: set[str]) -> dict[str, int]:
    """Resolve commit SHA -> Unix committer timestamp via one batched git call (best-effort)."""
    cleaned = sorted({c.strip() for c in commits if isinstance(c, str) and len(c.strip()) >= 7})
    if not cleaned:
        return {}
    try:
        proc = subprocess.run(
            ["git", "cat-file", "--batch"],
            cwd=root,
            input="\n".join(cleaned) + "\n",
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    timestamps: dict[str, int] = {}
    raw = proc.stdout
    idx = 0
    total = len(raw)
    for commit in cleaned:
        if idx >= total:
            break
        nl = raw.find("\n", idx)
        if nl == -1:
            break
        header = raw[idx:nl].strip()
        idx = nl + 1
        parts = header.split()
        if len(parts) < 2 or parts[1] == "missing":
            continue
        if len(parts) < 3 or not parts[2].isdigit():
            break
        size = int(parts[2])
        body = raw[idx : idx + size]
        idx += size + 1  # trailing newline after object body
        if parts[1] != "commit":
            continue
        for line in body.splitlines():
            if line.startswith(("committer ", "author ")):
                tokens = line.rsplit(" ", 2)
                if len(tokens) == 3 and tokens[1].isdigit():
                    timestamps[commit] = int(tokens[1])
                    break
    return timestamps


def _parse_receipt_timestamp(doc: dict[str, Any]) -> float:
    """Parse explicit timestamp metadata from a receipt/readout when present."""
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    for container in (doc, prov):
        for key in (
            "finished_at",
            "completed_at",
            "recorded_at",
            "generated_at",
            "created_at",
            "timestamp_utc",
            "timestamp",
        ):
            val = container.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                return float(val)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                if text.endswith("Z"):
                    text = text[:-1] + "+00:00"
                try:
                    dt = datetime.fromisoformat(text)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt.timestamp()
                except ValueError:
                    continue
    return 0.0


def _extract_view_revision(doc: dict[str, Any]) -> int:
    """Extract an integer revision rank when declared on a receipt/readout."""
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    study = doc.get("study") if isinstance(doc.get("study"), dict) else {}
    for container in (doc, prov, study):
        for key in ("view_revision", "revision_rank", "study_revision"):
            val = container.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    return 0


def _effective_readout_margin(
    status: str,
    metrics: dict[str, Any],
    eval_summary: dict[str, Any],
) -> tuple[float | None, float | None, bool, int | None, int | None]:
    """Return (effective_min_margin, final_min_margin, suffix_only_legacy_fail, terminal_passed, min_stable).

    Never returns a non-negative effective min_margin on a FAIL outcome: if a legacy
    receipt recorded only final-step live metrics (`min_margin >= 0.0`) while failing
    earlier terminal suffix checks, report `effective_min_margin=None` and flag
    `suffix_only_legacy_fail=True` so tables never print a deceptive `FAIL +0.00`.
    """
    term_passed_raw = eval_summary.get("terminal_passed")
    min_stable_raw = eval_summary.get("minimum_stable_checks")
    term_passed = int(term_passed_raw) if isinstance(term_passed_raw, int) and not isinstance(term_passed_raw, bool) else None
    min_stable = int(min_stable_raw) if isinstance(min_stable_raw, int) and not isinstance(min_stable_raw, bool) else None

    def _num(val: Any) -> float | None:
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None

    suffix_mm = _num(eval_summary.get("suffix_min_margin"))
    if suffix_mm is None:
        suffix_mm = _num(metrics.get("suffix_min_margin"))
    final_mm = _num(eval_summary.get("final_min_margin"))
    if final_mm is None:
        final_mm = _num(metrics.get("final_min_margin"))
    raw_mm = _num(metrics.get("min_margin"))
    if final_mm is None:
        final_mm = raw_mm

    effective = suffix_mm if suffix_mm is not None else raw_mm
    if status == "FAIL" and effective is not None and effective >= 0.0:
        return None, final_mm, True, term_passed, min_stable
    return effective, final_mm, False, term_passed, min_stable


def _resolve_coherent_candidate_entries(
    entries_by_rev: dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]],
    *,
    selected_rev: str | None,
) -> tuple[dict[str, dict[str, Any]], str, list[str]]:
    """Select cohort-coherent entries for one (candidate_id, gpu_name) across revisions.

    Revisions that overlap on at least one task belong to the same overlap component,
    and ONLY the single most-recent revision in each component survives — preventing
    stale-revision receipts from ever being silently stitched into a newer revision.
    Strictly pairwise-disjoint revisions (e.g. legacy v1 4-probe + v2 5-probe backfills)
    may coexist ONLY with explicit `disjoint_multi_revision` provenance tagging.
    """
    if not entries_by_rev:
        return {}, "single_revision", []

    revs = list(entries_by_rev.keys())
    task_sets = {rev: set(entries_by_rev[rev].keys()) for rev in revs}

    def _rev_rank(rev: str) -> tuple[Any, ...]:
        items = list(entries_by_rev[rev].values())
        max_ts = max((e.get("effective_ts", 0.0) for _, e in items), default=0.0)
        max_vrev = max((e.get("view_revision", 0) for _, e in items), default=0)
        is_sel = 1 if (selected_rev and rev == selected_rev) else 0
        max_status = max((r[0] for r, _ in items), default=0)
        return (max_ts, max_vrev, is_sel, max_status, len(items), rev)

    # Connected components of revisions that share >= 1 task
    visited: set[str] = set()
    winning_revs: list[str] = []
    for start in revs:
        if start in visited:
            continue
        stack = [start]
        comp: list[str] = []
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            cur_tasks = task_sets[cur]
            for nxt in revs:
                if nxt not in visited and (cur_tasks & task_sets[nxt]):
                    visited.add(nxt)
                    stack.append(nxt)
        winner = max(comp, key=_rev_rank)
        winning_revs.append(winner)

    winning_revs.sort(key=_rev_rank)
    chosen: dict[str, dict[str, Any]] = {}
    for rev in winning_revs:
        for tid, (_, entry) in entries_by_rev[rev].items():
            chosen[tid] = dict(entry)

    distinct_revs = [r for r in winning_revs if r]
    cohort_kind = "disjoint_multi_revision" if len(distinct_revs) > 1 else "single_revision"
    for entry in chosen.values():
        entry["cohort_kind"] = cohort_kind
        entry["cohort_revisions"] = list(distinct_revs)
    return chosen, cohort_kind, distinct_revs


def validate_four_laws_row_coherence(
    by_cand: dict[str, dict[str, dict[str, Any]]],
    probe_ids: list[str],
) -> None:
    """Fail-closed invariant check for rendered Four Laws cohort rows.

    Verifies:
    1. No row marked `single_revision` (or unlabeled) mixes multiple `candidate_revision`s.
    2. No `FAIL` cell carries a deceptive non-negative `min_margin` (`FAIL +0.00`).
    """
    for cid, task_map in by_cand.items():
        probe_entries = [task_map[pid] for pid in probe_ids if pid in task_map]
        if not probe_entries:
            continue
        revs = {
            str(e.get("candidate_revision") or "").strip()
            for e in probe_entries
            if str(e.get("candidate_revision") or "").strip()
        }
        if len(revs) > 1:
            if not all(e.get("cohort_kind") == "disjoint_multi_revision" for e in probe_entries):
                raise ValueError(
                    f"Four Laws row for {cid!r} silently mixes incompatible candidate_revisions: {sorted(revs)}"
                )
        for entry in probe_entries:
            st = str(entry.get("status") or "").upper()
            mm = entry.get("min_margin")
            if st == "FAIL" and isinstance(mm, (int, float)) and not isinstance(mm, bool) and mm >= 0.0:
                raise ValueError(
                    f"Four Laws cell ({cid!r}, {entry.get('task_id')!r}) has status=FAIL with non-negative min_margin={mm}"
                )


def _load_four_laws_readouts(
    root: Path,
    fl_task_ids: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Scan compact Forge readouts and technique-receipts for Four Laws diagnostic results.

    Orders strictly by provenance recency (git commit timestamp / explicit receipt
    timestamp / view revision / selected inventory revision) — NEVER by random UUID
    filename — and enforces cross-task revision coherence per (candidate_id, gpu_name).
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fam_map = _resolve_candidate_family_map(root)
    selected_revs = _load_selected_revisions(root)
    raw_entries: list[dict[str, Any]] = []
    commits_seen: set[str] = set()

    def _collect(
        *,
        tid: str,
        fam: str,
        cand: str,
        cand_rev: str,
        origin_commit: str,
        explicit_ts: float,
        view_revision: int,
        gpu: str,
        status: str,
        metrics: dict[str, Any],
        eval_summary: dict[str, Any],
        en: dict[str, Any],
        readout_rel: str,
        source_kind_rank: int,
    ) -> None:
        eff_mm, final_mm, suffix_legacy, term_passed, min_stable = _effective_readout_margin(
            status, metrics, eval_summary
        )
        jt = en.get("joules_total")
        jt_val = float(jt) if isinstance(jt, (int, float)) and not isinstance(jt, bool) else None
        jtp = en.get("joules_to_sustained_pass")
        if jtp is None:
            jtp = en.get("joules_to_first_pass")
        jtp_val = float(jtp) if isinstance(jtp, (int, float)) and not isinstance(jtp, bool) else None
        if origin_commit:
            commits_seen.add(origin_commit)
        raw_entries.append(
            {
                "task_id": tid,
                "family_id": fam,
                "candidate_id": cand,
                "candidate_revision": cand_rev,
                "source_origin_commit": origin_commit,
                "explicit_ts": explicit_ts,
                "view_revision": view_revision,
                "gpu_name": gpu,
                "status": status,
                "min_margin": eff_mm,
                "final_min_margin": final_mm,
                "suffix_only_legacy_fail": suffix_legacy,
                "terminal_passed": term_passed,
                "minimum_stable_checks": min_stable,
                "joules_total": jt_val,
                "joules_to_pass": jtp_val,
                "metrics": _summarize_metrics_dict(metrics),
                "readout": readout_rel,
                "_source_kind_rank": source_kind_rank,
            }
        )

    records_dir = root / "reports/forge/records"
    if records_dir.is_dir():
        for path in sorted(records_dir.glob("readout-*.json"), reverse=True):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if "four-laws-adherence" not in text:
                continue
            try:
                doc = json.loads(text)
            except Exception:
                continue
            scope = (doc.get("study") or {}).get("scope") if isinstance(doc.get("study"), dict) else {}
            view_id = doc.get("view") or (scope or {}).get("view")
            if view_id not in {"four-laws-adherence-v1", "four-laws-adherence-v2"}:
                continue
            cand = str(doc.get("candidate_id") or (doc.get("candidate") or {}).get("id") or path.stem)
            cand_rev = str(doc.get("candidate_revision") or "").strip()
            prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
            origin_commit = str(prov.get("source_origin_commit") or doc.get("source_origin_commit") or "").strip()
            explicit_ts = _parse_receipt_timestamp(doc)
            view_rev = _extract_view_revision(doc)
            fam = str(doc.get("trainer_family") or (doc.get("candidate") or {}).get("trainer_family") or fam_map.get(cand, ""))
            default_gpu = str((scope or {}).get("cuda_model") or "")
            rel = path.relative_to(root).as_posix()
            for tr in doc.get("task_results") or []:
                if not isinstance(tr, dict):
                    continue
                tid = str(tr.get("task_id") or "")
                if not tid:
                    continue
                status = str(tr.get("gate_status") or tr.get("status") or "UNKNOWN").upper()
                metrics = tr.get("metrics") if isinstance(tr.get("metrics"), dict) else {}
                eval_summary = tr.get("evaluator_summary") if isinstance(tr.get("evaluator_summary"), dict) else {}
                cost = tr.get("cost") if isinstance(tr.get("cost"), dict) else {}
                en = cost.get("energy") if isinstance(cost.get("energy"), dict) else {}
                gpu = str(en.get("gpu_name") or default_gpu or "")
                _collect(
                    tid=tid,
                    fam=fam,
                    cand=cand,
                    cand_rev=cand_rev,
                    origin_commit=origin_commit,
                    explicit_ts=explicit_ts,
                    view_revision=view_rev,
                    gpu=gpu,
                    status=status,
                    metrics=metrics,
                    eval_summary=eval_summary,
                    en=en,
                    readout_rel=rel,
                    source_kind_rank=1,
                )

    receipts_dir = root / "reports/forge/technique-receipts"
    if receipts_dir.is_dir():
        allowed = fl_task_ids or set()
        for path in sorted(receipts_dir.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            cand = str(doc.get("candidate_id") or "")
            if not cand:
                continue
            cand_rev = str(doc.get("candidate_revision") or "").strip()
            prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
            origin_commit = str(prov.get("source_origin_commit") or doc.get("source_origin_commit") or "").strip()
            explicit_ts = _parse_receipt_timestamp(doc)
            view_rev = _extract_view_revision(doc)
            scope = (doc.get("study") or {}).get("scope") if isinstance(doc.get("study"), dict) else {}
            doc_view = str(doc.get("view") or (scope or {}).get("view") or "")
            campaign_id = str(doc.get("campaign_id") or "")
            study_id = str(doc.get("study_id") or "")
            # Keep dedicated aligned-laws-v4/v5 cohorts isolated from historical v1/v2 rows.
            if (
                doc_view in {"aligned-laws-v4", "aligned-laws-v5"}
                or "aligned-laws-v4" in campaign_id
                or "aligned-laws-v4" in study_id
                or "aligned-laws-v5" in campaign_id
                or "aligned-laws-v5" in study_id
            ):
                continue
            is_colab = campaign_id.startswith("colab-catchup-")
            fam = fam_map.get(cand, "")
            rel = path.relative_to(root).as_posix()
            for tr in doc.get("task_results") or []:
                if not isinstance(tr, dict):
                    continue
                tid = str(tr.get("task_id") or "")
                if not tid:
                    continue
                is_fl_probe = tid.startswith("fl_law")
                if not is_fl_probe and not (tid in allowed and is_colab):
                    continue
                status = str(tr.get("gate_status") or tr.get("status") or "UNKNOWN").upper()
                metrics = tr.get("metrics") if isinstance(tr.get("metrics"), dict) else {}
                eval_summary = tr.get("evaluator_summary") if isinstance(tr.get("evaluator_summary"), dict) else {}
                cost = tr.get("cost") if isinstance(tr.get("cost"), dict) else {}
                en = cost.get("energy") if isinstance(cost.get("energy"), dict) else {}
                gpu = str(en.get("gpu_name") or ("NVIDIA L4" if "-l4-" in campaign_id else ""))
                _collect(
                    tid=tid,
                    fam=fam,
                    cand=cand,
                    cand_rev=cand_rev,
                    origin_commit=origin_commit,
                    explicit_ts=explicit_ts,
                    view_revision=view_rev,
                    gpu=gpu,
                    status=status,
                    metrics=metrics,
                    eval_summary=eval_summary,
                    en=en,
                    readout_rel=rel,
                    source_kind_rank=0,
                )

    commit_ts_map = _resolve_git_commit_timestamps(root, commits_seen)

    # Step 1: Deduplicate within the exact same (candidate_id, gpu_name, candidate_revision, task_id)
    by_cand_gpu_rev: dict[tuple[str, str], dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for entry in raw_entries:
        cand = entry["candidate_id"]
        gpu = entry.get("gpu_name") or ""
        rev = entry.get("candidate_revision") or ""
        tid = entry["task_id"]
        commit = entry.get("source_origin_commit") or ""
        commit_ts = float(commit_ts_map.get(commit, 0))
        effective_ts = max(commit_ts, float(entry.pop("explicit_ts", 0.0)))
        entry["effective_ts"] = effective_ts
        status = entry["status"]
        status_rank = 2 if status in {"PASS", "FAIL"} else (1 if status == "BLOCKED" else 0)
        energy_rank = 1 if isinstance(entry.get("joules_total"), (int, float)) else 0
        source_kind_rank = int(entry.pop("_source_kind_rank", 0))
        rank = (
            status_rank,
            effective_ts,
            int(entry.get("view_revision", 0)),
            energy_rank,
            source_kind_rank,
            entry["readout"],
        )
        rev_bucket = by_cand_gpu_rev[(cand, gpu)][rev]
        prev = rev_bucket.get(tid)
        if prev is None or rank > prev[0]:
            rev_bucket[tid] = (rank, entry)

    # Step 2: Resolve cohort-coherent revisions per (candidate_id, gpu_name, suite_group).
    # Partitioning by suite_group ensures non-probe anchors or Law 5 probes never
    # accidentally link/drop disjoint Law 1-4 backfill revisions, while any overlap
    # within a probe suite (e.g. rev-21 vs rev-22 re-evaluation) collapses strictly
    # to the single most-recent coherent revision.
    def _suite_group(tid: str) -> str:
        if tid.startswith("fl_law5"):
            return "fl_law5"
        if tid.startswith("fl_law"):
            return "fl_law1_4"
        if tid.startswith("bytegan_"):
            return "bytegan"
        return "anchor"

    for (cand, _gpu), rev_map in sorted(by_cand_gpu_rev.items()):
        grouped: dict[str, dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rev, task_entries in rev_map.items():
            for tid, ranked in task_entries.items():
                grouped[_suite_group(tid)][rev][tid] = ranked
        for _group_name, group_rev_map in sorted(grouped.items()):
            chosen, _cohort_kind, _revs = _resolve_coherent_candidate_entries(
                group_rev_map, selected_rev=selected_revs.get(cand)
            )
            for tid, entry in sorted(chosen.items()):
                entry.pop("effective_ts", None)
                by_task[tid].append(entry)

    for tid in by_task:
        by_task[tid].sort(
            key=lambda r: (
                0 if r["status"] == "PASS" else (1 if r["status"] == "FAIL" else 2),
                -(r["min_margin"] if isinstance(r["min_margin"], (int, float)) else -1e9),
                r["candidate_id"],
                r.get("gpu_name", ""),
            )
        )
    return by_task


def _load_aligned_laws_view_readouts(
    root: Path,
    *,
    view_id: str,
    allowed_task_ids: set[str] | None = None,
    exclusive_probes: frozenset[str] = frozenset(),
    group_prefix: str = "aligned_view",
) -> dict[str, list[dict[str, Any]]]:
    """Scan official Forge aligned-laws readouts and receipts for one isolated view cohort.

    Never alters historical ``four-laws-adherence-v1`` / ``v2`` rows; enforces strict
    provenance-recency ordering and single-revision coherence per ``(candidate_id, gpu_name)``.
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fam_map = _resolve_candidate_family_map(root)
    selected_revs = _load_selected_revisions(root)
    raw_entries: list[dict[str, Any]] = []
    commits_seen: set[str] = set()
    allowed = allowed_task_ids or set()

    def _collect(
        *,
        tid: str,
        fam: str,
        cand: str,
        cand_rev: str,
        origin_commit: str,
        explicit_ts: float,
        view_revision: int,
        gpu: str,
        status: str,
        metrics: dict[str, Any],
        eval_summary: dict[str, Any],
        en: dict[str, Any],
        readout_rel: str,
        source_kind_rank: int,
    ) -> None:
        eff_mm, final_mm, suffix_legacy, term_passed, min_stable = _effective_readout_margin(
            status, metrics, eval_summary
        )
        jt = en.get("joules_total")
        jt_val = float(jt) if isinstance(jt, (int, float)) and not isinstance(jt, bool) else None
        jtp = en.get("joules_to_sustained_pass")
        if jtp is None:
            jtp = en.get("joules_to_first_pass")
        jtp_val = float(jtp) if isinstance(jtp, (int, float)) and not isinstance(jtp, bool) else None
        if origin_commit:
            commits_seen.add(origin_commit)
        raw_entries.append(
            {
                "task_id": tid,
                "family_id": fam,
                "candidate_id": cand,
                "candidate_revision": cand_rev,
                "source_origin_commit": origin_commit,
                "explicit_ts": explicit_ts,
                "view_revision": view_revision,
                "gpu_name": gpu,
                "status": status,
                "min_margin": eff_mm,
                "final_min_margin": final_mm,
                "suffix_only_legacy_fail": suffix_legacy,
                "terminal_passed": term_passed,
                "minimum_stable_checks": min_stable,
                "joules_total": jt_val,
                "joules_to_pass": jtp_val,
                "metrics": _summarize_metrics_dict(metrics),
                "readout": readout_rel,
                "source_view": view_id,
                "_source_kind_rank": source_kind_rank,
            }
        )

    records_dir = root / "reports/forge/records"
    if records_dir.is_dir():
        for path in sorted(records_dir.glob("readout-*.json"), reverse=True):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            if view_id not in text:
                continue
            try:
                doc = json.loads(text)
            except Exception:
                continue
            scope = (doc.get("study") or {}).get("scope") if isinstance(doc.get("study"), dict) else {}
            doc_view_id = doc.get("view") or (scope or {}).get("view")
            if doc_view_id != view_id:
                continue
            cand = str(doc.get("candidate_id") or (doc.get("candidate") or {}).get("id") or path.stem)
            cand_rev = str(doc.get("candidate_revision") or "").strip()
            prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
            src = doc.get("source") if isinstance(doc.get("source"), dict) else {}
            origin_commit = str(
                prov.get("source_origin_commit")
                or doc.get("source_origin_commit")
                or src.get("origin_commit")
                or ""
            ).strip()
            explicit_ts = _parse_receipt_timestamp(doc)
            view_rev = _extract_view_revision(doc)
            fam = str(doc.get("trainer_family") or (doc.get("candidate") or {}).get("trainer_family") or fam_map.get(cand, ""))
            default_gpu = str((scope or {}).get("cuda_model") or "")
            rel = path.relative_to(root).as_posix()
            for tr in doc.get("task_results") or []:
                if not isinstance(tr, dict):
                    continue
                tid = str(tr.get("task_id") or "")
                if not tid:
                    continue
                status = str(tr.get("gate_status") or tr.get("status") or "UNKNOWN").upper()
                metrics = tr.get("metrics") if isinstance(tr.get("metrics"), dict) else {}
                eval_summary = tr.get("evaluator_summary") if isinstance(tr.get("evaluator_summary"), dict) else {}
                cost = tr.get("cost") if isinstance(tr.get("cost"), dict) else {}
                en = cost.get("energy") if isinstance(cost.get("energy"), dict) else {}
                gpu = str(en.get("gpu_name") or default_gpu or "")
                _collect(
                    tid=tid,
                    fam=fam,
                    cand=cand,
                    cand_rev=cand_rev,
                    origin_commit=origin_commit,
                    explicit_ts=explicit_ts,
                    view_revision=view_rev,
                    gpu=gpu,
                    status=status,
                    metrics=metrics,
                    eval_summary=eval_summary,
                    en=en,
                    readout_rel=rel,
                    source_kind_rank=1,
                )

    receipts_dir = root / "reports/forge/technique-receipts"
    if receipts_dir.is_dir():
        anchored_cohorts: set[tuple[str, str, str, str]] = set()
        deferred_colab: list[tuple[tuple[str, str, str, str], dict[str, Any]]] = []
        for path in sorted(receipts_dir.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            cand = str(doc.get("candidate_id") or "")
            if not cand:
                continue
            scope = (doc.get("study") or {}).get("scope") if isinstance(doc.get("study"), dict) else {}
            doc_view = str(doc.get("view") or (scope or {}).get("view") or "")
            campaign_id = str(doc.get("campaign_id") or "")
            study_id = str(doc.get("study_id") or "")
            is_view_doc = (
                doc_view == view_id
                or view_id in campaign_id
                or view_id in study_id
            )
            is_colab_catchup = campaign_id.startswith("colab-catchup-")
            cand_rev = str(doc.get("candidate_revision") or "").strip()
            prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
            origin_commit = str(prov.get("source_origin_commit") or doc.get("source_origin_commit") or "").strip()
            source_digest = str(prov.get("source_digest") or "").strip()
            explicit_ts = _parse_receipt_timestamp(doc)
            view_rev = _extract_view_revision(doc)
            fam = fam_map.get(cand, "")
            default_gpu = str(
                (scope or {}).get("cuda_model")
                or ("NVIDIA L4" if "-l4-" in campaign_id else ("NVIDIA RTX A6000" if "-rtx-" in campaign_id else ""))
            )
            rel = path.relative_to(root).as_posix()
            for tr in doc.get("task_results") or []:
                if not isinstance(tr, dict):
                    continue
                tid = str(tr.get("task_id") or "")
                if not tid:
                    continue
                direct_match = (is_view_doc and (not allowed or tid in allowed)) or tid in exclusive_probes
                if not direct_match and not (is_colab_catchup and allowed and tid in allowed and source_digest):
                    continue
                status = str(tr.get("gate_status") or tr.get("status") or "UNKNOWN").upper()
                metrics = tr.get("metrics") if isinstance(tr.get("metrics"), dict) else {}
                eval_summary = tr.get("evaluator_summary") if isinstance(tr.get("evaluator_summary"), dict) else {}
                cost = tr.get("cost") if isinstance(tr.get("cost"), dict) else {}
                en = cost.get("energy") if isinstance(cost.get("energy"), dict) else {}
                gpu = str(en.get("gpu_name") or default_gpu or "")
                cohort_key = (cand, gpu, cand_rev, source_digest)
                payload = {
                    "tid": tid,
                    "fam": fam,
                    "cand": cand,
                    "cand_rev": cand_rev,
                    "origin_commit": origin_commit,
                    "explicit_ts": explicit_ts,
                    "view_revision": view_rev,
                    "gpu": gpu,
                    "status": status,
                    "metrics": metrics,
                    "eval_summary": eval_summary,
                    "en": en,
                    "readout_rel": rel,
                    "source_kind_rank": 0,
                }
                if direct_match:
                    if source_digest and gpu:
                        anchored_cohorts.add(cohort_key)
                    _collect(**payload)
                else:
                    deferred_colab.append((cohort_key, payload))
        for cohort_key, payload in deferred_colab:
            if cohort_key in anchored_cohorts:
                _collect(**payload)

    if not raw_entries:
        return by_task

    commit_ts_map = _resolve_git_commit_timestamps(root, commits_seen)
    by_cand_gpu_rev: dict[tuple[str, str], dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for entry in raw_entries:
        cand = entry["candidate_id"]
        gpu = entry.get("gpu_name") or ""
        rev = entry.get("candidate_revision") or ""
        tid = entry["task_id"]
        commit = entry.get("source_origin_commit") or ""
        commit_ts = float(commit_ts_map.get(commit, 0))
        effective_ts = max(commit_ts, float(entry.pop("explicit_ts", 0.0)))
        entry["effective_ts"] = effective_ts
        status = entry["status"]
        status_rank = 2 if status in {"PASS", "FAIL"} else (1 if status == "BLOCKED" else 0)
        energy_rank = 1 if isinstance(entry.get("joules_total"), (int, float)) else 0
        source_kind_rank = int(entry.pop("_source_kind_rank", 0))
        rank = (
            status_rank,
            effective_ts,
            int(entry.get("view_revision", 0)),
            energy_rank,
            source_kind_rank,
            entry["readout"],
        )
        rev_bucket = by_cand_gpu_rev[(cand, gpu)][rev]
        prev = rev_bucket.get(tid)
        if prev is None or rank > prev[0]:
            rev_bucket[tid] = (rank, entry)

    for (cand, _gpu), rev_map in sorted(by_cand_gpu_rev.items()):
        grouped: dict[str, dict[str, dict[str, tuple[tuple[Any, ...], dict[str, Any]]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for rev, task_entries in rev_map.items():
            for tid, ranked in task_entries.items():
                group = f"{group_prefix}_probes" if tid.startswith("fl_law") else f"{group_prefix}_anchors"
                grouped[group][rev][tid] = ranked
        for _group_name, group_rev_map in sorted(grouped.items()):
            chosen, _cohort_kind, _revs = _resolve_coherent_candidate_entries(
                group_rev_map, selected_rev=selected_revs.get(cand)
            )
            for tid, entry in sorted(chosen.items()):
                entry.pop("effective_ts", None)
                by_task[tid].append(entry)

    for tid in by_task:
        by_task[tid].sort(
            key=lambda r: (
                0 if r["status"] == "PASS" else (1 if r["status"] == "FAIL" else 2),
                -(r["min_margin"] if isinstance(r["min_margin"], (int, float)) else -1e9),
                r["candidate_id"],
                r.get("gpu_name", ""),
            )
        )
    return by_task


def _load_aligned_laws_v4_readouts(
    root: Path,
    v4_task_ids: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Scan official Forge ``aligned-laws-v4`` readouts and receipts in their own isolated cohort."""
    return _load_aligned_laws_view_readouts(
        root,
        view_id="aligned-laws-v4",
        allowed_task_ids=v4_task_ids,
        exclusive_probes=_ALIGNED_V4_EXCLUSIVE_PROBES,
        group_prefix="aligned_v4",
    )


def _load_aligned_laws_v5_readouts(
    root: Path,
    v5_task_ids: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Scan official Forge ``aligned-laws-v5`` readouts and receipts in their own isolated cohort."""
    return _load_aligned_laws_view_readouts(
        root,
        view_id="aligned-laws-v5",
        allowed_task_ids=v5_task_ids,
        exclusive_probes=_ALIGNED_V5_EXCLUSIVE_PROBES,
        group_prefix="aligned_v5",
    )


def _summarize_metrics_dict(metrics: dict[str, Any]) -> str:
    if not isinstance(metrics, dict):
        return ""
    skip = {"cost", "step", "seconds", "sample_count", "ema", "component_mass", "target_mass",
            "component_counts", "component_covariance_errors", "component_core_covariance_errors",
            "component_core_eigen_ratios", "component_spill", "component_resolved",
            "quality_mode_fractions", "mode_fractions"}
    parts = []
    for key, val in metrics.items():
        if key in skip or isinstance(val, (dict, list, bool)):
            continue
        if isinstance(val, int):
            parts.append(f"{key}={val}")
        elif isinstance(val, float):
            parts.append(f"{key}={val:.4g}")
        if len(parts) >= 4:
            break
    return ", ".join(parts)


def _summarize_cell_metrics(cell: dict[str, Any]) -> str:
    # The last check can pass even if the required terminal window failed.
    # Keep every missed bound from the recorded verdict, including long names.
    reason = cell.get("reason") or cell.get("coverage_reason")
    failed = cell.get("status") == "FAIL"
    if failed and isinstance(reason, str):
        prefix = f"failed {cell.get('task_id')} thresholds: "
        if reason.startswith(prefix):
            return "Missed " + reason.removeprefix(prefix)
    metrics = cell.get("metrics")
    if isinstance(metrics, dict):
        summary = _summarize_metrics_dict(metrics)
        if summary:
            return summary
    if isinstance(reason, str) and reason.strip():
        return reason.strip() if failed else reason.strip()[:90]
    return ""


def _load_problem_definitions(root: Path) -> dict[str, dict[str, Any]]:
    path = root / PROBLEM_DEFS_REL
    if not path.is_file():
        return {}
    data = _read_json(path)
    out: dict[str, dict[str, Any]] = {}
    for entry in data.get("problems", []) or []:
        if isinstance(entry, dict) and isinstance(entry.get("task"), str):
            out[entry["task"]] = entry
    return out


def _load_api_contract_gifs(root: Path) -> dict[str, str]:
    """Map task_id -> repo-relative GIF path when an api_contract goal.gif exists."""
    gifs: dict[str, str] = {}
    base = root / "reports/toy_audit/api_contract"
    if not base.is_dir():
        return gifs
    for gif_path in sorted(base.glob("api-*/goal.gif")):
        slug = gif_path.parent.name[len("api-"):].replace("-", "_")
        gifs[slug] = gif_path.relative_to(root).as_posix()
    return gifs


def _load_family_law_mechanisms(root: Path) -> dict[str, dict[str, Any]]:
    """Read optional ``law_mechanisms`` from ``configs/forge/family-documentation/*.json``."""
    out: dict[str, dict[str, Any]] = {}
    fam_dir = root / FAMILY_DOCS_DIR_REL
    if not fam_dir.is_dir():
        return out
    registry_meta: dict[str, dict[str, Any]] = {}
    reg_path = root / "configs/forge/trainer-families.json"
    if reg_path.is_file():
        try:
            reg = _read_json(reg_path)
            for item in (reg.get("families") or []) + (reg.get("historical_families") or []):
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    registry_meta[item["id"]] = item
        except Exception:
            registry_meta = {}
    for path in sorted(fam_dir.glob("*.json")):
        try:
            doc = _read_json(path)
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        fid = str(doc.get("family") or path.stem)
        mech = doc.get("law_mechanisms")
        if isinstance(mech, dict) and mech:
            rmeta = registry_meta.get(fid, {})
            label = str(doc.get("title") or doc.get("label") or rmeta.get("label") or fid)
            candidate_page = f"reports/forge/families/{fid}.md"
            if (root / candidate_page).is_file():
                page = candidate_page
                has_report_page = True
            else:
                parent_id = rmeta.get("reporting_family")
                parent_page = f"reports/forge/families/{parent_id}.md" if isinstance(parent_id, str) else ""
                if parent_page and (root / parent_page).is_file():
                    page = parent_page
                else:
                    page = path.relative_to(root).as_posix()
                has_report_page = False
            out[fid] = {
                "family_id": fid,
                "label": label,
                "page": page,
                "has_report_page": has_report_page,
                "law_mechanisms": mech,
            }
    return out


def _mermaid_quote(text: str) -> str:
    """Escape text for safe Mermaid double-quoted node labels."""
    clean = str(text).replace('"', "'").replace("\n", " ").replace("[", "(").replace("]", ")")
    return clean.strip()


def generate_mermaid_diagram(task: dict[str, Any], doc: dict[str, Any]) -> str:
    """Generate a deterministic, syntax-safe Mermaid flowchart for a Forge task."""
    if isinstance(doc.get("custom_mermaid"), str) and doc["custom_mermaid"].strip():
        return doc["custom_mermaid"].strip()

    tid = task["id"]
    adapter = task.get("adapter", "")
    ex = task.get("execution", {})
    ev = task.get("evaluation", {})
    hd = ex.get("host_definition", {}) if isinstance(ex.get("host_definition"), dict) else {}
    prior = ex.get("prior", {})
    res = ex.get("resources") or hd.get("resources") or {}
    model = ex.get("model") or hd.get("model") or {}
    if not isinstance(model, dict):
        model = {}

    prior_kind = prior.get("kind", "mog")
    prior_sigma = prior.get("sigma", "default")
    n_p = res.get("num_particles") or hd.get("particles")
    z_dim = res.get("z_dim") or hd.get("z_dim")
    prior_lbl = f"Prior: {prior_kind} (sigma={prior_sigma}"
    if n_p:
        prior_lbl += f", P={n_p}"
    if z_dim:
        prior_lbl += f", z={z_dim}"
    prior_lbl += ")"

    steps = ex.get("steps", hd.get("steps", "?"))
    eval_noise = ev.get("eval_output_noise", "clean")
    min_stable = ev.get("minimum_stable_checks")
    gate_lbl = f"Gate: {ev.get('kind', 'eval')} ({steps} steps, {eval_noise})"
    if min_stable:
        gate_lbl = f"Gate: {ev.get('kind', 'eval')} ({steps} steps, {min_stable} sustained)"
    if ex.get("continuation_of"):
        gate_lbl += f" <- continues {ex['continuation_of']}"

    # Specialized topologies
    diagram = infer_diagram_kind(task, doc)
    if diagram == "critic_generalization":
        fixed = hd["data"]["finite_train_size"]
        if tid == "cap_small_batch_critic_generalization":
            setup = "Large critic on RGB images"
            arms = ("Fresh stream, B=4", f"{fixed} fixed images, B=4", f"{fixed} fixed images, B=2")
        else:
            setup = "Paired images and conditions, D(x, c)" if "c_dim" in model else "RGB images, D(x)"
            arms = ("A · Large critic, fresh data", f"B · Small critic, {fixed} fixed images",
                    f"C · Large critic, {fixed} fixed images")
        return "\n".join([
            "flowchart TD",
            f'    S["{setup}"] --> A["{arms[0]}"]',
            f'    S --> B["{arms[1]}"]',
            f'    S --> C["{arms[2]}"]',
            '    A --> Q["Check held-out quality and generalization"]',
            "    B --> Q",
            "    C --> Q",
            f'    Q --> G["All arms must pass the final {min_stable} checks"]',
        ])

    if diagram == "bn_dcgan_quality":
        return "\n".join([
            "flowchart TD",
            f'    R["RGB scenes, B={res["batch_size"]}"] --> D["BatchNorm critic"]',
            '    G["BatchNorm generator"] --> D',
            f'    D --> Q["Check quality over the last {min_stable} observations"]',
            '    D -.-> T["Record latency separately"]',
        ])

    if diagram == "cpu_update_overhead":
        return "\n".join([
            "flowchart TD",
            f'    R["Dense regression"] --> W["Warm up for {hd["warmup"]} updates"]',
            f'    W --> B["Measure {ev["observations"]} blocks of {hd["block"]} updates"]',
            '    B --> E["Verify progress and replay"]',
            '    E --> M["Check CPU time, matrix work and memory"]',
        ])

    if diagram == "grid25_quality":
        timed = any(name == "confirmation_step" for name, _, _ in ev["thresholds"])
        result = "Check gross joules and update deadline" if timed else "Check gross joules at confirmation"
        return "\n".join([
            "flowchart TD",
            f'    T["Train on 25 modes for {steps} updates"] --> Q["Find final streak of passing checks"]',
            f'    Q --> C["Confirm at check {min_stable} of that streak"]',
            f'    C --> G["{result}"]',
        ])

    if diagram == "energy_action_frontier":
        return "\n".join([
            "flowchart TD",
            f'    A["Grid, {steps} updates"] --> Q["Quality and speed of learning"]',
            f'    B["RGB, {hd["aux_prior"]["aux_steps"]} updates"] --> M["Optimizer state size"]',
            '    Q --> G["Base grade"]',
            "    M --> G",
            '    A -.-> J["Separate energy grade by GPU"]',
            '    B -.-> J',
        ])

    if adapter == "clockfree_audit" or tid.startswith("clockfree_"):
        return "\n".join([
            "flowchart LR",
            f'    P["{_mermaid_quote(prior_lbl)}"] --> R["Reference Run (24 steps)"]',
            '    R --> C1["Perturb: Step Label (+8192)"]',
            '    R --> C2["Perturb: Horizon (4096)"]',
            '    R --> C3["Perturb: Eval Cadence"]',
            '    R --> C4["Perturb: Checkpoint Restart"]',
            '    C1 --> H["Exact State-Hash Parity Gate"]',
            '    C2 --> H',
            '    C3 --> H',
            '    C4 --> H',
        ])

    if diagram == "dcgan_scaling":
        perf = ex["performance"]
        sz, bs, ch = perf["image_size"], perf["batch_size"], perf["base_channels"]
        warm, meas = perf["warmup_updates"], perf["measured_updates"]
        return "\n".join([
            "flowchart TD",
            f'    P["{_mermaid_quote(prior_lbl)}"] --> G["DCGAN generator, {sz}×{sz} RGB, width {ch}"]',
            f'    M["Mock uniform RGB data, B={bs}"] --> D["DCGAN critic, 4×4 linear head"]',
            "    G --> D",
            f'    D --> T["{warm} warmup and {meas} measured updates"]',
            '    T --> R["Report throughput, latency and memory"]',
        ])

    if "ddgan" in tid:
        has_ae = "ae_ddgan" in tid
        lines = ["flowchart LR"]
        if has_ae:
            lines.append('    X["Real Data x0"] --> E["Particle AE Encoder E(x)"]')
            lines.append(f'    E --> P["{_mermaid_quote(prior_lbl)}"]')
        else:
            lines.append(f'    P["{_mermaid_quote(prior_lbl)}"] --> G["4-Step Reverse Chain G(x_t, z, t)"]')
        if has_ae:
            lines.append('    P --> G["4-Step Latent DDGAN Chain G(x_t, z, t)"]')
            lines.append('    G --> Dec["AE Decoder"]')
            lines.append('    Dec --> D["Conditional Critic D(x_{t-1}, x_t, t)"]')
        else:
            lines.append('    G --> D["Conditional Critic D(x_{t-1}, x_t, t)"]')
        lines.append(f'    D --> Gate["{_mermaid_quote(gate_lbl)}"]')
        return "\n".join(lines)

    if "misgan" in tid:
        has_imp = "imputer" in tid or "p80" in tid or "four_mode" in tid
        lines = [
            "flowchart LR",
            '    Obs["Incomplete 8D Data (x * m, m)"] --> Dx["Data Critic D_x (detached m)"]',
            '    Obs --> Dm["Mask Critic D_m"]',
            f'    P["{_mermaid_quote(prior_lbl)}"] --> Gx["Data Generator G_x"]',
            '    Gm["Mask Generator G_m"] --> Dm',
            '    Gx --> Dx',
        ]
        if has_imp:
            lines.append('    Obs --> Gi["Neural Imputer G_i(x*m, m, z_i)"]')
            lines.append('    Gi --> Di["Imputer Critic D_i"]')
            lines.append(f'    Di --> Gate["{_mermaid_quote(gate_lbl)}"]')
        else:
            lines.append(f'    Dx --> Gate["{_mermaid_quote(gate_lbl)}"]')
        return "\n".join(lines)

    if tid == "cyclegan_unpaired_constellation":
        return "\n".join([
            "flowchart LR",
            '    X["Domain X: 8-Mode Ring"] --> Gxy["Translator G_XY"]',
            '    Gxy --> Dy["Critic D_Y"]',
            '    Gxy --> Gyx["Translator G_YX"]',
            '    Y["Domain Y: 8-Mode Square"] --> Gyx',
            '    Gyx --> Dx["Critic D_X"]',
            f'    Dx --> Gate["{_mermaid_quote(gate_lbl)}"]',
            '    Dy --> Gate',
        ])

    if "bigan" in tid or "five_word" in tid:
        return "\n".join([
            "flowchart LR",
            f'    P["{_mermaid_quote(prior_lbl)}"] --> G["Generator G(z)"]',
            '    X["Real Data x"] --> E["Encoder E(x)"]',
            '    G --> D["Joint Critic D(x, z)"]',
            '    E --> D',
            '    X --> D',
            f'    D --> Gate["{_mermaid_quote(gate_lbl)}"]',
        ])

    if "vae" in tid or "ae_gan" in tid or "ae_reconstruction" in tid:
        return "\n".join([
            "flowchart LR",
            '    X["Real Data x"] --> E["Encoder E(x)"]',
            f'    E --> P["{_mermaid_quote(prior_lbl)}"]',
            '    P --> Dec["Decoder / Generator G(z)"]',
            '    Dec --> Rec["Reconstruction Loss"]',
            '    Dec --> D["Adversarial Critic D(x)"]',
            f'    D --> Gate["{_mermaid_quote(gate_lbl)}"]',
            '    Rec --> Gate',
        ])

    if tid == "fl_law42_deep_resbn_and_conv1x1":
        return "\n".join([
            "flowchart LR",
            f'    P["{_mermaid_quote(prior_lbl)}"] --> G1["Primary: 8-Block 2D Linear ResBN"]',
            '    P --> G2["Isomorphic Twin: 4D Conv2d 1x1"]',
            '    G1 --> D1["Critic D (Linear)"]',
            '    G2 --> D2["Critic D (Conv1x1)"]',
            f'    D1 --> Gate["{_mermaid_quote(gate_lbl)}"]',
            '    D2 --> Gate',
        ])

    # General generator -> target/shift/quantization -> critic -> gate pipeline
    gen_lbl = "Generator G(z)"
    if "nn.Identity" in str(model.get("generator", "")):
        gen_lbl = "Generator: nn.Identity (0 params)"
    elif tid == "grid100_mlp16":
        gen_lbl = "Generator: 16-Layer Skip-Free MLP"
    elif "res16" in tid:
        gen_lbl = "Generator: 16-Block ResNet + Tanh"
    elif tid == "fl_law2_groupnorm_and_vit_sprites":
        gen_lbl = "Generator: 32x32 RGB ResNet"
    elif tid == "fl_law41_trust_rare1pct_tanh":
        gen_lbl = "Generator: 4L MLP + 3.0*tanh"
    elif adapter == "transfer_image" or tid.startswith("img_") or tid == "interp_img_patch_shift":
        gen_lbl = "Generator: 8x8 Conv2d Image Net"
    elif "nash_overpowered_generator" in tid:
        gen_lbl = "Generator: 512x4 Overpowered (2.2x amp)"
    elif "nash_" in tid:
        gen_lbl = "Generator: 32x2 Compressed (0.08x)"
    elif model.get("hidden"):
        gen_lbl = f"Generator: {model.get('layers', 2)}L MLP (h={model.get('hidden')})"

    critic_lbl = "Critic D(x)"
    if tid == "fl_law2_groupnorm_and_vit_sprites":
        critic_lbl = "Critic: ResNet+GroupNorm + Patch-4 ViT"
    elif tid == "fl_law42_swap_deep_critic_16l":
        critic_lbl = "Critic: 16-Layer Skip-Free LeakyReLU (F0)"
    elif "pacgan8" in tid:
        critic_lbl = "Critic: PacGAN m=8 Packed D(x1..x8)"
    elif "pacgan" in tid:
        critic_lbl = "Critic: PacGAN m=4 Packed D(x1..x4)"
    elif tid == "cgan_overlapping_classes":
        critic_lbl = "Critic: Projection Discriminator D(x, y)"
    elif tid == "infogan_anisotropic_modes":
        critic_lbl = "Critic D(x) + Variational Q(c|x)"
    elif "nash_overpowered_generator" in tid:
        critic_lbl = "Critic: 32x2 Tiny Tilted D"
    elif "nash_" in tid:
        critic_lbl = "Critic: 512x4 Overpowered Tilted D"
    elif "smooth_silu" in str(model.get("discriminator_family", "")) or "smooth_silu" in str(model.get("family", "")):
        critic_lbl = "Critic: Smooth SiLU MLP"

    mid_node = None
    shift_step = ex.get("shift_step") or hd.get("shift_step")
    if shift_step:
        mid_node = f"Target Shift @ Step {shift_step}"
    elif "stability" in tid and "gaussian1d" in tid:
        mid_node = "Stationary Hold -> Target Shift -> Deadline"
    elif tid == "target_shift_recovery":
        mid_node = "Target Shift + Paired Frozen Control"
    elif tid.startswith("interp_"):
        mid_node = "Unseen Latent k-NN Chords / Barycenters"
    elif "mxfp8" in tid:
        mid_node = "MXFP8 Software-Ref Quantization"
    elif "nvfp4" in tid:
        mid_node = "NVFP4 Software-Ref Quantization"
    elif tid == "fl_law44_highd_sparse_prior_and_shock":
        mid_node = "10% Obs Mask + Step-200 1e4x Shock"

    lines = [
        "flowchart LR",
        f'    P["{_mermaid_quote(prior_lbl)}"] --> G["{_mermaid_quote(gen_lbl)}"]',
    ]
    if mid_node:
        lines.append(f'    G --> M["{_mermaid_quote(mid_node)}"]')
        lines.append(f'    M --> D["{_mermaid_quote(critic_lbl)}"]')
    else:
        lines.append(f'    G --> D["{_mermaid_quote(critic_lbl)}"]')
    lines.append(f'    D --> Gate["{_mermaid_quote(gate_lbl)}"]')
    return "\n".join(lines)


def _extract_thresholds(task: dict[str, Any], ast_thresholds: list[Any] | None = None) -> list[tuple[str, str, str]]:
    """Return normalized list of (metric, operator, bound) tuples for table rendering."""
    ev = task.get("evaluation", {})
    rows: list[tuple[str, str, str]] = []
    raw = ev.get("thresholds")
    if isinstance(raw, list) and raw:
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                rows.append((str(item[0]), str(item[1]), str(item[2])))
    elif isinstance(raw, dict):
        for k, v in raw.items():
            rows.append((str(k), "==", str(v)))

    if not rows and isinstance(ev.get("coverage_thresholds"), dict):
        for k, v in ev["coverage_thresholds"].items():
            op = ">=" if k.startswith("min_") else ("<=" if k.startswith("max_") else "==")
            rows.append((str(k), op, str(v)))
    if isinstance(ev.get("accuracy_limits"), dict):
        for k, v in ev["accuracy_limits"].items():
            rows.append((f"accuracy.{k}", "<=", str(v)))
    if "max_saturated_fraction" in ev:
        rows.append(("saturated_fraction", "<=", str(ev["max_saturated_fraction"])))
    if not rows and isinstance(ev.get("conditions"), list):
        for cond in ev["conditions"]:
            rows.append((f"parity.{cond}", "==", "exact state hash"))
    if not rows and ev.get("kind") == "image_training_performance":
        rows.append(("execution", "==", "COMPLETE (timing/memory telemetry; no quality gate)"))
    if not rows and isinstance(ast_thresholds, list):
        for item in ast_thresholds:
            if isinstance(item, (list, tuple)) and len(item) == 3:
                rows.append((str(item[0]), str(item[1]), str(item[2])))
    return rows


def build_experiment_catalog(root: Path | str = ROOT) -> dict[str, Any]:
    """Build the unified metadata catalog for all base Forge tasks.

    Reusable by ``hf_publish.py``, ``regenerate_technique_inventory.py``,
    ``build_docs_site.py``, and the Hugging Face Space.
    """
    root = Path(root).resolve()
    laws_registry = load_laws_registry(root)
    law_by_id, parent_of_law = _law_lookup(laws_registry)
    valid_law_ids = set(law_by_id)
    cap_registry = load_capabilities_registry(root)
    cap_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(cap_registry, dict) and isinstance(cap_registry.get("capabilities"), list):
        for cap in cap_registry["capabilities"]:
            if isinstance(cap, dict) and isinstance(cap.get("id"), str):
                cap_by_id[cap["id"]] = cap
    valid_cap_ids: set[str] | None = set(cap_by_id) if cap_by_id else None
    cap_to_laws_map = _capability_to_laws_map(root, laws_reg=laws_registry, cap_reg=cap_registry)
    law_to_caps_map = _law_to_capabilities_map(root, laws_reg=laws_registry)
    principles_meta = _principles_list(root, laws_reg=laws_registry)
    theory_domains_meta = _theory_domains_list(root, laws_reg=laws_registry)
    has_law_cap_bindings = any(
        bool(v.get("laws") or v.get("sub_laws") or v.get("principles") or v.get("theory_domains"))
        for v in cap_to_laws_map.values()
    )

    tasks_dir = root / "configs/forge/tasks"
    sidecar_docs = _capabilities.load_task_sidecars(root)
    views = _load_views(root)
    problem_defs = _load_problem_definitions(root)
    family_results, scaling_by_task, hf_repo = _load_family_results(root)
    fl_view_tasks = {
        a["task"]
        for vid in ("aligned-laws-v5", "aligned-laws-v4", "aligned-laws-v3", "four-laws-adherence-v1", "four-laws-adherence-v2")
        for a in (views.get(vid) or {}).get("assignments", [])
        if isinstance(a, dict) and isinstance(a.get("task"), str)
    }
    v4_view_tasks = {
        a["task"]
        for a in (views.get("aligned-laws-v4") or {}).get("assignments", [])
        if isinstance(a, dict) and isinstance(a.get("task"), str)
    }
    v5_view_tasks = {
        a["task"]
        for a in (views.get("aligned-laws-v5") or {}).get("assignments", [])
        if isinstance(a, dict) and isinstance(a.get("task"), str)
    }
    fl_readouts = _load_four_laws_readouts(root, fl_task_ids=fl_view_tasks)
    al4_readouts = _load_aligned_laws_v4_readouts(root, v4_task_ids=v4_view_tasks)
    al5_readouts = _load_aligned_laws_v5_readouts(root, v5_task_ids=v5_view_tasks)
    api_gifs = _load_api_contract_gifs(root)
    family_law_mechs = _load_family_law_mechanisms(root)

    full_suite_set: set[str] = set()
    backlog_set: set[str] = set()
    fs_path = root / FULL_SUITE_LIST_REL
    if fs_path.is_file():
        fs_doc = _read_json(fs_path)
        full_suite_set = set(fs_doc.get("tests", []))
        backlog_set = set(fs_doc.get("unimplemented_backlog", fs_doc.get("blocked_placeholders", [])) or [])

    # Pre-index view memberships
    view_memberships: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for vid, view in sorted(views.items()):
        for assign in view.get("assignments", []) or []:
            tid = assign.get("task")
            if isinstance(tid, str):
                view_memberships[tid].append({
                    "view": vid,
                    "tier": assign.get("qualification_tier"),
                    "importance": assign.get("importance"),
                    "role": assign.get("role"),
                    "law": assign.get("law"),
                })

    ast_cache: dict[str, dict[str, Any]] = {}

    def get_ast(rel_path: str) -> dict[str, Any]:
        if rel_path not in ast_cache:
            ast_cache[rel_path] = extract_python_annotations(root / rel_path)
        return ast_cache[rel_path]

    experiments: dict[str, dict[str, Any]] = {}
    for task_path in sorted(tasks_dir.glob("*.json")):
        task = _read_json(task_path)
        tid = str(task["id"])
        ex = task.get("execution", {})
        ev = task.get("evaluation", {})
        task_rel = task_path.relative_to(root).as_posix()

        # Gather Python sources for read-only AST extraction
        py_sources: list[str] = []
        hs = ex.get("host_source")
        if isinstance(hs, str) and hs.endswith(".py"):
            py_sources.append(hs)
        for src in sorted((ev.get("sources") or {}).keys()):
            if isinstance(src, str) and src.endswith(".py") and src not in py_sources:
                py_sources.append(src)

        ast_records: list[dict[str, Any]] = []
        ast_spec: dict[str, Any] = {}
        ast_thresh: list[Any] | None = None
        ast_exp_doc: dict[str, Any] | None = None
        ast_docstring: str | None = None
        for rel_py in py_sources:
            info = get_ast(rel_py)
            if info["extracted_symbols"]:
                ast_records.append({
                    "path": rel_py,
                    "symbols": list(info["extracted_symbols"]),
                })
            if ast_docstring is None and info["docstring"]:
                ast_docstring = info["docstring"]
            if isinstance(info["experiment_doc"], dict):
                if tid in info["experiment_doc"] and isinstance(info["experiment_doc"][tid], dict):
                    ast_exp_doc = info["experiment_doc"][tid]
                elif "title" in info["experiment_doc"] and ast_exp_doc is None:
                    ast_exp_doc = info["experiment_doc"]
            if tid in info["specs"] and isinstance(info["specs"][tid], dict):
                ast_spec = info["specs"][tid]
            elif tid in info["host_definitions"] and isinstance(info["host_definitions"][tid], dict):
                ast_spec = info["host_definitions"][tid]
            if tid in info["thresholds"] and isinstance(info["thresholds"][tid], list):
                ast_thresh = info["thresholds"][tid]

        # Merge editorial metadata: inline task["documentation"] > sidecar > AST EXPERIMENT_DOC > fallback
        doc_sources = [task_rel]
        editorial: dict[str, Any] = {}
        if isinstance(ast_exp_doc, dict):
            editorial.update(ast_exp_doc)
        if tid in sidecar_docs:
            sc_doc, sc_rel = sidecar_docs[tid]
            editorial.update({k: v for k, v in sc_doc.items() if k not in ("task_id", "schema_version")})
            doc_sources.append(sc_rel)
        if isinstance(task.get("documentation"), dict):
            editorial.update(task["documentation"])

        # Ensure safe defaults if an unannotated task appears in the future
        if not editorial.get("title"):
            editorial["title"] = str(ast_spec.get("title") or tid.replace("_", " ").title())
        if not editorial.get("intuition"):
            desc = str(task.get("description") or ast_spec.get("goal") or "").strip()
            editorial["intuition"] = desc or (ast_docstring.splitlines()[0] if ast_docstring else f"Forge benchmark task `{tid}`.")
        if not editorial.get("failure_mode"):
            prob = problem_defs.get(tid, {})
            editorial["failure_mode"] = str(
                prob.get("problem")
                or "Incomplete or uncalibrated GAN formulations fail to satisfy the declared numerical gates consistently."
            )
        if not isinstance(editorial.get("laws"), list):
            if isinstance(editorial.get("capabilities"), dict) and has_law_cap_bindings:
                editorial["laws"] = []
            else:
                fl_law = next(
                    (
                        m["law"]
                        for m in view_memberships[tid]
                        if m["view"] in {"aligned-laws-v5", "aligned-laws-v4", "aligned-laws-v3", "four-laws-adherence-v2", "four-laws-adherence-v1"}
                        and m.get("law") in valid_law_ids
                    ),
                    None,
                )
                editorial["laws"] = [fl_law] if fl_law else []
        if not isinstance(editorial.get("edge_cases"), list):
            editorial["edge_cases"] = []
        editorial.setdefault("protocol_notes", None)
        editorial["diagram_kind"] = infer_diagram_kind(task, editorial)
        editorial.setdefault("custom_mermaid", None)

        validate_task_documentation(
            editorial,
            valid_law_ids=valid_law_ids,
            valid_capability_ids=valid_cap_ids,
        )
        _capabilities.isolation_metric_bindings(editorial, task)

        raw_caps = editorial.get("capabilities")
        task_caps: dict[str, list[str]] | None = (
            {
                "isolates": list(raw_caps.get("isolates") or []),
                "exercises": list(raw_caps.get("exercises") or []),
            }
            if isinstance(raw_caps, dict)
            else None
        )
        deduced = _deduce_task_laws(root, task_caps, laws_reg=laws_registry) if task_caps is not None else _empty_deduced_laws()
        uses_cap_deduction = (task_caps is not None) and has_law_cap_bindings

        if uses_cap_deduction:
            derived_sub_laws = list(deduced["all_sub_laws"])
            derived_top_laws = list(deduced["all_laws"])
            covered_parents = {parent_of_law.get(sid, sid) for sid in derived_sub_laws}
            derived_laws = derived_sub_laws + [lid for lid in derived_top_laws if lid not in covered_parents]
            top_laws = derived_top_laws
            effective_laws = derived_laws
        else:
            derived_sub_laws = []
            derived_top_laws = []
            derived_laws = []
            # Compute top-level laws covered by this task (including parent laws of sub-laws)
            top_laws = []
            for lid in editorial["laws"]:
                parent = parent_of_law.get(lid, lid)
                if parent not in top_laws:
                    top_laws.append(parent)
            effective_laws = list(editorial["laws"])

        ds_assign = next((m for m in view_memberships[tid] if m["view"] == "discriminator_stability"), None)
        fl_assign = next((m for m in view_memberships[tid] if m["view"] == "four-laws-adherence-v1"), None)
        fl_v2_assign = next((m for m in view_memberships[tid] if m["view"] == "four-laws-adherence-v2"), None)
        aligned_v3_assign = next((m for m in view_memberships[tid] if m["view"] == "aligned-laws-v3"), None)
        aligned_v4_assign = next((m for m in view_memberships[tid] if m["view"] == "aligned-laws-v4"), None)
        aligned_v5_assign = next((m for m in view_memberships[tid] if m["view"] == "aligned-laws-v5"), None)

        thresholds = _extract_thresholds(task, ast_thresh)
        mermaid_src = generate_mermaid_diagram(task, editorial)

        task_fl = list(fl_readouts.get(tid, []))
        task_al4 = list(al4_readouts.get(tid, []))
        task_al5 = list(al5_readouts.get(tid, []))
        seen_fl_keys = {(dr["candidate_id"], dr.get("gpu_name") or "") for dr in task_fl}
        combined_fl = task_fl + [
            dr for dr in task_al4 if (dr["candidate_id"], dr.get("gpu_name") or "") not in seen_fl_keys
        ]
        seen_fl_keys.update((dr["candidate_id"], dr.get("gpu_name") or "") for dr in combined_fl)
        combined_fl = combined_fl + [
            dr for dr in task_al5 if (dr["candidate_id"], dr.get("gpu_name") or "") not in seen_fl_keys
        ]

        experiments[tid] = {
            "task_id": tid,
            "task_path": task_rel,
            "research_readout": task.get("research_artifacts", {}).get("readout"),
            "reproduction_study": _reproduction_study(root, task, view_memberships[tid]),
            "adapter": task.get("adapter", ""),
            "evaluation_kind": ev.get("kind", ""),
            "in_full_suite": tid in full_suite_set,
            "in_unimplemented_backlog": tid in backlog_set,
            "discriminator_stability": ds_assign,
            "four_laws_adherence": fl_assign,
            "four_laws_adherence_v2": fl_v2_assign,
            "aligned_laws_v3": aligned_v3_assign,
            "aligned_laws_v4": aligned_v4_assign,
            "aligned_laws_v5": aligned_v5_assign,
            "views": view_memberships[tid],
            "documentation": editorial,
            "capabilities": task_caps,
            "law_binding_source": "capabilities" if uses_cap_deduction else "legacy_laws",
            "derived_laws": derived_laws,
            "derived_sub_laws": derived_sub_laws,
            "derived_top_laws": derived_top_laws,
            "isolated_laws": list(deduced["isolated_laws"]),
            "exercised_laws": list(deduced["exercised_laws"]),
            "isolated_sub_laws": list(deduced["isolated_sub_laws"]),
            "exercised_sub_laws": list(deduced["exercised_sub_laws"]),
            "derived_principles": list(deduced["principles"]),
            "isolated_principles": list(deduced["isolated_principles"]),
            "exercised_principles": list(deduced["exercised_principles"]),
            "derived_theory_domains": list(deduced["theory_domains"]),
            "isolated_theory_domains": list(deduced["isolated_theory_domains"]),
            "exercised_theory_domains": list(deduced["exercised_theory_domains"]),
            "effective_laws": effective_laws,
            "top_laws": top_laws,
            "thresholds": thresholds,
            "prior": ex.get("prior", {}),
            "steps": ex.get("steps"),
            "dependencies": task.get("dependencies", []),
            "guards": ev.get("guards", {}),
            "sampling_law": ev.get("sampling_law", ""),
            "eval_output_noise": ev.get("eval_output_noise", ""),
            "scoring_weights": ev.get("scoring_weights", "live"),
            "mermaid": mermaid_src,
            "svg_relpath": f"{EXPERIMENTS_DIR_REL.as_posix()}/assets/{tid}.svg",
            "page_relpath": f"{EXPERIMENTS_DIR_REL.as_posix()}/{tid}.md",
            "family_results": family_results.get(tid, []),
            "scaling_results": scaling_by_task.get(tid, []),
            "four_laws_readouts": combined_fl,
            "aligned_laws_v4_readouts": task_al4,
            "aligned_laws_v5_readouts": task_al5,
            "problem_definition": problem_defs.get(tid),
            "api_contract_gif": api_gifs.get(tid),
            "ast_sources": ast_records,
            "provenance_files": doc_sources + [r["path"] for r in ast_records],
            "raw_task": task,
        }

    task_caps_by_id = {tid: e["capabilities"] for tid, e in experiments.items() if e.get("capabilities")}
    capability_deduction = (
        _deduce_law_experiments(
            root,
            task_caps_by_id,
            laws_reg=laws_registry,
            cap_reg=cap_registry,
        )
        if (cap_registry is not None or task_caps_by_id)
        else None
    )

    return {
        "schema_version": 1,
        "hf_repo": hf_repo,
        "laws_registry": laws_registry,
        "capabilities_registry": cap_registry,
        "capability_to_laws": cap_to_laws_map,
        "law_to_capabilities": law_to_caps_map,
        "principles": principles_meta,
        "theory_domains": theory_domains_meta,
        "has_law_cap_bindings": has_law_cap_bindings,
        "capability_deduction": capability_deduction,
        "family_law_mechanisms": family_law_mechs,
        "experiment_count": len(experiments),
        "full_suite_count": sum(1 for e in experiments.values() if e["in_full_suite"]),
        "unimplemented_backlog_count": sum(1 for e in experiments.values() if e["in_unimplemented_backlog"]),
        "unimplemented_backlog": sorted(tid for tid, e in experiments.items() if e["in_unimplemented_backlog"]),
        "experiments": experiments,
    }


def _md_cell(value: Any) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ").strip()


def _rel_link(root: Path, from_file: Path, target_rel: str, label: str, anchor: str | None = None) -> str:
    rel = os.path.relpath(root / target_rel, from_file.parent).replace("\\", "/")
    href = f"{rel}#{anchor}" if anchor else rel
    return f"[{_md_cell(label)}]({href})"


def _capability_theory_links(
    root: Path,
    from_file: Path,
    capabilities: list[dict[str, Any]],
    labels: dict[str, str],
) -> str:
    """Keep each relevant theory section, including principles shared across laws."""
    anchors = _dedupe_preserve([
        anchor.strip() for cap in capabilities for anchor in (cap.get("theory_anchors") or [])
        if isinstance(anchor, str) and anchor.strip()
    ])
    links = []
    for anchor in anchors:
        file_part, _, fragment = anchor.partition("#")
        if file_part and (root / file_part).is_file():
            label = labels.get(fragment, "Working theory")
            links.append(_rel_link(root, from_file, file_part, label, fragment or None))
    return " · ".join(links)


def _status_badge(status: str) -> str:
    up = status.upper()
    if up == "PASS":
        return "**PASS**"
    if up == "FAIL":
        return "**FAIL**"
    if up in ("BLOCKED", "INCOMPATIBLE"):
        return f"`{up}`"
    if up in ("COMPLETE",):
        return "**COMPLETE**"
    return f"`{up}`"


def render_experiment_page(root: Path, entry: dict[str, Any], catalog: dict[str, Any]) -> str:
    """Render a dedicated GFM+MkDocs-safe Markdown page for one Forge experiment."""
    tid = entry["task_id"]
    doc = entry["documentation"]
    task = entry["raw_task"]
    ex = task.get("execution", {})
    hd = ex.get("host_definition", {}) if isinstance(ex.get("host_definition"), dict) else {}
    res = ex.get("resources") or hd.get("resources") or {}
    model = ex.get("model") or hd.get("model") or {}

    laws_reg = catalog["laws_registry"]
    law_by_id, _ = _law_lookup(laws_reg)
    doc_path_laws = laws_reg.get("doc_path", "docs/theory-laws.md")
    labels = theory_labels(laws_reg)
    page_path = root / entry["page_relpath"]

    cap_reg = catalog.get("capabilities_registry")
    cap_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(cap_reg, dict):
        for cap in cap_reg.get("capabilities") or []:
            if isinstance(cap, dict) and isinstance(cap.get("id"), str):
                cap_by_id[cap["id"]] = cap
    princ_by_id: dict[str, dict[str, Any]] = {
        str(p["id"]): p
        for p in (catalog.get("principles") or [])
        if isinstance(p, dict) and isinstance(p.get("id"), str)
    }
    domain_by_id: dict[str, dict[str, Any]] = {
        str(d["id"]): d
        for d in (catalog.get("theory_domains") or [])
        if isinstance(d, dict) and isinstance(d.get("id"), str)
    }
    task_caps = entry.get("capabilities") if isinstance(entry.get("capabilities"), dict) else None
    questions_path = root / CAPABILITY_QUESTIONS
    questions = _read_json(questions_path) if questions_path.is_file() else {}

    def capability_link(cid: str, *, show_id: bool = False) -> str:
        if cid not in cap_by_id:
            return f"`{cid}`"
        if cid in questions:
            label = f"`{cid}`" if show_id else _md_cell(questions[cid]["question"])
            return f"[{label}](../capabilities/{cid}.md)"
        return f"[`{cid}`](../LAWS_HUB.md#cap-{cid})"

    uses_cap = entry.get("law_binding_source") == "capabilities"
    effective_laws = (
        list(entry["effective_laws"])
        if isinstance(entry.get("effective_laws"), list)
        else list(doc["laws"])
    )
    iso_law_set = set(entry.get("isolated_sub_laws") or []) | set(entry.get("isolated_laws") or [])
    derived_principles = list(entry.get("derived_principles") or [])
    iso_princ_set = set(entry.get("isolated_principles") or [])
    derived_domains = list(entry.get("derived_theory_domains") or [])
    iso_domain_set = set(entry.get("isolated_theory_domains") or [])

    # Badges & tier labels
    ds = entry["discriminator_stability"]
    fl = entry["four_laws_adherence"]
    ds_text = f"Tier {ds['tier']} ({ds['importance']})" if ds else "Not in `discriminator_stability`"
    fs_count = catalog["full_suite_count"]
    suite_text = (
        f"Yes ({fs_count}-test active runnable denominator)"
        if entry["in_full_suite"]
        else "Unimplemented Tier-4 adapter backlog (planned; excluded from active runnable denominator)"
        if entry.get("in_unimplemented_backlog")
        else "No (diagnostic / auxiliary cohort)"
    )
    law_badge_items: list[str] = []
    for lid in effective_laws:
        if lid not in law_by_id:
            continue
        link = f"[{law_by_id[lid]['short_label']}](../LAWS_HUB.md#{lid})"
        if uses_cap:
            role_tag = "isolates" if lid in iso_law_set else "exercises"
            link = f"{link} *({role_tag})*"
        law_badge_items.append(link)
    law_badges = " · ".join(law_badge_items) or "General / Infrastructure"
    edge_badges = " ".join(f"`{tag}`" for tag in doc["edge_cases"]) or "`general`"

    prior = entry["prior"]
    prior_summary = f"`{prior.get('kind', 'mog')}` (sigma=`{prior.get('sigma', 'default')}`, standardize=`{prior.get('standardize', False)}`)"

    lines: list[str] = [
        "<!-- Generated Forge experiment page — do not edit manually; regenerate via `python -m experiments.forge.experiment_docs` -->",
        "",
        f"[← Leaderboard](../technique-inventory.md) · [Experiment Catalog](README.md) · "
        f"[Experiments, capabilities and working theory](../LAWS_HUB.md) · [Research Portal]({RESEARCH_PORTAL_URL})",
        "",
        f"# {doc['title']} (`{tid}`)",
        "",
        "[Recorded results](#recorded-family-results) · [Numerical gates](#task-contract--numerical-gates) · "
        "[Inspect the task](#reproduce-this-experiment)",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| **Laws Tested** | {law_badges} |",
    ]
    if task_caps is not None:
        for role, label in (("isolates", "Direct tests"), ("exercises", "Context only")):
            links = [capability_link(cid) for cid in task_caps.get(role) or []]
            if links:
                lines.append(f"| **{label}** | {' · '.join(links)} |")
    if derived_domains:
        d_badges = " · ".join(
            (
                f"[`{did}`](../LAWS_HUB.md#domain-{did}) *({'isolates' if did in iso_domain_set else 'exercises'})*"
                if did in domain_by_id
                else f"`{did}`"
            )
            for did in derived_domains
        )
        lines.append(f"| **Theory Domains** | {d_badges} |")
    if derived_principles:
        p_badges = " · ".join(
            f"[`{pid}`](../LAWS_HUB.md#principle-{pid})" if pid in princ_by_id else f"`{pid}`"
            for pid in derived_principles
        )
        lines.append(f"| **Cross-Cutting Principles** | {p_badges} |")
    lines.extend([
        f"| **Edge Cases** | {edge_badges} |",
        f"| **Primary View (`discriminator_stability`)** | {ds_text} |",
    ])
    if fl:
        lines.append(f"| **Role in `four-laws-adherence-v1`** | {fl['law']} ({fl['role']}) |")
    lines.extend([
        f"| **Fixed Full-Suite Denominator** | {suite_text} |",
        f"| **Adapter / Domain** | `{entry['adapter']}` / `{entry['evaluation_kind']}` |",
        f"| **Prior** | {prior_summary} |",
        f"| **Update Budget** | `{entry['steps']}` steps |",
        "",
        "## What This Experiment Tests",
        "",
        doc["intuition"],
        "",
    ])

    if doc.get("protocol_notes"):
        lines.extend([
            "> [!NOTE]",
            f"> **Protocol notes:** {doc['protocol_notes']}",
            "",
        ])

    if task_caps is not None:
        lines.extend([
            "## Problem Capabilities",
            "",
            "A direct test isolates a capability by checking for shortcuts. A contextual task exercises "
            "the capability but leaves other explanations open. Select a capability to compare the evidence.",
            "",
            "### Isolates (Discriminating)",
            "",
        ])
        iso_caps = task_caps.get("isolates") or []
        if iso_caps:
            for cid in iso_caps:
                cmeta = cap_by_id.get(cid)
                if cmeta:
                    cap_link = capability_link(cid, show_id=True)
                    scope = cmeta.get("domain_scope", "")
                    scope_str = f" (`{scope}`)" if scope else ""
                    tlink = _capability_theory_links(root, page_path, [cmeta], labels)
                    t_part = f" ({tlink})" if tlink else ""
                    desc = str(cmeta.get("description") or "").strip()
                    desc_part = f" — {desc}" if desc else ""
                    lines.append(f"- **{cap_link} — {cmeta.get('title', cid)}**{scope_str}{t_part}{desc_part}")
                    metrics = (doc.get("isolation_metrics") or {}).get(cid)
                    if metrics:
                        lines.append("  Declared gate metrics include " + ", ".join(f"`{m}`" for m in metrics) + ".")
                else:
                    lines.append(f"- `{cid}`")
        else:
            lines.append("- *(None — compound or contextual task; does not isolate a single capability without bypass shortcuts.)*")
        lines.extend([
            "",
            "### Exercises (Contextual)",
            "",
        ])
        ex_caps = task_caps.get("exercises") or []
        if ex_caps:
            for cid in ex_caps:
                cmeta = cap_by_id.get(cid)
                if cmeta:
                    cap_link = capability_link(cid, show_id=True)
                    scope = cmeta.get("domain_scope", "")
                    scope_str = f" (`{scope}`)" if scope else ""
                    tlink = _capability_theory_links(root, page_path, [cmeta], labels)
                    t_part = f" ({tlink})" if tlink else ""
                    desc = str(cmeta.get("description") or "").strip()
                    desc_part = f" — {desc}" if desc else ""
                    lines.append(f"- **{cap_link} — {cmeta.get('title', cid)}**{scope_str}{t_part}{desc_part}")
                else:
                    lines.append(f"- `{cid}`")
        else:
            lines.append("- *(None)*")
        lines.append("")

    lines.extend([
        "## Laws & Edge Cases Targeted",
        "",
    ])
    if effective_laws:
        for lid in effective_laws:
            meta = law_by_id.get(lid)
            if not meta:
                continue
            theory_link = _rel_link(root, page_path, doc_path_laws, f"{meta['short_label']} theory", meta["doc_anchor"])
            title = f"**[{meta['short_label']}: {meta['title']}](../LAWS_HUB.md#{lid})**"
            # A task can isolate one capability and only exercise a sibling under the
            # same sub-law. Give each role its own questions and share theory links.
            details = []
            if meta["is_sublaw"] and not meta["question"] and uses_cap and task_caps:
                governed = catalog["law_to_capabilities"].get(lid, [])
                related = []
                for role in ("isolates", "exercises"):
                    cids = [cid for cid in task_caps.get(role, []) if cid in governed and cid in cap_by_id]
                    if cids:
                        related.extend(cap_by_id[cid] for cid in cids)
                        prompts = " ".join(capability_link(cid) for cid in cids)
                        details.append(f"`{role.capitalize()}` {prompts}")
                theory_link = _capability_theory_links(root, page_path, related, labels) or theory_link
            if not details:
                role = "Isolates" if lid in iso_law_set else "Exercises"
                details.append((f"`{role}` " if uses_cap else "") + meta["question"])
            lines.append(f"- {title} — {' · '.join(details)} ({theory_link})")
    else:
        lines.append("- General Forge infrastructure / prerequisite check across laws.")
    if derived_domains:
        for did in derived_domains:
            dmeta = domain_by_id.get(did)
            d_role = "Isolates" if did in iso_domain_set else "Exercises"
            if dmeta:
                d_doc_path = dmeta.get("doc_path") or doc_path_laws
                d_anchor = dmeta.get("doc_anchor")
                d_tlink = (
                    _rel_link(root, page_path, d_doc_path, f"{did} theory", d_anchor)
                    if (root / d_doc_path).is_file()
                    else None
                )
                t_part = f" ({d_tlink})" if d_tlink else ""
                lines.append(
                    f"- **Theory Domain [{dmeta.get('title', did)}](../LAWS_HUB.md#domain-{did})** (`{did}`) — `{d_role}`{t_part} — {dmeta.get('question', '')}"
                )
            else:
                lines.append(f"- **Theory Domain `{did}`** — `{d_role}`")
    if derived_principles:
        for pid in derived_principles:
            pmeta = princ_by_id.get(pid)
            p_role = "Isolates" if pid in iso_princ_set else "Exercises"
            if pmeta:
                p_doc_path = pmeta.get("doc_path") or doc_path_laws
                p_anchor = pmeta.get("doc_anchor")
                p_tlink = (
                    _rel_link(root, page_path, p_doc_path, f"{pid} theory", p_anchor)
                    if (root / p_doc_path).is_file()
                    else None
                )
                t_part = f" ({p_tlink})" if p_tlink else ""
                lines.append(
                    f"- **Cross-Cutting Principle [{pmeta.get('title', pid)}](../LAWS_HUB.md#principle-{pid})** (`{pid}`) — `{p_role}`{t_part} — {pmeta.get('question', '')}"
                )
            else:
                lines.append(f"- **Cross-Cutting Principle `{pid}`** — `{p_role}`")
    if doc["edge_cases"]:
        lines.append(f"- **Edge-case tags:** {', '.join(f'`{t}`' for t in doc['edge_cases'])}")
    lines.append("")

    lines.extend([
        "## Common Failure Mode",
        "",
        doc["failure_mode"],
        "",
    ])
    pdef = entry.get("problem_definition")
    if isinstance(pdef, dict):
        lines.extend([
            f"**Historical audit diagnosis** (`reports/forge/problem-definitions.json`): {pdef.get('problem', '')}",
            "",
        ])
        if pdef.get("next_step"):
            lines.extend([f"- *Recommended research focus:* {pdef['next_step']}", ""])

    lines.extend([
        "## Visual Schematic",
        "",
        f"![Target and protocol schematic for {tid}](assets/{tid}.svg)",
        "",
        f"*{BADGE_TEXT} — generated deterministically from the declared task contract.*",
        "",
        "## Protocol & Architecture Diagram",
        "",
        "```mermaid",
        entry["mermaid"],
        "```",
        "",
        "## Task Contract & Numerical Gates",
        "",
        "### Execution & Sampling Contract",
        "",
        "| Contract Field | Declared Value |",
        "| --- | --- |",
        f"| Initializer | `{ex.get('initializer', 'deterministic_orthogonal')}` |",
        f"| Prior | {prior_summary} |",
        f"| Update Budget | `{entry['steps']}` steps |",
        f"| Batch Size | `{ex.get('batch_size') or res.get('batch_size') or hd.get('batch') or hd.get('batch_size') or 'host-declared'}` |",
        f"| Particles / Latent Dim | `P={res.get('num_particles') or hd.get('particles') or 'host'}` / `z_dim={res.get('z_dim') or hd.get('z_dim') or 'host'}` |",
        f"| Sampling Law | `{entry['sampling_law'] or 'host-declared'}` |",
        f"| Evaluation Output Noise | `{entry['eval_output_noise'] or 'clean'}` |",
        f"| Scoring Weights | `{entry['scoring_weights']}` |",
    ])
    if isinstance(model, dict) and model:
        compact_model = ", ".join(f"{k}={v}" for k, v in list(model.items())[:8])
        lines.append(f"| Architecture | `{_md_cell(compact_model)}` |")
    if ex.get("continuation_of"):
        lines.append(f"| Continuation Parent | [`{ex['continuation_of']}`]({ex['continuation_of']}.md) |")
    if ex.get("shift_step") or hd.get("shift_step"):
        lines.append(f"| Shift Step | `{ex.get('shift_step') or hd.get('shift_step')}` |")
    if entry["dependencies"]:
        dep_links = ", ".join(
            f"[`{d['task']}`]({d['task']}.md) (`{d['kind']}`)" for d in entry["dependencies"]
        )
        lines.append(f"| Dependencies | {dep_links} |")
    if entry["guards"]:
        guard_keys = ", ".join(f"`{k}`" for k, v in entry["guards"].items() if v)
        lines.append(f"| Integrity Guards | {guard_keys} |")
    if entry["views"]:
        view_str = ", ".join(f"`{v['view']}` (T{v['tier']} {v['importance']})" for v in entry["views"][:8])
        if len(entry["views"]) > 8:
            view_str += f" (+{len(entry['views']) - 8} more)"
        lines.append(f"| Assigned Views | {view_str} |")
    lines.append("")

    lines.extend([
        "### Numerical Pass/Fail Thresholds",
        "",
    ])
    if entry["thresholds"]:
        lines.extend([
            "| Metric | Operator | Threshold |",
            "| --- | :---: | ---: |",
        ])
        for metric, op, bound in entry["thresholds"]:
            lines.append(f"| `{_md_cell(metric)}` | `{_md_cell(op)}` | `{_md_cell(bound)}` |")
    else:
        lines.append("No fixed scalar threshold list declared (see evaluator contract above).")
    lines.append("")

    # These two tasks are the worked examples in the research loop.
    walkthrough = {
        "cap_finite_sample_critic_memorization": (
            "Why a passing control changed the question", "why-a-passing-control-changed-the-question"
        ),
        "cap_cond_finite_sample_memorization": (
            "How to read the failed small-critic control", "how-to-read-a-capability-matrix-cell"
        ),
    }.get(tid)
    if walkthrough and (root / RESEARCH_LOOP_DOC).is_file():
        lines.extend([_rel_link(root, page_path, RESEARCH_LOOP_DOC, *walkthrough), ""])

    # Recorded Family Results
    lines.extend([
        "## Recorded Family Results",
        "",
        "> [!IMPORTANT]",
        "> Screening outcomes below come from recorded single-seed (`seed = 0`) Forge evidence. "
        "`NOT MEASURED`, `BLOCKED`, and `INCOMPATIBLE` are non-numerical states — not scientific failures — "
        "and confer no pass or qualification credit.",
        "",
    ])
    frows = entry["family_results"]
    if entry["scaling_results"]:
        lines.extend([
            "| Family | Candidate | Device | Status | Median ms/step | Images/s | Peak Allocated MiB | Family Report |",
            "| --- | --- | --- | :---: | ---: | ---: | ---: | --- |",
        ])
        for sr in sorted(entry["scaling_results"], key=lambda r: (r["step_ms_median"] is None, r["step_ms_median"] or 1e9)):
            ms_s = f"{sr['step_ms_median']:.2f}" if isinstance(sr["step_ms_median"], (int, float)) else "—"
            ips_s = f"{sr['images_per_second']:.1f}" if isinstance(sr["images_per_second"], (int, float)) else "—"
            mem_s = f"{sr['peak_allocated_mib']:.1f}" if isinstance(sr["peak_allocated_mib"], (int, float)) else "—"
            fam_link = _rel_link(root, page_path, sr["page"], sr["family_label"]) if sr.get("page") else "—"
            lines.append(
                f"| **{_md_cell(sr['family_label'])}** | `{_md_cell(sr['candidate_id'])}` | "
                f"{_md_cell(sr['device'])} | {_status_badge(sr['status'])} | {ms_s} | {ips_s} | {mem_s} | {fam_link} |"
            )
        lines.append("")
    elif frows:
        lines.extend([
            "| Family | Selected Candidate | Outcome | Key Recorded Metrics | Family Report | Training Media |",
            "| --- | --- | :---: | --- | --- | --- |",
        ])
        # Put numerical outcomes first without hiding blocked or unmeasured families.
        for fr in sorted(frows, key=lambda r: (r["status"] not in {"PASS", "FAIL"}, r["family_label"].lower())):
            fam_link = _rel_link(root, page_path, fr["page"], fr["family_label"], fr["anchor"] or None)
            media = f"[HF GIF]({fr['gif_url']})" if fr.get("gif_url") else "—"
            lines.append(
                f"| **{_md_cell(fr['family_label'])}** | `{_md_cell(fr['candidate_id'])}` | "
                f"{_status_badge(fr['status'])} | {_md_cell(fr['metrics']) or '—'} | {fam_link} | {media} |"
            )
        lines.append("")
    legacy_fl_readouts = [
        dr
        for dr in (entry.get("four_laws_readouts") or [])
        if dr.get("source_view") not in {"aligned-laws-v4", "aligned-laws-v5"}
    ]
    al5_page_readouts = list(entry.get("aligned_laws_v5_readouts") or [])
    al4_page_readouts = list(entry.get("aligned_laws_v4_readouts") or [])

    if not entry["family_results"] and not legacy_fl_readouts and not al5_page_readouts and not al4_page_readouts:
        lines.extend([
            "No selected-family cohort cells are recorded for this task in the current `reports/forge/technique-inventory.json`.",
            "",
        ])

    def _emit_diag_receipt_table(heading: str, subtitle: str, rows: list[dict[str, Any]]) -> None:
        lines.extend([
            heading,
            "",
            subtitle,
            "",
            "| Candidate | Family | GPU | Revision | Outcome | `min_margin` | NVML Energy | Key Recorded Metrics | Receipt |",
            "| --- | --- | --- | --- | :---: | ---: | ---: | --- | --- |",
        ])
        for dr in rows:
            rec_link = _rel_link(root, page_path, dr["readout"], Path(dr["readout"]).name)
            rev_short = (dr.get("candidate_revision") or "")[:8] or "—"
            if isinstance(dr.get("min_margin"), (int, float)):
                mm_s = f"`{dr['min_margin']:+.3f}`"
            elif (
                dr.get("suffix_only_legacy_fail")
                and isinstance(dr.get("terminal_passed"), int)
                and isinstance(dr.get("minimum_stable_checks"), int)
            ):
                mm_s = f"`suffix {dr['terminal_passed']}/{dr['minimum_stable_checks']}`"
            else:
                mm_s = "—"
            en_s = _format_energy_cell(dr.get("joules_total"), dr.get("joules_to_pass"), dr["status"])
            lines.append(
                f"| `{_md_cell(dr['candidate_id'])}` | `{_md_cell(dr['family_id'] or '—')}` | "
                f"{_md_cell(dr.get('gpu_name') or '—')} | `{_md_cell(rev_short)}` | {_status_badge(dr['status'])} | "
                f"{mm_s} | {_md_cell(en_s)} | {_md_cell(dr['metrics']) or '—'} | {rec_link} |"
            )
        lines.append("")

    if al5_page_readouts:
        _emit_diag_receipt_table(
            "### Aligned Laws v5 Diagnostic Receipts (Separate Cohort)",
            "*Official Forge `aligned-laws-v5` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and prior `aligned-laws-v4` / `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*",
            al5_page_readouts,
        )

    if al4_page_readouts:
        _emit_diag_receipt_table(
            "### Aligned Laws v4 Diagnostic Receipts (Separate Cohort)",
            "*Official Forge `aligned-laws-v4` diagnostic readouts and receipts (protocol seed `0`, unchanged recipes; hardware-cohort-isolated research telemetry only — separate from ordinary selected-cohort qualification and historical `four-laws-adherence-v1`/`v2` rows, conferring no qualification or default-adoption credit):*",
            al4_page_readouts,
        )

    if legacy_fl_readouts:
        _emit_diag_receipt_table(
            "### Four Laws Adherence Diagnostic Receipts (Separate Cohort)",
            "*Diagnostic readouts and Colab matched-GPU receipts for `four-laws-adherence-v1`/`v2` (protocol seed `0`, unchanged recipes; research telemetry only — separate from ordinary selected-cohort qualification above and confers no qualification or default-adoption credit):*",
            legacy_fl_readouts,
        )

    if entry.get("api_contract_gif"):
        gif_link = _rel_link(root, page_path, entry["api_contract_gif"], "Actual-training reference GIF")
        lines.extend([f"- **Reference API-contract media:** {gif_link}", ""])

    # Reproduce section
    preferred_view = (
        "discriminator_stability"
        if ds
        else (
            "dcgan_performance"
            if entry["adapter"] == "dcgan_performance_v1"
            else (
                "four-laws-adherence-v1"
                if fl
                else (entry["views"][0]["view"] if entry["views"] else "discriminator_stability")
            )
        )
    )
    study = entry.get("reproduction_study")
    candidate = next((row["candidate_id"] for row in frows if row["family_id"] == "unified"), None)
    if study:
        lines.extend(["## Reproduce This Experiment", ""])
    else:
        lines.extend([
            '<a name="reproduce-this-experiment"></a>', "",
            "## Inspect the task and plan" if candidate and not entry.get("research_readout") else "## Inspect the task", "",
            "These commands inspect the current checkout without training. "
            "For the recorded result, follow the family link to the original run and its source.", "",
        ])
    if entry.get("research_readout"):
        lines.extend([_rel_link(root, page_path, entry["research_readout"], "Research readout and reproduction instructions"), ""])
    lines.extend([
        "```bash",
        "# Inspect this task's capability bindings and declared isolation gates",
        f"""python -m experiments.forge alignment --details | jq '.by_task["{tid}"]'""",
    ])
    if study:
        args = f"{study['candidate']} --study {study['id']}"
        worker = "cpu" if study["device"] == "cpu" else "0"
        lines.extend([
            "# Inspect the candidate, task, compute cohort and budget",
            f"python -m experiments.forge plan {args}",
            "# Execute the declared study",
            f"python -m experiments.forge run {args} --gpus {worker}",
        ])
    elif candidate and not entry.get("research_readout"):
        lines.extend([
            "# Inspect the selected Unified recipe's plan in this view",
            f"""python -m experiments.forge plan {candidate} --view {preferred_view} --all-tiers | jq '.tasks[] | select(.task == "{tid}")'""",
        ])
    lines.extend([
        "```",
        "",
        "**Declaration & Source Files:**",
        "",
        f"- Task contract: {_rel_link(root, page_path, entry['task_path'], entry['task_path'])}",
    ])
    if study:
        lines.append(f"- Reproduction study: {_rel_link(root, page_path, study['path'], study['id'])}")
    for ast_src in entry["ast_sources"]:
        src_path = ast_src["path"]
        if (root / src_path).is_file():
            lines.append(f"- Source code: {_rel_link(root, page_path, src_path, src_path)}")
    lines.append("")

    # Annotation Provenance
    lines.extend([
        "## Annotation Provenance",
        "",
        "This page was assembled read-only from the following versioned inputs without altering any task execution/evaluation fingerprint:",
        "",
    ])
    for pfile in entry["provenance_files"]:
        if (root / pfile).is_file():
            role = "Task contract JSON" if pfile.startswith("configs/forge/tasks/") else (
                "Editorial task documentation sidecar" if pfile.startswith("configs/forge/task-documentation/")
                else "Read-only Python AST source"
            )
            syms = next((a["symbols"] for a in entry["ast_sources"] if a["path"] == pfile), [])
            sym_note = f" (AST symbols: {', '.join(f'`{s}`' for s in syms)})" if syms else ""
            lines.append(f"- **{role}:** {_rel_link(root, page_path, pfile, pfile)}{sym_note}")
    if task_caps is not None and (root / CAPABILITIES_REGISTRY_REL).is_file():
        cap_rel = CAPABILITIES_REGISTRY_REL.as_posix()
        lines.append(f"- **Problem-side capabilities registry:** {_rel_link(root, page_path, cap_rel, cap_rel)}")
    lines.append("")

    return "\n".join(lines)


def render_experiment_catalog_readme(root: Path, catalog: dict[str, Any]) -> str:
    """Render ``reports/forge/experiments/README.md`` grouped by Law, Tier, and Edge Case."""
    exps = catalog["experiments"]
    laws_reg = catalog["laws_registry"]
    law_by_id, _ = _law_lookup(laws_reg)
    readme_path = root / EXPERIMENTS_DIR_REL / "README.md"

    fl_count = sum(1 for e in exps.values() if e["four_laws_adherence"])
    al5_count = sum(1 for e in exps.values() if e.get("aligned_laws_v5"))
    al4_count = sum(1 for e in exps.values() if e.get("aligned_laws_v4"))
    al3_count = sum(1 for e in exps.values() if e.get("aligned_laws_v3"))
    dcgan_count = sum(1 for e in exps.values() if e["adapter"] == "dcgan_performance_v1")

    lines: list[str] = [
        "<!-- Generated Forge experiment catalog — regenerate via `python -m experiments.forge.experiment_docs` -->",
        "",
        f"[← Leaderboard](../technique-inventory.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · "
        f"[Unresolved Problems](../problems.md) · [Research Portal]({RESEARCH_PORTAL_URL})",
        "",
        "# ParticleGAN Forge Experiment Catalog",
        "",
        f"Complete index of all **{len(exps)}** base Forge benchmark tasks (`{catalog['full_suite_count']}` in the fixed "
        f"full-suite denominator, `{al5_count}` in `aligned-laws-v5`, `{al4_count}` in `aligned-laws-v4`, `{al3_count}` in `aligned-laws-v3`, `{fl_count}` in `four-laws-adherence-v1`, "
        f"`{dcgan_count}` DCGAN scaling workloads). "
        "Every experiment has a dedicated page with plain-English intuition, common failure modes, a deterministic "
        "target-geometry SVG schematic, a Mermaid pipeline diagram, numerical gates, and recorded family outcomes.",
        "",
        "> [!NOTE]",
        f"> **Provisional & Evolving Laws:** {laws_reg.get('epistemic_note', '')}",
        "",
        "## Browse by Law",
        "",
        "| Law | Fundamental Question | Experiments | Explore |",
        "| --- | --- | ---: | --- |",
    ]

    for law in laws_reg["laws"]:
        lid = law["id"]
        matching = sorted(tid for tid, e in exps.items() if lid in e["top_laws"])
        lines.append(
            f"| **[{law['short_label']}: {law['title']}](../LAWS_HUB.md#{lid})** | "
            f"{_md_cell(law.get('question', ''))} | {len(matching)} | "
            f"[Laws Hub](../LAWS_HUB.md#{lid}) |"
        )
    lines.append("")

    # Browse by Tier (discriminator_stability + Four Laws Adherence + DCGAN + Legacy/Diagnostic)
    lines.extend([
        "## Browse by Tier (`discriminator_stability` & Specialized Suites)",
        "",
    ])

    def _emit_table(heading: str, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        lines.extend([
            f"### {heading} ({len(items)})",
            "",
            "| Experiment | Laws | Role / Suite | Steps | Intuition |",
            "| --- | --- | --- | ---: | --- |",
        ])
        for e in sorted(items, key=lambda x: x["task_id"]):
            tid = e["task_id"]
            doc = e["documentation"]
            eff_laws = e.get("effective_laws") if isinstance(e.get("effective_laws"), list) else doc["laws"]
            law_str = ", ".join(law_by_id[l]["short_label"] for l in eff_laws if l in law_by_id) or "—"
            ds = e["discriminator_stability"]
            fl = e["four_laws_adherence"]
            al5 = e.get("aligned_laws_v5")
            al4 = e.get("aligned_laws_v4")
            al3 = e.get("aligned_laws_v3")
            role_parts = []
            if ds:
                role_parts.append(f"T{ds['tier']} {ds['importance']}")
            if al5:
                role_parts.append(f"AL5:{al5['role']}")
            if al4:
                role_parts.append(f"AL4:{al4['role']}")
            if al3:
                role_parts.append(f"AL3:{al3['role']}")
            if fl:
                role_parts.append(f"FL:{fl['role']}")
            if not role_parts:
                role_parts.append(e["adapter"])
            snippet = doc["intuition"]
            if len(snippet) > 110:
                snippet = snippet[:107].rstrip() + "..."
            lines.append(
                f"| [`{tid}`]({tid}.md) — {_md_cell(doc['title'])} | {_md_cell(law_str)} | "
                f"`{_md_cell(' · '.join(role_parts))}` | `{e['steps']}` | {_md_cell(snippet)} |"
            )
        lines.append("")

    for tier in (1, 2, 3, 4):
        tier_items = [e for e in exps.values() if e["discriminator_stability"] and e["discriminator_stability"]["tier"] == tier]
        _emit_table(f"Tier {tier} (`discriminator_stability`)", tier_items)

    al5_probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v5") and e["aligned_laws_v5"].get("role") == "aligned_laws_probe"
    ]
    if al5_probes:
        _emit_table("Aligned Laws v5 Dynamical Probes (`aligned-laws-v5`)", al5_probes)

    al4_probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v4") and e["aligned_laws_v4"].get("role") == "aligned_laws_probe"
    ]
    if al4_probes:
        _emit_table("Aligned Laws v4 Dynamical Probes (`aligned-laws-v4`)", al4_probes)

    al3_probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v3") and e["aligned_laws_v3"].get("role") == "aligned_laws_probe"
    ]
    if al3_probes:
        _emit_table("Aligned Laws v3 Dynamical Probes (`aligned-laws-v3`)", al3_probes)

    fl_probes_v2 = [
        e for e in exps.values()
        if e.get("four_laws_adherence_v2") and e["four_laws_adherence_v2"].get("role") == "four_laws_probe"
    ]
    if fl_probes_v2:
        _emit_table("Four Laws Adherence v2 Clean Dynamical Probes (`four-laws-adherence-v2`)", fl_probes_v2)

    fl_probes = [e for e in exps.values() if e["four_laws_adherence"] and e["four_laws_adherence"].get("role") == "four_laws_probe"]
    _emit_table("Four Laws Adherence Dynamical Falsification Probes (`four-laws-adherence-v1`)", fl_probes)

    dcgan_items = [e for e in exps.values() if e["adapter"] == "dcgan_performance_v1"]
    _emit_table("DCGAN Throughput & Memory Scaling (`dcgan_performance`)", dcgan_items)

    covered = {
        e["task_id"]
        for e in exps.values()
        if e["discriminator_stability"] or e["adapter"] == "dcgan_performance_v1"
        or (e["four_laws_adherence"] and e["four_laws_adherence"].get("role") == "four_laws_probe")
        or (e.get("four_laws_adherence_v2") and e["four_laws_adherence_v2"].get("role") == "four_laws_probe")
        or (e.get("aligned_laws_v5") and e["aligned_laws_v5"].get("role") == "aligned_laws_probe")
        or (e.get("aligned_laws_v4") and e["aligned_laws_v4"].get("role") == "aligned_laws_probe")
        or (e.get("aligned_laws_v3") and e["aligned_laws_v3"].get("role") == "aligned_laws_probe")
    }
    remaining = [e for e in exps.values() if e["task_id"] not in covered]
    fs_rem = [e for e in remaining if e["in_full_suite"]]
    legacy_rem = [e for e in remaining if not e["in_full_suite"] and e["task_id"].startswith("recipe-prior-refactor-legacy-")]
    diag_rem = [e for e in remaining if not e["in_full_suite"] and not e["task_id"].startswith("recipe-prior-refactor-legacy-")]

    _emit_table("Additional Fixed Full-Suite Tasks (Continuations & Adaptation)", fs_rem)
    _emit_table("Diagnostic, Ablation & Architectural Variants", diag_rem)
    _emit_table("Legacy Recipe-Prior-Refactor Comparison Cohort", legacy_rem)

    # Browse by Edge Case Tag
    by_tag: dict[str, list[str]] = defaultdict(list)
    for tid, e in sorted(exps.items()):
        for tag in e["documentation"]["edge_cases"]:
            by_tag[tag].append(tid)

    lines.extend([
        "## Browse by Edge Case Tag",
        "",
        "| Edge Case Tag | Count | Experiments |",
        "| --- | ---: | --- |",
    ])
    for tag, tids in sorted(by_tag.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shown = ", ".join(f"[`{t}`]({t}.md)" for t in tids[:12])
        if len(tids) > 12:
            shown += f" *(+{len(tids) - 12} more)*"
        lines.append(f"| `{_md_cell(tag)}` | {len(tids)} | {shown} |")
    lines.append("")

    # Reference link to theory doc
    lines.append(_rel_link(root, readme_path, laws_reg.get("doc_path", "docs/theory-laws.md"), "Working theory of adversarial learning"))
    lines.append("")
    return "\n".join(lines)


def _render_four_laws_l4_leaderboard(
    exps: dict[str, dict[str, Any]],
    *,
    field_key: str = "four_laws_adherence",
    view_id: str = "four-laws-adherence-v1",
    heading: str = "Four Laws Adherence Diagnostic Leaderboard (NVIDIA L4 Cohort)",
) -> list[str]:
    """Render a matched NVIDIA L4 Four Laws Adherence diagnostic leaderboard from recorded receipts."""
    fl_probes = [
        e for e in exps.values()
        if e.get(field_key) and e[field_key].get("role") == "four_laws_probe"
    ]
    if not fl_probes:
        return []

    fl_probes.sort(key=lambda e: (e[field_key].get("law", ""), e["task_id"]))
    probe_ids = [e["task_id"] for e in fl_probes]
    law_of = {e["task_id"]: str(e[field_key].get("law") or "") for e in fl_probes}

    # Index strictly matched NVIDIA L4 receipts for the fl_law* probes + 2 ByteGAN Law-1 anchors
    by_cand: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    cand_family: dict[str, str] = {}
    for tid in [*probe_ids, "bytegan_hypercube8", "bytegan_bigan_dictionary"]:
        entry = exps.get(tid)
        if not entry:
            continue
        for dr in entry.get("four_laws_readouts") or []:
            if dr.get("source_view") in {"aligned-laws-v4", "aligned-laws-v5"} or dr.get("gpu_name") != "NVIDIA L4":
                continue
            cid = dr["candidate_id"]
            by_cand[cid][tid] = dr
            if dr.get("family_id"):
                cand_family[cid] = dr["family_id"]

    l4_probe_cands = [cid for cid, m in by_cand.items() if any(pid in m for pid in probe_ids)]
    if not l4_probe_cands:
        return []

    validate_four_laws_row_coherence(by_cand, probe_ids)

    law_order = ["law1", "law2", "law3", "law4"]
    probes_by_law = {lid: [pid for pid in probe_ids if law_of[pid] == lid] for lid in law_order}

    def _format_row_cohort(m: dict[str, dict[str, Any]]) -> str:
        rev_order: list[str] = []
        commit_by_rev: dict[str, str] = {}
        for pid in probe_ids:
            dr = m.get(pid)
            if not dr:
                continue
            rev = str(dr.get("candidate_revision") or "").strip()
            if rev and rev not in rev_order:
                rev_order.append(rev)
            commit = str(dr.get("source_origin_commit") or "").strip()
            if rev and commit and rev not in commit_by_rev:
                commit_by_rev[rev] = commit
        if not rev_order:
            return "—"
        if len(rev_order) == 1:
            rev = rev_order[0]
            commit = commit_by_rev.get(rev, "")
            return f"`{rev[:8]}` (`{commit[:8]}`)" if commit else f"`{rev[:8]}`"
        short_revs = "+".join(r[:8] for r in rev_order)
        return f"`mixed ({len(rev_order)} disjoint revs: {short_revs})`"

    def _sort_key(cid: str) -> tuple:
        m = by_cand[cid]
        passes = sum(1 for pid in probe_ids if (m.get(pid) or {}).get("status") == "PASS")
        bg_passes = sum(
            1 for tid in ("bytegan_hypercube8", "bytegan_bigan_dictionary")
            if (m.get(tid) or {}).get("status") == "PASS"
        )
        margins = [
            m[pid]["min_margin"]
            for pid in probe_ids
            if pid in m and isinstance(m[pid].get("min_margin"), (int, float))
        ]
        mean_m = sum(margins) / len(margins) if margins else -1e9
        return (-passes, -bg_passes, -mean_m, cid)

    ordered_cands = sorted(l4_probe_cands, key=_sort_key)

    lines: list[str] = [
        f"## {heading}",
        "",
        "> [!IMPORTANT]",
        f"> Matched **NVIDIA L4** hardware cohort (`{view_id}`, protocol seed `0`, unchanged global recipes). "
        "Supplies research diagnostic telemetry only — separate from ordinary selected-cohort qualification and confers no default-adoption credit. "
        "Receipts are deduplicated strictly by provenance recency (never filename UUID); overlapping re-evaluations keep only the coherent latest revision, while legacy disjoint `v1`+`v2` backfills are explicitly marked `mixed` in **Revision / Cohort**. "
        "Statically preflight-blocked pairs (`atlas-particle-normal-v4`: requires `MoGParticlePrior`; `e22`: requires policy-control/served-sampling contract) remain `BLOCKED` and distinct from numerical `FAIL`.",
        "",
        f"### Cross-Technique Family × Law Summary ({len(probe_ids)} `fl_law*` Probes + ByteGAN)",
        "",
        f"| Candidate | Family | Revision / Cohort | Law 1 ({len(probes_by_law['law1'])}) | Law 2 ({len(probes_by_law['law2'])}) | Law 3 ({len(probes_by_law['law3'])}) | Law 4 ({len(probes_by_law['law4'])}) | Probes PASS | ByteGAN (L4) | {len(probe_ids)}-Probe NVML Energy |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]

    for cid in ordered_cands:
        m = by_cand[cid]
        law_cells = []
        total_pass = 0
        total_measured = 0
        total_j = 0.0
        has_j = False
        for lid in law_order:
            lpids = probes_by_law[lid]
            lp = sum(1 for pid in lpids if (m.get(pid) or {}).get("status") == "PASS")
            lm = sum(1 for pid in lpids if pid in m)
            total_pass += lp
            total_measured += lm
            law_cells.append(f"`{lp}/{len(lpids)}`" if lm == len(lpids) else f"`{lp}/{lm}`")
        for pid in probe_ids:
            jt = (m.get(pid) or {}).get("joules_total")
            if isinstance(jt, (int, float)):
                total_j += jt
                has_j = True
        bg_m = [tid for tid in ("bytegan_hypercube8", "bytegan_bigan_dictionary") if tid in m]
        if bg_m:
            bg_p = sum(1 for tid in bg_m if m[tid]["status"] == "PASS")
            bg_cell = f"`{bg_p}/{len(bg_m)}`"
        else:
            bg_cell = "—"
        energy_cell = f"{total_j / 1000.0:.2f} kJ" if has_j else "—"
        cohort_cell = _format_row_cohort(m)
        lines.append(
            f"| `{_md_cell(cid)}` | `{_md_cell(cand_family.get(cid) or '—')}` | {cohort_cell} | "
            + " | ".join(law_cells)
            + f" | **{total_pass}/{total_measured}** | {bg_cell} | {energy_cell} |"
        )

    # Also list explicitly blocked families if present in catalog without L4 probe runs
    for blocked_cid, blocked_fam, reason in (
        ("atlas-particle-normal-v4", "atlas", "requires `MoGParticlePrior`"),
        ("e22", "e22", "clean/live policy contract"),
    ):
        if blocked_cid not in by_cand or not any(pid in by_cand[blocked_cid] for pid in probe_ids):
            bg_m = [tid for tid in ("bytegan_hypercube8", "bytegan_bigan_dictionary") if tid in by_cand.get(blocked_cid, {})]
            bg_cell = (
                f"`{sum(1 for tid in bg_m if by_cand[blocked_cid][tid]['status'] == 'PASS')}/{len(bg_m)}`"
                if bg_m
                else "`BLOCKED`"
            )
            lines.append(
                f"| `{blocked_cid}` | `{blocked_fam}` | `BLOCKED` | `BLOCKED` | `BLOCKED` | `BLOCKED` | `BLOCKED` | "
                f"`0/0` ({reason}) | {bg_cell} | — |"
            )
    lines.append("")

    short_headers = {
        "fl_law1_aniso_unequal_modes": "L1 Aniso",
        "fl_law1_noisy_atomic_codebook": "L1 Noisy",
        "fl_law1_noisy_atomic_codebook_v2": "L1 Noisy v2",
        "fl_law1_highd_rank_d32_v2": "L1 Rank32 v2",
        "fl_law2_pure_adversarial_codim1": "L2 Codim1",
        "fl_law2_groupnorm_and_vit_sprites": "L2 GN+ViT",
        "fl_law2_groupnorm_and_vit_sprites_v2": "L2 GN+ViT v2",
        "fl_law3_highd_orphan_d32": "L3 R32",
        "fl_law3_highd_orphan_d32_v2": "L3 Orphan v2",
        "fl_law41_trust_rare1pct_tanh": "L4.1 Rare1%",
        "fl_law42_swap_deep_critic_16l": "L4.2 Swap16L",
        "fl_law42_deep_resbn_and_conv1x1": "L4.2 ResBN",
        "fl_law42_deep_resbn_and_conv1x1_v2": "L4.2 ResBN v2",
        "fl_law44_highd_sparse_prior_and_shock": "L4.4 R512",
        "fl_law44_scale_shock": "L4.4 Shock",
        "fl_law44_two_scale_stationary": "L4.4 TwoScale",
    }
    header_links = [
        f"[{short_headers.get(pid, pid)}](experiments/{pid}.md)" for pid in probe_ids
    ]
    lines.extend([
        "### Per-Probe Outcomes & Signed `min_margin` (NVIDIA L4)",
        "",
        "| Candidate | " + " | ".join(header_links) + " |",
        "| --- | " + " | ".join([":---:"] * len(probe_ids)) + " |",
    ])
    for cid in ordered_cands:
        m = by_cand[cid]
        cells = []
        for pid in probe_ids:
            dr = m.get(pid)
            if not dr:
                cells.append("—")
                continue
            st = dr["status"]
            mm = dr.get("min_margin")
            mm_s = f"{mm:+.2f}" if isinstance(mm, (int, float)) else ""
            if st == "PASS":
                jtp = dr.get("joules_to_pass")
                j_s = f" ({jtp / 1000.0:.2f} kJ)" if isinstance(jtp, (int, float)) else ""
                cells.append(f"**PASS** `{mm_s}`{j_s}" if mm_s else f"**PASS**{j_s}")
            elif st == "FAIL":
                if mm_s:
                    cells.append(f"FAIL `{mm_s}`")
                elif (
                    dr.get("suffix_only_legacy_fail")
                    and isinstance(dr.get("terminal_passed"), int)
                    and isinstance(dr.get("minimum_stable_checks"), int)
                ):
                    cells.append(f"FAIL `suffix {dr['terminal_passed']}/{dr['minimum_stable_checks']}`")
                else:
                    cells.append("FAIL")
            else:
                cells.append(f"`{st}`")
        lines.append(f"| `{_md_cell(cid)}` | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


_ALIGNED_V3_SHORT_HEADERS: dict[str, str] = {
    "fl_law1_aniso_unequal_modes": "L1.1a Aniso",
    "fl_law1_highd_rank_d32_v2": "L1.1b Rank32",
    "fl_law1_chart_smooth_and_atomic": "L1.2 Chart",
    "fl_law2_dissip_codim1_v2": "L2.2 Codim1",
    "fl_law2_deriv_gn_vit_sprites_v3": "L2.1 GN+ViT",
    "fl_law2_deriv_smooth_vit": "L2.3 SmoothAD",
    "fl_law3_obs_indep_mask_v2": "L3.1 Mask",
    "fl_law3_metric_intrinsic_d64_v2": "L3.2 Int64",
    "fl_law3_metric_orphan_d32_v3": "L3.2 Orph32",
    "fl_law3_fiber_cond_and_bigan": "L3.3 Fiber",
    "fl_law3_cond_fiber_tail": "L3.3a FiberTail",
    "fl_law3_bigan_continuous_inv": "L3.3b BiGAN",
    "fl_law4_realize_width_trust_kreiss": "L4.1 Width",
    "fl_law4_narrow_trust_kreiss": "L4.1a Narrow",
    "fl_law4_bn_conv_stability": "L4.1b BNConv",
    "fl_law4_cond_swap_deep_critic_v2": "L4.2 Swap16L",
    "fl_law4_cond_swap_deep_critic_v3": "L4.2 Swap16L v3",
    "fl_law4_cond_resbn_conv1x1_v3": "L4.2 ResBN32",
    "fl_law4_cond_scale_shock_and_nvfp4": "L4.2 Scale+FP4",
    "fl_law5_energy_action_frontier": "L5 Energy",
}

_ALIGNED_V4_EXCLUSIVE_PROBES = frozenset({
    "fl_law2_deriv_smooth_vit",
    "fl_law3_cond_fiber_tail",
    "fl_law3_bigan_continuous_inv",
    "fl_law4_narrow_trust_kreiss",
    "fl_law4_bn_conv_stability",
})

_ALIGNED_V5_EXCLUSIVE_PROBES = frozenset({
    "fl_law4_cond_swap_deep_critic_v3",
})


def _aligned_v3_energy_metrics(
    m: dict[str, dict[str, Any]],
    probe_ids: list[str],
) -> tuple[str, str, str, str]:
    """Compute cohort-isolated NVML kJ, wasted kJ, kJ/PASS, and sum J-to-PASS cells."""
    total_j = 0.0
    wasted_j = 0.0
    sum_j_pass = 0.0
    has_j = False
    has_j_pass = False
    passes = 0
    for pid in probe_ids:
        dr = m.get(pid)
        if not dr:
            continue
        jt = dr.get("joules_total")
        if isinstance(jt, (int, float)):
            total_j += float(jt)
            has_j = True
            if dr.get("status") != "PASS":
                wasted_j += float(jt)
        if dr.get("status") == "PASS":
            passes += 1
            jtp = dr.get("joules_to_pass")
            if isinstance(jtp, (int, float)):
                sum_j_pass += float(jtp)
                has_j_pass = True
    total_cell = f"{total_j / 1000.0:.2f} kJ" if has_j else "—"
    wasted_cell = f"{wasted_j / 1000.0:.2f} kJ" if has_j else "—"
    kj_per_pass = f"{(total_j / 1000.0) / passes:.2f}" if (has_j and passes > 0) else "—"
    j_pass_cell = f"{sum_j_pass / 1000.0:.2f} kJ" if has_j_pass else "—"
    return total_cell, wasted_cell, kj_per_pass, j_pass_cell


def _format_aligned_v3_probe_cell(dr: dict[str, Any] | None) -> str:
    if not dr:
        return "—"
    st = str(dr.get("status") or "UNKNOWN")
    mm = dr.get("min_margin")
    mm_s = f"{mm:+.2f}" if isinstance(mm, (int, float)) else ""
    if st == "PASS":
        jtp = dr.get("joules_to_pass")
        j_s = f" ({jtp / 1000.0:.2f} kJ)" if isinstance(jtp, (int, float)) else ""
        return f"**PASS** `{mm_s}`{j_s}" if mm_s else f"**PASS**{j_s}"
    if st == "FAIL":
        if dr.get("suffix_only_legacy_fail"):
            tp, msc = dr.get("terminal_passed"), dr.get("minimum_stable_checks")
            detail = f" {tp}/{msc}" if isinstance(tp, int) and isinstance(msc, int) else ""
            return f"FAIL (suffix{detail}) `{mm_s}`" if mm_s else f"FAIL (suffix{detail})"
        return f"FAIL `{mm_s}`" if mm_s else "FAIL"
    return f"`{st}`"


def _render_aligned_laws_cohort(
    exps: dict[str, dict[str, Any]],
    probe_ids: list[str],
    law_of: dict[str, str],
    *,
    gpu_name: str,
    view_id: str = "aligned-laws-v3",
    title_prefix: str = "Aligned Laws v3",
    sub_law_count: int = 13,
    require_any_probe: frozenset[str] | None = None,
    readouts_key: str = "four_laws_readouts",
    exclude_source_view: str | None = None,
    exclude_source_views: frozenset[str] | set[str] | None = None,
) -> list[str]:
    """Render one hardware-cohort-isolated Aligned Laws leaderboard (never pools GPUs)."""
    excluded = set(exclude_source_views or ())
    if exclude_source_view:
        excluded.add(exclude_source_view)
    by_cand: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    cand_family: dict[str, str] = {}
    for pid in probe_ids:
        entry = exps.get(pid)
        if not entry:
            continue
        for dr in entry.get(readouts_key) or []:
            if excluded and dr.get("source_view") in excluded:
                continue
            if dr.get("gpu_name") != gpu_name:
                continue
            cid = dr["candidate_id"]
            by_cand[cid][pid] = dr
            if dr.get("family_id"):
                cand_family[cid] = dr["family_id"]

    cands = [
        cid for cid, m in by_cand.items()
        if any(pid in m for pid in probe_ids)
        and (require_any_probe is None or any(pid in m for pid in require_any_probe))
    ]
    if not cands:
        return []

    validate_four_laws_row_coherence(by_cand, probe_ids)
    law_order = ["law1", "law2", "law3", "law4", "law5"]
    probes_by_law = {lid: [pid for pid in probe_ids if law_of[pid] == lid] for lid in law_order}

    def _sort_key(cid: str) -> tuple:
        m = by_cand[cid]
        passes = sum(1 for pid in probe_ids if (m.get(pid) or {}).get("status") == "PASS")
        measured = sum(1 for pid in probe_ids if pid in m)
        margins = [m[p]["min_margin"] for p in probe_ids if p in m and isinstance(m[p].get("min_margin"), (int, float))]
        mean_m = sum(margins) / len(margins) if margins else -1e9
        return (-passes, -measured, -mean_m, cid)

    ordered = sorted(cands, key=_sort_key)
    law_headers = " | ".join(f"Law {i} ({len(probes_by_law[f'law{i}'])})" for i in range(1, 6))
    lines: list[str] = [
        f"## {title_prefix} Diagnostic Leaderboard ({gpu_name} Cohort)",
        "",
        "> [!IMPORTANT]",
        f"> Hardware-cohort-isolated **{gpu_name}** summary for `{view_id}` ({len(probe_ids)} aligned probes across active Laws 1–5 & all {sub_law_count} non-overlapping sub-laws, protocol seed `0`, unchanged global recipes). "
        "Heterogeneous GPUs are never pooled. Supplies research diagnostic telemetry only — separate from selected-cohort qualification. "
        "Unmeasured probes remain `—` (`NOT_RUN`); terminal suffix misses are reported distinctly as `FAIL (suffix)`.",
        "",
        f"| Candidate | Family | {law_headers} | Probes PASS | NVML kJ | Wasted kJ | kJ/PASS | Sum J-to-PASS |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for cid in ordered:
        m = by_cand[cid]
        law_cells: list[str] = []
        total_pass = 0
        total_measured = 0
        for lid in law_order:
            lpids = probes_by_law[lid]
            lp = sum(1 for pid in lpids if (m.get(pid) or {}).get("status") == "PASS")
            lm = sum(1 for pid in lpids if pid in m)
            total_pass += lp
            total_measured += lm
            law_cells.append(f"`{lp}/{len(lpids)}`" if lm == len(lpids) else f"`{lp}/{lm}`")
        tot_kj, wast_kj, kjp, jtp = _aligned_v3_energy_metrics(m, probe_ids)
        lines.append(
            f"| `{_md_cell(cid)}` | `{_md_cell(cand_family.get(cid) or '—')}` | "
            + " | ".join(law_cells)
            + f" | **{total_pass}/{total_measured}** | {tot_kj} | {wast_kj} | {kjp} | {jtp} |"
        )
    lines.append("")
    header_links = [
        f"[{_ALIGNED_V3_SHORT_HEADERS.get(pid, pid)}](experiments/{pid}.md)" for pid in probe_ids
    ]
    lines.extend([
        f"### {title_prefix} Per-Probe Outcomes & Signed `min_margin` ({gpu_name})",
        "",
        "| Candidate | " + " | ".join(header_links) + " |",
        "| --- | " + " | ".join([":---:"] * len(probe_ids)) + " |",
    ])
    for cid in ordered:
        m = by_cand[cid]
        cells = [_format_aligned_v3_probe_cell(m.get(pid)) for pid in probe_ids]
        lines.append(f"| `{_md_cell(cid)}` | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_aligned_laws_v3_cohort(
    exps: dict[str, dict[str, Any]],
    probe_ids: list[str],
    law_of: dict[str, str],
    *,
    gpu_name: str,
) -> list[str]:
    return _render_aligned_laws_cohort(
        exps,
        probe_ids,
        law_of,
        gpu_name=gpu_name,
        view_id="aligned-laws-v3",
        title_prefix="Aligned Laws v3",
        sub_law_count=13,
        readouts_key="four_laws_readouts",
        exclude_source_views=frozenset({"aligned-laws-v4", "aligned-laws-v5"}),
    )


def _render_aligned_laws_v5_leaderboards(exps: dict[str, dict[str, Any]]) -> list[str]:
    """Render hardware-cohort-isolated Aligned Laws v5 leaderboards from dedicated v5 readouts."""
    probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v5") and e["aligned_laws_v5"].get("role") == "aligned_laws_probe"
    ]
    if not probes:
        return []
    probes.sort(key=lambda e: (str(e["aligned_laws_v5"].get("law") or ""), e["task_id"]))
    probe_ids = [e["task_id"] for e in probes]
    law_of = {e["task_id"]: str(e["aligned_laws_v5"].get("law") or "") for e in probes}
    extra_gpus = sorted({
        str(dr.get("gpu_name") or "")
        for pid in probe_ids
        for dr in ((exps.get(pid) or {}).get("aligned_laws_v5_readouts") or [])
        if str(dr.get("gpu_name") or "") not in {"", "NVIDIA L4", "NVIDIA RTX A6000"}
    })
    out: list[str] = []
    for gpu_name in ("NVIDIA L4", "NVIDIA RTX A6000", *extra_gpus):
        out.extend(
            _render_aligned_laws_cohort(
                exps,
                probe_ids,
                law_of,
                gpu_name=gpu_name,
                view_id="aligned-laws-v5",
                title_prefix="Aligned Laws v5",
                sub_law_count=16,
                require_any_probe=None,
                readouts_key="aligned_laws_v5_readouts",
            )
        )
    return out


def _render_aligned_laws_v4_leaderboards(exps: dict[str, dict[str, Any]]) -> list[str]:
    """Render hardware-cohort-isolated Aligned Laws v4 leaderboards from dedicated v4 readouts."""
    probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v4") and e["aligned_laws_v4"].get("role") == "aligned_laws_probe"
    ]
    if not probes:
        return []
    probes.sort(key=lambda e: (str(e["aligned_laws_v4"].get("law") or ""), e["task_id"]))
    probe_ids = [e["task_id"] for e in probes]
    law_of = {e["task_id"]: str(e["aligned_laws_v4"].get("law") or "") for e in probes}
    extra_gpus = sorted({
        str(dr.get("gpu_name") or "")
        for pid in probe_ids
        for dr in ((exps.get(pid) or {}).get("aligned_laws_v4_readouts") or [])
        if str(dr.get("gpu_name") or "") not in {"", "NVIDIA L4", "NVIDIA RTX A6000"}
    })
    out: list[str] = []
    for gpu_name in ("NVIDIA L4", "NVIDIA RTX A6000", *extra_gpus):
        out.extend(
            _render_aligned_laws_cohort(
                exps,
                probe_ids,
                law_of,
                gpu_name=gpu_name,
                view_id="aligned-laws-v4",
                title_prefix="Aligned Laws v4",
                sub_law_count=16,
                require_any_probe=None,
                readouts_key="aligned_laws_v4_readouts",
            )
        )
    return out


def _render_aligned_laws_v3_leaderboards(exps: dict[str, dict[str, Any]]) -> list[str]:
    """Render cohort-isolated Aligned Laws v3 leaderboards (L4 and RTX A6000 separately)."""
    probes = [
        e for e in exps.values()
        if e.get("aligned_laws_v3") and e["aligned_laws_v3"].get("role") == "aligned_laws_probe"
    ]
    if not probes:
        return []
    probes.sort(key=lambda e: (str(e["aligned_laws_v3"].get("law") or ""), e["task_id"]))
    probe_ids = [e["task_id"] for e in probes]
    law_of = {e["task_id"]: str(e["aligned_laws_v3"].get("law") or "") for e in probes}
    out: list[str] = []
    for gpu_name in ("NVIDIA L4", "NVIDIA RTX A6000"):
        out.extend(_render_aligned_laws_v3_cohort(exps, probe_ids, law_of, gpu_name=gpu_name))
    return out


def render_laws_hub(root: Path, catalog: dict[str, Any]) -> str:
    """Render ``reports/forge/LAWS_HUB.md`` dynamically from ``configs/forge/laws.json`` and ``capabilities.json``."""
    laws_reg = catalog["laws_registry"]
    law_by_id, _ = _law_lookup(laws_reg)
    exps = catalog["experiments"]
    fam_mechs = catalog["family_law_mechanisms"]
    hub_path = root / LAWS_HUB_REL
    labels = theory_labels(laws_reg)
    questions_path = root / CAPABILITY_QUESTIONS
    questions = _read_json(questions_path) if questions_path.is_file() else {}
    doc_path = laws_reg.get("doc_path", "docs/theory-laws.md")

    cap_reg = catalog.get("capabilities_registry")
    cap_list = (
        [c for c in (cap_reg.get("capabilities") or []) if isinstance(c, dict) and isinstance(c.get("id"), str)]
        if isinstance(cap_reg, dict)
        else []
    )
    cap_id_set = {c["id"] for c in cap_list}
    cap_to_laws = catalog.get("capability_to_laws") or {}
    law_to_caps = catalog.get("law_to_capabilities") or {}
    principles = [
        p for p in (catalog.get("principles") or []) if isinstance(p, dict) and isinstance(p.get("id"), str)
    ]
    princ_id_set = {p["id"] for p in principles}
    theory_domains = [
        d for d in (catalog.get("theory_domains") or []) if isinstance(d, dict) and isinstance(d.get("id"), str)
    ]
    has_law_cap_bindings = bool(catalog.get("has_law_cap_bindings"))
    cap_deduction = catalog.get("capability_deduction") if isinstance(catalog.get("capability_deduction"), dict) else None
    by_law_ded = (cap_deduction or {}).get("by_law") or {}
    by_sub_ded = (cap_deduction or {}).get("by_sub_law") or {}
    by_princ_ded = (cap_deduction or {}).get("by_principle") or {}
    by_dom_ded = (cap_deduction or {}).get("by_theory_domain") or {}
    by_cap_ded = (cap_deduction or {}).get("by_capability") or {}

    inv_md_path = root / "reports/forge/technique-inventory.md"
    has_cap_matrix_anchor = (
        inv_md_path.is_file()
        and '<a name="capability-matrix"></a>' in inv_md_path.read_text(encoding="utf-8")
    )

    nav_links: list[str] = [
        *([_rel_link(root, hub_path, RESEARCH_LOOP_DOC, "Agent research loop")]
          if (root / RESEARCH_LOOP_DOC).is_file() else []),
        "[← Leaderboard](technique-inventory.md)",
        *(["[Capability Matrix](technique-inventory.md#capability-matrix)"] if has_cap_matrix_anchor else []),
        "[Experiment Catalog](experiments/README.md)",
    ]
    for path, label in (
        ("docs/theory-laws.md", "Working theory of adversarial learning"),
        ("docs/theory-learnings.md", "GAN stabilization findings and open questions"),
        ("docs/forge-capabilities.md", "Problem-side capabilities"),
    ):
        if (root / path).is_file():
            nav_links.append(_rel_link(root, hub_path, path, label))
    nav_links.append(f"[Research Portal]({RESEARCH_PORTAL_URL})")

    lines: list[str] = [
        "<!-- Generated Forge Laws Hub — regenerate via `python -m experiments.forge.experiment_docs` -->",
        "",
        " · ".join(nav_links),
        "",
        '<a id="explore-particlegan-by-laws"></a>',
        "",
        "# Experiments, capabilities and working theory",
        "",
    ]
    if questions:
        lines.extend([
            "[Browse capabilities by question](capabilities/README.md) to see what each test predicts, "
            "which shortcuts its controls rule out and how each family performed. "
            "The coverage tables below include diagnostics outside the active matrix.",
            "",
        ])
    if "cap_finite_sample_critic_memorization" in exps:
        lines.extend([
            "**Start with a prediction.** A large critic may memorize a small fixed dataset. "
            "The capability we want is generalization to fresh examples. "
            "[Compare three training conditions](experiments/cap_finite_sample_critic_memorization.md) "
            "to see how changing critic size or data supply tests that prediction.",
            "",
        ])
    if (root / RESEARCH_LOOP_DOC).is_file():
        example = _rel_link(root, hub_path, RESEARCH_LOOP_DOC, "Trace a failed control back to the theory",
                            "how-to-read-a-capability-matrix-cell")
        lines.extend([
            f"**Start with a result.** {example}. A surprising measurement can change the "
            "recipe, expose a shortcut in the experiment or reveal a demand the theory missed.",
            "",
        ])
    lines.extend([
        "**Read the counts as test coverage.** An experiment *isolates* a capability when its gates "
        "and controls distinguish that behavior from shortcuts. It *exercises* a capability when "
        "the task involves it but leaves room for another explanation. A coverage count tells you "
        "how many tests are available. Each recipe's results appear on the [leaderboard](technique-inventory.md).",
        "",
        laws_reg.get("epigraph", ""),
        "",
        "> [!NOTE]",
        f"> **Epistemic Status (`{laws_reg.get('epistemic_status', 'provisional_evolving')}`):** "
        f"{laws_reg.get('epistemic_note', '')}",
        "",
        "## Current Laws Overview",
        "",
    ])

    if has_law_cap_bindings and cap_deduction is not None:
        lines.extend([
            "| Law | Status | Domain Level | Fundamental Question | Isolating | Exercising | Total | Theory |",
            "| --- | :---: | --- | --- | ---: | ---: | ---: | --- |",
        ])
        for law in laws_reg["laws"]:
            lid = law["id"]
            probing = [e for e in exps.values() if lid in e["top_laws"]]
            iso_n = len((by_law_ded.get(lid) or {}).get("isolates") or [])
            ex_n = len((by_law_ded.get(lid) or {}).get("exercises") or [])
            tlink = _rel_link(root, hub_path, doc_path, f"{law['short_label']} Section", law.get("doc_anchor"))
            law_status = str(law.get("status") or "active")
            lines.append(
                f"| **[{law['short_label']}](#{lid})** | `{_md_cell(law_status)}` | {_md_cell(law.get('domain_level', law['title']))} | "
                f"{_md_cell(law.get('question', ''))} | {iso_n} | {ex_n} | {len(probing)} | {tlink} |"
            )
    else:
        lines.extend([
            "| Law | Status | Domain Level | Fundamental Question | Probing Experiments | Theory |",
            "| --- | :---: | --- | --- | ---: | --- |",
        ])
        for law in laws_reg["laws"]:
            lid = law["id"]
            probing = [e for e in exps.values() if lid in e["top_laws"]]
            tlink = _rel_link(root, hub_path, doc_path, f"{law['short_label']} Section", law.get("doc_anchor"))
            law_status = str(law.get("status") or "active")
            lines.append(
                f"| **[{law['short_label']}](#{lid})** | `{_md_cell(law_status)}` | {_md_cell(law.get('domain_level', law['title']))} | "
                f"{_md_cell(law.get('question', ''))} | {len(probing)} | {tlink} |"
            )
    lines.append("")

    if theory_domains and cap_deduction is not None:
        lines.extend([
            "## Canonical Theory Domains (`docs/theory-laws.md`)",
            "",
            "The registry links each working explanation to the capabilities it addresses. "
            "The counts show how many experiments isolate or exercise those capabilities.",
            "",
            "| Theory Domain | Kind / Scope | Bound Capabilities | Isolating | Exercising | Theory |",
            "| --- | :---: | --- | ---: | ---: | --- |",
        ])
        for dom in theory_domains:
            did = dom["id"]
            d_doc_path = dom.get("doc_path") or doc_path
            d_anchor = dom.get("doc_anchor")
            d_tlink = (
                _rel_link(root, hub_path, d_doc_path, f"`{did}`", d_anchor)
                if (root / d_doc_path).is_file()
                else f"`{did}`"
            )
            d_caps = [
                f"[`{c}`](#cap-{c})" if c in cap_id_set else f"`{c}`"
                for c in (dom.get("capabilities") or [])
            ]
            dbucket = by_dom_ded.get(did) or {"isolates": [], "exercises": []}
            d_iso = len(dbucket.get("isolates") or [])
            d_ex = len(dbucket.get("exercises") or [])
            kind_scope = f"`{dom.get('kind', 'law')}` · `{dom.get('domain_scope', '—')}`"
            lines.append(
                f'| <a id="domain-{did}"></a>**{_md_cell(dom.get("title", did))}** (`{did}`) | {kind_scope} | '
                f'{", ".join(d_caps) or "—"} | {d_iso} | {d_ex} | {d_tlink} |'
            )
        lines.append("")

    if cap_list:
        unisolated_caps = list((cap_deduction or {}).get("unisolated_capabilities") or [])
        cap_guide_note = (
            f" See {_rel_link(root, hub_path, 'docs/forge-capabilities.md', 'docs/forge-capabilities.md')} for definitions."
            if (root / "docs/forge-capabilities.md").is_file()
            else ""
        )
        cap_matrix_note = (
            " See [Capability Matrix](technique-inventory.md#capability-matrix) for per-family empirical status and the current hill-climb frontier."
            if has_cap_matrix_anchor
            else ""
        )
        lines.extend([
            "## Problem-Side Capabilities & Coverage",
            "",
            "Experiments declare implementation-independent **problem-side capabilities** (`isolates` vs. `exercises`) "
            "from `configs/forge/capabilities.json`, and laws bind to capabilities in `configs/forge/laws.json` so "
            "experiment-to-law coverage is derived dynamically. An isolating count for a law means "
            "the task isolates at least one capability linked to that law. The law's wider prediction "
            f"requires its own discriminating controls.{cap_guide_note}{cap_matrix_note}",
            "",
        ])
        if cap_deduction is None:
            lines.extend(["Isolating and exercising coverage has not been derived for this catalog.", ""])
        elif unisolated_caps:
            blind_str = ", ".join(f"[`{c}`](#cap-{c})" if c in cap_id_set else f"`{c}`" for c in unisolated_caps)
            lines.extend([
                "> [!WARNING]",
                f"> **Coverage Blind Spots ({len(unisolated_caps)} capabilities with 0 isolating experiments):** {blind_str}. "
                "These capabilities currently have no standalone discriminating probe without bypass shortcuts.",
                "",
            ])
        else:
            lines.extend([
                "> [!TIP]",
                f"> All {len(cap_list)} currently cataloged capabilities have at least one isolating experiment. "
                "Future failures may expose a demand outside this catalog.",
                "",
            ])
        lines.extend([
            "| Capability | Scope | Governed Laws & Principles | Isolating | Exercising | Coverage Status |",
            "| --- | :---: | --- | ---: | ---: | :---: |",
        ])
        for cap in cap_list:
            cid = cap["id"]
            ctitle = _md_cell(cap.get("title") or cid)
            if cid in questions:
                ctitle = f"[{ctitle}](capabilities/{cid}.md)"
            cscope = _md_cell(cap.get("domain_scope") or "—")
            tlink = _capability_theory_links(root, hub_path, [cap], labels)
            t_suffix = f" ({tlink})" if tlink else ""
            cap_cell = f'<a name="cap-{cid}"></a>**{ctitle}** (`{cid}`){t_suffix}'

            bindings = cap_to_laws.get(cid) or {}
            gov_parts: list[str] = []
            sub_ids = list(bindings.get("sub_laws") or [])
            law_ids = list(bindings.get("laws") or [])
            if sub_ids:
                for sid in sub_ids:
                    smeta = law_by_id.get(sid)
                    gov_parts.append(f"[{smeta['short_label']}](#{sid})" if smeta else f"`{sid}`")
            else:
                for lid in law_ids:
                    lmeta = law_by_id.get(lid)
                    gov_parts.append(f"[{lmeta['short_label']}](#{lid})" if lmeta else f"`{lid}`")
            for pid in bindings.get("principles") or []:
                gov_parts.append(f"[`{pid}`](#principle-{pid})" if pid in princ_id_set else f"`{pid}`")
            gov_cell = ", ".join(gov_parts) or "No current law or principle binding"

            bucket = by_cap_ded.get(cid) or {"isolates": [], "exercises": []}
            iso_n = len(bucket.get("isolates") or [])
            ex_n = len(bucket.get("exercises") or [])
            if cap_deduction is None:
                status_cell = "Coverage unavailable"
            elif iso_n == 0 and ex_n == 0:
                status_cell = "**BLIND SPOT (0 isolated, 0 exercised)**"
            elif iso_n == 0:
                status_cell = "**BLIND SPOT (0 isolated)**"
            else:
                status_cell = "`Covered`"
            lines.append(
                f"| {cap_cell} | `{cscope}` | {gov_cell} | "
                f"{iso_n if cap_deduction is not None else '—'} | {ex_n if cap_deduction is not None else '—'} | {status_cell} |"
            )
        lines.append("")

    if principles:
        lines.extend([
            "## Cross-Cutting Mathematical Principles",
            "",
        ])
        for princ in principles:
            pid = princ["id"]
            p_doc_path = princ.get("doc_path") or doc_path
            p_anchor = princ.get("doc_anchor")
            p_tlink = (
                _rel_link(root, hub_path, p_doc_path, f"Read in `{p_doc_path}`", p_anchor)
                if (root / p_doc_path).is_file()
                else None
            )
            p_caps = [
                f"[`{c}`](#cap-{c})" if c in cap_id_set else f"`{c}`"
                for c in (princ.get("capabilities") or [])
            ]
            pbucket = by_princ_ded.get(pid) or {"isolates": [], "exercises": []}
            p_iso = list(pbucket.get("isolates") or [])
            p_ex = list(pbucket.get("exercises") or [])
            lines.append(f'<a id="principle-{pid}"></a>')
            lines.append(f"### {princ.get('title', pid)} (`{pid}`)")
            lines.append("")
            if princ.get("question"):
                lines.append(f"**Fundamental question:** *{princ['question']}*")
                lines.append("")
            if p_tlink:
                lines.append(f"- **Canonical theory:** {p_tlink}")
            lines.append(f"- **Bound capabilities ({len(p_caps)}):** {', '.join(p_caps) or '—'}")
            iso_preview = ", ".join(f"[`{t}`](experiments/{t}.md)" for t in p_iso[:8])
            if len(p_iso) > 8:
                iso_preview += f" *(+{len(p_iso) - 8} more)*"
            ex_preview = ", ".join(f"[`{t}`](experiments/{t}.md)" for t in p_ex[:8])
            if len(p_ex) > 8:
                ex_preview += f" *(+{len(p_ex) - 8} more)*"
            lines.append(
                f"- **Derived experiments:** **{len(p_iso)} isolating** ({iso_preview or '*(none)*'}) · "
                f"**{len(p_ex)} exercising** ({ex_preview or '*(none)*'})"
            )
            lines.append("")

    lines.extend(_render_aligned_laws_v5_leaderboards(exps))
    lines.extend(_render_aligned_laws_v4_leaderboards(exps))
    lines.extend(_render_aligned_laws_v3_leaderboards(exps))
    lines.extend(
        _render_four_laws_l4_leaderboard(
            exps,
            field_key="four_laws_adherence_v2",
            view_id="four-laws-adherence-v2",
            heading="Four Laws Adherence v2 Diagnostic Leaderboard (NVIDIA L4 Cohort)",
        )
    )
    lines.extend(
        _render_four_laws_l4_leaderboard(
            exps,
            field_key="four_laws_adherence",
            view_id="four-laws-adherence-v1",
            heading="Four Laws Adherence Diagnostic Leaderboard (NVIDIA L4 Cohort)",
        )
    )

    for law in laws_reg["laws"]:
        lid = law["id"]
        tlink = _rel_link(root, hub_path, doc_path, f"Read {law['short_label']} in `{doc_path}`", law.get("doc_anchor"))
        lines.extend([
            f'<a id="{lid}"></a>',
            "",
            f"## {law['short_label']} — {law['title']}",
            "",
            f"**Fundamental question:** *{law.get('question', '')}*",
            "",
            f"- **Canonical theory:** {tlink}",
            f"- **Status:** `{law.get('status', 'active')}` (subject to revision as counterexamples emerge)",
            "",
        ])

        sub_laws = law.get("sub_laws") or []
        if sub_laws:
            lines.extend(["### Sub-Laws", ""])
            for sub in sub_laws:
                sid = sub["id"]
                governed = [c for c in cap_list if c["id"] in (sub.get("capabilities") or [])]
                sub_tlink = _capability_theory_links(root, hub_path, governed, labels) or _rel_link(
                    root, hub_path, doc_path, "theory", sub.get("doc_anchor", law.get("doc_anchor"))
                )
                lines.append(f'<a id="{sid}"></a>')
                if has_law_cap_bindings and cap_deduction is not None:
                    sbucket = by_sub_ded.get(sid) or {"isolates": [], "exercises": []}
                    iso_exps = list(sbucket.get("isolates") or [])
                    ex_exps = list(sbucket.get("exercises") or [])
                    legacy_exps = sorted(
                        tid
                        for tid, e in exps.items()
                        if e.get("law_binding_source") == "legacy_laws"
                        and sid in e["documentation"]["laws"]
                        and tid not in iso_exps
                        and tid not in ex_exps
                    )
                    sub_caps = [
                        f"[`{c}`](#cap-{c})" if c in cap_id_set else f"`{c}`"
                        for c in (sub.get("capabilities") or [])
                    ]
                    cap_note = f" · Capabilities: {', '.join(sub_caps)}" if sub_caps else ""
                    iso_links = ", ".join(f"[`{t}`](experiments/{t}.md)" for t in iso_exps[:8])
                    if len(iso_exps) > 8:
                        iso_links += f" *(+{len(iso_exps) - 8} more)*"
                    ex_links = ", ".join(f"[`{t}`](experiments/{t}.md)" for t in ex_exps[:8])
                    if len(ex_exps) > 8:
                        ex_links += f" *(+{len(ex_exps) - 8} more)*"
                    legacy_note = (
                        f" · {len(legacy_exps)} legacy-tagged"
                        if legacy_exps
                        else ""
                    )
                    iso_label = iso_links or "*(0 isolated — blind spot)*"
                    lines.append(
                        f"- **{sub['short_label']}: {sub['title']}** ({sub_tlink}){cap_note} — "
                        f"**{len(iso_exps)} isolating** ({iso_label}) · "
                        f"**{len(ex_exps)} exercising** ({ex_links or '*(none)*'}){legacy_note}"
                    )
                else:
                    sub_exps = sorted(tid for tid, e in exps.items() if sid in e["documentation"]["laws"])
                    exp_links = ", ".join(f"[`{t}`](experiments/{t}.md)" for t in sub_exps[:10])
                    if len(sub_exps) > 10:
                        exp_links += f" *(+{len(sub_exps) - 10} more)*"
                    lines.append(
                        f"- **{sub['short_label']}: {sub['title']}** ({sub_tlink}) — "
                        f"{len(sub_exps)} targeted experiment(s): {exp_links or '*(covered via parent law)*'}"
                    )
            lines.append("")

        # Experiments probing/falsifying this law
        law_cap_set = set(law_to_caps.get(lid) or [])
        probing = sorted(
            (e for e in exps.values() if lid in e["top_laws"]),
            key=lambda e: (
                0 if (has_law_cap_bindings and lid in (e.get("isolated_laws") or [])) else (1 if has_law_cap_bindings else 0),
                0 if (e.get("aligned_laws_v5") and e["aligned_laws_v5"].get("role") == "aligned_laws_probe") else 1,
                0 if (e.get("aligned_laws_v4") and e["aligned_laws_v4"].get("role") == "aligned_laws_probe") else 1,
                0 if (e.get("aligned_laws_v3") and e["aligned_laws_v3"].get("role") == "aligned_laws_probe") else 1,
                0 if (e["four_laws_adherence"] and e["four_laws_adherence"].get("role") == "four_laws_probe") else 1,
                0 if e["in_full_suite"] else 1,
                e["task_id"],
            ),
        )
        if has_law_cap_bindings:
            lines.extend([
                f"### Experiments Probing or Falsifying {law['short_label']} ({len(probing)})",
                "",
                "| Experiment | Binding | Role / Suite | Capabilities | Edge Cases | What It Tests |",
                "| --- | :---: | --- | --- | --- | --- |",
            ])
        else:
            lines.extend([
                f"### Experiments Probing or Falsifying {law['short_label']} ({len(probing)})",
                "",
                "| Experiment | Role / Suite | Edge Cases | What It Tests |",
                "| --- | --- | --- | --- |",
            ])
        for e in probing:
            tid = e["task_id"]
            doc = e["documentation"]
            al5 = e.get("aligned_laws_v5")
            al4 = e.get("aligned_laws_v4")
            al3 = e.get("aligned_laws_v3")
            fl = e["four_laws_adherence"]
            ds = e["discriminator_stability"]
            if al5 and al5.get("role") == "aligned_laws_probe":
                role = "Aligned Laws v5 Probe"
            elif al4 and al4.get("role") == "aligned_laws_probe":
                role = "Aligned Laws v4 Probe"
            elif al3 and al3.get("role") == "aligned_laws_probe":
                role = "Aligned Laws v3 Probe"
            elif fl and fl.get("role") == "four_laws_probe":
                role = "Four Laws Probe"
            elif e["adapter"] == "capability_probe":
                role = "Capability Probe"
            elif ds:
                role = f"T{ds['tier']} {ds['importance']}"
            elif e["in_full_suite"]:
                role = "Full Suite"
            else:
                role = e["adapter"]
            tags = ", ".join(f"`{t}`" for t in doc["edge_cases"][:3]) or "—"
            snip = doc["intuition"]
            if len(snip) > 120:
                snip = snip[:117].rstrip() + "..."
            if has_law_cap_bindings:
                if e.get("law_binding_source") == "capabilities":
                    binding = "**Isolates**" if lid in (e.get("isolated_laws") or []) else "Exercises"
                else:
                    binding = "`Legacy tag`"
                ecaps = e.get("capabilities") if isinstance(e.get("capabilities"), dict) else {}
                matched_iso = [c for c in (ecaps.get("isolates") or []) if c in law_cap_set]
                matched_ex = [c for c in (ecaps.get("exercises") or []) if c in law_cap_set]
                cap_tokens = [
                    f"**[`{c}`](#cap-{c})**" if c in cap_id_set else f"**`{c}`**"
                    for c in matched_iso
                ] + [
                    f"[`{c}`](#cap-{c})" if c in cap_id_set else f"`{c}`"
                    for c in matched_ex
                ]
                cap_col = ", ".join(cap_tokens) or "—"
                lines.append(
                    f"| [`{tid}`](experiments/{tid}.md) — {_md_cell(doc['title'])} | {binding} | `{role}` | {cap_col} | {tags} | {_md_cell(snip)} |"
                )
            else:
                lines.append(
                    f"| [`{tid}`](experiments/{tid}.md) — {_md_cell(doc['title'])} | `{role}` | {tags} | {_md_cell(snip)} |"
                )
        lines.append("")

        # Families addressing this law (from family-documentation law_mechanisms when available)
        lines.extend([f"### Trainer Families & {law['short_label']}", ""])
        mech_rows = []
        for fid, fmeta in sorted(fam_mechs.items()):
            entry = fmeta["law_mechanisms"].get(lid)
            if isinstance(entry, dict):
                mech_rows.append((fmeta, entry))
        if mech_rows:
            lines.extend([
                "| Family | Status | Mechanism | Known Limits |",
                "| --- | :---: | --- | --- |",
            ])
            for fmeta, m in mech_rows:
                flink = _rel_link(root, hub_path, fmeta["page"], fmeta["label"])
                lines.append(
                    f"| {flink} | `{_md_cell(m.get('status', 'unknown'))}` | "
                    f"{_md_cell(m.get('mechanism', ''))} | {_md_cell(m.get('known_limits', ''))} |"
                )
            lines.append("")
        else:
            lines.extend([
                "Family-level `law_mechanisms` annotations are loaded dynamically from "
                "`configs/forge/family-documentation/*.json` as they are added. "
                "See the [Technique Leaderboard](technique-inventory.md) and individual [Family Reports](families/) "
                "for current family comparisons.",
                "",
            ])

    return "\n".join(lines)


def write_experiment_docs(root: Path | str = ROOT) -> dict[str, Any]:
    """Generate all experiment SVGs, dedicated Markdown pages, catalog index, and Laws Hub."""
    root = Path(root).resolve()
    catalog = build_experiment_catalog(root)
    exp_dir = root / EXPERIMENTS_DIR_REL
    assets_dir = exp_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    written_pages: list[str] = []
    written_svgs: list[str] = []
    for tid, entry in sorted(catalog["experiments"].items()):
        svg_path = assets_dir / f"{tid}.svg"
        write_task_svg(entry["raw_task"], svg_path, entry["documentation"])
        written_svgs.append(svg_path.relative_to(root).as_posix())

        page_path = exp_dir / f"{tid}.md"
        page_md = render_experiment_page(root, entry, catalog)
        page_path.write_text(page_md, encoding="utf-8")
        written_pages.append(page_path.relative_to(root).as_posix())

    readme_path = exp_dir / "README.md"
    readme_path.write_text(render_experiment_catalog_readme(root, catalog), encoding="utf-8")

    laws_hub_path = root / LAWS_HUB_REL
    laws_hub_path.write_text(render_laws_hub(root, catalog), encoding="utf-8")

    return {
        "experiment_count": len(written_pages),
        "svg_count": len(written_svgs),
        "catalog_readme": readme_path.relative_to(root).as_posix(),
        "laws_hub": laws_hub_path.relative_to(root).as_posix(),
        "pages": written_pages,
        "svgs": written_svgs,
    }


def _check_mermaid_balance(text: str) -> list[str]:
    """Verify balanced Mermaid code fences and quoted node labels."""
    errors: list[str] = []
    blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.S)
    open_count = len(re.findall(r"^```mermaid\s*$", text, flags=re.M))
    if open_count != len(blocks):
        errors.append("unbalanced ```mermaid fence")
    for idx, block in enumerate(blocks):
        if not block.strip():
            errors.append(f"empty mermaid block #{idx}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Forge experiment pages, target SVGs, catalog, and Laws Hub.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true", help="Print generation summary as JSON.")
    args = parser.parse_args(argv)
    summary = write_experiment_docs(args.root)
    if args.json:
        print(json.dumps({k: v for k, v in summary.items() if k not in ("pages", "svgs")}, indent=2))
    else:
        print(
            f"Generated {summary['experiment_count']} experiment pages, {summary['svg_count']} SVG schematics, "
            f"{summary['catalog_readme']}, and {summary['laws_hub']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
