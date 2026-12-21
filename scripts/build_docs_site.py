#!/usr/bin/env python3
"""Deterministic staging and build tool for the ParticleGAN MkDocs Material Research Portal.

Assembles a clean temporary MkDocs ``docs_dir`` from the repository's real source
files (never duplicating committed Markdown under ``reports/``), rewrites relative
repository links and GitHub Alerts for MkDocs Material, exports a compact
``assets/data/leaderboard.json`` snapshot (offline, zero network calls, zero
PyTorch dependency required), generates dynamic navigation in ``<build-dir>/mkdocs.yml``,
and optionally runs ``mkdocs build --strict`` or ``mkdocs serve``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPO_SLUG = "HyperGAN/ParticleGAN"
DEFAULT_GIT_REF = "develop"
DEFAULT_HF_REPO = "HyperGAN/particlegan-forge-evidence"
DEFAULT_MEDIA_PREFIX = "media/forge/"
FIXED_TEST_LIST_REL = Path("configs/forge/leaderboards/technique-inventory-full-suite-2026-12-21.json")

# These source reports are historical records. Keep their links working on
# Pages by pointing only the retired files at the commit that published the
# referring report. This also preserves Axiom's original task definition.
# Receipt removal: https://github.com/HyperGAN/ParticleGAN/commit/4703f38e6d47b17752225c3a1dffb60f57e31b33
# View/task removal: https://github.com/HyperGAN/ParticleGAN/commit/1e06562f56e7508cbbaf24570b7596a230e7acaf
HISTORICAL_STUDY_LINKS = {
    "reports/forge/studies/NO_OUTPUT_NOISE_INDEPENDENT_AUDIT.md": {
        "reports/forge/attempts/180af0fcfee447b697d5b5d05dc2877f/result.json": "41e34ade92993ff6fc987981960b49dda63c4eaa",
    },
    "reports/forge/studies/SCIENTIFIC_CALIBRATION_SAVED_AUDIT.md": {
        f"reports/forge/attempts/{attempt}/result.json": "0959af91cad4e63b43441f9b7cbbaad8c5095c05"
        for attempt in (
            "49d41e284fde41698212677403ca5d67",
            "5693d7b9c35844c78f4440ed15bad4a2",
            "680dcd337be343f69a1922cd3e89750a",
            "a1de5d14bd8b4640b95a826209ae3085",
            "eac540ccfe564a5ab396abdd545ab013",
            "6d10bbf90f1b4233a73034391599ecdb",
        )
    },
    "reports/forge/studies/r3-calibration-holdout.md": {
        "configs/forge/views/r3-tier3-long-horizon-holdout-v1.json": "895aa88618a63b20b380a2c36d5016d18801441f",
        "configs/forge/views/r3-tier4-frontier-holdout-v1.json": "895aa88618a63b20b380a2c36d5016d18801441f",
    },
    "reports/axiom/axiom-v4-failure-analysis.md": {
        "configs/forge/tasks/model_ae_ddgan_gaussian_chain.json": "58268ad6a459bbf3fd4fae888b762dd96ded0d4b",
    },
}

SCIENTIFIC_CAVEATS = [
    (
        "Counts describe screening and selection evidence. Scientific superiority or "
        "public-default adoption requires report-bound accepted calibration and "
        "independently frozen confirmation evidence."
    ),
    "Software repairs grant neither; unmeasured confirmation remains unmeasured.",
    (
        "Not measured, blocked, incompatible, and other non-numerical outcomes are "
        "not scientific failures and earn no pass credit."
    ),
    "Rows with different tuning budgets are not equally tuned comparisons.",
]

FALLBACK_LAWS_REGISTRY = {
    "schema_version": 2,
    "epistemic_status": "provisional_evolving",
    "epigraph": (
        "We test explanations for unstable GAN training and compare the energy recipes "
        "need to reach and sustain quality."
    ),
    "epistemic_note": (
        "This law taxonomy is a living scientific framework derived from current "
        "mathematical and empirical audits. Individual laws may be refined, split, "
        "merged, or replaced as new counterexamples and evidence emerge."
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
            "Conceptual and dimensional organizing map of the current failure-obstruction "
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

FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
GH_ALERT_RE = re.compile(r"^>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$", re.IGNORECASE)
REF_DEF_RE = re.compile(r"^([ \t]*\[[^\]]+\]:[ \t]*)(\S+)(.*)$")
LINE_ANCHOR_RE = re.compile(r"^L\d+(?:[-,]L?\d+)*$")
LINE_TOKEN_RE = re.compile(
    r"(?P<md_label>!?\[(?:`+[^`]*`+|\[[^\]]*\]|[^\]\[`])*\])\((?P<md_target>[^)\n]+)\)"
    r"|(?P<inline_code>`+[^`]*`+)"
    r"|(?P<details><details(?:\s+open)?)>"
    r"|(?P<anchor_name><a\s+name=(?P<anchor_q>[\"'])(?P<anchor_val>[^\"']+)(?P=anchor_q)\s*>)"
    r"|(?P<html_prefix><(?:a|img)\b[^>]*?\b(?:href|src)\s*=\s*)(?P<html_q>[\"'])(?P<html_target>[^\"']+)(?P=html_q)",
    re.IGNORECASE,
)
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
AUDIT_P_RE = re.compile(r"^p(\d+)-")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _opt_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _opt_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _opt_str(value) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text else None


def _opt_bool(value) -> bool | None:
    return value if isinstance(value, bool) else None


def _git_head_commit(root: Path) -> str | None:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return sha or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _clean_str_list_stdlib(values) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        text = _opt_str(item)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def load_laws_registry(root: Path) -> dict:
    """Load evolving laws registry from configs/forge/laws.json with clean fallback."""
    laws_path = root / "configs/forge/laws.json"
    if laws_path.is_file():
        try:
            doc = _read_json(laws_path)
            if isinstance(doc, dict) and isinstance(doc.get("laws"), list) and doc["laws"]:
                return doc
        except Exception:
            pass
    return json.loads(json.dumps(FALLBACK_LAWS_REGISTRY))


def load_capabilities_registry(root: Path, progress: dict | None = None) -> list[dict]:
    """Load normalized problem-side capabilities from configs/forge/capabilities.json (stdlib-only)."""
    cap_path = root / "configs/forge/capabilities.json"
    if not cap_path.is_file():
        return []
    try:
        doc = _read_json(cap_path)
    except Exception:
        return []
    if not isinstance(doc, dict) or not isinstance(doc.get("capabilities"), list):
        return []
    questions_path = root / "docs/capability-questions.json"
    questions = _read_json(questions_path) if questions_path.is_file() else {}
    # Mirror hf_publish.full_suite_tasks in the lightweight Pages build.
    progress = progress or {}
    excluded = set(progress.get("diagnostic_views", [])) | set(progress.get("scoped_views", []))
    active = {
        a["task"] for view in progress.get("views", []) if view.get("id") not in excluded
        for a in view.get("assignments", []) if a.get("importance") in {"required", "stretch", "held"}
    }
    catalog = progress.get("capability_catalog") or {}
    direct = {
        cap["id"]: [task for task in cap["isolating_tasks"] if task in active]
        for cap in catalog.get("capabilities", [])
    }
    out: list[dict] = []
    for raw_cap in doc["capabilities"]:
        if not isinstance(raw_cap, dict):
            continue
        cid = _opt_str(raw_cap.get("id"))
        if not cid:
            continue
        out.append(
            {
                "id": cid,
                "title": _opt_str(raw_cap.get("title")) or cid,
                **({"question": questions[cid]["question"]} if cid in questions else {}),
                **({"active_isolating_tasks": direct[cid]} if cid in direct else {}),
                "description": _opt_str(raw_cap.get("description")) or "",
                "domain_scope": _opt_str(raw_cap.get("domain_scope")) or "",
                "primary_observables": _clean_str_list_stdlib(raw_cap.get("primary_observables")),
                "bypass_risks": _clean_str_list_stdlib(raw_cap.get("bypass_risks")),
                "theory_anchors": _clean_str_list_stdlib(raw_cap.get("theory_anchors")),
            }
        )
    return out


def _normalize_principles_stdlib(laws_reg: dict) -> list[dict]:
    """Extract normalized cross-cutting principles from a loaded laws registry (stdlib-only)."""
    if not isinstance(laws_reg, dict) or not isinstance(laws_reg.get("principles"), list):
        return []
    default_doc_path = _opt_str(laws_reg.get("doc_path")) or "docs/theory-laws.md"
    out: list[dict] = []
    for raw_p in laws_reg["principles"]:
        if not isinstance(raw_p, dict):
            continue
        pid = _opt_str(raw_p.get("id"))
        if not pid:
            continue
        out.append(
            {
                "id": pid,
                "title": _opt_str(raw_p.get("title")) or pid,
                "question": _opt_str(raw_p.get("question")) or "",
                "doc_path": _opt_str(raw_p.get("doc_path")) or default_doc_path,
                "doc_anchor": _opt_str(raw_p.get("doc_anchor")) or "",
                "capabilities": _clean_str_list_stdlib(raw_p.get("capabilities")),
            }
        )
    return out


def _normalize_theory_domains_stdlib(laws_reg: dict) -> list[dict]:
    """Extract normalized canonical refactored theory domains from a loaded laws registry (stdlib-only)."""
    if not isinstance(laws_reg, dict) or not isinstance(laws_reg.get("theory_domains"), list):
        return []
    default_doc_path = _opt_str(laws_reg.get("doc_path")) or "docs/theory-laws.md"
    out: list[dict] = []
    for raw_d in laws_reg["theory_domains"]:
        if not isinstance(raw_d, dict):
            continue
        did = _opt_str(raw_d.get("id"))
        if not did:
            continue
        out.append(
            {
                "id": did,
                "kind": _opt_str(raw_d.get("kind")) or "law",
                "title": _opt_str(raw_d.get("title")) or did,
                "domain_scope": _opt_str(raw_d.get("domain_scope")) or "",
                "question": _opt_str(raw_d.get("question")) or "",
                "doc_path": _opt_str(raw_d.get("doc_path")) or default_doc_path,
                "doc_anchor": _opt_str(raw_d.get("doc_anchor")) or "",
                "operational_laws": _clean_str_list_stdlib(raw_d.get("operational_laws")),
                "capabilities": _clean_str_list_stdlib(raw_d.get("capabilities")),
            }
        )
    return out


def _deduce_principles_stdlib(caps_obj: dict, principles_list: list[dict]) -> list[str]:
    cap_set = set(caps_obj.get("isolates") or []) | set(caps_obj.get("exercises") or [])
    if not cap_set or not principles_list:
        return []
    return [
        str(p["id"])
        for p in principles_list
        if isinstance(p, dict)
        and isinstance(p.get("id"), str)
        and (set(p.get("capabilities") or []) & cap_set)
    ]


def _deduce_laws_stdlib(caps_obj: dict, laws_reg: dict) -> list[str]:
    cap_set = set(caps_obj.get("isolates") or []) | set(caps_obj.get("exercises") or [])
    if not cap_set or not isinstance(laws_reg, dict):
        return []
    matched_sub_laws: list[str] = []
    parents: list[str] = []
    for law in laws_reg.get("laws") or []:
        if not isinstance(law, dict) or not isinstance(law.get("id"), str):
            continue
        lid = law["id"]
        matched_subs = [
            str(sub["id"])
            for sub in (law.get("sub_laws") or [])
            if isinstance(sub, dict)
            and isinstance(sub.get("id"), str)
            and (set(sub.get("capabilities") or []) & cap_set)
        ]
        matched_sub_laws.extend(matched_subs)
        if matched_subs or set(law.get("capabilities") or []) & cap_set:
            parents.append(lid)
    return parents + matched_sub_laws


def _load_hf_revision(root: Path) -> str:
    receipt = root / "reports/forge/publications/inventory-latest.json"
    if receipt.is_file():
        try:
            doc = _read_json(receipt)
            rev = _opt_str(doc.get("hf_revision"))
            if rev:
                return rev
        except Exception:
            pass
    return "main"


def _load_scaling_r256_ms(root: Path, publication: dict) -> dict[tuple[str, str], float]:
    """Mirror family_reports._r256_measurement without importing PyTorch in Pages CI."""
    exact: dict[tuple[str, str], float] = {}
    scaling = publication.get("scaling_performance") or {}
    # Validated full receipts live in the inventory. The manifest lists references to them.
    for rec in scaling.get("records") or []:
        result = rec.get("result") or {}
        detail = str(result.get("benchmark_status", "")).upper()
        if (rec.get("task_id") != "dcgan_performance_r256" or result.get("status") != "PASS"
                or (result.get("independent_evaluation") or {}).get("gate_status") not in {None, "PASS"}
                or any(reason in detail for reason in ("OOM", "OUT_OF_MEMORY", "UNSUPPORTED", "ERROR"))
                or rec.get("contended") or result.get("contended")):
            continue
        ms = _opt_float((result.get("metrics") or {}).get("update_ms_median"))
        if rec.get("trainer_family") and rec.get("candidate_id") and ms is not None:
            exact.setdefault((rec["trainer_family"], rec["candidate_id"]), ms)

    # Some families only have source-bound solo measurements.
    measurements = list(scaling.get("measurements") or [])
    path = root / "reports/forge/scaling-performance.json"
    if path.is_file():
        measurements.extend(_read_json(path).get("measurements") or [])
    for rec in measurements:
        if (rec.get("task_id") != "dcgan_performance_r256" or rec.get("contended")
                or str(rec.get("status") or "COMPLETE").upper() != "COMPLETE"):
            continue
        family = rec.get("trainer_family") or rec.get("family_id")
        ms = _opt_float(rec.get("median_ms"))
        if ms is None:
            ms = _opt_float((rec.get("metrics") or {}).get("update_ms_median"))
        if family and rec.get("candidate_id") and ms is not None:
            exact.setdefault((family, rec["candidate_id"]), ms)
    return exact


# ---------------------------------------------------------------------------
# Zero-torch stdlib fallback exporter for assets/data/leaderboard.json
# ---------------------------------------------------------------------------


def _gif_to_media_relpath(gif_path: str | None) -> str | None:
    if not isinstance(gif_path, str) or not gif_path:
        return None
    normalized = gif_path.replace("\\", "/").lstrip("./")
    if normalized.startswith("reports/forge/"):
        return DEFAULT_MEDIA_PREFIX + normalized[len("reports/forge/"):]
    if normalized.startswith("media/"):
        return normalized
    return DEFAULT_MEDIA_PREFIX + normalized


def _tier_bucket_stdlib(tier_data: dict) -> dict:
    counts = tier_data.get("counts", {}) if isinstance(tier_data, dict) else {}
    coverage = tier_data.get("attempt_coverage", {}) if isinstance(tier_data, dict) else {}
    not_run_cov = coverage.get("not_run")
    return {
        "pass": int(tier_data.get("passed", counts.get("PASS", 0))) if isinstance(tier_data, dict) else 0,
        "total": int(tier_data.get("total", 0)) if isinstance(tier_data, dict) else 0,
        "fail": int(counts.get("FAIL", 0)),
        "not_run": int(not_run_cov) if not_run_cov is not None else int(tier_data.get("not_run", 0) if isinstance(tier_data, dict) else 0),
        "blocked": int(coverage.get("blocked", 0)),
        "diagnostic": int(coverage.get("diagnostic_attempts", 0)),
        "incompatible": int(coverage.get("incompatible", tier_data.get("incompatible", 0) if isinstance(tier_data, dict) else 0)),
    }


def _collect_study_energy_stdlib(root: Path, cand_to_family: dict[str, str]) -> list[dict]:
    rows: list[dict] = []
    studies_dir = root / "reports/forge/studies"
    if not studies_dir.is_dir():
        return rows
    idea_cache: dict[str, dict | None] = {}

    def _idea(cid: str) -> dict | None:
        if cid not in idea_cache:
            p = root / "configs/forge/ideas" / f"{cid}.json"
            try:
                idea_cache[cid] = _read_json(p) if p.is_file() else None
            except Exception:
                idea_cache[cid] = None
        return idea_cache[cid]

    def _is_timeout_res(tr: dict, attempt_status: str = "") -> bool:
        gate = str(tr.get("gate_status") or tr.get("status") or "").upper()
        raw = str(tr.get("raw_status") or "").lower()
        att = str(attempt_status or "").lower()
        if gate in {"PASS", "FAIL"}:
            return False
        return gate in {"INCOMPLETE", "TIMEOUT"} or raw == "timeout" or att == "timeout"

    def _readout_occam(readout_name: str | None) -> tuple[int | None, int | None, int | None, str | None]:
        if not isinstance(readout_name, str) or not readout_name.strip():
            return None, None, None, None
        p = root / "reports/forge/records" / readout_name.strip()
        if not p.is_file():
            return None, None, None, None
        try:
            doc = _read_json(p)
        except Exception:
            return None, None, None, None
        prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
        src_commit = _opt_str(prov.get("source_origin_commit")) or _opt_str(doc.get("source_commit"))
        trs = doc.get("task_results") or []
        scored_statuses = {"PASS", "FAIL", "INVALID", "ERROR"}
        passed = 0
        executed = 0
        timeouts = 0
        for tr in trs:
            if not isinstance(tr, dict):
                continue
            if _is_timeout_res(tr):
                timeouts += 1
                continue
            gate = str(tr.get("gate_status") or tr.get("status") or "").upper()
            if gate == "PASS":
                passed += 1
            if gate in scored_statuses:
                executed += 1
        if executed > 0 or timeouts > 0:
            return passed, executed, timeouts, src_commit
        return None, None, None, src_commit

    def _receipt_ids_occam(receipt_ids: object) -> tuple[int | None, int | None, int | None]:
        if not isinstance(receipt_ids, list) or not receipt_ids:
            return None, None, None
        receipts_dir = root / "reports/forge/technique-receipts"
        if not receipts_dir.is_dir():
            return None, None, None
        scored_statuses = {"PASS", "FAIL", "INVALID", "ERROR"}
        passed = 0
        executed = 0
        timeouts = 0
        seen_any = False
        for raw_id in receipt_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            rec_path = receipts_dir / f"{raw_id.strip()}.json"
            if not rec_path.is_file():
                continue
            try:
                doc = _read_json(rec_path)
            except Exception:
                continue
            att_status = str(doc.get("attempt_status") or "")
            trs = doc.get("task_results")
            if not isinstance(trs, list) or not trs:
                if att_status.lower() == "timeout":
                    timeouts += 1
                    seen_any = True
                continue
            for tr in trs:
                if not isinstance(tr, dict):
                    continue
                seen_any = True
                if _is_timeout_res(tr, attempt_status=att_status):
                    timeouts += 1
                    continue
                gate = str(tr.get("gate_status") or tr.get("status") or "").upper()
                if gate == "PASS":
                    passed += 1
                if gate in scored_statuses:
                    executed += 1
        if not seen_any:
            return None, None, None
        return passed, executed, timeouts

    for study_file in sorted(studies_dir.glob("*energy-benchmark*.json")):
        try:
            doc = _read_json(study_file)
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        rel_source = f"reports/forge/studies/{study_file.name}"
        default_gpu = _opt_str(doc.get("gpu_name"))
        file_commit = _opt_str(doc.get("source_commit")) or _opt_str(doc.get("git_commit"))
        bench_map = doc.get("energy_benchmark")
        if isinstance(bench_map, dict):
            for cid in sorted(bench_map):
                entry = bench_map[cid]
                if not isinstance(entry, dict):
                    continue
                r256 = entry.get("dcgan_r256") if isinstance(entry.get("dcgan_r256"), dict) else {}
                ring16 = (
                    entry.get("ring16_acquisition_v2")
                    if isinstance(entry.get("ring16_acquisition_v2"), dict)
                    else entry.get("ring16_acquisition")
                    if isinstance(entry.get("ring16_acquisition"), dict)
                    else {}
                )
                grid100 = entry.get("grid100") if isinstance(entry.get("grid100"), dict) else {}
                staggered100 = entry.get("staggered100") if isinstance(entry.get("staggered100"), dict) else {}
                sustained = r256.get("sustained_uninstrumented") if isinstance(r256.get("sustained_uninstrumented"), dict) else {}
                step_ms_obj = sustained.get("step_ms") if isinstance(sustained.get("step_ms"), dict) else {}
                power_poll = sustained.get("power_poll_watts") if isinstance(sustained.get("power_poll_watts"), dict) else {}
                opt_state = r256.get("optimizer_state") if isinstance(r256.get("optimizer_state"), dict) else {}
                idea = _idea(cid) or {}
                overrides = idea.get("recipe_overrides") if isinstance(idea.get("recipe_overrides"), dict) else {}
                ro_pass, ro_exec, ro_timeouts, ro_commit = _readout_occam(
                    grid100.get("official_forge_readout") or entry.get("official_forge_readout")
                )
                rec_pass, rec_exec, rec_timeouts = _receipt_ids_occam(entry.get("occam_receipt_ids"))
                occam_pass = _opt_int(entry.get("occam_pass"))
                occam_exec = _opt_int(entry.get("occam_executed"))
                occam_timeouts = _opt_int(entry.get("occam_timeouts"))
                if rec_exec is not None:
                    occam_pass = rec_pass
                    occam_exec = rec_exec
                    occam_timeouts = rec_timeouts
                else:
                    if occam_pass is None:
                        occam_pass = ro_pass
                    if occam_exec is None:
                        occam_exec = ro_exec
                    if occam_timeouts is None:
                        occam_timeouts = ro_timeouts if ro_timeouts is not None else (0 if occam_exec is not None else None)
                util_before = r256.get("gpu_util_before")
                contended = _opt_bool(entry.get("contended"))
                if contended is None:
                    contended = _opt_bool(r256.get("contended"))
                if contended is None and isinstance(util_before, list) and util_before and isinstance(util_before[0], (int, float)):
                    contended = bool(util_before[0] > 5)
                rows.append(
                    {
                        "candidate_id": str(cid),
                        "family_id": _opt_str(entry.get("family_id")) or cand_to_family.get(cid) or _opt_str(idea.get("trainer_family")),
                        "optimizer_family": (
                            _opt_str(r256.get("optimizer_family"))
                            or _opt_str(grid100.get("optimizer_family"))
                            or _opt_str(entry.get("optimizer_family"))
                            or _opt_str(overrides.get("optimizer_family"))
                        ),
                        "hardware_gpu": _opt_str(r256.get("gpu_name")) or _opt_str(entry.get("hardware_gpu")) or default_gpu,
                        "contended": contended,
                        "source_commit": _opt_str(entry.get("source_commit")) or ro_commit or file_commit,
                        "source_file": rel_source,
                        "r256_ms_per_step": _opt_float(step_ms_obj.get("median")) or _opt_float(step_ms_obj.get("mean")) or _opt_float(r256.get("ms_per_step")),
                        "r256_watts": _opt_float(sustained.get("avg_power_watts_from_energy")) or _opt_float(power_poll.get("median")) or _opt_float(r256.get("avg_power_watts")),
                        "r256_joules_per_step": _opt_float(sustained.get("joules_per_step")) or _opt_float(r256.get("joules_per_step")),
                        "state_bytes_per_param": _opt_float(opt_state.get("state_bytes_per_param")) or _opt_float(grid100.get("state_bytes_per_param")),
                        "ring16_first_pass_step": _opt_int(ring16.get("first_pass_step")),
                        "ring16_j_to_pass": _opt_float(ring16.get("joules_to_first_pass")),
                        "grid100_first_pass_step": _opt_int(grid100.get("first_pass_step")),
                        "grid100_sustained_pass_step": _opt_int(
                            grid100.get("first_sustained_5check_step")
                            if grid100.get("first_sustained_5check_step") is not None
                            else grid100.get("sustained_pass_step")
                        ),
                        "grid100_j_to_pass": _opt_float(grid100.get("joules_to_first_pass")),
                        "grid100_j_to_sustained_pass": _opt_float(grid100.get("joules_to_sustained_pass")),
                        "staggered100_first_pass_step": _opt_int(staggered100.get("first_pass_step")),
                        "staggered100_j_to_pass": _opt_float(staggered100.get("joules_to_first_pass")),
                        "occam_pass": occam_pass,
                        "occam_executed": occam_exec,
                        "occam_timeouts": occam_timeouts,
                        "evidence_scope": _opt_str(entry.get("evidence_scope")) or "study_energy_benchmark",
                    }
                )
    return rows


def build_leaderboard_json_stdlib(root: Path, *, generated_at: str | None = None) -> dict:
    """Build a schema-compatible leaderboard.json snapshot using Python stdlib only."""
    root = Path(root).resolve()
    inv_path = root / "reports/forge/technique-inventory.json"
    timestamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit = _git_head_commit(root)
    if not inv_path.is_file():
        return {
            "schema_version": 1,
            "schema": "particlegan_forge_leaderboard_v1",
            "generated_at": timestamp,
            "git_commit": git_commit,
            "dataset_repo": DEFAULT_HF_REPO,
            "media_prefix": DEFAULT_MEDIA_PREFIX,
            "principles": [],
            "capabilities": [],
            "summary": {"selected_families": 0, "full_suite_tests": 0, "energy_benchmark_rows": 0},
            "caveats": list(SCIENTIFIC_CAVEATS),
            "families": [],
            "tasks": [],
            "task_definitions": [],
            "energy_benchmarks": [],
        }

    publication = _read_json(inv_path)
    progress = publication.get("family_progress", {})
    excluded_views = set(progress.get("diagnostic_views", [])) | set(progress.get("scoped_views", []))
    summed = [v for v in progress.get("views", []) if v.get("id") not in excluded_views]
    config_families = {
        item["id"]: item for item in progress.get("configuration_families", []) if isinstance(item, dict)
    }
    stale_families = {
        p["trainer_family"]
        for p in publication.get("retained_recorded_measurements", {}).get("proofs", [])
        if isinstance(p, dict) and p.get("trainer_family")
    }

    fixed_path = root / FIXED_TEST_LIST_REL
    fixed_doc = _read_json(fixed_path) if fixed_path.is_file() else None
    fixed_sha = hashlib.sha256(fixed_path.read_bytes()).hexdigest() if fixed_path.is_file() else None
    counted_task_set = {
        a["task"] for view in summed for a in view.get("assignments", []) if a.get("importance") == "required"
    }
    if fixed_doc and isinstance(fixed_doc.get("tests"), list):
        full_suite_names = list(fixed_doc["tests"])
    else:
        full_suite_names = sorted({a["task"] for view in summed for a in view.get("assignments", [])})
    not_counted_set = set(full_suite_names) - counted_task_set

    assignments = [a for view in summed for a in view.get("assignments", [])]
    counted_reqs = sum(1 for a in assignments if a.get("importance") == "required")
    stretch_assignments = [
        a for a in assignments if a.get("importance") == "stretch" or "stretch" in a
    ]
    held_assignments = [a for a in assignments if a.get("importance") == "held"]
    removed_assignments = [a for a in assignments if "removal" in a]

    # Index task definitions
    task_def_map: dict[str, dict] = {}
    role_priority = {"required": 0, "stretch": 1, "held": 2, "removed": 3, "diagnostic": 4}
    # Match the publisher's diagnostic-only metadata without importing PyTorch.
    full_suite_set = set(full_suite_names)
    ordinary_ids = full_suite_set | {a["task"] for a in assignments if a.get("importance") != "diagnostic"}
    diagnostic_ids = set(progress.get("diagnostic_views", []))
    diagnostics = [v for v in progress.get("views", []) if v.get("id") in diagnostic_ids]
    for view in [*summed, *diagnostics]:
        vid = view.get("id", "")
        for a in view.get("assignments", []):
            tid = a["task"]
            tier = int(a.get("qualification_tier", 0))
            if a.get("importance") == "diagnostic":
                if tid in ordinary_ids:
                    continue
                role, note = "diagnostic", {}
            elif vid in diagnostic_ids:
                continue
            elif "removal" in a:
                role, note = "removed", a["removal"]
            elif a.get("importance") == "held":
                role, note = "held", a.get("hold", {})
            elif a.get("importance") == "stretch" or "stretch" in a:
                role, note = "stretch", a.get("stretch", {})
            else:
                role, note = "required", {}
            rec = task_def_map.setdefault(
                tid,
                {
                    "task_id": tid,
                    "tier": tier,
                    "role": role,
                    "views": [],
                    "summary": note.get("summary") or "",
                    "re_entry_rule": note.get("reentry") or note.get("graduation"),
                    "in_full_suite": tid in full_suite_set,
                },
            )
            rec["tier"] = min(rec["tier"], tier)
            if role_priority[role] < role_priority[rec["role"]]:
                rec["role"] = role
            vlabel = f"{vid} (Tier {tier})"
            if vlabel not in rec["views"]:
                rec["views"].append(vlabel)
    for tid in full_suite_names:
        task_def_map.setdefault(
            tid,
            {
                "task_id": tid,
                "tier": 0,
                "role": "required",
                "views": [],
                "summary": "",
                "re_entry_rule": None,
                "in_full_suite": True,
            },
        )
    task_defs = [task_def_map[k] for k in sorted(task_def_map)]

    # Index media GIFs (inventory training_media + committed leaderboard-media-index.json, stdlib-only)
    media_by_family_task: dict[tuple[str, str], str] = {}
    media_meta_by_family_task: dict[tuple[str, str], dict] = {}
    for fam in list(progress.get("families", [])) + list(progress.get("configuration_families", [])):
        fid = fam.get("id", "")
        for cohort in fam.get("cohorts", []):
            for tid, cell in (cohort.get("tasks") or {}).items():
                for art in cell.get("training_media") or []:
                    rel = _gif_to_media_relpath(art.get("gif"))
                    if rel:
                        media_by_family_task.setdefault((fid, tid), rel)
    media_index_path = root / "reports/forge/leaderboard-media-index.json"
    if media_index_path.is_file():
        try:
            media_doc = _read_json(media_index_path)
            for item in media_doc.get("items") or []:
                if not isinstance(item, dict):
                    continue
                fid = str(item.get("family_id") or "")
                tid = str(item.get("task_id") or "")
                rel = _gif_to_media_relpath(item.get("gif_relpath") or item.get("gif"))
                if not fid or not tid or not rel:
                    continue
                key = (fid, tid)
                if key not in media_by_family_task or item.get("cohort_match") == "selected_cohort":
                    media_by_family_task[key] = rel
                media_meta_by_family_task[key] = {
                    "cohort_match": item.get("cohort_match"),
                    "recorded_grade": item.get("recorded_grade"),
                    "grade_matches_selected": item.get("grade_matches_selected"),
                    "has_visual_samples": bool(item.get("has_visual_samples")),
                    "attempt_id": item.get("attempt_id"),
                    "gpu_name": item.get("gpu_name"),
                    "bytes": item.get("bytes"),
                    "observation_count": item.get("observation_count"),
                }
        except Exception:
            pass

    rows = publication.get("rows", [])
    scaling_ms = _load_scaling_r256_ms(root, publication)
    families_json: list[dict] = []
    family_tasks_json: list[dict] = []
    cand_to_family: dict[str, str] = {}

    for family in progress.get("families", []):
        cohorts = family.get("cohorts", [])
        if not cohorts:
            continue
        anchor_pin = family.get("current_cohort_anchor")
        selected_cohorts = [c for c in cohorts if not anchor_pin or c.get("anchor") == anchor_pin]
        if not selected_cohorts:
            continue
        selected_cohort = selected_cohorts[0]
        fam_id = family["id"]
        fam_label = family.get("label", fam_id)
        cfg_fam_id = selected_cohort.get("configuration_family")
        cfg_fam = config_families.get(cfg_fam_id) if cfg_fam_id else None
        selected_recipe_label = cfg_fam["label"] if cfg_fam else fam_label
        backend = selected_cohort.get("backend") or "cuda"
        cand_id = (
            selected_cohort.get("candidate_id")
            or family.get("benchmark_configuration", {}).get("candidate_id")
            or ""
        )
        # Use the selected cohort's row, including configuration families such as BCAP.
        index = selected_cohort.get("row_index")
        row = rows[index] if isinstance(index, int) and 0 <= index < len(rows) else {}
        cand_id = row.get("candidate_id") or cand_id
        if cand_id:
            cand_to_family[str(cand_id)] = fam_id
        bindings = row.get("bindings", {}) if isinstance(row.get("bindings"), dict) else {}
        is_stale = fam_id in stale_families or (cfg_fam_id in stale_families if cfg_fam_id else False)
        actual = row.get("executed_policy_qualification")
        qualification_note = None
        if actual:
            qualification_note = (
                f"Comparison policy revision {publication.get('view_revision')} reached tier {row.get('qualified_tier', 0)}. "
                f"The executed policy reached tier {actual.get('qualified_tier')} under revision "
                f"{actual.get('view_revision')} ({actual.get('status')})."
            )
        tiers_dict = {t: _tier_bucket_stdlib(selected_cohort.get("tiers", {}).get(t, {})) for t in ("1", "2", "3", "4")}
        total_dict = _tier_bucket_stdlib(selected_cohort.get("total", {}))

        cohort_tasks = selected_cohort.get("tasks", {})
        statuses = {tid: (cohort_tasks.get(tid) or {}).get("status", "UNKNOWN") for tid in full_suite_names}
        counts = Counter(statuses.values())
        not_measured_keys = {"UNKNOWN", "NOT_RUN"}
        other_breakdown = {
            k: int(v) for k, v in sorted(counts.items()) if k not in {"PASS", "FAIL"} and k not in not_measured_keys
        }
        held_names = [tid for tid in full_suite_names if tid in not_counted_set]
        held_counts = Counter(statuses[tid] for tid in held_names)
        held_pass = int(held_counts.get("PASS", 0))
        held_fail = int(held_counts.get("FAIL", 0))
        held_nm = int(sum(held_counts.get(k, 0) for k in not_measured_keys))

        # Stretch totals
        st_tiers = {}
        st_pass_all = 0
        st_tot_all = 0
        for t in ("1", "2", "3", "4"):
            t_assigns = [a for a in stretch_assignments if str(a.get("qualification_tier")) == t]
            tp = sum(1 for a in t_assigns if (cohort_tasks.get(a["task"]) or {}).get("status") == "PASS")
            st_tiers[t] = {"pass": tp, "total": len(t_assigns)}
            st_pass_all += tp
            st_tot_all += len(t_assigns)

        families_json.append(
            {
                "id": fam_id,
                "label": fam_label,
                "selected_recipe": selected_recipe_label,
                "configuration_family": cfg_fam_id,
                "candidate_id": cand_id,
                "candidate_revision": row.get("candidate_revision") or "",
                "recipe_sha256": bindings.get("recipe_sha256") or "",
                "source_digest": bindings.get("source_digest") or "",
                "source_origin_commit": bindings.get("source_origin_commit") or "",
                "backend": backend,
                "cohort_anchor": selected_cohort.get("anchor") or "",
                "family_page": family.get("page") or f"reports/forge/families/{fam_id}.md",
                "stale": is_stale,
                "stale_note": "Recorded source measurement · stale; no current qualification" if is_stale else None,
                "qualified_tier": int(row.get("qualified_tier") or 0),
                "qualification_note": qualification_note,
                "scaling_r256_ms": scaling_ms.get((row.get("trainer_family"), cand_id)),
                "tuning_budget": None,
                "holdout_claim": None,
                "r256_joules_per_step": None,
                "ring16_j_to_pass": None,
                "grid100_j_to_pass": None,
                "tiers": tiers_dict,
                "total_view_requirements": total_dict,
                "full_suite": {
                    "pass": int(counts.get("PASS", 0)),
                    "fail": int(counts.get("FAIL", 0)),
                    "not_measured": int(sum(counts.get(k, 0) for k in not_measured_keys)),
                    "other": int(sum(other_breakdown.values())),
                    "other_breakdown": other_breakdown,
                    "total": len(full_suite_names),
                    "held": {
                        "pass": held_pass,
                        "fail": held_fail,
                        "not_measured": held_nm,
                        "other": max(0, len(held_names) - held_pass - held_fail - held_nm),
                        "total": len(held_names),
                    },
                },
                "stretch": {
                    "tiers": st_tiers,
                    "total": {"pass": st_pass_all, "total": st_tot_all},
                },
            }
        )

        for tid in sorted(set(task_def_map) | set(cohort_tasks)):
            cell = cohort_tasks.get(tid, {})
            tdef = task_def_map.get(tid, {"tier": 0, "role": "diagnostic", "views": []})
            raw_status = str(cell.get("status") or "UNKNOWN")
            display_status = raw_status if raw_status != "UNKNOWN" else (
                str((cell.get("run_attempt") or {}).get("status") or cell.get("coverage_status") or "not_run")
            )
            gif_rel = None
            for art in cell.get("training_media") or []:
                gif_rel = _gif_to_media_relpath(art.get("gif"))
                if gif_rel:
                    break
            if gif_rel is None:
                gif_rel = media_by_family_task.get((fam_id, tid))
            gif_meta = media_meta_by_family_task.get((fam_id, tid)) if gif_rel else None
            raw_metrics = cell.get("metrics") if isinstance(cell.get("metrics"), dict) else {}
            cost = raw_metrics.get("cost") if isinstance(raw_metrics.get("cost"), dict) else {}
            inner = raw_metrics.get("metrics") if isinstance(raw_metrics.get("metrics"), dict) else raw_metrics
            summary_m = {
                k: v for k, v in sorted(inner.items()) if isinstance(v, (int, float, bool, str)) or v is None
            }
            family_tasks_json.append(
                {
                    "family_id": fam_id,
                    "family_label": fam_label,
                    "candidate_id": cand_id,
                    "task_id": tid,
                    "tier": int(tdef["tier"]),
                    "role": tdef["role"],
                    "views": list(tdef["views"]),
                    "status": display_status,
                    "recorded_status": raw_status,
                    "reason": cell.get("reason") or cell.get("coverage_reason") or "",
                    "wall_seconds": _opt_float(cost.get("wall_seconds")),
                    "metrics_summary": summary_m,
                    "gif_relpath": gif_rel,
                    **({"gif_meta": gif_meta} if gif_meta else {}),
                }
            )

    energy_rows = _collect_study_energy_stdlib(root, cand_to_family)
    laws_reg = load_laws_registry(root)
    principles_list = _normalize_principles_stdlib(laws_reg)
    theory_domains_list = _normalize_theory_domains_stdlib(laws_reg)
    capabilities_list = load_capabilities_registry(root, progress)

    return {
        "schema_version": 1,
        "schema": "particlegan_forge_leaderboard_v1",
        "generated_at": timestamp,
        "git_commit": git_commit,
        "dataset_repo": DEFAULT_HF_REPO,
        "media_prefix": DEFAULT_MEDIA_PREFIX,
        "view": publication.get("view", "discriminator_stability"),
        "view_revision": int(publication.get("view_revision") or 0),
        "declared_view_revisions": {v["id"]: int(v.get("revision", 0)) for v in summed if "id" in v},
        "principles": principles_list,
        "theory_domains": theory_domains_list,
        "capabilities": capabilities_list,
        "full_suite_list": (
            {
                "id": fixed_doc["id"],
                "dated": fixed_doc["dated"],
                "sha256": fixed_sha,
                "count": len(full_suite_names),
            }
            if fixed_doc
            else {"id": "current_views", "dated": None, "sha256": None, "count": len(full_suite_names)}
        ),
        "summary": {
            "selected_families": len(families_json),
            "counted_view_requirements": int(counted_reqs),
            "distinct_required_tests": len(counted_task_set),
            "full_suite_tests": len(full_suite_names),
            "stretch_assignments": len(stretch_assignments),
            "stretch_distinct_tests": len({a["task"] for a in stretch_assignments}),
            "held_assignments": len(held_assignments),
            "held_distinct_tests": len({a["task"] for a in held_assignments}),
            "removed_assignments": len(removed_assignments),
            "removed_distinct_tests": len({a["task"] for a in removed_assignments}),
            "energy_benchmark_rows": len(energy_rows),
        },
        "caveats": list(SCIENTIFIC_CAVEATS),
        "families": families_json,
        "tasks": family_tasks_json,
        "task_definitions": task_defs,
        "energy_benchmarks": energy_rows,
    }


def build_portal_leaderboard_payload(root: Path, *, prefer_stdlib: bool = False) -> dict:
    """Build enriched offline leaderboard.json for the portal widget.

    Uses ``experiments.forge.hf_publish`` when available (e.g., local research env),
    and seamlessly falls back to the zero-torch stdlib exporter (e.g., lightweight
    GitHub Pages CI without PyTorch).
    """
    root = Path(root).resolve()
    payload: dict | None = None

    if not prefer_stdlib:
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
        try:
            from experiments.forge import hf_publish

            if hasattr(hf_publish, "export_leaderboard_json"):
                payload = hf_publish.export_leaderboard_json(root)
            else:
                payload = hf_publish.build_inventory_exports(root)["leaderboard_json"]
        except Exception:
            payload = None

    if payload is None:
        payload = build_leaderboard_json_stdlib(root)

    # Additive portal enrichment (idempotent when hf_publish already enriched)
    payload.setdefault("hf_revision", _load_hf_revision(root))
    laws_reg = load_laws_registry(root)
    if not payload.get("laws"):
        payload["laws"] = laws_reg.get("laws", [])
    if "principles" not in payload:
        payload["principles"] = _normalize_principles_stdlib(laws_reg)
    if "theory_domains" not in payload:
        payload["theory_domains"] = _normalize_theory_domains_stdlib(laws_reg)
    if "capabilities" not in payload:
        payload["capabilities"] = load_capabilities_registry(root)
    if not payload.get("laws_meta"):
        payload["laws_meta"] = {
            "schema_version": laws_reg.get("schema_version", 1),
            "epistemic_status": laws_reg.get("epistemic_status", "provisional_evolving"),
            "epigraph": laws_reg.get("epigraph", ""),
            "epistemic_note": laws_reg.get("epistemic_note", ""),
            "doc_path": laws_reg.get("doc_path", "docs/theory-laws.md"),
        }

    for fam in payload.get("families", []):
        fid = fam.get("id", "")
        doc_path = root / "configs/forge/family-documentation" / f"{fid}.json"
        if doc_path.is_file():
            try:
                fdoc = _read_json(doc_path)
            except Exception:
                fdoc = {}
            if isinstance(fdoc, dict):
                if not fam.get("overview") and fdoc.get("overview"):
                    fam["overview"] = fdoc["overview"]
                if not fam.get("law_mechanisms") and isinstance(fdoc.get("law_mechanisms"), dict):
                    fam["law_mechanisms"] = fdoc["law_mechanisms"]
                if not fam.get("quickstart") and isinstance(fdoc.get("quickstart"), dict):
                    fam["quickstart"] = fdoc["quickstart"]

    task_doc_dir = root / "configs/forge/task-documentation"
    tasks_cfg_dir = root / "configs/forge/tasks"
    exp_assets_dir = root / "reports/forge/experiments/assets"
    principles_payload = payload.get("principles") if isinstance(payload.get("principles"), list) else []
    theory_domains_payload = payload.get("theory_domains") if isinstance(payload.get("theory_domains"), list) else []
    has_bindings = any(node.get("capabilities") for law in laws_reg.get("laws", [])
                       for node in [law, *law.get("sub_laws", [])]) or any(
        node.get("capabilities") for node in principles_payload + theory_domains_payload)
    for td in payload.get("task_definitions", []):
        tid = td.get("task_id", "")
        inline_doc: dict = {}
        tcfg_path = tasks_cfg_dir / f"{tid}.json"
        if tcfg_path.is_file():
            try:
                tcfg = _read_json(tcfg_path)
                if isinstance(tcfg, dict) and isinstance(tcfg.get("documentation"), dict):
                    inline_doc = tcfg["documentation"]
            except Exception:
                inline_doc = {}
        sidecar_doc: dict = {}
        tdoc_path = task_doc_dir / f"{tid}.json"
        if tdoc_path.is_file():
            try:
                loaded_tdoc = _read_json(tdoc_path)
                if isinstance(loaded_tdoc, dict):
                    sidecar_doc = loaded_tdoc
            except Exception:
                sidecar_doc = {}
        merged_doc = {**sidecar_doc, **inline_doc}
        if merged_doc:
            for key in ("title", "laws", "edge_cases", "intuition", "failure_mode", "protocol_notes"):
                if key not in td and key in merged_doc:
                    td[key] = merged_doc[key]
        if "capabilities" not in td or not isinstance(td.get("capabilities"), dict):
            raw_caps = merged_doc.get("capabilities")
            if isinstance(raw_caps, dict):
                td["capabilities"] = {
                    "isolates": _clean_str_list_stdlib(raw_caps.get("isolates")),
                    "exercises": _clean_str_list_stdlib(raw_caps.get("exercises")),
                }
            else:
                td["capabilities"] = {"isolates": [], "exercises": []}
        if "derived_principles" not in td or not isinstance(td.get("derived_principles"), list):
            td["derived_principles"] = _deduce_principles_stdlib(td["capabilities"], principles_payload)
        if "derived_theory_domains" not in td or not isinstance(td.get("derived_theory_domains"), list):
            td["derived_theory_domains"] = _deduce_principles_stdlib(td["capabilities"], theory_domains_payload)
        if has_bindings and (td["capabilities"]["isolates"] or td["capabilities"]["exercises"]):
            td["laws"] = _deduce_laws_stdlib(td["capabilities"], laws_reg)
        svg_path = exp_assets_dir / f"{tid}.svg"
        if svg_path.is_file() and not td.get("svg_relpath"):
            td["svg_relpath"] = f"experiments/assets/{tid}.svg"

    return payload


# ---------------------------------------------------------------------------
# Markdown Transform Pipeline (GitHub Alerts, Anchors, Smart Link Rewriting)
# ---------------------------------------------------------------------------


def convert_github_alerts(text: str) -> str:
    """Convert GitHub blockquote alerts (> [!IMPORTANT]) to MkDocs Material admonitions."""
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        m_fence = FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not m_fence.group(3).strip():
                in_fence = False
            out.append(line)
            i += 1
            continue

        if not in_fence:
            m_alert = GH_ALERT_RE.match(line)
            if m_alert:
                kind = m_alert.group(1).lower()
                title = m_alert.group(2).strip()
                body: list[str] = []
                i += 1
                while i < n and lines[i].lstrip().startswith(">"):
                    stripped = re.sub(r"^\s*>\s?", "", lines[i], count=1)
                    body.append(stripped)
                    i += 1
                if out and out[-1].strip():
                    out.append("")
                header = f'!!! {kind} "{title}"' if title else f"!!! {kind}"
                out.append(header)
                if not body:
                    out.append("    ")
                else:
                    for bline in body:
                        out.append(f"    {bline}" if bline else "")
                if i < n and lines[i].strip():
                    out.append("")
                continue

        out.append(line)
        i += 1

    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + suffix


def _split_md_target(raw: str) -> tuple[str, str]:
    """Split a Markdown link target into (url_part, optional_title_suffix)."""
    s = raw.strip()
    if s.startswith("<"):
        end = s.find(">")
        if end != -1:
            return s[1:end], s[end + 1 :]
    m = re.match(r'^(\S+)(\s+["\'].*["\'])$', s)
    if m:
        return m.group(1), m.group(2)
    return s, ""


def _resolve_target(
    raw_url: str,
    *,
    is_image: bool,
    src_repo_rel: str,
    dst_docs_rel: str,
    repo_to_staged: dict[str, str],
    staged_paths: set[str],
    root: Path,
    git_ref: str,
    repo_slug: str,
) -> str:
    url = raw_url.strip()
    if not url or url.startswith("#") or SCHEME_RE.match(url):
        return raw_url

    path_part, has_hash, fragment = url.partition("#")
    frag_suffix = f"#{fragment}" if has_hash else ""
    if not path_part:
        return raw_url

    # For files authored natively inside docs/portal/, keep clean staged relative links intact
    # (supporting both Markdown source-dir paths and MkDocs directory-URL paths such as
    # ../laws/ from leaderboard.md -> /leaderboard/index.html).
    if src_repo_rel.startswith("docs/portal/"):
        base_dirs = [posixpath.dirname(dst_docs_rel)]
        if dst_docs_rel.endswith(".md") and not (
            dst_docs_rel == "index.md" or dst_docs_rel.endswith("/index.md")
        ):
            base_dirs.append(dst_docs_rel.removesuffix(".md"))
        for base_dir in base_dirs:
            cand = posixpath.normpath(posixpath.join(base_dir, path_part))
            if (
                cand in staged_paths
                or f"{cand.rstrip('/')}/index.md" in staged_paths
                or f"{cand.rstrip('/')}.md" in staged_paths
            ):
                return raw_url

    src_dir = posixpath.dirname(src_repo_rel)
    resolved_repo = re.sub(
        r"^(?:\./)+", "", posixpath.normpath(posixpath.join(src_dir, path_part))
    ).lstrip("/")

    if resolved_repo.startswith("../"):
        return raw_url

    study_links = HISTORICAL_STUDY_LINKS.get(src_repo_rel)
    if study_links and resolved_repo in study_links:
        git_ref = study_links[resolved_repo]

    # GitHub source-line anchors (#L60-L77) only resolve on GitHub's blob viewer.
    if fragment and LINE_ANCHOR_RE.fullmatch(fragment):
        return f"https://github.com/{repo_slug}/blob/{git_ref}/{resolved_repo}{frag_suffix}"

    # Direct match to a staged file (Markdown, SVG, PNG, etc.)
    staged_target = repo_to_staged.get(resolved_repo)
    if staged_target is None:
        staged_target = repo_to_staged.get(posixpath.join(resolved_repo, "README.md"))

    if staged_target is not None:
        dst_dir = posixpath.dirname(dst_docs_rel) or "."
        rel = posixpath.relpath(staged_target, start=dst_dir)
        return f"{rel}{frag_suffix}"

    # Fallback: rewrite to canonical GitHub blob/tree/raw URL so MkDocs --strict has zero broken links
    fs_path = root / resolved_repo
    if is_image and fs_path.is_file():
        return f"https://raw.githubusercontent.com/{repo_slug}/{git_ref}/{resolved_repo}"
    if fs_path.is_dir():
        return f"https://github.com/{repo_slug}/tree/{git_ref}/{resolved_repo}{frag_suffix}"
    return f"https://github.com/{repo_slug}/blob/{git_ref}/{resolved_repo}{frag_suffix}"


def _rewrite_line(
    line: str,
    *,
    src_repo_rel: str,
    dst_docs_rel: str,
    repo_to_staged: dict[str, str],
    staged_paths: set[str],
    root: Path,
    git_ref: str,
    repo_slug: str,
) -> str:
    m_ref = REF_DEF_RE.match(line)
    if m_ref:
        prefix, raw_target, tail = m_ref.group(1), m_ref.group(2), m_ref.group(3)
        url_part, title_suffix = _split_md_target(raw_target)
        new_url = _resolve_target(
            url_part,
            is_image=False,
            src_repo_rel=src_repo_rel,
            dst_docs_rel=dst_docs_rel,
            repo_to_staged=repo_to_staged,
            staged_paths=staged_paths,
            root=root,
            git_ref=git_ref,
            repo_slug=repo_slug,
        )
        return f"{prefix}{new_url}{title_suffix}{tail}"

    def _repl(match: re.Match) -> str:
        if match.group("inline_code") is not None:
            return match.group("inline_code")
        if match.group("details") is not None:
            # GitHub parses Markdown inside <details>. Python-Markdown's
            # md_in_html extension needs an explicit opt-in for these blocks.
            return f'{match.group("details")} markdown="1">'
        if match.group("anchor_name") is not None:
            return f'<a id="{match.group("anchor_val")}">'
        if match.group("md_label") is not None:
            label = match.group("md_label")
            raw_inner = match.group("md_target")
            is_image = label.startswith("!")
            url_part, title_suffix = _split_md_target(raw_inner)
            if (
                src_repo_rel == "reports/forge/studies/NO_OUTPUT_NOISE_REFERENCE_V1.md"
                and url_part == "../../scientific-calibration-2026-09-30.md"
            ):
                # This handoff has no recorded version to link to in the repository.
                return f"{label[1:-1]} (not included in this repository)"
            new_url = _resolve_target(
                url_part,
                is_image=is_image,
                src_repo_rel=src_repo_rel,
                dst_docs_rel=dst_docs_rel,
                repo_to_staged=repo_to_staged,
                staged_paths=staged_paths,
                root=root,
                git_ref=git_ref,
                repo_slug=repo_slug,
            )
            return f"{label}({new_url}{title_suffix})"
        if match.group("html_prefix") is not None:
            prefix = match.group("html_prefix")
            quote = match.group("html_q")
            target = match.group("html_target")
            is_image = prefix.lower().startswith("<img")
            new_url = _resolve_target(
                target,
                is_image=is_image,
                src_repo_rel=src_repo_rel,
                dst_docs_rel=dst_docs_rel,
                repo_to_staged=repo_to_staged,
                staged_paths=staged_paths,
                root=root,
                git_ref=git_ref,
                repo_slug=repo_slug,
            )
            return f"{prefix}{quote}{new_url}{quote}"
        return match.group(0)

    return LINE_TOKEN_RE.sub(_repl, line)


def _convert_gh_backtick_math_line(line: str) -> str:
    """Convert GitHub inline math $`...`$ to standard $...$ for MkDocs arithmatex.

    Preserves regular inline code spans (including literal ``$`x`$`` inside double backticks).
    """
    if "$`" not in line:
        return line
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            ticks = j - i
            k = j
            found = -1
            while k < n:
                if line[k] == "`":
                    m = k
                    while m < n and line[m] == "`":
                        m += 1
                    if m - k == ticks:
                        found = m
                        break
                    k = m
                else:
                    k += 1
            if found != -1:
                # Check whether this backtick span is GitHub $`...`$ inline math
                # (single backtick pair wrapped by unescaped single '$' on both sides).
                bs = 0
                idx_bs = i - 2
                while idx_bs >= 0 and line[idx_bs] == "\\":
                    bs += 1
                    idx_bs -= 1
                is_gh_math = (
                    ticks == 1
                    and i >= 1
                    and line[i - 1] == "$"
                    and not (i >= 2 and line[i - 2] == "$")
                    and (bs % 2 == 0)
                    and found < n
                    and line[found] == "$"
                    and not (found + 1 < n and line[found + 1] == "$")
                )
                if is_gh_math:
                    inner = line[j : found - ticks]
                    # Keep the already-appended leading '$', append inner + trailing '$'
                    out.append(inner)
                    out.append("$")
                    i = found + 1
                    continue
                out.append(line[i:found])
                i = found
                continue
            out.append(line[i:j])
            i = j
            continue
        out.append(line[i])
        i += 1
    return "".join(out)


def convert_github_backtick_math(text: str) -> str:
    """Convert GitHub's $`...`$ inline math spans to $...$ outside fenced code blocks."""
    if "$`" not in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in lines:
        m_fence = FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(2)
            if not in_fence:
                if not (marker[0] == "`" and "`" in m_fence.group(3)):
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not m_fence.group(3).strip():
                in_fence = False
            out.append(line)
            continue
        out.append(line if in_fence else _convert_gh_backtick_math_line(line))
    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + suffix


def transform_markdown(
    text: str,
    *,
    src_repo_rel: str,
    dst_docs_rel: str,
    repo_to_staged: dict[str, str],
    staged_paths: set[str],
    root: Path,
    git_ref: str = DEFAULT_GIT_REF,
    repo_slug: str = REPO_SLUG,
) -> str:
    """Apply GitHub Alert conversion, $`...`$ -> $...$, <a name> -> <a id>, and smart relative link rewriting."""
    converted = convert_github_backtick_math(convert_github_alerts(text))
    lines = converted.splitlines()
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        m_fence = FENCE_RE.match(line)
        if m_fence:
            marker = m_fence.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not m_fence.group(3).strip():
                in_fence = False
            out.append(line)
            continue

        if in_fence:
            out.append(line)
            continue

        out.append(
            _rewrite_line(
                line,
                src_repo_rel=src_repo_rel,
                dst_docs_rel=dst_docs_rel,
                repo_to_staged=repo_to_staged,
                staged_paths=staged_paths,
                root=root,
                git_ref=git_ref,
                repo_slug=repo_slug,
            )
        )

    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + suffix


# ---------------------------------------------------------------------------
# Generated Fallback / Index Pages
# ---------------------------------------------------------------------------


def _extract_h1(path: Path, fallback: str) -> str:
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:40]:
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                title = re.sub(r"`([^`]+)`", r"\1", title)
                return title
    except OSError:
        pass
    return fallback


def _render_laws_hub_fallback(
    laws_reg: dict,
    audit_files: list[tuple[str, str]],
    *,
    has_theory_laws: bool = False,
    has_theory_learnings: bool = False,
    has_capabilities_doc: bool = False,
    has_legacy_doc: bool = False,
) -> str:
    epigraph = laws_reg.get("epigraph") or FALLBACK_LAWS_REGISTRY["epigraph"]
    note = laws_reg.get("epistemic_note") or FALLBACK_LAWS_REGISTRY["epistemic_note"]
    doc_path = str(laws_reg.get("doc_path") or "docs/theory-laws.md")
    available_docs = {
        "docs/theory-laws.md": has_theory_laws,
        "docs/four-laws.md": has_legacy_doc,
    }

    def section_link(label: str, anchor: str) -> str:
        if not available_docs.get(doc_path):
            return "—"
        fragment = f"#{anchor}" if anchor else ""
        return f"[{label}]({Path(doc_path).name}{fragment})"

    references = []
    if has_theory_laws:
        references.append("[Working theory of adversarial learning](theory-laws.md)")
    if has_theory_learnings:
        references.append("[GAN stabilization findings and open questions](theory-learnings.md)")
    if has_capabilities_doc:
        references.append("[Problem-side capabilities](capabilities.md)")
    lines = [
        '<a id="explore-by-laws"></a>',
        "",
        "# Experiments, capabilities and working theory",
        "",
        "A critic that memorizes a small training set can still produce convincing training curves. "
        "An isolating experiment checks where the prediction fails. Its controls can reveal a "
        "missing capability or motivate a revision to the working theory.",
        "",
        f'> *"{epigraph}"*',
        "",
        '!!! info "Working theory"',
        f"    {note}",
        "",
        " · ".join(references),
        "",
        "## Current Law Taxonomy",
        "",
        "| Law | Domain Level | Fundamental Question | Formalization |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for law in laws_reg.get("laws", []):
        anchor = law.get("doc_anchor") or ""
        link = section_link(f"Read {law.get('short_label', law['id'])}", anchor)
        lines.append(
            f"| **{law.get('short_label', law['id'])}** | {law.get('title', '')} | {law.get('question', '')} | {link} |"
        )
        for sub in law.get("sub_laws", []) or []:
            sub_anchor = sub.get("doc_anchor") or anchor
            sub_link = section_link("Section", sub_anchor)
            lines.append(
                f"| ↳ `{sub.get('short_label', sub['id'])}` | {sub.get('title', '')} | *Sub-law of {law.get('short_label', law['id'])}* | {sub_link} |"
            )
    if audit_files:
        lines += [
            "",
            "## Mathematical Audits (`P0`–`P10`)",
            "",
            "Browse the [Audit Overview](audit/index.md) or jump directly to any track:",
            "",
        ]
        for title, rel in audit_files:
            if rel == "laws/audit/index.md":
                continue
            sub_rel = posixpath.relpath(rel, start="laws")
            lines.append(f"- [{title}]({sub_rel})")
    lines.append("")
    return "\n".join(lines)


def _render_families_index(
    active_entries: list[tuple[str, str, dict | None]],
    historical_entries: list[tuple[str, str]],
) -> str:
    lines = [
        "# Recipe Families",
        "",
        "Each family report records the selected recipe's mathematical formulation, update loop, law mechanisms, training details, and full per-task Forge receipts.",
        "",
        "## Active Selected Families",
        "",
        "| Family | Candidate | Full-Suite PASS | Full-Suite FAIL | View Total | Status |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for title, rel, meta in active_entries:
        sub_rel = posixpath.relpath(rel, start="families")
        if meta:
            fs = meta.get("full_suite") or {}
            tot = meta.get("total_view_requirements") or {}
            status = "Stale" if meta.get("stale") else "Current"
            lines.append(
                f"| **[{title}]({sub_rel})** | `{meta.get('candidate_id') or '—'}` | "
                f"{fs.get('pass', 0)}/{fs.get('total', 0)} | {fs.get('fail', 0)} | "
                f"{tot.get('pass', 0)}/{tot.get('total', 0)} | {status} |"
            )
        else:
            lines.append(f"| **[{title}]({sub_rel})** | — | — | — | — | Active |")

    if historical_entries:
        lines += [
            "",
            "## Historical & Ablation Families",
            "",
            "Archived configurations and structural ablations preserved under their exact original evidence identities:",
            "",
        ]
        for title, rel in historical_entries:
            sub_rel = posixpath.relpath(rel, start="families")
            lines.append(f"- [{title}]({sub_rel})")
    lines.append("")
    return "\n".join(lines)


def _render_experiments_fallback(leaderboard_payload: dict, root: Path) -> str:
    task_defs = leaderboard_payload.get("task_definitions") or []
    problems_path = root / "reports/forge/problems.md"
    problem_anchors: set[str] = set()
    if problems_path.is_file():
        problem_anchors = set(
            re.findall(r'<a\s+(?:name|id)=["\']([^"\']+)["\']', problems_path.read_text(encoding="utf-8", errors="replace"))
        )
    lines = [
        "# Forge Experiment Atlas",
        "",
        "Every Forge experiment executes through the public `particlegan` API under deterministic initialization, protocol seed `0`, and explicit numerical pass/fail gates.",
        "",
        "See also the [Unresolved Training Problems](../studies/problems.md) catalogue and the [Interactive Leaderboard](../leaderboard.md).",
        "",
        "| Task | Tier | Role | Full Suite | Summary |",
        "| :--- | :---: | :--- | :---: | :--- |",
    ]
    for td in sorted(task_defs, key=lambda d: (d.get("tier", 99), d.get("task_id", ""))):
        tid = td.get("task_id", "")
        tier = td.get("tier", 0)
        role = td.get("role", "required")
        in_fs = "Yes" if td.get("in_full_suite") else "—"
        summary = (td.get("summary") or "Declared Forge benchmark task.").replace("|", "\\|")
        task_cell = f"[`{tid}`](../studies/problems.md#{tid})" if tid in problem_anchors else f"`{tid}`"
        lines.append(f"| {task_cell} | T{tier} | `{role}` | {in_fs} | {summary} |")
    lines.append("")
    return "\n".join(lines)


def _render_studies_index(
    study_entries: list[tuple[str, str]],
    axiom_entries: list[tuple[str, str]] | None = None,
) -> str:
    lines = [
        "# Studies & Unresolved Problems",
        "",
        "- **[Unresolved Training Problems](problems.md)** — Outstanding Forge tasks, held failures, diagnoses, and cross-family recorded outcomes.",
        "",
    ]
    if axiom_entries:
        lines += [
            "## Axiom Family (`axiom-v4`)",
            "",
        ]
        for title, rel in axiom_entries:
            sub_rel = posixpath.relpath(rel, start="studies")
            lines.append(f"- [{title}]({sub_rel})")
        lines.append("")
    lines += [
        "## Research Studies",
        "",
    ]
    for title, rel in study_entries:
        sub_rel = posixpath.relpath(rel, start="studies")
        lines.append(f"- [{title}]({sub_rel})")
    lines.append("")
    return "\n".join(lines)


def _render_reference_index(ref_entries: list[tuple[str, str]]) -> str:
    lines = [
        "# Reference Documentation",
        "",
        "Core API specifications, initialization contracts, input-domain walkthroughs, and Forge experimentation methodology.",
        "",
    ]
    for title, rel in ref_entries:
        sub_rel = posixpath.relpath(rel, start="reference")
        lines.append(f"- [{title}]({sub_rel})")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deterministic YAML Emitter (zero third-party deps, preserves !!python/name)
# ---------------------------------------------------------------------------


def _yaml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _emit_nav_yaml(items: list, indent: int = 2) -> list[str]:
    lines: list[str] = []
    prefix = " " * indent
    for item in items:
        if isinstance(item, str):
            lines.append(f"{prefix}- {_yaml_quote(item)}")
        elif isinstance(item, dict):
            for key, val in item.items():
                if isinstance(val, str):
                    lines.append(f"{prefix}- {_yaml_quote(key)}: {_yaml_quote(val)}")
                elif isinstance(val, list):
                    lines.append(f"{prefix}- {_yaml_quote(key)}:")
                    lines.extend(_emit_nav_yaml(val, indent=indent + 4))
    return lines


def _render_resolved_mkdocs_yml(
    base_mkdocs_yml: Path,
    *,
    docs_dir: Path,
    site_dir: Path,
    nav: list,
) -> str:
    raw = base_mkdocs_yml.read_text(encoding="utf-8")
    # Strip top-level docs_dir, site_dir, and nav sections cleanly while preserving !!python/name tags
    out_lines: list[str] = []
    skip_nav = False
    for line in raw.splitlines():
        if skip_nav:
            if line and not line[0].isspace():
                skip_nav = False
            else:
                continue
        if re.match(r"^(docs_dir|site_dir)\s*:", line):
            continue
        if re.match(r"^nav\s*:", line):
            skip_nav = True
            continue
        out_lines.append(line)

    while out_lines and not out_lines[-1].strip():
        out_lines.pop()

    out_lines += [
        "",
        f"docs_dir: {_yaml_quote(str(docs_dir.resolve()))}",
        f"site_dir: {_yaml_quote(str(site_dir.resolve()))}",
        "",
        "nav:",
        *_emit_nav_yaml(nav, indent=2),
        "",
    ]
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Main Staging Orchestrator
# ---------------------------------------------------------------------------


def stage_docs_site(
    root: Path,
    *,
    build_dir: Path,
    site_dir: Path,
    git_ref: str = DEFAULT_GIT_REF,
    prefer_stdlib_leaderboard: bool = False,
) -> dict:
    """Stage all portal sources into ``build_dir`` without mutating the repository."""
    root = Path(root).resolve()
    build_dir = Path(build_dir).resolve()
    site_dir = Path(site_dir).resolve()
    docs_dir = build_dir / "docs"

    if build_dir.exists():
        shutil.rmtree(build_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build leaderboard.json snapshot first (offline, deterministic)
    leaderboard_payload = build_portal_leaderboard_payload(
        root, prefer_stdlib=prefer_stdlib_leaderboard
    )
    lb_out = docs_dir / "assets/data/leaderboard.json"
    lb_out.parent.mkdir(parents=True, exist_ok=True)
    lb_out.write_text(
        json.dumps(leaderboard_payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # 2. Discover all files to stage: map repo_rel -> staged_rel
    markdown_map: dict[str, str] = {}
    binary_map: dict[str, str] = {}

    def _add_md(repo_rel: str, staged_rel: str) -> None:
        if (root / repo_rel).is_file():
            markdown_map[repo_rel] = staged_rel

    def _add_bin(repo_rel: str, staged_rel: str) -> None:
        if (root / repo_rel).is_file():
            binary_map[repo_rel] = staged_rel

    # Portal sources + hero
    _add_md("docs/portal/index.md", "index.md")
    _add_md("docs/portal/leaderboard.md", "leaderboard.md")
    _add_md("docs/forge-hill-climb-process.md", "research-loop/index.md")
    portal_assets = root / "docs/portal/assets"
    if portal_assets.is_dir():
        for asset in sorted(portal_assets.rglob("*")):
            if asset.is_file():
                rel = asset.relative_to(root).as_posix()
                dst = asset.relative_to(root / "docs/portal").as_posix()
                binary_map[rel] = dst
    _add_bin("docs/media/readme/particlegan-hero.png", "assets/images/particlegan-hero.png")

    # Canonical Leaderboard Markdown
    _add_md("reports/forge/technique-inventory.md", "technique-inventory.md")

    # Laws Hub + Canonical Theory/Learnings + Capabilities Guide + Legacy Four-Laws Stub + Audits
    has_laws_hub = (root / "reports/forge/LAWS_HUB.md").is_file()
    if has_laws_hub:
        _add_md("reports/forge/LAWS_HUB.md", "laws/index.md")
    _add_md("docs/theory-laws.md", "laws/theory-laws.md")
    _add_md("docs/theory-learnings.md", "laws/theory-learnings.md")
    _add_md("docs/forge-capabilities.md", "laws/capabilities.md")
    _add_md("docs/four-laws.md", "laws/four-laws.md")

    # The conceptual guide lives under laws/. The per-capability evidence
    # pages have stable URLs shared with the Space and the family matrix.
    capability_dir = root / "reports/forge/capabilities"
    capability_entries: list[tuple[str, str]] = []
    for md in sorted(capability_dir.glob("*.md")):
        dst = "capabilities/index.md" if md.name == "README.md" else f"capabilities/{md.name}"
        markdown_map[md.relative_to(root).as_posix()] = dst
        if md.name != "README.md":
            capability_entries.append((_extract_h1(md, md.stem), dst))

    audit_dir = root / "reports/four-laws-audit"
    audit_entries: list[tuple[str, str]] = []
    if audit_dir.is_dir():
        audit_mds = sorted(audit_dir.glob("*.md"))
        for md in audit_mds:
            rel = md.relative_to(root).as_posix()
            dst = "laws/audit/index.md" if md.name == "README.md" else f"laws/audit/{md.name}"
            markdown_map[rel] = dst

        def _audit_sort_key(path: Path) -> tuple[int, int, str]:
            if path.name == "README.md":
                return (0, 0, path.name)
            m = AUDIT_P_RE.match(path.name)
            if m:
                return (2, int(m.group(1)), path.name)
            return (1, 0, path.name)

        for md in sorted(audit_mds, key=_audit_sort_key):
            dst = "laws/audit/index.md" if md.name == "README.md" else f"laws/audit/{md.name}"
            audit_entries.append((_extract_h1(md, md.stem), dst))

    # Families + family assets
    fam_dir = root / "reports/forge/families"
    fam_assets_dir = fam_dir / "assets"
    if fam_assets_dir.is_dir():
        for asset in sorted(fam_assets_dir.rglob("*")):
            if asset.is_file():
                rel = asset.relative_to(root).as_posix()
                dst = f"families/assets/{asset.relative_to(fam_assets_dir).as_posix()}"
                binary_map[rel] = dst

    family_meta_by_id = {f["id"]: f for f in leaderboard_payload.get("families", []) if isinstance(f, dict)}
    priority_active_ids = [
        "unified",
        "axiom",
        "minimal",
        "rhbi",
        "empf",
        "bispf",
        "bcap-pure",
        "bcap-dualnorm",
        "atlas",
        "e22",
        "release07-gan-v3",
        "k3p",
        "ka2",
        "r1r2",
    ]
    selected_id_set = set(family_meta_by_id) | {"minimal", "bcap-dualnorm"}
    active_family_entries: list[tuple[str, str, dict | None]] = []
    historical_family_entries: list[tuple[str, str]] = []

    if fam_dir.is_dir():
        fam_files = {p.stem: p for p in sorted(fam_dir.glob("*.md"))}
        for stem, p in fam_files.items():
            markdown_map[p.relative_to(root).as_posix()] = f"families/{p.name}"

        ordered_active = [fid for fid in priority_active_ids if fid in fam_files]
        for fid in sorted(selected_id_set):
            if fid in fam_files and fid not in ordered_active:
                ordered_active.append(fid)

        for fid in ordered_active:
            p = fam_files[fid]
            meta = family_meta_by_id.get(fid)
            title = (meta.get("label") if meta else None) or _extract_h1(p, fid)
            active_family_entries.append((title, f"families/{p.name}", meta))

        for fid in sorted(fam_files):
            if fid in ordered_active:
                continue
            p = fam_files[fid]
            historical_family_entries.append((_extract_h1(p, fid), f"families/{p.name}"))

    # Experiments (real per-experiment pages when merged, graceful fallback otherwise)
    exp_dir = root / "reports/forge/experiments"
    has_exp_dir = exp_dir.is_dir() and (exp_dir / "README.md").is_file()
    experiment_entries: list[tuple[str, str]] = []
    if has_exp_dir:
        for md in sorted(exp_dir.glob("*.md")):
            rel = md.relative_to(root).as_posix()
            dst = "experiments/index.md" if md.name == "README.md" else f"experiments/{md.name}"
            markdown_map[rel] = dst
            if md.name != "README.md":
                experiment_entries.append((_extract_h1(md, md.stem), dst))
        exp_assets = exp_dir / "assets"
        if exp_assets.is_dir():
            for asset in sorted(exp_assets.rglob("*.svg")):
                if asset.is_file():
                    rel = asset.relative_to(root).as_posix()
                    dst = f"experiments/assets/{asset.relative_to(exp_assets).as_posix()}"
                    binary_map[rel] = dst

    # Studies, Axiom Family reports & Problems
    _add_md("reports/forge/problems.md", "studies/problems.md")
    axiom_dir = root / "reports/axiom"
    axiom_entries: list[tuple[str, str]] = []
    if axiom_dir.is_dir():
        axiom_order = ("axiom-study.md", "design-spec.md", "four-laws-benchmark.md", "gap-analysis.md")
        axiom_mds = sorted(
            axiom_dir.glob("*.md"),
            key=lambda p: (axiom_order.index(p.name) if p.name in axiom_order else 99, p.name),
        )
        for md in axiom_mds:
            rel = md.relative_to(root).as_posix()
            dst = f"studies/axiom/{md.name}"
            markdown_map[rel] = dst
            axiom_entries.append((_extract_h1(md, md.stem), dst))
    studies_dir = root / "reports/forge/studies"
    study_entries: list[tuple[str, str]] = []
    if studies_dir.is_dir():
        for md in sorted(studies_dir.glob("*.md")):
            rel = md.relative_to(root).as_posix()
            dst = f"studies/{md.name}"
            markdown_map[rel] = dst
            study_entries.append((_extract_h1(md, md.stem), dst))

    # Reference docs
    reference_specs = [
        ("docs/api.md", "reference/api.md", "API Reference"),
        ("docs/initialization.md", "reference/initialization.md", "Repeatable Initialization"),
        ("docs/discrete-and-continuous-outputs.md", "reference/discrete-and-continuous-outputs.md", "Discrete & Continuous Outputs"),
        ("docs/bispf-input-domains.md", "reference/bispf-input-domains.md", "BISPF Input Domains"),
        ("docs/e22.md", "reference/e22.md", "E22 Policy"),
        ("docs/atlas.md", "reference/atlas.md", "Atlas Guide"),
        ("docs/leaderboard-refresh.md", "reference/leaderboard-refresh.md", "Leaderboard Refresh Runbook"),
        ("RESEARCH_GLOSSARY.md", "reference/glossary.md", "Research Glossary"),
        ("EXPERIMENTATION.md", "reference/experimentation.md", "Experimentation Guide"),
    ]
    ref_entries: list[tuple[str, str]] = []
    for src_rel, dst_rel, label in reference_specs:
        if (root / src_rel).is_file():
            markdown_map[src_rel] = dst_rel
            ref_entries.append((label, dst_rel))

    # Full lookup map for smart link rewriting
    repo_to_staged: dict[str, str] = {**markdown_map, **binary_map}
    staged_paths: set[str] = set(repo_to_staged.values()) | {
        "assets/data/leaderboard.json",
        "laws/index.md",
        "families/index.md",
        "experiments/index.md",
        "studies/index.md",
        "reference/index.md",
    }

    # 3. Copy binary/static assets
    for src_rel, dst_rel in sorted(binary_map.items()):
        dst = docs_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / src_rel, dst)

    # 4. Transform and write staged Markdown files
    for src_rel, dst_rel in sorted(markdown_map.items()):
        raw_text = (root / src_rel).read_text(encoding="utf-8", errors="replace")
        staged_text = transform_markdown(
            raw_text,
            src_repo_rel=src_rel,
            dst_docs_rel=dst_rel,
            repo_to_staged=repo_to_staged,
            staged_paths=staged_paths,
            root=root,
            git_ref=git_ref,
            repo_slug=REPO_SLUG,
        )
        dst = docs_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(staged_text, encoding="utf-8")

    # 5. Write generated index/fallback pages where needed
    if not has_laws_hub:
        laws_reg = load_laws_registry(root)
        (docs_dir / "laws").mkdir(parents=True, exist_ok=True)
        (docs_dir / "laws/index.md").write_text(
            _render_laws_hub_fallback(
                laws_reg,
                audit_entries,
                has_theory_laws=(docs_dir / "laws/theory-laws.md").is_file(),
                has_theory_learnings=(docs_dir / "laws/theory-learnings.md").is_file(),
                has_capabilities_doc=(docs_dir / "laws/capabilities.md").is_file(),
                has_legacy_doc=(docs_dir / "laws/four-laws.md").is_file(),
            ),
            encoding="utf-8",
        )

    (docs_dir / "families").mkdir(parents=True, exist_ok=True)
    (docs_dir / "families/index.md").write_text(
        _render_families_index(active_family_entries, historical_family_entries), encoding="utf-8"
    )

    if not has_exp_dir:
        (docs_dir / "experiments").mkdir(parents=True, exist_ok=True)
        (docs_dir / "experiments/index.md").write_text(
            _render_experiments_fallback(leaderboard_payload, root), encoding="utf-8"
        )

    (docs_dir / "studies").mkdir(parents=True, exist_ok=True)
    (docs_dir / "studies/index.md").write_text(
        _render_studies_index(study_entries, axiom_entries), encoding="utf-8"
    )

    (docs_dir / "reference").mkdir(parents=True, exist_ok=True)
    (docs_dir / "reference/index.md").write_text(
        _render_reference_index(ref_entries), encoding="utf-8"
    )

    # 6. Build dynamic navigation tree
    laws_nav: list = ["laws/index.md"]
    if (docs_dir / "laws/theory-laws.md").is_file():
        laws_nav.append({"Working theory of adversarial learning": "laws/theory-laws.md"})
    if (docs_dir / "laws/theory-learnings.md").is_file():
        laws_nav.append({"GAN stabilization findings and open questions": "laws/theory-learnings.md"})
    if (docs_dir / "laws/capabilities.md").is_file():
        laws_nav.append({"How capability tests work": "laws/capabilities.md"})
    capability_nav: list = []
    if (docs_dir / "capabilities/index.md").is_file():
        capability_nav.append("capabilities/index.md")
    capability_nav.extend({title: rel} for title, rel in sorted(capability_entries))
    if capability_nav:
        laws_nav.append({"Capabilities by question": capability_nav})
    if audit_entries:
        audit_subnav: list = []
        if (docs_dir / "laws/audit/index.md").is_file():
            audit_subnav.append("laws/audit/index.md")
        for title, rel in audit_entries:
            if rel != "laws/audit/index.md":
                audit_subnav.append({title: rel})
        laws_nav.append({"Mathematical Audits (P0–P10)": audit_subnav})

    families_nav: list = ["families/index.md"]
    if active_family_entries:
        families_nav.append(
            {
                "Active Selected Families": [
                    {title: rel} for title, rel, _ in active_family_entries
                ]
            }
        )
    if historical_family_entries:
        families_nav.append(
            {
                "Historical & Ablation Families": [
                    {title: rel} for title, rel in historical_family_entries
                ]
            }
        )

    experiments_nav: list = ["experiments/index.md"]
    if experiment_entries:
        experiments_nav.append(
            {"All Experiments": [{title: rel} for title, rel in experiment_entries]}
        )

    studies_nav: list = ["studies/index.md"]
    if (docs_dir / "studies/problems.md").is_file():
        studies_nav.append({"Unresolved Training Problems": "studies/problems.md"})
    if axiom_entries:
        studies_nav.append({"Axiom Family (v4)": [{title: rel} for title, rel in axiom_entries]})
    if study_entries:
        studies_nav.append({"Research Studies": [{title: rel} for title, rel in study_entries]})

    reference_nav: list = ["reference/index.md"] + [{label: rel} for label, rel in ref_entries]

    leaderboard_nav: list = [{"Interactive Leaderboard & Pareto": "leaderboard.md"}]
    if (docs_dir / "technique-inventory.md").is_file():
        leaderboard_nav.append({"Canonical Forge Leaderboard": "technique-inventory.md"})

    nav = [{"Home": "index.md"}]
    if (docs_dir / "research-loop/index.md").is_file():
        nav.append({"Research loop": "research-loop/index.md"})
    nav.extend([
        {"Leaderboard": leaderboard_nav},
        {"Theory and capabilities": laws_nav},
        {"Families": families_nav},
        {"Experiments": experiments_nav},
        {"Studies": studies_nav},
        {"Reference": reference_nav},
    ])

    # 7. Write resolved <build-dir>/mkdocs.yml
    resolved_yml = build_dir / "mkdocs.yml"
    resolved_yml.write_text(
        _render_resolved_mkdocs_yml(
            root / "mkdocs.yml", docs_dir=docs_dir, site_dir=site_dir, nav=nav
        ),
        encoding="utf-8",
    )

    return {
        "build_dir": str(build_dir),
        "docs_dir": str(docs_dir),
        "site_dir": str(site_dir),
        "mkdocs_yml": str(resolved_yml),
        "staged_markdown_count": len(markdown_map),
        "staged_asset_count": len(binary_map),
        "active_families": len(active_family_entries),
        "historical_families": len(historical_family_entries),
        "experiments_count": len(experiment_entries),
        "studies_count": len(study_entries),
        "leaderboard_json": str(lb_out),
    }


def _resolve_mkdocs_command(mkdocs_bin: str | None) -> list[str]:
    if mkdocs_bin:
        return [mkdocs_bin]
    found = shutil.which("mkdocs")
    if found:
        return [found]
    return [sys.executable, "-m", "mkdocs"]


def main(argv: list[str] | None = None) -> int:
    default_tmp = Path(tempfile.gettempdir())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root directory")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=default_tmp / "particlegan-docs-build",
        help="Temporary staging directory for assembled docs/ and resolved mkdocs.yml",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=default_tmp / "particlegan-docs-site",
        help="Output directory for compiled MkDocs HTML site",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --strict to mkdocs build (default: True)",
    )
    parser.add_argument("--serve", action="store_true", help="Launch mkdocs serve after staging")
    parser.add_argument(
        "--skip-mkdocs",
        action="store_true",
        help="Stage docs, leaderboard.json, and mkdocs.yml without invoking mkdocs",
    )
    parser.add_argument("--mkdocs-bin", type=str, default=None, help="Explicit mkdocs executable path")
    parser.add_argument("--git-ref", type=str, default=DEFAULT_GIT_REF, help="Git ref for external repo blob links")
    parser.add_argument(
        "--stdlib-leaderboard",
        action="store_true",
        help="Force zero-torch stdlib leaderboard snapshot builder",
    )
    args = parser.parse_args(argv)

    summary = stage_docs_site(
        args.root,
        build_dir=args.build_dir,
        site_dir=args.site_dir,
        git_ref=args.git_ref,
        prefer_stdlib_leaderboard=args.stdlib_leaderboard,
    )
    print(
        f"Staged ParticleGAN Research Portal: "
        f"{summary['staged_markdown_count']} markdown pages, "
        f"{summary['staged_asset_count']} assets, "
        f"{summary['active_families']} active + {summary['historical_families']} historical families, "
        f"{summary['studies_count']} studies -> {summary['build_dir']}"
    )

    if args.skip_mkdocs:
        return 0

    cmd = _resolve_mkdocs_command(args.mkdocs_bin)
    if args.serve:
        subprocess.run([*cmd, "serve", "-f", summary["mkdocs_yml"]], check=True)
    else:
        build_cmd = [*cmd, "build", "-f", summary["mkdocs_yml"], "--clean"]
        if args.strict:
            build_cmd.append("--strict")
        subprocess.run(build_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
