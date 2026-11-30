"""Data-driven registry for ParticleGAN's provisional, evolving learning laws.

Never hardcode law identifiers in renderers or validators: read them dynamically
from ``configs/forge/laws.json`` so laws may be refined, split, merged, or
replaced as mathematical and empirical evidence advances.

Supports both ``schema_version == 1`` (historical synthetic fixtures) and
``schema_version == 2`` (Aligned Laws 1-5 with ``variational_principle``,
``energy_policy``, ``legacy_aliases``, ``action_factor``, and ``supersedes``).
"""
from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
import re

from .contracts import read_json

LAWS_REGISTRY = Path("configs/forge/laws.json")
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2})
VALID_LAW_STATUSES = frozenset({"active", "provisional", "superseded", "merged", "deprecated"})
VALID_MECHANISM_STATUSES = ("addressed", "partial", "unaddressed", "not_applicable")
_LAW_ID = re.compile(r"[a-z][a-z0-9_-]*")
_ANCHOR = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _nonempty_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"laws registry: {label} must be nonempty text")
    return value


def _safe_relative_path(value, label: str) -> str:
    text = _nonempty_text(value, label)
    path = Path(text)
    if path.is_absolute() or "\\" in text or ".." in path.parts:
        raise ValueError(f"laws registry: {label} must be a repository-relative path")
    return text


def _validate_variational_principle(raw, action_factors: set[str]) -> dict:
    required = {"name", "equation_latex", "scope_note", "factors"}
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError(
            f"laws registry: variational_principle must have exact fields {sorted(required)}"
        )
    for field in ("name", "equation_latex", "scope_note"):
        _nonempty_text(raw[field], f"variational_principle.{field}")
    factors = raw["factors"]
    if not isinstance(factors, dict) or not factors:
        raise ValueError("laws registry: variational_principle.factors must be a nonempty object")
    for key, val in factors.items():
        _nonempty_text(key, "variational_principle.factors key")
        _nonempty_text(val, f"variational_principle.factors.{key}")
    missing = action_factors - set(factors)
    if missing:
        raise ValueError(
            f"laws registry: variational_principle.factors missing law action_factor(s): {sorted(missing)}"
        )
    return deepcopy(raw)


def _validate_energy_policy(raw) -> dict:
    required = {
        "telemetry_source",
        "primary_metric",
        "secondary_metrics",
        "cohort_isolated",
        "idle_baseline_required",
        "rate_miss_separate_from_collapse",
    }
    if not isinstance(raw, dict) or set(raw) != required:
        raise ValueError(
            f"laws registry: energy_policy must have exact fields {sorted(required)}"
        )
    _nonempty_text(raw["telemetry_source"], "energy_policy.telemetry_source")
    _nonempty_text(raw["primary_metric"], "energy_policy.primary_metric")
    sec = raw["secondary_metrics"]
    if not isinstance(sec, list) or not sec or not all(isinstance(x, str) and x.strip() for x in sec):
        raise ValueError("laws registry: energy_policy.secondary_metrics must be a nonempty string list")
    for flag in ("cohort_isolated", "idle_baseline_required", "rate_miss_separate_from_collapse"):
        if type(raw[flag]) is not bool:
            raise ValueError(f"laws registry: energy_policy.{flag} must be a boolean")
    return deepcopy(raw)


def _validate_sub_law(
    entry,
    seen_ids: set[str],
    parent_id: str,
    *,
    schema_version: int,
    superseded_pairs: list[tuple[str, str]],
) -> dict:
    required = (
        {"id", "short_label", "title", "doc_anchor", "supersedes"}
        if schema_version == 2
        else {"id", "short_label", "title", "doc_anchor"}
    )
    if not isinstance(entry, dict) or set(entry) != required:
        raise ValueError(
            f"laws registry: sub-law under {parent_id} must have exact fields {sorted(required)}"
        )
    sub_id = _nonempty_text(entry["id"], f"sub-law id under {parent_id}")
    if not _LAW_ID.fullmatch(sub_id):
        raise ValueError(f"laws registry: invalid sub-law id {sub_id!r}")
    if sub_id in seen_ids:
        raise ValueError(f"laws registry: duplicate law id {sub_id!r}")
    seen_ids.add(sub_id)
    _nonempty_text(entry["short_label"], f"sub-law {sub_id} short_label")
    _nonempty_text(entry["title"], f"sub-law {sub_id} title")
    anchor = _nonempty_text(entry["doc_anchor"], f"sub-law {sub_id} doc_anchor")
    if not _ANCHOR.fullmatch(anchor):
        raise ValueError(f"laws registry: invalid doc_anchor {anchor!r} for {sub_id}")
    if schema_version == 2:
        sup = entry["supersedes"]
        if not isinstance(sup, list):
            raise ValueError(f"laws registry: sub-law {sub_id} supersedes must be a list")
        seen_local: set[str] = set()
        for old_id in sup:
            old_text = _nonempty_text(old_id, f"sub-law {sub_id} supersedes entry")
            if not _LAW_ID.fullmatch(old_text):
                raise ValueError(f"laws registry: invalid superseded id {old_text!r} under {sub_id}")
            if old_text in seen_local:
                raise ValueError(f"laws registry: duplicate superseded id {old_text!r} under {sub_id}")
            seen_local.add(old_text)
            superseded_pairs.append((old_text, sub_id))
    return deepcopy(entry)


def _validate_legacy_aliases(
    raw_aliases,
    seen_ids: set[str],
    superseded_pairs: list[tuple[str, str]],
) -> dict[str, list[str]]:
    if not isinstance(raw_aliases, dict):
        raise ValueError("laws registry: legacy_aliases must be a JSON object")
    out: dict[str, list[str]] = {}
    for old_id, targets in raw_aliases.items():
        old_text = _nonempty_text(old_id, "legacy_aliases key")
        if not _LAW_ID.fullmatch(old_text):
            raise ValueError(f"laws registry: invalid legacy_alias id {old_text!r}")
        if old_text in seen_ids:
            raise ValueError(
                f"laws registry: legacy_alias {old_text!r} collides with active law/sub-law id"
            )
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"laws registry: legacy_aliases[{old_text!r}] must be a nonempty list")
        clean_targets: list[str] = []
        for target in targets:
            t_text = _nonempty_text(target, f"legacy_aliases[{old_text!r}] target")
            if t_text not in seen_ids:
                raise ValueError(
                    f"laws registry: legacy_alias {old_text!r} references unknown canonical id {t_text!r}"
                )
            if t_text not in clean_targets:
                clean_targets.append(t_text)
        out[old_text] = clean_targets

    for old_id, sub_id in superseded_pairs:
        if old_id in seen_ids:
            raise ValueError(
                f"laws registry: superseded id {old_id!r} under {sub_id} collides with active id"
            )
        if old_id not in out or sub_id not in out[old_id]:
            raise ValueError(
                f"laws registry: superseded id {old_id!r} under {sub_id} must map to {sub_id!r} in legacy_aliases"
            )
    return out


def _validate_registry_document(document: dict) -> dict:
    if not isinstance(document, dict):
        raise ValueError("laws registry must be a JSON object")
    schema_version = document.get("schema_version")
    if type(schema_version) is not int or schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"laws registry: schema_version must be one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )

    required_top = {
        "schema_version",
        "epistemic_status",
        "epigraph",
        "epistemic_note",
        "doc_path",
        "laws",
    }
    if schema_version == 2:
        required_top |= {"variational_principle", "energy_policy", "legacy_aliases"}
    if set(document) != required_top:
        raise ValueError(
            f"laws registry must contain exact top-level fields {sorted(required_top)}"
        )
    _nonempty_text(document["epistemic_status"], "epistemic_status")
    _nonempty_text(document["epigraph"], "epigraph")
    _nonempty_text(document["epistemic_note"], "epistemic_note")
    _safe_relative_path(document["doc_path"], "doc_path")
    laws = document["laws"]
    if not isinstance(laws, list) or not laws:
        raise ValueError("laws registry: laws must be a nonempty list")

    required_law = {
        "id",
        "short_label",
        "title",
        "domain_level",
        "question",
        "doc_anchor",
        "status",
        "sub_laws",
    }
    if schema_version == 2:
        required_law |= {"action_factor"}
    seen_ids: set[str] = set()
    action_factors: set[str] = set()
    superseded_pairs: list[tuple[str, str]] = []
    for law in laws:
        if not isinstance(law, dict) or set(law) != required_law:
            raise ValueError(
                f"laws registry: each law entry must have exact fields {sorted(required_law)}"
            )
        law_id = _nonempty_text(law["id"], "law id")
        if not _LAW_ID.fullmatch(law_id):
            raise ValueError(f"laws registry: invalid law id {law_id!r}")
        if law_id in seen_ids:
            raise ValueError(f"laws registry: duplicate law id {law_id!r}")
        seen_ids.add(law_id)
        for field in ("short_label", "title", "domain_level", "question"):
            _nonempty_text(law[field], f"law {law_id} {field}")
        if schema_version == 2:
            af = _nonempty_text(law["action_factor"], f"law {law_id} action_factor")
            if not _LAW_ID.fullmatch(af):
                raise ValueError(f"laws registry: invalid action_factor {af!r} for {law_id}")
            action_factors.add(af)
        anchor = _nonempty_text(law["doc_anchor"], f"law {law_id} doc_anchor")
        if not _ANCHOR.fullmatch(anchor):
            raise ValueError(f"laws registry: invalid doc_anchor {anchor!r} for {law_id}")
        status = _nonempty_text(law["status"], f"law {law_id} status")
        if status not in VALID_LAW_STATUSES:
            raise ValueError(
                f"laws registry: law {law_id} status {status!r} must be one of {sorted(VALID_LAW_STATUSES)}"
            )
        sub_laws = law["sub_laws"]
        if not isinstance(sub_laws, list):
            raise ValueError(f"laws registry: law {law_id} sub_laws must be a list")
        for sub in sub_laws:
            _validate_sub_law(
                sub,
                seen_ids,
                law_id,
                schema_version=schema_version,
                superseded_pairs=superseded_pairs,
            )

    if schema_version == 2:
        _validate_variational_principle(document["variational_principle"], action_factors)
        _validate_energy_policy(document["energy_policy"])
        _validate_legacy_aliases(document["legacy_aliases"], seen_ids, superseded_pairs)

    return deepcopy(document)


def load_laws(root: Path | str, load=None) -> dict | None:
    """Load and validate ``configs/forge/laws.json`` if present, else return None."""
    root = Path(root)
    path = root / LAWS_REGISTRY
    if not path.is_file():
        return None
    raw = load(LAWS_REGISTRY) if load is not None else read_json(path)
    return _validate_registry_document(raw)


def top_level_laws(root: Path | str, load=None) -> list[dict]:
    """Return ordered top-level law definitions from ``configs/forge/laws.json``."""
    registry = load_laws(root, load=load)
    return list(registry["laws"]) if registry is not None else []


def laws_by_status(
    root: Path | str,
    statuses: str | Iterable[str],
    load=None,
) -> list[dict]:
    """Return ordered top-level laws whose ``status`` matches ``statuses``."""
    allowed = {statuses} if isinstance(statuses, str) else set(statuses)
    if not allowed or not allowed.issubset(VALID_LAW_STATUSES):
        invalid = sorted(allowed - VALID_LAW_STATUSES)
        raise ValueError(
            f"laws registry: status filter {invalid or sorted(allowed)!r} "
            f"must be one of {sorted(VALID_LAW_STATUSES)}"
        )
    return [law for law in top_level_laws(root, load=load) if law["status"] in allowed]


def active_laws(root: Path | str, load=None) -> list[dict]:
    """Return ordered top-level laws with ``status == 'active'``."""
    return laws_by_status(root, "active", load=load)


def provisional_laws(root: Path | str, load=None) -> list[dict]:
    """Return ordered top-level laws with ``status == 'provisional'``."""
    return laws_by_status(root, "provisional", load=load)


def top_level_law_ids(root: Path | str, load=None) -> list[str]:
    """Return ordered top-level law identifiers from ``configs/forge/laws.json``."""
    return [law["id"] for law in top_level_laws(root, load=load)]


def all_law_ids(root: Path | str, load=None) -> list[str]:
    """Return all law and sub-law identifiers in declaration order."""
    ids: list[str] = []
    for law in top_level_laws(root, load=load):
        ids.append(law["id"])
        for sub in law["sub_laws"]:
            ids.append(sub["id"])
    return ids


def resolve_law_id(root: Path | str, law_id: str, load=None) -> list[str]:
    """Resolve an active canonical law/sub-law ID or a v1 legacy alias to canonical ID(s)."""
    registry = load_laws(root, load=load)
    if registry is None:
        raise ValueError(f"laws registry unavailable; cannot resolve law id {law_id!r}")
    active: set[str] = set()
    for law in registry["laws"]:
        active.add(law["id"])
        for sub in law["sub_laws"]:
            active.add(sub["id"])
    if law_id in active:
        return [law_id]
    aliases = registry.get("legacy_aliases") or {}
    if law_id in aliases:
        return list(aliases[law_id])
    raise ValueError(f"laws registry: unknown law or legacy alias id {law_id!r}")


def energy_policy(root: Path | str, load=None) -> dict | None:
    """Return the declared ``energy_policy`` block from schema-v2 ``laws.json``, or None."""
    registry = load_laws(root, load=load)
    if registry is None:
        return None
    policy = registry.get("energy_policy")
    return deepcopy(policy) if isinstance(policy, dict) else None


def validate_laws_registry(root: Path | str) -> dict:
    """Validate the evolving laws registry and verify its backing document path."""
    root = Path(root)
    if not (root / LAWS_REGISTRY).is_file():
        return {"status": "unavailable", "laws": 0, "sub_laws": 0}
    registry = load_laws(root)
    doc_path = Path(registry["doc_path"])
    resolved = (root / doc_path).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError(f"laws registry: doc_path must be an existing repository file: {registry['doc_path']}")
    sub_count = sum(len(law["sub_laws"]) for law in registry["laws"])
    return {
        "status": "valid",
        "schema_version": registry["schema_version"],
        "epistemic_status": registry["epistemic_status"],
        "laws": len(registry["laws"]),
        "sub_laws": sub_count,
    }
